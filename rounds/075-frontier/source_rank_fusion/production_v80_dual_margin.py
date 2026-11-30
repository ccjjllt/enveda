"""Stage the archived 0.05 native C41 guard, with a same-run author-stock shadow."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from textwrap import dedent, indent

from production import definition
from production_npx import replace_once
from v4_pc_dual_margin_replay import MARGIN, MIN_SUPPORT, MODELS, POLICY


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-v80-v4-dual-margin-candidate'
BASE_SHA = '9411e9065d97696f68fcde749f05b403d7fd923f3a651b33a0860d0d3c8589bf'
META_SHA = '2cb696a4e739541b1a0ea6d2c9c20cfe1e123e702eb976cc3ddf6d128e9fc4a9'
INNER_SHA = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
V4_VT_RULE = {'mode': 'score', 'c': 1., 'c1': 1.5, 'pmin': 1, 'kmax': 1,
              'strat': 'notrestpos', 'cmp1': True}


def patch_npx(source):
    source = '_dual_margin_npx = None\n' + source
    source = replace_once(source, '            global _v4_guarded\n',
                          '            global _v4_guarded, _dual_margin_npx\n')
    source = replace_once(source, '                output = {}\n',
                          '                output = {}\n                _shadow_npx_inputs = {}\n')
    marker = '                    tab = [key(s) in table for s in cands]\n'
    source = replace_once(source, marker, marker + indent(dedent('''\
        if mid in _v4_guarded:
            _shadow_npx_inputs[mid] = (cands, p, tab)
        '''), ' ' * 20))
    return replace_once(source, '                audit["status"] = "applied"\n',
                        '                audit["status"] = "applied"\n'
                        '                _dual_margin_npx = _shadow_npx_inputs\n')


def patch_e180x(source):
    source = '_dual_margin_e180x = None\n' + source
    marker = '            output, stats = {}, dict(lead_a=0, top5_a=0, top5_b=0, flagged_a=0, flagged_b=0, unkeyed=0)\n'
    source = replace_once(source, marker, marker + '            _shadow_ex_inputs = {}\n')
    marker = '                output[mid] = ex_reorder(cands, keys, tier_a, tier_b, _EX_TIER_B)\n'
    source = replace_once(source, marker, marker + indent(dedent('''\
        if mid in (_dual_margin_npx or {}):
            _shadow_ex_inputs[mid] = (cands, keys, {k for k, flag in zip(keys, fa) if flag},
                                      {k for k, flag in zip(keys, fb) if flag}, _EX_TIER_B)
        '''), ' ' * 16))
    return replace_once(source, '            audit["status"] = "applied"\n',
                        '            audit["status"] = "applied"\n'
                        '            global _dual_margin_e180x\n'
                        '            _dual_margin_e180x = _shadow_ex_inputs\n')


def patch_vt(source):
    source = '_dual_margin_vt = None\n' + source
    marker = '    _probe = VT_RULE.get(\'mode\') in (\'vonly\', \'vnew\') or bool(VT_RULE.get(\'probe\'))'
    source = replace_once(source, marker, '    _shadow_vt_failed = set()\n' + marker)
    marker = '''            print('[vt] merge failed', mid, repr(e), flush=True); bad += 1; new.append(x); continue'''
    source = replace_once(source, marker, '            _shadow_vt_failed.add(str(mid))\n' + marker)
    marker = "    res.to_csv(sub_path + '.vt_tmp', index=False); os.replace(sub_path + '.vt_tmp', sub_path)\n"
    return replace_once(source, marker, marker + indent(dedent('''\
        global _dual_margin_vt
        if strat is not None and not cfg.get('NB') and not cfg.get('TAX'):
            _dual_margin_vt = (R, strat, lm, pr, cur, po, _shadow_vt_failed, VT_RULE.copy(), vt_core.merge)
        '''), ' ' * 4))


def tail_source():
    replay = HERE / 'v4_pc_dual_margin_replay.py'
    native = HERE.parent / 'final_native_top5_production/route.source'
    definitions = [(HERE / 'npx_cascade.py', 'align_overlay'), (HERE / 'pc_near_factorial.py', 'swap'),
                   (native, 'load_native_lane'), (replay, 'packed_json'), (replay, 'digest'), (replay, 'assess')]
    prelude = ('from collections import Counter\nimport csv\nfrom hashlib import sha256\nfrom io import StringIO\n'
               'import json\nfrom math import isfinite\nimport os\nfrom pathlib import Path\n'
               'from tempfile import NamedTemporaryFile\nfrom time import time\n')
    constants = dict(MODELS=MODELS, MIN_SUPPORT=MIN_SUPPORT, MARGIN=MARGIN, DUAL_MARGIN_VT_RULE=V4_VT_RULE)
    return '\n\n'.join((prelude, '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
                        *(definition(path, name) for path, name in definitions),
                        (HERE / 'production_v80_dual_margin.source').read_text()))


def build(base, out):
    raw = (base / 'experiment.ipynb').read_bytes()
    config = (base / 'kernel-metadata.json').read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA or sha256(config).hexdigest() != META_SHA:
        raise ValueError('This integration requires the exact selected v4 notebook and accelerator metadata')
    book, meta = json.loads(raw), json.loads(config)
    if (meta['id'] != 'jiyujia/enveda-075-v80-guarded-npx-v4' or not meta['is_private']
            or not meta['enable_gpu'] or meta['enable_internet'] or meta['machine_shape'] != 'NvidiaTeslaT4'):
        raise ValueError('Expected the existing private offline v4 T4 routing')
    original = [''.join(cell['source']) for cell in book['cells']]
    native = run_path(str(HERE.parent / 'final_native_top5_production/build.py'))
    old_inner, captured_inner = native['patch_inner'](book, 4, 5)
    if old_inner != INNER_SHA:
        raise ValueError('The original native scoring notebook changed')
    for index, patch in ((21, patch_npx), (22, patch_e180x), (23, patch_vt)):
        book['cells'][index]['source'] = patch(original[index]).splitlines(keepends=True)
    modified = [index for index, (before, cell) in enumerate(zip(original, book['cells'], strict=True))
                if before != ''.join(cell['source'])]
    if modified != [4, 5, 21, 22, 23]:
        raise ValueError('Changes outside the capture hooks')
    book['cells'].append(dict(id='v4-dual-margin', cell_type='code', metadata={}, execution_count=None,
                              outputs=[], source=tail_source().splitlines(keepends=True)))
    for index, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}:{index}', 'exec')
    packed = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(packed) >= 1_000_000:
        raise ValueError('Kaggle notebook source exceeds one million bytes')
    meta.update(id=f'jiyujia/{SLUG}', title=SLUG)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    seal = dict(status='PACKAGED', candidate=meta['id'], base_v4_sha256=BASE_SHA,
                base_inner_sha256=old_inner, captured_inner_sha256=captured_inner,
                notebook_sha256=sha256(packed).hexdigest(), metadata_sha256=sha256(metadata).hexdigest(),
                changed_outer_cells=modified, existing_c41_cell_unchanged=True, bytes=len(packed),
                margin=MARGIN, minimum_common_support=MIN_SUPPORT, new_model_requests=0, policy=POLICY,
                competition_submission=False, private=True, live_parity='unverified')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(packed)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    (out / 'candidate_seal.json').write_text(json.dumps(seal, indent=2) + '\n')
    return seal


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.out)))
