"""Extend the exact strict-H1 v80 candidate with the verified C41 terminal rule."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e180121_v80_c41_recovery as evidence
import e180121_v80_split_acquisition as held
from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
import production_v80_archived_pooled_head as h1
import production_v80_archived_pooled_head_parity as h1_parity
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'zhuating'
SLUG = 'enveda-075-v80-c41-head-recovery'
RESULT = 'c41_terminal_recovery_receipt.json'
SHADOW = 'c41_terminal_recovery_shadow.csv'
PARITY = 'c41_terminal_recovery_parity.json'
HELD_INNER = 'ad2e6e6538d542ef3a758719c3f75af9d45ecb4e13eff7aac0a40a9697630538'


def c41_recovery_slot(mid, slate, early, measured, lanes, guarded, complete, h1_slot, identify):
    if h1_slot or not guarded or not complete or not early or not 2 <= len(slate) <= 25:
        return 0
    keys = list(map(identify, slate))
    candidate = identify(early[0])
    if None in keys or len(set(keys)) != len(keys) or candidate not in keys[1:]:
        return 0
    index = keys.index(candidate)
    if index < 5:
        incumbent, challenger = formula(slate[0]), formula(slate[index])
        if not incumbent or not challenger or incumbent == challenger:
            return 0
    chosen = selected_scans(measured)
    if not chosen or chosen != measured:
        return 0
    full = [scan for _, scan in measured]
    if any(request.get('spectra') != full for request, _ in lanes):
        return 0
    ice, glacier = (scores for _, scores in lanes)
    _, real, _ = common_decision(mid, slate[0], slate[index], ice, glacier)
    return index + 1 if real else 0


def recovery_locator():
    return '\n\n'.join(map(getsource, (evidence.common_decision, c41_recovery_slot)))


def verified_inputs():
    owner, config, strict = h1_parity.frozen_inputs('e180121')
    blind = json.loads((REFS / '075-e180121-v80-c41-recovery-blind-2026-11-30.json').read_bytes())
    grade = json.loads((REFS / '075-e180121-v80-c41-recovery-score-v2-2026-11-30.json').read_bytes())
    seal, score = blind['result'], grade['result']
    real = score['panels']['all']['metrics']['real_rank1_vs_h1']
    counts = seal['counts']
    if (owner != OWNER or (blind['ref'], blind['status'], blind['kaggle_status'])
            != (f'{OWNER}/{evidence.SLUGS["blind"]}/1', 'VERIFIED_BLIND', 'COMPLETE')
            or (grade['ref'], grade['status'], grade['kaggle_status'])
            != (f'{OWNER}/{evidence.SLUGS["grade"]}/2', 'VERIFIED', 'COMPLETE')
            or (seal['status'], seal['no_labels'], seal['policy'], seal['new_model_requests'],
                seal['competition_submission'], seal['stock_sha256'], seal['archive'])
            != ('sealed', True, evidence.POLICY, 0, False, strict['stock'], config['archive'])
            or (score['status'], score['strict_h1_verified'], score['blind_seal_sha256'],
                score['stock_sha256'], score['competition_submission'], score['original_rank_parity'])
            != ('scored', True, blind['aggregate_sha256'], strict['stock'], False, config['cases'])
            or (seal['cases'], seal['scans']) != (config['cases'], config['scans'])
            or (counts.get('absent', {}).get('cases', 0), counts['terminal_6_25']['real'],
                counts['different_formula_top5']['real']) != (0, 1, 3)
            or (real['actions'], real['cutoffs']['1']['gained'], real['cutoffs']['1']['lost']) != (4, 4, 0)
            or seal['h1'] != evidence.frozen_h1()):
        raise ValueError('Expected the verified present-only C41 recovery result on the exact strict H1 archive')
    return config, strict, dict(ref=blind['ref'], pin=blind['aggregate_sha256'], plan=seal['plan_sha256'],
                                grade_ref=grade['ref'], grade_pin=grade['aggregate_sha256'], real_actions=4)


def patch_terminal(runtime):
    runtime = replace_once(runtime, 'def finish_archived_pooled(', recovery_locator() + '\n\n\ndef finish_archived_pooled(')
    runtime = replace_once(runtime, f'RESULT = {h1.RESULT!r}', f'RESULT = {RESULT!r}')
    runtime = replace_once(runtime, f'SHADOW = {h1.SHADOW!r}', f'SHADOW = {SHADOW!r}')
    checkpoint = "        if read('npx_audit.json')['status'] not in"
    runtime = replace_once(runtime, checkpoint,
                           "        npx_status = read('npx_audit.json')['status']\n        if npx_status not in")
    runtime = replace_once(runtime, '        changes, counts = {}, Counter()\n',
                           "        changes, counts = {}, Counter()\n"
                           "        h1_changes, recovery_changes = {}, {}\n"
                           "        c41_vt = {}\n"
                           "        if npx_status == 'applied':\n"
                           "            try:\n"
                           "                vt_rows = read('vt_lists.json')\n"
                           "                if isinstance(vt_rows, dict) and vt_rows.keys() <= stock.keys():\n"
                           "                    c41_vt = vt_rows\n"
                           "            except (OSError, ValueError):\n"
                           "                pass\n")
    runtime = replace_once(runtime, '            counts[reason] += 1\n            if slot:\n',
                           "            counts[reason] += 1\n"
                           "            if slot:\n"
                           "                h1_changes[mid] = slot\n"
                           "            else:\n"
                           "                complete = npx_status != 'applied' or c41_vt.get(mid) is not None\n"
                           "                slot = c41_recovery_slot(mid, stock[mid], pc, measured[mid], evidence,\n"
                           "                                         guarded, complete, slot, identify)\n"
                           "                if slot:\n"
                           "                    recovery_changes[mid] = slot\n"
                           "            if slot:\n")
    return replace_once(runtime, '                      changes=changes, native_sha256=native)',
                        '                      changes=changes, native_sha256=native,\n'
                        '                      h1_swaps=len(h1_changes), c41_recovery_swaps=len(recovery_changes))')


def build_notebook(base, out, candidate):
    _, _, proof = verified_inputs()
    raw = (base / 'experiment.ipynb').read_bytes()
    meta = (base / 'kernel-metadata.json').read_bytes()
    ref = json.loads((REFS / '075-v80-archived-pooled-head-production-live-2026-11-30.json').read_bytes())
    if ((ref['ref'], ref['kaggle_status'], ref['competition_submission'], ref['private'], ref['internet'])
            != (f'{OWNER}/{h1.SLUG}/1', 'COMPLETE', False, True, False)
            or (sha256(raw).hexdigest(), sha256(meta).hexdigest()) != (ref['runtime_sha256'], ref['metadata_sha256'])):
        raise ValueError('Rebuild from the exact completed strict H1 package')
    book, settings = json.loads(raw), json.loads(meta)
    cells = book['cells']
    original = [''.join(cell['source']) for cell in cells]
    if len(cells) != 25 or cells[-1]['id'] != 'v80-archived-pooled-head' or not settings['is_private']:
        raise ValueError('Expected the existing strict H1 layout and private scope')
    slug = SLUG if candidate else SLUG + '-shadow'
    runtime = patch_terminal(original[-1])
    if not candidate:
        runtime = replace_once(runtime, '_pooled_vt_clean, False)', '_pooled_vt_clean, True)')
        cells[0]['source'] = replace_once(original[0], "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'").splitlines(keepends=True)
        compile(''.join(cells[0]['source']), f'{slug}:0', 'exec')
    compile(runtime, f'{slug}:24', 'exec')
    cells[-1]['source'] = runtime.splitlines(keepends=True)
    changed = [index for index, cell in enumerate(cells) if ''.join(cell['source']) != original[index]]
    content = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if changed != ([24] if candidate else [0, 24]) or len(content) >= 1_000_000:
        raise ValueError('Unexpected notebook change or Kaggle payload size')
    settings.update(id=f'{OWNER}/{slug}', title=slug)
    return write_package(out, settings, content, dict(parent_ref=ref['ref'], parent_sha256=ref['runtime_sha256'],
                         changed_parent_cells=changed, validation_only=not candidate, notebook_bytes=len(content),
                         resolver_sha256=sha256(recovery_locator().encode()).hexdigest(), comparator=proof,
                         new_model_requests=0, outputs=[RESULT, 'submission.csv']))


def replay_parity():
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact official identity runtime')
    stock, early, archived_measured, protected, lanes, _ = load_panel(CONFIG)
    guarded, measured, _ = production_arguments(stock, protected, lanes)
    expected_h1 = read_h1(inputs, H1, stock)
    path = file_for(inputs, RECOVERY['ref'], RECOVERY_SEAL)
    seal = read_json(path, RECOVERY['pin'])
    if (seal['plan_sha256'] != RECOVERY['plan'] or seal['h1'] != H1
            or seal['archive'] != CONFIG['archive'] or seal['stock_sha256'] != COMPARATOR['stock']
            or (seal['status'], seal['no_labels'], seal['cases'], seal['scans'])
            != ('sealed', True, CONFIG['cases'], CONFIG['scans'])):
        raise ValueError('Expected the exact label-free recovery comparator')
    expected = read_json(path.with_name(RECOVERY_PLAN), RECOVERY['plan'])
    root, hashes = archive_manifest(inputs, CONFIG)
    marks = read_json(root / 'pc_guard_blind_actions.json', hashes['pc_guard_blind_actions.json'])
    vt_rows = read_json(root / 'vt_lists.json', hashes['vt_lists.json'])
    npx = read_json(root / 'npx_audit.json', hashes['npx_audit.json'])['status'] == 'applied'
    if (not isinstance(vt_rows, dict) or not vt_rows.keys() <= stock.keys() or measured != archived_measured
            or not stock.keys() == expected.keys() == marks.keys() == expected_h1.keys() == early.keys()):
        raise ValueError('Archived production arguments changed before recovery parity')

    identify = identity_function()
    orders, h1_swaps, recovery_swaps = {}, 0, Counter()
    for mid, slate in stock.items():
        if marks[mid]['complete_stages'] is not (npx and vt_rows.get(mid) is not None):
            raise ValueError('Production VT completion disagrees with the sealed original stage gate')
        witness = [(lanes[model][0].get(mid, {}), lanes[model][1].get(mid, {})) for model in MODELS]
        strict, _ = archived_pooled_head_slot(slate, early[mid], measured[mid], witness, guarded[mid], identify)
        candidate = c41_recovery_slot(mid, slate, early[mid], measured[mid], witness, guarded[mid],
                                      not npx or vt_rows.get(mid) is not None, strict, identify)
        if strict != expected_h1[mid] or bool(candidate) is not expected[mid]['real']:
            raise ValueError('Production action disagrees with the sealed H1 or C41 freeze')
        slot = strict or candidate
        result = list(slate)
        if slot:
            result[0], result[slot - 1] = result[slot - 1], result[0]
        keys = [identity_digest(identify(literal)) for literal in result]
        if keys != expected[mid]['orders']['real_rank1']:
            raise ValueError('Terminal ranked identities differ from the sealed C41 recovery arm')
        h1_swaps += bool(strict)
        if candidate:
            recovery_swaps['terminal_6_25' if candidate >= 6 else 'different_formula_top5'] += 1
        orders[mid] = result
    if (h1_swaps, dict(recovery_swaps), len(orders)) != (6, {'terminal_6_25': 1, 'different_formula_top5': 3}, 121):
        raise ValueError('Expected the frozen strict H1 and extra C41 recovery action totals')

    stream = StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(('molecule_id', 'smiles'))
    writer.writerows((mid, ';'.join(order)) for mid, order in orders.items())
    result = dict(status='parity_verified', cases=CONFIG['cases'], scans=CONFIG['scans'], rowwise_parity=len(orders),
                  h1_swaps=h1_swaps, recovery_swaps=sum(recovery_swaps.values()), by_stratum=dict(recovery_swaps),
                  archive=CONFIG['archive'], stock_sha256=COMPARATOR['stock'], recovery_seal_sha256=RECOVERY['pin'],
                  candidate_sha256=sha256(stream.getvalue().encode()).hexdigest(), resolver_sha256=RESOLVER_SHA,
                  no_labels=True, new_model_requests=0, competition_submission=False, individual_rows_exported=False)
    print(json.dumps(dict(result_sha256=emit(out / PARITY, result), result=result)), flush=True)


def build_parity(out):
    config, strict, recovery = verified_inputs()
    common = run_path(str(held.FRONTIER / 'virtual_np/build.py'))
    values = dict(CONFIG=config, COMPARATOR=strict, RECOVERY=recovery, H1=evidence.frozen_h1(),
                  H1_SEAL=evidence.h1.SEAL, H1_PLAN=evidence.h1.PLAN, RECOVERY_SEAL=evidence.SEAL,
                  RECOVERY_PLAN=evidence.PLAN, MODELS=h1.MODELS, NATIVE_FILES=held.NATIVE_FILES,
                  PHYSICAL_FIELDS=h1.PHYSICAL_FIELDS, SOURCE_HELD_INNER_SHA256=HELD_INNER, PARITY=PARITY,
                  RESOLVER_SHA=sha256(recovery_locator().encode()).hexdigest())
    code = '\n\n'.join((
        'import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
        'from math import isfinite\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], held.declarations(values),
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
        functions(held.FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(held.FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest', 'emit')),
        functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula', 'bridge_scans', 'payload_file')),
        functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
        functions(HERE / 'v80_split_acquisition_physics.py', ('native_key', 'selected_scans')),
        *map(getsource, (split.native.read_lane, split.load_panel)), 'load_configured_panel = load_panel',
        *map(getsource, (held.archive_manifest, held.load_panel, evidence.read_json, evidence.read_h1,
                        evidence.identity_digest, h1.measured_scans, h1.archived_pooled_head_slot,
                        h1_parity.production_arguments)),
        recovery_locator(), getsource(replay_parity), 'replay_parity()',
    )) + '\n'
    slug = 'enveda-075-e180121-v80-c41-recovery-parity'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=[config['archive'], config['bridge'], strict['ref'], recovery['ref']],
                    dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(outputs=[PARITY], labels_mounted=False,
                         new_model_requests=0, device='CPU', timeout_seconds=1600, resolver_sha256=values['RESOLVER_SHA']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('parity', 'shadow', 'candidate'))
    cli.add_argument('--base', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    if (args.base is None) != (args.stage == 'parity'):
        cli.error('use --base with the exact H1 notebook package for shadow or candidate')
    report = build_parity(args.out) if args.stage == 'parity' else build_notebook(args.base, args.out, args.stage == 'candidate')
    print(json.dumps(report, allow_nan=False))
