"""Package the unified attributable Exp355 + 0.512 Parent-Spectrum + VT Checkpoint Fallback notebook.

Orthogonal components unified on top of adityaraj0612/casmi26-exp355-0511-icegl-only/1:
1. Attributable original VT producer checkpoint (popwenman/casmi26-scorer-train-v80/1, removing
   unattributed bgunshui/casmi26-scorer-v2-model) with runtime SHA256 verification.
2. 0.512 Parent-Spectrum Evidence (Ishan's vt_core.py/vt_runner.py PS w=1.0, minm=4, gate=False)
   paired with the verified 4-worker parallel rebuilt parent index (vt_parent_rebuilt.py) or
   optional ishankarnick/casmi26-vtpid/1, compressed with zlib+base64 to stay under 1 MB.
3. Audited VT checkpoint fallback (pre_uniq -> pre_npx -> pre_e180x -> pre-VT) matching 59183192.
4. Exp355 terminal ICEBERG 2.1 + GLACIER with defensive cp313 RDKit 2025.3.6 preseed and
   configurable gate_mode ('all', 'timstof_h_na', 'timstof_mh'), plus timing & RDKit 2026.03.3
   canonical uniqueness verification.
"""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from textwrap import indent
import zlib

import mb110_v80_first_formula_physics as physical
from pluskal_v80_acquisition_archive import write_package
import production_exp355_producer_alias as producer
from production_npx import replace_once
from production_v80_checkpoint_smoke_replay import CHECKPOINTS


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
DEFAULT_OWNER = 'qingyu1232'
SLUG = 'enveda-075-unified-ps-vtchk-exp355'
SMOKE_SLUG = SLUG + '-smoke'
PARENT_PARALLEL_SHA = 'c73f1200ee52d63a1a62f87e8d40a78958f018cca26b157c54376495000baf26'
VTPID_DATASET = 'ishankarnick/casmi26-vtpid/1'
GATE_MODES = ('all', 'timstof_h_na', 'timstof_mh')
PS_MODES = ('rebuilt', 'vtpid')
VT_CELL_INDEX = 27
TERMINAL_CELL_INDEX = 29
REPORT_FILE = 'unified_execution_report.json'


def extract_parent_parallel_modules(parent_parallel_nb: Path):
    raw = parent_parallel_nb.read_bytes()
    if sha256(raw).hexdigest() != PARENT_PARALLEL_SHA:
        raise ValueError(
            f'Expected verified parent-parallel notebook SHA {PARENT_PARALLEL_SHA}, '
            f'got {sha256(raw).hexdigest()}'
        )
    book = json.loads(raw)
    cell = ''.join(book['cells'][30]['source'])
    (node,) = (
        stmt.value for stmt in ast.parse(cell).body
        if isinstance(stmt, ast.Assign)
        and any(getattr(t, 'id', '') == '_VT_FILES' for t in stmt.targets)
    )
    encoded = ast.literal_eval(node)
    expected_keys = {'vt_core.py', 'vt_runner.py', 'vt_kit_features.py', 'vt_kit_model.py', 'vt_parent_rebuilt.py'}
    if set(encoded) != expected_keys:
        raise ValueError(f'Unexpected VT module keys: {sorted(encoded)}')
    modules_raw = {}
    modules_zlib_b64 = {}
    module_sha256 = {}
    for name in sorted(expected_keys):
        content = base64.b64decode(encoded[name], validate=True)
        compile(content, name, 'exec')
        if b'bgunshui' in content or b'scorer-v2-model' in content:
            raise ValueError(f'Unattributable reference found in {name}')
        modules_raw[name] = content
        module_sha256[name] = sha256(content).hexdigest()
        modules_zlib_b64[name] = base64.b64encode(zlib.compress(content, 9)).decode('ascii')
    return modules_zlib_b64, module_sha256


def observed_vt_checkpoint(work, submission):
    for name in VT_LATER_CHECKPOINTS:
        path = os.path.join(work, name)
        if not os.path.isfile(path):
            continue
        try:
            rows = pd.read_csv(path, dtype=str, keep_default_na=False)
            if (list(rows.columns) != ['molecule_id', 'smiles']
                    or not rows.molecule_id.equals(submission.molecule_id)
                    or not all(rows.smiles)):
                raise ValueError('Unexpected checkpoint roster or schema')
        except (ValueError, OSError, TypeError) as error:
            print(f'[vt] checkpoint fallback skipped {name}: {type(error).__name__}', flush=True)
            return {}, None
        changed = sum(
            a.split(';')[0] != b.split(';')[0]
            for a, b in zip(rows.smiles, submission.smiles, strict=True)
        )
        print(f'[vt] checkpoint fallback {name}: {changed} heads differ from pre-VT', flush=True)
        return dict(zip(rows.molecule_id, rows.smiles, strict=True)), name
    return {}, None


def build_vt_cell(checkpoint: dict, modules_zlib_b64: dict, ps_mode: str):
    if ps_mode not in PS_MODES:
        raise ValueError(f'Unsupported ps_mode: {ps_mode}')
    if ps_mode == 'rebuilt':
        ps_setup = (
            "        _ps = dict(cfg['PS']); _ps['rebuild'] = True; _ps['train'] = os.path.join(comp, 'train.parquet')\n"
            "        assert os.path.isfile(_ps['train']), _ps['train']; cfg['PS'] = _ps; print('[vt] parent spectra (rebuilt)', _ps, flush=True)\n"
        )
    else:
        ps_setup = (
            "        _ps = dict(cfg['PS']); _ps['pid'] = _vt_find('vt_pid.npy'); _ps['train'] = os.path.join(comp, 'train.parquet')\n"
            "        assert os.path.isfile(_ps['train']), _ps['train']; cfg['PS'] = _ps; print('[vt] parent spectra (vtpid)', _ps, flush=True)\n"
        )

    code = f"""# ===== UNIFIED VIRTUAL NATURAL-PRODUCT TIER (0.512 PS + VT Checkpoint Fallback + Attributable Producer VT) =====
import os, sys, json, glob, time, subprocess, base64, zlib, traceback
from hashlib import file_digest as _vt_producer_file_digest
from pathlib import Path as _vt_producer_path
import numpy as np, pandas as pd

_UNIFIED_TIMING = globals().setdefault('_UNIFIED_TIMING', {{}})
_UNIFIED_META = globals().setdefault('_UNIFIED_META', {{}})
_UNIFIED_TIMING['pre_vt_elapsed_s'] = round(time.time() - float(globals().get('NB_T0', time.time())), 2)

_vt_producer_copy = _vt_producer_path(OURS_BUNDLE) / 'final_model.pt'
with _vt_producer_copy.open('rb') as _vt_producer_stream:
    _vt_producer_sha = _vt_producer_file_digest(_vt_producer_stream, 'sha256').hexdigest()
if (_vt_producer_copy.stat().st_size, _vt_producer_sha) != ({checkpoint['bytes']!r}, {checkpoint['sha256']!r}):
    raise ValueError('Unexpected attributable VT producer checkpoint')
print('[vt] verified producer checkpoint SHA256', _vt_producer_sha, flush=True)
_UNIFIED_META['producer_checkpoint_sha256'] = _vt_producer_sha
_UNIFIED_META['producer_checkpoint_bytes'] = _vt_producer_copy.stat().st_size
_UNIFIED_META['ps_mode'] = {ps_mode!r}

VT_RULE = {{'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}}
VT_CFG = {{
    'BUDGET_S': 6000,
    'NEURAL': [
        [str(_vt_producer_copy), 0.125],
        ['casmi-scorer-x1full/**/final_model.pt', 0.375],
        [os.path.join(str(globals().get('OURS_BUNDLE', '/missing_ours_bundle')), 'final_model.pt'), 0.15],
    ],
    'W_TF': 0,
    'W_NP': 0,
    'W_LP': 0.25,
    'LP': 'vt_lp_e1.npy',
    'PS': {{'w': 1.0, 'minm': 4, 'gate': False}},
}}
VT_SMOKE_N = 12
VT_LATER_CHECKPOINTS = {CHECKPOINTS[1:]!r}
_VT_FILES_ZLIB = {modules_zlib_b64!r}


def _vt_find(pattern):
    hits = sorted(glob.glob(f'/kaggle/input/**/{{pattern}}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


{getsource(observed_vt_checkpoint)}


def _vt_overlay(is_rerun):
    t0 = time.time(); work = '/kaggle/working'; vdir = os.path.join(work, 'vt_channel'); os.makedirs(vdir, exist_ok=True)
    for name, zblob in _VT_FILES_ZLIB.items():
        open(os.path.join(vdir, name), 'wb').write(zlib.decompress(base64.b64decode(zblob)))
    if vdir not in sys.path:
        sys.path.insert(0, vdir)
    import vt_core
    try:
        import rdkit  # noqa: F401
    except ImportError:
        tag = f'cp{{sys.version_info.major}}{{sys.version_info.minor}}'
        whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True) if tag in w and os.path.basename(w).startswith('rdkit-2026.3.3-')]
        assert whl, 'RDKit wheel missing'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', whl[0]], check=True)
    comp = os.path.dirname(_vt_find('sample_submission.csv')) if 'COMP' not in globals() else str(globals()['COMP'])
    test = os.path.join(comp, 'test.parquet'); assert os.path.isfile(test), test
    v3code = os.path.dirname(os.path.dirname(_vt_find('casmi26-v3-models/**/casmi/engine.py')))
    v3mod = os.path.dirname(_vt_find('casmi26-v3-models/**/ranker_0.pkl'))
    pool = os.path.dirname(_vt_find('pool_meta.parquet')); fold0 = _vt_find('fpnet_fold0.pt'); vt = os.path.dirname(_vt_find('vt_tfmask.npy'))
    sub_path = os.path.join(work, 'submission.csv'); out = os.path.join(work, 'vt_lists.json')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    cfg = dict(VT_CFG); cfg.pop('LOUD', None)
    if cfg.get('NEURAL'):
        cfg['NEURAL'] = [[pat if os.path.isabs(pat) else _vt_find(pat), w] for pat, w in cfg['NEURAL']]
        print('[vt] scorers', cfg['NEURAL'], flush=True)
    if cfg.get('LP'):
        cfg['LP_PATH'] = _vt_find(cfg.pop('LP')); print('[vt] prior', cfg['LP_PATH'], flush=True)
    if cfg.get('PS'):
{ps_setup}
    _t0 = globals().get('NB_T0')
    if _t0:
        _left = 8.75 * 3600 - (time.time() - float(_t0)) - 900
        print(f'[vt] session {{(time.time() - float(_t0)) / 3600:.2f}} h, overlay budget {{min(float(cfg.get("BUDGET_S", 6000)), _left):.0f}} s', flush=True)
        assert _left > 600, 'session nearly over: overlay skipped'
        cfg['BUDGET_S'] = min(float(cfg.get('BUDGET_S', 6000)), _left)
    _t_runner = time.time()
    cmd = [sys.executable, os.path.join(vdir, 'vt_runner.py'), v3code, v3mod, pool, vt, fold0, test, out, str(os.cpu_count() or 4),
           json.dumps(cfg), sub_path] + ([] if is_rerun else [str(VT_SMOKE_N)])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    _ps_nonzero_line = None
    for line in p.stdout:
        text = line.rstrip()
        print('[vt]', text, flush=True)
        if 'parent-spectrum evidence non-zero' in text:
            _ps_nonzero_line = text
    status = p.wait()
    pid_path = os.path.join(work, 'vt_pid_rebuilt.npy')
    if os.path.isfile(pid_path):
        os.remove(pid_path)
    assert status == 0, f'vt_runner exit {{status}}'
    _UNIFIED_TIMING['vt_runner_s'] = round(time.time() - _t_runner, 2)
    _UNIFIED_META['ps_nonzero_log'] = _ps_nonzero_line
    R = json.load(open(out))
    assert R, 'vt_runner returned nothing'
    _ps_pos = sum(1 for d in R.values() if any(float(x) > 0 for x in (d.get('ps') or ())))
    _UNIFIED_META['vt_queries_scored'] = len(R)
    _UNIFIED_META['vt_ps_positive_queries'] = _ps_pos
    print(f'[vt] verified parent-spectrum evidence non-zero queries: {{_ps_pos}}/{{len(R)}}', flush=True)
    if not is_rerun and cfg.get('PS'):
        assert _ps_pos >= 1 and _ps_nonzero_line is not None, 'Smoke run requires non-zero parent-spectrum evidence'

    new, changed, firsts, bad = [], 0, [], 0
    strat = None
    checkpoint_source = 'terminal_pre_vt'
    if VT_RULE.get('strat'):
        assert VT_RULE['strat'] in ('restpos', 'notrestpos'), VT_RULE['strat']
        ev, pre = os.path.join(work, 'frozen_candidate_evidence.parquet'), os.path.join(work, 'submission_pre_apex_extlib.csv')
        if VT_RULE.get('noext'):
            assert not os.path.exists(pre), 'noext rule but submission_pre_apex_extlib.csv exists'
        if os.path.exists(ev) and (os.path.exists(pre) or VT_RULE.get('noext')):
            lm = pd.read_parquet(ev, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.max().to_dict()
            pr = dict(pd.read_csv(pre, dtype=str, keep_default_na=False).values) if os.path.exists(pre) else {{}}
            te = pd.read_parquet(test, columns=['molecule_id', 'ionization_mode'])
            po = te.assign(p=te.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
            _same = (lambda a, b: a.split(';')[0] == b.split(';')[0]) if VT_RULE.get('cmp1') else (lambda a, b: a == b)
            pu = os.path.join(work, 'submission_pre_uniq.csv')
            cur = dict(pd.read_csv(pu, dtype=str, keep_default_na=False).values) if (VT_RULE.get('cmp1') and os.path.exists(pu)) else {{}}
            if cur:
                checkpoint_source = 'submission_pre_uniq.csv'
            elif VT_RULE.get('cmp1'):
                cur, fb_name = observed_vt_checkpoint(work, sub)
                if fb_name:
                    checkpoint_source = fb_name
            if cur:
                print(f"[vt] stratum test reads rank 1 from {{checkpoint_source}} ({{sum(cur.get(m, x).split(';')[0] != x.split(';')[0] for m, x in zip(sub.molecule_id, sub.smiles))}} rank-1 changes before VT)", flush=True)
            else:
                print('[vt] stratum test falls back to terminal pre-VT list (no earlier checkpoint file present)', flush=True)
            strat = {{str(m) for m, x in zip(sub.molecule_id, sub.smiles) if not lm.get(m, 0.0) >= 0.825 and _same(pr.get(m, x), cur.get(m, x)) and bool(po.get(m, False))}}
            if VT_RULE['strat'] == 'notrestpos':
                strat = {{str(m) for m in sub.molecule_id}} - strat
            print(f"[vt] stratum {{VT_RULE['strat']}}: {{len(strat)}} of {{len(sub)}} molecules (checkpoint={{checkpoint_source}})", flush=True)
        else:
            assert not is_rerun, 'stratum inputs missing'
    _UNIFIED_META['vt_checkpoint_source'] = checkpoint_source
    _UNIFIED_META['vt_available_checkpoints'] = [c for c in ('submission_pre_uniq.csv', *VT_LATER_CHECKPOINTS) if os.path.isfile(os.path.join(work, c))]
    _UNIFIED_META['vt_routed_total'] = len(strat) if strat is not None else len(sub)
    _UNIFIED_META['vt_routed_scored'] = sum(1 for m in R if strat is None or str(m) in strat)

    _probe = VT_RULE.get('mode') in ('vonly', 'vnew') or bool(VT_RULE.get('probe'))
    for mid, x in zip(sub.molecule_id, sub.smiles):
        L = [t for t in x.split(';') if t][:25]; d = R.get(str(mid))
        if strat is not None and str(mid) not in strat:
            new.append('C' if _probe else x); continue
        if d is None:
            new.append('C' if _probe else x); continue
        try:
            M = vt_core.merge(L, d, VT_RULE)
            assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ';' not in t for t in M), (mid, M[:3])
        except Exception as e:
            if not is_rerun:
                raise
            print('[vt] merge failed', mid, repr(e), flush=True); bad += 1; new.append(x); continue
        vs = set(d['smiles']); pos = [i + 1 for i, t in enumerate(M) if t in vs and t not in L]
        changed += M != L; firsts.append(pos[0] if pos else 0)
        new.append(';'.join(M))
    res = sub.copy(); res['smiles'] = new
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    sub.to_csv(os.path.join(work, 'submission_before_vt.csv'), index=False)
    res.to_csv(sub_path + '.vt_tmp', index=False); os.replace(sub_path + '.vt_tmp', sub_path)
    nw = np.array([d['n_window'] for d in R.values()]); f = np.array(firsts)
    _UNIFIED_TIMING['vt_overlay_total_s'] = round(time.time() - t0, 2)
    _UNIFIED_META['vt_changed'] = int(changed)
    print(f'VT OVERLAY {{VT_RULE}} molecules {{len(R)}}/{{len(sub)}} merge failures {{bad}} changed {{changed}} | window median {{np.median(nw):.0f}} max {{nw.max()}} | '
          f'first insert at rank 1: {{(f == 1).sum()}}, 2-5: {{((f >= 2) & (f <= 5)).sum()}}, 6+: {{(f > 5).sum()}}, none: {{(f == 0).sum()}} | {{time.time() - t0:.0f}}s', flush=True)


_vt_rerun = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))
try:
    _vt_overlay(_vt_rerun)
except Exception:
    traceback.print_exc()
    if not _vt_rerun or VT_CFG.get('LOUD'):
        raise
    print('VT OVERLAY FAILED in the scoring rerun: the pipeline submission is kept', flush=True)
"""
    compile(code, 'unified_vt_cell', 'exec')
    return code


def unified_scan_reason(scan, allowed_adducts):
    from math import isfinite
    import re

    if scan['mode'] != 'positive' or scan['adduct'] not in allowed_adducts:
        return 'adduct'
    if (scan['instrument'] or '').strip().casefold() != 'timstof':
        return 'instrument'
    if (scan['ce_units'] or '').strip().casefold() != 'ev':
        return 'energy'
    ce = scan['ce_ev']
    native = re.sub(r'\s*eV\s*$', '', scan['ce_orig'] or '', flags=re.I).strip('[]() ')
    if not (ce and len(ce) == 1 and ce[0] in (20., 40., 60.)
            and re.fullmatch(r'\d+(?:\.\d+)?', native) and float(native) == ce[0]):
        return 'energy'
    if (not isfinite(scan['prec']) or scan['prec'] <= 1.007276466621
            or len(scan['mz']) < 4 or len(scan['mz']) != len(scan['it'])
            or not all(isfinite(value) for name in ('mz', 'it') for value in scan[name])):
        return 'spectrum'
    return None


def unified_gate_requests(items, gate_mode):
    from collections import Counter

    if gate_mode == 'all':
        return list(items), {}
    if gate_mode == 'timstof_h_na':
        allowed = ('[M+H]+', '[M+Na]+')
    elif gate_mode == 'timstof_mh':
        allowed = ('[M+H]+',)
    else:
        raise ValueError(f'Unknown gate_mode: {gate_mode}')
    eligible, reasons = [], Counter()
    for item in items:
        reasons_for_case = {reason for scan in item['spectra'] if (reason := unified_scan_reason(scan, allowed))}
        if item['spectra'] and not reasons_for_case:
            eligible.append(item)
        else:
            reasons.update(reasons_for_case or {'no_parent_covered_scans'})
    return eligible, dict(sorted(reasons.items()))


def patch_terminal_cell(original_text: str, gate_mode: str):
    if gate_mode not in GATE_MODES:
        raise ValueError(f'Unsupported gate_mode: {gate_mode}')
    anchor = '        if _cands_by_mid:\n'
    request = '            _items = _ice_fuse.build_ice_input(_test_df, _cands_by_mid, covered_only=True)\n'
    end_anchor = '        else:\n            print("ICE+GL: no multi-isomer groups (fast commit placeholder), skipping.", flush=True)\n'
    if any(original_text.count(old) != 1 for old in (anchor, request, end_anchor)):
        raise ValueError('The exact author terminal entry changed')
    start = original_text.index(request)
    stop = original_text.index(end_anchor, start)
    body = original_text[start + len(request):stop]

    ice_call = "            _ice_out = _ice_fuse.run_ice(_ice_pkg, _items, workdir='/kaggle/working/ice_work', device=_dev, budget_s=1500.0, site='/kaggle/working/ice_site')\n"
    gl_call = "            _gl_out = _gl_fuse.run_gl(_gl_pkg, _items, workdir='/kaggle/working/gl_work', device=_dev, budget_s=1500.0, site='/kaggle/working/ice_site', wheels=os.path.join(_ice_pkg, 'wheels'))\n"
    reject = '                _cands = _all_cands_by_mid.get(_mid, [])\n'
    write = '            _sub_df[_col] = _new_preds\n            _sub_df.to_csv(_sub_path, index=False)\n'
    if any(body.count(tok) != 1 for tok in (ice_call, gl_call, reject, write)):
        raise ValueError('The author ICE+GL calls or assembly changed')

    timed_ice = (
        "            _t_preseed = time.time()\n"
        "            if not Path('/kaggle/working/ice_site/.ice_site_ok').is_file():\n"
        "                print('[terminal-preseed] pre-seeding /kaggle/working/ice_site with cp313 RDKit 2025.3.6 wheel', flush=True)\n"
        "                _claw_preseed_site(_ice_pkg, '/kaggle/working/ice_site')\n"
        "            _UNIFIED_TIMING['ice_preseed_s'] = round(time.time() - _t_preseed, 2)\n"
        "            _t_ice = time.time()\n"
        + ice_call +
        "            _UNIFIED_TIMING['ice_s'] = round(time.time() - _t_ice, 2)\n"
    )
    timed_gl = (
        "            _t_gl = time.time()\n"
        + gl_call +
        "            _UNIFIED_TIMING['gl_s'] = round(time.time() - _t_gl, 2)\n"
    )
    body = body.replace(ice_call, timed_ice, 1).replace(gl_call, timed_gl, 1)
    unchanged = (
        "                if _mid not in _eligible_mids:\n"
        "                    _new_preds.append(str(getattr(_row, _col)))\n"
        "                    continue\n"
    )
    body = body.replace(reject, unchanged + reject, 1)
    body = body.replace(write, "            if _n_reranked:\n" + indent(write, '    '), 1)
    body += (
        "            _UNIFIED_META['terminal_reranked'] = int(_n_reranked)\n"
        "            _UNIFIED_META['terminal_r1_swaps'] = int(_n_r1_moved)\n"
        "            _UNIFIED_META['terminal_ice_scored_mids'] = int(sum(bool(v) for v in _ice_out.values()))\n"
        "            _UNIFIED_META['terminal_gl_scored_mids'] = int(sum(bool(v) for v in _gl_out.values()))\n"
    )

    gate_block = (
        "            _parent_items = _ice_fuse.build_ice_input(_test_df, _cands_by_mid, covered_only=True)\n"
        "            _diag_hna, _diag_hna_rej = unified_gate_requests(_parent_items, 'timstof_h_na')\n"
        "            _diag_mh, _diag_mh_rej = unified_gate_requests(_parent_items, 'timstof_mh')\n"
        "            _items, _gate_rejected = unified_gate_requests(_parent_items, ICEGL_GATE_MODE)\n"
        "            _eligible_mids = {item['mid'] for item in _items}\n"
        "            _UNIFIED_META['icegl_gate_mode'] = ICEGL_GATE_MODE\n"
        "            _UNIFIED_META['terminal_parent_requests'] = len(_parent_items)\n"
        "            _UNIFIED_META['terminal_eligible_requests'] = len(_items)\n"
        "            _UNIFIED_META['terminal_rejected_reasons'] = _gate_rejected\n"
        "            _UNIFIED_META['terminal_gate_audit'] = {\n"
        "                'timstof_h_na_eligible': len(_diag_hna), 'timstof_h_na_rejected': _diag_hna_rej,\n"
        "                'timstof_mh_eligible': len(_diag_mh), 'timstof_mh_rejected': _diag_mh_rej,\n"
        "            }\n"
        "            print('[terminal-gate]', dict(mode=ICEGL_GATE_MODE, parent_requests=len(_parent_items),\n"
        "                  eligible=len(_items), reject_reasons=_gate_rejected,\n"
        "                  timstof_h_na_eligible=len(_diag_hna), timstof_mh_eligible=len(_diag_mh)), flush=True)\n"
        "            if _items:\n"
    )

    preseed_helpers = physical.installer()
    prelude = (
        f"import glob, os, subprocess, sys\n"
        f"ICEGL_GATE_MODE = {gate_mode!r}\n"
        f"_UNIFIED_TIMING = globals().setdefault('_UNIFIED_TIMING', {{}})\n"
        f"_UNIFIED_META = globals().setdefault('_UNIFIED_META', {{}})\n\n"
        + preseed_helpers + '\n\n'
        + getsource(unified_scan_reason) + '\n\n'
        + getsource(unified_gate_requests) + '\n\n'
    )
    # In non-rerun smoke mode, do not silently swallow ICE+GL failures
    tail_fallback = (
        "except Exception as _e:\n"
        "    print(f\"ICE+GL fallback (non-fatal): {_e}\", flush=True)"
    )
    strict_fallback = (
        "except Exception as _e:\n"
        "    import traceback; traceback.print_exc()\n"
        "    if not bool(globals().get('IS_RERUN', False)) and not bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')):\n"
        "        raise\n"
        "    print(f\"ICE+GL fallback (non-fatal in rerun): {_e}\", flush=True)"
    )
    patched = prelude + original_text[:start] + gate_block + indent(body, '    ') + original_text[stop:]
    patched = replace_once(patched, tail_fallback, strict_fallback)
    patched += "\n_UNIFIED_TIMING['terminal_cell_s'] = round(time.time() - _t0_fwd, 2)\n"
    compile(patched, 'unified_terminal_cell', 'exec')
    return patched


def build_verification_cell(commit_mode: str, gate_mode: str, ps_mode: str):
    code = f"""# ===== Unified Execution Audit: RDKit 2026.03.3 Uniqueness, ICE+GL/PS Health, and Timing Extrapolation =====
import hashlib as _hl, json as _json, os as _os, time as _time
from pathlib import Path as _Path
import pandas as _pd
from rdkit import Chem as _Chem, RDLogger as _RDLogger, rdBase as _rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize as _rdMolStandardize

_RDLogger.DisableLog('rdApp.*')
_t_audit = _time.time()
_root = _Path('/kaggle/working')
_sub_path = _root / 'submission.csv'
_sub = _pd.read_csv(_sub_path, dtype=str, keep_default_na=False)
_expected_ids = list(globals().get('SAMPLE_IDS', []))
if _expected_ids and _sub['molecule_id'].tolist() != _expected_ids:
    raise ValueError('submission.csv molecule_id ordering differs from sample_submission.csv')
if list(_sub.columns) != ['molecule_id', 'smiles'] or _sub['molecule_id'].duplicated().any():
    raise ValueError('Invalid submission.csv schema or duplicate molecule_id')

_rdkit_ver = _rdBase.rdkitVersion
if _rdkit_ver != '2026.03.3':
    raise ValueError(f'Expected main environment RDKit 2026.03.3, got {{_rdkit_ver}}')

_taut = _rdMolStandardize.TautomerEnumerator()
_canon_cache = {{}}
def _metric_ik14(smi):
    if smi not in _canon_cache:
        mol = _Chem.MolFromSmiles(smi)
        if mol is None:
            _canon_cache[smi] = None
        else:
            _Chem.RemoveStereochemistry(mol)
            try:
                mol = _taut.Canonicalize(mol)
            except Exception:
                pass
            _canon_cache[smi] = _Chem.MolToInchiKey(mol)[:14] or None
    return _canon_cache[smi]

_bad_width = 0
_invalid_smiles = 0
_rows_with_dup_ik14 = 0
_total_dup_slots = 0
_min_len, _max_len = 999, 0
_dedup_fixed_rows = 0
_clean_smiles = []
for _mid, _raw in zip(_sub['molecule_id'], _sub['smiles']):
    _cands = [s for s in _raw.split(';') if s]
    _min_len = min(_min_len, len(_cands))
    _max_len = max(_max_len, len(_cands))
    if not (1 <= len(_cands) <= 25):
        _bad_width += 1
    _seen = set()
    _unique_cands = []
    _row_dups = 0
    for _s in _cands:
        _k = _metric_ik14(_s)
        if _k is None:
            _invalid_smiles += 1
            continue
        if _k in _seen:
            _row_dups += 1
        else:
            _seen.add(_k)
            _unique_cands.append(_s)
    if _row_dups:
        _rows_with_dup_ik14 += 1
        _total_dup_slots += _row_dups
        _dedup_fixed_rows += 1
    _clean_smiles.append(';'.join(_unique_cands[:25] or _cands[:1]))

if _dedup_fixed_rows:
    _sub['smiles'] = _clean_smiles
    _sub.to_csv(_sub_path, index=False)
    print(f'[audit] deduplicated {{_dedup_fixed_rows}} rows ({{_total_dup_slots}} duplicate canonical IK14 slots) under RDKit 2026.03.3', flush=True)

_ice_meta = _json.loads((_root / 'ice_work/ice_out.json.meta.json').read_bytes()) if (_root / 'ice_work/ice_out.json.meta.json').is_file() else None
_gl_meta = _json.loads((_root / 'gl_work/gl_out.json.meta.json').read_bytes()) if (_root / 'gl_work/gl_out.json.meta.json').is_file() else None
_vt_multi = _json.loads((_root / 'vt_parent_multirebuilt.json').read_bytes()) if (_root / 'vt_parent_multirebuilt.json').is_file() else None
_exec_rcpt = _json.loads((_root / 'execution_receipt.json').read_bytes()) if (_root / 'execution_receipt.json').is_file() else None

_timing = dict(globals().get('_UNIFIED_TIMING', {{}}))
_timing['audit_s'] = round(_time.time() - _t_audit, 2)
_timing['total_session_s'] = round(_time.time() - float(globals().get('NB_T0', _time.time())), 2)

_meta = dict(globals().get('_UNIFIED_META', {{}}))
_is_rerun = bool(_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))

# Extrapolate 400 hidden molecules runtime from observed smoke rates (conservative upper bound)
_smoke_n = max(1, int(_meta.get('vt_queries_scored', 12)))
_scale = 400.0 / _smoke_n if not _is_rerun else 1.0
_ice_n = int((_ice_meta or {{}}).get('n_mols_scored', 0))
_gl_n = int((_gl_meta or {{}}).get('n_mols_scored', 0))
_ice_s_per_mol = (float(_ice_meta.get('seconds', 0.0)) / _ice_n) if (_ice_meta and _ice_n > 0) else 0.0
_gl_s_per_mol = (float(_gl_meta.get('seconds', 0.0)) / _gl_n) if (_gl_meta and _gl_n > 0) else 0.0
_vt_runner_s = float(_timing.get('vt_runner_s', 0.0))
_extrap = {{
    'observed_smoke_mols': _smoke_n,
    'ice_s_per_mol': round(_ice_s_per_mol, 3),
    'gl_s_per_mol': round(_gl_s_per_mol, 3),
    'extrap_400_ice_gl_min': round((_ice_s_per_mol + _gl_s_per_mol) * 400.0 / 60.0, 2),
    'extrap_400_vt_ps_min': round(_vt_runner_s * _scale / 60.0, 2),
    'historical_v80_base_400_hours': 4.8,
    'extrap_400_total_hours': round(4.8 + (_vt_runner_s * _scale + (_ice_s_per_mol + _gl_s_per_mol) * 400.0) / 3600.0, 2),
}}

_report = {{
    'status': 'verified_unified',
    'commit_mode_configured': {commit_mode!r},
    'gate_mode_configured': {gate_mode!r},
    'ps_mode_configured': {ps_mode!r},
    'is_rerun': _is_rerun,
    'rdkit_main_version': _rdkit_ver,
    'submission': {{
        'rows': int(len(_sub)),
        'sha256': _hl.sha256(_sub_path.read_bytes()).hexdigest(),
        'min_candidates': int(_min_len),
        'max_candidates': int(_max_len),
        'bad_width_rows': int(_bad_width),
        'invalid_smiles': int(_invalid_smiles),
        'pre_audit_rows_with_dup_ik14': int(_rows_with_dup_ik14),
        'post_audit_dedup_fixed_rows': int(_dedup_fixed_rows),
    }},
    'meta': _meta,
    'timing': _timing,
    'extrapolation_400': _extrap,
    'vt_parent_multirebuilt': _vt_multi,
    'ice_meta': _ice_meta,
    'gl_meta': _gl_meta,
    'execution_receipt': _exec_rcpt,
}}

if not _is_rerun and {commit_mode!r} == 'smoke':
    assert _bad_width == 0 and _invalid_smiles == 0, _report['submission']
    assert _meta.get('vt_ps_positive_queries', 0) >= 1, 'Expected non-zero PS evidence in smoke'
    if _meta.get('terminal_eligible_requests', 0) > 0:
        assert _ice_meta and _ice_meta.get('n_mols_scored', 0) > 0 and not _ice_meta.get('errors'), _ice_meta
        assert _gl_meta and _gl_meta.get('n_mols_scored', 0) > 0 and not _gl_meta.get('errors'), _gl_meta
        assert _ice_meta.get('rdkit') == '2025.03.6' and _gl_meta.get('rdkit') == '2025.03.6'

(_root / {REPORT_FILE!r}).write_text(_json.dumps(_report, indent=2, allow_nan=False) + '\\n')
print('[unified-audit]', _json.dumps(_report, allow_nan=False), flush=True)
"""
    compile(code, 'unified_audit_cell', 'exec')
    return code


def build(
    out: Path,
    source: Path,
    metadata: Path,
    parent_parallel: Path,
    owner: str = DEFAULT_OWNER,
    commit_mode: str = 'fast',
    gate_mode: str = 'all',
    ps_mode: str = 'rebuilt',
    slug: str | None = None,
):
    if commit_mode not in ('fast', 'smoke'):
        raise ValueError(f'Unsupported commit_mode: {commit_mode}')
    if gate_mode not in GATE_MODES:
        raise ValueError(f'Unsupported gate_mode: {gate_mode}')
    if ps_mode not in PS_MODES:
        raise ValueError(f'Unsupported ps_mode: {ps_mode}')

    exact, datasets, checkpoint = producer.provenance()
    declared = exact['configuration']
    author_metadata = json.loads(metadata.read_bytes())
    for name in ('dataset_sources', 'kernel_sources', 'competition_sources', 'docker_image', 'machine_shape'):
        if author_metadata[name] != declared[name]:
            raise ValueError(f'Changed original Exp355 mount or runtime declaration: {name}')
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != producer.AUTHOR_SHA or author_metadata['id'] != producer.AUTHOR.rsplit('/', 1)[0]:
        raise ValueError('Expected the exact published Exp355 v1 notebook')

    modules_zlib_b64, module_sha256 = extract_parent_parallel_modules(parent_parallel)

    book = json.loads(raw)
    cells = book['cells']
    if sum(cell['cell_type'] == 'code' for cell in cells) != 26:
        raise ValueError('Unexpected Exp355 executable cell sequence')

    # Verify Cell 10 still prefers original producer
    setup = ''.join(cells[10]['source'])
    if ("_own = [h for h in _hits if 'scorer-train-v80' in str(h)]" not in setup
            or "_hits = _own or [h for h in _hits if 'casmi-scorer-x1full' not in str(h) and 'casmi26-scorer-v2-model' not in str(h)]" not in setup):
        raise ValueError('Primary scorer discovery changed')

    changed_cells = []
    if commit_mode == 'smoke':
        mode_src = ''.join(cells[3]['source'])
        cells[3]['source'] = replace_once(mode_src, "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'").splitlines(keepends=True)
        changed_cells.append(3)

    # Replace Cell 27 with Unified PS + VT Checkpoint Fallback + Producer SHA256 Check
    vt_code = build_vt_cell(checkpoint, modules_zlib_b64, ps_mode)
    cells[VT_CELL_INDEX]['source'] = vt_code.splitlines(keepends=True)
    changed_cells.append(VT_CELL_INDEX)

    # Patch Cell 29 with defensive cp313 preseed + configurable gate_mode + timing
    term_code = patch_terminal_cell(''.join(cells[TERMINAL_CELL_INDEX]['source']), gate_mode)
    cells[TERMINAL_CELL_INDEX]['source'] = term_code.splitlines(keepends=True)
    changed_cells.append(TERMINAL_CELL_INDEX)

    # Append Cell 30 for RDKit 2026.03.3 uniqueness + timing extrapolation audit
    audit_code = build_verification_cell(commit_mode, gate_mode, ps_mode)
    cells.append(dict(
        id='unified-audit-cell',
        cell_type='code',
        metadata={},
        outputs=[],
        execution_count=None,
        source=audit_code.splitlines(keepends=True),
    ))
    changed_cells.append(len(cells) - 1)

    for index, cell in enumerate(cells):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}:{index}', 'exec')
            cell.update(execution_count=None, outputs=[])

    payload = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(payload) >= 1_000_000:
        raise ValueError(f'Unified notebook exceeds Kaggle 1 MB limit: {len(payload)} bytes')

    final_datasets = list(datasets)
    if ps_mode == 'vtpid' and VTPID_DATASET not in final_datasets:
        final_datasets.append(VTPID_DATASET)

    default_slug = SMOKE_SLUG if commit_mode == 'smoke' else (
        SLUG if gate_mode == 'all' else f'{SLUG}-{gate_mode.replace("_", "-")}'
    )
    target_slug = slug or default_slug
    meta = dict(
        id=f'{owner}/{target_slug}',
        title=target_slug,
        code_file='experiment.ipynb',
        language='python',
        kernel_type='notebook',
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        competition_sources=declared['competition_sources'],
        dataset_sources=final_datasets,
        kernel_sources=[producer.PRODUCER],
        machine_shape=declared['machine_shape'],
        docker_image=declared['docker_image'],
    )
    return write_package(out, meta, payload, dict(
        device='NvidiaTeslaT4',
        notebook_bytes=len(payload),
        commit_mode=commit_mode,
        gate_mode=gate_mode,
        ps_mode=ps_mode,
        published_parent_index_used=(ps_mode == 'vtpid'),
        source_ref=producer.AUTHOR,
        source_sha256=producer.AUTHOR_SHA,
        parent_parallel_sha256=PARENT_PARALLEL_SHA,
        vt_module_sha256=module_sha256,
        producer_ref=producer.PRODUCER,
        producer_checkpoint=checkpoint,
        removed_dataset=producer.REMOVED + '/1',
        preserved_vt_weights=[0.125, 0.375, 0.15],
        vt_checkpoint_fallback=list(CHECKPOINTS),
        altered_cell_indices=changed_cells,
        image=declared['docker_image'],
        dataset_sources=final_datasets,
        outputs=['submission.csv', REPORT_FILE],
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument(
        '--source',
        type=Path,
        default=Path('/private/tmp/enveda-exp355-exact-zhuating-1201y/casmi26-exp355-0511-icegl-only.ipynb'),
    )
    parser.add_argument(
        '--metadata',
        type=Path,
        default=Path('/private/tmp/enveda-exp355-author-metadata-1201y.json'),
    )
    parser.add_argument(
        '--parent-parallel',
        type=Path,
        default=Path('/private/tmp/subA_parent_parallel/enveda-075-v80-parent-parallel.ipynb'),
    )
    parser.add_argument('--owner', default=DEFAULT_OWNER, choices=('qingyu1232', 'ccjjllt', 'zhuating', 'jiyujia'))
    parser.add_argument('--commit-mode', default='fast', choices=('fast', 'smoke'))
    parser.add_argument('--gate-mode', default='all', choices=GATE_MODES)
    parser.add_argument('--ps-mode', default='rebuilt', choices=PS_MODES)
    parser.add_argument('--slug')
    print(json.dumps(build(**vars(parser.parse_args())), indent=2, ensure_ascii=False, allow_nan=False))
