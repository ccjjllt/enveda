"""Run label-free 4-panel blind replay and detached CPU grading for Unified PS + VTchk + Exp355.

Panels (all 4 frozen source-held archives accessible under qingyu1232):
  - pluskal64 (64 cases / 128 scans, Orbitrap [M+H]+)
  - e180121   (121 cases / 299 scans, timsTOF [M+H]+ 20/40/60 eV)
  - e18096    (96 cases / 241 scans, timsTOF [M+H]+ 20/40/60 eV)
  - riken80   (80 cases / 80 scans, Q-TOF [M+H]+)

Arms evaluated with zero label leakage (digest-only orders exported from blind T4 job):
  stock, pre_vt, vtchk, ps, ps_vtchk,
  exp355_all, exp355_timstof_h_na,
  vtchk_exp355_all, vtchk_exp355_timstof_h_na,
  unified_all, unified_timstof_h_na
"""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import mb110_v80_first_formula_physics as physical
from pluskal_v80_acquisition_archive import write_package
import production_exp355_producer_alias as producer
import production_unified_ps_vtchk_exp355 as unified_prod
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'qingyu1232'
BLIND_SLUG = 'enveda-075-unified-4panel-blind'
GRADE_SLUG = 'enveda-075-unified-4panel-grade'
SEAL = 'unified_4panel_blind_seal.json'
ORDERS = 'unified_4panel_blind_orders.json'
RESULT = 'unified_4panel_grade.json'

TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
INDEX_SHA = '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'
COMPACT_DATASET = 'aryanawasthiteykik/casmi26-e180-not-in-train/2'
COMPACT_SHA = '2d55c117a5a8caf90e2cb660881a9dd361ba6ee378c3fae50e43ed339277c50a'
PRODUCER_REF = producer.PRODUCER
PRODUCER_BYTES = 11872818
PRODUCER_SHA = 'c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46'
GPU_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'

ARMS = (
    'stock', 'pre_vt', 'vtchk', 'ps', 'ps_vtchk',
    'exp355_all', 'exp355_timstof_h_na',
    'vtchk_exp355_all', 'vtchk_exp355_timstof_h_na',
    'unified_all', 'unified_timstof_h_na',
)
VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}
CHECKPOINTS = ('uniq', 'npx', 'e180x')

PANELS = {
    'pluskal64': dict(
        archive_ref='qingyu1232/enveda-075-pluskal-v80-source-held/1',
        bridge_ref='qingyu1232/enveda-075-pluskal-v80-acquisition-bridge/1',
        excluded_sources=('pluskal',),
        cases=64,
        scans=128,
        expected_stock_mrr=0.8227251405750047,
        expected_stock_cutoffs=(51, 54, 59),
        expected_vtchk_mrr=0.8277407120732528,
        expected_vtchk_cutoffs=(51, 54, 64),
        truth_source='train_pluskal',
    ),
    'e180121': dict(
        archive_ref='zhuating/enveda-075-e180121-v80-source-held/1',
        bridge_ref=None,
        excluded_sources=('enveda180',),
        cases=121,
        scans=299,
        expected_stock_mrr=0.6984893813041602,
        expected_stock_cutoffs=(74, 97, 106),
        truth_source='compact_e180',
    ),
    'e18096': dict(
        archive_ref='ccjjllt/enveda-075-e18096-v80-source-held/1',
        bridge_ref=None,
        excluded_sources=('enveda180',),
        cases=96,
        scans=241,
        expected_stock_mrr=0.6850658022533023,
        expected_stock_cutoffs=(56, 76, 82),
        truth_source='compact_e180',
    ),
    'riken80': dict(
        archive_ref='jiyujia/enveda-075-riken-pc-guard-v80-archive/1',
        bridge_ref='jiyujia/enveda-075-riken-pc-guard-acquisition-bridge/2',
        excluded_sources=('riken', 'nist'),
        cases=80,
        scans=80,
        expected_stock_mrr=0.7632261488511489,
        expected_stock_cutoffs=(51, 71, 77),
        truth_source='train_riken',
    ),
}

BLIND_DATASETS = (
    'metric/rdkit-2026-3-3-wheel/1',
    'dmitriigluzdov/casmi26-natural-product-panel-benchmark/10',
    'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
    'dmitriigluzdov/casmi26-fold-safe-fpnet/5',
    'ishankarnick/casmi-scorer-x1full/1',
    'ishankarnick/casmi26-vt0/1',
    'ishankarnick/casmi26-vtlp/2',
    'ishankarnick/casmi26-vtpid/1',
    'ahmedberatozer/casmi26-iceberg/1',
    'ahmedberatozer/casmi26-glacier/1',
)


def extract_vt_modules_for_eval(parent_parallel_nb: Path):
    raw = parent_parallel_nb.read_bytes()
    if sha256(raw).hexdigest() != unified_prod.PARENT_PARALLEL_SHA:
        raise ValueError('Expected verified parent-parallel notebook')
    book = json.loads(raw)
    cell = ''.join(book['cells'][30]['source'])
    (node,) = (
        stmt.value for stmt in ast.parse(cell).body
        if isinstance(stmt, ast.Assign)
        and any(getattr(t, 'id', '') == '_VT_FILES' for t in stmt.targets)
    )
    encoded = ast.literal_eval(node)
    keep = ('vt_core.py', 'vt_runner.py', 'vt_kit_features.py', 'vt_kit_model.py')
    packed = {}
    for name in keep:
        content = base64.b64decode(encoded[name], validate=True)
        if name == 'vt_runner.py':
            anchor = b'            nre = top_moved = 0\n'
            trace = (
                b'            eligible = sum(int(fpk is not None and bool(KREC.get(mid)) and sum(okf) >= 2)\n'
                b'                           for mid, (fpk, okf) in NF.items())\n'
                b"            print(f'VT audit neural eligibility {eligible}/{len(res)}', flush=True)\n"
            )
            if content.count(anchor) != 1:
                raise ValueError('Unexpected vt_runner anchor')
            content = content.replace(anchor, trace + anchor, 1)
        compile(content, name, 'exec')
        packed[name] = base64.b64encode(zlib.compress(content, 9)).decode('ascii')
    return packed


def find_single(inputs, pattern, mount, exclude=None):
    slug = mount.split('/')[1] if '/' in mount else mount
    hits = {
        p.resolve() for p in inputs.glob(f'**/{pattern}')
        if slug.casefold() in {part.casefold() for part in p.parts}
        and (not exclude or exclude.casefold() not in {part.casefold() for part in p.parts})
    }
    if len(hits) != 1:
        raise ValueError(f'Expected 1 {pattern} in {mount}, found {len(hits)}: {sorted(hits)}')
    return hits.pop()


def read_csv_rankings(path):
    import csv
    out = {}
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['molecule_id', 'smiles']:
            raise ValueError(f'Unexpected CSV header in {path}')
        for row in reader:
            mid = str(row['molecule_id'])
            out[mid] = [s for s in row['smiles'].split(';') if s][:25]
    return out


def query_parquet_from_ice_in(ice_in_path, dest_parquet, expected_cases, expected_scans):
    import pandas as pd

    items = json.loads(ice_in_path.read_bytes())
    rows = []
    for item in items:
        mid = str(item['mid'])
        for idx, scan in enumerate(item['spectra'], 1):
            rows.append(dict(
                molecule_id=mid,
                spectrum_id=f'{mid}_{idx:02d}',
                ms2_mzs=list(scan['mz']),
                ms2_normalized_intensities=list(scan['it']),
                base_peak_intensity=1.0,
                adduct=str(scan['adduct']),
                ionization_mode=str(scan['mode']),
                instrument_type=str(scan['instrument']),
                precursor_mz=float(scan['prec']),
                collision_energy_orig=str(scan.get('ce_orig') or ''),
                collision_energy_ev=list(scan.get('ce_ev') or []),
                collision_energy_orig_units=str(scan.get('ce_units') or ''),
            ))
    df = pd.DataFrame(rows)
    if df['molecule_id'].nunique() != expected_cases or len(df) != expected_scans:
        raise ValueError(
            f'Reconstructed query mismatch for {ice_in_path}: '
            f'cases={df["molecule_id"].nunique()} (exp {expected_cases}), scans={len(df)} (exp {expected_scans})'
        )
    df.to_parquet(dest_parquet, index=False)
    return df


def make_masked_train(work_dir, query_parquet, excluded_sources, mask_code, train_path, index_path):
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / 'test.parquet').symlink_to(query_parquet)
    (work_dir / 'mask.json').write_text(json.dumps(dict(
        keys=[], scaffolds=[], sources=list(excluded_sources), block_acyclic=False,
    )))
    ns = dict(parent_mask_root=work_dir)
    exec(compile(mask_code, 'reference_mask.py', 'exec'), ns)
    stats = ns['filter_train'](train_path, index_path)
    if not stats.get('retained'):
        raise ValueError(f'Empty masked train for {excluded_sources}')
    return work_dir / 'train.parquet', stats


def run_vt_ps(work_dir, module_dir, args_tuple, query_parquet, pre_vt_csv, settings, panel_name):
    out_json = work_dir / f'{panel_name}_vt_ps.json'
    log_path = work_dir / f'{panel_name}_vt_ps.log'
    cmd = [
        sys.executable, str(module_dir / 'vt_runner.py'),
        *map(str, args_tuple), str(query_parquet), str(out_json),
        str(os.cpu_count() or 4), json.dumps(settings), str(pre_vt_csv),
    ]
    with log_path.open('w') as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, check=False, timeout=5400)
    text = log_path.read_text(errors='replace')
    print(f'=== [{panel_name}] vt_runner log ===\n{text}', flush=True)
    elig = re.search(r'^VT audit neural eligibility (\d+)/(\d+)$', text, re.M)
    execd = re.search(r'^neural rerank (\d+)/(\d+) molecules, top-1 changed \d+, 3 scorers, \d+s on cpu$', text, re.M)
    done = re.search(r'^vt_runner done (\d+) failed 0 window ', text, re.M)
    if (proc.returncode or 'NEURAL RERANK FAILED' in text or 'PARENT SPECTRA FAILED' in text
            or not (elig and execd and done) or elig.groups() != execd.groups()
            or not re.search(r'parent-spectrum evidence non-zero for [1-9]\d*/', text)):
        raise ValueError(f'VT PS runner failed health checks on {panel_name}')
    records = json.loads(out_json.read_bytes())
    return records


def id_digest(identity):
    if identity is None:
        return sha256(b'__none__').hexdigest()
    return sha256(json.dumps(list(identity), separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def run_blind(vt_modules_zlib, mask_code):
    import pandas as pd
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import torch

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError(f'Expected RDKit 2026.03.3, got {rdBase.rdkitVersion}')
    RDLogger.DisableLog('rdApp.*')
    t_start = time.time()

    train_path = checked(find_single(inputs, 'train.parquet', 'enveda-CASMI26-molecule-id-mass-spectra'), TRAIN_SHA)
    index_path = checked(
        find_single(inputs, 'casmi26-identity-disjoint-validation-folds/**/structures.parquet',
                    'casmi26-natural-product-panel-benchmark'),
        INDEX_SHA,
    )
    repro = 'casmi26-attributed-v4g-reproduction-assets'
    v3code = find_single(inputs, 'casmi26-v3-models/**/casmi/engine.py', repro).parent.parent
    v3mod = find_single(inputs, 'casmi26-v3-models/**/ranker_0.pkl', repro).parent
    pool_dir = find_single(inputs, 'pool_meta.parquet', repro).parent
    vt0_dir = find_single(inputs, 'vt_tfmask.npy', 'casmi26-vt0').parent
    fold0 = find_single(inputs, 'fpnet_fold0.pt', 'casmi26-fold-safe-fpnet')
    lp_path = str(find_single(inputs, 'vt_lp_e1.npy', 'casmi26-vtlp'))
    vtpid_path = str(find_single(inputs, 'vt_pid.npy', 'casmi26-vtpid'))
    x1full_pt = str(find_single(inputs, 'final_model.pt', 'casmi-scorer-x1full'))
    producer_pt = find_single(inputs, 'casmi_spectrum_model_ours_v80/final_model.pt', 'casmi26-scorer-train-v80')
    if (producer_pt.stat().st_size, digest(producer_pt)) != (PRODUCER_BYTES, PRODUCER_SHA):
        raise ValueError('Producer checkpoint SHA256 mismatch')
    print('[blind] verified producer checkpoint SHA256', PRODUCER_SHA, flush=True)

    ice_pkg = str(find_single(inputs, 'fuse.py', 'casmi26-iceberg', exclude=repro).parent)
    gl_pkg = str(find_single(inputs, 'gl_runner.py', 'casmi26-glacier', exclude=repro).parent)
    sys.path.insert(0, gl_pkg)
    sys.path.insert(0, ice_pkg)
    import fuse as ice_fuse
    import gl_fuse

    # Pre-seed cp313 RDKit 2025.3.6 into /kaggle/working/ice_site once
    site_dir = str(out / 'ice_site')
    _claw_preseed_site(ice_pkg, site_dir)

    # Materialize verified Ishan VT modules
    mod_dir = out / 'vt_eval_modules'
    mod_dir.mkdir(exist_ok=True)
    for name, zblob in vt_modules_zlib.items():
        (mod_dir / name).write_bytes(zlib.decompress(base64.b64decode(zblob)))
    if str(mod_dir) not in sys.path:
        sys.path.insert(0, str(mod_dir))
    import vt_core

    identify = identity_function()
    neural_cfg = [[str(producer_pt), 0.125], [x1full_pt, 0.375], [str(producer_pt), 0.15]]
    base_vt_cfg = dict(BUDGET_S=4800, NEURAL=neural_cfg, W_TF=0, W_NP=0, W_LP=0.25, LP_PATH=lp_path)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[blind] ICE+GL execution device={dev}', flush=True)

    ledger = {}
    panel_reports = {}

    for pname, spec in PANELS.items():
        tp0 = time.time()
        archive_root = find_single(inputs, 'pc_guard_blind_seal.json', spec['archive_ref']).parent
        gpu_arc = json.loads((archive_root / 'pc_guard_gpu_archive.json').read_bytes())
        hashes = gpu_arc['hashes']

        before = read_csv_rankings(archive_root / 'submission_before_vt.csv')
        stock = read_csv_rankings(archive_root / 'koushik_stock.csv')
        pre_apex = read_csv_rankings(archive_root / 'submission_pre_apex_extlib.csv')
        archived_vt = json.loads((archive_root / 'vt_lists.json').read_bytes())
        route_doc = json.loads((archive_root / 'pc_guard_vt_route.json').read_bytes())
        actions_doc = json.loads((archive_root / 'pc_guard_blind_actions.json').read_bytes())
        active = set(route_doc['active'])

        # Verify stock exact parity against archived koushik_stock.csv
        strong = {}
        for mid, slate in before.items():
            lm = actions_doc[mid]['library_max']
            strong[mid] = (lm is not None and isfinite(lm) and lm >= 0.825)
            rec = archived_vt.get(mid)
            rebuilt_stock = vt_core.merge(slate, rec, VT_RULE) if (mid in active and rec is not None) else slate
            if rebuilt_stock != stock[mid]:
                raise ValueError(f'Stock parity failed on {pname}/{mid}')

        # Determine VT checkpoint fallback comparator (exact same precedence as 59183192)
        backups = {}
        for stage in CHECKPOINTS:
            cname = f'submission_pre_{stage}.csv'
            if (archive_root / cname).is_file():
                backups[stage] = read_csv_rankings(archive_root / cname)
        first_ckpt = next(iter(backups), None)
        fallback_ckpt = backups[first_ckpt] if first_ckpt else before

        # Prepare label-free query parquet for this panel
        with TemporaryDirectory(prefix=f'unified-{pname}-') as tmp:
            work = Path(tmp)
            if spec['bridge_ref'] is not None:
                query_pq = find_single(inputs, 'test.parquet', spec['bridge_ref'])
                test_df = pd.read_parquet(query_pq)
            else:
                query_pq = work / 'reconstructed_test.parquet'
                test_df = query_parquet_from_ice_in(
                    archive_root / 'ice_work/ice_in.json', query_pq, spec['cases'], spec['scans'],
                )

            masked_train, mask_stats = make_masked_train(
                work / 'masked', query_pq, spec['excluded_sources'], mask_code, train_path, index_path,
            )
            ps_cfg = dict(
                base_vt_cfg,
                PS=dict(pid=vtpid_path, train=str(masked_train), w=1.0, minm=4, gate=False, loud=True),
            )
            ps_records = run_vt_ps(
                work, mod_dir, (v3code, v3mod, pool_dir, vt0_dir, fold0),
                query_pq, archive_root / 'submission_before_vt.csv', ps_cfg, pname,
            )

            # Build the 4 pre-terminal slates per molecule
            pre_slates = {arm: {} for arm in ('stock', 'pre_vt', 'vtchk', 'ps', 'ps_vtchk')}
            route_stats = Counter()
            for mid in sorted(stock):
                orig = stock[mid]
                b_slate = before[mid]
                r_stock = mid in active
                r_vtchk = strong[mid] or (pre_apex[mid][0] != fallback_ckpt[mid][0])
                route_stats['stock_routed'] += int(r_stock)
                route_stats['vtchk_routed'] += int(r_vtchk)
                route_stats['route_off'] += int(r_stock and not r_vtchk)
                route_stats['route_on'] += int(r_vtchk and not r_stock)

                def _apply(routed, rec_map):
                    if not routed:
                        cand = b_slate
                    else:
                        rec = rec_map.get(mid)
                        cand = vt_core.merge(b_slate, rec, VT_RULE) if rec is not None else orig
                    return cand if len(cand) == len(orig) else orig

                pre_slates['stock'][mid] = orig
                pre_slates['pre_vt'][mid] = b_slate if len(b_slate) == len(orig) else orig
                pre_slates['vtchk'][mid] = _apply(r_vtchk, archived_vt)
                pre_slates['ps'][mid] = _apply(r_stock, ps_records)
                pre_slates['ps_vtchk'][mid] = _apply(r_vtchk, ps_records)

            # Collect union of multi-isomer candidates across stock, vtchk, ps_vtchk for single CUDA pass
            formula_cache = {}
            def _fm(smi):
                if smi not in formula_cache:
                    m = Chem.MolFromSmiles(smi)
                    formula_cache[smi] = CalcMolFormula(m) if m is not None else ''
                return formula_cache[smi]

            union_cands = {}
            for mid in sorted(stock):
                pool_c = []
                seen_c = set()
                for arm in ('stock', 'vtchk', 'ps_vtchk'):
                    sl = pre_slates[arm][mid]
                    fms = [_fm(s) for s in sl]
                    for s in ice_fuse.ice_candidates(sl, fms, top_n=25):
                        if s not in seen_c:
                            seen_c.add(s)
                            pool_c.append(s)
                if pool_c:
                    union_cands[mid] = pool_c

            parent_items = ice_fuse.build_ice_input(test_df, union_cands, covered_only=True)
            hna_items, hna_rej = unified_gate_requests(parent_items, 'timstof_h_na')
            hna_mids = {it['mid'] for it in hna_items}
            all_mids = {it['mid'] for it in parent_items}

            # Reuse archived exact-spectra scores when present; run fresh forward on all missing/new candidates
            def _load_archived_lane(model_key):
                in_p = archive_root / f'{model_key}_work/{model_key}_in.json'
                out_p = archive_root / f'{model_key}_work/{model_key}_out.json'
                if not (in_p.is_file() and out_p.is_file()):
                    return {}, {}
                in_rows = {str(r['mid']): r.get('spectra') for r in json.loads(in_p.read_bytes())}
                out_rows = json.loads(out_p.read_bytes())
                return in_rows, out_rows

            cached_scores = {}
            pending_by_model = {}
            cache_stats = {}
            for mkey in ('ice', 'gl'):
                arc_in, arc_out = _load_archived_lane(mkey)
                c_map = {}
                pend = []
                n_hit = n_miss = 0
                for it in parent_items:
                    mid = str(it['mid'])
                    same_spec = (mid in arc_in and arc_in[mid] == it['spectra'])
                    arc_m = arc_out.get(mid, {}) if same_spec else {}
                    c_map[mid] = {}
                    miss_cands = []
                    for smi in it['cands']:
                        val = arc_m.get(smi)
                        if isinstance(val, (int, float)) and isfinite(val):
                            c_map[mid][smi] = float(val)
                            n_hit += 1
                        else:
                            miss_cands.append(smi)
                            n_miss += 1
                    if miss_cands:
                        pend.append(dict(mid=mid, cands=miss_cands, spectra=it['spectra']))
                cached_scores[mkey] = c_map
                pending_by_model[mkey] = pend
                cache_stats[mkey] = dict(cached_cands=n_hit, pending_cands=n_miss, pending_mols=len(pend))
            print(f'[blind] {pname} ICE+GL cache stats: {cache_stats}', flush=True)

            ice_work = work / f'{pname}_ice'
            gl_work = work / f'{pname}_gl'
            t_ice = time.time()
            fresh_ice = ice_fuse.run_ice(ice_pkg, pending_by_model['ice'], workdir=str(ice_work), device=dev, budget_s=7200.0, site=site_dir) if pending_by_model['ice'] else {}
            ice_s = round(time.time() - t_ice, 2)
            t_gl = time.time()
            fresh_gl = gl_fuse.run_gl(gl_pkg, pending_by_model['gl'], workdir=str(gl_work), device=dev, budget_s=7200.0, site=site_dir, wheels=os.path.join(ice_pkg, 'wheels')) if pending_by_model['gl'] else {}
            gl_s = round(time.time() - t_gl, 2)
            ice_meta = json.loads((ice_work / 'ice_out.json.meta.json').read_bytes()) if (ice_work / 'ice_out.json.meta.json').is_file() else {'status': 'all_cached'}
            gl_meta = json.loads((gl_work / 'gl_out.json.meta.json').read_bytes()) if (gl_work / 'gl_out.json.meta.json').is_file() else {'status': 'all_cached'}
            def _fatal_lane_errors(meta):
                errs = list(meta.get('errors') or [])
                return [e for e in errs if not str(e).startswith('smiles rejected')]

            if pending_by_model['ice'] and (
                ice_meta.get('status') != 'ok'
                or not ice_meta.get('n_mols_scored')
                or _fatal_lane_errors(ice_meta)
            ):
                raise ValueError(f'ICE fresh forward failed on {pname}: {ice_meta}')
            if pending_by_model['gl'] and (
                gl_meta.get('status') != 'ok'
                or not gl_meta.get('n_mols_scored')
                or _fatal_lane_errors(gl_meta)
            ):
                raise ValueError(f'GL fresh forward failed on {pname}: {gl_meta}')

            ice_out = {}
            gl_out = {}
            for it in parent_items:
                mid = str(it['mid'])
                ice_out[mid] = {**cached_scores['ice'].get(mid, {}), **{k: float(v) for k, v in fresh_ice.get(mid, {}).items() if isinstance(v, (int, float)) and isfinite(v)}}
                gl_out[mid] = {**cached_scores['gl'].get(mid, {}), **{k: float(v) for k, v in fresh_gl.get(mid, {}).items() if isinstance(v, (int, float)) and isfinite(v)}}

            def _rerank_slate(mid, slate, allowed_mids):
                if mid not in allowed_mids or len(slate) < 2:
                    return list(slate)
                fms = [_fm(s) for s in slate]
                base = [1.0 / (i + 1) for i in range(len(slate))]
                order = gl_fuse.rerank_multi(
                    slate, None, base, fms,
                    [ice_out.get(mid, {}), gl_out.get(mid, {})],
                    [0.5, 0.5], top_n=25, min_covered=2,
                )
                return [slate[i] for i in order]

            panel_ledger = {}
            arm_moves = Counter(dict.fromkeys(ARMS, 0))
            for mid in sorted(stock):
                arms_slates = {
                    'stock': pre_slates['stock'][mid],
                    'pre_vt': pre_slates['pre_vt'][mid],
                    'vtchk': pre_slates['vtchk'][mid],
                    'ps': pre_slates['ps'][mid],
                    'ps_vtchk': pre_slates['ps_vtchk'][mid],
                    'exp355_all': _rerank_slate(mid, pre_slates['stock'][mid], all_mids),
                    'exp355_timstof_h_na': _rerank_slate(mid, pre_slates['stock'][mid], hna_mids),
                    'vtchk_exp355_all': _rerank_slate(mid, pre_slates['vtchk'][mid], all_mids),
                    'vtchk_exp355_timstof_h_na': _rerank_slate(mid, pre_slates['vtchk'][mid], hna_mids),
                    'unified_all': _rerank_slate(mid, pre_slates['ps_vtchk'][mid], all_mids),
                    'unified_timstof_h_na': _rerank_slate(mid, pre_slates['ps_vtchk'][mid], hna_mids),
                }
                digests = {}
                for arm, sl in arms_slates.items():
                    ids = [id_digest(identify(s)) for s in sl]
                    if len(ids) != len(stock[mid]) or len(set(ids)) != len(ids):
                        raise ValueError(f'Invalid width or duplicate identity in {pname}/{mid}/{arm}')
                    digests[arm] = ids
                    arm_moves[arm] += int(ids != digests['stock'])
                panel_ledger[mid] = digests

            ledger[pname] = panel_ledger
            panel_reports[pname] = dict(
                cases=len(stock),
                scans=spec['scans'],
                stock_parity=True,
                authored_fallback_checkpoint=first_ckpt or 'terminal_pre_vt',
                available_backups=sorted(backups),
                route_stats=dict(route_stats),
                ps_positive_queries=sum(1 for d in ps_records.values() if any(float(x) > 0 for x in (d.get('ps') or ()))),
                mask_stats=mask_stats,
                terminal_all_eligible=len(all_mids),
                terminal_timstof_h_na_eligible=len(hna_mids),
                terminal_timstof_h_na_rejected=hna_rej,
                ice_gl_device=dev,
                ice_gl_cache_stats=cache_stats,
                ice_s=ice_s,
                gl_s=gl_s,
                ice_meta={k: ice_meta.get(k) for k in ('status', 'n_mols', 'n_mols_scored', 'n_cands', 'n_scored', 'rdkit', 'device', 'seconds')},
                gl_meta={k: gl_meta.get(k) for k in ('status', 'n_mols', 'n_mols_scored', 'n_cands', 'n_scored', 'rdkit', 'device', 'seconds')},
                arm_moves_vs_stock=dict(arm_moves),
                panel_total_s=round(time.time() - tp0, 2),
            )
            print(f'[blind] finished {pname} in {panel_reports[pname]["panel_total_s"]}s', flush=True)

    orders_bytes = (json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / ORDERS).write_bytes(orders_bytes)
    seal = dict(
        status='sealed',
        no_labels=True,
        competition_submission=False,
        individual_structures_exported=False,
        rdkit_version=rdBase.rdkitVersion,
        producer_ref=PRODUCER_REF,
        producer_checkpoint_sha256=PRODUCER_SHA,
        arms=list(ARMS),
        orders_sha256=sha256(orders_bytes).hexdigest(),
        total_seconds=round(time.time() - t_start, 2),
        panels=panel_reports,
    )
    seal_bytes = (json.dumps(seal, indent=2, allow_nan=False) + '\n').encode()
    (out / SEAL).write_bytes(seal_bytes)
    print(json.dumps(dict(seal_sha256=sha256(seal_bytes).hexdigest(), **seal), allow_nan=False), flush=True)


def peak_signature(precursor, mzs, intensities):
    import numpy as np
    mzs = np.asarray(mzs, dtype='<f8')
    intensities = np.asarray(intensities, dtype='<f8')
    if (not isfinite(precursor) or precursor <= 0 or mzs.ndim != 1 or mzs.shape != intensities.shape
            or len(mzs) < 3 or not np.isfinite(mzs).all() or not np.isfinite(intensities).all()):
        return None
    h = sha256(np.asarray(precursor, dtype='<f8').tobytes())
    h.update(mzs.tobytes())
    h.update(intensities.tobytes())
    return h.hexdigest()


def run_grade(blind_ref, blind_seal_sha):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.Scaffolds import MurckoScaffold as murcko

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError(f'Expected RDKit 2026.03.3, got {rdBase.rdkitVersion}')
    RDLogger.DisableLog('rdApp.*')

    seal_path = checked(find_single(inputs, SEAL, blind_ref), blind_seal_sha)
    seal = json.loads(seal_path.read_bytes())
    if seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission']:
        raise ValueError('Invalid blind seal')
    ledger = json.loads(checked(seal_path.with_name(ORDERS), seal['orders_sha256']).read_bytes())

    identify = identity_function()

    def generic_scaffold(smi):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return ''
        Chem.RemoveStereochemistry(m)
        c = murcko.GetScaffoldForMol(m)
        if not c.GetNumAtoms():
            return ''
        return Chem.MolToSmiles(murcko.MakeScaffoldGeneric(c), isomericSmiles=False)

    # Collect scan peak signatures for all 4 panels
    panel_sigs = {}
    compact_requested = set()
    train_requested = set()
    for pname, spec in PANELS.items():
        if spec['bridge_ref'] is not None:
            pq_path = find_single(inputs, 'test.parquet', spec['bridge_ref'])
            rows = pq.read_table(pq_path, columns=['molecule_id', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']).to_pylist()
            by_mid = defaultdict(list)
            for r in rows:
                sig = peak_signature(float(r['precursor_mz']), r['ms2_mzs'], r['ms2_normalized_intensities'])
                by_mid[str(r['molecule_id'])].append(sig)
        else:
            arc_root = find_single(inputs, 'pc_guard_blind_seal.json', spec['archive_ref']).parent
            items = json.loads((arc_root / 'ice_work/ice_in.json').read_bytes())
            by_mid = defaultdict(list)
            for it in items:
                for sc in it['spectra']:
                    sig = peak_signature(float(sc['prec']), sc['mz'], sc['it'])
                    by_mid[str(it['mid'])].append(sig)
        panel_sigs[pname] = dict(by_mid)
        for sigs in by_mid.values():
            if spec['truth_source'] == 'compact_e180':
                compact_requested.update(sigs)
            else:
                train_requested.update(sigs)

    # Resolve E180121 + E18096 from public compact table
    compact_matches = defaultdict(dict)
    if compact_requested:
        compact_path = checked(find_single(inputs, 'e180_not_in_train.parquet', COMPACT_DATASET), COMPACT_SHA)
        compact_tbl = pq.read_table(compact_path, columns=['adduct', 'mode', 'precursor_mz', 'mzs', 'intensities', 'smiles'])
        for row in compact_tbl.to_pylist():
            if row['adduct'] != '[M+H]+' or row['mode'] != 'positive':
                continue
            sig = peak_signature(float(row['precursor_mz']), row['mzs'], row['intensities'])
            if sig in compact_requested:
                ident = identify(row['smiles'])
                if ident is not None:
                    compact_matches[sig].setdefault(id_digest(ident), row['smiles'])

    # Resolve Pluskal64 + RIKEN80 from competition train.parquet (exact float64 peak signature match)
    train_matches = defaultdict(dict)
    if train_requested:
        train_path = checked(find_single(inputs, 'train.parquet', 'enveda-CASMI26-molecule-id-mass-spectra'), TRAIN_SHA)
        pf = pq.ParquetFile(train_path)
        for batch in pf.iter_batches(
            batch_size=32768,
            columns=['ingest_lib', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'normalized_smiles'],
        ):
            libs = batch.column('ingest_lib').to_pylist()
            adds = batch.column('adduct').to_pylist()
            precs = batch.column('precursor_mz').to_pylist()
            mzs = batch.column('ms2_mzs').to_pylist()
            its = batch.column('ms2_normalized_intensities').to_pylist()
            smis = batch.column('normalized_smiles').to_pylist()
            for lib, ad, pr, mz, it, smi in zip(libs, adds, precs, mzs, its, smis):
                lib_low = str(lib or '').casefold()
                if ad != '[M+H]+' or not (('pluskal' in lib_low) or ('riken' in lib_low)):
                    continue
                sig = peak_signature(float(pr), mz, it)
                if sig in train_requested:
                    ident = identify(smi)
                    if ident is not None:
                        train_matches[sig].setdefault(id_digest(ident), smi)

    # Score all 4 panels and enforce exact 1e-12 stock parity on every panel
    grade_panels = {}
    all_rows_pooled = []
    for pname, spec in PANELS.items():
        match_map = compact_matches if spec['truth_source'] == 'compact_e180' else train_matches
        orders = ledger[pname]
        by_mid = panel_sigs[pname]
        if set(orders) != set(by_mid) or len(orders) != spec['cases']:
            raise ValueError(f'Roster mismatch on {pname}')
        rows = []
        for mid in sorted(orders):
            sigs = by_mid[mid]
            common = set.intersection(*(set(match_map[s]) for s in sigs if s in match_map))
            if len(common) != 1:
                raise ValueError(f'Ambiguous or missing exact peak signature match on {pname}/{mid}: {len(common)}')
            target_digest = next(iter(common))
            smi = match_map[sigs[0]][target_digest]
            scaf = generic_scaffold(smi) or f'{pname}:{mid}'
            row = dict(molecule_id=f'{pname}:{mid}', scaffold=scaf)
            for arm in ARMS:
                ord_list = orders[mid][arm]
                row[arm] = next((i for i, d in enumerate(ord_list, 1) if d == target_digest), 0)
            rows.append(row)
        all_rows_pooled.extend(rows)

        # Verify exact 1e-12 parity against archived historical anchors
        stock_stats = summary(rows, 'stock', 'stock')
        stock_cut = tuple(stock_stats['cutoffs'][k]['count'] for k in (1, 5, 25))
        if abs(stock_stats['mrr25'] - spec['expected_stock_mrr']) > 1e-12 or stock_cut != spec['expected_stock_cutoffs']:
            raise ValueError(
                f'Stock parity failed on {pname}: got mrr={stock_stats["mrr25"]} cut={stock_cut}, '
                f'expected mrr={spec["expected_stock_mrr"]} cut={spec["expected_stock_cutoffs"]}'
            )
        if 'expected_vtchk_mrr' in spec:
            vtchk_stats = summary(rows, 'vtchk', 'stock')
            vtchk_cut = tuple(vtchk_stats['cutoffs'][k]['count'] for k in (1, 5, 25))
            if abs(vtchk_stats['mrr25'] - spec['expected_vtchk_mrr']) > 1e-12 or vtchk_cut != spec['expected_vtchk_cutoffs']:
                raise ValueError(f'VTchk parity failed on {pname}: got {vtchk_stats["mrr25"]} {vtchk_cut}')

        def _pack_stats(arm, base):
            st = summary(rows, arm, base)
            st['cutoffs'] = {str(k): dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost'])) for k, v in st['cutoffs'].items()}
            return st

        panel_metrics = {arm: _pack_stats(arm, 'stock') for arm in ARMS}
        pairwise_deltas = {
            'unified_all_vs_exp355_all': _pack_stats('unified_all', 'exp355_all'),
            'unified_all_vs_ps_vtchk': _pack_stats('unified_all', 'ps_vtchk'),
            'unified_all_vs_vtchk': _pack_stats('unified_all', 'vtchk'),
            'unified_timstof_h_na_vs_exp355_timstof_h_na': _pack_stats('unified_timstof_h_na', 'exp355_timstof_h_na'),
            'unified_timstof_h_na_vs_ps_vtchk': _pack_stats('unified_timstof_h_na', 'ps_vtchk'),
            'unified_timstof_h_na_vs_unified_all': _pack_stats('unified_timstof_h_na', 'unified_all'),
            'ps_vtchk_vs_vtchk': _pack_stats('ps_vtchk', 'vtchk'),
        }
        grade_panels[pname] = dict(
            cases=len(rows),
            exact_stock_parity=True,
            metrics_vs_stock=panel_metrics,
            pairwise=pairwise_deltas,
        )

    # Pooled 361-case summary across all 4 frozen archives (macro and pooled)
    def _pack_pooled(arm, base):
        st = summary(all_rows_pooled, arm, base)
        st['cutoffs'] = {str(k): dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost'])) for k, v in st['cutoffs'].items()}
        return st

    pooled_metrics = {arm: _pack_pooled(arm, 'stock') for arm in ARMS}
    pooled_pairwise = {
        'unified_all_vs_exp355_all': _pack_pooled('unified_all', 'exp355_all'),
        'unified_timstof_h_na_vs_exp355_timstof_h_na': _pack_pooled('unified_timstof_h_na', 'exp355_timstof_h_na'),
        'unified_timstof_h_na_vs_unified_all': _pack_pooled('unified_timstof_h_na', 'unified_all'),
        'unified_timstof_h_na_vs_ps_vtchk': _pack_pooled('unified_timstof_h_na', 'ps_vtchk'),
        'unified_all_vs_ps_vtchk': _pack_pooled('unified_all', 'ps_vtchk'),
    }
    macro_mrr25 = {
        arm: sum(grade_panels[p]['metrics_vs_stock'][arm]['mrr25'] for p in PANELS) / len(PANELS)
        for arm in ARMS
    }

    report = dict(
        status='scored',
        blind_ref=blind_ref,
        blind_seal_sha256=blind_seal_sha,
        orders_sha256=seal['orders_sha256'],
        rdkit_version=rdBase.rdkitVersion,
        all_four_panels_exact_stock_parity=True,
        total_cases=len(all_rows_pooled),
        macro_mrr25_4panel=macro_mrr25,
        pooled_361_vs_stock=pooled_metrics,
        pooled_361_pairwise=pooled_pairwise,
        panels=grade_panels,
        competition_submission=False,
        individual_rows_exported=False,
    )
    raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), **report), allow_nan=False), flush=True)


def build(
    stage: str,
    out: Path,
    parent_parallel: Path,
    blind_seal_sha: str | None = None,
    blind_version: int = 1,
    owner: str = OWNER,
    panels: str | None = None,
    slug_prefix: str | None = None,
    device: str = 'cpu',
):
    selected_names = [p.strip() for p in panels.split(',') if p.strip()] if panels else list(PANELS)
    for p in selected_names:
        if p not in PANELS:
            raise ValueError(f'Unknown panel: {p}')
    active_panels = {p: PANELS[p] for p in selected_names}
    stem = slug_prefix or (
        'enveda-075-unified-4panel' if len(selected_names) == 4
        else f'enveda-075-unified-{"-".join(selected_names)}' if len(selected_names) == 1
        else f'enveda-075-unified-{len(selected_names)}panel'
    )
    blind_slug = f'{stem}-blind'
    grade_slug = f'{stem}-grade'

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    header = (
        'import base64, csv, glob, json, os, re, subprocess, sys, time, zlib\n'
        'from collections import Counter, defaultdict\n'
        'from functools import lru_cache\n'
        'from hashlib import file_digest, sha256\n'
        'from math import isfinite\n'
        'from pathlib import Path\n'
        'from tempfile import TemporaryDirectory\n'
        'inputs = Path("/kaggle/input")\n'
        'out = Path("/kaggle/working")'
    )
    shared_consts = (
        'SEAL', 'ORDERS', 'RESULT', 'TRAIN_SHA', 'INDEX_SHA', 'COMPACT_DATASET', 'COMPACT_SHA',
        'PRODUCER_REF', 'PRODUCER_BYTES', 'PRODUCER_SHA', 'ARMS', 'VT_RULE', 'CHECKPOINTS',
    )
    consts_code = '\n'.join(f'{k} = {globals()[k]!r}' for k in shared_consts) + f'\nPANELS = {active_panels!r}'
    common_helpers = [
        header,
        common['METRIC_BOOTSTRAP'],
        consts_code,
        functions(HERE / 'native_head_training_roster.py', ('digest', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        getsource(find_single),
        getsource(id_digest),
    ]

    if stage == 'blind':
        vt_mods = extract_vt_modules_for_eval(parent_parallel)
        mask_code = (HERE.parent / 'four_arm/baseline/reference_mask.py').read_text()
        mask_code = mask_code.replace("PANEL = Path('/tmp/four_arm_comp')", 'PANEL = parent_mask_root')
        code = [
            *common_helpers,
            physical.installer(),
            getsource(unified_prod.unified_scan_reason),
            getsource(unified_prod.unified_gate_requests),
            getsource(read_csv_rankings),
            getsource(query_parquet_from_ice_in),
            getsource(make_masked_train),
            getsource(run_vt_ps),
            getsource(run_blind),
            f'run_blind({vt_mods!r}, {mask_code!r})',
        ]
        script = '\n\n'.join(code) + '\n'
        compile(script, blind_slug, 'exec')
        mounts = [PRODUCER_REF]
        for spec in active_panels.values():
            mounts.append(spec['archive_ref'])
            if spec['bridge_ref'] is not None:
                mounts.append(spec['bridge_ref'])
        use_gpu = (device == 'gpu')
        meta = dict(
            id=f'{owner}/{blind_slug}',
            title=blind_slug,
            code_file='run.py',
            language='python',
            kernel_type='script',
            is_private=True,
            enable_gpu=use_gpu,
            enable_internet=False,
            competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
            kernel_sources=list(dict.fromkeys(mounts)),
            dataset_sources=list(BLIND_DATASETS),
            docker_image=GPU_IMAGE if use_gpu else common['IMAGE'],
            **({'machine_shape': 'NvidiaTeslaT4'} if use_gpu else {}),
        )
        return write_package(out, meta, script.encode(), dict(
            stage='blind', owner=owner, panels=selected_names, device='NvidiaTeslaT4' if use_gpu else 'CPU',
            labels_mounted=False, outputs=[SEAL, ORDERS],
        ))

    if not re.fullmatch('[a-f0-9]{64}', blind_seal_sha or ''):
        raise ValueError('Detached grading requires exact 64-hex blind seal SHA256')
    blind_ref = f'{owner}/{blind_slug}/{blind_version}'
    code = [
        *common_helpers,
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        getsource(peak_signature),
        getsource(run_grade),
        f'run_grade({blind_ref!r}, {blind_seal_sha!r})',
    ]
    script = '\n\n'.join(code) + '\n'
    compile(script, grade_slug, 'exec')
    mounts = [blind_ref]
    need_compact = False
    for spec in active_panels.values():
        if spec['bridge_ref'] is not None:
            mounts.append(spec['bridge_ref'])
        else:
            mounts.append(spec['archive_ref'])
        if spec['truth_source'] == 'compact_e180':
            need_compact = True
    datasets = [common['WHEEL'] + '/1'] + ([COMPACT_DATASET] if need_compact else [])
    meta = dict(
        id=f'{owner}/{grade_slug}',
        title=grade_slug,
        code_file='run.py',
        language='python',
        kernel_type='script',
        is_private=True,
        enable_gpu=False,
        enable_internet=False,
        competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
        kernel_sources=list(dict.fromkeys(mounts)),
        dataset_sources=datasets,
        docker_image=common['IMAGE'],
    )
    return write_package(out, meta, script.encode(), dict(
        stage='grade', owner=owner, panels=selected_names, device='CPU',
        blind_ref=blind_ref, blind_seal_sha256=blind_seal_sha, outputs=[RESULT],
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument(
        '--parent-parallel',
        type=Path,
        default=Path('/private/tmp/subA_parent_parallel/enveda-075-v80-parent-parallel.ipynb'),
    )
    parser.add_argument('--blind-seal-sha')
    parser.add_argument('--blind-version', type=int, default=1)
    parser.add_argument('--owner', default=OWNER, choices=('qingyu1232', 'ccjjllt'))
    parser.add_argument('--panels')
    parser.add_argument('--slug-prefix')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'gpu'))
    print(json.dumps(build(**vars(parser.parse_args())), indent=2, ensure_ascii=False, allow_nan=False))
