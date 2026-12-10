"""Evaluate diverse acquisition selection in the analog channel at equal scan budgets."""

import argparse
import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path
import sys
import zlib


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sovereign_v92'))

from build_candidate_reference_cpu import CORPUS_SOURCE, CORPUS_TAR_SHA256, RUNNER as REFERENCE
from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave35-analog-scan-budget'
RANKER_SHA = '83ee5eab12497add3d8c1e31761c5a2c5d704729331f32d5f171bcaf6ce87ee0'
RANKER_BUNDLE_NAME = 'analog_ranker3.txt'

RUNNER = r'''
import base64
from collections import Counter
import shutil
import tarfile
from tempfile import TemporaryDirectory
import zlib

STAGE = 'vtchk_v90s2_e1'
ARMS = ('first6', 'diverse6', 'first10')
N_WORKERS = 4
_LIB, _CASES, _CACHE = None, None, {}


def acquisition_rows(frame):
    import analog_core_v2 as ac

    scans = defaultdict(list)
    for row in frame.to_dict('records'):
        adduct = ac.normalize_adduct(row['adduct'])
        mass = float(row['precursor_mz'])
        if adduct is None or not math.isfinite(mass) or mass <= 0:
            continue
        mz, intensity = ac.top_peaks(row['ms2_mzs'], row['ms2_normalized_intensities'], mass)
        if len(mz) < 4:
            continue
        ev = np.asarray(row.get('collision_energy_ev'), dtype=float).ravel()
        ev = ev[np.isfinite(ev) & (ev > 0)]
        acquisition = adduct, str(row.get('instrument_type', '')).casefold().strip(), tuple(np.rint(ev / 5.).astype(int))
        scans[str(row['molecule_id'])].append((acquisition, (adduct, mass, mz, intensity)))
    return scans


def choose(scans):
    by_acquisition = {}
    most_informative = sorted(range(len(scans)), key=lambda i: (-len(scans[i][1][2]), i))
    for index in most_informative:
        by_acquisition.setdefault(scans[index][0], index)
    unique = list(by_acquisition.values())
    preferred = unique + [i for i in most_informative if i not in unique]
    return sorted(preferred[:6])


def frozen_cases(archive):
    cases = []
    for panel, mount in PANEL_MOUNTS.items():
        path = find_file(mount, 'effective_query_spectra.parquet', optional=True)
        frame = pd.read_parquet(path) if path else _read_ice_queries(find_file(mount, 'ice_in.json'))
        scans = acquisition_rows(frame)
        for mid, entry in archive[panel].items():
            base = entry['slates'][STAGE]
            group = scans.get(mid, [])
            library = entry['meta']['library_max']
            guarded = entry['meta']['apex_hit'] or library is None or library >= .825
            limited = group[:10]
            cases.append(dict(panel=panel, mid=mid, base=base, scans=limited, n_scans=len(group),
                              n_conditions=len({acq for acq, _ in group}), guarded=bool(guarded),
                              diverse=choose(limited) if len(limited) > 6 else list(range(len(limited)))))
    return cases


def donor_library(root):
    import analog_core_v2 as ac

    mol = pd.read_parquet(root / 'molecules.parquet', columns=['key', 'smiles', 'mass']).rename(columns={'key': 'ik14'})
    scans = pd.read_parquet(root / 'spectra.parquet', columns=['mol_idx', 'length', 'adduct_id'])
    n_scans = len(scans)
    max_peaks, remainder = divmod((root / 'peaks_raw.bin').stat().st_size, 8 * n_scans)
    if remainder or max_peaks < scans.length.max():
        raise ValueError('Prepared spectrum storage shape does not match its inventory')
    precursor = np.memmap(root / 'meta_v90.bin', mode='r', dtype='<f4', shape=(n_scans, 12))[:, 0].astype(float) * 1000.
    raw = np.memmap(root / 'peaks_raw.bin', mode='r', dtype='<f4', shape=(n_scans, max_peaks, 2))
    codes = {name: aid for name, aid in ADDUCT_CODES.items() if name in ac.ADDUCT_MASS}
    scan_adduct = scans.adduct_id.to_numpy()
    rows = np.flatnonzero(np.isin(scan_adduct, list(codes.values())) & (scans.length.to_numpy() >= 4))
    masses = np.empty(len(rows) * ac.TOPK, dtype=np.float32)
    intensity = np.empty_like(masses)
    offsets = np.empty(len(rows) + 1, dtype=np.int64)
    cursor = 0
    for out, row in enumerate(rows):
        offsets[out] = cursor
        mz, it = ac.top_peaks(*raw[row, :int(scans.length.iat[row])].T, precursor[row])
        masses[cursor:cursor + len(mz)] = mz
        intensity[cursor:cursor + len(mz)] = it
        cursor += len(mz)
    offsets[-1] = cursor
    return ac.Library(precursor[rows], scans.mol_idx.to_numpy()[rows], scan_adduct[rows], offsets,
                      masses[:cursor], intensity[:cursor], mol, codes)


def scan_union(single, indices):
    best = {}
    for i in indices:
        for sid, score, peaks, delta in single[i]:
            old = best.get(sid)
            if old is None or score > old[1]:
                best[sid] = sid, score, peaks, delta
    return sorted(best.values(), key=lambda record: -record[1])[:12]


def worker(case_index):
    import analog_core_v2 as ac

    case = _CASES[case_index]
    groups = [values for _, values in case['scans']]
    hits = [ac.neighbours(_LIB, [scan]) for scan in groups]
    choices = dict(first6=list(range(6)), first10=list(range(len(groups))), diverse6=case['diverse'])
    if len(_CACHE) > 15000:
        _CACHE.clear()
    frames = {}
    for label, ids in choices.items():
        selector = tuple(ids)
        if selector not in frames:
            nb = scan_union(hits, ids)
            generated = ac.generate_candidates(_LIB, nb)
            ac.MAX_QUERY_SPECTRA = len(ids)
            spectra = [groups[i] for i in ids]
            if generated.empty:
                features = None
            else:
                features = ac.add_fp_features(ac.features(generated, spectra, frag_cache=_CACHE), None, None, None)
            frames[selector] = features
    return case_index, {label: frames[tuple(ids)] for label, ids in choices.items()}


def rank(blind_frames, cases, model_path):
    import lightgbm as lgb
    from analog_core_v2 import PATH_CODES

    booster = lgb.Booster(model_file=str(model_path))
    fields = booster.feature_name()
    if len(fields) != 19 or 'path_code' not in fields:
        raise ValueError('Unexpected analog LightGBM feature inventory')
    resolved = lru_cache(maxsize=40000)(official_digest_and_scaf)
    for i, frames in blind_frames:
        for arm, frame in frames.items():
            if frame is None or frame.empty:
                cases[i]['order'][arm] = []
                continue
            features = frame[fields].copy()
            features['path_code'] = pd.Categorical(features['path_code'], categories=PATH_CODES)
            score = booster.predict(features, num_threads=1)
            keys = []
            for smiles in frame.smiles.iloc[np.argsort(-score, kind='stable')[:220]]:
                try:
                    keys.append(resolved(smiles)[0])
                except (AssertionError, RuntimeError, ValueError):
                    continue
            cases[i]['order'][arm] = list(dict.fromkeys(keys))[:100]


def grade(cases):
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
    truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
    for case in cases:
        key, scaffold = truths[case['panel']][case['mid']]
        case['truth'], case['scaffold'] = key, scaffold
    groups = dict(all=cases, enveda=[r for r in cases if r['panel'].startswith('e180')],
                  external=[r for r in cases if not r['panel'].startswith('e180')],
                  over_six=[r for r in cases if r['order']])
    return {name: summarize(group) for name, group in groups.items() if group}


def summarize(group):
    stock = [r['base'] for r in group]
    truth = [r['truth'] for r in group]
    packed = {arm: dict(top={n: 0 for n in (1, 5, 25, 100)}, inserted=0) for arm in ARMS}
    ranks = {}
    clusters = np.unique([r['scaffold'] for r in group], return_inverse=True)[1]
    sizes = np.bincount(clusters)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    for arm in ARMS:
        improvements = []
        for row, slate, target in zip(group, stock, truth, strict=True):
            ranking = row['order'].get(arm, [])
            for k in packed[arm]['top']:
                packed[arm]['top'][k] += target in ranking[:k]
            outsider = next((item for item in ranking if item not in slate), None)
            order = slate
            if outsider is not None and not row['guarded'] and len(slate) >= 5:
                order = slate[:4] + [outsider] + slate[4:24]
                packed[arm]['inserted'] += 1
            before_rank = slate.index(target) + 1 if target in slate else 0
            after_rank = order.index(target) + 1 if target in order else 0
            improvements.append(rr(after_rank) - rr(before_rank))
        ranks[arm] = np.asarray(improvements)
        packed[arm]['mrr_delta'] = float(ranks[arm].mean())
    for arm in ('diverse6', 'first10'):
        delta = ranks[arm] - ranks['first6']
        sums = np.bincount(clusters, weights=delta)
        packed[arm]['mrr_vs_first6'] = float(delta.mean())
        packed[arm]['ci95_vs_first6'] = np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975]).tolist()
    return dict(n=len(group), scored=sum(bool(r['order']) for r in group),
                over_six=sum(r['n_scans'] > 6 for r in group),
                diverse6_differs=sum(r['n_scans'] > 6 and r['diverse'] != list(range(6)) for r in group), arms=packed)


with TemporaryDirectory(prefix='analog-budget-') as folder:
    WORK = Path(folder)
    for name, encoded in MODULES.items():
        (WORK / name).write_bytes(zlib.decompress(base64.b64decode(encoded)))
    sys.path.insert(0, str(WORK))
    import analog_core_v2 as ac

    ac.TOP_NEIGHBOURS = 12
    archive = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
    _CASES = frozen_cases(archive)
    if len(_CASES) != 391:
        raise ValueError(f'Unexpected locked case count: {len(_CASES)}')
    for case in _CASES:
        case['order'] = {}
    affected = [i for i, case in enumerate(_CASES) if case['n_scans'] > 6]
    print('[analog-scan-budget] materialized', len(_CASES), 'over 6 scans', len(affected), flush=True)
    donor_audit = None
    if affected:
        donor_audit = extract_corpus()
        _LIB = donor_library(WORK)
        ac.warmup_numba()
        with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=get_context('fork')) as pool:
            frames = list(pool.map(worker, affected))
        rank(frames, _CASES, WORK / 'analog_ranker.txt')
    for case in _CASES:
        case.pop('scans')
    raw = json.dumps(_CASES, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'analog_scan_budget_blind.json').write_bytes(raw)
    results = grade(_CASES)
    report = dict(status='SCORED' if affected else 'NO_QUERIES_OVER_SIX', competition_submission=False,
                  baseline_sha256=REBASE_SHA, donor_sha256=CORPUS_SHA, used_donor_corpus=donor_audit is not None,
                  predictions_sha256=hashlib.sha256(raw).hexdigest(), ranker_sha256=RANKER_DIGEST,
                  policy='Scored only cases with over six valid scans. Same frozen donor pool, 12 donors, ranker and '
                         'missing FPNet features for all arms. Diversify across adduct, instrument and energy at six scans.',
                  results=results, elapsed_s=round(time.monotonic() - START, 3))
    (OUT / 'analog_scan_budget_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('[analog-scan-budget] scored', report['status'], len(affected), flush=True)
'''


def read_ranker(path):
    book = json.loads(path.read_bytes())
    for cell in book['cells']:
        source = ''.join(cell['source'])
        if 'analog_core.py' not in source or RANKER_BUNDLE_NAME not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Dict) or not any(isinstance(k, ast.Constant) and k.value == RANKER_BUNDLE_NAME
                                                         for k in node.keys):
                continue
            declared, packed = ast.literal_eval(node)[RANKER_BUNDLE_NAME]
            raw = lzma.decompress(base64.b85decode(packed))
            digest = hashlib.sha256(raw).hexdigest()
            if digest != declared or digest != RANKER_SHA:
                raise ValueError('Public analog ranker does not match the audited 0.531 checkpoint')
            return raw, digest
    raise ValueError('No embedded analog ranker in the pinned notebook')


def build(out, notebook):
    helpers, mounts, sources = panel_bundle()
    raw, digest = read_ranker(notebook)
    modules = {name: (HERE / name).read_bytes() for name in ('analog_core_v2.py', 'analog_gen.py', 'frag_rescore.py')}
    modules['analog_ranker.txt'] = raw
    vocab_path = HERE.parent / 'scorer_v90/features_v90.py'
    vocab = next(ast.literal_eval(n.value) for n in ast.parse(vocab_path.read_text()).body
                 if isinstance(n, ast.AnnAssign) and getattr(n.target, 'id', '') == 'ADDUCT_SPECS')
    payload = {name: base64.b64encode(zlib.compress(value)).decode('ascii') for name, value in modules.items()}
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA,
                    CORPUS_MOUNT=CORPUS_SOURCE.split('/')[1], CORPUS_SHA=CORPUS_TAR_SHA256, MODULES=payload,
                    ADDUCT_CODES={adduct: args[0] for adduct, args in vocab.items()}, RANKER_DIGEST=digest)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    extract = pick_functions(REFERENCE, ('extract_corpus',)).replace(
        "'meta_v90.bin', 'mol_fp_packed.npy'}", "'meta_v90.bin'}")
    source = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble
    source += '\n'.join((pick_functions(ATTRITION, ('read_pin',)), extract, RUNNER))
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[REBASE, CORPUS_SOURCE, *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--notebook', type=Path, required=True)
    options = parser.parse_args()
    build(options.out, options.notebook)
