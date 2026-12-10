"""Package a source-held Kaggle CPU evaluation of deep-pool top-five retrieval."""

import argparse
import ast
import json
from pathlib import Path

from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, HERE, PANEL_SOURCES, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave13-deep-fragment-cpu'
DEEP_SOURCE = 'qingyu1232/enveda-075-phase6-b2-deep-v90/1'


RUNNER = r'''
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

INPUT, OUT = Path('/kaggle/input'), Path('/kaggle/working')
START = time.monotonic()
try:
    from rdkit import rdBase
    version = rdBase.rdkitVersion
except ImportError:
    version = None
if version != '2026.03.3':
    if os.environ.get('ENVEDA_DEEP_RDKit_READY'):
        raise RuntimeError(f'Unexpected RDKit version {version}')
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = next(INPUT.rglob(f'rdkit-2026.3.3-{tag}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
    os.environ['ENVEDA_DEEP_RDKit_READY'] = '1'
    os.execv(sys.executable, [sys.executable, __file__])

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(256)
exec(HELPERS, globals())
exec(FRAGMENT_MODULE, globals())
pool_identity = lru_cache(60000)(mol_info)
fragment_table = lru_cache(2048)(build_fragment_mass_table)
OFFSETS = (-.37, -.19, .19, .37)
ION_TYPES = {'[M+H]+', '[M-H]-'}
PANEL_SIZES = dict(e180121=121, e18096=96, pluskal64=64, mb110=110)
SLOT = 5


def reservoir(case, c34_case):
    rows = {}
    for smiles, stock_rank, deep_rank, _, v90, _, formula, ppm in case['cands']:
        digest, _, _ = pool_identity(smiles)
        rows[digest] = dict(id=digest, smiles=smiles, stock=stock_rank, prior=deep_rank,
                            deep=deep_rank, v90=v90, formula=formula, ppm=ppm, sources=1)
    for smiles, stock_rank, c34_rank, _, v90, _, formula, ppm in c34_case.get('cands', []):
        if c34_rank is None:
            continue
        digest, _, _ = pool_identity(smiles)
        if digest in rows:
            row = rows[digest]
            row['prior'] = min(row['prior'], c34_rank)
            row['sources'] = 2
        else:
            rows[digest] = dict(id=digest, smiles=smiles, stock=stock_rank, prior=c34_rank,
                                deep=c34_rank, v90=v90, formula=formula, ppm=ppm, sources=1)
    stock = sorted((r for r in rows.values() if r['stock'] is not None), key=lambda r: r['stock'])
    outside = [r for r in rows.values() if r['stock'] is None]
    return stock, outside


def neutral_fragments(table, negative):
    if table is None:
        return np.empty(0), np.empty(0)
    masses, weights = table
    shifts = NEG_H_SHIFTS if negative else POS_H_SHIFTS
    electron = M_E if negative else -M_E
    peaks = np.concatenate([masses + h * M_H + electron for h, _ in shifts])
    quality = np.concatenate([weights * w for _, w in shifts])
    order = np.argsort(peaks)
    return peaks[order], quality[order]


def match_ions(pattern, observed):
    masses, weights = pattern
    if not masses.size:
        return np.zeros(observed.shape)
    tolerance = np.maximum(.010, observed * 15e-6)
    first = np.searchsorted(masses, observed - tolerance)
    end = np.searchsorted(masses, observed + tolerance, side='right')
    best = np.zeros(observed.shape)
    for offset in range(int((end - first).max())):
        inside = first + offset < end
        hit = np.minimum(first + offset, masses.size - 1)
        distance = np.abs(masses[hit] - observed) / tolerance
        best = np.maximum(best, weights[hit] * np.exp(-2 * distance**2) * inside)
    return best


def fragment_scores(candidates, scans):
    result = np.zeros((len(candidates), 3))
    if not scans:
        return result
    tables = [fragment_table(c['smiles']) for c in candidates]
    by_ion = {negative: [neutral_fragments(t, negative) for t in tables]
              for negative in {s[3] for s in scans}}
    groups = defaultdict(list)
    for i, candidate in enumerate(candidates):
        groups[candidate['formula']].append(i)
    group_indices = [np.asarray(g) for formula, g in groups.items() if formula and len(g) >= 4]
    for mzs, intensity, _, negative in scans:
        ions = by_ion[negative]
        mzs_all = mzs[None, :] + np.asarray((0.0, *OFFSETS))[:, None]
        hits = np.asarray([match_ions(p, mzs_all) for p in ions])
        actual, shifted = hits[:, 0, :], hits[:, 1:, :].mean(axis=1)
        intensity = np.sqrt(intensity)
        intensity /= intensity.sum()
        other_hits = (actual >= .25).mean(axis=0)
        rarity = np.broadcast_to(1 - .8 * other_hits, actual.shape).copy()
        for selected in group_indices:
            common = (actual[selected] >= .25).mean(axis=0)
            rarity[selected] = 1 - .8 * (.75 * common + .25 * other_hits)
        contrast = actual - shifted
        result[:, 0] += actual @ intensity
        result[:, 1] += ((contrast * rarity) @ intensity) / (rarity @ intensity)
        result[:, 2] += ((contrast > .25) * rarity) @ intensity
    return result / len(scans)


def query_scans(mount):
    spec = find_file(mount, 'effective_query_spectra.parquet', optional=True)
    df = pd.read_parquet(spec) if spec else _read_ice_queries(find_file(mount, 'ice_in.json'))
    scans, buckets, first_prec = {}, defaultdict(list), {}
    for mid, group in df.groupby('molecule_id', sort=False):
        mid = str(mid)
        selected = {}
        for row in group.to_dict('records'):
            adduct = str(row['adduct']).strip()
            if adduct not in ION_TYPES:
                continue
            scan = prepare_query_scans([row])
            if scan:
                energy = row.get('collision_energy')
                if energy is None:
                    energy = row.get('collision_energy_ev')
                selected.setdefault((adduct, str(row.get('instrument_type')), str(energy)), scan[0])
        scans[mid] = list(selected.values())[:6]
        if scans[mid]:
            first_prec[mid] = scans[mid][0][2]
            buckets[scans[mid][0][3]].append(mid)
    wrong = {}
    for group in buckets.values():
        for mid in group:
            peers = [other for other in group if other != mid]
            if peers:
                wrong_id = min(peers, key=lambda other: (abs(first_prec[other] - first_prec[mid]), other))
                wrong[mid] = scans[wrong_id]
    return scans, wrong


def profile(candidates, stock_count, library, scans, wrong_scans):
    v90 = np.asarray([float(row['v90']) for row in candidates])
    ranked = v90[:stock_count] if stock_count else v90
    scale = max(1.0, np.subtract(*np.quantile(ranked, [.9, .1])))
    relative = np.tanh((v90 - np.median(ranked)) / scale)
    priors = np.asarray([max(1, row['prior']) for row in candidates])
    ranks = np.asarray([row['stock'] or 30 for row in candidates])
    head_formula = candidates[0]['formula'] if stock_count else None
    same_formula = [head_formula is not None and row['formula'] == head_formula for row in candidates]
    ppm_score = [-min(float(row['ppm']), 15.) / 5 if row['ppm'] is not None else -1 for row in candidates]
    outside = np.arange(len(candidates)) >= stock_count
    base = -.9 * np.log(ranks) - 1.5 * outside
    features = np.column_stack([np.ones(len(ranks)), outside, -np.log(priors) / 2, relative,
                                relative * outside, same_formula, ppm_score,
                                [row['sources'] - 1 for row in candidates], outside * library,
                                outside * np.log1p(outside.sum()) / 4])
    real = fragment_scores(candidates, scans)
    wrong = fragment_scores(candidates, wrong_scans)
    return base.tolist(), features.tolist(), real.tolist(), wrong.tolist()


def freeze_panel(panel, mount, panel_pool, c34_pool):
    scans, wrong = query_scans(mount)
    assert len(panel_pool) == PANEL_SIZES[panel], panel
    rows = []
    for mid, case in panel_pool.items():
        stock, outside = reservoir(case, c34_pool.get(mid, {}))
        row = dict(panel=panel, mid=mid, stock=[r['id'] for r in stock],
                   outside={r['id']: r['deep'] for r in outside}, candidates=[], can_compare=False)
        rows.append(row)
        if case['library_max'] >= .825 or len(stock) < SLOT or not outside or not scans.get(mid) or not wrong.get(mid):
            continue
        prior = sorted(outside, key=lambda r: (r['prior'], -r['sources'], r['id']))[:24]
        neural = sorted(outside, key=lambda r: (-r['v90'], r['prior'], r['id']))[:24]
        shortlist = list({r['id']: r for r in (*prior, *neural)}.values())
        candidates = stock + shortlist
        row['candidates'] = [r['id'] for r in candidates]
        row['base'], row['features'], row['real'], row['wrong'] = profile(
            candidates, len(stock), case['library_max'], scans[mid], wrong[mid])
        row['can_compare'] = True
    print(f'[deep-fragment] {panel} ready at {time.monotonic() - START:.1f}s', flush=True)
    return rows


def freeze():
    path = find_file(DEEP_MOUNT, 'b2_deep_v90_raw_scores.json')
    raw = path.read_bytes()
    pools = json.loads(raw)
    with ProcessPoolExecutor(max_workers=len(PANEL_MOUNTS), mp_context=get_context('fork')) as executor:
        jobs = [executor.submit(freeze_panel, panel, mount, pools['regime1'][panel],
                                pools['regime2_mb110'] if panel == 'mb110' else {})
                for panel, mount in PANEL_MOUNTS.items()]
        rows = [row for job in jobs for row in job.result()]
    payload = json.dumps(rows, allow_nan=False, separators=(',', ':')).encode()
    (OUT / 'deep_fragment_features.json').write_bytes(payload)
    seal = hashlib.sha256(payload).hexdigest()
    print('[deep-fragment] sealed before truth', seal, flush=True)
    return rows, seal, hashlib.sha256(raw).hexdigest()


def design(row, arm, mode='real'):
    x = np.asarray(row['features'])
    evidence = np.asarray(row[mode])
    if arm == 'raw':
        extra = evidence[:, :1]
    elif arm == 'selective':
        extra = evidence[:, 1:]
    else:
        extra = evidence[:, :0]
    return np.pad(np.column_stack((x, 4 * extra)), ((0, 1), (0, 0)))


def train(rows, arm):
    panels = defaultdict(list)
    for row in rows:
        if row['can_compare']:
            x = design(row, arm)
            y = row['candidates'].index(row['truth']) if row['truth'] in row['candidates'] else len(x) - 1
            panels[row['panel']].append((x, np.asarray([*row['base'], -.8]), y))
    assert panels and sum(any(y < len(x) - 1 for x, _, y in group) for group in panels.values())
    prepared = [(x, base, y, 1 / len(group)) for group in panels.values() for x, base, y in group]

    def objective(weights):
        loss, grad = .10 * float(weights @ weights), .20 * weights
        for x, base, y, weight in prepared:
            scores = base + x @ weights
            normalizer = logsumexp(scores)
            loss += weight * (normalizer - scores[y])
            grad += weight * (np.exp(scores - normalizer) @ x - x[y])
        return loss, grad

    result = minimize(objective, np.zeros(prepared[0][0].shape[1]), jac=True, method='L-BFGS-B')
    assert result.success, result.message
    return result.x, {panel: len(group) for panel, group in panels.items()}


def move(row, weights, arm, mode='real'):
    x = design(row, arm, mode)
    scores = np.asarray([*row['base'], -.8]) + x @ weights
    p = np.exp(scores - logsumexp(scores))
    stock_count = len(row['stock'])
    best = int(np.argmax(p[stock_count:-1])) + stock_count
    ranks = np.arange(SLOT, stock_count + 1)
    after = np.where(ranks < 25, 1 / (ranks + 1), 0)
    expected = float(p[best] / SLOT + p[SLOT - 1:stock_count] @ (after - 1 / ranks))
    return row['candidates'][best], expected


def rr(rank):
    return 1 / rank if 0 < rank <= 25 else 0.0


def evaluate(rows):
    results = {}
    for arm in rows[0]['moves']:
        deltas, groups = [], defaultdict(list)
        counts = dict(insertions=0, new_top5=0, lost_top5=0, new_top25=0, lost_top25=0)
        for row in rows:
            before, chosen = row['rank'], row['moves'][arm]
            after = before
            if chosen:
                counts['insertions'] += 1
                if chosen == row['truth']:
                    after = SLOT
                elif before >= SLOT:
                    after = before + 1
            delta = rr(after) - rr(before)
            deltas.append(delta)
            groups[row['scaffold']].append(delta)
            counts['new_top5'] += int(not 0 < before <= 5 and 0 < after <= 5)
            counts['lost_top5'] += int(0 < before <= 5 and not 0 < after <= 5)
            counts['new_top25'] += int(not 0 < before <= 25 and 0 < after <= 25)
            counts['lost_top25'] += int(0 < before <= 25 and not 0 < after <= 25)
        sums = np.asarray([sum(group) for group in groups.values()])
        sizes = np.asarray([len(group) for group in groups.values()])
        draws = np.random.default_rng(20261209).integers(len(sums), size=(4000, len(sums)))
        boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        results[arm] = dict(delta=float(np.mean(deltas)), ci95=np.quantile(boot, [.025, .975]).tolist(), **counts)
    return dict(n=len(rows), stock_mrr25=float(np.mean([rr(r['rank']) for r in rows])),
                full_outsider_truth=sum(r['truth'] in r['outside'] for r in rows),
                full_outsider_truth_beyond_100=sum(r['outside'].get(r['truth'], 0) > 100 for r in rows),
                shortlist_outsider_truth=sum(r['truth'] in r['outside'] and r['truth'] in r['candidates'] for r in rows),
                eligible=sum(r['can_compare'] for r in rows), arms=results)


rows, seal, reservoir_sha = freeze()
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
arms = ('neural', 'raw', 'selective', 'matched_neural', 'matched_raw', 'matched_selective', 'matched_wrong')
for row in rows:
    row['truth'], row['scaffold'] = truths[row['panel']][row['mid']]
    row['rank'] = next((i for i, key in enumerate(row['stock'], 1) if key == row['truth']), 0)
    row['moves'] = dict.fromkeys(arms)

cohorts = {'enveda': [r for r in rows if r['panel'].startswith('e180')],
           'external': [r for r in rows if not r['panel'].startswith('e180')]}
folds = {}
for holdout, learn in (('enveda', 'external'), ('external', 'enveda')):
    exclusion = {(key, r[key]) for r in cohorts[holdout] for key in ('truth', 'scaffold')}
    fit_rows = [r for r in cohorts[learn] if all((key, r[key]) not in exclusion for key in ('truth', 'scaffold'))]
    fitted = {arm: train(fit_rows, arm) for arm in ('neural', 'raw', 'selective')}
    folds[holdout] = {arm: dict(weights=w.tolist(), queries_by_panel=n) for arm, (w, n) in fitted.items()}
    for row in cohorts[holdout]:
        if not row['can_compare']:
            continue
        for arm, (weights, _) in fitted.items():
            candidate, expected = move(row, weights, arm)
            if expected >= .003:
                row['moves'][arm] = candidate
        # All matched arms spend exactly the admission budget chosen without fragment data.
        if row['moves']['neural']:
            for arm, (weights, _) in fitted.items():
                row['moves']['matched_' + arm] = move(row, weights, arm)[0]
            row['moves']['matched_wrong'] = move(row, fitted['selective'][0], 'selective', 'wrong')[0]

result = {name: evaluate(group) for name, group in {**cohorts, 'all': rows,
          **{p: [r for r in rows if r['panel'] == p] for p in PANEL_MOUNTS}}.items()}
report = dict(status='SCORED', competition_submission=False, n=len(rows), features_sha256=seal,
              reservoir_sha256=reservoir_sha, insertion_rank=SLOT, minimum_expected_gain=.003,
              shifts_da=OFFSETS, folds=folds, results=result, elapsed_s=time.monotonic() - START)
(OUT / 'deep_fragment_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[deep-fragment] DONE', json.dumps({p: {a: x['delta'] for a, x in result[p]['arms'].items()}
                                        for p in cohorts}), flush=True)
'''


def build(out, owner):
    graph_eval = HERE.parent / 'scorer_v92_graph' / 'eval_5panel_v92.py'
    deep_builder = HERE.parent / 'phase6_breakthrough' / 'build_b2_deep_v90.py'
    deep_runner = next(ast.literal_eval(node.value) for node in ast.parse(deep_builder.read_text()).body
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RUNNER'
                                                               for t in node.targets))
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(graph_eval.read_text(), ('_read_ice_queries',)),
                           pick_functions(deep_runner, ('mol_info',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                                           'bind_pluskal_truth', 'bind_mb110_truth'))))
    fragment_module = (HERE / 'frag_phys_magma.py').read_text()
    panel_sources = {**PANEL_SOURCES, **EXTERNAL_PANELS}
    mounts = {p: s.split('/')[1] for p, s in panel_sources.items()}
    entry = (f'HELPERS = {helpers!r}\nFRAGMENT_MODULE = {fragment_module!r}\nPANEL_MOUNTS = {mounts!r}\n'
             f'DEEP_MOUNT = {DEEP_SOURCE.split("/")[1]!r}\n' + RUNNER)
    compile(entry, SLUG, 'exec')
    compile(helpers, 'deep_fragment_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[DEEP_SOURCE, *panel_sources.values(), *EXTERNAL_LABELS])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--owner', default='qingyu1232')
    args = parser.parse_args()
    build(args.out, args.owner)
