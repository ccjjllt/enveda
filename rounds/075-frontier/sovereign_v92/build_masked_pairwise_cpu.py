"""Fit and score a panel-held pair comparator on sealed pre-physics slates."""

import argparse
import json
from pathlib import Path

from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, PANEL_SOURCES, RUNNER as PAIR_RUNNER, pick_functions
from build_weak_rank2_audit import BLIND_SOURCE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave12-masked-pairwise-cpu'
UTILITY_SLUG = 'enveda-075-wave12-cross-source-utility-cpu'


RUNNER = '''
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
try:
    from rdkit import rdBase
    rdkit_version = rdBase.rdkitVersion
except ImportError:
    rdkit_version = None
if rdkit_version != '2026.03.3':
    if os.environ.get('ENVEDA_MASKED_PAIR_RDKIT_RESTARTED'):
        raise RuntimeError(f'Expected RDKit 2026.03.3, got {rdkit_version}')
    cp_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = next(INPUT.rglob(f'rdkit-2026.3.3-{cp_tag}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
    os.environ['ENVEDA_MASKED_PAIR_RDKIT_RESTARTED'] = '1'
    os.execv(sys.executable, [sys.executable, __file__])

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
exec(HELPERS, globals())

seal_path = find_file(BLIND_SOURCE.split('/')[1], 'five_panel_blind_seal.json')
seal = json.loads(seal_path.read_bytes())
assert seal['labels_mounted'] is False and seal['competition_submission'] is False
feature_path = seal_path.with_name(seal['features_file'])
if feature_path.is_file():
    compressed = feature_path.read_bytes()
    assert hashlib.sha256(compressed).hexdigest() == seal['features_sha256']
    features = gzip.decompress(compressed)
else:
    features = feature_path.with_suffix('').read_bytes()
features_sha = hashlib.sha256(features).hexdigest()
panels = json.loads(features)['panels']
assert sum(map(len, panels.values())) == seal['total_cases']
del features

MODELS = ('v90', 'v80', 'x1')
SOURCES = ('fo_r', 'e2_r', 'mt_r', 'pc_r', 'pf_r')
ARMS = (('unanimous_rank2', 'learned_rank2', 'expected_gain_rank2') if CROSS_SOURCE else
        ('unanimous_rank2', 'unanimous_top5', 'learned_rank2', 'learned_top5'))


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def quantum(values):
    x = [v for v in values if finite(v)]
    if len(x) < 2:
        return 1.0
    return max(0.05, float(np.quantile(x, .9) - np.quantile(x, .1)))


def source_value(candidate, key):
    rank = candidate.get(key) or 0
    return 5.0 / (4 + rank) if rank > 0 else 0.0


def score_rank(scores, left, right):
    vals = [x for x in scores if finite(x)]
    if not (finite(left) and finite(right)) or len(vals) < 2:
        return 0.0
    return (sum(x < right for x in vals) - sum(x < left for x in vals)) / (len(vals) - 1)


def frozen_rows(panel, cases):
    rows = []
    for mid, case in cases.items():
        meta, candidates = case['meta'], case['cands']
        slate = case['slates']['vtchk']
        library = meta.get('library_max')
        allowed = finite(library) and library < .825 and not meta.get('apex_hit')
        row = dict(panel=panel, mid=mid, slate=slate, passes_library_guard=allowed, pairs=[])
        rows.append(row)
        if not allowed or len(slate) < 2:
            continue
        head = candidates[slate[0]]
        if not head.get('fm'):
            continue
        same_formula = [candidates[x] for x in slate if candidates[x].get('fm') == head['fm']]
        scan_value = min(meta.get('n_scans') or 1, 6) / 6
        for rank, digest in enumerate(slate[1:5], 2):
            challenger = candidates[digest]
            if challenger.get('fm') != head['fm']:
                continue
            pair = dict(rank=rank)
            for mode, suffix in (('real', ''), ('wrong', '_w')):
                gaps, votes, ranks = [], [], []
                for name in MODELS:
                    key = name + suffix
                    left, right = head.get(key), challenger.get(key)
                    values = [c.get(key) for c in same_formula]
                    gap = (right - left) / quantum(values) if finite(left) and finite(right) else None
                    gaps.append(math.tanh(gap) if gap is not None else 0.0)
                    votes.append(gap)
                    ranks.append(score_rank(values, left, right))
                source = [source_value(challenger, k) - source_value(head, k) for k in SOURCES]
                agreement = sum(gaps) / len(gaps)
                x = gaps + ranks + source + [-math.log(rank), agreement * scan_value, agreement * library]
                pair[mode] = dict(x=x, unanimous=all(v is not None and v > 0 for v in votes),
                                  neural_count=sum(v is not None for v in votes))
            row['pairs'].append(pair)
    return rows


rows = [row for panel in PANEL_MOUNTS for row in frozen_rows(panel, panels[panel])]
assert len(rows) == 391, len(rows)
frozen = json.dumps(rows, allow_nan=False).encode()
pair_seal = hashlib.sha256(frozen).hexdigest()
(OUT / 'masked_pairwise_features.json').write_bytes(frozen)
print('[masked-pairwise] sealed before truth', pair_seal, flush=True)

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {panel: bind_e180_truth(mount, compact) for panel, mount in PANEL_MOUNTS.items() if panel.startswith('e180')}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
for row in rows:
    truth, row['scaffold'] = truths[row['panel']][row['mid']]
    row['rank'] = next((i for i, digest in enumerate(row['slate'], 1) if digest == truth), 0)


def fit(train):
    vectors, labels, weights = [], [], []
    for row in train:
        eligible = [p for p in row['pairs'] if row['rank'] in (1, p['rank']) and p['real']['neural_count'] >= 2]
        weight = 1 / (2 * len(eligible)) if eligible else 0
        for pair in eligible:
            vec = np.asarray(pair['real']['x'])
            target = int(row['rank'] == pair['rank'])
            vectors.extend((vec, -vec))
            labels.extend((target, 1 - target))
            weights.extend((weight, weight))
    if not labels:
        raise ValueError('No measured pairs are available for this fold')
    ranker = LogisticRegression(C=0.5, fit_intercept=False, solver='lbfgs', max_iter=250)
    ranker.fit(np.asarray(vectors), np.asarray(labels), sample_weight=np.asarray(weights))
    return ranker, len(labels) // 2


def fit_expected_gain(train):
    by_panel = defaultdict(list)
    for row in train:
        pair = next((p for p in row['pairs'] if p['rank'] == 2 and p['real']['neural_count'] >= 2), None)
        if pair is not None:
            by_panel[row['panel']].append((row['rank'], pair['real']['x']))
    total = sum(map(len, by_panel.values()))
    if not total:
        raise ValueError('No measured rank-2 pairs are available for the utility fit')
    x, y, weights = [], [], []
    for group in by_panel.values():
        weight = total / (2 * len(by_panel) * len(group))
        for rank, features in group:
            vector = np.asarray(features)
            label = 2 if rank == 2 else 0 if rank == 1 else 1
            x.extend((vector, -vector))
            y.extend((label, 2 - label))
            weights.extend((weight, weight))
    ranker = LogisticRegression(C=0.5, fit_intercept=True, solver='lbfgs', max_iter=250)
    ranker.fit(np.asarray(x), np.asarray(y), sample_weight=np.asarray(weights))
    return ranker, {name: len(group) for name, group in by_panel.items()}


def actions(row, model, mode, utility=None):
    out = dict.fromkeys(ARMS, 0)
    if CROSS_SOURCE:
        pair = next((p for p in row['pairs'] if p['rank'] == 2 and p[mode]['neural_count'] >= 2), None)
        if pair is None:
            return out
        ev = pair[mode]
        out['unanimous_rank2'] = 2 if ev['unanimous'] else 0
        x = np.asarray([ev['x']])
        out['learned_rank2'] = 2 if float(model.predict_proba(x)[0, 1]) > 0.65 else 0
        p = dict(zip(utility.classes_, utility.predict_proba(x)[0]))
        expected_gain = 0.5 * (p.get(2, 0.0) - p.get(0, 0.0))
        out['expected_gain_rank2'] = 2 if expected_gain > 0.10 else 0
        return out
    for pair in row['pairs']:
        rank = pair['rank']
        ev = pair[mode]
        if ev['unanimous']:
            if rank == 2:
                out['unanimous_rank2'] = 2
            if not out['unanimous_top5']:
                out['unanimous_top5'] = rank
    eligible = [p for p in row['pairs'] if p[mode]['neural_count'] >= 2]
    if eligible:
        probs = model.predict_proba(np.asarray([p[mode]['x'] for p in eligible]))[:, 1]
        candidates = []
        for pair, prob in zip(eligible, probs):
            if prob > 0.65:
                rank = pair['rank']
                if rank == 2:
                    out['learned_rank2'] = 2
                candidates.append(((1 - 1 / rank) * (2 * prob - 1), rank))
        if candidates:
            out['learned_top5'] = max(candidates, key=lambda a: (a[0], -a[1]))[1]
    return out


folds = {}
test_groups = (dict(enveda=('e180121', 'e18096'), external=('pluskal64', 'mb110')) if CROSS_SOURCE
               else {p: (p,) for p in PANEL_MOUNTS})
for fold, panel_set in test_groups.items():
    test = [row for row in rows if row['panel'] in panel_set]
    test_scaffolds = {r['scaffold'] for r in test}
    train = [r for r in rows if r['panel'] not in panel_set and r['scaffold'] not in test_scaffolds]
    model, n_pairs = fit(train)
    utility, utility_training = fit_expected_gain(train) if CROSS_SOURCE else (None, {})
    folds[fold] = dict(training_pairs=n_pairs, training_queries=len(train), test_queries=len(test),
                       test_candidate_pairs=sum(len(r['pairs']) for r in test), utility_training_pairs=utility_training)
    for row in test:
        row.update(real=actions(row, model, 'real', utility), wrong=actions(row, model, 'wrong', utility))


def summarize_swap(selected, arm, mode):
    deltas = []
    grouped = defaultdict(list)
    fixed = broken = moves = 0
    for row in selected:
        challenger, truth = row[mode][arm], row['rank']
        moves += challenger != 0
        correct = challenger != 0 and truth == challenger
        harm = challenger != 0 and truth == 1
        fixed += correct
        broken += harm
        delta = (int(correct) - int(harm)) * (1 - 1 / challenger) if challenger else 0.0
        deltas.append(delta)
        grouped[row['scaffold']].append(delta)
    sums = np.asarray([sum(d) for d in grouped.values()])
    sizes = np.asarray([len(d) for d in grouped.values()])
    draws = np.random.default_rng(20261209).integers(len(sums), size=(4000, len(sums)))
    boot = np.sum(sums[draws], axis=1) / np.sum(sizes[draws], axis=1)
    base = float(np.mean([1 / r['rank'] if r['rank'] else 0 for r in selected]))
    change = float(np.mean(deltas))
    return dict(base_mrr25=base, mrr25=base + change, delta=change, swaps=moves, fixed=fixed, broken=broken,
                ci95=np.quantile(boot, [.025, .975]).tolist())


cohorts = {panel: [r for r in rows if r['panel'] == panel] for panel in PANEL_MOUNTS}
cohorts['e217'] = cohorts['e180121'] + cohorts['e18096']
cohorts['external174'] = cohorts['pluskal64'] + cohorts['mb110']
results = {p: {mode: {arm: summarize_swap(q, arm, mode) for arm in ARMS} for mode in ('real', 'wrong')}
           for p, q in cohorts.items()}
report = dict(status='SCORED', competition_submission=False, n=len(rows), blind_features_sha256=features_sha,
              score_seal=pair_seal, proxy='pre-ICE/GL VTchk rankings with forward model scores omitted',
              cross_source_holdout=CROSS_SOURCE, folds=folds, results=results)
(OUT / 'masked_pairwise_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[masked-pairwise] DONE', json.dumps({p: {a: results[p]['real'][a]['delta'] for a in ARMS}
                                            for p in ('e217', 'external174')}), flush=True)
'''


def build(out, owner='zhuating', cross_source=False):
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                                           'bind_pluskal_truth', 'bind_mb110_truth'))))
    panel_sources = {**PANEL_SOURCES, **EXTERNAL_PANELS}
    mounts = {p: r.split('/')[1] for p, r in panel_sources.items()}
    slug = UTILITY_SLUG if cross_source else SLUG
    entry = (f'HELPERS = {helpers!r}\nPANEL_MOUNTS = {mounts!r}\nBLIND_SOURCE = {BLIND_SOURCE!r}\n'
             f'CROSS_SOURCE = {cross_source!r}\n' + RUNNER)
    compile(entry, slug, 'exec')
    compile(helpers, 'masked_pairwise_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2', BLIND_SOURCE],
                kernel_sources=[*PANEL_SOURCES.values(), *EXTERNAL_LABELS])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cross-source', action='store_true')
    args = parser.parse_args()
    build(args.out, cross_source=args.cross_source)
