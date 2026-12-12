"""Cross-fit a head-preserving ranker with the physical and terminal Sanpier orders."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from build_0531_held_input import COMPACT, PANEL_SOURCES, RUNNER as INPUT_RUNNER
from build_0531_held_replay import SLUG as REPLAY_SLUG
from build_0531_held_score import RUNNER as SCORE_RUNNER
from build_e217_paired_scan_cpu import RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave155-0531-stage-tail'
BODY = '''
from scipy.optimize import minimize
from scipy.special import logsumexp

STAGES = ('c2', 'physical', 'inner', 'dual_sync')
FIXED = (1.0, 0.55, 0.15, 0.20)


def rows_from(path):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(table) == 217 and table.molecule_id.is_unique
    return {mid: list(dict.fromkeys(metric(s) for s in guesses.split(';')))
            for mid, guesses in table.itertuples(index=False, name=None)}


def feature_rows(stages, target):
    universe = list(dict.fromkeys(key for stage in STAGES for key in stages[stage]))
    head, *tail = stages['c2']
    ranks = {stage: {key: i for i, key in enumerate(stages[stage], 1)} for stage in STAGES}
    candidates = tail if target == 'common' else [key for key in universe if key != head]
    x = np.array([[1. / (2. + ranks[stage][key]) if key in ranks[stage] else 0. for stage in STAGES]
                  for key in candidates], dtype=float).reshape(-1, len(STAGES))
    return candidates, x


def reorder(row, weights, target):
    head = row['stages']['c2'][0]
    candidates, features = row['features'][target]
    ranks = np.argsort(-(features @ weights), kind='stable')
    return [head] + [candidates[i] for i in ranks[:24]]


def fit(train, target):
    prior = np.asarray(FIXED) * 15.
    x, y = [], []
    for row, gold in train:
        candidates, values = row['features'][target]
        if gold in candidates:
            x.append(values)
            y.append(candidates.index(gold))
    if len(y) < 15:
        return prior, len(y)
    width = max(map(len, x))
    values = np.zeros((len(x), width, len(STAGES)))
    mask = np.zeros((len(x), width), dtype=bool)
    for i, row in enumerate(x):
        values[i, :len(row)] = row
        mask[i, :len(row)] = True
    labels = np.array(y)
    one = np.arange(len(y))

    def objective(weights):
        scores = np.where(mask, values @ weights, -np.inf)
        denominator = logsumexp(scores, axis=1)
        delta = weights - prior
        loss = (denominator - scores[one, labels]).sum() + .08 * (delta @ delta)
        prob = np.exp(scores - denominator[:, None])
        prob[one, labels] -= 1.
        derivative = np.einsum('ij,ijk->k', prob, values) + .16 * delta
        return loss, derivative

    trained = minimize(objective, prior, jac=True, method='L-BFGS-B',
                       bounds=[(3., 45.), (0., 45.), (0., 45.), (0., 45.)])
    assert trained.success and np.isfinite(trained.x).all()
    return trained.x, len(y)


manifest = find_file(REPLAY_MOUNT, 'held_replay_receipt.json')
receipt = json.loads(verified(manifest, REPLAY_SHA))
assert receipt['status'] == 'BLINDED_STAGE_PREDICTIONS' and receipt['label_rows'] == 0
snapshots = {}
for stage in STAGES:
    path = manifest.parent / 'held_stages' / (stage + '.csv')
    verified(path, receipt['stage_sha256'][stage])
    snapshots[stage] = rows_from(path)
assert all(set(table) == set(snapshots['c2']) for table in snapshots.values())
rows = {}
for mid in snapshots['c2']:
    stages = {stage: table[mid] for stage, table in snapshots.items()}
    rows[mid] = dict(stages=stages, features={name: feature_rows(stages, name) for name in ('common', 'pool')})

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
cohorts = {panel: {alias(panel, mid): item for mid, item in bind_e180_truth(mount, compact).items()}
           for panel, mount in PANEL_MOUNTS.items()}
assert set().union(*(v.keys() for v in cohorts.values())) == set(rows)
predictions, fit_details = {}, {}
for test, train in (('e180121', 'e18096'), ('e18096', 'e180121')):
    held_gold = {item[0] for item in cohorts[test].values()}
    held_scaffolds = {item[1] for item in cohorts[test].values()}
    fit_rows = [(rows[mid], gold) for mid, (gold, scaf) in cohorts[train].items()
                if gold not in held_gold and scaf not in held_scaffolds]
    fitted = {target: fit(fit_rows, target) for target in ('common', 'pool')}
    fit_details[test] = {target: dict(weights=w.tolist(), usable=n) for target, (w, n) in fitted.items()}
    for mid in cohorts[test]:
        row = rows[mid]
        base = row['stages']['c2']
        paths = dict(stock=base)
        for target in ('common','pool'):
            paths[f'physical_{target}'] = reorder(row, np.asarray([.0001,1.,0.,0.]), target)
            paths[f'fixed_{target}'] = reorder(row, np.asarray(FIXED), target)
            paths[f'fitted_{target}'] = reorder(row, fitted[target][0], target)
        assert all(p[0] == base[0] and len(p) <= 25 for p in paths.values())
        assert all(set(v) == set(base) for n, v in paths.items() if n.endswith('common'))
        predictions[mid] = paths

blob = json.dumps(predictions, sort_keys=True, separators=(',', ':')).encode()
(OUT / 'stage_tail_blind.json').write_bytes(blob)


def grade_fold(labels):
    stock = [grade(predictions[mid]['stock'], gold) for mid, (gold, _) in labels.items()]
    groups = [scaf for _, scaf in labels.values()]
    score = {}
    for name in next(iter(predictions.values())):
        ranks = [grade(predictions[mid][name], gold) for mid, (gold, _) in labels.items()]
        score[name] = dict(mrr25=float(np.mean([rr(v) for v in ranks])),
                           top5=sum(1 <= v <= 5 for v in ranks), top25=sum(bool(v) for v in ranks),
                           positions_changed=sum(predictions[mid][name] != predictions[mid]['stock'] for mid in labels),
                           delta=comparison(stock, ranks, groups))
    return score


combined = {mid: label for held in cohorts.values() for mid, label in held.items()}
report = dict(status='SCORED', competition_submission=False, replay=REPLAY_REF,
              replay_sha256=REPLAY_SHA, prediction_sha256=hashlib.sha256(blob).hexdigest(),
              fit=fit_details, combined=grade_fold(combined), cohorts={n: grade_fold(v) for n, v in cohorts.items()})
(OUT / 'stage_tail_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\\n')
print(json.dumps(report['combined']), flush=True)
'''


def build(replay_receipt, out):
    raw = replay_receipt.read_bytes()
    assert json.loads(raw)['status'] == 'BLINDED_STAGE_PREDICTIONS'
    replay = f'zhuating/{REPLAY_SLUG}/1'
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)), pick_functions(INPUT_RUNNER, ('alias',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature',
                                                          'bind_e180_truth'))))
    settings = dict(HELPERS=helpers, REPLAY_REF=replay, REPLAY_SHA=sha256(raw).hexdigest(), REPLAY_MOUNT=REPLAY_SLUG,
                    PANEL_MOUNTS={panel: ref.split('/')[1] for panel, ref in PANEL_SOURCES.items()})
    setup = SCORE_RUNNER.split('manifest = find_file(', 1)[0]
    source = ''.join(f'{k} = {v!r}\n' for k, v in settings.items()) + setup + BODY
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id='zhuating/' + SLUG, title=SLUG, language='python', kernel_type='script', code_file='run.py',
                enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True,
                docker_image=CPU_IMAGE, dataset_sources=['metric/rdkit-2026-3-3-wheel/1', COMPACT],
                kernel_sources=[replay, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(source.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-receipt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    build(**vars(parser.parse_args()))
