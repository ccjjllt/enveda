"""Score the late Sanpier e160 stage and alternative uses of its frozen predictions."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from build_0531_held_input import COMPACT, PANEL_SOURCES, RUNNER as INPUT_RUNNER
from build_0531_held_replay import SLUG as REPLAY_SLUG
from build_0531_held_score import RUNNER as SCORE_RUNNER
from build_e217_paired_scan_cpu import RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave154-0531-e160-regrade'
BODY = '''
from rdkit.Chem import rdMolDescriptors


@lru_cache(maxsize=18000)
def formula(smiles):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))


def read_order(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(frame) == 217 and frame.molecule_id.is_unique
    outputs = {}
    for mid, line in frame.itertuples(index=False, name=None):
        by_key = {}
        for smiles in line.split(';'):
            by_key.setdefault(metric(smiles), smiles)
        assert 1 <= len(by_key) <= 25
        outputs[mid] = by_key
    return outputs


def read_member(root, folder, name):
    path = root / folder / name
    if not path.is_file():
        return {}, None
    raw = path.read_bytes()
    scores = {}
    for mid, entries in json.loads(raw).items():
        if not isinstance(entries, dict):
            continue
        by_key = {}
        for smiles, score in entries.items():
            if isinstance(score, (int, float)) and math.isfinite(score):
                try:
                    identity = metric(smiles)
                except (AssertionError, RuntimeError, ValueError):
                    continue
                by_key[identity] = max(float(score), by_key.get(identity, -math.inf))
        scores[mid] = by_key
    return scores, hashlib.sha256(raw).hexdigest()


def standardized(members, order):
    values = np.asarray([members.get(key, np.nan) for key in order])
    present = values[np.isfinite(values)]
    if len(present) < 2 or present.std() < 1e-8:
        return np.full(len(order), np.nan)
    return (values - present.mean()) / present.std()


def propose(stock, ice, glacier):
    results = {name: [] for name in ('ice_head', 'glacier_head', 'agree_head')}
    for mid, structures in stock.items():
        order = list(structures)
        if len(order) < 2:
            continue
        lead_formula = formula(structures[order[0]])
        a = standardized(ice.get(mid, {}), order)
        b = standardized(glacier.get(mid, {}), order)
        margins = dict(ice_head=a-a[0], glacier_head=b-b[0], agree_head=np.minimum(a-a[0], b-b[0]))
        for name, votes in margins.items():
            positions = [i for i in range(1, min(len(order), 5))
                         if np.isfinite(votes[i]) and votes[i] > 0 and formula(structures[order[i]]) == lead_formula]
            if positions:
                i = max(positions, key=lambda j: (votes[j], -j))
                results[name].append((float(votes[i]), mid, i))
    return {name: sorted(orders, key=lambda row: (-row[0], row[1])) for name, orders in results.items()}


manifest = find_file(REPLAY_MOUNT, 'held_replay_receipt.json')
receipt = json.loads(verified(manifest, REPLAY_SHA))
assert receipt['status'] == 'BLINDED_STAGE_PREDICTIONS' and receipt['label_rows'] == 0
root = manifest.parent
control = root / 'held_stages/c2.csv'
verified(control, receipt['stage_sha256']['c2'])
before_path = root / 'submission_pre_strat.csv'
stock = read_order(control)
before = read_order(before_path)
assert set(before) == set(stock)
ice, ice_sha = read_member(root, 'ice_work', 'ice_out.json')
glacier, glacier_sha = read_member(root, 'gl_work', 'gl_out.json')
votes = propose(stock, ice, glacier)
budget = min(15, *(len(rows) for rows in votes.values()))
selected = {name: {mid: pos for _, mid, pos in rows[:budget]} for name, rows in votes.items()}
predictions = {}
for mid, base in stock.items():
    leader = next(iter(base))
    e160 = list(before[mid])
    kept = [leader, *(key for key in e160 if key != leader)]
    joint = list(dict.fromkeys([leader, *(key for key in e160 if key in base), *base]))
    tail_offer = next((key for key in e160 if key != leader), None)
    rank2 = [leader, tail_offer, *(key for key in base if key not in (leader, tail_offer))] if tail_offer else list(base)
    arms = dict(stock=list(base), full_e160=e160, keep1_e160=kept[:25], keep1_common=joint[:25], e160_rank2=rank2[:25])
    for name, moves in selected.items():
        result = list(base)
        if mid in moves:
            i = moves[mid]
            result[0], result[i] = result[i], result[0]
        arms[name] = result
    predictions[mid] = arms
sealed = json.dumps(predictions, sort_keys=True, separators=(',', ':')).encode()
(OUT / 'e160_regrade_blind.json').write_bytes(sealed)
pin = hashlib.sha256(sealed).hexdigest()
print('Sealed assignments', pin, 'matched swaps', budget, flush=True)

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
cohorts = {}
for panel, mount in PANEL_MOUNTS.items():
    cohort = {}
    for mid, item in bind_e180_truth(mount, compact).items():
        cohort[alias(panel, mid)] = item
    cohorts[panel] = cohort
truth = {mid: item for cohort in cohorts.values() for mid, item in cohort.items()}
assert set(truth) == set(predictions) and len(truth) == 217


def score(truth):
    stock = [grade(predictions[mid]['stock'], gold) for mid, (gold, _) in truth.items()]
    groups = [scaffold for _, scaffold in truth.values()]
    report = {}
    for name in next(iter(predictions.values())):
        new = [grade(predictions[mid][name], gold) for mid, (gold, _) in truth.items()]
        report[name] = dict(mrr25=float(np.mean([rr(rank) for rank in new])),
                            top1=sum(rank == 1 for rank in new), top25=sum(bool(rank) for rank in new),
                            delta=comparison(stock, new, groups))
    return report


report = dict(status='SCORED', competition_submission=False, replay=REPLAY_REF, replay_sha256=REPLAY_SHA,
              predictions_sha256=pin, pre_strat_sha256=hashlib.sha256(before_path.read_bytes()).hexdigest(),
              member_sha256={'ice': ice_sha, 'glacier': glacier_sha}, coverage={n: len(v) for n, v in votes.items()},
              equal_swap_budget=budget, combined=score(truth), cohorts={n: score(gold) for n, gold in cohorts.items()})
(OUT / 'e160_regrade_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\\n')
print(json.dumps(report['combined']), flush=True)
'''


def build(replay_receipt, out):
    receipt = replay_receipt.read_bytes()
    assert json.loads(receipt)['status'] == 'BLINDED_STAGE_PREDICTIONS'
    replay = f'zhuating/{REPLAY_SLUG}/1'
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)), pick_functions(INPUT_RUNNER, ('alias',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature',
                                                          'bind_e180_truth'))))
    vars_ = dict(HELPERS=helpers, REPLAY_REF=replay, REPLAY_SHA=sha256(receipt).hexdigest(),
                 REPLAY_MOUNT=REPLAY_SLUG, PANEL_MOUNTS={p: r.split('/')[1] for p, r in PANEL_SOURCES.items()})
    setup = SCORE_RUNNER.split('manifest = find_file(', 1)[0]
    source = ''.join(f'{k} = {v!r}\n' for k, v in vars_.items()) + setup + BODY
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, language='python', kernel_type='script', code_file='run.py',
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
