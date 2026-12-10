"""Score the head-swap policy on the frozen C34 and v90 negative-ion lists."""

import argparse
import json
from pathlib import Path

from build_0531_negative_rrf_replay import RUNNER as REPLAY_RUNNER
from build_e217_paired_scan_cpu import RUNNER as PAIR_RUNNER, pick_functions
from build_negative_ion_odds_cpu import PANEL, RUNNER as ODDS_RUNNER
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave26-negative-rrf-guard-cpu'
SOURCE = 'zhuating/enveda-075-wave22-negative-c34-complement-grade/1'


RUNNER = r'''
LIMITS = (2, 5, 25)
manifest_path = find_file(FROZEN_MOUNT, 'negative_c34_complement_report.json')
manifest = json.loads(manifest_path.read_bytes())
assert manifest['status'] == 'SCORED' and not manifest['competition_submission']
source = manifest_path.with_name('negative_c34_complement_frozen.json').read_bytes()
assert hashlib.sha256(source).hexdigest() == manifest['frozen_c34_and_fusion_sha256']
rows = json.loads(source)
assert len(rows) == 47


def swap(stock, c34, v90, limit):
    ranked = fuse(c34, v90)
    kind, winner = choose_action(dict.fromkeys(stock), c34, v90, ranked, 0.)
    if not winner or winner not in stock[:limit]:
        return stock
    position = stock.index(winner)
    order = stock.copy()
    order[0], order[position] = stock[position], stock[0]
    assert kind == 'consensus_head' and set(order) == set(stock)
    return order


for row in rows:
    native = row['slates']
    stock, c34, v90 = native['c34'], native['c34_outside'], native['v90_outside']
    seed = int(hashlib.sha256(row['mid'].encode()).hexdigest()[:16], 16)
    permuted = np.random.default_rng(seed).permutation(v90).tolist()
    fixed = dict(c34=stock, wide_rrf=native['outside_rrf'])
    for limit in LIMITS:
        fixed[f'head_{limit}'] = swap(stock, c34, v90, limit)
        fixed[f'permuted_{limit}'] = swap(stock, c34, permuted, limit)
    row['evaluated'] = fixed

blind = json.dumps({row['mid']: row['evaluated'] for row in rows}, separators=(',', ':')).encode()
(OUT / 'negative_rrf_guard_blind.json').write_bytes(blind)
labels = pd.read_parquet(find_file(PANEL_MOUNT, 'labels.parquet')).set_index('molecule_id', verify_integrity=True)
for row in rows:
    label = labels.loc[row['mid']]
    answer, row['scaffold'] = official_digest_and_scaf(label.truth_smiles)
    row['outside_compact'] = answer not in row['compact_pool']
    row['ranks'] = {arm: slate.index(answer) + 1 if answer in slate else 0 for arm, slate in row['evaluated'].items()}


def summarize(section):
    base = np.asarray([row['ranks']['c34'] for row in section])
    baseline = 1 / np.where(base > 0, base, np.inf)
    groups = np.unique([row['scaffold'] for row in section], return_inverse=True)[1]
    sizes = np.bincount(groups)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    result = {}
    for arm in section[0]['ranks']:
        rank = np.asarray([row['ranks'][arm] for row in section])
        rr = 1 / np.where(rank > 0, rank, np.inf)
        delta = rr - baseline
        sums = np.bincount(groups, weights=delta)
        ci = np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975])
        result[arm] = dict(mrr25=float(rr.mean()), delta=float(delta.mean()), ci95=ci.tolist(),
                           changed_head=sum(row['evaluated'][arm][:1] != row['evaluated']['c34'][:1] for row in section),
                           fixed=int(((base != 1) & (rank == 1)).sum()), broken=int(((base == 1) & (rank != 1)).sum()),
                           found=int((rank > 0).sum()))
    return dict(n=len(section), arms=result)


report = dict(status='SCORED', competition_submission=False, source_sha256=hashlib.sha256(source).hexdigest(),
              predictions_sha256=hashlib.sha256(blind).hexdigest(),
              policy='C34-channel replay with an existing shared candidate and no full submission-stage guards',
              results={'all': summarize(rows), 'outside_compact': summarize([row for row in rows if row['outside_compact']])},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'negative_rrf_guard_report.json').write_text(json.dumps(report, allow_nan=False, indent=2))
print('[negative-rrf-guard]', json.dumps(report['results']['all']), flush=True)
'''


def build(out):
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',)),
                           pick_functions(REPLAY_RUNNER, ('fuse', 'choose_action'))))
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    settings = dict(HELPERS=helpers, FROZEN_MOUNT=SOURCE.split('/')[1], PANEL_MOUNT=PANEL.split('/')[1])
    entry = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1'], kernel_sources=[PANEL, SOURCE])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    build(cli.parse_args().out)
