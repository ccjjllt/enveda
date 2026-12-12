"""Grade sealed Sanpier v1 stage rankings and transfer the old swaps by identity."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from build_0531_forward_utility_notebook import SLATE_PREDICTION_SHA
from build_0531_held_input import COMPACT, PANEL_SOURCES, RUNNER as INPUT_RUNNER
from build_0531_held_replay import SLUG as REPLAY_SLUG, STAGES
from build_e217_paired_scan_cpu import RUNNER as PAIR_RUNNER, pick_functions
from build_native_forward_utility_cpu import FORWARD_PIN, FORWARD_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave152-0531-held-score'
FORWARD_REF = f'qingyu1232/{FORWARD_SLUG}/1'
MOVES_REF = 'qingyu1232/enveda-075-wave59-forward-listwise-utility/1'


RUNNER = '''
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel, = (path for path in INPUT.rglob('rdkit-2026.3.3-*.whl') if tag in path.name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

assert rdBase.rdkitVersion == '2026.03.3'
RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
exec(HELPERS, globals())


def verified(path, expected):
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == expected, path
    return payload


@lru_cache(maxsize=30000)
def metric(smiles):
    return official_digest_and_scaf(smiles)[0]


def grade(order, gold):
    return next((i for i, key in enumerate(order, 1) if key == gold), 0)


def rr(rank):
    return 1. / rank if rank else 0.


def comparison(before, after, groups):
    a, b = np.asarray(before), np.asarray(after)
    delta = np.asarray([rr(new) - rr(old) for old, new in zip(a, b, strict=True)])
    keys, cohort = np.unique(groups, return_inverse=True)
    sizes = np.bincount(cohort)
    gains = np.bincount(cohort, weights=delta)
    sampled = np.random.default_rng(20261211).integers(0, len(keys), size=(4000, len(keys)))
    draws = gains[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
    return dict(delta=float(delta.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                top1_fixed=int(((a != 1) & (b == 1)).sum()), top1_lost=int(((a == 1) & (b != 1)).sum()),
                recovered=int(((a == 0) & (b != 0)).sum()), lost=int(((a != 0) & (b == 0)).sum()))


manifest = find_file(REPLAY_MOUNT, 'held_replay_receipt.json')
receipt = json.loads(verified(manifest, REPLAY_SHA))
assert receipt['status'] == 'BLINDED_STAGE_PREDICTIONS' and receipt['rows'] == 217
assert set(receipt['stage_sha256']) == set(STAGE_NAMES) and receipt['label_rows'] == 0
orders = {}
for stage in STAGE_NAMES:
    path = manifest.parent / 'held_stages' / (stage + '.csv')
    verified(path, receipt['stage_sha256'][stage])
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(frame) == 217 and frame.molecule_id.is_unique
    orders[stage] = {mid: list(dict.fromkeys(metric(s) for s in line.split(';')))
                     for mid, line in frame.itertuples(index=False, name=None)}

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
rows, transfers = {}, Counter()
for panel, mount in PANEL_MOUNTS.items():
    labels = bind_e180_truth(mount, compact)
    for mid, (gold, scaffold) in labels.items():
        anon = alias(panel, mid)
        stage_lists = {stage: orders[stage][anon] for stage in STAGE_NAMES}
        final = stage_lists['c2'].copy()
        if (panel, mid) in FORWARD_PACKETS:
            leader, challenger = FORWARD_PACKETS[panel, mid]
            if final[0] != leader:
                transfers['leader_changed'] += 1
            elif challenger not in final[1:5]:
                transfers['challenger_outside_top5'] += 1
            else:
                i = final.index(challenger)
                final[0], final[i] = final[i], final[0]
                transfers['same_identity_swap'] += 1
        rows[anon] = dict(panel=panel, scaffold=scaffold,
                          ranks={name: grade(order, gold) for name, order in stage_lists.items()},
                          transfer=grade(final, gold),
                          c2_head_changed=stage_lists['c2'][0] != stage_lists['before_c2'][0])
assert len(rows) == 217 and sum(transfers.values()) == 14
assert all(set(order) == set(rows) for order in orders.values())


def report_panel(selected):
    groups = [row['scaffold'] for row in selected]
    stages = {name: [row['ranks'][name] for row in selected] for name in STAGE_NAMES}
    stages['old_swap_identity_transfer'] = [row['transfer'] for row in selected]
    metrics = {name: dict(mrr25=float(np.mean([rr(rank) for rank in ranks])),
                          top1=sum(rank == 1 for rank in ranks), top5=sum(1 <= rank <= 5 for rank in ranks),
                          top25=sum(rank != 0 for rank in ranks)) for name, ranks in stages.items()}
    contrasts = [(a, b) for a, b in zip(STAGE_NAMES, STAGE_NAMES[1:])]
    contrasts += [('c2', 'old_swap_identity_transfer')]
    return dict(cases=len(selected), scaffolds=len(set(groups)), metrics=metrics,
                c2_head_changed=sum(row['c2_head_changed'] for row in selected),
                transitions={f'{a}_to_{b}': comparison(stages[a], stages[b], groups) for a, b in contrasts})


report = dict(status='SCORED', competition_submission=False, replay=REPLAY_REF, replay_sha256=REPLAY_SHA,
              historical_inputs={MOVES_REF: MOVES_SHA, FORWARD_REF: FORWARD_SHA},
              transfers=transfers, combined=report_panel(list(rows.values())),
              cohorts={panel: report_panel([r for r in rows.values() if r['panel'] == panel]) for panel in PANEL_MOUNTS})
(OUT / 'held_score_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\\n')
print(json.dumps(report['combined']), flush=True)
'''


def transfer_packets(forward, moves):
    def read(path, expected):
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f'Archived predictions differ: {path}')
        return json.loads(payload)

    rows = read(forward, FORWARD_PIN)
    stock = {(r['panel'], r['mid']): r['stock'] for r in rows}
    move_map = read(moves, SLATE_PREDICTION_SHA)['standalone']
    packets = {}
    for panel in PANEL_SOURCES:
        for mid, slot in move_map[panel]['slate_positive'].items():
            base = stock[panel, mid]
            assert 1 <= slot < 5 and slot < len(base)
            packets[panel, mid] = (base[0], base[slot])
    assert len(packets) == 14
    return packets


def build(replay, replay_sha, forward, moves, out):
    if not replay.startswith(f'zhuating/{REPLAY_SLUG}/') or not replay.split('/')[-1].isdigit():
        raise ValueError('An exact private Wave-151 replay is required')
    if len(replay_sha) != 64:
        raise ValueError('Expected the replay receipt SHA-256')
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)), pick_functions(INPUT_RUNNER, ('alias',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature',
                                                          'bind_e180_truth'))))
    vars_ = dict(HELPERS=helpers, REPLAY_REF=replay, REPLAY_SHA=replay_sha, REPLAY_MOUNT=REPLAY_SLUG,
                 PANEL_MOUNTS={p: ref.split('/')[1] for p, ref in PANEL_SOURCES.items()},
                 STAGE_NAMES=('inner', *STAGES.values()), FORWARD_PACKETS=transfer_packets(forward, moves),
                 MOVES_REF=MOVES_REF, MOVES_SHA=SLATE_PREDICTION_SHA, FORWARD_REF=FORWARD_REF,
                 FORWARD_SHA=FORWARD_PIN)
    source = ''.join(f'{name} = {value!r}\n' for name, value in vars_.items()) + RUNNER
    compile(source, SLUG, 'exec')
    compile(helpers, 'held_score_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', COMPACT],
                kernel_sources=[replay, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(source.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', required=True)
    parser.add_argument('--replay-sha', required=True)
    for name in ('forward', 'moves', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    build(**vars(parser.parse_args()))
