"""Check whether small-budget raw spectral proposals work without the donor gate."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_top5_cpu import SLUG as FORWARD_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave50-native-forward-budget-transfer'

RUNNER = r'''
FRACTION = .10
MODES = dict(standalone='real', matched_real='paired_real', matched_wrong='wrong')


def prepare(rows):
    for row in rows:
        slate, rivals, scores = row['stock'], row['rivals'], row['scores']
        choices = {}
        for arm, mode in MODES.items():
            values = np.asarray(scores[mode], dtype=float)
            if values.size:
                if values.ndim != 2 or values.shape[1] != len(rivals) or rivals[0] != 0:
                    raise ValueError('Frozen same-formula coordinates changed')
                choices[arm] = proposal(slate, rivals, (values[:, 1:] - values[:, [0]]).mean(axis=0))
            else:
                choices[arm] = None
        row['proposals'] = choices
    return rows


def rank_margins(rows, arm, matched=False):
    return sorted((row for row in rows if row['proposals'][arm] is not None
                   and (not matched or (row['proposals']['matched_real'] and row['proposals']['matched_wrong']))),
                  key=lambda row: (-row['proposals'][arm]['margin'], row['mid']))


def budget(rows):
    decisions = {}
    for arm in MODES:
        ranked = rank_margins(rows, arm, matched=arm != 'standalone')
        decisions[arm] = {row['mid'] for row in ranked[:math.ceil(FRACTION * len(ranked))]}
    return decisions


def transferable(rows, calibration):
    decisions, cutoffs = {}, {}
    for arm in MODES:
        ref = rank_margins(calibration, arm, matched=arm != 'standalone')
        count = math.ceil(FRACTION * len(ref))
        cutoff = ref[count - 1]['proposals'][arm]['margin'] if count else None
        cutoffs[arm] = cutoff
        live = rank_margins(rows, arm, matched=arm != 'standalone')
        decisions[arm] = {row['mid'] for row in live if cutoff is not None and row['proposals'][arm]['margin'] >= cutoff}
    return decisions, cutoffs


def grade(rows, decisions):
    if not rows:
        return dict(n=0)
    _, clusters = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(clusters)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denom = sizes[draws].sum(axis=1)

    def metric(values):
        totals = np.bincount(clusters, weights=values)
        return dict(delta=float(values.mean()), ci95=np.quantile(totals[draws].sum(axis=1) / denom, [.025, .975]).tolist())

    results, displacements = {}, {}
    for arm in MODES:
        active = decisions[arm]
        changes, fixed, broken = zip(*(effect(row, arm, row['mid'] in active) for row in rows), strict=True)
        displacements[arm] = np.asarray(changes)
        results[arm] = dict(**metric(displacements[arm]), swaps=sum(row['mid'] in active for row in rows),
                            fixed=sum(fixed), broken=sum(broken))
    return dict(n=len(rows), proposals={arm: len(rank_margins(rows, arm, matched=arm != 'standalone')) for arm in MODES},
                arms=results, paired_gain=metric(displacements['matched_real'] - displacements['matched_wrong']))


stock_file = find_file(FORWARD_MOUNT, 'native_forward_top5_blind.json')
raw = stock_file.read_bytes()
if hashlib.sha256(raw).hexdigest() != SOURCE_PIN:
    raise ValueError('The sealed native forward predictions changed')
all_rows = prepare(json.loads(raw))
dataset = {panel: [row for row in all_rows if row['panel'] == panel] for panel in PANEL_MOUNTS}
if len(all_rows) != 391 or len(dataset['e180121']) != 121 or len(dataset['e18096']) != 96:
    raise ValueError('Expected the registered four validation panels')
actions = {panel: budget(rows) for panel, rows in dataset.items()}
transport = {}
for panel, calibration in (('e180121', 'e18096'), ('e18096', 'e180121'), ('mb110', 'e180121')):
    moves, cutoffs = transferable(dataset[panel], dataset[calibration])
    transport[panel] = (calibration, cutoffs, moves)
frozen = dict(local={panel: {arm: sorted(ids) for arm, ids in rules.items()} for panel, rules in actions.items()},
              transport={panel: dict(calibration=src, cutoffs=cutoffs, ids={arm: sorted(ids) for arm, ids in rules.items()})
                         for panel, (src, cutoffs, rules) in transport.items()})
sealed = json.dumps(frozen, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'native_forward_budget_transfer_moves.json').write_bytes(sealed)

bind(all_rows)
report = dict(status='SCORED', competition_submission=False, budget=FRACTION, source_sha256=SOURCE_PIN,
              predictions_sha256=hashlib.sha256(sealed).hexdigest(),
              local={panel: grade(rows, actions[panel]) for panel, rows in dataset.items()},
              transport={panel: dict(calibration=src, cutoffs=cutoffs, **grade(dataset[panel], moves))
                         for panel, (src, cutoffs, moves) in transport.items()},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'native_forward_budget_transfer_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[native-forward-budget-transfer]', json.dumps(report['transport']), flush=True)
'''


def build(out, receipt):
    report = json.loads(receipt.read_bytes())
    if report['status'] != 'SCORED' or report['results']['enveda']['n'] != 217:
        raise ValueError('Expected the Wave-42 terminal receipt')
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FORWARD_MOUNT=FORWARD_SLUG,
                    SOURCE_PIN=report['source_predictions_sha256'])
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    shared = pick_functions(RESIDUAL, ('proposal', 'bind', 'position', 'effect'))
    source = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + shared + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[f'qingyu1232/{FORWARD_SLUG}/1', *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.receipt)
