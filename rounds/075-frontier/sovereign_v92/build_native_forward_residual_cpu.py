"""Test candidate-specific wrong-spectrum centering on the frozen Wave-33 predictions."""

import argparse
import json
from pathlib import Path

from build_deep_attrition_cpu import REBASE_SHA
from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_native_forward_top5_cpu import SLUG as FORWARD_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave42-native-forward-residual'
FORWARD = f'qingyu1232/{FORWARD_SLUG}/1'

RUNNER = r'''
ARMS = ('raw', 'wrong', 'half', 'subtract', 'clipped', 'two_conditions')
FRACTIONS = (.10, .25, .50, 1.)
FLOORS = (.03, .08)


def proposal(slate, rivals, values):
    winner = int(values.argmax())
    gain = float(values[winner])
    if gain <= 0.:
        return None
    return dict(candidate=slate[rivals[winner + 1]], margin=gain)


def freeze(rows):
    for row in rows:
        slate, rivals, scores = row['stock'], row['rivals'], row['scores']
        if scores['paired_real'] and len(scores['paired_real']) == len(scores['wrong']) == len(row['donors']):
            true = np.asarray(scores['paired_real'], dtype=float)
            wrong = np.asarray(scores['wrong'], dtype=float)
            if true.shape != wrong.shape or true.shape[1] != len(rivals) or rivals[0] != 0:
                raise ValueError('Paired forward model vectors do not align to the frozen candidate list')
            observed = true[:, 1:] - true[:, [0]]
            background = wrong[:, 1:] - wrong[:, [0]]
            residual = observed - background
            by_arm = dict(raw=observed.mean(axis=0), wrong=background.mean(axis=0),
                          half=(observed - .5 * background).mean(axis=0), subtract=residual.mean(axis=0),
                          clipped=(observed - np.clip(background, -.05, .05)).mean(axis=0))
            if len(true) >= 2:
                by_arm['two_conditions'] = residual.min(axis=0)
            row['proposals'] = {arm: proposal(slate, rivals, by_arm[arm]) if arm in by_arm else None for arm in ARMS}
            row['paired'] = len(true)
        else:
            row.update(proposals=dict.fromkeys(ARMS), paired=0)
        row.pop('scores')
    raw = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'native_forward_residual_proposals.json').write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def bind(rows):
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    truth = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
    truth.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
    for row in rows:
        target, scaffold = truth[row['panel']][row['mid']]
        row.update(target=target, scaffold=scaffold, before=position(row['stock'], target))


def position(slate, molecule):
    return slate.index(molecule) + 1 if molecule in slate else 0


def effect(row, arm, active):
    if not active:
        return 0., 0, 0
    chosen = row['proposals'][arm]['candidate']
    current = row['before']
    if current == 1:
        return rr(position(row['stock'], chosen)) - 1., 0, 1
    if chosen == row['target']:
        return 1. - rr(current), 1, 0
    return 0., 0, 0


def locate_budget(rows, fraction):
    by_panel = defaultdict(list)
    for index, row in enumerate(rows):
        if all(row['proposals'][arm] for arm in ARMS[:-1]):
            by_panel[row['panel']].append(index)
    by_arm = defaultdict(set)
    for candidates in by_panel.values():
        slots = math.ceil(len(candidates) * fraction)
        for arm in ARMS[:-1]:
            ranked = sorted(candidates, key=lambda j: (-rows[j]['proposals'][arm]['margin'], rows[j]['mid']))
            by_arm[arm].update(ranked[:slots])
    return by_arm


def summarize(rows):
    if not rows:
        return dict(n=0)
    _, clusters = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(clusters)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denom = sizes[draws].sum(axis=1)

    def share(delta):
        sums = np.bincount(clusters, weights=delta)
        return dict(delta=float(delta.mean()), ci95=np.quantile(sums[draws].sum(axis=1) / denom, [.025, .975]).tolist())

    def compare(selection, arms):
        result, values = {}, {}
        for arm in arms:
            submitted = selection.get(arm, set())
            delta, fixed, broken = zip(*(effect(row, arm, idx in submitted) for idx, row in enumerate(rows)), strict=True)
            values[arm] = np.asarray(delta)
            result[arm] = dict(**share(values[arm]), changes=len(submitted), fixed=sum(fixed), broken=sum(broken))
        for arm in arms:
            result[arm]['vs_raw'] = share(values[arm] - values['raw'])
        return result

    budget = {str(frac): compare(locate_budget(rows, frac), ARMS[:-1]) for frac in FRACTIONS}
    threshold = {}
    for floor in FLOORS:
        decisions = {arm: {idx for idx, row in enumerate(rows)
                            if row['proposals'][arm] is not None and row['proposals'][arm]['margin'] > floor}
                     for arm in ARMS}
        threshold[str(floor)] = compare(decisions, ARMS)
    return dict(n=len(rows), paired=sum(row['paired'] > 0 for row in rows), dual=sum(row['paired'] == 2 for row in rows),
                common_budget_population=sum(all(row['proposals'][arm] for arm in ARMS[:-1]) for row in rows),
                budget=budget, threshold=threshold)


manifest = json.loads(find_file(FORWARD_MOUNT, 'native_forward_top5_report.json').read_bytes())
if manifest['status'] != 'SCORED' or manifest['baseline_sha256'] != REBASE_SHA:
    raise ValueError('Expected the pinned Wave-33 terminal evaluation')
payload = find_file(FORWARD_MOUNT, 'native_forward_top5_blind.json').read_bytes()
if hashlib.sha256(payload).hexdigest() != manifest['predictions_sha256']:
    raise ValueError('Wave-33 candidate scores differ from the sealed report')
rows = json.loads(payload)
if len(rows) != 391:
    raise ValueError('The sealed Wave-33 roster is incomplete')
seal = freeze(rows)
bind(rows)
sections = dict(all=rows, enveda=[r for r in rows if r['panel'].startswith('e180')],
                external=[r for r in rows if not r['panel'].startswith('e180')],
                paired=[r for r in rows if r['paired']])
sections.update({panel: [r for r in rows if r['panel'] == panel] for panel in PANEL_MOUNTS})
report = dict(status='SCORED', competition_submission=False, source=FORWARD_REF,
              source_predictions_sha256=manifest['predictions_sha256'], predictions_sha256=seal,
              baseline_sha256=REBASE_SHA, results={name: summarize(section) for name, section in sections.items()},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'native_forward_residual_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[native-forward-residual] Enveda', report['results']['enveda']['paired'],
      json.dumps(report['results']['enveda']['threshold']['0.03']), flush=True)
'''


def build(out, forward=FORWARD):
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, REBASE_SHA=REBASE_SHA,
                    FORWARD_MOUNT=forward.split('/')[1], FORWARD_REF=forward)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    entry = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[forward, *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--forward', default=FORWARD)
    options = parser.parse_args()
    build(options.out, options.forward)
