"""Measure the ranking value of matching a molecule's response across collision energies."""

import argparse
import json
from pathlib import Path

from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_top5_cpu import RUNNER as NATIVE_RUNNER, model_settings
from build_native_forward_utility_cpu import RUNNER as UTILITY, VOTES_PIN
from build_top5_complement_cpu import SLUG as VOTES_SLUG
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from iceberg21_msg_all_sodium import NATIVE
from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave57-forward-energy-interaction'

RUNNER = r'''
from collections import Counter
from hashlib import file_digest
from itertools import product
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

STAGE = 'vtchk_v90s2_e1'
ALPHA, FRACTION = 12., .10
VOTE_NAMES = ('ice', 'glacier')
ARMS = ('base', 'energy', 'distinct', 'joint')
FOLDS = {'e180121': ('e18096',), 'e18096': ('e180121',),
         'mb110': ('e180121', 'e18096'), 'pluskal64': ('e180121', 'e18096')}


def same_donor_pair(mid, acquisitions, donors):
    # A control must retain the energy response of the same wrong molecule.
    choices = []
    for group, _, precursor, energy, _ in acquisitions:
        by_id = defaultdict(list)
        for donor_id, position, donor in donors[group]:
            gap, energy_gap = abs(donor[2] - precursor), abs(donor[3] - energy)
            if donor_id == mid or not .05 <= gap <= 12. or energy_gap > 8.:
                continue
            mass, intensity = donor[-1]
            keep = mass < precursor - .5
            if keep.sum() >= 4:
                by_id[donor_id].append((gap, energy_gap, position, donor[3], (mass[keep], intensity[keep])))
        choices.append(by_id)
    matches = []
    for donor_id in choices[0].keys() & choices[1].keys():
        for low, high in product(choices[0][donor_id], choices[1][donor_id]):
            if low[2] != high[2] and high[3] - low[3] >= 5.:
                matches.append((low[0] + high[0], low[1] + high[1], donor_id, low[2], high[2], low[4], high[4]))
    return min(matches, key=lambda item: item[:5]) if matches else None


def plan(archive, votes):
    rows, requests = [], {}
    for panel, mount in PANEL_MOUNTS.items():
        root = find_file(mount, 'koushik_stock.csv').parent
        stock = read_csv_rankings(root / 'koushik_stock.csv')
        previous = read_csv_rankings(root / 'submission_before_vt.csv')
        virtual_file = root / 'vt_lists.json'
        virtual = json.loads(virtual_file.read_bytes()) if virtual_file.is_file() else {}
        query = root / 'effective_query_spectra.parquet'
        frame = pd.read_parquet(query) if query.is_file() else _read_ice_queries(root / 'ice_work/ice_in.json')
        scans, donors = measured_scans(frame)
        for mid, item in archive[panel].items():
            slate, prior = item['slates'][STAGE], votes[(panel, mid)]
            library = item['meta']['library_max']
            protected = item['meta']['apex_hit'] or library is None or library >= .825
            if slate != prior['slate'] or protected != prior['guarded']:
                raise ValueError(f'Prior scores disagree with the frozen slate at {panel}/{mid}')
            row = dict(panel=panel, mid=mid, stock=slate, votes=prior['votes'], scores={}, extras={}, rivals=[])
            rows.append(row)
            selected = sorted(diverse_scans(scans.get(mid, [])), key=lambda scan: scan[3])
            if protected or len(selected) != 2:
                continue
            literals = resolve(slate[:5], (stock[mid], previous[mid], (virtual.get(mid) or {}).get('smiles', ())))
            rivals = [i for i, (_, form) in enumerate(literals) if form and form == literals[0][1]]
            if len(rivals) < 2:
                continue
            conditions = [[(literals[i][0], precursor, energy, device) for i in rivals]
                          for _, device, precursor, energy, _ in selected]
            for group in conditions:
                requests.update(dict.fromkeys(group))
            donor = same_donor_pair(mid, selected, donors)
            row.update(rivals=rivals, measured=selected, conditions=conditions, donor=donor)
    if len(rows) != 391 or len(votes) != 391:
        raise ValueError('The independent four-panel roster changed')
    return rows, list(requests)


def comparison(measured, theoretical, parents):
    diag = [[entropy_similarity(peaks, pred, parent) for pred in predictions]
            for peaks, predictions, parent in zip(measured, theoretical, parents, strict=True)]
    cross = [[entropy_similarity(peaks, pred, parent) for pred in predictions]
             for peaks, predictions, parent in zip(measured, reversed(theoretical), parents, strict=True)]
    diagonal, crossed = np.asarray(diag, dtype=float), np.asarray(cross, dtype=float)
    if not np.isfinite(diagonal).all() or not np.isfinite(crossed).all():
        return None
    preference = (diagonal - crossed).mean(axis=0)
    return [diagonal.tolist(), (preference[1:] - preference[0]).tolist()]


def freeze_scores(rows, predictions):
    for row in rows:
        if not row['rivals']:
            continue
        scans, keys, donor = (row.pop(field) for field in ('measured', 'conditions', 'donor'))
        theoretical = [[predictions[key] for key in group] for group in keys]
        if any(spectrum is None for group in theoretical for spectrum in group):
            continue
        parents = [scan[2] for scan in scans]
        true = comparison([scan[-1] for scan in scans], theoretical, parents)
        if true is None:
            continue
        similarities = np.asarray([[entropy_similarity(group[0], pred, parent) for pred in group[1:]]
                                   for group, parent in zip(theoretical, parents, strict=True)], dtype=float)
        if not np.isfinite(similarities).all():
            continue
        row['scores']['real'], row['extras']['real'] = true
        row['distinct'] = (1. - similarities.mean(axis=0)).tolist()
        row['energy_gap_ev'] = scans[1][3] - scans[0][3]
        if donor is not None:
            wrong = comparison(donor[-2:], theoretical, parents)
            if wrong is not None:
                row['scores']['wrong'], row['extras']['wrong'] = wrong
                row['wrong_donor'] = donor[2]
    payload = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'forward_energy_interaction_blind.json').write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def features(row, mode, arm):
    baseline = native_features(row, mode)
    if arm == 'base':
        return baseline
    additional = {'energy': (row['extras'][mode],), 'distinct': (row['distinct'],),
                  'joint': (row['extras'][mode], row['distinct'])}
    return np.column_stack((baseline, *additional[arm]))


def swaps(rows, scale, model, mode, arm):
    choices = []
    for row in rows:
        utilities = model.predict(scale.transform(features(row, mode, arm)))
        winner = int(utilities.argmax())
        choices.append((float(utilities[winner]), row['mid'], row['rivals'][winner + 1]))
    n = math.ceil(FRACTION * len(rows))
    return {mid: pos for _, mid, pos in sorted(choices, key=lambda item: (-item[0], item[1]))[:n]}


def fit_all(rows):
    moves, fits = {}, {}
    for panel, sources in FOLDS.items():
        held = [row for row in rows if row['panel'] == panel]
        blocked_id, blocked_scaffold = ({row[key] for row in held} for key in ('target', 'scaffold'))
        fit_pool = [row for row in rows if row['panel'] in sources and row['scores'].get('real')]
        train = [row for row in fit_pool if row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        native = [row for row in held if row['scores'].get('real')]
        paired = [row for row in native if row['scores'].get('wrong')]
        fits[panel] = dict(train=len(train), dropped_reference_overlap=len(fit_pool)-len(train), eligible=len(native),
                           paired=len(paired), budget=math.ceil(FRACTION*len(native)), paired_budget=math.ceil(FRACTION*len(paired)))
        moves[panel] = dict.fromkeys(ARMS+('paired_base', 'wrong_base', 'paired_joint', 'wrong_joint'), {})
        if not train or not native:
            continue
        for arm in ARMS:
            scale, model = learn(train, 'real', arm)
            moves[panel][arm] = swaps(native, scale, model, 'real', arm)
            if arm in ('base', 'joint'):
                moves[panel]['paired_' + arm] = swaps(paired, scale, model, 'real', arm)
                moves[panel]['wrong_' + arm] = swaps(paired, scale, model, 'wrong', arm)
    return moves, fits


def summarize(rows, moves):
    _, groups = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(groups)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denom = sizes[draws].sum(axis=1)

    def metric(delta):
        by_group = np.bincount(groups, weights=delta)
        return dict(delta=float(delta.mean()), ci95=np.quantile(by_group[draws].sum(axis=1) / denom, [.025, .975]).tolist())

    arms, deltas = {}, {}
    before = np.asarray([row['before'] for row in rows])
    for arm, choices in moves.items():
        proposal = np.asarray([choices.get(row['mid'], 0) for row in rows])
        active = proposal > 0
        fixed = active & (before == proposal + 1)
        broken = active & (before == 1)
        delta = (fixed.astype(float) - broken) * (1. - 1. / (proposal + 1))
        deltas[arm] = delta
        arms[arm] = dict(**metric(delta), swaps=int(active.sum()), fixed=int(fixed.sum()), broken=int(broken.sum()))
    gaps = {arm: metric(deltas[arm] - deltas['base']) for arm in ARMS[1:]}
    gaps['paired_joint_vs_wrong'] = metric(deltas['paired_joint'] - deltas['wrong_joint'])
    gaps['paired_joint_vs_base'] = metric(deltas['paired_joint'] - deltas['paired_base'])
    return dict(n=len(rows), arms=arms, gaps=gaps)


specs = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
rows, requests = plan(specs, {(r['panel'], r['mid']): r for r in votes})
print('[forward-energy-interaction] measured conditions', len(requests), flush=True)
predictions, runtime = author_spectra(INPUT, requests) if requests else ({}, {})
frozen = freeze_scores(rows, predictions)
bind(rows)
moves, fits = fit_all(rows)
payload = json.dumps(moves, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'forward_energy_interaction_moves.json').write_bytes(payload)
panels = {panel: [row for row in rows if row['panel'] == panel] for panel in FOLDS}
enveda = panels['e180121'] + panels['e18096']
if len({row['mid'] for row in enveda}) != 217:
    raise ValueError('The development panels must contain 217 distinct case IDs')
combined = {arm: moves['e180121'][arm] | moves['e18096'][arm] for arm in moves['e180121']}
results = {panel: summarize(held, moves[panel]) for panel, held in panels.items()}
results['enveda'] = summarize(enveda, combined)
report = dict(status='SCORED', competition_submission=False, results=results, fits=fits, fraction=FRACTION,
              baseline_sha256=REBASE_SHA, frozen_sha256=frozen, moves_sha256=hashlib.sha256(payload).hexdigest(),
              model_ref=MODEL_REF, runtime=runtime, requests=len(requests), elapsed_s=round(time.monotonic()-START, 3))
(OUT / 'forward_energy_interaction_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[forward-energy-interaction] complete', json.dumps(report['results']['enveda']), flush=True)
'''


def build(out, bridge):
    helpers, mounts, sources = panel_bundle()
    helpers = pick_functions(helpers, ('find_file', '_read_ice_queries', 'official_digest_and_scaf', 'peak_signature',
                                      'bind_e180_truth', 'bind_pluskal_truth', 'bind_mb110_truth'))
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA,
                    VOTES_MOUNT=VOTES_SLUG, VOTES_PIN=VOTES_PIN, **model_settings(bridge))
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    original_features = pick_functions(UTILITY, ('features',)).replace('def features(', 'def native_features(', 1)
    learn = pick_functions(UTILITY, ('learn',)).replace('prior_only', 'arm')
    shared = '\n'.join((pick_functions(ATTRITION, ('read_pin',)), pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings', 'resolve')),
                         pick_functions(NATIVE_RUNNER, ('pin', 'kernel_file', 'scan_condition', 'measured_scans', 'diverse_scans')),
                         pick_functions(NATIVE.split('\ndef native_scores(', 1)[0], ('author_spectra', 'entropy_similarity')),
                         pick_functions(RESIDUAL, ('bind', 'position')), pick_functions(UTILITY, ('load_pinned',)),
                         original_features, learn))
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n'.join((header, preamble, shared, RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[REBASE, settings['MODEL_REF'], f'qingyu1232/{VOTES_SLUG}/1', *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bridge', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.bridge)
