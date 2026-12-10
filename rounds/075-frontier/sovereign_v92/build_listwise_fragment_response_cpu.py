"""Test fragment intensity changes across collision energies on frozen slates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_e217_paired_scan_cpu import pick_functions
from build_forward_energy_interaction_cpu import SLUG as ENERGY_SLUG
from build_listwise_energy_cpu import ENERGY_PIN, LISTWISE_PIN, RUNNER as ENERGY
from build_native_forward_listwise_cpu import RUNNER as SLATE, SLUG as LISTWISE_SLUG
from build_native_forward_utility_cpu import FORWARD_PIN, FORWARD_SLUG, RUNNER as UTILITY


SLUG = 'enveda-075-wave83-listwise-fragment-response'
ENERGY_PACKAGE_SHA = 'e71989129b3cbc89968651ca47713907cf6a3f3c8313e0a62978aec93ba35956'

RUNNER = r'''
import gzip

BIN_WIDTH = .02


def fragment_vector(spectrum, precursor, size):
    mass, intensity = map(np.asarray, spectrum)
    valid = (np.isfinite(mass) & np.isfinite(intensity) & (mass >= 20.)
             & (mass < precursor - .5) & (intensity > 0.))
    positions = mass[valid] / BIN_WIDTH
    lower = np.floor(positions).astype(int)
    upper_weight = positions - lower
    amplitude = np.sqrt(intensity[valid])
    vector = (np.bincount(lower, amplitude * (1. - upper_weight), minlength=size)
              + np.bincount(lower + 1, amplitude * upper_weight, minlength=size))
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0. else vector


def response(low_high, precursors, size):
    low, high = [fragment_vector(spectrum, precursor, size)
                 for spectrum, precursor in zip(low_high, precursors, strict=True)]
    change = high - low
    # Keep tiny changes near zero instead of magnifying them to unit length.
    return change / max(float(np.linalg.norm(change)), .10)


def measure(jobs, predictions, prior):
    measurements = {}
    parity = defaultdict(Counter)
    largest_error = defaultdict(dict)
    for item in jobs:
        key = item['panel'], item['mid']
        tally = parity[key[0]]
        anchor = prior[key]
        if item['stock'] != anchor['stock'] or item['rivals'] != anchor['rivals']:
            raise ValueError(f'The Wave-57 roster changed at {key}')
        if not anchor['scores'].get('real'):
            continue
        scans, keys = item['measured'], item['conditions']
        parents = [scan[2] for scan in scans]
        observed = [scan[-1] for scan in scans]
        theoretical = [[predictions[key] for key in group] for group in keys]
        if any(spectrum is None for group in theoretical for spectrum in group):
            tally['missing_prediction'] += 1
            continue
        if not score_matches(observed, theoretical, parents, anchor['scores']['real'],
                             'real', tally, largest_error[key[0]]):
            continue
        size = int(max(parents) / BIN_WIDTH) + 2
        trajectories = np.asarray([response(pair, parents, size) for pair in zip(*theoretical, strict=True)])
        result = {'real': (trajectories @ response(observed, parents, size)).tolist()}
        if anchor['scores'].get('wrong'):
            donor = item['donor']
            if donor is None or donor[2] != anchor['wrong_donor']:
                tally['wrong_donor_changed'] += 1
            elif score_matches(donor[-2:], theoretical, parents, anchor['scores']['wrong'],
                               'wrong', tally, largest_error[key[0]]):
                result.update(donor=donor[2], wrong=(trajectories @ response(donor[-2:], parents, size)).tolist())
        measurements[key] = result
    return measurements, {panel: dict(parity[panel], max_absolute_error=largest_error[panel]) for panel in FOLDS}


def score_matches(observed, theoretical, parents, anchor, view, tally, largest_error):
    current = comparison(observed, theoretical, parents)
    if current is None:
        tally[f'{view}_unmatched'] += 1
        return False
    error = float(np.abs(np.asarray(current[0]) - np.asarray(anchor)).max())
    largest_error[view] = max(error, largest_error.get(view, 0.))
    valid = error <= 1e-5
    tally[f'{view}_matched' if valid else f'{view}_unmatched'] += 1
    return valid


def response_features(rows, mode):
    features, mask = slate_features(rows, mode)
    extra = np.zeros(mask.shape)
    for i, row in enumerate(rows):
        value = row['response'].get(mode)
        if value is not None:
            extra[i, :len(row['rivals'])] = value
    return np.concatenate((features, extra[..., None]), axis=-1), mask


def decisions(rows, training, paired):
    view = 'paired_real' if paired else 'real'
    base = fit_slate(training, view)
    model = fit_slate(training, view, encode=response_features)
    old = rank_swaps(rows, view, base, slate_features)
    new = rank_swaps(rows, view, model, response_features)
    cap = math.ceil(len(rows) * FRACTION)
    plans = dict(base=select(old, cap), base_positive=select(old, cap, True),
                 response=select(new, cap), response_positive=select(new, cap, True))
    used = len(plans['response_positive'])
    plans['base_at_response_budget'] = select(old, used)
    if paired:
        control = [dict(row, response={'paired_real': row['response'].get('wrong')}) for row in rows]
        wrong = rank_swaps(control, view, model, response_features)
        plans.update(response_wrong=select(wrong, cap), response_wrong_at_real_budget=select(wrong, used))
    return plans


archive = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
votes = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
frozen = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
energy = load_pinned(ENERGY_MOUNT, 'forward_energy_interaction_blind.json', ENERGY_PIN)
baseline = load_pinned(LISTWISE_MOUNT, 'native_forward_listwise_moves.json', LISTWISE_PIN)
vote_rows = {(row['panel'], row['mid']): row for row in votes}
energy_rows = {(row['panel'], row['mid']): row for row in energy}
jobs, requests = plan(archive, vote_rows)
if len(jobs) != 391 or len(requests) != 2062 or len(energy_rows) != len(frozen):
    raise ValueError('The registered four-panel input changed')
print('[fragment-response] measured conditions', len(requests), flush=True)
predicted, runtime = author_spectra(INPUT, requests)
condition_bytes = json.dumps(requests, separators=(',', ':'), allow_nan=False).encode()
spectra = json.dumps([predicted[request] for request in requests], separators=(',', ':'), allow_nan=False).encode()
spectra_digest = hashlib.sha256(spectra).hexdigest()
(OUT / 'listwise_fragment_response_predictions.json.gz').write_bytes(gzip.compress(spectra, mtime=0))
measured, parity = measure(jobs, predicted, energy_rows)
print('[fragment-response] verified Wave-57 parity', json.dumps(parity), flush=True)
features = [dict(panel=panel, mid=mid, **value) for (panel, mid), value in measured.items()]
blind = json.dumps(features, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_fragment_response_blind.json').write_bytes(blind)
print('[fragment-response] sealed', len(features), hashlib.sha256(blind).hexdigest(), flush=True)

for row in frozen:
    vote = vote_rows[row['panel'], row['mid']]
    if row['stock'] != vote['slate']:
        raise ValueError('The Wave-59 candidate slate changed')
    row.update(votes=vote['votes'], guarded=vote['guarded'], response={})
bind(frozen)
roster = {(row['panel'], row['mid']): row for row in frozen}
coverage = {panel: {'real': 0, 'paired': 0} for panel in FOLDS}
for key, value in measured.items():
    row = roster[key]
    if row['rivals'] != energy_rows[key]['rivals']:
        raise ValueError(f'Candidate alignment changed between Wave-33 and Wave-57 at {key}')
    row['response']['real'] = value['real']
    coverage[key[0]]['real'] += 1
    donor = roster.get((key[0], value.get('donor')))
    if (donor is not None and row['scores']['paired_real'] and row['target'] != donor['target']
            and row['scaffold'] != donor['scaffold']):
        row['response'].update(paired_real=value['real'], wrong=value['wrong'])
        coverage[key[0]]['paired'] += 1

panels = {name: [row for row in frozen if row['panel'] == name] for name in FOLDS}
panels['enveda'] = panels['e180121'] + panels['e18096']
plans = {}
for evaluation, paired in (('standalone', False), ('paired', True)):
    plan_by_panel = plans[evaluation] = {}
    for panel, sources in FOLDS.items():
        held = panels[panel]
        blocked_id, blocked_scaffold = ({row[key] for row in held} for key in ('target', 'scaffold'))
        training = [row for source in sources for row in panels[source] if eligible(row, paired)
                    and row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, paired)]
        plan_by_panel[panel] = decisions(queries, training, paired)
        if plan_by_panel[panel]['base_positive'] != baseline[evaluation][panel]['slate_positive']:
            raise ValueError(f'Wave-59 base choices did not reproduce for {evaluation}/{panel}')
    plan_by_panel['enveda'] = {arm: plan_by_panel['e180121'][arm] | plan_by_panel['e18096'][arm]
                              for arm in plan_by_panel['e180121']}

sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_fragment_response_moves.json').write_bytes(sealed)
contrasts = dict(response_vs_base=('response', 'base'),
                 response_vs_base_positive=('response_positive', 'base_positive'),
                 response_vs_equal_base=('response_positive', 'base_at_response_budget'))
paired_contrasts = contrasts | dict(response_vs_wrong=('response', 'response_wrong'),
                                   positive_vs_wrong=('response_positive', 'response_wrong_at_real_budget'))
results = {mode: {panel: grade(panels[panel], moves, paired_contrasts if mode == 'paired' else contrasts)
                  for panel, moves in plan_by_panel.items()} for mode, plan_by_panel in plans.items()}
report = dict(status='SCORED', competition_submission=False, prediction_sha256=hashlib.sha256(sealed).hexdigest(),
              feature_sha256=hashlib.sha256(blind).hexdigest(), energy_sha256=ENERGY_PIN,
              baseline_moves_sha256=LISTWISE_PIN, coverage=coverage, results=results, runtime=runtime,
              conditions_sha256=hashlib.sha256(condition_bytes).hexdigest(), spectra_sha256=spectra_digest,
              parity=parity, requests=len(requests),
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'listwise_fragment_response_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[fragment-response] complete', json.dumps({mode: result['enveda'] for mode, result in results.items()}), flush=True)
'''


def build(out, energy):
    raw = (energy / 'run.py').read_bytes()
    if sha256(raw).hexdigest() != ENERGY_PACKAGE_SHA:
        raise ValueError('Expected the exact Wave-57 author forward package')
    source = raw.decode().split("\nspecs = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)", 1)[0]
    settings = dict(FORWARD_MOUNT=FORWARD_SLUG, FORWARD_PIN=FORWARD_PIN, ENERGY_MOUNT=ENERGY_SLUG,
                    ENERGY_PIN=ENERGY_PIN, LISTWISE_MOUNT=LISTWISE_SLUG, LISTWISE_PIN=LISTWISE_PIN)
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    helpers = '\n'.join((SLATE[:SLATE.index('\ndef slate_features')],
                         pick_functions(SLATE, ('slate_features', 'fit_slate', 'slate_probabilities', 'slate_gain', 'select')),
                         pick_functions(UTILITY, ('eligible', 'grade')),
                         pick_functions(ENERGY, ('rank_swaps',))))
    code = '\n'.join((header, source, helpers, RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = json.loads((energy / 'kernel-metadata.json').read_bytes())
    metadata.update(id=f'qingyu1232/{SLUG}', title=SLUG)
    metadata['kernel_sources'] += [f'qingyu1232/{slug}/{version}' for slug, version in (
        (FORWARD_SLUG, 1), (ENERGY_SLUG, 1), (LISTWISE_SLUG, 2))]
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--energy', type=Path, required=True)
    build(**vars(parser.parse_args()))
