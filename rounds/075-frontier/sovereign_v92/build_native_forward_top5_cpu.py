"""Package the author ICEBERG 2.1 native protonated top-five evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import HERE, pick_functions
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE

sys.path.insert(0, str(HERE.parent / 'library_support'))
from iceberg21_msg_all_sodium import FORWARD, NATIVE, receipt, replace_once


SLUG = 'enveda-075-wave33-native-forward-top5-cpu'
ROSTER = 'qingyu1232/enveda-075-wave17-msg-public-roster/1'

RUNNER = r'''
from collections import Counter
from hashlib import file_digest

STAGE = 'vtchk_v90s2_e1'
MARGINS = (.03, .08, .15)
VIEWS = ('real', 'shift', 'paired_real', 'wrong')
candidate_identity = lru_cache(maxsize=12000)(candidate_identity)


def pin(path, expected):
    with path.open('rb') as handle:
        if file_digest(handle, 'sha256').hexdigest() != expected:
            raise ValueError(f'Pinned input changed: {path.name}')
    return path


def kernel_file(inputs, ref, name):
    if inputs != INPUT:
        raise ValueError(f'Unexpected input root: {inputs}')
    return find_file(ref.split('/')[1], name)


def scan_condition(record):
    if str(record.get('adduct', '')).strip() not in ('[M+H]+', '[M+H]1+'):
        return None
    instrument = str(record.get('instrument_type', '')).casefold().replace('-', ' ')
    if 'tims' in instrument:
        group, author_device = 'timsTOF', 'QTOF'
    elif 'qtof' in instrument or ('quadrupole' in instrument and ('time of flight' in instrument or 'tof' in instrument)):
        group, author_device = 'QTOF', 'QTOF'
    elif 'orbitrap' in instrument or ('ftms' in instrument and 'icr' not in instrument):
        group, author_device = 'Orbitrap', 'Orbitrap'
    else:
        return None
    values = record.get('collision_energy_ev')
    if values is None:
        return None
    values = np.asarray(values, dtype=float).ravel()
    if values.size != 1 or not np.isfinite(values[0]) or not 0 < values[0] <= 150:
        return None
    precursor = float(record['precursor_mz'])
    if not math.isfinite(precursor) or precursor <= 25:
        return None
    mass = np.asarray(record['ms2_mzs'], dtype=float)
    intensity = np.asarray(record['ms2_normalized_intensities'], dtype=float)
    if mass.ndim != 1 or mass.shape != intensity.shape:
        return None
    valid = np.isfinite(mass) & np.isfinite(intensity) & (mass >= 20.) & (mass < precursor - .5) & (intensity > 0)
    if valid.sum() < 4:
        return None
    order = np.argsort(-intensity[valid], kind='stable')[:120]
    return (group, author_device, precursor, float(values[0]), (mass[valid][order], intensity[valid][order]))


def measured_scans(frame):
    scans, donors = defaultdict(list), defaultdict(list)
    for record in frame.to_dict('records'):
        spec = scan_condition(record)
        if spec is None:
            continue
        mid = str(record['molecule_id'])
        scans[mid].append(spec)
        donors[spec[0]].append((mid, len(scans[mid]), spec))
    return scans, donors


def diverse_scans(scans):
    if not scans:
        return []
    first = max(scans, key=lambda s: len(s[4][0]))
    alternate = [s for s in scans if s[0] == first[0] and abs(s[3] - first[3]) >= 5.]
    if not alternate:
        return [first]
    return [first, max(alternate, key=lambda s: (len(s[4][0]), abs(s[3] - first[3])))]


def wrong_scan(mid, scan, donors):
    group, _, precursor, energy, _ = scan
    viable = []
    for key, index, donor in donors[group]:
        gap = abs(donor[2] - precursor)
        energy_gap = abs(energy - donor[3])
        if key == mid or not .05 <= gap <= 12. or energy_gap > 8.:
            continue
        mass, intensity = donor[-1]
        keep = mass < precursor - .5
        if keep.sum() >= 4:
            viable.append((gap, energy_gap, key, index, (mass[keep], intensity[keep])))
    return min(viable, key=lambda r: r[:4]) if viable else None


def freeze_inputs(archive):
    jobs, requests = [], {}
    for panel, mount in PANEL_MOUNTS.items():
        root = find_file(mount, 'koushik_stock.csv').parent
        stock = read_csv_rankings(root / 'koushik_stock.csv')
        before = read_csv_rankings(root / 'submission_before_vt.csv')
        virtual = json.loads((root / 'vt_lists.json').read_bytes()) if (root / 'vt_lists.json').is_file() else {}
        query = root / 'effective_query_spectra.parquet'
        frame = pd.read_parquet(query) if query.is_file() else _read_ice_queries(root / 'ice_work/ice_in.json')
        scans, donors = measured_scans(frame)
        for mid, entry in archive[panel].items():
            slate = entry['slates'][STAGE]
            library = entry['meta']['library_max']
            guarded = entry['meta']['apex_hit'] or library is None or library >= .825
            selected = diverse_scans(scans.get(mid, []))
            rivals, prepared = [], []
            if not guarded and selected:
                records = resolve(slate[:5], (stock[mid], before[mid], (virtual.get(mid) or {}).get('smiles', ())))
                formula = records[0][1] if records else ''
                rivals = [i for i, (_, form) in enumerate(records) if form and form == formula]
                if len(rivals) >= 2:
                    for scan in selected:
                        _, device, precursor, energy, _ = scan
                        keys = [(records[i][0], precursor, energy, device) for i in rivals]
                        requests.update(dict.fromkeys(keys))
                        prepared.append((scan, wrong_scan(mid, scan, donors), keys))
            jobs.append((panel, mid, slate, rivals, prepared, selected[0][0] if selected else None))
        print('[native-forward] eligible inputs', panel, len(scans), 'unique requests', len(requests), flush=True)
    if len(jobs) != 391:
        raise ValueError(f'Unexpected locked panel size: {len(jobs)}')
    return jobs, list(requests)


def score_jobs(jobs, predictions):
    rows = []
    for panel, mid, slate, rivals, prepared, instrument in jobs:
        scores = {view: [] for view in VIEWS}
        donors = []
        for scan, control, keys in prepared:
            predictions_at_condition = [predictions[key] for key in keys]
            if any(s is None for s in predictions_at_condition):
                continue
            _, _, precursor, energy, measured = scan
            real = [entropy_similarity(measured, s, precursor) for s in predictions_at_condition]
            shift = [entropy_similarity((measured[0] + .073, measured[1]), s, precursor)
                     for s in predictions_at_condition]
            if None in real or None in shift:
                continue
            scores['real'].append(real)
            scores['shift'].append(shift)
            if control is not None:
                gap, ce_gap, key, _, spectrum = control
                wrong = [entropy_similarity(spectrum, s, precursor) for s in predictions_at_condition]
                if None not in wrong:
                    scores['paired_real'].append(real)
                    scores['wrong'].append(wrong)
                    donors.append(dict(molecule=key, precursor_gap=gap, energy_gap=ce_gap, query_energy=energy))
        rows.append(dict(panel=panel, mid=mid, instrument=instrument, stock=slate, rivals=rivals,
                         planned_scans=len(prepared), scores=scores, donors=donors))
    return rows


def after_swap(row, truth, view, floor, consensus=False):
    slate = row['stock']
    spectra = row['scores'][view]
    if not spectra or (consensus and len(spectra) < 2):
        return rank_of(slate, truth), False
    arr = np.asarray(spectra)
    margins = arr[:, 1:] - arr[:, [0]]
    effect = margins.min(axis=0) if consensus else margins.mean(axis=0)
    winner = int(effect.argmax())
    if effect[winner] <= floor:
        return rank_of(slate, truth), False
    head = row['rivals'][winner + 1]
    order = slate.copy()
    order[0], order[head] = order[head], order[0]
    return rank_of(order, truth), True


def rank_of(slate, truth):
    return slate.index(truth) + 1 if truth in slate else 0


def exposure_roster():
    path = kernel_file(INPUT, ROSTER, 'msg_public_roster_seal.json')
    seal = json.loads(pin(path, ROSTER_SEAL).read_bytes())
    compact = pin(path.with_name('msg_public_roster_smiles.json'), seal['roster_sha256'])
    literal = json.loads(compact.read_bytes())
    if len(literal) != seal['unique_smiles']:
        raise ValueError('Unexpected released MassSpecGym roster size')
    identities, scaffolds = set(), set()
    for smiles in literal:
        try:
            identity, scaffold = official_digest_and_scaf(smiles)
        except (AssertionError, RuntimeError, ValueError):
            continue
        identities.add(identity)
        scaffolds.add(scaffold)
    return identities, scaffolds, len(literal)


def bind(rows):
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
    truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
    identities, scaffolds, literals = exposure_roster()
    for row in rows:
        truth, scaffold = truths[row['panel']][row['mid']]
        row.update(truth=truth, scaffold=scaffold, rank=rank_of(row['stock'], truth),
                   independent=(truth not in identities and scaffold not in scaffolds and not scaffold.startswith('ACYCLIC:')))
    return dict(release=ROSTER, literals=literals, resolved_identities=len(identities), resolved_scaffolds=len(scaffolds))


def report_group(rows):
    initial = np.asarray([row['rank'] for row in rows])
    original_rr = 1 / np.where(initial > 0, initial, np.inf)
    clusters = np.unique([row['scaffold'] for row in rows], return_inverse=True)[1]
    size = np.bincount(clusters)
    draws = np.random.default_rng(20261210).integers(len(size), size=(4000, len(size)))
    totals = size[draws].sum(axis=1)
    arms = {}
    for floor, consensus in [(margin, False) for margin in MARGINS] + [(.03, True)]:
        changes = {}
        for view in VIEWS:
            ranks, flips = zip(*(after_swap(row, row['truth'], view, floor, consensus) for row in rows), strict=True)
            rank = np.asarray(ranks)
            delta = 1 / np.where(rank > 0, rank, np.inf) - original_rr
            changes[view] = delta
            arms[f'{view}_{floor:.2f}' + ('_consensus' if consensus else '')] = dict(
                delta=float(delta.mean()), ci95=interval(delta, clusters, draws, totals), swaps=sum(flips),
                fixed=int(((initial != 1) & (rank == 1)).sum()), broken=int(((initial == 1) & (rank != 1)).sum()))
        paired = changes['paired_real'] - changes['wrong']
        arms[f'pair_gap_{floor:.2f}' + ('_consensus' if consensus else '')] = dict(
            delta=float(paired.mean()), ci95=interval(paired, clusters, draws, totals))
    return dict(n=len(rows), stock=float(original_rr.mean()),
                scored={view: sum(bool(r['scores'][view]) for r in rows) for view in VIEWS},
                planned=sum(bool(r['planned_scans']) for r in rows),
                two_scans=sum(len(r['scores']['real']) == 2 for r in rows),
                recoverable=sum(r['rank'] > 1 and r['rank'] - 1 in r['rivals'] and bool(r['scores']['real']) for r in rows),
                arms=arms)


def interval(delta, clusters, draws, totals):
    sums = np.bincount(clusters, weights=delta)
    return np.quantile(sums[draws].sum(axis=1) / totals, [.025, .975]).tolist()


archive = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
jobs, requests = freeze_inputs(archive)
predictions, runtime = author_spectra(INPUT, requests) if requests else ({}, {})
rows = score_jobs(jobs, predictions)
raw = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'native_forward_top5_blind.json').write_bytes(raw)
sealed = hashlib.sha256(raw).hexdigest()
print('[native-forward] sealed score tables', len(rows), sealed, flush=True)
exposure = bind(rows)
groups = dict(all=rows, enveda=[r for r in rows if r['panel'].startswith('e180')],
              external=[r for r in rows if not r['panel'].startswith('e180')],
              enveda_independent=[r for r in rows if r['panel'].startswith('e180') and r['independent']],
              exact_device=[r for r in rows if r['instrument'] in ('Orbitrap', 'QTOF')],
              timstof_proxy=[r for r in rows if r['instrument'] == 'timsTOF'],
              paired_coverage=[r for r in rows if r['scores']['wrong']])
groups.update({panel: [r for r in rows if r['panel'] == panel] for panel in PANEL_MOUNTS})
report = dict(status='SCORED', competition_submission=False, baseline_sha256=REBASE_SHA, predictions_sha256=sealed,
              author_model=MODEL_REF, checkpoint_pins=PINS, runtime=runtime, exposure=exposure, request_count=len(requests),
              policy='Measured eV, original protonated scans, same-formula top-five swap after library and Apex protection. '
                     'Wrong scans match instrument, ion, mass and collision energy. timsTOF uses the QTOF token as proxy.',
              results={name: report_group(group) for name, group in groups.items() if group},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'native_forward_top5_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[native-forward] scored', len(rows), report['results']['enveda']['scored'], flush=True)
'''


def model_settings(bridge_path):
    model = receipt('075-wave15-iceberg-msg-all-tensor-comparison-2026-12-09.json')
    expected = receipt('075-wave17-iceberg-msg-all-cpu-bridge-2026-12-10.json')
    roster = receipt('075-wave17-msg-public-roster-2026-12-10.json')
    bridge_raw = bridge_path.read_bytes()
    if hashlib.sha256(bridge_raw).hexdigest() != expected['report_sha256']:
        raise ValueError('Unexpected author CPU runtime receipt')
    bridge = json.loads(bridge_raw)
    models = [model['checkpoints'][model['roles'][kind][0]] for kind in ('generator', 'intensity')]
    pins = {row['output']: row['sha256'] for row in models}
    pins.update(source=model['source']['sha256'], wheelhouse=bridge['wheelhouse']['sha256'])
    runtime = dict(ref=expected['ref'], seal=expected['report_sha256'],
                   **{key: bridge['smoke']['versions'][key] for key in ('torch', 'rdkit')})
    source = replace_once(FORWARD, "adduct=['[M+Na]+']", "adduct=['[M+H]+']")
    settings = dict(PINS=pins, RUNTIME=runtime, MODEL_REF=expected['ref'], MODEL_SEAL=bridge['source_asset_seal_sha256'],
                    MODEL_COMMIT=model['source']['commit'], MODEL_FILES=[row['output'] for row in models],
                    FORWARD_CODE=source, ROSTER=ROSTER, ROSTER_SEAL=roster['report_sha256'])
    return settings


def build(out, runtime_bridge):
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA,
                    **model_settings(runtime_bridge))
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    shared = '\n'.join((pick_functions(ATTRITION, ('read_pin',)),
                        pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings', 'resolve')),
                        pick_functions(NATIVE.split('\ndef native_scores(', 1)[0],
                                       ('author_spectra', 'entropy_similarity'))))
    # candidate_identity references Counter at call time, after RUNNER imports it.
    source = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + shared + '\n' + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[REBASE, settings['MODEL_REF'], ROSTER, *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runtime-bridge', type=Path, required=True)
    options = parser.parse_args()
    build(options.out, options.runtime_bridge)
