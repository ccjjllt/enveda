"""Use real reciprocal isomer spectra to measure structure discrimination at 20/40 eV."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_native_forward_top5_cpu import NATIVE, ROSTER, RUNNER as FORWARD_RUNNER, model_settings
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave34-reciprocal-isomer-assay'

RUNNER = r'''
from collections import Counter
from itertools import combinations

import pyarrow.parquet as pq
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

ENERGIES = (20, 40)
PROTON = 1.007276466621
LIMIT = 96
META = ('normalized_smiles', 'molecular_formula', 'ingest_lib', 'instrument_type', 'adduct',
        'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units', 'num_peaks', 'precursor_mz')


def catalogue(path, seen, cores):
    identity = lru_cache(maxsize=10000)(official_digest_and_scaf)
    by_formula, raw = defaultdict(dict), defaultdict(dict)
    count = Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32768, columns=META):
        for row in batch.to_pylist():
            index = count['rows']
            count['rows'] += 1
            key = row['ingest_lib'], row['instrument_type'], row['adduct'], row['collision_energy_orig_units']
            if key != ('enveda-180', 'timsTOF', '[M+H]+', 'eV'):
                continue
            precursor = row['precursor_mz']
            if (not precursor or not math.isfinite(precursor) or precursor <= 25. or
                    not row['num_peaks'] or row['num_peaks'] < 5 or not row['normalized_smiles']):
                continue
            try:
                energy = abs(float(row['collision_energy_orig']))
            except (TypeError, ValueError):
                continue
            if energy not in ENERGIES or row['collision_energy_ev'] != [energy]:
                continue
            scans = raw[row['normalized_smiles']]
            scan = index, precursor, row['num_peaks']
            if energy not in scans or scans[energy][2] < scan[2]:
                scans[int(energy)] = scan
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    for smiles, scans in raw.items():
        if not all(energy in scans for energy in ENERGIES):
            continue
        count['two_energies'] += 1
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) > 1:
            continue
        try:
            digest, scaffold = identity(smiles)
        except (AssertionError, RuntimeError, ValueError):
            continue
        if digest in seen or scaffold in cores or scaffold.startswith('ACYCLIC:'):
            count['roster_or_acyclic'] += 1
            continue
        theoretical = ExactMolWt(molecule) + PROTON
        if any(abs(precursor - theoretical) > theoretical * 10e-6 for _, precursor, _ in scans.values()):
            count['mass_inconsistent'] += 1
            continue
        Chem.RemoveStereochemistry(molecule)
        formula = CalcMolFormula(molecule)
        group = by_formula[formula]
        group.setdefault(digest, (smiles, scaffold, scans, fingerprint.GetFingerprint(molecule)))
    count['eligible_structures'] = sum(len(group) for group in by_formula.values())
    return by_formula, dict(count)


def choose_pairs(by_formula):
    pairs = []
    for formula, group in by_formula.items():
        options = []
        for (_, a), (_, b) in combinations(sorted(group.items()), 2):
            if any(abs(a[2][ev][1] - b[2][ev][1]) > (a[2][ev][1] + b[2][ev][1]) * 5e-6 for ev in ENERGIES):
                continue
            similarity = DataStructs.TanimotoSimilarity(a[3], b[3])
            if .60 <= similarity < 1.:
                options.append((similarity, a, b))
        if options:
            best = max(options, key=lambda option: (option[0], option[1][1] == option[2][1]))
            pairs.append((formula, *best))
    return sorted(pairs, key=lambda row: hashlib.sha256(('075-wave34/' + row[0]).encode()).digest())[:LIMIT]


def load_peaks(path, pairs):
    wanted = {row[0] for _, _, a, b in pairs for record in (a, b) for row in record[2].values()}
    result, start = {}, 0
    fields = ['ms2_mzs', 'ms2_normalized_intensities']
    parquet = pq.ParquetFile(path)
    for group in range(parquet.num_row_groups):
        stop = start + parquet.metadata.row_group(group).num_rows
        selected = sorted(index for index in wanted if start <= index < stop)
        if selected:
            all_rows = parquet.read_row_group(group, columns=fields)
            selected_rows = all_rows.take([index - start for index in selected]).to_pylist()
            for index, row in zip(selected, selected_rows, strict=True):
                result[index] = [row[field] for field in fields]
        start = stop
    if set(result) != wanted:
        raise ValueError('Not every frozen spectrum could be read back')
    return result


def contrasts(observed, left, right, precursor):
    events = []
    for index, profile in enumerate((observed, left, right)):
        mass, intensity = (np.asarray(part, dtype=float) for part in profile)
        keep = np.isfinite(mass) & np.isfinite(intensity) & (mass >= 20.) & (mass < precursor - .5) & (intensity > 0)
        if not keep.any():
            return None
        weight = np.sqrt(intensity[keep])
        events.extend((m, index, w) for m, w in zip(mass[keep], weight / weight.sum(), strict=True))
    anchor, bins = -1., []
    for mass, index, weight in sorted(events):
        if not bins or mass - anchor > .015:
            bins.append([0., 0., 0.])
            anchor = mass
        bins[-1][index] += weight
    spectrum, a, b = np.asarray(bins).T
    average = (a + b) * .5
    return float(np.dot(spectrum - average, (a - b) / (a + b + .02)))


def signed_margin(observed, left, right, precursor, mode):
    if mode == 'contrast':
        return contrasts(observed, left, right, precursor)
    a, b = [entropy_similarity(observed, prediction, precursor) for prediction in (left, right)]
    return a - b if a is not None and b is not None else None


def sealed_margins(pairs, peaks, predictions):
    rows = []
    for formula, similarity, a, b in pairs:
        arm = {}
        for ev, alternative in (ENERGIES, ENERGIES[::-1]):
            ra, rb = a[2][ev], b[2][ev]
            mass = (ra[1] + rb[1]) * .5
            other = (a[2][alternative][1] + b[2][alternative][1]) * .5
            correctly_conditioned = [predictions[(side[0], mass, ev, 'QTOF')] for side in (a, b)]
            different_energy = [predictions[(side[0], other, alternative, 'QTOF')] for side in (a, b)]
            measured = [peaks[row[0]] for row in (ra, rb)]
            shifted = [(np.asarray(mz) + .073, it) for mz, it in measured]
            if any(values is None for values in (*correctly_conditioned, *different_energy)):
                continue
            for mode in ('entropy', 'contrast'):
                for view, observations, candidates in (('actual', measured, correctly_conditioned),
                                                         ('energy', measured, different_energy),
                                                         ('shift', shifted, correctly_conditioned)):
                    margins = [signed_margin(obs, *candidates, mass, mode) for obs in observations]
                    if None not in margins:
                        arm[f'{mode}_{view}_{ev}'] = [margins[0], -margins[1]]
        rows.append(dict(formula=formula, similarity=similarity, scaffolds=[a[1], b[1]], scores=arm))
    return rows


def metric(rows, scores):
    signed = np.asarray(scores)
    overall = np.column_stack(((signed > 0).mean(axis=1) + .5 * (signed == 0).mean(axis=1),
                               (signed > 0).all(axis=1),
                               (signed.sum(axis=1) > 0) + .5 * (signed.sum(axis=1) == 0)))
    families = {}
    for first, second in (row['scaffolds'] for row in rows):
        family = families.get(first, {first}) | families.get(second, {second})
        families.update(dict.fromkeys(family, family))
    index = np.unique([min(families[row['scaffolds'][0]]) for row in rows], return_inverse=True)[1]
    sizes = np.bincount(index)
    rng = np.random.default_rng(20261210)
    samples = rng.integers(len(sizes), size=(4000, len(sizes)))
    weights = sizes[samples].sum(axis=1)
    stats = {}
    for name, values in zip(('one_spectrum', 'both', 'reciprocal_assignment'), overall.T, strict=True):
        sums = np.bincount(index, weights=values)
        stats[name] = dict(accuracy=float(values.mean()), ci95=np.quantile(sums[samples].sum(axis=1) / weights,
                                                                            [.025, .975]).tolist())
    return dict(pairs=len(rows), scaffold_groups=len(sizes), **stats)


def compare(rows):
    results = {}
    for mode in ('entropy', 'contrast'):
        keys = [f'{mode}_{view}_{energy}' for view in ('actual', 'energy', 'shift') for energy in ENERGIES]
        common = [row for row in rows if all(key in row['scores'] for key in keys)]
        if not common:
            continue
        for key in keys:
            results[key] = metric(common, [row['scores'][key] for row in common])
        for view in ('actual', 'energy', 'shift'):
            average = [np.asarray([row['scores'][f'{mode}_{view}_{energy}'] for energy in ENERGIES]).mean(axis=0)
                       for row in common]
            results[f'{mode}_{view}_mean'] = metric(common, average)
    return results


train_candidates = list(INPUT.rglob('train.parquet'))
if len(train_candidates) != 1:
    raise FileNotFoundError(f'Expected one competition train.parquet, found {train_candidates}')
train, = train_candidates
identities, scaffolds, exposure = exposure_roster()
by_formula, census = catalogue(train, identities, scaffolds)
pairs = choose_pairs(by_formula)
print('[reciprocal-isomers] census', census, 'paired formulas', len(pairs), flush=True)
peaks = load_peaks(train, pairs) if pairs else {}
requests = [(text, (a[2][ev][1] + b[2][ev][1]) * .5, ev, 'QTOF')
            for _, _, a, b in pairs for ev in ENERGIES for text in (a[0], b[0])]
predictions, runtime = author_spectra(INPUT, requests) if requests else ({}, {})
rows = sealed_margins(pairs, peaks, predictions)
raw = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'reciprocal_isomer_margins.json').write_bytes(raw)
report = dict(status='SCORED' if rows else 'NO_ELIGIBLE_PAIRS', competition_submission=False,
              source='official train/enveda-180, timsTOF native [M+H]+, exact measured 20/40 eV',
              instrument_proxy='QTOF', exposure_roster=ROSTER, exposure_roster_size=exposure,
              model=MODEL_REF, model_pins=PINS, census=census, selected_pairs=len(rows), runtime=runtime,
              margins_sha256=hashlib.sha256(raw).hexdigest(), results=compare(rows),
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'reciprocal_isomer_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[reciprocal-isomers] report', report['status'], len(rows), flush=True)
'''


def build(out, runtime_bridge):
    helpers, _, _ = panel_bundle()
    settings = dict(HELPERS=helpers, **model_settings(runtime_bridge))
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    shared = '\n'.join((pick_functions(FORWARD_RUNNER, ('pin', 'kernel_file', 'exposure_roster')),
                        pick_functions(NATIVE.split('\ndef native_scores(', 1)[0], ('author_spectra', 'entropy_similarity'))))
    source = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble
    source += '\nfrom hashlib import file_digest\n' + shared + '\n' + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1'], kernel_sources=[settings['MODEL_REF'], ROSTER],
                    competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runtime-bridge', type=Path, required=True)
    options = parser.parse_args()
    build(options.out, options.runtime_bridge)
