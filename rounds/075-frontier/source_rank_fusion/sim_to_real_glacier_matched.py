"""Package GLACIER simulation on the independently sealed training-matched public roster."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path

import frigid_matched_catalog as roster
import sim_real_equal_match as match
import sim_to_real_glacier_catalog as catalog
import sim_to_real_glacier_catalog_calibration as calibration
import sim_to_real_glacier_throughput as pilot
from sim_to_real_glacier_fallback import BoundedPredictor, pin, throughput_plan


SLUG = 'enveda-075-glacier-training-matched-8192'
ROSTER_REF = f'jiyujia/{roster.SLUG}/1'
ROSTER_SEAL, ROSTER_ROWS = roster.RESULT, roster.SELECTION
TARGET, MINIMUM = calibration.TARGET, match.MINIMUM_WARMUP
ENERGIES, ION = pilot.ENERGIES, pilot.ION
REPORT, SPECTRA = catalog.REPORT, catalog.SPECTRA


def group_roster(path, expected_structures, expected_rows):
    import pyarrow.parquet as pq

    indexes, aliases = {}, set()
    columns = ['selection_index', 'spectrum_id', 'smiles', 'official_key', 'published_ion']
    table = pq.read_table(path, columns=columns)
    for row in table.to_pylist():
        index, alias = row['selection_index'], row['spectrum_id']
        identity = (row['smiles'], row['official_key'])
        if (not alias or alias in aliases or row['published_ion'] != ION
                or not all(identity) or not isinstance(index, int) or not 0 <= index < expected_structures):
            raise ValueError('Invalid acquisition in the frozen roster')
        aliases.add(alias)
        entry = indexes.setdefault(index, [identity, 0])
        if entry[0] != identity:
            raise ValueError('Inconsistent identity within one selected structure')
        entry[1] += 1
    rows = list(indexes.values())
    counts = {identity[0]: n for identity, n in rows}
    if (table.num_rows != expected_rows or len(counts) != expected_structures
            or len({identity[1] for identity, _ in rows}) != expected_structures
            or any(not 1 <= n <= len(ENERGIES) for n in counts.values())):
        raise ValueError('Frozen roster cardinality or acquisition count changed')
    return {smiles for smiles, n in counts.items() if n == len(ENERGIES)}


def run(root, out, plan):
    from collections import Counter, defaultdict
    from tempfile import TemporaryDirectory

    import torch

    start = monotonic()
    roster_slug = plan['training_roster_ref'].split('/')[1]
    seal, path = (mounted(root, roster_slug, name) for name in (ROSTER_SEAL, ROSTER_ROWS))
    if digest(seal) != plan['training_roster_seal_sha256'] or digest(path) != plan['training_roster_rows_sha256']:
        raise ValueError('The exact sealed training-matched catalog changed')
    triple = group_roster(path, plan['requested_molecules'], plan['training_roster_declared_spectra'])
    if len(triple) < plan['declared_three_scan_matches_lower_bound']:
        raise ValueError('The roster does not reproduce the proven three-scan match bound')
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name():
        raise ValueError('Expected a calibrated Tesla T4')
    with TemporaryDirectory(prefix='glacier-training-matched-') as scratch:
        model, predictor, rdkit = load_runner(root, Path(scratch))
        structures, candidates, rejected = select_catalog(path, plan['requested_molecules'], model)
        ready = monotonic()
        compatible_matches = triple & set(candidates)
        if len(compatible_matches) >= plan['min_pairs']:
            records, batches = predict(BoundedPredictor(predictor, start + 60 * plan['minutes']),
                                       sorted(structures, key=lambda row: row[3]))
        else:
            records, batches = [], []

    energies = defaultdict(set)
    for row in records:
        if normal_peaks(row['mz'], row['intensity']) is not None:
            energies[row['smiles']].add(row['collision_energy_ev'])
    complete = {key for key, seen in energies.items() if seen == set(ENERGIES)}
    proven = len(complete & compatible_matches)
    actual_device = torch.cuda.get_device_name()
    info = dict(plan, actual_device=actual_device, rdkit=rdkit, source_three_scan_identities=len(triple),
                eligible_attempted=len(structures), attempted_matches=len(compatible_matches),
                matched_three_scan_identities=proven,
                attempted_by_band=dict(Counter(str(row[3]) for row in structures)),
                setup_seconds=ready - start, batch_seconds=sum(row['seconds'] for row in batches),
                end_to_end_seconds=monotonic() - start, competition_submission=False)
    if proven < plan['min_pairs']:
        info.update(status='corpus_limited', usable_three_scan_identities=len(complete))
        (out / REPORT).write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
        print(json.dumps(info, allow_nan=False), flush=True)
        return
    accepted = [row for row in records if row['smiles'] in complete and normal_peaks(row['mz'], row['intensity']) is not None]
    if len(accepted) != len(ENERGIES) * len(complete):
        raise ValueError('Generated identities do not each have exactly three valid energy conditions')
    rejected['incomplete_three_energies'] += len(structures) - len(complete)
    write_catalog(out, accepted, candidates, rejected, info)


def build(out, owner='jiyujia', minutes=30):
    doc = json.loads((roster.REFS / '075-frigid-matched-catalog-2026-11-30.json').read_bytes())
    timing = json.loads((roster.REFS / '075-glacier-training-throughput-v2-2026-11-30.json').read_bytes())
    stage = doc['stages']['selection']
    select = stage['result']
    if ((doc['ref'], doc['status'], stage['ref'], stage['status'], stage['kaggle_status'])
            != (ROSTER_REF, 'VERIFIED', ROSTER_REF, 'VERIFIED', 'COMPLETE')
            or doc['competition_submission'] is not False or select['status'] != 'sealed'
            or select['no_gold_export'] is not True or select['competition_submission'] is not False
            or select['adduct'] != ION or select['minimum_pairs'] != MINIMUM
            or (select['target'], select['selected_structures'], select['matched_support']) != (TARGET,) * 3
            or (select['inventory_ref'], select['measured_ref']) != (match.INVENTORY_REF, match.MEASURED_REF)
            or select['mass_bin_width'] != match.MASS_WIDTH or select['heavy_bin_width'] != match.HEAVY_WIDTH):
        raise ValueError('Expected the exact isolated roster with every structure matched')
    match.check_holdouts(select)
    rows = select['selected_rows']
    lower = rows - (len(ENERGIES) - 1) * TARGET
    if type(rows) is not int or not MINIMUM <= lower <= TARGET:
        raise ValueError('The frozen roster cannot prove sufficient three-acquisition matches')
    inventory_pin = pin(select['inventory_report_sha256'])
    catalog_pin = pin(select['inventory_catalog_sha256'])
    calibrated = throughput_plan(timing, inventory_pin, catalog_pin)
    rates = timing['stages']['pilot']['result']
    slowest = min(row['usable_spectra_per_hour'] for row in rates['per_band'].values())
    worst_band_minutes = rates['setup_seconds'] / 60 + 60 * len(ENERGIES) * TARGET * calibration.RESERVE / slowest
    if type(minutes) is not int or not isfinite(worst_band_minutes) or not worst_band_minutes <= minutes <= 60:
        raise ValueError('The bounded generation duration must cover the slowest calibrated band')
    ref = f'{owner}/{SLUG}/1'
    plan = dict(ref=ref, inventory_ref=match.INVENTORY_REF, inventory_report_sha256=inventory_pin,
                inventory_catalog_sha256=catalog_pin, measured_ref=match.MEASURED_REF,
                measured_seal_sha256=pin(select['measured_seal_sha256']), training_roster_ref=ROSTER_REF,
                training_roster_seal_sha256=pin(stage['result_sha256']),
                training_roster_rows_sha256=pin(select['selection_sha256']), training_roster_declared_spectra=rows,
                requested_molecules=TARGET, min_pairs=MINIMUM, declared_three_scan_matches_lower_bound=lower,
                throughput_ref=calibrated['throughput_ref'],
                throughput_report_sha256=calibrated['throughput_report_sha256'],
                worst_calibrated_band_minutes=worst_band_minutes, minutes=minutes, model_pins=pilot.PINS)
    own_names = ('ROSTER_SEAL', 'ROSTER_ROWS', 'REPORT', 'SPECTRA')
    pilot_names = ('PINS', 'ENERGIES', 'BANDS', 'CHUNK', 'DEVICE', 'ION', 'INSTRUMENT')
    constants = {**{name: globals()[name] for name in own_names},
                 **{name: getattr(pilot, name) for name in pilot_names}}
    functions = (pilot.mounted, pilot.digest, pilot.load_runner, catalog.select_catalog, BoundedPredictor, pilot.predict,
                 match.normal_peaks, catalog.write_catalog, group_roster, run)
    script = '\n\n'.join((
        'from hashlib import file_digest, sha256\nimport json, sys\nfrom math import isfinite\nfrom pathlib import Path'
        '\nfrom time import monotonic\nfrom types import SimpleNamespace',
        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        *(getsource(function) for function in functions),
        f"run(Path('/kaggle/input'), Path('/kaggle/working'), {plan!r})\n",
    ))
    compile(script, SLUG, 'exec')
    meta = dict(id=ref.rsplit('/', 1)[0], title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=True, enable_internet=False, machine_shape='NvidiaTeslaT4',
                dataset_sources=[pilot.GLACIER, pilot.WHEELS], kernel_sources=[ROSTER_REF],
                competition_sources=[], docker_image=pilot.IMAGE)
    body = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(script)
    (out / 'kernel-metadata.json').write_text(body)
    return dict(ref=ref, plan=plan, outputs=[REPORT, SPECTRA], metadata_sha256=sha256(body.encode()).hexdigest(),
                runtime_sha256=sha256(script.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--owner', choices=('jiyujia', 'zhuating'), default='jiyujia')
    cli.add_argument('--minutes', type=int, default=30)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
