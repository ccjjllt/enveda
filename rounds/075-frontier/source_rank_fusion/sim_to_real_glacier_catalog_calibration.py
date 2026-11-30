"""Profile GLACIER on the actual scaffold-separated Kaggle simulation catalog."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

import frigid_synthetic_inventory as inventory
import sim_to_real_glacier_catalog as catalog
import sim_to_real_glacier_throughput as pilot


SCREEN = 'enveda-075-glacier-calibration-catalog'
SCREEN_REF = f'jiyujia/{SCREEN}/2'
SCREEN_ROWS = 'glacier_calibration_catalog.json'
SCREEN_REPORT = 'glacier_calibration_catalog_seal.json'
PILOT_REF = f'zhuating/{pilot.SLUG}/2'
TARGET, SAMPLE = 8192, 512
MINUTES, RESERVE = 300, 1.35


def sample_catalog(structures):
    bands = {str(i): [] for i in range(len(BANDS))}
    for row in structures:
        bands[str(row[3])].append(row)
    populated = {key: rows for key, rows in bands.items() if rows}
    counts = {key: len(rows) for key, rows in bands.items()}
    shares = {key: SAMPLE * len(rows) / len(structures) for key, rows in populated.items()}
    allocation = {key: max(1, int(share)) for key, share in shares.items()}
    while sum(allocation.values()) > SAMPLE:
        key = min((key for key in shares if allocation[key] > 1), key=lambda key: shares[key] - allocation[key])
        allocation[key] -= 1
    while sum(allocation.values()) < SAMPLE:
        key = max((key for key, rows in populated.items() if allocation[key] < len(rows)),
                  key=lambda key: shares[key] - allocation[key])
        allocation[key] += 1
    chosen = [rows[i * len(rows) // allocation[key]] for key, rows in populated.items()
              for i in range(allocation[key])]
    return counts, chosen


def profile_input(root, out, inventory_pin, catalog_pin):
    from tempfile import TemporaryDirectory

    source = mounted(root, INVENTORY_REF.split('/')[1], INVENTORY_REPORT)
    source_catalog = mounted(root, INVENTORY_REF.split('/')[1], CATALOG)
    if digest(source) != inventory_pin or digest(source_catalog) != catalog_pin:
        raise ValueError('The exact sealed inventory or catalog does not match')
    metadata = json.loads(source.read_bytes())
    if metadata['no_gold_export'] is not True or metadata['first_training_prefix'] != TARGET:
        raise ValueError('Expected the scaffold-separated training catalog')
    with TemporaryDirectory(prefix='glacier-calibration-screen-') as scratch:
        model, _, rdkit = load_runner(root, Path(scratch), load_weights=False)
        structures, _, rejected = select_catalog(source_catalog, TARGET, model)
    if len(structures) != TARGET:
        raise ValueError(f'Only {len(structures)} compatible rows exist for the fixed target of {TARGET}')
    counts, chosen = sample_catalog(structures)
    path = out / SCREEN_ROWS
    path.write_text(json.dumps(chosen, separators=(',', ':'), allow_nan=False) + '\n')
    result = dict(status='sealed', ref=SCREEN_REF, inventory_ref=INVENTORY_REF,
                  inventory_report_sha256=inventory_pin, inventory_catalog_sha256=catalog_pin,
                  target=TARGET, sample=len(chosen), target_band_sizes=counts, selection_rejects=dict(rejected),
                  model_pins=PINS, rdkit=rdkit, rows_sha256=digest(path), no_labels=True, competition_submission=False)
    (out / SCREEN_REPORT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def run_calibration(root, out, structures, selection, selection_report_pin):
    from collections import Counter
    from tempfile import TemporaryDirectory

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    start = monotonic()
    band_results, records, batch_runs = {}, [], []
    with TemporaryDirectory(prefix='glacier-catalog-calibration-') as scratch:
        model, predictor, rdkit = load_runner(root, Path(scratch))
        if any(not model.smiles_ok(row[0])[0] for row in structures):
            raise ValueError('The projected sample changed GLACIER compatibility')
        loaded = monotonic()
        for key, target_count in selection['target_band_sizes'].items():
            if not target_count:
                continue
            subset = [row for row in structures if str(row[3]) == key]
            predicted, batches = predict(predictor, subset)
            seconds = sum(row['seconds'] for row in batches)
            requested = len(subset) * len(ENERGIES)
            usable = [row for row in predicted if len(row['mz']) >= 4]
            complete = sum(value == len(ENERGIES) for value in Counter(row['smiles'] for row in usable).values())
            band_results[key] = dict(sample_molecules=len(subset), target_molecules=target_count,
                                     requested_spectra=requested, emitted_spectra=len(predicted),
                                     usable_spectra=len(usable), usable_full_condition_molecules=complete,
                                     inference_seconds=seconds, attempted_spectra_per_hour=3600 * requested / seconds,
                                     usable_spectra_per_hour=3600 * len(usable) / seconds,
                                     peak_cuda_bytes=torch.cuda.max_memory_allocated())
            records.extend(predicted)
            batch_runs.extend(dict(row, heavy_atom_band=int(key)) for row in batches)
    if not records:
        raise ValueError('No peaks were emitted by the calibration')
    path = out / SPECTRA
    pq.write_table(pa.Table.from_pylist(records), path, compression='zstd')
    timings = sum(row['inference_seconds'] for row in band_results.values())
    expected = TARGET * len(ENERGIES)
    estimates = [60 * row['target_molecules'] * len(ENERGIES) / row['attempted_spectra_per_hour']
                 for row in band_results.values()]
    all_usable = all(row['usable_spectra_per_hour'] > 0 for row in band_results.values())
    usable_minutes = (RESERVE * sum(
        60 * row['target_molecules'] * len(ENERGIES) / row['usable_spectra_per_hour']
        for row in band_results.values()) if all_usable else None)
    measured_ok = sum(row['usable_spectra'] for row in band_results.values())
    projected_minutes = sum(estimates) * RESERVE
    result = dict(status='measured', ref=PILOT_REF, requested_molecules=len(structures),
                  requested_spectra=len(structures) * len(ENERGIES), model_pins=PINS,
                  actual_device=torch.cuda.get_device_name(), rdkit=rdkit,
                  valid_spectra=len(records), usable_spectra=measured_ok,
                  measured_spectra_per_hour=3600 * measured_ok / timings,
                  setup_seconds=loaded - start, batch_seconds=timings, end_to_end_seconds=monotonic() - start,
                  batch_runs=batch_runs, per_band=band_results, spectra_sha256=digest(path),
                  selection_ref=SCREEN_REF, selection_report_sha256=selection_report_pin,
                  selection_rows_sha256=selection['rows_sha256'], inventory_ref=selection['inventory_ref'],
                  inventory_report_sha256=selection['inventory_report_sha256'],
                  inventory_catalog_sha256=selection['inventory_catalog_sha256'],
                  condition=dict(adduct=ION, instrument=INSTRUMENT, energies=ENERGIES),
                  projection=dict(target_molecules=TARGET, requested_spectra=expected, calibration_sample=SAMPLE,
                                  reserve=RESERVE, available_minutes=MINUTES, generation_minutes=projected_minutes,
                                  all_conditions_as_usable_minutes=usable_minutes,
                                  meets_attempt_budget=projected_minutes <= MINUTES,
                                  meets_conservative_usable_budget=usable_minutes is not None and usable_minutes <= MINUTES),
                  competition_submission=False)
    (out / REPORT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out, inventory_receipt, selection_report=None, selection_rows=None):
    document = json.loads(inventory_receipt.read_bytes())
    result = document['result']
    inventory_pin, catalog_pin = document['result_sha256'], result['sample_sha256']
    if (document['ref'] != catalog.INVENTORY_REF or document['status'] != 'VERIFIED'
            or document['kernel_status'] != 'COMPLETE' or result['no_gold_export'] is not True
            or result['first_training_prefix'] != TARGET or result['source_sha256'] != inventory.LABELS_SHA):
        raise ValueError('Expected the verified isolated catalog')
    common_names = ('GLACIER', 'WHEELS', 'PINS', 'ENERGIES', 'BANDS', 'CHUNK', 'DEVICE', 'ION', 'INSTRUMENT')
    constants = {name: getattr(pilot, name) for name in common_names}
    constants.update(TARGET=TARGET, SAMPLE=SAMPLE, MINUTES=MINUTES, RESERVE=RESERVE,
                     SCREEN_REF=SCREEN_REF, SCREEN_ROWS=SCREEN_ROWS, SCREEN_REPORT=SCREEN_REPORT,
                     PILOT_REF=PILOT_REF, REPORT=pilot.REPORT, SPECTRA=pilot.SPECTRA,
                     INVENTORY_REF=catalog.INVENTORY_REF, INVENTORY_REPORT=catalog.INVENTORY_REPORT,
                     CATALOG=catalog.CATALOG)
    context = 'Path("/kaggle/input"), Path("/kaggle/working")'
    if stage == 'projection':
        functions = (catalog.select_catalog, sample_catalog, profile_input)
        invoke = f'profile_input({context}, {inventory_pin!r}, {catalog_pin!r})'
        ref, inputs, outputs = SCREEN_REF, [catalog.INVENTORY_REF], [SCREEN_REPORT, SCREEN_ROWS]
    else:
        if selection_report is None or selection_rows is None:
            raise ValueError('The exact Kaggle CPU projection is required')
        raw_report, raw_rows = selection_report.read_bytes(), selection_rows.read_bytes()
        seal, structures = json.loads(raw_report), json.loads(raw_rows)
        if (seal['status'] != 'sealed' or seal['ref'] != SCREEN_REF or seal['target'] != TARGET
                or seal['sample'] != SAMPLE or seal['model_pins'] != pilot.PINS or seal['no_labels'] is not True
                or seal['inventory_ref'] != catalog.INVENTORY_REF or seal['inventory_report_sha256'] != inventory_pin
                or seal['inventory_catalog_sha256'] != catalog_pin or seal['rows_sha256'] != sha256(raw_rows).hexdigest()
                or len(structures) != SAMPLE or len({row[0] for row in structures}) != SAMPLE
                or sum(seal['target_band_sizes'].values()) != TARGET
                or set(str(row[3]) for row in structures) != {key for key, count in seal['target_band_sizes'].items() if count}):
            raise ValueError('The opaque projection differs from its independently sealed input')
        functions = (pilot.predict, run_calibration)
        invoke = f'run_calibration({context}, {structures!r}, {seal!r}, {sha256(raw_report).hexdigest()!r})'
        ref, inputs, outputs = PILOT_REF, [], [pilot.REPORT, pilot.SPECTRA]
    code = '\n\n'.join(('from hashlib import file_digest, sha256\nimport json\nfrom pathlib import Path\n'
                        'import sys\nfrom time import monotonic\nfrom types import SimpleNamespace',
                        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
                        *(getsource(fn) for fn in (pilot.mounted, pilot.digest, pilot.load_runner, *functions)),
                        invoke)) + '\n'
    owner, slug, _ = ref.split('/')
    compile(code, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=stage == 'pilot', enable_internet=False,
                    dataset_sources=[pilot.GLACIER, pilot.WHEELS], kernel_sources=inputs,
                    competition_sources=[], docker_image=pilot.IMAGE)
    if stage == 'pilot':
        metadata['machine_shape'] = 'NvidiaTeslaT4'
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=ref, outputs=outputs, runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('projection', 'pilot'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--inventory-receipt', type=Path, required=True)
    parser.add_argument('--selection-report', type=Path)
    parser.add_argument('--selection-rows', type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
