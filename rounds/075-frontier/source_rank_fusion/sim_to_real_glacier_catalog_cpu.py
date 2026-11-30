"""Prepare a CPU-only GLACIER alternative for the frozen 8,192-structure catalog."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re

import frigid_synthetic_inventory as inventory
import sim_to_real_glacier_catalog as catalog
import sim_to_real_glacier_throughput as pilot


OWNER = 'jiyujia'
SLUG = 'enveda-075-glacier-isolated-catalog-cpu-8192'
SIZE, CHECK_AT = 8192, 256
RESERVE = 1.35
CPU_REF = 'jiyujia/enveda-075-whuf-catalog-glacier-rank/1'
CPU_SEAL = 'b19ccf2ea11697faee528e5d63a045e89aa2e6d31be465c0fddfb963daedfe37'
CPU_RECEIPT = (Path(__file__).resolve().parents[3] / 'data/references/'
               '075-whuf-catalog-glacier-rank-2026-11-28.json')
INVENTORY_REF, CATALOG, INVENTORY_REPORT = catalog.INVENTORY_REF, catalog.CATALOG, catalog.INVENTORY_REPORT
REPORT, SPECTRA = catalog.REPORT, catalog.SPECTRA


def load_cpu(root, scratch):
    import torch

    package = mounted(root, 'casmi26-glacier', 'gl_runner.py').parent
    wheel_root = mounted(root, 'casmi26-iceberg', 'ice_runner.py').parent / 'wheels'
    if any(digest(package / path) != pin for path, pin in PINS.items()):
        raise ValueError('Published GLACIER runner or model changed')
    sys.path.insert(0, str(package))
    import gl_runner

    log = gl_runner.Log()
    version = gl_runner.setup_env(SimpleNamespace(pkg=str(package), site=str(scratch / 'gl_site'),
                                                   wheels=str(wheel_root), any_rdkit=False), log)
    if version != '2025.03.6':
        raise ValueError(f'Unexpected GLACIER-specific RDKit runtime {version}')
    torch.set_num_threads(2)
    predictor = gl_runner.Predictor(gl_runner.load_model(str(package), 'cpu', log), 'cpu', 24, log)
    return gl_runner, predictor, version


def predict_cpu(predictor, structures, started, minutes):
    import numpy as np
    import torch

    deadline = started + minutes * 60.0
    first = structures[0][0]
    with torch.inference_mode():
        if not predictor.predict({(first, ION, INSTRUMENT, ev) for ev in ENERGIES}, float('inf')):
            raise RuntimeError('CPU warmup did not complete')
    predictor.cache.clear()
    predictor.pcache.clear()
    records, batch_seconds, observed_projection = [], 0.0, None
    for offset in range(0, len(structures), CHUNK):
        if monotonic() >= deadline:
            raise TimeoutError('GLACIER catalog reached its declared CPU budget')
        block = structures[offset:offset + CHUNK]
        jobs = {(smiles, ION, INSTRUMENT, ev) for smiles, _, _, _ in block for ev in ENERGIES}
        now = monotonic()
        with torch.inference_mode():
            if not predictor.predict(jobs, float('inf')):
                raise RuntimeError(f'GLACIER CPU prediction stopped at molecule {offset}')
        batch_seconds += monotonic() - now
        for smiles, _, _, _ in block:
            for energy in ENERGIES:
                pair = predictor.cache.get((smiles, ION, INSTRUMENT, energy))
                if pair is None:
                    continue
                mz, intensity = (np.asarray(values, dtype=np.float64) for values in pair)
                if mz.ndim != 1 or mz.shape != intensity.shape:
                    raise ValueError('Unexpected aligned spectrum arrays')
                keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
                if keep.any():
                    records.append(dict(smiles=smiles, collision_energy_ev=energy,
                                        mz=mz[keep].tolist(), intensity=intensity[keep].tolist()))
        predictor.cache.clear()
        predictor.pcache.clear()
        done = offset + len(block)
        if done == CHECK_AT:
            projection = monotonic() - started + batch_seconds * (len(structures) / done - 1.) * RESERVE
            observed_projection = projection / 60.0
            print(json.dumps(dict(cpu_probe_molecules=done, projected_minutes=observed_projection)), flush=True)
            if projection > minutes * 60.0:
                raise TimeoutError('The measured 256-molecule CPU probe exceeds the declared budget with reserve')
        if (offset // CHUNK) % 4 == 0:
            print(f'CPU simulated {len(records)} spectra after {done} molecules', flush=True)
    if monotonic() >= deadline:
        raise TimeoutError('Completed simulation exceeds the declared CPU budget')
    return records, batch_seconds, observed_projection


def run_cpu(root, out, source_pin, catalog_pin, minutes, estimate, ref):
    from tempfile import TemporaryDirectory

    import torch

    started = monotonic()
    scope = INVENTORY_REF.split('/')[1]
    seal = mounted(root, scope, INVENTORY_REPORT)
    sample = mounted(root, scope, CATALOG)
    if digest(seal) != source_pin or digest(sample) != catalog_pin:
        raise ValueError('Mounted catalog differs from the verified source hashes')
    source = json.loads(seal.read_bytes())
    if (source['status'] != 'inventoried' or source['sample_sha256'] != catalog_pin
            or source['source_sha256'] != LABELS_SHA or source['first_training_prefix'] != SIZE
            or source['no_gold_export'] is not True or not SIZE <= source['selected_structures'] <= 32768):
        raise ValueError('Expected the exact holdout-isolated first catalog prefix')
    with TemporaryDirectory(prefix='glacier-isolated-cpu-') as scratch:
        runner, predictor, rdkit = load_cpu(root, Path(scratch))
        structures, candidates, rejected = select_catalog(sample, SIZE, runner)
        selected = monotonic()
        records, batch_seconds, projection = predict_cpu(predictor, structures, started, minutes)
    profile = dict(ref=ref, inventory_ref=INVENTORY_REF, inventory_report_sha256=source_pin,
                   inventory_catalog_sha256=catalog_pin,
                   scope='Generated simulation on CPU, without measured precursor or held labels',
                   model_pins=PINS, requested_molecules=SIZE, eligible_attempted=len(structures),
                   actual_device='cpu', rdkit=rdkit, torch=str(torch.__version__),
                   setup_seconds=selected - started, batch_seconds=batch_seconds,
                   end_to_end_seconds=monotonic() - started, requested_minutes=minutes,
                   historical_cpu_projection=estimate, observed_cpu_projection_minutes=projection)
    write_catalog(out, records, candidates, rejected, profile)


def cpu_projection(path):
    document = json.loads(path.read_bytes())
    sample = document.get('seal', {})
    condition = dict(adduct=pilot.ION, instrument=pilot.INSTRUMENT, input_energy_ev=40.0)
    if (document.get('prediction') != CPU_REF or document.get('prediction_status') != 'COMPLETE'
            or document.get('seal_sha256') != CPU_SEAL or sample.get('status') != 'sealed'
            or sample.get('runner_sha256') != pilot.PINS['gl_runner.py']
            or sample.get('weights_sha256') != pilot.PINS['ckpt/glacier.pt']
            or sample.get('rdkit') != '2025.03.6' or sample.get('device') != 'cpu'
            or sample.get('fixed_condition') != condition or sample.get('predicted_structures') != 5119
            or not sample.get('wall_seconds', 0) > 0):
        raise ValueError('Expected the sealed historical CPU timing using the same pinned GLACIER')
    conditions = SIZE * len(pilot.ENERGIES)
    minutes = sample['wall_seconds'] * conditions / sample['predicted_structures'] / 60.0
    return dict(ref=CPU_REF, seal_sha256=CPU_SEAL, historical_single_energy_spectra=sample['predicted_structures'],
                historical_wall_seconds=sample['wall_seconds'], requested_conditions=conditions,
                extrapolated_minutes=minutes, extrapolated_with_reserve_minutes=RESERVE * minutes,
                reserve_factor=RESERVE, scope='Single-energy WHUF timing extrapolation. Same-model three-energy '
                                               'prefix measures its own pace before continuing.')


def runtime_source(source_pin, sample_pin, minutes, estimate, ref):
    own = ('INVENTORY_REF', 'CATALOG', 'INVENTORY_REPORT', 'REPORT', 'SPECTRA', 'SIZE', 'CHECK_AT', 'RESERVE')
    from_pilot = ('PINS', 'ENERGIES', 'BANDS', 'CHUNK', 'ION', 'INSTRUMENT')
    names = {name: globals()[name] for name in own}
    names.update({name: getattr(pilot, name) for name in from_pilot}, LABELS_SHA=inventory.LABELS_SHA)
    base = ('from hashlib import file_digest, sha256\nimport json,sys\nfrom pathlib import Path\n'
            'from time import monotonic\nfrom types import SimpleNamespace')
    definitions = (pilot.mounted, pilot.digest, catalog.select_catalog, catalog.write_catalog,
                   load_cpu, predict_cpu, run_cpu)
    call = (f"run_cpu(Path('/kaggle/input'), Path('/kaggle/working'), {source_pin!r}, {sample_pin!r}, "
            f'{minutes}, {estimate!r}, {ref!r})\n')
    runtime = '\n\n'.join((base, '\n'.join(f'{name}={value!r}' for name, value in names.items()),
                           *(getsource(fn) for fn in definitions), call))
    compile(runtime, SLUG, 'exec')
    return runtime


def build(out, inventory_receipt, minutes, cpu_receipt=CPU_RECEIPT):
    proof = json.loads(inventory_receipt.read_bytes())
    result = proof.get('result', {})
    source_pin, sample_pin = proof.get('result_sha256'), result.get('sample_sha256')
    if (proof.get('ref') != INVENTORY_REF or proof.get('status') != 'VERIFIED'
            or proof.get('kernel_status') != 'COMPLETE' or proof.get('extraction_state') != 'MZ_SCHEMA_NOT_VERIFIED'
            or result.get('status') != 'inventoried' or result.get('no_gold_export') is not True
            or result.get('source_sha256') != inventory.LABELS_SHA or result.get('first_training_prefix') != SIZE
            or any(not re.fullmatch('[0-9a-f]{64}', pin or '') for pin in (source_pin, sample_pin))):
        raise ValueError('Expected verified same-owner catalog and the documented native-peak fallback decision')
    estimate = cpu_projection(cpu_receipt)
    if estimate['extrapolated_with_reserve_minutes'] > minutes:
        raise ValueError('Historical CPU projection with reserve exceeds the declared budget')
    ref = f'{OWNER}/{SLUG}/1'
    source = runtime_source(source_pin, sample_pin, minutes, estimate, ref)
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[pilot.GLACIER, pilot.WHEELS],
                kernel_sources=[INVENTORY_REF], competition_sources=[], docker_image=pilot.IMAGE)
    raw_meta = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw_meta)
    return dict(ref=ref, outputs=[REPORT, SPECTRA], estimate=estimate,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(raw_meta.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--inventory-receipt', type=Path, required=True)
    cli.add_argument('--minutes', type=int, required=True)
    cli.add_argument('--cpu-receipt', type=Path, default=CPU_RECEIPT)
    print(json.dumps(build(**vars(cli.parse_args()))))
