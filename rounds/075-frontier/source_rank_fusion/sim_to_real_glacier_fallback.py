"""Package an offline GLACIER fallback after the native synthetic route is exhausted."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from math import isclose, isfinite
from pathlib import Path
import re

import frigid_synthetic_extract as native
import frigid_synthetic_inventory as inventory
import sim_real_equal_match as match
import sim_to_real_glacier_catalog as catalog
import sim_to_real_glacier_catalog_calibration as calibration
import sim_to_real_glacier_throughput as pilot


OWNER = inventory.OWNER
NATIVE_REF = f'{OWNER}/{native.SLUG}/1'
MATCH_SLUG = f'{OWNER}/{match.SLUG}'
SLUG = f'{catalog.SLUG}-{calibration.TARGET}'
REF = f'{OWNER}/{SLUG}/1'
TARGET = calibration.TARGET
INVENTORY_REF, CATALOG, INVENTORY_REPORT = catalog.INVENTORY_REF, catalog.CATALOG, catalog.INVENTORY_REPORT
REPORT, SPECTRA = catalog.REPORT, catalog.SPECTRA


def pin(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('Expected an exact SHA-256 digest')
    return value


def native_predecessor(chain, inventory_pin):
    stages = chain.get('stages', {})
    source = stages.get('synthetic_peaks', {})
    candidate = stages.get('equal_match', {})
    if (chain.get('private') is not True or chain.get('competition_submission') is not False
            or source.get('ref') != NATIVE_REF or stages.get('catalog_inventory', {}).get('ref') != INVENTORY_REF
            or stages['catalog_inventory'].get('result_sha256') != inventory_pin):
        raise ValueError('Expected the original exact native synthetic chain for this inventory')
    if (chain.get('status') == 'REMOTE_ERROR' and chain.get('phase') == 'synthetic_peaks'
            and source.get('status') == 'REMOTE_ERROR' and source.get('kernel_status') == 'ERROR'
            and not candidate):
        return dict(ref=NATIVE_REF, state='ERROR', log_sha256=pin(source.get('log_sha256'))), f'{MATCH_SLUG}/1'
    if (chain.get('status') != 'CORPUS_LIMITED' or chain.get('phase') != 'equal_match'
            or source.get('status') != 'OUTPUT_VERIFIED' or source.get('kernel_status') != 'COMPLETE'
            or candidate.get('ref') != f'{MATCH_SLUG}/1' or candidate.get('status') != 'CORPUS_LIMITED'
            or candidate.get('kernel_status') != 'COMPLETE'):
        raise ValueError('Native extraction and matching have not established terminal insufficiency')
    outcome = candidate.get('result', {})
    peaks_pin = pin(source.get('result_sha256'))
    warmup, adapt = outcome.get('warmup_match', {}), outcome.get('adaptation', {})
    if (outcome.get('status') != 'corpus_limited' or outcome.get('synthetic_source') != 'frigid'
            or outcome.get('synthetic_ref') != NATIVE_REF or outcome.get('synthetic_seal_sha256') != peaks_pin
            or outcome.get('inventory_ref') != INVENTORY_REF or outcome.get('inventory_seal_sha256') != inventory_pin
            or outcome.get('competition_submission') is not False or outcome.get('outputs') != {}
            or warmup.get('minimum') != match.MINIMUM_WARMUP or type(warmup.get('selected')) is not int
            or not 0 <= warmup['selected'] == warmup.get('common_support') < match.MINIMUM_WARMUP
            or adapt.get('minimum') != match.MINIMUM_ADAPT or type(adapt.get('selected')) is not int
            or adapt['selected'] < match.MINIMUM_ADAPT):
        raise ValueError('Expected a native warmup shortfall with an intact common adaptation shard')
    return dict(ref=NATIVE_REF, state='CORPUS_LIMITED', peaks_sha256=peaks_pin, match_ref=candidate['ref'],
                match_sha256=pin(candidate.get('result_sha256')), pairs=warmup['selected']), f'{MATCH_SLUG}/2'


def throughput_plan(document, inventory_pin, catalog_pin):
    stages = document.get('stages', {})
    projection, timing = stages.get('projection', {}), stages.get('pilot', {})
    selection, measured = projection.get('result', {}), timing.get('result', {})
    if (document.get('status') != 'VERIFIED' or document.get('phase') != 'pilot' or document.get('private') is not True
            or document.get('internet') is not False or document.get('competition_submission') is not False
            or (projection.get('ref'), projection.get('status'), projection.get('kaggle_status'))
            != (calibration.SCREEN_REF, 'VERIFIED', 'COMPLETE')
            or (timing.get('ref'), timing.get('status'), timing.get('kaggle_status'))
            != (calibration.PILOT_REF, 'VERIFIED', 'COMPLETE')):
        raise ValueError('Expected the owner-verified exact v2 T4 calibration and its CPU projection')
    selection_pin, measured_pin = pin(projection.get('result_sha256')), pin(timing.get('result_sha256'))
    if (selection.get('ref') != calibration.SCREEN_REF or selection.get('status') != 'sealed'
            or selection.get('no_labels') is not True or selection.get('competition_submission') is not False
            or selection.get('target') != TARGET or selection.get('sample') != calibration.SAMPLE
            or selection.get('rdkit') != '2025.03.6' or selection.get('model_pins') != pilot.PINS
            or measured.get('status') != 'measured' or measured.get('ref') != calibration.PILOT_REF
            or measured.get('competition_submission') is not False or measured.get('rdkit') != selection['rdkit']
            or measured.get('model_pins') != pilot.PINS or 'T4' not in measured.get('actual_device', '')
            or measured.get('selection_ref') != calibration.SCREEN_REF
            or measured.get('selection_report_sha256') != selection_pin
            or measured.get('selection_rows_sha256') != pin(selection.get('rows_sha256'))
            or measured.get('condition') != dict(adduct=pilot.ION, instrument=pilot.INSTRUMENT, energies=list(pilot.ENERGIES))):
        raise ValueError('Calibration requires exact v2 selection, asset, cohort, conditions and device parity')
    for evidence in (selection, measured):
        if (evidence.get('inventory_ref'), evidence.get('inventory_report_sha256'), evidence.get('inventory_catalog_sha256')) != (
                INVENTORY_REF, inventory_pin, catalog_pin):
            raise ValueError('Calibration and generation must bind the identical isolated inventory')
    sizes = selection['target_band_sizes']
    metrics = measured['per_band']
    conditions = len(pilot.ENERGIES)
    if (set(sizes) != set(map(str, range(len(pilot.BANDS)))) or sum(sizes.values()) != TARGET
            or set(metrics) != {key for key, count in sizes.items() if count > 0}
            or measured.get('requested_molecules') != calibration.SAMPLE
            or measured.get('requested_spectra') != calibration.SAMPLE * conditions):
        raise ValueError('Expected all populated bands on the calibrated 8,192-molecule target')
    setup = measured['setup_seconds']
    if not isfinite(setup) or setup < 0:
        raise ValueError('Expected the measured T4 setup duration')
    attempt_seconds = usable_seconds = setup
    probe_total = full_condition_estimate = 0
    for key, rate in metrics.items():
        target, sample, seconds = rate['target_molecules'], rate['sample_molecules'], rate['inference_seconds']
        usable, full = rate['usable_spectra'], rate['usable_full_condition_molecules']
        if (target != sizes[key] or not 0 < sample <= target or rate['requested_spectra'] != sample * conditions
                or not 0 < usable <= rate['emitted_spectra'] <= rate['requested_spectra']
                or not 0 <= full * conditions <= usable or not isfinite(seconds) or seconds <= 0):
            raise ValueError('Expected measured positive T4 yield for every populated structural band')
        probe_total += sample
        attempt_seconds += calibration.RESERVE * target * seconds / sample
        usable_seconds += calibration.RESERVE * target * conditions * seconds / usable
        full_condition_estimate += target * full / sample
    reserved = measured['projection']
    if (probe_total != calibration.SAMPLE
            or not isclose((usable_seconds - setup) / 60, reserved['all_conditions_as_usable_minutes'], abs_tol=1e-6)
            or not isclose((attempt_seconds - setup) / 60, reserved['generation_minutes'], abs_tol=1e-6)
            or reserved['meets_conservative_usable_budget'] is not True
            or usable_seconds > 60 * calibration.MINUTES or full_condition_estimate < match.MINIMUM_WARMUP):
        raise ValueError('Measured usable T4 yield does not support the fixed generation budget')
    return dict(throughput_ref=calibration.PILOT_REF, throughput_report_sha256=measured_pin,
                selection_ref=calibration.SCREEN_REF, selection_report_sha256=selection_pin, target_band_sizes=sizes,
                projected_attempt_minutes=attempt_seconds / 60, projected_usable_minutes=usable_seconds / 60,
                projected_full_condition_structures=full_condition_estimate, minutes=calibration.MINUTES)


class BoundedPredictor:
    def __init__(self, predictor, deadline):
        self.predictor = predictor
        self.deadline = deadline
        self.cache = predictor.cache
        self.pcache = predictor.pcache

    def predict(self, jobs, model_deadline):
        if monotonic() >= self.deadline:
            raise TimeoutError('GLACIER reached the calibrated GPU budget')
        completed = self.predictor.predict(jobs, model_deadline)
        if monotonic() >= self.deadline:
            raise TimeoutError('GLACIER reached the calibrated GPU budget')
        return completed


def run_generation(root, out, plan):
    from collections import Counter
    from tempfile import TemporaryDirectory

    import torch

    start = monotonic()
    seal, source = [mounted(root, INVENTORY_REF.split('/')[1], name) for name in (INVENTORY_REPORT, CATALOG)]
    inventory_pin, catalog_pin = plan['inventory_report_sha256'], plan['inventory_catalog_sha256']
    if digest(seal) != inventory_pin or digest(source) != catalog_pin:
        raise ValueError('Mounted catalog differs from the independently verified inventory hashes')
    metadata = json.loads(seal.read_bytes())
    if (metadata.get('sample_sha256') != catalog_pin or metadata.get('first_training_prefix') != TARGET
            or metadata.get('no_gold_export') is not True or not torch.cuda.is_available()
            or 'T4' not in torch.cuda.get_device_name()):
        raise ValueError('Expected the original isolated 8,192 target and a calibrated T4')
    deadline = start + 60 * plan['minutes']
    with TemporaryDirectory(prefix='glacier-isolated-catalog-v2-') as scratch:
        model, predictor, rdkit = load_runner(root, Path(scratch))
        structures, chemistry, rejected = select_catalog(source, TARGET, model)
        sizes = Counter(str(row[3]) for row in structures)
        if len(structures) != TARGET or any(sizes[band] != count for band, count in plan['target_band_sizes'].items()):
            raise ValueError('The selected structures do not reproduce the actual v2 calibrated target composition')
        selected = monotonic()
        ordered = sorted(structures, key=lambda row: row[3])
        records, batches = predict(BoundedPredictor(predictor, deadline), ordered)
    profile = dict(plan, status='sealed', scope='GLACIER generation from the exact isolated calibration catalog',
                   requested_molecules=TARGET, eligible_attempted=len(structures), actual_device=torch.cuda.get_device_name(),
                   model_pins=PINS, rdkit=rdkit, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                   setup_seconds=selected - start, batch_seconds=sum(row['seconds'] for row in batches),
                   end_to_end_seconds=monotonic() - start)
    write_catalog(out, records, chemistry, rejected, profile)


def build_generation(out, inventory_receipt, throughput_receipt, native_chain):
    source, timing, chain = (json.loads(path.read_bytes()) for path in (inventory_receipt, throughput_receipt, native_chain))
    original = source.get('result', {})
    if (source.get('ref') != INVENTORY_REF or source.get('status') != 'VERIFIED'
            or source.get('kernel_status') != 'COMPLETE' or source.get('extraction_state') != 'EXPLICIT_MZ_WITNESSED'
            or original.get('no_gold_export') is not True or original.get('source_sha256') != inventory.LABELS_SHA
            or original.get('first_training_prefix') != TARGET):
        raise ValueError('Expected the verified original inventory with witnessed native m/z')
    inventory_pin, catalog_pin = pin(source.get('result_sha256')), pin(original.get('sample_sha256'))
    predecessor, match_ref = native_predecessor(chain, inventory_pin)
    plan = dict(throughput_plan(timing, inventory_pin, catalog_pin), ref=REF, inventory_ref=INVENTORY_REF,
                inventory_report_sha256=inventory_pin, inventory_catalog_sha256=catalog_pin,
                native_predecessor=predecessor, match_ref=match_ref)
    names = ('INVENTORY_REF', 'CATALOG', 'INVENTORY_REPORT', 'REPORT', 'SPECTRA', 'TARGET')
    shared = ('PINS', 'ENERGIES', 'BANDS', 'CHUNK', 'DEVICE', 'ION', 'INSTRUMENT')
    constants = {**{name: globals()[name] for name in names}, **{name: getattr(pilot, name) for name in shared}}
    functions = (pilot.mounted, pilot.digest, pilot.load_runner, pilot.predict, catalog.select_catalog,
                 catalog.write_catalog, BoundedPredictor, run_generation)
    runtime = '\n\n'.join((
        'from hashlib import file_digest, sha256\nimport json,sys\nfrom pathlib import Path'
        '\nfrom time import monotonic\nfrom types import SimpleNamespace',
        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        *(getsource(function) for function in functions),
        f"run_generation(Path('/kaggle/input'), Path('/kaggle/working'), {plan!r})\n",
    ))
    compile(runtime, SLUG, 'exec')
    options = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                   is_private=True, enable_gpu=True, enable_internet=False, machine_shape='NvidiaTeslaT4',
                   dataset_sources=[pilot.GLACIER, pilot.WHEELS], kernel_sources=[INVENTORY_REF],
                   competition_sources=[], docker_image=pilot.IMAGE)
    metadata = json.dumps(options, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=REF, match_ref=match_ref, outputs=[REPORT, SPECTRA], plan=plan,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(metadata.encode()).hexdigest())


def build_match(out, generator_manifest, generation_result, measured_receipt):
    manifest, measured = [json.loads(path.read_bytes()) for path in (generator_manifest, measured_receipt)]
    raw = generation_result.read_bytes()
    generated = json.loads(raw)
    plan = manifest['plan']
    expected_match = {'ERROR': f'{MATCH_SLUG}/1', 'CORPUS_LIMITED': f'{MATCH_SLUG}/2'}
    if (manifest.get('ref') != REF or plan.get('ref') != REF or manifest.get('match_ref') != plan.get('match_ref')
            or plan.get('match_ref') != expected_match.get(plan['native_predecessor']['state'])
            or any(generated.get(name) != value for name, value in plan.items()) or generated.get('status') != 'sealed'
            or generated.get('competition_submission') is not False or generated.get('requested_molecules') != TARGET
            or generated.get('eligible_attempted') != TARGET or 'T4' not in generated.get('actual_device', '')
            or generated.get('model_pins') != pilot.PINS or generated.get('conditions') != dict(
                instrument=pilot.INSTRUMENT, adduct=pilot.ION, declared_energies_ev=list(pilot.ENERGIES))
            or not match.MINIMUM_WARMUP <= generated.get('valid_structures', 0) <= TARGET):
        raise ValueError('Expected the exact sealed output from the authorized fallback package')
    pin(generated.get('spectra_sha256'))
    if (measured.get('ref') != match.MEASURED_REF or measured.get('status') != 'VERIFIED'
            or measured.get('kernel_status') != 'COMPLETE'):
        raise ValueError('Expected independently verified measured warmup and adaptation')
    result = match.build(out, pin(measured.get('result_sha256')), REF, sha256(raw).hexdigest(), plan['inventory_report_sha256'])
    return dict(result, ref=plan['match_ref'], native_predecessor=plan['native_predecessor'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True, dest='stage')
    generate = stages.add_parser('generate')
    generate.add_argument('--inventory-receipt', required=True, type=Path)
    generate.add_argument('--throughput-receipt', required=True, type=Path)
    generate.add_argument('--native-chain', required=True, type=Path)
    pair = stages.add_parser('match')
    pair.add_argument('--generator-manifest', required=True, type=Path)
    pair.add_argument('--generation-result', required=True, type=Path, help='Exact COMPLETE Kaggle generator seal')
    pair.add_argument('--measured-receipt', required=True, type=Path)
    for stage_parser in (generate, pair):
        stage_parser.add_argument('--out', required=True, type=Path)
    arguments = vars(parser.parse_args())
    builder = {'generate': build_generation, 'match': build_match}[arguments.pop('stage')]
    print(json.dumps(builder(**arguments), allow_nan=False))
