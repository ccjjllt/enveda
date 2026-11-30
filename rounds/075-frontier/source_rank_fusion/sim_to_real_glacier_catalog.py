"""Simulate protonated peaks from an exact scaffold-separated public structure catalog."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
import re

import frigid_synthetic_inventory as inventory
import sim_to_real_glacier_throughput as pilot


SLUG = 'enveda-075-glacier-isolated-catalog'
INVENTORY_REF = f'{inventory.OWNER}/{inventory.SLUG}/1'
PILOT_REF = f'zhuating/{pilot.SLUG}/1'
CATALOG, INVENTORY_REPORT = inventory.SAMPLE, inventory.REPORT
REPORT, SPECTRA = 'glacier_isolated_peaks_seal.json', 'glacier_isolated_peaks.parquet'


def select_catalog(path, size, runner):
    from collections import Counter

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    RDLogger.DisableLog('rdApp.*')
    columns = ['selection_index', 'smiles', 'official_key', 'raw_key', 'heavy_atoms', 'precursor_formula']
    rows = pq.read_table(path, columns=columns).to_pylist()
    structures, metadata, rejected = [], {}, Counter()
    seen_indexes, seen_keys = set(), set()
    for row in sorted(rows, key=lambda r: r['selection_index']):
        index, smiles, key = row['selection_index'], row['smiles'], row['official_key']
        if index in seen_indexes:
            continue
        seen_indexes.add(index)
        if key in seen_keys:
            raise ValueError('Duplicate normalized identity across source selection indexes')
        seen_keys.add(key)
        mol = Chem.MolFromSmiles(smiles)
        heavy = row['heavy_atoms']
        if (mol is None or mol.GetNumHeavyAtoms() != heavy or Chem.GetFormalCharge(mol) != 0
                or len(Chem.GetMolFrags(mol)) != 1 or CalcMolFormula(mol) != row['precursor_formula']):
            rejected['incompatible_neutral_molecule'] += 1
            continue
        if not runner.smiles_ok(smiles)[0]:
            rejected['unsupported_glacier_structure'] += 1
            continue
        band = next(i for i, (lo, hi) in enumerate(BANDS) if lo <= heavy < hi)
        metadata[smiles] = row
        structures.append((smiles, heavy, CalcExactMolWt(mol), band))
        if len(structures) == size:
            break
    if len(structures) < min(size, 4096):
        raise ValueError('Insufficient compatible sealed catalog support for the matched study')
    return structures, metadata, rejected


def write_catalog(out, records, candidates, rejected, profile):
    from collections import Counter

    import pyarrow as pa
    import pyarrow.parquet as pq

    accepted = []
    for row in records:
        if len(row['mz']) < 4:
            rejected['fewer_than_four_valid_peaks'] += 1
            continue
        item = candidates[row['smiles']]
        energy = row['collision_energy_ev']
        alias = 'gl_' + sha256(f"{item['official_key']}/{energy}".encode()).hexdigest()[:24]
        accepted.append(dict(item, spectrum_id=alias, source_ref=profile['ref'], adduct=ION, instrument=INSTRUMENT,
                             collision_energy_value=energy, collision_energy_units='eV',
                             native_precursor_mz=None, mz=row['mz'], intensity=row['intensity']))
    count = Counter(row['official_key'] for row in accepted)
    if len(count) < min(profile['requested_molecules'], 4096):
        raise ValueError('Fewer than 4,096 isolated structures have usable simulated peaks')
    path = out / SPECTRA
    table = pa.Table.from_pylist(accepted).set_column(
        list(accepted[0]).index('native_precursor_mz'), 'native_precursor_mz', pa.nulls(len(accepted), pa.float64()))
    pq.write_table(table, path, compression='zstd')
    profile.update(status='sealed', conditions=dict(instrument=INSTRUMENT, adduct=ION, declared_energies_ev=ENERGIES),
                   valid_structures=len(count), valid_spectra=len(accepted),
                   full_condition_structures=sum(n == len(ENERGIES) for n in count.values()),
                   dropped=dict(rejected), spectra_sha256=digest(path), competition_submission=False)
    (out / REPORT).write_text(json.dumps(profile, indent=2, allow_nan=False) + '\n')
    print(json.dumps(profile, allow_nan=False), flush=True)


def run(root, out, source_pin, catalog_pin, pilot_pin, size, ref):
    from tempfile import TemporaryDirectory

    import torch

    start = monotonic()
    seal = mounted(root, INVENTORY_REF.split('/')[1], INVENTORY_REPORT)
    catalog = mounted(root, INVENTORY_REF.split('/')[1], CATALOG)
    if digest(seal) != source_pin or digest(catalog) != catalog_pin:
        raise ValueError('Mounted catalog differs from the independently verified source hashes')
    source = json.loads(seal.read_bytes())
    if (source['sample_sha256'] != catalog_pin or source['no_gold_export'] is not True
            or not 8192 <= source['selected_structures'] <= 32768):
        raise ValueError('The mounted inventory does not describe the frozen isolated public catalog')
    with TemporaryDirectory(prefix='glacier-isolated-catalog-') as scratch:
        model, predictor, rdkit = load_runner(root, Path(scratch))
        structures, candidates, rejected = select_catalog(catalog, size, model)
        selected = monotonic()
        records, batches = predict(predictor, structures)
    profile = dict(status='sealed', ref=ref, inventory_ref=INVENTORY_REF, inventory_report_sha256=source_pin,
                   inventory_catalog_sha256=catalog_pin, throughput_ref=PILOT_REF,
                   throughput_report_sha256=pilot_pin, scope='Generated simulation, no measured precursor or held labels',
                   model_pins=PINS, requested_molecules=size, eligible_attempted=len(structures),
                   actual_device=torch.cuda.get_device_name(), rdkit=rdkit,
                   peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                   setup_seconds=selected - start, batch_seconds=sum(row['seconds'] for row in batches),
                   end_to_end_seconds=monotonic() - start)
    write_catalog(out, records, candidates, rejected, profile)


def build(owner, size, minutes, out, inventory_receipt, throughput_receipt):
    source, measured = (json.loads(p.read_bytes()) for p in (inventory_receipt, throughput_receipt))
    catalog = source.get('result', {})
    profile = measured.get('result', {})
    source_pin, catalog_pin, pilot_pin = (source.get('result_sha256'), catalog.get('sample_sha256'),
                                          measured.get('result_sha256'))
    if (source.get('ref') != INVENTORY_REF or source.get('status') != 'VERIFIED'
            or source.get('kernel_status') != 'COMPLETE' or catalog.get('no_gold_export') is not True
            or source.get('extraction_state') != 'MZ_SCHEMA_NOT_VERIFIED'
            or catalog.get('source_sha256') != inventory.LABELS_SHA
            or measured.get('ref') != PILOT_REF or measured.get('status') != 'VERIFIED'
            or measured.get('kernel_status') != 'COMPLETE' or profile.get('model_pins') != pilot.PINS
            or 'T4' not in profile.get('actual_device', '') or profile.get('requested_spectra') != 1536
            or any(not re.fullmatch('[0-9a-f]{64}', pin or '') for pin in (source_pin, catalog_pin, pilot_pin))):
        raise ValueError('Expected exact fallback inventory and a verified native T4 measurement')
    per_hour = profile['measured_spectra_per_hour']
    # Budget for a shift in catalog composition and structural complexity.
    projected_minutes = 60. * size * len(pilot.ENERGIES) / per_hour * 1.35 if per_hour > 0 else float('inf')
    if not isfinite(projected_minutes) or projected_minutes > minutes:
        raise ValueError(f'Projected generation takes {projected_minutes:.1f} min versus {minutes} min available')
    slug = f'{SLUG}-{size}'
    ref = f'{owner}/{slug}/1'
    own_names = ('INVENTORY_REF', 'PILOT_REF', 'CATALOG', 'INVENTORY_REPORT', 'REPORT', 'SPECTRA')
    shared_names = ('GLACIER', 'WHEELS', 'PINS', 'ENERGIES', 'BANDS', 'CHUNK', 'DEVICE', 'ION', 'INSTRUMENT')
    constants = '\n'.join([*(f'{name} = {globals()[name]!r}' for name in own_names),
                            *(f'{name} = {getattr(pilot, name)!r}' for name in shared_names)])
    source_code = '\n\n'.join((
        'from hashlib import file_digest, sha256\nimport json\nfrom pathlib import Path\n'
        'import sys\nfrom time import monotonic\nfrom types import SimpleNamespace', constants,
        *(getsource(fn) for fn in (pilot.mounted, pilot.digest, pilot.load_runner, pilot.predict,
                                   select_catalog, write_catalog, run)),
        f"run(Path('/kaggle/input'), Path('/kaggle/working'), {source_pin!r}, {catalog_pin!r}, {pilot_pin!r}, "
        f"{size}, {ref!r})\n"))
    compile(source_code, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=True, enable_internet=False, machine_shape='NvidiaTeslaT4',
                    dataset_sources=[pilot.GLACIER, pilot.WHEELS], kernel_sources=[INVENTORY_REF],
                    competition_sources=[], docker_image=pilot.IMAGE)
    body = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source_code)
    (out / 'kernel-metadata.json').write_text(body)
    return dict(ref=ref, outputs=[REPORT, SPECTRA], estimated_minutes=projected_minutes,
                runtime_sha256=sha256(source_code.encode()).hexdigest(), metadata_sha256=sha256(body.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--owner', choices=('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating'), required=True)
    cli.add_argument('--size', type=int, choices=(8192, 32768), default=8192)
    cli.add_argument('--minutes', type=int, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--inventory-receipt', type=Path, required=True)
    cli.add_argument('--throughput-receipt', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
