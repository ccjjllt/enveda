"""Package a bounded Kaggle T4 simulation-throughput measurement."""

import argparse
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace


SLUG = 'enveda-075-glacier-training-throughput'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
GLACIER = 'ahmedberatozer/casmi26-glacier/1'
WHEELS = 'ahmedberatozer/casmi26-iceberg/1'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
PINS = {'gl_runner.py': '5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca',
        'ckpt/glacier.pt': '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'}
ENERGIES = (20.0, 40.0, 60.0)
BANDS = ((8, 18), (18, 28), (28, 38), (38, 66))
PER_BAND = 128
CHUNK = 32
SEED = 'enveda-075-glacier-training-throughput-2026-11-30'
DEVICE = 'cuda:0'
ION, INSTRUMENT = '[M+H]+', 'QTOF'
REPORT, SPECTRA = 'glacier_training_throughput.json', 'glacier_training_spectra.parquet'
OUTPUT = (REPORT, SPECTRA)


def mounted(root, scope, name):
    candidates = [p for p in root.rglob(name) if scope.casefold() in {part.casefold() for part in p.parts}]
    if len(candidates) != 1:
        raise ValueError(f'Expected one {scope}/{name}, found {len(candidates)}')
    return candidates[0]


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def load_runner(root, scratch, load_weights=True):
    import torch

    if load_weights and not torch.cuda.is_available():
        raise RuntimeError('Kaggle did not provide CUDA')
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
    if not load_weights:
        return gl_runner, None, version
    torch.set_num_threads(2)
    return gl_runner, gl_runner.Predictor(gl_runner.load_model(str(package), DEVICE, log), DEVICE, 24, log), version


def choose_structures(train, gl_runner):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    RDLogger.DisableLog('rdApp.*')
    spectra = pq.read_table(train, columns=['normalized_smiles'],
                            filters=[('ingest_lib', '=', 'enveda-180'), ('adduct', '=', ION)])
    smiles = [s for s in pc.unique(spectra.column('normalized_smiles')).to_pylist() if s]
    ordered = sorted(smiles, key=lambda text: (sha256((SEED + '\n' + text).encode()).digest(), text))
    bands = {i: [] for i in range(len(BANDS))}
    used = set()
    for text in ordered:
        mol = Chem.MolFromSmiles(text)
        if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
            continue
        heavy = mol.GetNumHeavyAtoms()
        band = next((i for i, (lower, upper) in enumerate(BANDS) if lower <= heavy < upper), None)
        if band is None or len(bands[band]) >= PER_BAND:
            continue
        value = Chem.MolToSmiles(mol, isomericSmiles=False)
        if value in used or not gl_runner.smiles_ok(value)[0]:
            continue
        mass = CalcExactMolWt(mol)
        bands[band].append((value, heavy, mass, band))
        used.add(value)
        if len(used) == len(BANDS) * PER_BAND:
            break
    if any(len(cases) != PER_BAND for cases in bands.values()):
        raise ValueError(f'Insufficient structures in the declared bands: {[len(cases) for cases in bands.values()]}')
    return [row for cells in zip(*bands.values(), strict=True) for row in cells], len(smiles)


def predict(predictor, structures):
    import numpy as np
    import torch

    records, batches = [], []
    first = structures[0][0]
    probe = {(first, ION, INSTRUMENT, ENERGY) for ENERGY in ENERGIES}
    with torch.inference_mode():
        predictor.predict(probe, float('inf'))
    torch.cuda.synchronize()
    predictor.cache.clear()
    predictor.pcache.clear()
    torch.cuda.reset_peak_memory_stats()
    for offset in range(0, len(structures), CHUNK):
        block = structures[offset:offset + CHUNK]
        jobs = {(s, ION, INSTRUMENT, ev) for s, _, _, _ in block for ev in ENERGIES}
        start = monotonic()
        with torch.inference_mode():
            if not predictor.predict(jobs, float('inf')):
                raise RuntimeError(f'Predictor stopped at structure {offset}')
        torch.cuda.synchronize()
        elapsed = monotonic() - start
        before = len(records)
        for smiles, heavy, mass, band in block:
            for energy in ENERGIES:
                pair = predictor.cache.get((smiles, ION, INSTRUMENT, energy))
                if pair is None:
                    continue
                mz, intensity = (np.asarray(v, dtype=np.float64) for v in pair)
                if mz.shape != intensity.shape or mz.ndim != 1:
                    raise ValueError(f'Unexpected spectrum shape at structure {offset}')
                keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
                if keep.any():
                    records.append(dict(smiles=smiles, heavy_atoms=heavy, exact_neutral_mass=mass, heavy_atom_band=band,
                                        collision_energy_ev=energy, adduct=ION, instrument=INSTRUMENT,
                                        mz=mz[keep].tolist(), intensity=intensity[keep].tolist()))
        predictor.cache.clear()
        predictor.pcache.clear()
        batches.append(dict(offset=offset, requested=len(jobs), spectra=len(records) - before, seconds=elapsed))
        if (offset // CHUNK) % 4 == 0:
            print(f'Simulated {len(records)} nonempty spectra after {offset + len(block)} molecules', flush=True)
    return records, batches


def run(root, out):
    from collections import Counter
    from tempfile import TemporaryDirectory

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    start = monotonic()
    train = mounted(root, COMPETITION, 'train.parquet')
    if digest(train) != TRAIN_SHA:
        raise ValueError('Competition training archive changed')
    with TemporaryDirectory(prefix='glacier-training-profile-') as scratch:
        model, predictor, rdkit = load_runner(root, Path(scratch))
        structures, literal_pool = choose_structures(train, model)
        ready = monotonic()
        records, batches = predict(predictor, structures)
    if not records:
        raise RuntimeError('No usable spectra were predicted')
    output = out / SPECTRA
    pq.write_table(pa.Table.from_pylist(records), output, compression='zstd')
    seconds = sum(b['seconds'] for b in batches)
    sample_rates = [b['spectra'] / b['seconds'] for b in batches]
    per_hour = 3600.0 * len(records) / seconds
    result = dict(
        status='measured', requested_molecules=len(structures), requested_spectra=len(structures) * len(ENERGIES),
        complete_molecules=sum(n == len(ENERGIES) for n in Counter(r['smiles'] for r in records).values()),
        source_literally_distinct=literal_pool, valid_spectra=len(records),
        predictions_by_heavy_atom_band=dict(Counter(str(r['heavy_atom_band']) for r in records)),
        condition=dict(adduct=ION, instrument=INSTRUMENT, energies=ENERGIES),
        spectra_sha256=digest(output), train_sha256=TRAIN_SHA, model_pins=PINS, torch=str(torch.__version__),
        actual_device=torch.cuda.get_device_name(), rdkit=rdkit, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        batch_seconds=seconds, setup_seconds=ready - start, end_to_end_seconds=monotonic() - start,
        batch_spectra_per_second=sample_rates, measured_spectra_per_hour=per_hour, batch_runs=batches,
        projected_gpu_hours={n: n * len(ENERGIES) / per_hour for n in (8192, 32768, 131072)},
        scope='Device-only throughput on known official training structures, with no holdout claims or fitting. '
              'Projected hours assume the same molecule mix, model, chunk size, and peak success rate.')
    (out / REPORT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(owner, out):
    names = ('COMPETITION', 'TRAIN_SHA', 'GLACIER', 'WHEELS', 'PINS', 'ENERGIES', 'BANDS', 'PER_BAND',
             'CHUNK', 'SEED', 'DEVICE', 'ION', 'INSTRUMENT', 'REPORT', 'SPECTRA')
    source = '\n\n'.join(('from hashlib import file_digest, sha256\nimport json\nfrom pathlib import Path\n'
                          'import sys\nfrom time import monotonic\nfrom types import SimpleNamespace',
                          '\n'.join(f'{name} = {globals()[name]!r}' for name in names),
                          *(getsource(fn) for fn in (mounted, digest, load_runner, choose_structures, predict, run)),
                          "run(Path('/kaggle/input'), Path('/kaggle/working'))\n"))
    compile(source, SLUG, 'exec')
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=True, enable_internet=False, machine_shape='NvidiaTeslaT4',
                    dataset_sources=[GLACIER, WHEELS], kernel_sources=[], competition_sources=[COMPETITION],
                    docker_image=IMAGE)
    body = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(body)
    return dict(ref=f'{owner}/{SLUG}/1', metadata_sha256=sha256(body.encode()).hexdigest(),
                runtime_sha256=sha256(source.encode()).hexdigest(), outputs=OUTPUT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--owner', choices=('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating'), required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
