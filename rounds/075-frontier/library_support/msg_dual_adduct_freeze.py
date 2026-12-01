"""Freeze independent measured proton/sodium pairs and blind donor controls on Kaggle."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


ROOT = Path(__file__).resolve().parents[3]
OWNER = 'qingyu1232'
SLUG = 'enveda-075-msg-dual-adduct-freeze'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_PIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
ASSET = 'msg_public_peaks.parquet'
SEAL = 'msg_public_peaks_seal.json'
OUTPUT = 'msg_dual_adduct_freeze.json'
SPECTRA = 'msg_dual_adduct_spectra.parquet'
PROTON, SODIUM = '[M+H]+', '[M+Na]+'
SHIFTS = {PROTON: 1.007276466621, SODIUM: 22.989220702091}
SCAN_COLUMNS = ('ms2_mzs', 'ms2_normalized_intensities')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Digest mismatch for {path.name}')
    return path


def composition(mol):
    return tuple(sorted(Counter(atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1).items()))


def generic_cores(mol):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold as murcko

    core = murcko.GetScaffoldForMol(mol)
    if not core.GetNumAtoms():
        return set()
    generic = murcko.MakeScaffoldGeneric(core)
    stripped = murcko.GetScaffoldForMol(generic)
    return {Chem.MolToSmiles(value, isomericSmiles=False) for value in (generic, stripped)} - {''}


def key_and_cores(mol):
    from rdkit import Chem

    Chem.RemoveStereochemistry(mol)
    normalized = tautomer.Canonicalize(mol)
    key = Chem.MolToInchiKey(normalized)[:14]
    if len(key) != 14:
        raise ValueError('Invalid metric connectivity block')
    return (key, composition(mol)), generic_cores(mol) | generic_cores(normalized)


def initialize_worker(formulas, scaffolds):
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    global target_formulas, target_cores, tautomer
    RDLogger.DisableLog('rdApp.*')
    target_formulas, target_cores = formulas, scaffolds
    tautomer = rdMolStandardize.TautomerEnumerator()


def train_match(smiles):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Official training structure did not parse')
    cores = generic_cores(mol) & target_cores
    if composition(mol) in target_formulas:
        key, both_cores = key_and_cores(mol)
        return key, cores | (both_cores & target_cores)
    return None, cores


def census(inputs, out, config):
    from concurrent.futures import ProcessPoolExecutor
    from functools import lru_cache
    from time import monotonic

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact official metric RDKit')
    initialize_worker(set(), set())
    seal_path, = (path for path in inputs.rglob(SEAL) if config['ref'].split('/')[1] in path.parts)
    seal = json.loads(checked(seal_path, config['seal_sha256']).read_bytes())
    raw = pq.read_table(checked(seal_path.with_name(ASSET), seal['peaks_sha256']))
    if seal['rows'] != 54345 or raw.num_rows != seal['rows'] or seal['includes_gnps_records']:
        raise ValueError('Unexpected upstream measured spectral asset')

    @lru_cache(maxsize=None)
    def profile(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
            return None
        try:
            key, cores = key_and_cores(mol)
        except ValueError:
            return None
        return key, cores, CalcExactMolWt(mol)

    groups, profiles, stats = defaultdict(dict), {}, Counter()
    scan_fields = ['source_id', 'smiles', 'precursor_mz', 'adduct', 'source_instrument', 'peak_count']
    for i, row in enumerate(raw.select(scan_fields).to_pylist()):
        ion, instrument = row['adduct'], row['source_instrument'].strip().lower()
        if ion not in SHIFTS or not instrument or row['peak_count'] < 6:
            continue
        known = profile(row['smiles'])
        if known is None:
            continue
        key, cores, mass = known
        error = abs(row['precursor_mz'] - SHIFTS[ion] - mass)
        if error > mass * 10e-6:
            continue
        stats['accepted_rows'] += 1
        profiles.setdefault(key, set()).update(cores)
        order = (-row['peak_count'], row['source_id'])
        group = groups[key, instrument]
        if ion not in group or order < group[ion][0]:
            group[ion] = order, i, row['precursor_mz']
    pairs = {pair: group for pair, group in groups.items() if set(group) == set(SHIFTS)}
    keys = {key for key, _ in pairs}
    stats['paired_identities_before_training_exclusion'] = len(keys)
    stats['paired_device_groups_before_training_exclusion'] = len(pairs)
    train_path, = (path for path in inputs.rglob('train.parquet') if COMPETITION.lower() in map(str.lower, path.parts))
    train = pq.ParquetFile(checked(train_path, TRAIN_PIN))
    official_smiles, official_keys = set(), set()
    for batch in train.iter_batches(batch_size=65536, columns=['normalized_smiles', 'inchikey14']):
        official_smiles.update(batch.column(0).to_pylist())
        official_keys.update(batch.column(1).to_pylist())
    if len(official_smiles) != 277566 or not all(official_smiles):
        raise ValueError('Unexpected official-training structure census')
    target_formulas = {key[1] for key in keys}
    target_cores = set().union(*(profiles[key] for key in keys))
    train_keys, train_cores = set(), set()
    with ProcessPoolExecutor(4, initializer=initialize_worker, initargs=(target_formulas, target_cores)) as pool:
        for key, cores in pool.map(train_match, sorted(official_smiles), chunksize=256):
            if key in keys:
                train_keys.add(key)
            train_cores.update(cores)
    identity_clean = {key for key in keys if key not in train_keys and key[0] not in official_keys}
    strict = {key for key in identity_clean if profiles[key] and profiles[key].isdisjoint(train_cores)}
    stats['paired_identities_official_identity_disjoint'] = len(identity_clean)
    stats['paired_identities_official_identity_and_generic_scaffold_disjoint'] = len(strict)
    stats['cyclic_identity_disjoint_paired'] = sum(bool(profiles[key]) for key in identity_clean)
    stats['official_train_rows'] = train.metadata.num_rows
    stats['official_train_distinct_smiles'] = len(official_smiles)
    print(json.dumps(dict(census=dict(stats), seconds=monotonic()-started)), flush=True)

    donors = defaultdict(list)
    for (key, device), group in groups.items():
        if key[0] in official_keys or not profiles[key] or SODIUM not in group:
            continue
        order, i, mz = group[SODIUM]
        donors[device].append((mz - SHIFTS[SODIUM], order, i, key))
    donor_centers = {}
    for device, bank in donors.items():
        bank.sort()
        donor_centers[device] = [item[0] for item in bank]

    controls, rows = Counter(), []
    raw_columns = [raw[name] for name in SCAN_COLUMNS]
    for (key, device), group in sorted(pairs.items()):
        if key not in identity_clean:
            continue
        scope = 'strict' if key in strict else 'identity'
        order, proton_index, proton_mz = group[PROTON]
        sodium_order, sodium_index, sodium_mz = group[SODIUM]
        center = proton_mz - SHIFTS[PROTON]
        centers = donor_centers.get(device, [])
        bank = donors.get(device, [])
        low, high = bisect_left(centers, center-10.), bisect_right(centers, center+10.)
        options = sorted((abs(mass - center), alt_order, i) for mass, alt_order, i, other in bank[low:high]
                         if key != other and profiles[key].isdisjoint(profiles[other]))
        real_peaks = tuple(column[sodium_index].as_py() for column in raw_columns)
        wrong = next((option for option in options
                      if tuple(column[option[2]].as_py() for column in raw_columns) != real_peaks), None)
        controls[f'{scope}_paired_device_groups'] += 1
        controls[f'{scope}_wrong_donor_groups'] += wrong is not None
        controls[f'{scope}_wrong_donor_within_2da'] += wrong is not None and wrong[0] <= 2.
        alias = 'm_' + sha256(('msg-h-na-v1/' + order[1] + '/' + sodium_order[1]).encode()).hexdigest()[:24]
        selected = [('proton', PROTON, proton_index, proton_mz), ('sodium', SODIUM, sodium_index, sodium_mz)]
        if wrong is not None:
            selected.append(('wrong_sodium', SODIUM, wrong[2], sodium_mz))
        for arm, ion, index, mz in selected:
            rows.append(dict(molecule_id=alias, scope=scope, arm=arm, adduct=ion, precursor_mz=mz,
                             device=device, **{name: column[index].as_py() for name, column in zip(SCAN_COLUMNS,raw_columns)}))
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), out / SPECTRA, compression='zstd')
    result = dict(status='sealed', ref=config['ref'], source_seal_sha256=config['seal_sha256'],
                  train_sha256=TRAIN_PIN, counts=dict(stats), controls=dict(controls), anonymous_scan_rows=len(rows),
                  anonymous_spectra_sha256=digest(out / SPECTRA) if rows else None, labels_exported=False,
                  train_identity='canonical tautomer InChIKey14 and composition, or provided InChIKey14',
                  train_scaffold='generic and stripped raw Murcko for all train; also after tautomerization for matching compositions',
                  policy='Both measured ions match their annotated neutral mass within 10 ppm on the same reported device. Wrong views replace only sodium peaks with another identity/scaffold on the same reported device within 10 Da.',
                  competition_submission=False, competition_test_read=False, seconds=monotonic()-started)
    (out / OUTPUT).write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)


def build(out):
    source = ROOT / 'data/references/075-qingyu-harmonized-msg-public-rebuild-2026-11-30.json'
    receipt = json.loads(source.read_bytes())
    if receipt['status'] != 'VERIFIED' or receipt['kaggle_status'] != 'COMPLETE':
        raise ValueError('Expected the verified same-owner upstream peak asset')
    config = dict(ref=receipt['ref'], seal_sha256=receipt['verified_seal_sha256'])
    common = run_path(str(ROOT / 'rounds/075-frontier/virtual_np/build.py'))
    functions = (digest, checked, composition, generic_cores, key_and_cores, initialize_worker, train_match, census)
    constants = ('COMPETITION', 'TRAIN_PIN', 'ASSET', 'SEAL', 'OUTPUT', 'SPECTRA', 'PROTON', 'SODIUM', 'SHIFTS', 'SCAN_COLUMNS')
    code = '\n\n'.join([
        "from bisect import bisect_left, bisect_right\nfrom collections import Counter, defaultdict\nfrom hashlib import file_digest, sha256\nimport json, subprocess, sys\nfrom pathlib import Path\ninputs = Path('/kaggle/input')",
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        *(getsource(function) for function in functions),
        f"if __name__ == '__main__':\n    census(inputs, Path('/kaggle/working'), {config!r})\n",
    ]).encode()
    compile(code, 'run.py', 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[COMPETITION], dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=[config['ref']])
    out.mkdir(parents=True, exist_ok=False)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(status='PACKAGED', ref=f'{meta["id"]}/1', mounts=meta['kernel_sources'],
                runtime_sha256=sha256(code).hexdigest(), metadata_sha256=sha256(metadata).hexdigest(),
                private=True, internet=False, device='CPU', competition_submission=False, observer_output=OUTPUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out), allow_nan=False))
