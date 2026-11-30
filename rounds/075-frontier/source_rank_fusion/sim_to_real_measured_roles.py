"""Build scaffold-isolated Enveda-180 measured pools for the paired retrieval pilot."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from frigid_synthetic_inventory import HOLDOUTS, generic_cores, held_structure_keys, read_holdouts
from native_head_training_roster import COMPETITION, TRAIN_SHA, checked, digest, mounted


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-sim-real-measured-roles'
OWNER = 'jiyujia'
SEAL = 'sim_real_measured_seal.json'
SEED = 'enveda-075-sim-real-measured-2026-11-30/v1'
SOURCE, INSTRUMENT, ADDUCT = 'enveda-180', 'timsTOF', '[M+H]+'
TRAIN_ROWS = 2539608
ROLE_LIMITS = {'warmup_real': 24576, 'adapt_real': 8192}
ROLE_MINIMUMS = {'warmup_real': 4096, 'adapt_real': 64}
COUNT_LIMIT, SCAN_RESERVE, MAX_PEAKS = 3, 9, 64
META_COLUMNS = ('ingest_lib', 'instrument_type', 'adduct', 'normalized_smiles', 'inchikey14',
                'precursor_mz', 'num_peaks')
PEAK_COLUMNS = ('precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities')
SCOPE = (
    'Competition training Enveda-180 timsTOF [M+H]+ only. Exclude MassBank110, CASMI2022 177 and native-head '
    '256 by raw and metric identity and both raw and canonical generic scaffold variants. Partition all '
    'scaffold variants together between measured warmup and measured adaptation; drop conflicting and '
    'acyclic groups. These are pre-matching fit pools. A later matcher must use the actual simulated peak '
    'stream to balance scan multiplicity and molecular mass/size and to exclude its identities and '
    'scaffolds from the shared adaptation input.'
)


def seed_hash(part, value):
    return sha256(f'{SEED}/{part}/{value}'.encode()).hexdigest()


def source_rows(train):
    import numpy as np
    import pyarrow.compute as pc

    by_key, counts = {}, Counter()
    offset = 0
    for batch in train.iter_batches(columns=list(META_COLUMNS), batch_size=65536):
        mask = pc.and_kleene(pc.equal(batch.column('ingest_lib'), SOURCE), pc.equal(batch.column('adduct'), ADDUCT))
        mask = pc.and_kleene(mask, pc.equal(batch.column('instrument_type'), INSTRUMENT))
        scan_count = pc.greater_equal(batch.column('num_peaks'), 4)
        valid = np.flatnonzero(pc.fill_null(pc.and_kleene(mask, scan_count), False).to_numpy(zero_copy_only=False))
        counts['source_scans'] += len(valid)
        for index, row in zip(valid.tolist(), batch.take(valid).to_pylist(), strict=True):
            raw, smiles, precursor = row['inchikey14'], row['normalized_smiles'], row['precursor_mz']
            if not (isinstance(raw, str) and len(raw) == 14 and raw.isascii() and raw.isalpha() and raw.isupper()
                    and smiles and precursor is not None and np.isfinite(precursor) and 0 < precursor < 2500):
                counts['invalid_identity_or_precursor'] += 1
                continue
            row_number = offset + index
            ordering = seed_hash('scan', f'{TRAIN_SHA}/{row_number}')
            representative, scans = by_key.get(raw, (smiles, []))
            if smiles > representative:
                continue
            if smiles < representative:
                representative, scans = smiles, []
            if len(scans) < SCAN_RESERVE or ordering < scans[-1][0]:
                scans.append((ordering, row_number))
                scans.sort()
                del scans[SCAN_RESERVE:]
            by_key[raw] = representative, scans
        offset += batch.num_rows
    if offset != TRAIN_ROWS:
        raise ValueError('Competition source projection changed row count')
    counts['source_raw_identities'] = len(by_key)
    return by_key, counts


def plan_roles(by_key, exclusions):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    held_raw, held_official, held_cores, _ = exclusions
    held_keys = held_raw | held_official
    tautomer = rdMolStandardize.TautomerEnumerator()
    selected = {role: {} for role in ROLE_LIMITS}
    seen_keys, counts = set(), Counter()
    # Overselect a fixed small reserve so malformed/duplicate spectra do not fill the output budget.
    reserve_limit = {role: limit + limit // 10 for role, limit in ROLE_LIMITS.items()}
    for raw_source in sorted(by_key, key=lambda x: seed_hash('molecule', x)):
        if all(len(selected[role]) >= limit for role, limit in reserve_limit.items()):
            break
        smiles, scans = by_key[raw_source]
        if raw_source in held_keys:
            counts['held_identity'] += 1
            continue
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
                counts['unusable_structure'] += 1
                continue
            raw = Chem.MolToInchiKey(mol)[:14]
            Chem.RemoveStereochemistry(mol)
            canonical = tautomer.Canonicalize(mol)
            identity = Chem.MolToInchiKey(canonical)[:14]
            cores = generic_cores(mol) | generic_cores(canonical)
            heavy = canonical.GetNumHeavyAtoms()
            neutral_mass = rdMolDescriptors.CalcExactMolWt(canonical)
        except (ValueError, RuntimeError):
            counts['unusable_structure'] += 1
            continue
        if raw != raw_source or len(identity) != 14 or not 8 <= heavy <= 65:
            counts['unusable_identity_or_size'] += 1
            continue
        structure_keys = {raw, identity}
        if structure_keys & held_keys:
            counts['held_identity'] += 1
            continue
        if not cores or cores & held_cores:
            counts['acyclic_or_held_scaffold'] += 1
            continue
        if structure_keys & seen_keys:
            counts['metric_identity_duplicate'] += 1
            continue
        folds = {int(seed_hash('scaffold-fold', core)[:16], 16) % 4 == 0 for core in cores}
        if len(folds) != 1:
            counts['cross_role_scaffold'] += 1
            continue
        role = 'adapt_real' if folds.pop() else 'warmup_real'
        if len(selected[role]) < reserve_limit[role]:
            selected[role][identity] = dict(smiles=smiles, identity=identity, raw_identity=raw,
                                            heavy_atoms=heavy, neutral_exact_mass=neutral_mass,
                                            scaffold=min(cores), scaffold_keys=sorted(cores), scans=scans)
            seen_keys.update(structure_keys)
    return selected, counts


def peak_rows(train, selected):
    import numpy as np

    wanted = np.array(sorted({index for group in selected.values() for row in group.values()
                              for _, index in row['scans']}), dtype=np.int64)
    output, offset = {}, 0
    for batch in train.iter_batches(columns=list(PEAK_COLUMNS), batch_size=8192):
        lower, upper = np.searchsorted(wanted, [offset, offset + batch.num_rows])
        if upper > lower:
            rows = batch.take(wanted[lower:upper] - offset).to_pylist()
            output.update(zip(wanted[lower:upper].tolist(), (clean_spectrum(row) for row in rows), strict=True))
        offset += batch.num_rows
        if upper == len(wanted):
            break
    if set(output) != set(wanted.tolist()):
        raise ValueError('Selected measured rows differ from the sealed training table')
    return output


def clean_spectrum(row):
    import numpy as np

    mz = np.asarray(row['ms2_mzs'], dtype=np.float64)
    intensity = np.asarray(row['ms2_normalized_intensities'], dtype=np.float64)
    if mz.ndim != 1 or mz.shape != intensity.shape:
        return None
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    mz, intensity = mz[valid], intensity[valid]
    order = np.lexsort((mz, -intensity))
    _, first = np.unique(mz[order], return_index=True)
    chosen = order[np.sort(first)[:MAX_PEAKS]]
    chosen = chosen[np.argsort(mz[chosen])]
    if len(chosen) < 4:
        return None
    selected_mz, selected_intensity = mz[chosen].astype(np.float32), intensity[chosen]
    scaled = (selected_intensity / selected_intensity.max()).astype(np.float32)
    if not np.all(np.diff(selected_mz) > 0) or not np.all(scaled > 0):
        return None
    energy = row['collision_energy_ev']
    usable_energy = None if energy is None else [float(x) for x in energy if x is not None and np.isfinite(x)]
    return dict(mz=selected_mz.tolist(), intensity=scaled.tolist(), precursor_mz=float(row['precursor_mz']),
                collision_energy_ev=usable_energy, instrument=INSTRUMENT, adduct=ADDUCT)


def finalize(role, selected, raw_scans):
    sample, reasons, retained = [], Counter(), {}
    for identity, group in selected.items():
        if len(retained) == ROLE_LIMITS[role]:
            break
        scans, fingerprints = [], set()
        for _, index in group['scans']:
            scan = raw_scans[index]
            if scan is None:
                reasons['invalid_peaks'] += 1
                continue
            fingerprint = tuple(scan['mz']), tuple(scan['intensity'])
            if fingerprint in fingerprints:
                reasons['duplicate_peaks_within_identity'] += 1
                continue
            fingerprints.add(fingerprint)
            scans.append(dict(scan, spectrum_id=f'enveda_{seed_hash("spectrum-id", f"{TRAIN_SHA}/{index}")[:24]}'))
            if len(scans) == COUNT_LIMIT:
                break
        if not scans:
            reasons['identity_without_usable_peaks'] += 1
            continue
        structure = {k: value for k, value in group.items() if k != 'scans'}
        retained[identity] = structure
        sample.extend(dict(structure, **scan, acquisition_count=len(scans)) for scan in scans)
    if len(retained) < ROLE_MINIMUMS[role]:
        raise ValueError(f'{role} has {len(retained)} compatible measured identities')
    return sample, retained, reasons


def write_role(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([
        ('spectrum_id', pa.string()), ('identity', pa.string()), ('smiles', pa.string()), ('scaffold', pa.string()),
        ('mz', pa.list_(pa.float32())), ('intensity', pa.list_(pa.float32())), ('heavy_atoms', pa.int16()),
        ('precursor_mz', pa.float64()), ('acquisition_count', pa.int16()), ('raw_identity', pa.string()),
        ('scaffold_keys', pa.list_(pa.string())), ('neutral_exact_mass', pa.float64()),
        ('collision_energy_ev', pa.list_(pa.float32())), ('instrument', pa.string()), ('adduct', pa.string()),
    ])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression='zstd')


def run(inputs, out):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The current official metric RDKit release is required for identity isolation')
    RDLogger.DisableLog('rdApp.*')
    source = mounted(inputs, COMPETITION, 'train.parquet')
    train = pq.ParquetFile(checked(source, TRAIN_SHA))
    if train.metadata.num_rows != TRAIN_ROWS or not set(META_COLUMNS + PEAK_COLUMNS) <= set(train.schema_arrow.names):
        raise ValueError('Unexpected official competition training schema')
    tautomer = rdMolStandardize.TautomerEnumerator()
    held = read_holdouts(inputs, lambda smiles: held_structure_keys(Chem, tautomer, smiles))
    by_key, census = source_rows(train)
    planned, skips = plan_roles(by_key, held)
    del by_key
    print(json.dumps(dict(stage='measured_candidates', census=census, skips=skips,
                          candidates={role: len(group) for role, group in planned.items()})), flush=True)
    scans = peak_rows(train, planned)
    roles = {role: finalize(role, group, scans) for role, group in planned.items()}

    def keys(identities):
        return {value[key] for value in identities.values() for key in ('identity', 'raw_identity')}

    def cores(identities):
        return {core for value in identities.values() for core in value['scaffold_keys']}

    warmup, adaptation = (roles[k][1] for k in ROLE_LIMITS)
    if (keys(warmup) & keys(adaptation) or cores(warmup) & cores(adaptation)
            or (keys(warmup) | keys(adaptation)) & (held[0] | held[1])
            or (cores(warmup) | cores(adaptation)) & held[2]):
        raise ValueError('Role or evaluation identity/scaffold isolation failed')
    summaries, outputs = {}, {}
    for role, (rows, groups, reasons) in roles.items():
        if len({row['spectrum_id'] for row in rows}) != len(rows):
            raise ValueError('Duplicate deterministic spectrum ID')
        filename = f'{role}.parquet'
        path = out / filename
        write_role(path, rows)
        sizes = Counter(row['identity'] for row in rows)
        bins = Counter((int(groups[key]['neutral_exact_mass'] // 25), groups[key]['heavy_atoms'] // 5, count)
                       for key, count in sizes.items())
        summaries[role] = dict(scaffolds=len(cores(groups)), skipped=reasons,
                               acquisition_histogram=dict(Counter(sizes.values())),
                               size_mass_scan_bins={f'{m}/{h}/{k}': count for (m, h, k), count in sorted(bins.items())})
        outputs[filename] = dict(sha256=digest(path), identities=len(groups), spectra=len(rows))
    seal = dict(status='sealed', train_sha256=TRAIN_SHA, train_rows=TRAIN_ROWS, source=SOURCE,
                instrument=INSTRUMENT, adduct=ADDUCT, metric_rdkit=rdBase.rdkitVersion, scope=SCOPE,
                holdouts=held[3], outputs=outputs, roles=summaries, census=census, structural_skips=skips,
                held_truth_exported=False, competition_submission=False)
    (out / SEAL).write_text(json.dumps(seal, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps(seal, allow_nan=False), flush=True)


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('SEAL', 'SEED', 'SOURCE', 'INSTRUMENT', 'ADDUCT', 'TRAIN_ROWS', 'TRAIN_SHA', 'COMPETITION',
             'ROLE_LIMITS', 'ROLE_MINIMUMS', 'COUNT_LIMIT', 'SCAN_RESERVE', 'MAX_PEAKS', 'META_COLUMNS',
             'PEAK_COLUMNS', 'HOLDOUTS', 'SCOPE')
    imports = ('from collections import Counter\nimport csv\nfrom hashlib import file_digest, sha256\n'
               'import json\nfrom pathlib import Path\nimport subprocess,sys\n'
               "inputs=Path('/kaggle/input');out=Path('/kaggle/working')")
    methods = (checked, digest, mounted, generic_cores, held_structure_keys, read_holdouts, seed_hash,
               source_rows, plan_roles, peak_rows, clean_spectrum, finalize, write_role, run)
    code = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                         '\n'.join(f'{name}={globals()[name]!r}' for name in names),
                         *(getsource(fn) for fn in methods), 'run(inputs,out)\n'))
    compile(code, SLUG, 'exec')
    mounts = [value[0] for value in HOLDOUTS.values()]
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], competition_sources=[COMPETITION], docker_image=common['IMAGE'])
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), mounts=mounts, scope=SCOPE,
                outputs=[SEAL, *(role + '.parquet' for role in ROLE_LIMITS)])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
