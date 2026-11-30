"""Freeze a pilot of official-train identities and real same-formula contrastive negatives."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from time import monotonic


SLUG = 'enveda-075-cr1-official-train-inventory'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
SEED = 'CR1-independent-official-train/2026-11-29/v1/'
PILOT = 24576
RESULT = 'cr1_official_train_inventory.json'
STRUCTURES = 'cr1_pilot_structures.parquet'
SCANS = 'cr1_pilot_scan_rows.parquet'
PROVENANCE = ('spectrum_id', 'source_library', 'library')
META = ('inchikey14', 'normalized_smiles', 'ingest_lib', 'instrument_type', 'adduct',
        'ionization_mode', 'num_peaks', 'precursor_mz')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def choose_raw_keys(train):
    raw = set()
    for batch in train.iter_batches(batch_size=65536, columns=['inchikey14']):
        raw.update(k for k in batch.column(0).to_pylist() if k and len(k) == 14)
    order = sorted(raw, key=lambda k: sha256((SEED + k).encode()).digest())
    return len(order), order[:PILOT]


def nature():
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    tautomer = rdMolStandardize.TautomerEnumerator()
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    def scaffold(mol):
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else ''

    @lru_cache(maxsize=PILOT * 2)
    def describe(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
                    or any(a.GetIsotope() for a in mol.GetAtoms())):
                return None
            heavy = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1).items()))
            Chem.RemoveStereochemistry(mol)
            normalized = tautomer.Canonicalize(mol)
            key = Chem.MolToInchiKey(normalized)[:14]
            if len(key) != 14 or not heavy:
                return None
            cores = {scaffold(mol), scaffold(normalized)} - {''}
            return ((key, heavy), Chem.MolToInchiKey(mol)[:14], cores,
                    rdMolDescriptors.CalcMolFormula(normalized), rdMolDescriptors.CalcExactMolWt(normalized),
                    Chem.MolToSmiles(normalized), fingerprint.GetFingerprint(normalized))
        except (ValueError, RuntimeError, TypeError):
            return None

    return describe


def select_metadata(train, chosen, describe):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    provenance = [name for name in PROVENANCE if name in train.schema_arrow.names]
    columns = [*META, *provenance]
    allowed = pa.array(chosen)
    pool, candidates, counts = {}, defaultdict(list), Counter()
    start = 0
    mode = {'positive': '+', 'pos': '+', '+': '+', 'negative': '-', 'neg': '-', '-': '-'}
    for batch in train.iter_batches(batch_size=32768, columns=columns):
        indices = np.flatnonzero(pc.is_in(batch.column(0), value_set=allowed).to_numpy(zero_copy_only=False))
        picked = batch.take(indices).to_pylist()
        for index, row in zip(indices, picked, strict=True):
            counts['pilot_metadata_rows'] += 1
            source = row['ingest_lib']
            if not source or any('nist' in str(row.get(name) or '').casefold() for name in ('ingest_lib', *provenance)):
                counts['unstated_or_nist_tagged_source'] += 1
                continue
            desc = describe(row['normalized_smiles'])
            if desc is None:
                counts['outside_neutral_single_molecule_scope'] += 1
                continue
            key, raw, cores, formula, mass, smiles, fp = desc
            entry = pool.setdefault(key, dict(formula=formula, mass=mass, smiles=smiles, fp=fp,
                                              raw_connectivities=set(), generic_scaffolds=set(), formula_conflict=False))
            entry['raw_connectivities'].update({raw, row['inchikey14']} - {''})
            entry['generic_scaffolds'].update(cores)
            entry['formula_conflict'] |= entry['formula'] != formula
            adduct = row['adduct']
            precursor = row['precursor_mz']
            if (adduct not in SHIFTS or mode.get(str(row['ionization_mode']).casefold()) != adduct[-1]
                    or (row['num_peaks'] or 0) < 4 or not precursor or not isfinite(precursor) or precursor <= 0):
                counts['unsupported_ion_or_incomplete_scan'] += 1
                continue
            ppm = abs(precursor - mass - SHIFTS[adduct]) * 1e6 / precursor
            if ppm > 10:
                counts['outside_10ppm'] += 1
                continue
            counts['mass_compatible_scan_rows'] += 1
            channel = (source, row['instrument_type'] or '__unknown__', adduct)
            options = candidates[key, channel]
            options.append((-row['num_peaks'], int(start + index), precursor))
            options.sort()
            del options[2:]
        start += len(batch)
    return pool, candidates, provenance, counts


def verified_scan_rows(train, wanted):
    import numpy as np

    valid = set()
    start = 0
    ordered = np.asarray(sorted(wanted), dtype=np.int64)
    for batch in train.iter_batches(batch_size=8192, columns=['ms2_mzs', 'ms2_normalized_intensities']):
        end = start + len(batch)
        i, j = np.searchsorted(ordered, (start, end))
        rows = batch.take(ordered[i:j] - start).to_pylist()
        for index, row in zip(ordered[i:j], rows, strict=True):
            abscissa = np.asarray(row['ms2_mzs'], dtype=np.float32)
            intensity = np.asarray(row['ms2_normalized_intensities'], dtype=np.float32)
            if abscissa.shape == intensity.shape and abscissa.ndim == 1:
                good = np.isfinite(abscissa) & np.isfinite(intensity) & (abscissa > 0) & (intensity > 0)
                if good.sum() >= 4:
                    valid.add(int(index))
        if j == len(ordered):
            break
        start = end
    return valid


def supply(pool, scan_rows):
    from rdkit import DataStructs

    formula_groups, channel_groups, snapshots = defaultdict(set), defaultdict(set), defaultdict(list)
    for row in scan_rows:
        key, source, instrument, adduct, _, _ = row
        value = pool[key]
        split, formula = value['split'], value['formula']
        formula_groups[split, formula].add(key)
        channel_groups[split, source, instrument, adduct, formula].add(key)
    for (split, source, instrument, adduct, formula), keys in channel_groups.items():
        ordered = sorted(keys, key=lambda k: pool[k]['molecule_id'])
        all_count = len(formula_groups[split, formula]) - 1
        for key in ordered:
            peers = [other for other in ordered[:33] if key != other][:32]
            scored = DataStructs.BulkTanimotoSimilarity(pool[key]['fp'], [pool[p]['fp'] for p in peers])
            snapshots[split, source, instrument, adduct].append(
                (all_count, len(keys) - 1, any(0.6 <= value < 1.0 for value in scored), any(value == 1.0 for value in scored)))
    return [
        dict(split=split, source=source, instrument=instrument, adduct=adduct, identities=len(values),
             same_formula_in_fold_ge_1=sum(a >= 1 for a, _, _, _ in values),
             same_formula_in_fold_ge_4=sum(a >= 4 for a, _, _, _ in values),
             same_channel_same_formula_ge_1=sum(b >= 1 for _, b, _, _ in values),
             same_channel_same_formula_ge_4=sum(b >= 4 for _, b, _, _ in values),
             same_channel_approx_morgan_ge_0_6_distinct=sum(near for _, _, near, _ in values),
             same_channel_approx_morgan_tie=sum(tie for _, _, _, tie in values))
        for (split, source, instrument, adduct), values in sorted(snapshots.items())
    ]


def inventory(inputs, out):
    from rdkit import DataStructs, RDLogger, rdBase
    import pyarrow as pa
    import pyarrow.parquet as pq

    start = monotonic()
    path, = (p for p in inputs.rglob('train.parquet') if COMPETITION.casefold() in
             {part.casefold() for part in p.parts})
    if digest(path) != TRAIN_SHA or rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the official pinned training bytes and metric RDKit')
    RDLogger.DisableLog('rdApp.*')
    train = pq.ParquetFile(path)
    all_keys, chosen = choose_raw_keys(train)
    pool, candidates, provenance, counts = select_metadata(train, chosen, nature())
    wanted = {row for (key, _), options in candidates.items() if not pool[key]['formula_conflict'] for _, row, _ in options}
    valid = verified_scan_rows(train, wanted)
    rows = [(key, *channel, index, precursor) for (key, channel), options in candidates.items()
            if not pool[key]['formula_conflict'] for _, index, precursor in options if index in valid]
    counts['candidate_rows_selected'] = len(wanted)
    counts['peak_array_valid_selected_rows'] = len(valid)
    usable = {k for k, *_ in rows}
    pool = {k: v for k, v in sorted(pool.items()) if k in usable}
    if not pool:
        raise ValueError('The pilot has no usable official training scans')
    assign_splits(pool)
    channels = supply(pool, rows)
    members = sorted(pool.values(), key=lambda r: r['molecule_id'])
    structures = [
        dict(molecule_id=r['molecule_id'], split=r['split'], split_group=r['split_group'], smiles=r['smiles'],
             neutral_formula=r['formula'], neutral_exact_mass_da=r['mass'], official_identity=r['official_identity'],
             raw_connectivities=sorted(r['raw_connectivities']), generic_scaffolds=sorted(r['generic_scaffolds']),
             morgan_r2_1024=DataStructs.BitVectToBinaryText(r['fp'])) for r in members
    ]
    scan_manifest = [
        dict(molecule_id=pool[key]['molecule_id'], source=source, instrument=instrument, adduct=adduct,
             parquet_row=index, precursor_mz=mz) for key, source, instrument, adduct, index, mz in rows
    ]
    pq.write_table(pa.Table.from_pylist(structures), out / STRUCTURES)
    pq.write_table(pa.Table.from_pylist(sorted(scan_manifest, key=lambda r: r['parquet_row'])), out / SCANS)
    folds = {}
    for split in sorted({r['split'] for r in members}):
        cohort = [r for r in members if r['split'] == split]
        formula_counts = Counter(r['formula'] for r in cohort)
        grouped = Counter(r['split_group'] for r in cohort)
        folds[split] = dict(identities=len(cohort), formula_count=len(formula_counts), components=len(grouped),
                            identities_without_nonempty_generic_scaffold=sum(not r['generic_scaffolds'] for r in cohort),
                            largest_components=sorted(grouped.values(), reverse=True)[:5],
                            scans=sum(pool[k]['split'] == split for k, *_ in rows),
                            same_formula_negative_ge_1=sum(n for n in formula_counts.values() if n >= 2),
                            same_formula_negative_ge_4=sum(n for n in formula_counts.values() if n >= 5))
    result = dict(status='measured', training_sha256=TRAIN_SHA, training_rows=train.metadata.num_rows,
                  rdkit=rdBase.rdkitVersion, all_raw_keys=all_keys, pilot_raw_keys=len(chosen),
                  pilot_raw_key_sha256=sha256('\n'.join(chosen).encode()).hexdigest(), counts=dict(counts),
                  strata=channels, folds=folds, source_provenance_fields=['ingest_lib', *provenance],
                  files={name: digest(out / name) for name in (STRUCTURES, SCANS)},
                  selection='SHA-256 across raw keys. Pins zero-based full-parquet row indices and up to two spectra per source/instrument/adduct, preferring larger declared peak count.',
                  split_policy='Connected components across official identity, raw connectivity and nonempty generic Murcko scaffolds. Acyclic structures stay connected by identity and aliases.',
                  training_recipe='Independently initialize two encoders; use MS2/neutral-loss bins and tautomer-canonical Morgan R2/1024. Sample identities uniformly, mix random and distinct same-formula negatives from the train fold, and mask alternate scans of the anchor from negatives. Freeze a held-out same-formula retrieval set by fold and use a metadata-preserving wrong-spectrum control.',
                  scope='Sampled official training only. Peak arrays and precursor compatibility verified; acquisition independence, external evaluation overlap, training loss and score changes not measured.',
                  seconds=round(monotonic() - start, 3))
    (out / RESULT).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], folds=folds, seconds=result['seconds'])))


def build(out):
    here = Path(__file__).resolve().parent
    extract = run_path(str(here / 'real_trace_build.py'))['functions']
    shared = run_path(str(here.parent / 'virtual_np/build.py'))
    shifts = run_path(str(here / 'e180_precursor_transfer.py'))['SHIFTS']
    shifts = {'[M+H]+': 1.007276466621, **shifts}
    constants = ('COMPETITION', 'TRAIN_SHA', 'SEED', 'PILOT', 'RESULT', 'STRUCTURES', 'SCANS', 'PROVENANCE', 'META')
    names = ('digest', 'choose_raw_keys', 'nature', 'select_metadata', 'verified_scan_rows', 'supply', 'inventory')
    source = '\n\n'.join((
        'from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest, sha256\nimport json\nfrom math import isfinite\n'
        'from pathlib import Path\nimport subprocess\nimport sys\nfrom time import monotonic\n'
        "inputs = Path('/kaggle/input')\nout = Path('/kaggle/working')",
        shared['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants) + f'\nSHIFTS = {shifts!r}',
        extract(here.parent / 'e180_holdout/native_adduct_train_inventory.py', ('assign_splits',)),
        extract(Path(__file__), names),
        'inventory(inputs, out)',
    ))
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(dict(
        id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
        is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[shared['WHEEL'] + '/1'],
        competition_sources=[COMPETITION], kernel_sources=[], docker_image=shared['IMAGE']), indent=2) + '\n')
    return sha256(source.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    print(build(parser.parse_args().out))
