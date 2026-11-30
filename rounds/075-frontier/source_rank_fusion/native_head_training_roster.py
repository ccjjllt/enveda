"""Freeze an independent measured query roster for non-oracle v4/C41 training."""

import argparse
import base64
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import file_digest, sha256
import hmac
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
import secrets
import zlib


OWNER = 'jiyujia'
SLUG = 'enveda-075-native-head-training-roster'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
INVENTORY = 'jiyujia/enveda-075-cr1-official-train-inventory/2'
INVENTORY_SEAL = '5bf0852ecfc76479d85f4074fb9e71593848af1105b41207e072ab0d251e3702'
FILES = ('cr1_pilot_structures.parquet', 'cr1_pilot_scan_rows.parquet')
RIKEN = ('jiyujia/enveda-075-riken-pc-guard-identity-audit/2', 'riken_pc_guard_roster.json',
         '8de577f439e7b154b1a6302bb48b07b937e8801029045b96c185acc1e601caaf')
SEED = 'native-head-training-roster/2026-11-29/v1/'
CHANNELS = (('fit', 'train', 'enveda-180', 'timsTOF', 256), ('internal', 'validation', 'enveda-180', 'timsTOF', 128),
            ('external', 'validation', 'gnps', 'Orbitrap', 64),
            ('external', 'validation', 'pluskal_ms2', 'Orbitrap', 64))
ADDUCT = '[M+H]+'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def mounted(inputs, scope, filename):
    name = scope.split('/')[1] if '/' in scope else scope
    paths = [p for p in inputs.rglob(filename) if name.casefold() in {part.casefold() for part in p.parts}]
    if len(paths) != 1:
        raise ValueError(f'Expected one {filename} in {scope}')
    return paths[0]


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Frozen file hash differs for {path.name}')
    return path


def opaque(secret, kind, value):
    return kind + '_' + hmac.digest(secret, (kind + '/' + str(value)).encode(), 'sha256').hex()[:24]


def exclusions(inputs, profiles, identify):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    import pyarrow.parquet as pq

    keys, cores, counts = set(), set(), {}
    tautomerizer = rdMolStandardize.TautomerEnumerator()
    for name, spec in profiles.items():
        ref, filename, pin, rows, kind, packed = spec
        data = (zlib.decompress(base64.b64decode(packed)) if packed else
                checked(mounted(inputs, ref, filename), pin).read_bytes())
        if sha256(data).hexdigest() != pin:
            raise ValueError(f'Isolation input differs for {name}')
        if kind == 'parquet':
            structures = pq.read_table(BytesIO(data), columns=['truth_smiles']).column(0).to_pylist()
        elif kind == 'csv':
            structures = [item['truth_smiles'] for item in csv.DictReader(data.decode().splitlines())]
        else:
            structures = [item['smiles'] for item in json.loads(data).values()]
        if len(structures) != rows:
            raise ValueError(f'Development roster size differs for {name}')
        for smiles in set(structures):
            key = identify(smiles)
            if key is None:
                raise ValueError(f'Unresolvable official identity in {name}')
            mol = Chem.MolFromSmiles(smiles)
            Chem.RemoveStereochemistry(mol)
            keys.update((key[0], Chem.MolToInchiKey(mol)[:14]))
            cores.update(sha256(core.encode()).hexdigest()
                         for core in generic_cores(mol) | generic_cores(tautomerizer.Canonicalize(mol)))
        counts[name] = dict(ref=ref, file=filename, sha256=pin, cases=rows, official_raw_and_core=True)
    ref, filename, pin = RIKEN
    riken = json.loads(checked(mounted(inputs, ref, filename), pin).read_bytes())
    riken_cores = {row['scaffold_sha256'] for row in riken['roster'].values()}
    if riken['cases'] != len(riken_cores) or len(riken_cores) != 80:
        raise ValueError('The exact archived RIKEN scaffold roster differs')
    counts['riken80'] = dict(ref=ref, file=filename, sha256=pin, cases=80, official_raw_and_core=False)
    return keys, cores | riken_cores, counts


def frozen_roster(population, inventory_rows, denied_keys, denied_cores):
    from rdkit import Chem

    @lru_cache(maxsize=32768)
    def core_hashes(scaffold):
        mol = Chem.MolFromSmiles(scaffold)
        if mol is None:
            raise ValueError('Unparseable generic scaffold in fixed training inventory')
        return {sha256(core.encode()).hexdigest() for core in {scaffold} | generic_cores(mol)}

    by_id = {row['molecule_id']: row for row in population}
    groups = {row['split_group'] for row in population
              if denied_keys.intersection([row['official_identity'], *row['raw_connectivities']])
              or any(core_hashes(core) & denied_cores for core in row['generic_scaffolds'])}
    native = defaultdict(list)
    in_source_ids = set()
    allowed = {(source, instrument) for _, _, source, instrument, _ in CHANNELS}
    for row in inventory_rows:
        channel = (row['source'], row['instrument'])
        if row['source'] == 'enveda-180':
            in_source_ids.add(row['molecule_id'])
        if row['adduct'] == ADDUCT and channel in allowed:
            native[channel].append(row)

    groups_used, cores_used, selected, coverage = set(), set(), {}, {}
    for role, split, source, instrument, quota in CHANNELS:
        rows = defaultdict(list)
        for scan in native[source, instrument]:
            mid = scan['molecule_id']
            item = by_id[mid]
            if (item['split'] == split and item['split_group'] not in groups and item['generic_scaffolds']
                    and (role != 'external' or mid not in in_source_ids)):
                rows[mid].append(scan)
        block = sorted(rows, key=lambda mid: (sha256((SEED + role + '/' + mid).encode()).digest(), mid))
        kept = []
        for mid in block:
            item = by_id[mid]
            component = item['split_group']
            cores = set().union(*(core_hashes(core) for core in item['generic_scaffolds']))
            if component in groups_used or cores & cores_used:
                continue
            scans = sorted(rows[mid], key=lambda row: row['parquet_row'])
            if len(scans) not in (1, 2) or len({row['parquet_row'] for row in scans}) != len(scans):
                raise ValueError('Frozen inventory acquisition count disagrees with its contract')
            groups_used.add(component)
            cores_used.update(cores)
            selected[mid] = (role, item, scans)
            kept.append(mid)
            if len(kept) == quota:
                break
        if not kept:
            raise ValueError(f'No eligible inventory acquisitions for {role}/{source}/{instrument}')
        coverage[f'{role}/{source}/{instrument}'] = dict(target=quota, preselected=len(rows), kept=len(kept))
    return selected, coverage, len(groups)


def read_spectra(train, indices, columns):
    import numpy as np

    ordered = np.array(sorted(indices), dtype=np.int64)
    start, found = 0, {}
    for batch in train.iter_batches(batch_size=8192, columns=columns):
        end = start + len(batch)
        i, j = np.searchsorted(ordered, [start, end])
        if i != j:
            for ix, row in zip(ordered[i:j], batch.take(ordered[i:j] - start).to_pylist(), strict=True):
                found[int(ix)] = row
        if j == len(ordered):
            break
        start = end
    if found.keys() != indices:
        raise ValueError('Some pinned raw scan rows did not resolve')
    return found


def write_payload(mode, out, blind, labels, schema):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if mode == 'blind':
        pq.write_table(pa.Table.from_pylist(blind, schema=schema), out / 'test.parquet', compression='zstd')
        with (out / 'sample_submission.csv').open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('molecule_id', 'smiles'))
            writer.writerows((row['molecule_id'], 'CCO') for row in labels)
        return ('test.parquet', 'sample_submission.csv')
    filename = 'native_head_training_labels.json'
    (out / filename).write_text(json.dumps(labels, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n')
    return (filename,)


def run(mode, secret, profiles, inputs, out):
    from rdkit import RDLogger
    import pyarrow.parquet as pq

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    inv = json.loads(checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL).read_bytes())
    train = pq.ParquetFile(checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA))
    if inv['status'] != 'measured' or inv['training_sha256'] != TRAIN_SHA or inv['training_rows'] != train.metadata.num_rows:
        raise ValueError('Official train and retrieval inventory refer to different source bytes')
    population, inventory_rows = (pq.read_table(checked(mounted(inputs, INVENTORY, name), inv['files'][name])).to_pylist()
                                  for name in FILES)
    if len(population) != 23735 or len(inventory_rows) != 83937:
        raise ValueError('Unexpected official inventory roster')
    keys, cores, isolation = exclusions(inputs, profiles, identify)
    selected, quotas, blocked_groups = frozen_roster(population, inventory_rows, keys, cores)
    schema = pq.read_schema(mounted(inputs, COMPETITION, 'test.parquet')).remove_metadata()
    spectrum_columns = [name for name in schema.names if name not in ('molecule_id', 'spectrum_id')]
    wanted = {scan['parquet_row'] for _, _, scans in selected.values() for scan in scans}
    retrieved = read_spectra(train, wanted, ['normalized_smiles', 'ingest_lib', *spectrum_columns])
    blind, labels = [], []
    for mid, (role, item, scans) in selected.items():
        alias = opaque(secret, 'm', mid)
        key = identify(item['smiles'])
        if key is None or key[0] != item['official_identity']:
            raise ValueError('Frozen structure does not match the official identity')
        for scan in scans:
            offset = scan['parquet_row']
            raw = retrieved[offset]
            if (identify(raw['normalized_smiles']) != key or raw['ingest_lib'] != scan['source']
                    or raw['instrument_type'] != scan['instrument'] or raw['adduct'] != ADDUCT
                    or raw['precursor_mz'] != scan['precursor_mz']
                    or str(raw['ionization_mode']).casefold() not in ('positive', 'pos', '+')):
                raise ValueError('Frozen scan binding differs from acquisition bytes')
            peaks = zip(raw['ms2_mzs'], raw['ms2_normalized_intensities'], strict=True)
            if sum(m is not None and i is not None and isfinite(m) and isfinite(i) and m > 0 and i > 0
                   for m, i in peaks) < 4:
                raise ValueError('Retained acquisition failed the measured peak inventory filter')
            blind.append(dict(molecule_id=alias, spectrum_id=opaque(secret, 's', offset),
                              **{name: raw[name] for name in spectrum_columns}))
        labels.append(dict(molecule_id=alias, truth_smiles=item['smiles'], official_identity=key, split=role,
                           source=scans[0]['source'], instrument=scans[0]['instrument'],
                           scaffold_component=opaque(secret, 'g', item['split_group'])))
    blind.sort(key=lambda r: (r['molecule_id'], r['spectrum_id']))
    labels.sort(key=lambda r: r['molecule_id'])
    if len({r['molecule_id'] for r in labels}) != len(labels) or len({r['spectrum_id'] for r in blind}) != len(blind):
        raise ValueError('Duplicate opaque molecule or spectrum aliases')
    outputs = write_payload(mode, out, blind, labels, schema)
    seal = dict(status='sealed', mode=mode, train_sha256=TRAIN_SHA, inventory=INVENTORY,
                inventory_seal_sha256=INVENTORY_SEAL, isolation=isolation,
                isolation_scope='The RIKEN archive proves exact scaffold exclusion and RIKEN acquisitions are absent. '
                                'Cross-source RIKEN identity beyond those cores and external model exposure are unresolved.',
                support_scope='A measured protonated training-derived query roster. Exact v4 heads are not yet produced.',
                selection='Fixed hash order within eligible source, native instrument and existing skeleton-disjoint inventory fold. '
                          'One identity per inventory component and no Enveda-acquired identity in external controls.',
                excluded_inventory_components=blocked_groups, quotas=quotas, cases=len(labels), scans=len(blind),
                original_energy_units=dict(Counter(str(r['collision_energy_orig_units']) for r in blind)),
                namespace_commitment=sha256(secret).hexdigest(),
                roster_sha256=sha256(''.join(r['molecule_id'] + '\n' for r in labels).encode()).hexdigest(),
                scans_sha256=sha256(''.join(r['molecule_id'] + '/' + r['spectrum_id'] + '\n' for r in blind).encode()).hexdigest(),
                labels_exported=(mode == 'labels'), competition_submission=False, new_model_requests=0,
                outputs={name: dict(bytes=(out / name).stat().st_size, sha256=digest(out / name)) for name in outputs})
    (out / f'native_head_training_{mode}_seal.json').write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(mode=mode, cases=len(labels), scans=len(blind), quotas=quotas)), flush=True)


def build(out, np60_archive):
    from real_trace_build import CFG, functions

    here = Path(__file__).resolve().parent
    refs = here.parents[2] / 'data/references'
    common = run_path(str(here.parent / 'virtual_np/build.py'))
    inventory = json.loads((refs / '075-cr1-official-train-inventory-2026-11-29.json').read_bytes())
    if (inventory['status'], inventory['kernel'], inventory['result_sha256']) != ('COMPLETE', INVENTORY, INVENTORY_SEAL):
        raise ValueError('Exact completed CR1 inventory receipt is required')
    recover = run_path(str(here / 'pc_guard_identity_audit.py'))['packed_label']
    profiles = {}
    for cohort, count in (('np60', 60), ('mb110', 110), ('class1', 48)):
        _, pin, path, _ = CFG[cohort]
        raw = recover(np60_archive, pin) if cohort == 'np60' else checked(path, pin).read_bytes()
        profiles[cohort] = (None, f'{cohort} pinned label bundle', pin, count, 'parquet', common['pack'](raw)[0])
    e180 = json.loads((refs / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
    casmi = json.loads((refs / '075-casmi2022-holdout-assets-2026-11-29.json').read_bytes())
    labels = casmi['verified_assets']['labels']
    casmi_file = 'casmi2022_holdout_labels.csv'
    if e180['scorer_status'] != 'COMPLETE' or casmi['status'] != 'VERIFIED':
        raise ValueError('Expected sealed E180121 and CASMI2022 isolation manifests')
    profiles['e18057'] = ('jiyujia/enveda-075-e180-nonprotonated-select/2', 'labels.parquet',
                          CFG['e18057'][1], 57, 'parquet', None)
    profiles['e180121'] = (e180['scorer'], 'e180121_score_only_labels.json',
                           e180['label_seal']['label_sha256'], 121, 'json', None)
    profiles['casmi2022'] = (labels['ref'], casmi_file, labels['manifest']['outputs'][casmi_file]['sha256'], 177, 'csv', None)
    constants = ('COMPETITION', 'TRAIN_SHA', 'INVENTORY', 'INVENTORY_SEAL', 'FILES', 'RIKEN', 'SEED', 'CHANNELS', 'ADDUCT')
    helper = 'from collections import Counter, defaultdict\nimport base64,csv,hmac,json,subprocess,sys,zlib\n' \
             'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO\n' \
             'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")'
    runtime_functions = ('digest', 'mounted', 'checked', 'opaque', 'exclusions', 'frozen_roster', 'read_spectra',
                         'write_payload', 'run')
    runtime = '\n\n'.join((helper, common['METRIC_BOOTSTRAP'], '\n'.join(f'{n}={globals()[n]!r}' for n in constants),
                           functions(here / 'casmi2022_holdout_exposure.py', ['generic_cores']),
                           functions(here.parent / 'virtual_np/c39_request_cache.py', ['identity_function']),
                           functions(Path(__file__), runtime_functions)))
    secret = secrets.token_hex(32)
    mounts = [INVENTORY, RIKEN[0], *(row[0] for row in profiles.values() if row[0])]
    result = {}
    for mode in ('blind', 'labels'):
        slug = f'{SLUG}-{mode}'
        entry = runtime + f'\n\nrun({mode!r},bytes.fromhex({secret!r}),{profiles!r},inputs,out)\n'
        compile(entry, slug, 'exec')
        loc = out / mode
        loc.mkdir(parents=True, exist_ok=False, mode=0o700)
        (loc / 'run.py').write_text(entry)
        metadata = dict(id=f'{OWNER}/{slug}', title=slug, language='python', code_file='run.py', kernel_type='script',
                        is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[COMPETITION],
                        kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
        meta = loc / 'kernel-metadata.json'
        meta.write_text(json.dumps(metadata, indent=2) + '\n')
        result[mode] = dict(ref=metadata['id'] + '/1', runtime_sha256=digest(loc / 'run.py'),
                            metadata_sha256=digest(meta), bytes=len(entry.encode()))
    return dict(packages=result, mounts=mounts, status='PACKAGED')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--np60-archive', type=Path, default=Path('/private/tmp/enveda-1128-trace-template-np60/run.py'))
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
