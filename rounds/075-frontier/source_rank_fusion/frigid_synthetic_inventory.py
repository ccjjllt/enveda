"""Prepare a provenance-bound, scaffold-separated sample of public ICEBERG training spectra."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from inspect import getsource
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from runpy import run_path
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import Request, urlopen

from casmi2022_holdout_exposure import generic_cores
from native_head_training_roster import checked, digest, mounted


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-frigid-synthetic-inventory'
OWNER = 'jiyujia'
HF_REVISION = '3e34ce31b4871de3a043dd92f28d790e4ff193a5'
HF_REPO = 'https://huggingface.co/datasets/Corning/ai4sci-massspecgym-retrieval'
LABELS_FILE = 'development/synthetic_augmentation/labels.tsv'
LABELS_BYTES = 398064763
LABELS_SHA = '8d6506976f9105bd49fc12c14e7fab2ddfb6d1130d871a10b651ece59c833705'
ARCHIVE_URL = 'https://zenodo.org/records/20671842/files/msg_aug_filt.tar.gz'
ARCHIVE_MD5 = '32d8813d84d06364fc318e81f9cb4416'
ARCHIVE_PREFIX = 32 << 20
LABEL_ROWS, SAMPLE_MOLECULES, SPECTRA_PER_MOLECULE = 2333485, 32768, 3
SEED = 'enveda-075-synthetic-casmi-2026-11-30/v1'
REPORT = 'frigid_synthetic_inventory.json'
SAMPLE = 'frigid_synthetic_catalog.parquet'
HOLDOUTS = {
    'native_head': ('jiyujia/enveda-075-native-head-labels-validation/1', 'native_head_validation_labels.json',
                    '25432ee8aa1c19baa7da38af8b061c063ab79ec5979c67beb6d984f1f7a58f16', 256, 'json'),
    'mb110': ('jiyujia/enveda-075b-external-massbank-202611/1', 'labels.parquet',
              '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419', 110, 'parquet'),
    'casmi2022': ('jiyujia/enveda-075-casmi2022-holdout-labels/1', 'casmi2022_holdout_labels.csv',
                  '53b100ffae2ad0adb38426af002979cbba6452fa3927f82bb6ccd42ad1f10c98', 177, 'csv'),
}


def labels_from_public_release(path):
    url = f'{HF_REPO}/resolve/{HF_REVISION}/{LABELS_FILE}'
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'CASMI-synthetic-inventory/1'}
    n, pin = 0, sha256()
    with urlopen(Request(url, headers=headers), timeout=120) as response, path.open('wb') as stream:
        for block in iter(lambda: response.read(4 << 20), b''):
            n += len(block)
            if n > LABELS_BYTES:
                raise ValueError('Published synthetic labels exceed the immutable byte count')
            pin.update(block)
            stream.write(block)
    if n != LABELS_BYTES or pin.hexdigest() != LABELS_SHA:
        raise ValueError('Published synthetic label file does not match the release manifest')
    return url


def inspect_archive_prefix():
    headers = {'Accept-Encoding': 'identity', 'Range': f'bytes=0-{ARCHIVE_PREFIX - 1}',
               'User-Agent': 'CASMI-synthetic-inventory/1'}
    with urlopen(Request(ARCHIVE_URL, headers=headers), timeout=120) as response:
        payload = response.read(ARCHIVE_PREFIX)
        content_range = response.headers.get('Content-Range')
        status = response.status
    if len(payload) != ARCHIVE_PREFIX or not payload.startswith(b'\x1f\x8b'):
        raise ValueError('The author archive prefix is missing or is not gzip')
    members, examples = [], []
    try:
        with tarfile.open(fileobj=BytesIO(payload), mode='r|gz') as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if len(members) < 16:
                    members.append(dict(name=member.name, bytes=member.size, file=member.isfile()))
                if member.isfile() and name.suffix == '.json' and 0 < member.size < (1 << 20):
                    with archive.extractfile(member) as stream:
                        data = json.load(stream)
                    table = data.get('output_tbl')
                    if isinstance(table, dict):
                        examples.append(dict(name=member.name, parent_fields=sorted(data), table_fields=sorted(table),
                                             cand_ion=data.get('cand_ion'),
                                             array_lengths={k: len(v) for k, v in table.items() if isinstance(v, list)}))
                if len(examples) == 8:
                    break
    except (tarfile.ReadError, EOFError):
        if not members:
            raise
    return dict(status='bounded_prefix', http_status=status, content_range=content_range, prefix_bytes=len(payload),
                prefix_sha256=sha256(payload).hexdigest(), first_members=members,
                output_table_examples=examples, published_full_archive_md5=ARCHIVE_MD5)


def read_holdouts(inputs, structure_keys):
    import pyarrow.parquet as pq

    raw_keys, identities, cores = set(), set(), set()
    summary = {}
    for panel, (ref, name, pin, expected, kind) in HOLDOUTS.items():
        path = checked(mounted(inputs, ref, name), pin)
        if kind == 'parquet':
            labels = pq.read_table(path, columns=['truth_smiles']).column(0).to_pylist()
        elif kind == 'csv':
            with path.open(newline='') as source:
                labels = [r['truth_smiles'] for r in csv.DictReader(source)]
        else:
            labels = [r['truth_smiles'] for r in json.loads(path.read_bytes())]
        if len(labels) != expected:
            raise ValueError(f'Unexpected sealed roster size for {panel}')
        for smiles in labels:
            raw, identity, scaffolds, _ = structure_keys(smiles)
            if len(raw) != 14 or len(identity) != 14:
                raise ValueError(f'Unresolved held-out identity in {panel}')
            raw_keys.add(raw)
            identities.add(identity)
            cores.update(scaffolds)
        summary[panel] = dict(ref=ref, labels_sha256=pin, cases=len(labels))
    return raw_keys, identities, cores, summary


def select(path, held, structure_keys):
    representatives, reasons, ions = {}, Counter(), Counter()
    rows = 0
    with path.open(newline='') as source:
        reader = csv.DictReader(source, delimiter='\t')
        header = reader.fieldnames
        if not {'spec', 'smiles', 'inchikey', 'formula'} <= set(header or ()):
            raise ValueError(f'Unexpected public label contract: {header}')
        for row in reader:
            rows += 1
            raw, smiles = row['inchikey'].split('-', 1)[0], row['smiles']
            ions[row.get('ionization') or row.get('adduct') or '<unrecorded>'] += 1
            if len(raw) == 14 and raw.isascii() and raw.isupper() and smiles:
                representatives[raw] = min(representatives.get(raw, smiles), smiles)
            else:
                reasons['missing_pubchem_key_or_structure'] += 1
    if rows != LABEL_ROWS:
        raise ValueError(f'Unexpected public synthetic row count {rows}')

    held_raw, held_official, held_cores, _ = held
    output, seen = {}, set()
    for published_key in sorted(representatives, key=lambda key: sha256((SEED + '/' + key).encode()).digest()):
        smiles = representatives[published_key]
        if published_key in held_raw:
            reasons['same_raw_key'] += 1
            continue
        try:
            raw, identity, scaffolds, heavy = structure_keys(smiles)
        except (ValueError, RuntimeError):
            reasons['unparseable'] += 1
            continue
        if raw != published_key or len(identity) != 14 or not 8 <= heavy <= 65:
            reasons['unresolved_source_key_or_heavy_size'] += 1
            continue
        if raw in held_raw or identity in held_official:
            reasons['same_held_identity'] += 1
            continue
        if not scaffolds or scaffolds & held_cores:
            reasons['acyclic_or_held_generic_scaffold'] += 1
            continue
        if identity in seen:
            reasons['official_identity_duplicate'] += 1
            continue
        output[published_key] = dict(smiles=smiles, official_key=identity, raw_key=raw, heavy_atoms=heavy,
                                     selection_index=len(output))
        seen.add(identity)
        if len(output) == SAMPLE_MOLECULES:
            break
    if len(output) < 8192:
        raise ValueError(f'Only {len(output)} eligible fixed-prefix search molecules')
    return output, dict(raw_rows=rows, distinct_published_keys=len(representatives), label_columns=header,
                        ion_labels=ions, skips=reasons)


def held_structure_keys(Chem, tautomer, smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Unparseable SMILES')
    raw = Chem.MolToInchiKey(mol)[:14]
    Chem.RemoveStereochemistry(mol)
    canonical = tautomer.Canonicalize(mol)
    return raw, Chem.MolToInchiKey(canonical)[:14], generic_cores(mol) | generic_cores(canonical), mol.GetNumHeavyAtoms()


def sample_acquisitions(path, selection):
    spectra = defaultdict(dict)
    with path.open(newline='') as source:
        for row in csv.DictReader(source, delimiter='\t'):
            key = row['inchikey'].split('-', 1)[0]
            item = selection.get(key)
            if item is None or item['smiles'] != row['smiles'] or not row['spec']:
                continue
            alias = row['spec']
            choice = dict(item, spectrum_id=alias, precursor_formula=row['formula'],
                          published_ion=row.get('ionization') or row.get('adduct') or None,
                          published_instrument=row.get('instrument') or None,
                          published_energy=row.get('collision_energy') or row.get('collision_energy_ev') or None)
            options = spectra[key]
            options[alias] = choice
            if len(options) > SPECTRA_PER_MOLECULE:
                discard = max(options, key=lambda value: sha256((SEED + '/' + value).encode()).digest())
                options.pop(discard)
    if spectra.keys() != selection.keys():
        raise ValueError('The sample cannot bind one acquisition per selected published structure')
    return [row for key in selection for _, row in sorted(spectra[key].items())]


def run(inputs, out):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected metric RDKit')
    RDLogger.DisableLog('rdApp.*')
    tautomer = rdMolStandardize.TautomerEnumerator()
    def structure_keys(smiles):
        return held_structure_keys(Chem, tautomer, smiles)

    start = monotonic()
    held = read_holdouts(inputs, structure_keys)
    archive = inspect_archive_prefix()
    with TemporaryDirectory(prefix='frigid-syn-source-') as scratch:
        path = Path(scratch) / 'labels.tsv'
        source = labels_from_public_release(path)
        print(f'Downloaded and verified {LABELS_BYTES} synthetic label bytes', flush=True)
        selection, report = select(path, held, structure_keys)
        records = sample_acquisitions(path, selection)
    sample = out / SAMPLE
    pq.write_table(pa.Table.from_pylist(records), sample, compression='zstd')
    report.update(status='inventoried', source=source, source_sha256=LABELS_SHA, source_bytes=LABELS_BYTES,
                  archive=archive, selected_structures=len(selection), selected_rows=len(records),
                  sample_sha256=digest(sample), first_training_prefix=8192, no_gold_export=True,
                  holdouts=held[-1], distinct_held_raw=len(held[0]), distinct_held_official=len(held[1]),
                  distinct_held_scaffolds=len(held[2]), wall_seconds=monotonic() - start,
                  scope='Exclusion of all listed CASMI development truths by raw and tautomer-normalized identity '
                        'and original/tautomer generic scaffolds. The retained seed catalog contains synthetic '
                        'labels only. No simulation model, fitting or competition submission.')
    (out / REPORT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('HF_REPO', 'HF_REVISION', 'LABELS_FILE', 'LABELS_BYTES', 'LABELS_SHA', 'ARCHIVE_URL', 'ARCHIVE_MD5',
             'ARCHIVE_PREFIX', 'LABEL_ROWS', 'SAMPLE_MOLECULES', 'SPECTRA_PER_MOLECULE', 'SEED', 'REPORT',
             'SAMPLE', 'HOLDOUTS')
    imports = ('from collections import Counter, defaultdict\nimport csv\nfrom hashlib import file_digest, sha256\n'
               'from io import BytesIO\nimport json\nfrom pathlib import Path, PurePosixPath\n'
               'import subprocess,sys,tarfile\nfrom tempfile import TemporaryDirectory\n'
               'from time import monotonic\nfrom urllib.request import Request,urlopen\n'
               "inputs=Path('/kaggle/input');out=Path('/kaggle/working')")
    methods = (checked, digest, mounted, generic_cores, labels_from_public_release, inspect_archive_prefix,
               held_structure_keys, read_holdouts, select, sample_acquisitions, run)
    source = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                          '\n'.join(f'{name} = {globals()[name]!r}' for name in names),
                          *(getsource(fn) for fn in methods), 'run(inputs,out)\n'))
    compile(source, SLUG, 'exec')
    mounts = [source[0] for source in HOLDOUTS.values()]
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], competition_sources=[], docker_image=common['IMAGE'])
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), mounts=mounts, outputs=[REPORT, SAMPLE])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
