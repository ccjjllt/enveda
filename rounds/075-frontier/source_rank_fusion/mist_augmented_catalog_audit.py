"""Audit held CASMI identities against the published MIST 4M augmentation catalog."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-mist-aug-catalog'
ASSET_REF = f'{OWNER}/{SLUG}-asset/1'
REVISION = 'd2e86d0c3bd905a6d578c0dd6053ed2bd41f9c2a'
REPOSITORY = 'roman-bushuiev/MassSpecGym'
AUTHOR_FILE = 'MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv'
DATA_FILE = 'mist_aug_4m_molecules.tsv'
SEAL = 'mist_aug_4m_asset.json'
RESULT = 'mist_aug_4m_overlap.json'
ELIGIBILITY = 'mist_aug_4m_eligible.json'
PAPER = 'https://arxiv.org/html/2606.19624v2#S6.SS1.SSS2'
WEIGHT_PIN = '9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177'


def fetch():
    from urllib.request import Request, urlopen

    if not re.fullmatch('[0-9a-f]{40}', REVISION):
        raise ValueError('Require an immutable official MassSpecGym revision')
    root = f'https://huggingface.co/datasets/{REPOSITORY}'
    listing = f'https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/data/molecules'
    with urlopen(Request(listing, headers={'User-Agent': 'Enveda-research-publisher-pin/1'}), timeout=60) as response:
        entries = json.load(response)
    relative = f'data/molecules/{AUTHOR_FILE}'
    item, = (record for record in entries if record['path'] == relative)
    expected = item['lfs']['oid'].removeprefix('sha256:')
    size = item['size']
    if (not re.fullmatch('[0-9a-f]{64}', expected) or item['lfs']['size'] != size
            or not 10_000_000 <= size <= 2_000_000_000):
        raise ValueError('The publisher metadata does not bind a sensible exact LFS artifact')
    url = f'{root}/resolve/{REVISION}/{relative}'
    digest, downloaded = sha256(), 0
    destination = out / DATA_FILE
    with urlopen(Request(url, headers={'User-Agent': 'Enveda-research-publisher-pin/1'}), timeout=120) as response:
        with destination.open('wb') as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
                digest.update(block)
                downloaded += len(block)
                if downloaded > size:
                    raise ValueError('The published artifact exceeded its pinned size')
    if (digest.hexdigest(), downloaded) != (expected, size):
        raise ValueError('Downloaded catalog differs from the pinned publisher metadata')
    with destination.open(encoding='utf-8', newline='') as stream:
        header = next(csv.reader(stream, delimiter='\t'))
        rows = sum(bool(line.strip()) for line in stream)
    smiles_column, = (field for field in header if field.strip().lower() == 'smiles')
    if not 3_000_000 <= rows <= 5_000_000:
        raise ValueError('Does not look like the full author-listed 4M catalog')
    report = dict(status='sealed', rows=rows, columns=header, smiles_column=smiles_column,
                  sha256=expected, bytes=size, publisher_lfs_metadata_verified=True,
                  url=url, revision=REVISION, repository=REPOSITORY, research_binding=PAPER,
                  weight_sha256=WEIGHT_PIN, labels_mounted=False, competition_submission=False,
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (out / SEAL).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def generic_scaffold(mol):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else ''


def connectivity(mol):
    from rdkit import Chem

    key = Chem.MolToInchiKey(mol)[:14]
    if len(key) != 14:
        raise ValueError('Unresolved connectivity')
    return key


def scan_partition(task):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    number, catalog, start, stop, column, held, composition_index, topology_index = task
    RDLogger.DisableLog('rdApp.*')
    tautomer = rdMolStandardize.TautomerEnumerator()
    ids, scaffolds, counts = set(), set(), Counter()
    with catalog.open('rb') as stream:
        stream.seek(start)
        position = start
        while position < stop:
            line = stream.readline()
            if not line:
                raise ValueError('The catalog ended before the sealed byte range')
            position += len(line)
            if not line.strip():
                continue
            counts['rows'] += 1
            if counts['rows'] % 250_000 == 0:
                print('Catalog partition', number, 'rows', counts['rows'], flush=True)
            try:
                fields = next(csv.reader([line.decode('utf-8')], delimiter='\t', strict=True))
                if len(fields) != 2:
                    raise ValueError('Expected the original two TSV columns')
                mol = Chem.MolFromSmiles(fields[column], sanitize=False)
            except (ValueError, RuntimeError, csv.Error):
                mol = None
            if mol is None:
                counts['unparseable_rows'] += 1
                continue
            elements, core = topology_signature(mol)
            id_cases = composition_index.get(elements, set()) - ids
            scaffold_cases = topology_index.get(core, set()) - (scaffolds | ids)
            if not (id_cases or scaffold_cases):
                continue
            counts['potential_overlap_rows'] += 1
            try:
                Chem.SanitizeMol(mol)
                Chem.RemoveStereochemistry(mol)
                if scaffold_cases:
                    raw = generic_scaffold(mol)
                    same = {alias for alias in scaffold_cases if raw in held[alias][1]}
                    scaffolds.update(same)
                    scaffold_cases -= same
                if id_cases or scaffold_cases:
                    canon = tautomer.Canonicalize(mol)
                    if id_cases:
                        keys = {connectivity(mol), connectivity(canon)}
                        ids.update(alias for alias in id_cases if keys & held[alias][0])
                    if scaffold_cases:
                        scaffold = generic_scaffold(canon)
                        scaffolds.update(alias for alias in scaffold_cases if scaffold in held[alias][1])
            except (ValueError, RuntimeError):
                counts['potential_overlap_unresolved_rows'] += 1
        if position != stop:
            raise ValueError('A catalog partition ended on a partial line')
    return number, dict(start=start, stop=stop, rows=counts['rows']), ids, scaffolds, counts


def catalog_ranges(catalog, size, partitions):
    with catalog.open('rb') as stream:
        header = next(csv.reader([stream.readline().decode('utf-8')], delimiter='\t', strict=True))
        content = stream.tell()
        boundaries = [content]
        for i in range(1, partitions):
            offset = content + (size - content) * i // partitions
            stream.seek(offset - 1)
            stream.readline()
            boundaries.append(stream.tell())
    boundaries.append(size)
    if boundaries != sorted(set(boundaries)):
        raise ValueError('Catalog ranges must be large, consecutive, and nonempty')
    return header, list(zip(boundaries[:-1], boundaries[1:], strict=True))


def overlap():
    from multiprocessing import get_context
    import os
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use the exact CASMI identity RDKit')
    RDLogger.DisableLog('rdApp.*')
    started = monotonic()
    tautomer = rdMolStandardize.TautomerEnumerator()

    path = file_for(inputs, ASSET_REF, SEAL)
    report = json.loads(checked(path, ASSET_PIN))
    if (report['status'] != 'sealed' or report['revision'] != REVISION or report['weight_sha256'] != WEIGHT_PIN
            or not report['publisher_lfs_metadata_verified'] or report['labels_mounted']):
        raise ValueError('Expected the exact author catalog')
    catalog = path.with_name(DATA_FILE)
    with catalog.open('rb') as stream:
        output_hash = file_digest(stream, 'sha256').hexdigest()
    if (catalog.stat().st_size, output_hash) != (report['bytes'], report['sha256']):
        raise ValueError('The sealed catalog bytes changed')

    held, composition_index, topology_index = {}, defaultdict(set), defaultdict(set)
    for cohort, spec in PANELS.items():
        ref, name, pin, labels, label_pin, key_field, size = spec
        members = json.loads(checked(file_for(inputs, ref, name), pin))
        label_columns = ['molecule_id', 'truth_smiles', key_field]
        rows = pq.read_table(BytesIO(checked(file_for(inputs, labels, 'labels.parquet'), label_pin)),
                             columns=label_columns).to_pylist()
        selected = {row['molecule_id']: row for row in rows if row['molecule_id'] in members}
        if len(members) != size or selected.keys() != set(members):
            raise ValueError('The previously verified experimental training exclusion changed')
        for mid, row in selected.items():
            mol = Chem.MolFromSmiles(row['truth_smiles'])
            if mol is None:
                raise ValueError('The held structure cannot normalize')
            Chem.RemoveStereochemistry(mol)
            canon = tautomer.Canonicalize(mol)
            key = connectivity(canon)
            if key != row[key_field]:
                raise ValueError('The held connectivity disagrees with the official label')
            composition, core = topology_signature(mol)
            alias = cohort, mid
            scaffolds = {generic_scaffold(mol), generic_scaffold(canon)} - {''}
            held[alias] = ({connectivity(mol), key}, scaffolds)
            composition_index[composition].add(alias)
            if scaffolds:
                topology_index[core].add(alias)

    workers = min(4, len(os.sched_getaffinity(0)))
    header, ranges = catalog_ranges(catalog, report['bytes'], workers)
    if header != report['columns']:
        raise ValueError('Catalog TSV header differs from asset receipt')
    column = header.index(report['smiles_column'])
    tasks = [(i, catalog, start, stop, column, held, composition_index, topology_index)
             for i, (start, stop) in enumerate(ranges)]
    ids, scaffolds, counts, coverage = set(), set(), Counter(), {}
    with get_context('fork').Pool(workers) as executor:
        for number, manifest, found_ids, found_scaffolds, processed in executor.imap_unordered(scan_partition, tasks):
            coverage[number] = manifest
            ids.update(found_ids)
            scaffolds.update(found_scaffolds)
            counts.update(processed)
    if counts['rows'] != report['rows']:
        raise ValueError('Not all author catalog rows were examined')
    unresolved = counts['unparseable_rows'] + counts['potential_overlap_unresolved_rows']
    summaries, eligible = {}, {}
    for cohort in PANELS:
        roster = {alias for alias in held if alias[0] == cohort}
        passed = roster - ids - scaffolds
        eligible[cohort] = sorted(mid for _, mid in passed)
        summaries[cohort] = dict(real_train_val_isolated=len(roster), synthetic_identity_overlap=len(roster & ids),
                                 synthetic_scaffold_only=len((roster & scaffolds) - ids),
                                 no_catalog_match=len(passed),
                                 acyclic_no_catalog_match=sum(not held[alias][1] for alias in passed))
    output = out / ELIGIBILITY
    output.write_text(json.dumps(eligible if not unresolved else {}, sort_keys=True) + '\n')
    summary = dict(status='scored', competition_submission=False, report_scope='author-listed augmentation corpus',
                   training_cache_bytes_audited=False, weight_sha256=WEIGHT_PIN, asset_sha256=ASSET_PIN,
                   catalog_sha256=output_hash, counts=dict(counts), panels=summaries,
                   workers=workers, partition_coverage=[coverage[i] for i in range(workers)],
                   strict_eligibility_exported=not unresolved, eligible_sha256=sha256(output.read_bytes()).hexdigest(),
                   held_labels_exported=False, elapsed_seconds=monotonic() - started,
                   runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (out / RESULT).write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def inputs_from_receipts():
    mb = json.loads((REFS / '075-diffms-v3-public-assets-2026-12-01.json').read_bytes())['mist_exposure']
    e180 = json.loads((REFS / '075-e18057-mist-noaug-transfer-2026-12-01.json').read_bytes())['overlap']
    if mb['isolated_overlap_status'] != 'COMPLETE' or e180['kaggle_status'] != 'COMPLETE':
        raise ValueError('Obtain the exact prior experimental roster exclusions')
    return {
        'mb110': (mb['isolated_overlap_run'], 'diffms_mb110_mist_eligible.json', mb['eligible_sha256'],
                  'jiyujia/enveda-075b-external-massbank-202611/1',
                  '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419', 'candidate_id', 53),
        'e18057': (e180['ref'], 'e18057_mist_noaug_eligible.json', e180['result']['eligible_sha256'],
                   'jiyujia/enveda-075-e180-nonprotonated-select/2', e180['result']['label_sha256'], 'truth_key', 49),
    }


def build(stage, out, asset_pin=None, overlap_version=2):
    helpers = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in (
        'REVISION', 'REPOSITORY', 'AUTHOR_FILE', 'DATA_FILE', 'SEAL', 'RESULT', 'ELIGIBILITY',
        'ASSET_REF', 'PAPER', 'WEIGHT_PIN',
    )}
    parts = ('import csv,json,subprocess,sys,re\nfrom collections import Counter,defaultdict,deque\n'
             'from hashlib import file_digest,sha256\nfrom io import BytesIO\nfrom pathlib import Path\n'
             'from time import monotonic\ninputs = Path("/kaggle/input")\nout = Path("/kaggle/working")')
    mounts, datasets = [], []
    if stage == 'asset':
        tail = (getsource(fetch), 'fetch()')
        output = SEAL
    else:
        if not re.fullmatch('[0-9a-f]{64}', asset_pin or ''):
            raise ValueError('Require the verified author catalog seal')
        panels = inputs_from_receipts()
        constants.update(ASSET_PIN=asset_pin, PANELS=panels)
        mounts = [ASSET_REF, *(ref for row in panels.values() for ref in (row[0], row[3]))]
        datasets = [helpers['WHEEL'] + '/1']
        tail = (helpers['METRIC_BOOTSTRAP'], functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked')),
                functions(HERE / 'diffms_mist_provenance.py', ('topology_signature',)),
                *(getsource(f) for f in (generic_scaffold, connectivity, scan_partition, catalog_ranges, overlap)),
                'overlap()')
        output = RESULT
    code = '\n\n'.join((parts, '\n'.join(f'{k}={v!r}' for k, v in constants.items()), *tail)) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=stage == 'asset',
                competition_sources=[], kernel_sources=mounts, dataset_sources=datasets, docker_image=helpers['IMAGE'])
    info = write_package(out, meta, code.encode(), dict(stage=stage, device='CPU', output=output))
    if stage == 'overlap':
        info['ref'] = f'{OWNER}/{slug}/{overlap_version}'
    info['internet'] = stage == 'asset'
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('asset', 'overlap'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--asset-pin')
    parser.add_argument('--overlap-version', type=int, default=2)
    print(json.dumps(build(**vars(parser.parse_args()))))
