"""Compare the sealed MSnLib v8 catalogue with scored held-out structure rosters."""

import argparse
from base64 import b64decode, b64encode
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
from inspect import getsource
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from runpy import run_path
import sys
import zlib

from msnlib_catalog_coverage import CATALOGUE, CATALOGUE_PIN, RECORD, SEAL


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFS = ROOT / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-msnlib-v8-held-coverage'
TRAIN = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
LIBRARIES = (
    ('taeyangg4/casmi26-extlib-gnps-full/1', 'ext_meta.parquet',
     '617e14729dfb7eeca9ea4c4f27d4d7616b280d218ea281ba139ec09bbeb04de6'),
    ('samartalwar/casmi-2026-spectral-library-massbankharmonized/1', 'spectra.parquet',
     '6ebb46b32ddd344d988c3bdb90e7160d4ce46e6d0b900a1217607aa2234c9477'),
)
REMOTE_LABELS = {
    'e18057': ('jiyujia/enveda-075-e180-nonprotonated-select/2', 'labels.parquet',
               'd6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552'),
    'e180121': ('jiyujia/enveda-075-e180121-catalog-pool-score/1', 'e180121_score_only_labels.json',
                '10f64f7caaefc607e13644cb566c803adf31f6fa7e48db36a6cde78c382686e6'),
}
CASES = {'np60': 60, 'mb110': 110, 'class1': 48, 'e18057': 57, 'e180121': 121}
RESULT = 'msnlib_v8_held_coverage.json'
ROWS = 'msnlib_v8_held_coverage_rows.json'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def mounted(inputs, ref, name, expected):
    slug = ref.split('/')[1] if '/' in ref else ref
    matches = [p for p in inputs.rglob(name) if slug.lower() in {part.lower() for part in p.parts}]
    path, = matches
    if digest(path) != expected:
        raise ValueError(f'The fixed input changed: {ref}/{name}')
    return path


def read_labels(inputs, label_blob, controls, identity):
    import pyarrow.parquet as pq

    labels = {}
    for name in CASES:
        if name in REMOTE_LABELS:
            p = mounted(inputs, *REMOTE_LABELS[name])
            if name == 'e180121':
                data = {key: row['smiles'] for key, row in json.loads(p.read_bytes()).items()}
            else:
                data = {r['molecule_id']: r['truth_smiles'] for r in
                        pq.read_table(p, columns=['molecule_id', 'truth_smiles']).to_pylist()}
        else:
            encoded, pin = label_blob[name]
            raw = zlib.decompress(b64decode(encoded, validate=True))
            if sha256(raw).hexdigest() != pin:
                raise ValueError(f'The frozen score-only labels changed: {name}')
            data = {r['molecule_id']: r['truth_smiles'] for r in
                    pq.read_table(BytesIO(raw), columns=['molecule_id', 'truth_smiles']).to_pylist()}
        if len(data) != CASES[name] or data.keys() != controls[name].keys():
            raise ValueError(f'The score-only roster and previously scored ranks disagree: {name}')
        labels[name] = {mid: identity(smiles) for mid, smiles in data.items()}
        if None in labels[name].values() or len(set(labels[name].values())) != CASES[name]:
            raise ValueError(f'The score-only labels do not resolve to distinct metric identities: {name}')
    return labels


def exact_overlap(references, targets, identity, label):
    from rdkit import Chem

    atoms_seen = {key[1] for key in targets}
    found, checked = defaultdict(set), Counter()
    for smiles, inchi, provenance in references:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None and inchi:
            mol = Chem.MolFromInchi(inchi)
            if mol is not None:
                # Normalize the same connectivity under the official scorer, regardless of how it was serialized.
                smiles = Chem.MolToSmiles(mol)
        checked['unique_inputs'] += 1
        if mol is None:
            checked['unparseable'] += 1
            continue
        heavy = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != 'H').items()))
        if heavy not in atoms_seen:
            continue
        checked['exact_heavy_composition_candidates'] += 1
        key = identity(smiles)
        if key in targets:
            found[key].update(provenance)
    print(label, dict(checked), 'matched_metric_identities', len(found), flush=True)
    return found, dict(checked)


def catalogue_references(inputs, ref, pin, overrides):
    import pyarrow.parquet as pq

    sealed = mounted(inputs, ref, SEAL, pin)
    seal = json.loads(sealed.read_bytes())
    artifact = seal['catalogue_source']
    if (seal['status'] != 'sealed' or seal['zenodo_record'] != RECORD or seal['version'] != 'v8'
            or (artifact['bytes'], artifact['md5']) != CATALOGUE_PIN or seal['license'] != 'CC-BY-4.0'):
        raise ValueError('Expected the author v8 detected-catalogue acquisition seal')
    fields = dict(seal['catalogue']['field_map'], **overrides)
    raw = mounted(inputs, ref, CATALOGUE, artifact['sha256'])
    file = pq.ParquetFile(raw)
    if not fields.get('raw_smiles') and not fields.get('raw_inchi'):
        raise ValueError('The verified catalogue needs an actual SMILES or InChI column for exact identity matching')
    use = [fields[k] for k in ('raw_smiles', 'raw_inchi', 'catalogue_library') if fields.get(k)]
    if not set(use) <= set(file.schema_arrow.names) or file.metadata.num_rows != seal['catalogue']['rows']:
        raise ValueError('Selected structure or collection columns do not match the verified catalogue schema')
    references = defaultdict(set)
    for row in file.read(columns=use).to_pylist():
        smiles = row.get(fields.get('raw_smiles')) or ''
        inchi = row.get(fields.get('raw_inchi')) or ''
        library = row.get(fields.get('catalogue_library')) or '<unrecorded>'
        if (not isinstance(smiles, str) or not isinstance(inchi, str)
                or not isinstance(library, (str, list)) or isinstance(library, list)
                and any(not isinstance(x, str) for x in library)):
            raise ValueError('Detected-catalogue projection requires actual string structures and collection identifiers')
        if smiles or inchi:
            references[(smiles, inchi)].update(library if isinstance(library, list) else (library,))
    if not references:
        raise ValueError('No structures in the sealed author catalogue')
    return ((smiles, inchi, library) for (smiles, inchi), library in references.items()), fields


def training_references(path):
    import pyarrow.parquet as pq

    structures = {}
    table = pq.ParquetFile(path)
    for batch in table.iter_batches(batch_size=64_000, columns=['normalized_smiles', 'ingest_lib']):
        smiles, sources = (batch.column(i).to_pylist() for i in range(2))
        for literal, source in zip(smiles, sources, strict=True):
            if literal:
                structures[literal] = structures.get(literal, False) or source == 'pluskal_ms2'
    print('Training catalogue', len(structures), 'unique structure strings from', table.metadata.num_rows, 'spectra', flush=True)
    return ((smiles, '', ('train', 'pluskal_ms2') if pluskal else ('train',)) for smiles, pluskal in structures.items())


def apex_references(inputs, libraries):
    import pyarrow.parquet as pq

    structures = defaultdict(set)
    a, b = (mounted(inputs, *pin) for pin in libraries)
    for row in pq.read_table(a, columns=['source_library', 'normalized_smiles']).to_pylist():
        smiles, provenance = row['normalized_smiles'], str(row['source_library']).lower()
        if smiles and 'nist' not in provenance:
            structures[smiles].add('A:msnlib' if 'msnlib' in provenance else 'A:other')
    cols = ['smiles', 'source', 'source_institution', 'authors', 'is_casmi_subset']
    for row in pq.read_table(b, columns=cols).to_pylist():
        source = ' '.join(str(row[c]).lower() for c in cols[1:4])
        if row['smiles'] and not row['is_casmi_subset'] and 'nist' not in source and 'enveda' not in source:
            structures[row['smiles']].add('B:msnlib' if 'msnlib' in source else 'B:other')
    return ((smiles, '', banks) for smiles, banks in structures.items())


def coverage_summary(rows):
    count = Counter(queries=len(rows))
    for row in rows:
        matched = row['detected_catalogue']
        prior = row['final_rank'] > 0
        count.update(final_hits=prior, detected_catalogue=matched, train_seen=row['train_seen'],
                     train_pluskal=row['train_pluskal'], apex_reference_identity=row['apex_reference_identity'],
                     catalogue_with_final_hit=matched and prior, catalogue_with_final_miss=matched and not prior,
                     catalogue_final_miss_outside_archive_branches=matched and not prior and row['archived_branch_hit'] is False,
                     catalogue_final_miss_outside_train=matched and not prior and not row['train_seen'],
                     catalogue_final_miss_outside_apex=matched and not prior and not row['apex_reference_identity'],
                     catalogue_final_miss_outside_train_and_apex=matched and not prior
                     and not row['train_seen'] and not row['apex_reference_identity'],
                     catalogue_final_miss_train_pluskal=matched and not prior and row['train_pluskal'])
    return dict(count)


def run(inputs, out, ref, pin, overrides, label_blob, controls, control_pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identity = identity_function()
    labels = read_labels(inputs, label_blob, controls, identity)
    targets = {key for queries in labels.values() for key in queries.values()}
    source, fields = catalogue_references(inputs, ref, pin, overrides)
    catalog, catalog_diag = exact_overlap(source, targets, identity, 'Author detected catalogue')
    train_rows = training_references(mounted(inputs, TRAIN, 'train.parquet', TRAIN_SHA))
    train, train_diag = exact_overlap(train_rows, targets, identity, 'Official train')
    apex, apex_diag = exact_overlap(apex_references(inputs, LIBRARIES), targets, identity, 'APEX reference metadata')
    rows, groups = [], {}
    for cohort, cases in labels.items():
        group = []
        for mid, key in sorted(cases.items()):
            stock_rank, final_rank, branch, comparator = controls[cohort][mid]
            group.append(dict(cohort=cohort, molecule_id=mid, stock_rank=stock_rank, final_rank=final_rank,
                              final_comparator=comparator, archived_branch_hit=branch, detected_catalogue=key in catalog,
                              catalogue_libraries=sorted(catalog.get(key, ())), train_seen=key in train,
                              train_pluskal='pluskal_ms2' in train.get(key, ()), apex_reference_identity=key in apex,
                              apex_reference_banks=sorted(apex.get(key, ()))))
        groups[cohort] = coverage_summary(group)
        rows.extend(group)
    table = out / ROWS
    table.write_text(json.dumps(rows, ensure_ascii=False, separators=(',', ':')) + '\n')
    report = dict(status='scored', cases=len(rows), catalogue_ref=ref, catalogue_seal_sha256=pin, catalogue_fields=fields,
                  groups=groups, diagnostics=dict(catalogue=catalog_diag, train=train_diag, apex=apex_diag),
                  train_sha256=TRAIN_SHA, apex_metadata_pins=LIBRARIES, control_pins=control_pins,
                  labels_pins={**{c: p for c, (_, p) in label_blob.items()},
                               **{c: p for c, (_, _, p) in REMOTE_LABELS.items()}},
                  rows_sha256=digest(table), private=True, competition_submission=False, model_runs=0,
                  scope='Exact metric identity reachability in an author detected-compound catalogue, official train and APEX metadata. '
                        'No native MS2 availability, same-ion support, spectral independence, rank improvement or leaderboard gain is measured.')
    (out / RESULT).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(groups, sort_keys=True), flush=True)


def pinned_csv(name, pin_key):
    path = REFS / name
    raw = path.with_suffix('.csv').read_bytes()
    expected = json.loads(path.with_suffix('.json').read_bytes())['result'][pin_key]
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Mismatched independently scored rank archive: {name}')
    return list(csv.DictReader(StringIO(raw.decode()))), expected


def control_ranks():
    controls, pins = defaultdict(dict), {}
    for cohort in ('np60', 'mb110', 'class1', 'e18057'):
        artifact = f'075-{cohort}-real-stage-replay-2026-11-28'
        rows, pins[artifact] = pinned_csv(artifact, 'per_query_sha256')
        rank_columns = ('main', 'prefusion', 'engine2', 'raw_pc', 'pc', 'pre_vt', 'pre_apex', 'c45', 'c48', 'c49',
                        'c52', 'c53', 'outer_v2', 'outer_custom', 'pre_mass', 'pre_rr8', 'pre_n1c', 'pre_npx', 'pre_uniq')
        for row in rows:
            cohort_rows = controls[cohort]
            mid, stock = row['molecule_id'], int(row['stock'])
            if mid in cohort_rows or not 0 <= stock <= 25:
                raise ValueError(f'Invalid original stage comparison at {cohort}/{mid}')
            observed = [int(row[name]) for name in rank_columns if name in row and row[name] not in ('', None)]
            branch = any(rank > 0 for rank in observed) if observed else None
            controls[cohort][mid] = (stock, stock, branch, 'stock_0.511')
    artifact = '075-npx-vt-c41-joint-2026-11-28'
    rows, pins[artifact] = pinned_csv(artifact, 'rows_sha256')
    for row in rows:
        cohort, mid = row['panel'], row['molecule_id']
        stock, _, branch, _ = controls[cohort][mid]
        if stock != int(row['stock']):
            raise ValueError(f'Prior candidate controls disagree: {cohort}/{mid}')
        controls[cohort][mid] = (stock, int(row['joint_unrestricted']), branch, 'v4_joint_unrestricted')
    artifact = '075-class1-v4-joint-replay-2026-11-29'
    rows, pins[artifact] = pinned_csv(artifact, 'rows_sha256')
    for row in rows:
        mid = row['molecule_id']
        stock, _, branch, _ = controls['class1'][mid]
        if stock != int(row['stock']):
            raise ValueError(f'Prior Class1 candidate controls disagree: {mid}')
        controls['class1'][mid] = (stock, int(row['v4']), branch, 'v4_production_replay')
    artifact = '075-cr1-e180121-paired-2026-11-29'
    rows, pins[artifact] = pinned_csv(artifact, 'rows_sha256')
    for row in rows:
        rank = int(row['stock'])
        controls['e180121'][row['molecule_id']] = (rank, rank, None, 'fixed_C41_not_full_pipeline')
    if {name: len(value) for name, value in controls.items()} != CASES or any(
            not 0 <= recorded[1] <= 25 or name in ('mb110', 'np60', 'class1') and 'v4' not in recorded[3]
            for name, cases in controls.items() for recorded in cases.values()):
        raise ValueError('The archived controls do not cover every intended rank and query')
    return dict(controls), pins


def build(out, ref, pin, overrides):
    if not re.fullmatch(r'jiyujia/enveda-075-msnlib-v8-(?:catalogue|native)/[1-9][0-9]*', ref):
        raise ValueError('Supply the exact version of the verified author catalogue acquisition')
    if not re.fullmatch(r'[a-f0-9]{64}', pin):
        raise ValueError('Supply the exact SHA-256 of the runtime catalogue output seal')
    frontier = HERE.parent
    sys.path.insert(0, str(frontier / 'source_rank_fusion'))
    from np60_c34_reserve_transfer import LABEL_SOURCE, label_bytes
    from real_trace_build import CFG, functions

    common = run_path(str(frontier / 'virtual_np/build.py'))
    labels = {}
    for name in ('np60', 'mb110', 'class1'):
        _, expected, path, _ = CFG[name]
        raw = label_bytes(LABEL_SOURCE) if name == 'np60' and not path.is_file() else path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f'Unexpected bytes for the frozen {name} score-only labels')
        labels[name] = (b64encode(zlib.compress(raw, level=9)).decode(), expected)
    controls, control_pins = control_ranks()
    header = ('from base64 import b64decode\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
              'from io import BytesIO\nimport json,os,subprocess,sys,zlib\nfrom pathlib import Path\n'
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n")
    constants = ('TRAIN', 'TRAIN_SHA', 'LIBRARIES', 'REMOTE_LABELS', 'CASES', 'RESULT', 'ROWS', 'CATALOGUE',
                 'CATALOGUE_PIN', 'RECORD', 'SEAL')
    blocks = [header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={globals()[k]!r}' for k in constants),
              functions(frontier / 'virtual_np/c39_request_cache.py', ['identity_function']),
              *(getsource(fn) for fn in (digest, mounted, read_labels, exact_overlap, catalogue_references,
                                        training_references, apex_references, coverage_summary, run)),
              f'run(inputs,out,{ref!r},{pin!r},{overrides!r},{labels!r},{controls!r},{control_pins!r})']
    program = '\n\n'.join(blocks)
    compile(program, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[TRAIN],
                    dataset_sources=[common['WHEEL'] + '/1', *(x[0] for x in LIBRARIES)],
                    kernel_sources=[ref, *(x[0] for x in REMOTE_LABELS.values())], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(dict(kernel=metadata['id'], runtime_sha256=sha256(program.encode()).hexdigest(),
                          cases=CASES, input_ref=ref, expected_seal=pin, outputs=[RESULT, ROWS])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ref', required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--smiles-column')
    parser.add_argument('--inchi-column')
    parser.add_argument('--library-column')
    options = parser.parse_args()
    overrides = {k: value for k, value in (('raw_smiles', options.smiles_column), ('raw_inchi', options.inchi_column),
                                           ('catalogue_library', options.library_column)) if value}
    build(options.out, options.ref, options.seal_sha256, overrides)
