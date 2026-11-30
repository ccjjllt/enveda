"""Audit the traceable Popov marine reference subset without transferring target spectra."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys

import msnlib_v8_query_coverage as held


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-popov-mtbls7506'
REF = f'jiyujia/{SLUG}-metadata/1'
RECORD = 'https://zenodo.org/records/23745627'
FILE = 'spectraverse-1.0.3.csv.gz'
FILE_MD5 = '6b0b20e5b358b6900f369da82e84b08c'
FILE_LIMIT = 30_000_000
PAPER = 'https://doi.org/10.3390/metabo13070783'
ORIGINS = ('MTBLS7506', '10.3390/metabo13070783', '10.3390/metabo13070783/s1')
LICENSE = 'CC-BY-4.0'
PROJECTION = 'popov_mtbls7506_spectraverse_metadata.json'
SEAL = 'popov_mtbls7506_metadata_seal.json'
RESULT = 'popov_mtbls7506_coverage.json'
ROWS = 'popov_mtbls7506_coverage_rows.json'
FIELDS = ('TITLE', 'SOURCE', 'SMILES', 'INCHI', 'INCHIKEY', 'FORMULA', 'PRECURSOR_MZ', 'ADDUCT',
          'CHARGE', 'IONMODE', 'INSTRUMENT_TYPE', 'NUM_PEAKS', 'MS_LEVEL')


def study_source(value):
    source = re.sub(r'[^a-z0-9]+', ' ', value.casefold()).strip()
    compact = source.replace(' ', '')
    return (any(origin in compact for origin in ('mtbls7506', 'metabo13070783', 'seacucumber'))
            or re.fullmatch(r'popov(?: et al)?(?: 2023)?', source) is not None)


def acquire(out):
    import csv
    import gzip
    from hashlib import md5, sha256
    from io import BytesIO, TextIOWrapper
    from urllib.request import Request, urlopen

    url = f'{RECORD}/files/{FILE}?download=1'
    request = Request(url, headers={'User-Agent': 'Enveda CASMI public reference provenance audit'})
    with urlopen(request, timeout=120) as response:
        raw = response.read(FILE_LIMIT + 1)
    if len(raw) > FILE_LIMIT or md5(raw).hexdigest() != FILE_MD5:
        raise ValueError('The published compressed metadata differs from Zenodo v1.0.3')
    source_histogram, selected = Counter(), []
    with gzip.GzipFile(fileobj=BytesIO(raw)) as stream:
        with TextIOWrapper(stream, encoding='utf-8-sig', newline='') as chars:
            table = csv.DictReader(chars)
            if table.fieldnames is None or len(table.fieldnames) != len(set(table.fieldnames)):
                raise ValueError('The frozen author metadata header is missing or duplicated')
            columns = {name.strip().upper(): name for name in table.fieldnames}
            if not set(FIELDS) <= columns.keys():
                raise ValueError(f'Missing published columns: {sorted(set(FIELDS) - columns.keys())}')
            for row in table:
                if None in row or any(row[name] is None for name in table.fieldnames):
                    raise ValueError('Invalid record in the author metadata CSV')
                provenance = row[columns['SOURCE']].strip()
                source_histogram[provenance] += 1
                if study_source(provenance):
                    selected.append({field: row[columns[field]].strip() for field in FIELDS})
    if len({row['TITLE'] for row in selected}) != len(selected) or any(not row['TITLE'] for row in selected):
        raise ValueError('A projected source spectrum has a duplicate or missing title')
    projected = (json.dumps(selected, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    (out / PROJECTION).write_bytes(projected)
    report = dict(status='sealed', role='author_metadata_only', record=RECORD, file=FILE, url=url,
                  license=LICENSE, publisher_md5=FILE_MD5, compressed_bytes=len(raw),
                  compressed_sha256=sha256(raw).hexdigest(), paper=PAPER, direct_origins=ORIGINS,
                  total_metadata_rows=sum(source_histogram.values()), rows_by_source=dict(source_histogram),
                  selected_by_source=dict(Counter(row['SOURCE'] for row in selected)),
                  selected_rows=len(selected), projected_sha256=sha256(projected).hexdigest(),
                  targets_read=False, competition_submission=False, peak_data_downloaded=False)
    (out / SEAL).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(total_rows=report['total_metadata_rows'], selected=report['selected_by_source']),
                     ensure_ascii=False), flush=True)


def eligible_copies(rows, identity):
    from math import isfinite
    from rdkit import Chem

    records, diagnostics = defaultdict(list), Counter()
    for row in rows:
        if not study_source(row['SOURCE']):
            raise ValueError('Unpinned source leaked into the published reference projection')
        diagnostics['published_rows'] += 1
        try:
            mz, count, level = float(row['PRECURSOR_MZ']), float(row['NUM_PEAKS']), float(row['MS_LEVEL'])
        except (TypeError, ValueError):
            diagnostics['spectrum_metadata_missing'] += 1
            continue
        if not (isfinite(mz) and mz > 0 and isfinite(count) and count >= 1 and level == 2):
            diagnostics['spectrum_metadata_invalid'] += 1
            continue
        key = identity(row['SMILES']) if row['SMILES'] else None
        if key is None and row['INCHI']:
            mol = Chem.MolFromInchi(row['INCHI'])
            key = identity(Chem.MolToSmiles(mol)) if mol is not None else None
        if key is None:
            diagnostics['missing_metric_identity'] += 1
            continue
        records[key].append(dict(title=row['TITLE'], source=row['SOURCE'],
                                 precursor_mz=mz, adduct=row['ADDUCT'], ionmode=row['IONMODE']))
    return records, dict(diagnostics)


def score(inputs, out, pin, label_blob, controls, control_pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    source_path = mounted(inputs, REF, SEAL, pin)
    seal = json.loads(source_path.read_bytes())
    if (seal['status'] != 'sealed' or seal['role'] != 'author_metadata_only' or seal['record'] != RECORD
            or seal['file'] != FILE or seal['publisher_md5'] != FILE_MD5 or seal['license'] != LICENSE
            or seal['paper'] != PAPER or tuple(seal['direct_origins']) != ORIGINS or seal['targets_read']
            or seal['competition_submission'] or seal['peak_data_downloaded']):
        raise ValueError('The exact Popov reference metadata acquisition differs from the declared source')
    path = mounted(inputs, REF, PROJECTION, seal['projected_sha256'])
    reference = json.loads(path.read_bytes())
    if len(reference) != seal['selected_rows'] or len({row['TITLE'] for row in reference}) != len(reference):
        raise ValueError('Invalid projection inventory')
    identity = identity_function()
    records, diagnostics = eligible_copies(reference, identity)
    provenance = dict(source_ref=REF, source_pin=pin, projected_metadata_sha256=seal['projected_sha256'],
                      selected_by_source=seal['selected_by_source'])
    grade_reference(inputs, out, records, diagnostics, provenance, label_blob, controls, control_pins, identity)


def grade_reference(inputs, out, records, diagnostics, provenance, label_blob, controls, control_pins, identity):
    labels = read_labels(inputs, label_blob, controls, identity)
    prior = set(records) | {key for candidates in labels.values() for key in candidates.values()}
    train, train_diag = exact_overlap(training_references(mounted(inputs, TRAIN, 'train.parquet', TRAIN_SHA)),
                                     prior, identity, 'Official train')
    apex, apex_diag = exact_overlap(apex_references(inputs, LIBRARIES), prior, identity, 'APEX metadata')
    rows, groups = [], {}
    for panel, candidates in labels.items():
        panel_rows = []
        for mid, key in sorted(candidates.items()):
            stock, final, branch, comparator = controls[panel][mid]
            record = records.get(key, [])
            panel_rows.append(dict(cohort=panel, molecule_id=mid, stock_rank=stock, final_rank=final,
                                   final_comparator=comparator, archived_branch_hit=branch,
                                   detected_catalogue=bool(record), source_spectra=record, train_seen=key in train,
                                   train_pluskal='pluskal_ms2' in train.get(key, ()),
                                   apex_reference_identity=key in apex, apex_reference_banks=sorted(apex.get(key, ()))))
        groups[panel] = coverage_summary(panel_rows)
        rows.extend(panel_rows)
    table = out / ROWS
    table.write_text(json.dumps(rows, ensure_ascii=False, separators=(',', ':')) + '\n')
    output = dict(status='scored', cases=len(rows), **provenance,
                  observed_reference_identities=len(records), reference_identities_outside_train=len(records.keys() - train.keys()),
                  reference_identities_outside_apex=len(records.keys() - apex.keys()), groups=groups,
                  diagnostics=dict(metadata=diagnostics, train=train_diag, apex=apex_diag),
                  rows_sha256=digest(table), train_sha256=TRAIN_SHA, controls=control_pins,
                  private=True, competition_submission=False, model_runs=0,
                  scope='Metadata-supported exact metric identity coverage on fixed rosters. Peak-level independence and retrieval rank require separate validation.')
    (out / RESULT).write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(groups, sort_keys=True), flush=True)


def score_context(common):
    from base64 import b64encode
    import zlib

    frontier = HERE.parent
    sys.path[:0] = [str(frontier / 'source_rank_fusion')]
    from np60_c34_reserve_transfer import LABEL_SOURCE, label_bytes
    from real_trace_build import CFG, functions

    labels = {}
    for name in ('np60', 'mb110', 'class1'):
        _, expected, path, _ = CFG[name]
        raw = label_bytes(LABEL_SOURCE) if name == 'np60' and not path.is_file() else path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f'Unexpected frozen {name} score labels')
        labels[name] = (b64encode(zlib.compress(raw, level=9)).decode(), expected)
    controls, control_pins = held.control_ranks()
    declarations = '\n'.join(f'{k}={getattr(held, k)!r}' for k in ('CASES', 'TRAIN', 'TRAIN_SHA', 'LIBRARIES', 'REMOTE_LABELS'))
    imports = ('from base64 import b64decode\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
               'from io import BytesIO\nimport os,subprocess,sys,zlib\n')
    scope = tuple(getsource(f) for f in (held.digest, held.mounted, held.read_labels, held.exact_overlap,
                                       held.training_references, held.apex_references, held.coverage_summary,
                                       grade_reference))
    prelude = (imports, common['METRIC_BOOTSTRAP'], declarations,
               functions(frontier / 'virtual_np/c39_request_cache.py', ['identity_function']), *scope)
    sources = dict(competition_sources=[held.TRAIN],
                   dataset_sources=[common['WHEEL'] + '/1', *(x[0] for x in held.LIBRARIES)],
                   kernel_sources=[x[0] for x in held.REMOTE_LABELS.values()])
    return prelude, (labels, controls, control_pins), sources


def build(out, stage, pin):
    constants = ('REF', 'RECORD', 'FILE', 'FILE_MD5', 'FILE_LIMIT', 'PAPER', 'ORIGINS', 'LICENSE',
                 'PROJECTION', 'SEAL', 'RESULT', 'ROWS', 'FIELDS')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    header = ("from collections import Counter, defaultdict\nimport json,re\nfrom pathlib import Path\n"
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n")
    declaration = '\n'.join(f'{name}={globals()[name]!r}' for name in constants)
    common_meta = dict(is_private=True, enable_gpu=False, code_file='run.py', language='python',
                       kernel_type='script', docker_image=common['IMAGE'])
    if stage == 'acquire':
        if pin:
            raise ValueError('Acquisition only reads the published metadata')
        program = '\n\n'.join((header, declaration, getsource(study_source), getsource(acquire), 'acquire(out)'))
        meta = dict(id=REF.rsplit('/', 1)[0], title=SLUG + '-metadata', enable_internet=True,
                    competition_sources=[], dataset_sources=[], kernel_sources=[], **common_meta)
        outputs = [SEAL, PROJECTION]
    else:
        if not re.fullmatch(r'[a-f0-9]{64}', pin or ''):
            raise ValueError('Supply the exact acquisition seal SHA256 for detached scoring')
        prelude, arguments, sources = score_context(common)
        sources['kernel_sources'].insert(0, REF)
        call = ', '.join(repr(arg) for arg in (pin, *arguments))
        program = '\n\n'.join((header, declaration, *prelude, getsource(study_source),
                               getsource(eligible_copies), getsource(score), f'score(inputs, out, {call})'))
        meta = dict(id=f'jiyujia/{SLUG}-coverage', title=SLUG + '-coverage', enable_internet=False,
                    **sources, **common_meta)
        outputs = [RESULT, ROWS]
    compile(program, meta['id'], 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    metadata = json.dumps(meta, indent=2) + '\n'
    (out / 'kernel-metadata.json').write_text(metadata)
    print(json.dumps(dict(ref=meta['id'] + '/1', outputs=outputs, runtime_sha256=sha256(program.encode()).hexdigest(),
                          metadata_sha256=sha256(metadata.encode()).hexdigest())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('acquire', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pin')
    build(**vars(parser.parse_args()))
