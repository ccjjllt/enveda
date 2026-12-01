"""Package a two-stage CPU census of Met4DX author annotations and training exposure."""

import argparse
from base64 import b64decode, b64encode
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
from inspect import getsource
from io import BytesIO
import json
from pathlib import Path
import re
from runpy import run_path
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
import zlib


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
FETCH = 'enveda-075-met4dx-author-workbook'
AUDIT = 'enveda-075-met4dx-metadata-admission'
ARTICLE = 'https://doi.org/10.1038/s41467-023-37539-0'
WORKBOOK = '41467_2023_37539_MOESM11_ESM.xlsx'
URL = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC10066191.1/' + WORKBOOK
WORKBOOK_SIZE = 4_884_578
WORKBOOK_SHA = '802ebcb52e2cb02bb9292bd86b64687719eec52b68e74f9285aad55e90289152'
RECEIPT = 'met4dx_author_workbook.json'
RESULT = 'met4dx_metadata_admission.json'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
SHEETS = ('01_NIST_human_urine_pos', '02_NIST_human_urine_neg', '03_NIST_human_plasma_pos',
          '04_NIST_human_plasma_neg', '05_mouse_liver_pos', '06_mouse_liver_neg',
          '07_mouse_brain_pos', '08_mouse_brain_neg', '09_293T_cell_pos', '10_293T_cell_neg')
LEVELS = {
    1: 'Biological feature matched to an in-house measured chemical standard using MS1, CCS, measured RT and measured MS2.',
    2: 'Biological feature matched to a public experimental MS2 library with predicted RT.',
}
KEY = re.compile(r'[A-Z]{14}-[A-Z]{10}-[A-Z]\Z')
PANELS = {'np60': 60, 'mb110': 110, 'class1': 48}


def fetch(out):
    started = monotonic()
    request = Request(URL, headers={'User-Agent': 'Met4DX supplemental metadata census'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                if response.geturl() != URL or response.status != 200:
                    raise ValueError('Unexpected PMC mirror response')
                data = bytearray()
                while chunk := response.read(131072):
                    data.extend(chunk)
                    if len(data) > WORKBOOK_SIZE or monotonic() - started > 210:
                        raise ValueError('Public workbook exceeded the transfer budget')
            if (len(data), sha256(data).hexdigest()) == (WORKBOOK_SIZE, WORKBOOK_SHA):
                break
        except (URLError, OSError):
            pass
        if attempt < 2:
            sleep(2 ** attempt)
    else:
        raise ValueError('Could not verify the original PMC Supplementary Data 8 workbook')
    (out / WORKBOOK).write_bytes(data)
    report = dict(status='verified_author_workbook', source=URL, article=ARTICLE, file=WORKBOOK,
                  bytes=WORKBOOK_SIZE, sha256=WORKBOOK_SHA, raw_spectra_downloaded=False,
                  competition_inputs_read=False, competition_submission=False)
    (out / RECEIPT).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


def read_annotations(path, identity):
    from openpyxl import load_workbook
    from rdkit import Chem

    workbook = load_workbook(path, read_only=True, data_only=True)
    if tuple(workbook.sheetnames) != ('Column names of ID table', *SHEETS):
        raise ValueError('Unexpected author annotation sheets')
    observations, parsed = [], {}
    columns = ('confidence_level', 'inchikey', 'smiles', 'inchi', 'adducts', 'name', 'mz', 'rt', 'ccs')
    for name in SHEETS:
        rows = workbook[name].values
        header = next(rows)
        indices = [header.index(column) for column in columns]
        for row in rows:
            level, key, smiles, inchi, adduct, feature, mz, rt, ccs = (row[i] for i in indices)
            grouped = isinstance(level, str) and ';' in level
            if grouped:
                levels = level.split(';')
                if len(set(levels)) != 1 or levels[0] not in ('1', '2', '3'):
                    raise ValueError(f'Unsupported grouped confidence levels in {name}')
                level = int(levels[0])
            if level not in (1, 2, 3):
                raise ValueError(f'Unexpected confidence level in {name}')
            raw = key[:14] if not grouped and isinstance(key, str) and KEY.fullmatch(key) else None
            metric = None
            if not grouped and level in LEVELS:
                token = (smiles, inchi)
                if token not in parsed:
                    value = identity(smiles or '')
                    if value is None and isinstance(inchi, str) and inchi.startswith('InChI='):
                        mol = Chem.MolFromInchi(inchi)
                        value = identity(Chem.MolToSmiles(mol)) if mol else None
                    parsed[token] = value
                metric = parsed[token]
            has_feature_link = (isinstance(feature, str) and bool(feature.strip()) and
                                isinstance(adduct, str) and bool(adduct.strip()) and
                                all(isinstance(x, (int, float)) and x > 0 for x in (mz, rt, ccs)))
            observations.append((name, int(level), raw, metric, has_feature_link, adduct, grouped))
    workbook.close()
    return observations


def train_exposure(path, raw_targets, metric_targets, identity):
    import pyarrow.parquet as pq
    from rdkit import Chem

    raw_hits, metric_hits, compatible_unresolved = set(), set(), set()
    train, training_smiles, counts = pq.ParquetFile(path), set(), Counter()
    for block in train.iter_batches(columns=['inchikey14', 'normalized_smiles'], batch_size=65536):
        for raw, smiles in zip(*(column.to_pylist() for column in block.columns), strict=True):
            counts['rows'] += 1
            if raw and raw.upper() in raw_targets:
                raw_hits.add(raw.upper())
            if smiles:
                training_smiles.add(smiles)
            else:
                counts['missing_smiles_rows'] += 1
    if counts['rows'] != train.metadata.num_rows or counts['rows'] != 2539608:
        raise ValueError('Official train metadata row count differs')

    targets_by_formula = {record[1] for record in metric_targets}
    counts['distinct_smiles'] = len(training_smiles)
    for smiles in training_smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            counts['unparseable_smiles'] += 1
            continue
        formula = heavy_atoms(mol)
        if formula not in targets_by_formula:
            continue
        counts['composition_compatible_smiles'] += 1
        raw = Chem.MolToInchiKey(mol)[:14]
        if raw in raw_targets:
            raw_hits.add(raw)
        candidate = identity(smiles)
        if candidate is None:
            compatible_unresolved.add(formula)
        elif candidate in metric_targets:
            metric_hits.add(candidate)
    return raw_hits, metric_hits, compatible_unresolved, dict(counts)


def scored_panels(payloads, identity):
    import pyarrow.parquet as pq

    output = {}
    for name, (payload, expected, final_ranks) in payloads.items():
        data = zlib.decompress(b64decode(payload, validate=True))
        if sha256(data).hexdigest() != expected:
            raise ValueError('Held-out score-only labels differ')
        rows = pq.read_table(BytesIO(data), columns=['molecule_id', 'truth_smiles']).to_pylist()
        keys = {row['molecule_id']: identity(row['truth_smiles']) for row in rows}
        if keys.keys() != final_ranks.keys() or len(keys) != PANELS[name] or None in keys.values():
            raise ValueError('Held-out labels and prior scored ranks disagree')
        output[name] = [(key, final_ranks[q]) for q, key in keys.items()]
    return output


def summarize(obs, raw_hits, metric_hits, unresolved, panels):
    def counts(rows):
        raw = {row[2] for row in rows if row[2]}
        metric = {row[3] for row in rows if row[3]}
        unseen = [row for row in rows if row[2] and row[3] and row[2] not in raw_hits and
                  row[3] not in metric_hits and row[3][1] not in unresolved]
        unseen_metric = {row[3] for row in unseen}
        return dict(records=len(rows), grouped_candidate_records=sum(row[6] for row in rows),
                    raw_records=sum(row[2] is not None for row in rows),
                    metric_records=sum(row[3] is not None for row in rows),
                    raw_unique=len(raw), metric_unique=len(metric), raw_seen=len(raw & raw_hits),
                    metric_seen=len(metric & metric_hits), no_observed_both_records=len(unseen),
                    no_observed_both_metric_unique=len(unseen_metric),
                    no_observed_both_feature_metadata_records=sum(row[4] for row in unseen),
                    no_observed_both_adduct_counts=dict(Counter(row[5] for row in unseen if row[5])),
                    scored_panel_identity_reach={name: dict(queries=len(cases),
                                                           author_identity=sum(key in metric for key, _ in cases),
                                                           prior_miss=sum(key in metric and rank == 0 for key, rank in cases),
                                                           unseen_prior_miss=sum(key in unseen_metric and rank == 0 for key, rank in cases))
                                                 for name, cases in panels.items()})

    groups = {'all': obs, **{sheet: [row for row in obs if row[0] == sheet] for sheet in SHEETS}}
    return {name: {str(level): counts([row for row in rows if row[1] == level]) if level in LEVELS
                   else {'records': sum(row[1] == level for row in rows),
                         'grouped_candidate_records': sum(row[1] == level and row[6] for row in rows)}
                   for level in (1, 2, 3)}
            for name, rows in groups.items()}


def run(inputs, out, fetch_ref, panel_payloads):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    workbook = mounted(inputs, fetch_ref, WORKBOOK, WORKBOOK_SHA)
    receipt = json.loads(workbook.with_name(RECEIPT).read_bytes())
    if (receipt['status'], receipt['source'], receipt['sha256'], receipt['bytes']) != (
            'verified_author_workbook', URL, WORKBOOK_SHA, WORKBOOK_SIZE):
        raise ValueError('Unexpected author workbook receipt')
    identity = identity_function()
    obs = read_annotations(workbook, identity)
    raw = {row[2] for row in obs if row[1] in LEVELS and row[2]}
    metric = {row[3] for row in obs if row[1] in LEVELS and row[3]}
    raw_hits, metric_hits, unresolved, counts = train_exposure(verified_train(inputs), raw, metric, identity)
    report = dict(status='metadata_census', article=ARTICLE, source=URL, workbook_sha256=WORKBOOK_SHA,
                  source_ref=fetch_ref, author_levels=LEVELS, train_sha256=TRAIN_SHA, train_metadata=counts,
                  rdkit=rdBase.rdkitVersion, author_total_records=len(obs), train_query_or_test_read=False,
                  measurement_asset_downloaded=False, competition_submission=False,
                  panel_label_sha256={name: payload[1] for name, payload in panel_payloads.items()},
                  groups=summarize(obs, raw_hits, metric_hits, unresolved, scored_panels(panel_payloads, identity)),
                  scope=('Author-annotated biological features and official train structure metadata. '
                         'Level 1 counts are feature annotations and do not include the raw standard acquisitions. '
                         'Same-level grouped candidate rows count once in their level and are excluded from exact identity reach. '
                         'Unseen counts require no observed raw or metric identity match. Missing train structures, '
                         'scaffold overlap, measured peak extraction and ranking transfer were not verified.'))
    print(json.dumps(dict(sha256=emit(out / RESULT, report), author_total_records=len(obs),
                          groups=report['groups']['all'])), flush=True)


def build(out, phase, version):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    fusion = HERE.parent / 'source_rank_fusion'
    functions = run_path(str(fusion / 'real_trace_build.py'))['functions']
    fetch_ref = f'{OWNER}/{FETCH}/{version}'
    constants = ('ARTICLE', 'WORKBOOK', 'URL', 'WORKBOOK_SIZE', 'WORKBOOK_SHA', 'RECEIPT')
    header = ('from collections import Counter\nfrom functools import lru_cache\n'
              'from hashlib import file_digest, sha256\nimport json, re, subprocess, sys\n'
              'from pathlib import Path\nout = Path("/kaggle/working")\n')
    if phase == 'fetch':
        slug, competitions, kernels, datasets = FETCH, [], [], []
        blocks = (header, 'from time import monotonic, sleep\nfrom urllib.error import URLError\n'
                  'from urllib.request import Request, urlopen', getsource(fetch), 'fetch(out)')
    else:
        slug, competitions, kernels, datasets = AUDIT, [COMPETITION], [fetch_ref], [common['WHEEL'] + '/1']
        constants += ('TRAIN_SHA', 'RESULT', 'SHEETS', 'LEVELS', 'PANELS')
        sys.path[:0] = [str(fusion), str(HERE.parent / 'library_support')]
        from msnlib_v8_query_coverage import control_ranks, digest, mounted
        from np60_c34_reserve_transfer import LABEL_SOURCE, label_bytes
        from real_trace_build import CFG
        from mfam_timstof_holdout_eligibility import verified_train
        from multims2_reference_probe import emit

        controls, _ = control_ranks()
        payloads = {}
        for name in PANELS:
            _, expected, path, _ = CFG[name]
            data = label_bytes(LABEL_SOURCE) if name == 'np60' and not path.is_file() else path.read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f'Unexpected sealed labels at {name}')
            ranks = {q: info[1] for q, info in controls[name].items()}
            payloads[name] = (b64encode(zlib.compress(data, level=9)).decode(), expected, ranks)
        blocks = (header, 'from base64 import b64decode\nfrom io import BytesIO\nimport zlib\n'
                  'KEY = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]\\Z")\ninputs = Path("/kaggle/input")',
                  common['METRIC_BOOTSTRAP'], getsource(digest), getsource(mounted), getsource(verified_train),
                  getsource(emit), functions(fusion / 'casmi2022_holdout_exposure.py', ('heavy_atoms',)),
                  functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                  *(getsource(fn) for fn in (read_annotations, train_exposure, scored_panels, summarize, run)),
                  f'run(inputs, out, {fetch_ref!r}, {payloads!r})')
    program = '\n\n'.join(('\n'.join(f'{key} = {globals()[key]!r}' for key in constants), *blocks)) + '\n'
    compile(program, 'run.py', 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=phase == 'fetch', competition_sources=competitions,
                    kernel_sources=kernels, dataset_sources=datasets, docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=f'{OWNER}/{slug}', runtime_sha256=sha256(program.encode()).hexdigest(), output=(
        [WORKBOOK, RECEIPT] if phase == 'fetch' else [RESULT]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=('fetch', 'audit'), required=True)
    parser.add_argument('--workbook-version', type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.phase, args.workbook_version), indent=2))
