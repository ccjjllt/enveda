"""Build a private CPU audit for official identity exclusion on the RIKEN roster."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import zlib

import pc_guard_blind_roster as selection
from real_trace_build import CFG, functions
from source_head_loso_build import E180_LABELS


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-pc-guard-identity-audit'
OWNER = 'jiyujia'
OLD_STAGE = {
    'riken_pc_guard_queries.parquet': '54ead900ec14ba7fb6836dd9d693c14ad047e73cb5c9500bd5e19ccbed87f87f',
    'riken_pc_guard_roster.json': '8de577f439e7b154b1a6302bb48b07b937e8801029045b96c185acc1e601caaf',
    'sample_submission.csv': '59519b48e8c68ee1bacfb7b8dba721f947efe0352d8cc4eb0762056a132781ea',
}


def audited_roster(out, tmp, query_pin, expected, references, labels, old_stage):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import rdBase
    from collections import Counter
    from pc_guard_blind_roster import (
        DEVELOPMENT, DEVELOPMENT_SHA, LIBRARY_SHA, QUERY_REF, QUERY_SHA, SALT, STRATA,
        THRESHOLD, excluded_scaffolds, read_pinned, select,
    )
    from riken_cohort import OFFICIAL_RIKEN_IDENTITIES

    grouped, _, scaffolds, _ = roster(expected)
    seal_path = checked(mounted(QUERY_SEAL, QUERY_REF.split('/')[1]), query_pin)
    seal = json.loads(seal_path.read_bytes())
    if seal['query_sha256'] != QUERY_SHA or seal['cases'] != COHORT_SIZE or seal['spectra'] != SCAN_COUNT:
        raise ValueError('Different frozen RIKEN query seal')
    original = pq.read_table(checked(seal_path.with_name(QUERY_FILE), QUERY_SHA))
    rows = original.to_pylist()
    if rows != list(query_rows(grouped)) or set(OFFICIAL_RIKEN_IDENTITIES) != set(grouped):
        raise ValueError('The reconstructed official identities do not cover the frozen spectra')
    if len(set(OFFICIAL_RIKEN_IDENTITIES.values())) != COHORT_SIZE:
        raise ValueError('The prior RIKEN roster repeats an official identity')

    archived = {name: read_pinned(tmp / name, pin) for name, pin in old_stage.items()}
    old = json.loads(archived['riken_pc_guard_roster.json'])
    eligible_rows = [row for row in rows if row['adduct'] == '[M+H]+' and row['ionization_mode'] == 'positive']
    protonated = {row['molecule_id'] for row in eligible_rows}
    original_selection, original_available = select(references, set(grouped), protonated)
    old_rows = [row for row in eligible_rows if row['molecule_id'] in original_selection]
    for mid, data in original_selection.items():
        if sha256(scaffolds[mid].encode()).hexdigest() != data['scaffold_sha256']:
            raise ValueError('Reconstructed RIKEN scaffold differs from the frozen roster')
    if (old['source'] != QUERY_REF or old['source_sha256'] != QUERY_SHA
            or old['development_sha256'] != DEVELOPMENT_SHA or old['library_profile_sha256'] != LIBRARY_SHA
            or old['salt'] != SALT or old['strata'] != STRATA or old['threshold'] != THRESHOLD
            or old['roster'] != original_selection or old['available'] != original_available
            or old['query_sha256'] != old_stage['riken_pc_guard_queries.parquet']
            or old['placeholder_sha256'] != old_stage['sample_submission.csv']
            or pq.read_table(BytesIO(archived['riken_pc_guard_queries.parquet'])).to_pylist() != old_rows):
        raise ValueError('The original blind release does not reproduce before identity exclusion')

    development_rows = list(csv.DictReader(StringIO(read_pinned(references / DEVELOPMENT, DEVELOPMENT_SHA).decode())))
    identify = identity_function()
    metric_by_id = {mid: identity_token(key) for mid, key in OFFICIAL_RIKEN_IDENTITIES.items()}
    excluded_by_cohort = {}
    all_development = set()
    development_counts = {}
    for name, (path, pin) in labels.items():
        answers = read_labels(path, pin, name, identify)
        if set(answers) != {row['molecule_id'] for row in development_rows if row['panel'] == name}:
            raise ValueError('Development label and evaluated molecule rosters differ')
        identities = {answer['truth'] for answer in answers.values()}
        all_development.update(identities)
        development_counts[name] = len(answers)
        excluded_by_cohort[name] = {mid for mid, key in metric_by_id.items() if key in identities}
    excluded = set().union(*excluded_by_cohort.values())
    selected, available = select(references, set(grouped), protonated, excluded)
    filtered = [row for row in eligible_rows if row['molecule_id'] in selected]
    per_query = Counter(row['molecule_id'] for row in filtered)
    cores = {sha256(scaffolds[mid].encode()).hexdigest() for mid in selected}
    if (len(selected) != 80 or len(cores) != 80 or cores & excluded_scaffolds(references)
            or any(sha256(scaffolds[mid].encode()).hexdigest() != row['scaffold_sha256'] for mid, row in selected.items())
            or Counter(row['surrogate_reference_stratum'] for row in selected.values()) != STRATA
            or any(metric_by_id[mid] in all_development for mid in selected)
            or per_query.keys() != selected.keys() or max(per_query.values()) > 3):
        raise ValueError('The audited blind panel violates a held-out constraint')

    if selected == original_selection:
        for name, raw in archived.items():
            (out / name).write_bytes(raw)
    else:
        blind = out / 'riken_pc_guard_queries.parquet'
        pq.write_table(pa.Table.from_pylist(filtered, schema=original.schema), blind)
        sample = out / 'sample_submission.csv'
        with sample.open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('molecule_id', 'smiles'))
            writer.writerows((mid, 'CCO') for mid in sorted(selected))
        updated = {**old, 'cases': len(selected), 'scans': len(filtered), 'available': available,
                   'roster': selected, 'query_sha256': digest(blind), 'placeholder_sha256': digest(sample)}
        (out / 'riken_pc_guard_roster.json').write_text(json.dumps(updated, indent=2, sort_keys=True) + '\n')
    write_json(out / 'pc_guard_identity_audit.json', dict(
        status='AUDITED', metric='canonical tautomer stereo-free InChIKey connectivity + sorted heavy atoms',
        rdkit=rdBase.rdkitVersion, source=QUERY_REF, source_sha256=QUERY_SHA, source_query_seal_sha256=query_pin,
        development=development_counts, development_unique_official_identities=len(all_development),
        development_label_sha256={name: pair[1] for name, pair in labels.items()},
        riken_pool_official_id_overlap_by_panel={name: len(ids) for name, ids in excluded_by_cohort.items()},
        riken_pool_official_id_overlaps=len(excluded),
        frozen_initial_80_official_id_overlaps=len(excluded & set(original_selection)),
        audited_80_official_id_overlaps=0, audited_generic_scaffold_overlaps=0,
        replaced_queries=len(set(original_selection)-set(selected)), cases=len(selected), scans=len(filtered),
        strata=STRATA, release_bytes_unchanged=(selected == original_selection),
        output_sha256={name: digest(out / name) for name in old_stage},
        scope='Cross-acquisition RIKEN FT holdout from official training data. No ranking/model requests or hidden-score estimate.'))


def packed_label(archived, pin):
    pairs = (node.elts for node in ast.walk(ast.parse(archived.read_text()))
             if isinstance(node, ast.Tuple) and len(node.elts) == 2)
    candidates = [a.value for a, b in pairs if isinstance(a, ast.Constant) and isinstance(a.value, str)
                  and isinstance(b, ast.Constant) and b.value == pin]
    packed, = set(candidates)
    raw = zlib.decompress(base64.b64decode(packed))
    if sha256(raw).hexdigest() != pin:
        raise ValueError('The prior archived label input differs')
    return raw


def build(out, blind_dir, np60_archive):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    fp = run_path(str(HERE.parent / 'library_support/riken_fp_uniq.py'))
    historical = json.loads((REFERENCES / selection.LIBRARY).read_bytes())
    query_run = json.loads((REFERENCES / '075-riken-fp-uniq-2026-11-28.json').read_bytes())
    if query_run['freeze'] != selection.QUERY_REF or query_run['query_seal']['query_sha256'] != selection.QUERY_SHA:
        raise ValueError('Unexpected independently frozen RIKEN source')
    expected = dict(family=historical['result']['query_instrument'], availability=historical['result']['availability'])
    query_pin = query_run['query_seal_sha256']
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function'])
    grader = functions(HERE / 'source_head_loso.py', ['identity_token', 'read_labels'])
    helper = functions(HERE / 'npx_head_protection.py', ['payload'])
    with TemporaryDirectory(prefix='pc-guard-source-staging-') as temp:
        staged = Path(temp) / 'roster'
        runtime_sha = fp['build'](staged, 'freeze')
        if runtime_sha != query_run['freeze_runtime_sha256']:
            raise ValueError('The current RIKEN selection code no longer reproduces the accepted freezer')
        prior = staged / 'run.py'
        for node in ast.walk(ast.parse(prior.read_text())):
            if isinstance(node, ast.Dict) and any(getattr(k, 'value', None) == 'riken_cohort.py' for k in node.keys):
                cohort_source = packed_label(prior, ast.literal_eval(node)['riken_cohort.py'][1]).decode()
                break
        else:
            raise ValueError('Missing original RIKEN reconstruction helper')
    anchor = 'answers[qid]=desc[:2];scaffolds[qid]=scaffold(row[\'normalized_smiles\'])'
    if cohort_source.count(anchor) != 1:
        raise ValueError('Unexpected scoring identity in the frozen RIKEN source')
    cohort_source = 'from metric_identity import identity_function\n' + cohort_source.replace(anchor, anchor + '''
            key = OFFICIAL_METRIC_IDENTITY(row['normalized_smiles'])
            if key is None or key[0]+'|'+','.join(f'{a}{n}' for a,n in key[1]) != desc[0]:
                raise ValueError('Frozen RIKEN identity differs from the official normalization')
            if OFFICIAL_RIKEN_IDENTITIES.setdefault(qid, key) != key:
                raise ValueError('RIKEN scans disagree on the official identity')''') + '''
OFFICIAL_METRIC_IDENTITY = identity_function()
OFFICIAL_RIKEN_IDENTITIES = {}
'''
    source = {'riken_cohort.py': cohort_source.encode(), 'pc_guard_blind_roster.py': Path(selection.__file__).read_bytes(),
              'metric_identity.py': ('from collections import Counter\nfrom functools import lru_cache\n\n'+identity).encode()}
    for name, pin in OLD_STAGE.items():
        source[name] = selection.read_pinned(blind_dir / name, pin)
    for name, pin in ((selection.DEVELOPMENT, selection.DEVELOPMENT_SHA), (selection.LIBRARY, selection.LIBRARY_SHA)):
        source[name] = selection.read_pinned(REFERENCES / name, pin)
    source['np60_labels.parquet'] = packed_label(np60_archive, CFG['np60'][1])
    source['mb110_labels.parquet'] = selection.read_pinned(CFG['mb110'][2], CFG['mb110'][1])
    for name, data in source.items():
        if name.endswith('.py'):
            compile(data, name, 'exec')
    bundle = {name: common['pack'](data) for name, data in source.items()}
    constants = ('RIKEN_REF','RIKEN_FILE','RIKEN_PIN','TRAIN_PIN','COMPETITION','QUERY_FILE','QUERY_SEAL','COHORT_SIZE','SCAN_COUNT','COLUMNS')
    code = '\n\n'.join((
        '''import base64,csv,json,os,subprocess,sys,tempfile,zlib
from hashlib import sha256
from io import BytesIO,StringIO
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4' ''',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={fp[name]!r}' for name in constants),
        "COUNTS = {'np60': 60, 'mb110': 110, 'e18057': 57}", helper, grader,
        functions(HERE.parent / 'library_support/riken_fp_uniq.py', ['digest','mounted','checked','write_json','roster','query_rows']),
        getsource(audited_roster),
        f'''with tempfile.TemporaryDirectory(prefix='pc-guard-identity-audit-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {bundle!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin: raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
    from metric_identity import identity_function
    labels={{'np60':(tmp/'np60_labels.parquet',{CFG['np60'][1]!r}),
            'mb110':(tmp/'mb110_labels.parquet',{CFG['mb110'][1]!r}),
            'e18057':(mounted('labels.parquet',{E180_LABELS.split('/')[1]!r}),{CFG['e18057'][1]!r})}}
    audited_roster(out,tmp,{query_pin!r},{expected!r},tmp,labels,{OLD_STAGE!r})''',
    ))
    compile(code, SLUG, 'exec')
    if len(code.encode()) >= 1_000_000:
        raise ValueError('Identity audit source exceeds the Kaggle script limit')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    sources = [fp['RIKEN_REF'], selection.QUERY_REF, E180_LABELS]
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[fp['COMPETITION']], dataset_sources=[common['WHEEL']], kernel_sources=sources)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), sources=sources, source_bytes=len(code.encode()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-dir', required=True, type=Path)
    cli.add_argument('--np60-archive', required=True, type=Path)
    print(json.dumps(build(**vars(cli.parse_args()))))
