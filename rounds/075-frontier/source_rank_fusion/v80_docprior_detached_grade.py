"""Grade a sealed RIKEN80 DocPrior replay on the independently frozen roster."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory
import zlib

import pc_guard_blind_score as original
from real_trace_build import functions
import v80_docprior_replay as replay


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-v80-docprior-score-80'
STOCK_STAGE12 = 'submission_before_mass_lead.csv'
STOCK_SHA = '327ef499bfb7ac3dde578ddfc9b1b31afacd132ee390b84391d84e753d100534'
GRADE_SEAL = 'v80_docprior_replay_grade.json'
GRADE_ROWS = 'v80_docprior_replay_grade_rows.csv'
ARMS = ('stock', 'public_factor', 'protected_factor')
DISPOSITIONS = ('unchanged', 'membership_abstention', 'strong_library_abstention', 'paired_reorder')


def score_docprior(out, opts):
    import csv
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    doc = opts['expected_input']
    path = mounted(REPORT, opts['predict_ref'].split('/')[1])
    seal = checked_json(path, opts['predict_sha256'])
    if (seal['status'] != 'sealed' or seal['truth_mounted'] is not False
            or seal['competition_submission'] is not False or seal['input'] != doc
            or (seal['cases'], seal['reproduced_rows'], seal['stock_output_sha256']) != (80, 80, STOCK_SHA)
            or seal['docprior_parameter_order'] != ['SPEC_W', 'NP_W', 'LIB_HIT_GATE']
            or tuple(seal['stock_weights']) != CONTROL or tuple(seal['public_factor_weights']) != PUBLIC_FACTOR):
        raise ValueError('The sealed DocPrior prediction differs from the frozen RIKEN80 comparison')
    predictions = checked_json(path.with_name(PICKS), seal['blind_sha256'])
    panel, labels, query_sha, audited_query_sha = read_roster(
        opts['query_ref'], opts['query_sha256'], opts['criteria'], doc['bridge'], opts['bridge_sha256'])
    if query_sha != doc['test_sha256'] or predictions.keys() != panel.keys() or len(panel) != 80:
        raise ValueError('Sealed DocPrior cases differ from the independent original RIKEN scaffold roster')
    stock_path = checked(mounted(STOCK_STAGE12, doc['archive'].split('/')[1]), STOCK_SHA)
    stock = archived_rankings(stock_path, panel)

    identify = identity_function()
    counts = Counter()
    rows = []
    for mid in sorted(panel):
        case = predictions[mid]
        reason = case['disposition']
        base = stock[mid]
        if reason not in DISPOSITIONS or base != case['stock'] or not 1 <= len(base) <= 25:
            raise ValueError(f'Sealed disposition or original stock slate differs for {mid}')
        base_counts = Counter(base)
        if any(not isinstance(case[arm], list) or Counter(case[arm]) != base_counts
               or case[arm][0] != base[0] for arm in ARMS):
            raise ValueError(f'DocPrior changed candidate membership or the original first place for {mid}')
        public, protected = (case[arm] for arm in ARMS[1:])
        if (reason == 'paired_reorder' and (public == base or protected != public)
                or reason == 'strong_library_abstention' and (public == base or protected != base)
                or reason in ('unchanged', 'membership_abstention') and (public != base or protected != base)):
            raise ValueError(f'DocPrior arm disagrees with its sealed disposition for {mid}')

        keys = {arm: list(map(identify, case[arm])) for arm in ARMS}
        if any(None in identities for identities in keys.values()):
            raise ValueError(f'The exact Stage 12 slate contains an invalid RDKit candidate for {mid}')
        label = labels[mid][0]
        ranks = {}
        for arm in ARMS:
            ranks[arm] = next((i for i, (key, formula) in enumerate(keys[arm], 1)
                               if f"{key}|{','.join(f'{atom}{count}' for atom, count in formula)}" == label), 0)
        if len({rank != 0 for rank in ranks.values()}) != 1 or len({rank == 1 for rank in ranks.values()}) != 1:
            raise ValueError(f'Normalized rank-1 or top-25 coverage differs under a fixed slate for {mid}')
        counts[reason] += 1
        rows.append(dict(molecule_id=mid, scaffold=panel[mid]['scaffold_sha256'], disposition=reason,
                         public_changed=public != base, protected_changed=protected != base,
                         duplicate_official_candidates=len(base) - len(set(keys['stock'])), **ranks))
    if dict(counts) != seal['counts']:
        raise ValueError('DocPrior row dispositions do not reproduce the sealed aggregate counts')

    table = out / GRADE_ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    def compare(cohort):
        if not cohort:
            return dict(cases=0, arms=None)
        arms = {}
        for arm in ARMS:
            stats = summary(cohort, arm, 'stock')
            stats['cutoffs'] = {k: dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost']))
                                for k, v in stats['cutoffs'].items()}
            arms[arm] = dict(**stats,
                             rank_improved=sum(0 < r[arm] < r['stock'] for r in cohort),
                             rank_worsened=sum(0 < r['stock'] < r[arm] for r in cohort),
                             rank_unchanged=sum(r[arm] == r['stock'] for r in cohort))
        return dict(cases=len(cohort), arms=arms)

    metrics = dict(all=compare(rows), public_changed=compare([r for r in rows if r['public_changed']]),
                   protected_changed=compare([r for r in rows if r['protected_changed']]),
                   strong_library_abstentions=compare([r for r in rows if r['disposition'] == 'strong_library_abstention']))
    result = dict(status='scored', stage='v80 Stage 12 before mass-leader correction and RR8',
                  competition_submission=False, primary_arm='protected_factor', controls='stock Stage 12',
                  prediction_ref=opts['predict_ref'], prediction_sha256=opts['predict_sha256'],
                  stock_sha256=STOCK_SHA, acquisition_sha256=query_sha, audited_queries_sha256=audited_query_sha,
                  identity_audit_sha256=AUDIT_SHA, disposition_counts=dict(counts), scopes=metrics,
                  rows_sha256=digest(table), cases=len(rows))
    pin = write_json(out / GRADE_SEAL, result)
    print(json.dumps(dict(status='scored', cases=len(rows), result_sha256=pin, arms=metrics['all']['arms'])), flush=True)


def build(out, predict_ref, predict_sha256):
    if not re.fullmatch(rf'jiyujia/{replay.SLUG}-80/[1-9]\d*', predict_ref):
        raise ValueError('Require an exact J-owner RIKEN80 DocPrior replay version')
    if not re.fullmatch('[a-f0-9]{64}', predict_sha256):
        raise ValueError('Require the verified SHA-256 of the sealed blind replay')

    refs = original.REFS
    audit = json.loads((refs / '075-riken-pc-guard-identity-audit-2026-11-29.json').read_bytes())
    bridge = json.loads((refs / '075-riken-pc-guard-acquisition-bridge-2026-11-29.json').read_bytes())
    archive = json.loads((refs / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    expected = json.loads((refs / '075-riken-v80-docprior-replay-2026-11-30.json').read_bytes())['package']['input']
    if (audit['status'] != 'AUDITED' or audit['kernel'] != original.AUDIT_REF
            or audit['audit_sha256'] != original.AUDIT_SHA or bridge['status'] != 'BRIDGED'
            or bridge['seal']['identity_audit_sha256'] != original.AUDIT_SHA
            or archive['status'] != 'SCORED' or archive['gpu_status'] != 'COMPLETE'
            or archive['gpu_ref'] != expected['archive'] or archive['blind_seal_sha256'] != expected['archive_seal_sha256']
            or archive['bridge'] != expected['bridge'] or bridge['kernel'] != expected['bridge']
            or archive['query_sha256'] != expected['test_sha256']
            or bridge['seal']['output_sha256']['test.parquet'] != expected['test_sha256']
            or archive['v80_source_sha256'] != expected['public_source_sha256']
            or expected['cases'] != 80):
        raise ValueError('The original decision archive and independent frozen RIKEN bridge disagree')

    support = original.SUPPORT / 'riken_fp_uniq.py'
    fp = run_path(str(support))
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    query = json.loads((refs / '075-riken-fp-uniq-2026-11-28.json').read_bytes())
    history = json.loads((refs / '075-riken-library-replication-2026-11-28.json').read_bytes())['result']
    options = dict(predict_ref=predict_ref, predict_sha256=predict_sha256, expected_input=expected,
                   bridge_sha256=bridge['seal_sha256'], query_ref=query['freeze'], query_sha256=query['query_seal_sha256'],
                   criteria=dict(family=history['query_instrument'], availability=history['availability']))
    with TemporaryDirectory(prefix='riken-docprior-truth-code-') as tmp:
        path = Path(tmp) / 'freeze'
        if fp['build'](path, 'freeze') != query['freeze_runtime_sha256']:
            raise ValueError('The frozen RIKEN truth reconstruction source changed')
        tree = ast.parse((path / 'run.py').read_text())
        bundle, = (node for node in ast.walk(tree) if isinstance(node, ast.Dict)
                   and any(getattr(key, 'value', None) == 'riken_cohort.py' for key in node.keys))
        blob, pin = ast.literal_eval(bundle)['riken_cohort.py']
    if sha256(zlib.decompress(base64.b64decode(blob))).hexdigest() != pin:
        raise ValueError('Frozen RIKEN truth reconstruction bundle changed')

    constants = {key: fp[key] for key in ('RIKEN_REF', 'RIKEN_FILE', 'RIKEN_PIN', 'TRAIN_PIN', 'COMPETITION',
                                         'QUERY_FILE', 'QUERY_SEAL', 'COHORT_SIZE', 'SCAN_COUNT', 'COLUMNS')}
    constants.update({key: getattr(original, key) for key in ('AUDIT_REF', 'AUDIT_SHA', 'AUDIT_SEAL',
                                                             'BRIDGE_SEAL', 'ANONYMOUS', 'ROSTER')})
    constants.update({key: getattr(replay, key) for key in ('REPORT', 'PICKS', 'CONTROL', 'PUBLIC_FACTOR')})
    constants.update({key: globals()[key] for key in ('STOCK_STAGE12', 'STOCK_SHA', 'GRADE_SEAL', 'GRADE_ROWS',
                                                      'ARMS', 'DISPOSITIONS')})
    prelude = ('import base64,json,os,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n'
               'from tempfile import TemporaryDirectory\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n'
               'os.environ["OMP_NUM_THREADS"]="4"\nos.environ["OPENBLAS_NUM_THREADS"]="4"')
    runtime = '\n\n'.join((
        prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(support, ('digest', 'mounted', 'checked', 'write_json', 'roster', 'query_rows')),
        functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'read_roster', 'archived_rankings')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        functions(Path(__file__), ('score_docprior',)),
        f'''with TemporaryDirectory(prefix='riken-docprior-grade-') as directory:
    raw=zlib.decompress(base64.b64decode({blob!r}))
    if sha256(raw).hexdigest()!={pin!r}:
        raise ValueError('Unexpected RIKEN truth reconstruction source')
    Path(directory,'riken_cohort.py').write_bytes(raw)
    sys.path.insert(0,directory)
    score_docprior(out,{options!r})''',
    )) + '\n'
    compile(runtime, SLUG, 'exec')
    mounts = [predict_ref, expected['archive'], expected['bridge'], original.AUDIT_REF, query['freeze'], fp['RIKEN_REF']]
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[fp['COMPETITION']],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', prediction_ref=predict_ref, prediction_sha256=predict_sha256,
                stock_sha256=STOCK_SHA, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), mounts=mounts, outputs=[GRADE_SEAL, GRADE_ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--predict-ref', required=True)
    cli.add_argument('--predict-sha256', required=True)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
