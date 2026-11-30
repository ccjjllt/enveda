"""Package a detached audit of the archived RIKEN80 v80 terminal stages."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory
import zlib

import pc_guard_blind_score as detached
import riken_c45_terminal_witness as c45
from real_trace_build import functions
from v80_docprior_detached_grade import GRADE_ROWS, GRADE_SEAL, STOCK_SHA, STOCK_STAGE12


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-riken-v80-terminal-loss-map'
RESULT = 'riken_v80_terminal_loss_map.json'
ROWS = 'riken_v80_terminal_loss_rows.csv'
STAGES = {
    'c45': c45.BASELINE,
    'stage12': STOCK_STAGE12,
    'pre_apex': detached.PRE_APEX,
    'post_apex': detached.POST_APEX,
    'pre_uniq': 'pc_guard_pre_uniq.csv',
    'pre_npx': 'pc_guard_pre_npx.csv',
    'pre_e180x': 'pc_guard_pre_e180x.csv',
    'pre_vt': 'submission_before_vt.csv',
    'final': detached.STOCK,
}
TREATMENTS = ('c45_only', 'stage12_only', 'stage12_and_c45')
POLICY = (
    'Retrospective audit on the exact RIKEN80 source-held archive. Score sequential snapshots and one original '
    'terminal position transposition for either the Stage 12 head, the C45 head, or normalized agreement of both. '
    'The candidate must already occupy ranks 2–5, share the exact molecular formula with the final leader, and '
    'have a finite original library maximum below .825 with a verified observed false APEX promotion. '
    'The ordered pre-APEX interval after Stage 12 and post-APEX interval before UNIQ may contain multiple operators. '
    'The same 80 cases were studied previously. Stage 12 and C45 are related pipeline evidence; independent '
    'cross-source confirmation is required before production transfer.'
)


def score_stage_map(out, cfg):
    import csv
    import math
    import pandas as pd
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(BLIND_SEAL, cfg['archive_ref'].split('/')[1])
    blind = checked_json(path, cfg['archive_pin'])
    gpu = checked_json(path.with_name(ARCHIVE), cfg['gpu_pin'])
    if (blind['gpu_archive_sha256'] != cfg['gpu_pin'] or blind['bridge_sha256'] != cfg['bridge_pin']
            or blind['query_sha256'] != cfg['query_pin'] or not blind['stock_last'] or blind['new_model_requests'] != 0
            or gpu['query_sha256'] != cfg['query_pin'] or gpu['source_sha256'] != V80_SHA
            or any((item['status'], item['cases'], item['scans'], item['identity_audit_sha256'])
                   != ('sealed', 80, 212, AUDIT_SHA) for item in (blind, gpu))):
        raise ValueError('Wrong archived source-masked v80 execution')

    def load_ranks(source, file, column):
        ref, filename, pin, row_pin = cfg[source]
        receipt = checked_json(mounted(filename, ref.split('/')[1]), pin)
        if receipt['status'] != 'scored' or receipt['rows_sha256'] != row_pin:
            raise ValueError('Detached ranking source does not bind its score rows')
        rows_path = checked(mounted(filename, ref.split('/')[1]).with_name(file), row_pin)
        with rows_path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        by_mid = {row['molecule_id']: (int(row[column]), row['scaffold']) for row in rows}
        if (len(rows) != 80 or len(by_mid) != 80 or len({s for _, s in by_mid.values()}) != 80
                or any(not 0 <= r <= 25 for r, _ in by_mid.values())):
            raise ValueError('Detached ranking source differs from the 80 scaffold-distinct roster')
        return receipt, by_mid

    stage12_grade, stage12_ranks = load_ranks('stage12_grade', STAGE12_ROWS, 'stock')
    final_grade, final_ranks = load_ranks('final_grade', FINAL_ROWS, 'stock')
    if (stage12_grade['stock_sha256'] != STOCK_SHA or stage12_grade['acquisition_sha256'] != cfg['query_pin']
            or stage12_grade['identity_audit_sha256'] != AUDIT_SHA
            or stage12_grade['audited_queries_sha256'] != blind['audited_queries_sha256']
            or stage12_grade['competition_submission'] is not False or stage12_grade['cases'] != 80
            or final_grade['blind_ref'] != cfg['archive_ref'] or final_grade['blind_seal_sha256'] != cfg['archive_pin']
            or final_grade['gpu_archive_sha256'] != cfg['gpu_pin'] or final_grade['query_sha256'] != cfg['query_pin']
            or final_grade['identity_audit_sha256'] != AUDIT_SHA
            or stage12_ranks.keys() != final_ranks.keys()
            or any(stage12_ranks[mid][1] != final_ranks[mid][1] for mid in final_ranks)):
        raise ValueError('The already scored Stage 12 and final comparisons do not share detached truth')

    audit = checked_json(path.with_name(C45_AUDIT), C45_AUDIT_PIN)
    if (audit['baseline_sha256'] != BASELINE_PIN or audit['metric_source_sha256'] != METRIC_PIN
            or audit['monotone_rank_assertions_passed'] is not True):
        raise ValueError('The C45 input is not from the original candidate audit')
    hashes = gpu['hashes']
    pins = {stage: {'c45': BASELINE_PIN, 'stage12': STOCK_SHA}.get(stage) or hashes[name]
            for stage, name in STAGES.items()}
    if pins['final'] != cfg['final_stock_pin']:
        raise ValueError('Terminal bytes differ from the independent C45 control')
    slates = {stage: archived_rankings(checked(path.with_name(name), pins[stage]), final_ranks)
              for stage, name in STAGES.items()}
    apex = checked_json(path.with_name(APEX), hashes[APEX])
    actions = checked_json(path.with_name(ACTIONS), hashes[ACTIONS])
    observed = apex['observed']
    pool = pd.read_parquet(checked(path.with_name(LIBRARY), hashes[LIBRARY]),
                           columns=['molecule_id', 'library_max'])
    library = pool.groupby('molecule_id').library_max.max().to_dict()
    if (apex['verified_both_sources'] is not True or apex['original_audit']['molecules'] != 80
            or actions.keys() != final_ranks.keys()
            or not (observed.keys() | library.keys()) <= final_ranks.keys()
            or any(type(flag) is not bool for flag in observed.values())
            or apex['original_audit']['promoted'] != sum(observed.values())
            or any(flag != (slates['pre_apex'][mid][0] != slates['post_apex'][mid][0])
                   for mid, flag in observed.items())):
        raise ValueError('The original APEX evidence is missing or differs from the sealed phase heads')

    identify = identity_function()
    keys = {stage: {mid: list(map(identify, slate)) for mid, slate in book.items()}
            for stage, book in slates.items()}
    if any(not 1 <= len(slate) <= 25 for book in keys.values() for slate in book.values()):
        raise ValueError('A recorded stage exceeds the exact ranking budget')

    def label(key):
        if key is None:
            return None
        connectivity, formula = key
        return connectivity + '|' + ','.join(f'{atom}{count}' for atom, count in formula)

    fallback = {mid for mid, (rank, _) in final_ranks.items() if not rank and not stage12_ranks[mid][0]}
    truth = {}
    if fallback:
        panel, labels, query_pin, audited_pin = read_roster(cfg['query_ref'], cfg['query_seal'], cfg['criteria'],
                                                          cfg['bridge_ref'], cfg['bridge_pin'])
        if (query_pin != cfg['query_pin'] or audited_pin != blind['audited_queries_sha256']
                or panel.keys() != final_ranks.keys()
                or any(panel[mid]['scaffold_sha256'] != scaffold for mid, (_, scaffold) in final_ranks.items())):
            raise ValueError('Original independently reconstructed labels do not bind the selected rank roster')
        truth = {mid: labels[mid][0] for mid in fallback}

    rows = []
    transitions = Counter()
    reasons = {arm: Counter() for arm in TREATMENTS}
    stage_sequence = list(STAGES)
    phase_pairs = list(zip(stage_sequence[:-1], stage_sequence[1:], strict=True))
    empty_branches = dict.fromkeys(BRANCHES, ())
    for mid in sorted(final_ranks):
        early_rank, scaffold = stage12_ranks[mid]
        final_rank = final_ranks[mid][0]
        expected = truth.get(mid)
        for stage, rank in (('stage12', early_rank), ('final', final_rank)):
            if rank:
                raw = keys[stage][mid]
                hit = label(raw[rank - 1]) if rank <= len(raw) else None
                if hit is None or (expected is not None and expected != hit):
                    raise ValueError('Ambiguous or inconsistent truth key from detached positive rank')
                expected = hit
        if expected is None:
            raise ValueError('Unable to establish exact truth at an unmatched endpoint')

        def rank_at(slate):
            return next((i for i, key in enumerate(slate, 1) if label(key) == expected), 0)

        ranks = {stage: rank_at(by_mid[mid]) for stage, by_mid in keys.items()}
        if (ranks['stage12'], ranks['final']) != (early_rank, final_rank):
            raise ValueError('Detached endpoint ranks did not reproduce exactly')
        for previous, following in phase_pairs:
            a, b = keys[previous][mid], keys[following][mid]
            edge = f'{previous}_to_{following}'
            transitions[edge, 'head_changes'] += a[0] != b[0]
            transitions[edge, 'member_changes'] += (set(a) - {None}) != (set(b) - {None})
            transitions[edge, 'slate_changes'] += a != b
        value = library.get(mid)
        reference = float(value) if value is not None and math.isfinite(value) else None
        flag = observed.get(mid)
        good = flag is False and reference is not None and reference < LOCK
        if (actions[mid]['apex_promotion'] is not flag or actions[mid]['library_max'] != reference
                or actions[mid]['guarded_no_apex_weak'] is not good):
            raise ValueError('The original weak-library and observed APEX rule changed')
        stock = slates['final'][mid]
        stage12_head = keys['stage12'][mid][0]
        first = stage12_head is not None and stage12_head == keys['c45'][mid][0]
        scores = {arm: ranks['final'] for arm in TREATMENTS}
        applied = dict.fromkeys(TREATMENTS, 0)
        for arm, source in (('c45_only', 'c45'), ('stage12_only', 'stage12'), ('stage12_and_c45', 'stage12')):
            if not good:
                reasons[arm]['protected'] += 1
                continue
            if arm == 'stage12_and_c45' and not first:
                reasons[arm]['no_agreement'] += 1
                continue
            try:
                choice = nominate(stock, slates[source][mid], empty_branches, False, identify)
                reason, slot = choice['reason'], choice['slots']['early_only']
            except ValueError:
                reason, slot = 'invalid_metric_identity', 0
            reasons[arm][reason] += 1
            if slot:
                r = ranks['final']
                scores[arm] = 1 if r == slot else slot if r == 1 else r
                applied[arm] = slot
        rows.append(dict(molecule_id=mid, scaffold=scaffold, weak_no_apex=good,
                         stage12_c45_heads_agree=first, reconstructed_truth=mid in fallback,
                         **ranks, **scores, **{f'{arm}_slot': slot for arm, slot in applied.items()}))

    def metrics(arm, control):
        stats = summary(rows, arm, control)
        stats['cutoffs'] = {k: dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost']))
                            for k, v in stats['cutoffs'].items()}
        pairs = [(r[arm] or 26, r[control] or 26) for r in rows]
        stats.update(rank_improved=sum(a < b for a, b in pairs),
                     rank_worsened=sum(a > b for a, b in pairs),
                     rank_unchanged=sum(a == b for a, b in pairs))
        return stats

    benchmarks = cfg['controls']
    for key in ('stage12', 'final', 'c45_only'):
        expected = benchmarks[key]
        stats = metrics(key, 'final')
        if (not math.isclose(stats['mrr25'], expected['mrr25'], rel_tol=0, abs_tol=1e-12)
                or any(v['count'] != expected['cutoffs'][str(k)]['count'] for k, v in stats['cutoffs'].items())):
            raise ValueError(f'Benchmark {key} does not reproduce independently scored metrics')
    if (sum(bool(r['c45_only_slot']) for r in rows) != cfg['expected_c45_actions']
            or dict(reasons['c45_only']) != cfg['expected_c45_reasons']):
        raise ValueError('Previously verified C45 control decisions changed')

    table = out / ROWS
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    moves = {}
    for a, b in phase_pairs:
        edge = f'{a}_to_{b}'
        moves[edge] = dict(metrics=metrics(b, a), **{k: transitions[edge, k]
                           for k in ('head_changes', 'member_changes', 'slate_changes')})
    result = dict(status='scored', cases=len(rows), query_sha256=cfg['query_pin'], archive_ref=cfg['archive_ref'],
                  competition_submission=False, new_model_requests=0, policy=POLICY,
                  stage_hashes=pins, stage_file_names=STAGES, truth_from_endpoint_ranks=len(rows)-len(fallback),
                  truth_reconstructed=len(fallback), rows_sha256=digest(table),
                  stages={stage: metrics(stage, 'final') for stage in STAGES}, stage_sequence=stage_sequence,
                  adjacent=moves, weak_no_apex=sum(r['weak_no_apex'] for r in rows),
                  apex_observed=len(observed), apex_promoted=sum(observed.values()),
                  stage12_to_final=metrics('final', 'stage12'),
                  terminal_arms={arm: metrics(arm, 'final') for arm in TREATMENTS},
                  terminal_actions={arm: sum(bool(r[f'{arm}_slot']) for r in rows) for arm in TREATMENTS},
                  stage12_vs_c45=metrics('stage12_only', 'c45_only'),
                  agreement_vs_c45=metrics('stage12_and_c45', 'c45_only'),
                  agreement_vs_stage12=metrics('stage12_and_c45', 'stage12_only'),
                  reason_counts={arm: dict(counter) for arm, counter in reasons.items()})
    pin = write_json(out / RESULT, result)
    print(json.dumps(dict(status='scored', result_sha256=pin, stage12_to_final=result['stage12_to_final'],
                          terminal_arms=result['terminal_arms']), allow_nan=False), flush=True)


def build(out):
    refs = detached.REFS
    archive = json.loads((refs / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    docprior = json.loads((refs / '075-riken-v80-docprior-grade-2026-11-30.json').read_bytes())
    replay = json.loads((refs / '075-riken-v80-docprior-replay-2026-11-30.json').read_bytes())
    witness = json.loads((refs / '075-riken-c45-terminal-witness-qingyu-2026-11-30.json').read_bytes())
    bridge = json.loads((refs / '075-riken-pc-guard-acquisition-bridge-2026-11-29.json').read_bytes())
    freeze = json.loads((refs / '075-riken-fp-uniq-2026-11-28.json').read_bytes())
    history = json.loads((refs / '075-riken-library-replication-2026-11-28.json').read_bytes())['result']
    early, original, c45_result = (docprior['result'], archive['result'], witness['result'])
    source = replay['package']['input']
    if (archive['status'] != 'SCORED' or archive['gpu_status'] != 'COMPLETE'
            or archive['gpu_ref'] != source['archive'] or archive['query_sha256'] != source['test_sha256']
            or archive['blind_seal_sha256'] != source['archive_seal_sha256']
            or archive['v80_source_sha256'] != detached.V80_SHA or docprior['status'] != 'VERIFIED_GRADE'
            or docprior['prediction_ref'] != replay['ref'] or docprior['blind_seal_sha256'] != replay['seal_sha256']
            or early['stock_sha256'] != STOCK_SHA or early['cases'] != 80 or early['competition_submission']
            or early['acquisition_sha256'] != archive['query_sha256']
            or bridge['status'] != 'BRIDGED' or bridge['kernel'] != source['bridge']
            or bridge['seal_sha256'] != archive['bridge_sha256'] or witness['status'] != 'VERIFIED'
            or witness['prediction']['inputs'] != dict(ref=archive['gpu_ref'], seal_sha256=archive['blind_seal_sha256'],
                                                      archive_sha256=archive['blind_seal']['gpu_archive_sha256'],
                                                      query_sha256=archive['query_sha256'])
            or witness['prediction']['baseline_sha256'] != c45.BASELINE_PIN):
        raise ValueError('The exact original, detached Stage 12 and C45 control receipts disagree')
    config = dict(archive_ref=archive['gpu_ref'], archive_pin=archive['blind_seal_sha256'],
                  gpu_pin=archive['blind_seal']['gpu_archive_sha256'], query_pin=archive['query_sha256'],
                  bridge_ref=bridge['kernel'], bridge_pin=bridge['seal_sha256'], query_ref=freeze['freeze'],
                  query_seal=freeze['query_seal_sha256'], criteria=dict(family=history['query_instrument'],
                                                                   availability=history['availability']),
                  stage12_grade=(docprior['ref'], GRADE_SEAL, docprior['result_sha256'], early['rows_sha256']),
                  final_grade=(archive['grade_ref'], detached.RESULT, archive['result_sha256'], original['rows_sha256']),
                  final_stock_pin=witness['prediction']['stock_sha256'], expected_c45_actions=c45_result['actions'],
                  expected_c45_reasons=witness['prediction']['reasons'],
                  controls=dict(stage12=early['scopes']['all']['arms']['stock'],
                                final=original['metrics']['all']['relative_to_stock']['stock'],
                                c45_only=c45_result['early_only']))

    fp_path = detached.SUPPORT / 'riken_fp_uniq.py'
    fp = run_path(str(fp_path))
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    with TemporaryDirectory(prefix='riken-loss-map-truth-code-') as tmp:
        path = Path(tmp) / 'freeze'
        if fp['build'](path, 'freeze') != freeze['freeze_runtime_sha256']:
            raise ValueError('Frozen RIKEN truth reconstruction source differs')
        tree = ast.parse((path / 'run.py').read_text())
        bundle, = (node for node in ast.walk(tree) if isinstance(node, ast.Dict)
                   and any(getattr(key, 'value', None) == 'riken_cohort.py' for key in node.keys))
        blob, pin = ast.literal_eval(bundle)['riken_cohort.py']
    if sha256(zlib.decompress(base64.b64decode(blob))).hexdigest() != pin:
        raise ValueError('Frozen truth reconstruction module was altered')

    constants = {k: fp[k] for k in ('RIKEN_REF', 'RIKEN_FILE', 'RIKEN_PIN', 'TRAIN_PIN', 'COMPETITION',
                                   'QUERY_FILE', 'QUERY_SEAL', 'COHORT_SIZE', 'SCAN_COUNT', 'COLUMNS')}
    constants.update({k: getattr(detached, k) for k in ('V80_SHA', 'AUDIT_REF', 'AUDIT_SHA', 'AUDIT_SEAL',
                                                     'BRIDGE_SEAL', 'BLIND_SEAL', 'ARCHIVE', 'ANONYMOUS',
                                                     'ROSTER', 'APEX', 'ACTIONS', 'LIBRARY')})
    constants.update({k: getattr(c45, k) for k in ('BASELINE_PIN', 'C45_AUDIT', 'C45_AUDIT_PIN',
                                                'METRIC_PIN', 'LOCK', 'BRANCHES', 'ARMS')})
    constants.update({k: globals()[k] for k in ('RESULT', 'ROWS', 'STAGES', 'TREATMENTS', 'POLICY', 'STOCK_SHA')})
    constants.update(STAGE12_ROWS=GRADE_ROWS, FINAL_ROWS=detached.ROWS)
    prelude = ('import base64,json,os,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n'
               'from tempfile import TemporaryDirectory\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n'
               'os.environ["OMP_NUM_THREADS"]="4"\nos.environ["OPENBLAS_NUM_THREADS"]="4"')
    runtime = '\n\n'.join((
        prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
        functions(fp_path, ('digest', 'mounted', 'checked', 'write_json', 'roster', 'query_rows')),
        functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'read_roster', 'archived_rankings')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        functions(HERE / 'c45_terminal_witness.py', ('ranks', 'molecular_formula', 'nominate')),
        getsource(score_stage_map),
        f'''with TemporaryDirectory(prefix='riken-terminal-loss-truth-') as directory:
    raw=zlib.decompress(base64.b64decode({blob!r}))
    if sha256(raw).hexdigest()!={pin!r}:
        raise ValueError('Unexpected RIKEN reconstruction source')
    Path(directory,'riken_cohort.py').write_bytes(raw)
    sys.path.insert(0,directory)
    score_stage_map(out,{config!r})''',
    )) + '\n'
    compile(runtime, SLUG, 'exec')
    mounts = [archive['gpu_ref'], docprior['ref'], archive['grade_ref'], bridge['kernel'], detached.AUDIT_REF,
              freeze['freeze'], fp['RIKEN_REF']]
    if any(not re.fullmatch(r'jiyujia/[^/]+/[1-9]\d*', ref) for ref in mounts):
        raise ValueError('Expected exact same-owner input versions')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[fp['COMPETITION']],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), mounts=mounts, outputs=[RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(cli.parse_args().out), allow_nan=False))
