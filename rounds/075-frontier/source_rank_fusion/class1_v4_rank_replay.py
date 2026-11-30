"""Package the Class1 v4 archival ranking replay and its separate CPU scorer."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GPU_REF = 'jiyujia/enveda-075-0511-class1-native-top5/1'
QUERY_REF = 'jiyujia/enveda-075-class1-query-only/1'
APEX_SLUG = 'enveda-075-class1-v4-apex-replay'
SLUG = 'enveda-075-class1-v4-rank-replay'
COUNT = 48
QUERY_SHA = 'aef188a4c89e5c0ec4dea361f793557edd51950fdbbbf33823b727fc5429f09c'
LABEL_SHA = 'ded91fc71d012829020ca30b61f4d741eeea1ef615560f749088fd58bee3b083'
GPU_SOURCE_SHA = 'ec40cad4608a3ba3189d0f4f3910a92a7a60334667b9747154cc2a1cf2f3e022'
V4_SOURCE_SHA = '9411e9065d97696f68fcde749f05b403d7fd923f3a651b33a0860d0d3c8589bf'
GPU_SEAL = 'class1_koushik_seal.json'
APEX_SEAL = 'class1_v4_apex_seal.json'
SEAL = 'class1_v4_rank_seal.json'
PREDICTIONS = 'class1_v4_rank_predictions.json'
RESULT = 'class1_v4_rank_result.json'
ROWS = 'class1_v4_rank_rows.csv'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
COMP = COMPETITION.lower()
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
POOL_SHA = '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'


def before_stage(stage, audit, roster, read, exists):
    name = f'submission_pre_{stage}.csv'
    if stage == 'npx' and audit['status'] == 'gate failed: original bytes kept' and not exists(name):
        return roster
    if (audit['status'] != 'applied' or audit.get('molecules') != len(roster)
            or type(audit.get('changed_lists')) is not int or type(audit.get('top1_changed')) is not int
            or exists(name) != bool(audit['changed_lists'])):
        raise ValueError(f'Unverified {stage} transition or backup')
    before = rankings(read(name)) if audit['changed_lists'] else roster
    if (before.keys() != roster.keys() or any(Counter(before[m]) != Counter(roster[m]) for m in roster)
            or sum(before[m] != roster[m] for m in roster) != audit['changed_lists']
            or sum(before[m][0] != roster[m][0] for m in roster) != audit['top1_changed']):
        raise ValueError(f'Archived {stage} transition disagrees with its audit')
    return before


def predict(tmp, out, gpu_pin, apex_ref, apex_pin):
    from rdkit import rdBase
    import pandas as pd
    import pyarrow.parquet as pq

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official RDKit environment required')
    gpu_path = mounted(GPU_REF.split('/')[1], GPU_SEAL)
    gpu = json.loads(payload(gpu_path, gpu_pin))
    if (gpu['status'] != 'sealed' or gpu['queries'] != COUNT or gpu['queries_sha256'] != QUERY_SHA
            or 'Tesla T4' not in gpu['device'] or gpu['virtual']['failures'] != 0
            or gpu['virtual']['queries'] != COUNT or gpu['virtual']['kmax'] != 1
            or gpu['virtual']['neural_weights'] != [.125, .375, .15] or gpu['virtual']['prior'] != .25):
        raise ValueError('GPU archive differs from the complete Class1 blind run')
    raw_pins = {}
    archive = gpu_path.parent

    def read(name):
        raw = payload(archive / name, gpu['hashes'].get(name))
        raw_pins[name] = sha256(raw).hexdigest()
        return raw

    def exists(name):
        return (archive / name).is_file()

    pre_apex = rankings(read('submission_pre_apex_extlib.csv'))
    stock_raw = read('koushik_stock.csv')
    stock = rankings(stock_raw)
    pre_vt = rankings(read('submission_before_vt.csv'))
    ids = set(stock)
    if len(ids) != COUNT or any(set(lists) != ids for lists in (pre_apex, pre_vt)):
        raise ValueError('GPU stage slates differ from the 48-query roster')
    apex_path = mounted(apex_ref.split('/')[1], APEX_SEAL)
    apex_seal = json.loads(payload(apex_path, apex_pin))
    if (apex_seal['status'] != 'sealed' or apex_seal['gpu_seal_sha256'] != gpu_pin or apex_seal['gpu_ref'] != GPU_REF
            or apex_seal['queries_sha256'] != QUERY_SHA or apex_seal['queries'] != COUNT
            or apex_seal['matched_original_heads'] != COUNT or apex_seal['source_sha256'] != GPU_SOURCE_SHA
            or apex_seal['input_sha256']['submission_pre_apex_extlib.csv'] != raw_pins['submission_pre_apex_extlib.csv']):
        raise ValueError('APEX evidence does not bind the same frozen GPU archive')
    apex = json.loads(payload(apex_path.with_name('class1_v4_apex_observed.json'), apex_seal['observed_sha256']))
    post_apex = rankings(payload(apex_path.with_name('class1_v4_apex_rankings.csv'), apex_seal['rankings_sha256']))
    observed, both = apex['observed'], apex['both_sources_verified']
    if (set(post_apex) != ids or type(both) is not bool or both is not apex_seal['both_sources_verified']
            or not isinstance(observed, dict) or not set(observed) <= ids or (not both and observed)
            or apex_seal['observed_queries'] != len(observed)
            or any(type(v) is not bool or v != (pre_apex[m][0] != post_apex[m][0]) for m, v in observed.items())):
        raise ValueError('Incomplete or inconsistent dual-source APEX evidence')
    e180_audit = json.loads(read('e180x_audit.json'))
    npx_audit = json.loads(read('npx_audit.json'))
    post_npx = before_stage('e180x', e180_audit, pre_vt, read, exists)
    pre_npx = before_stage('npx', npx_audit, post_npx, read, exists)
    pre_uniq = rankings(read('submission_pre_uniq.csv')) if exists('submission_pre_uniq.csv') else {}
    if pre_uniq and set(pre_uniq) != ids:
        raise ValueError('The real pre-UNIQ snapshot has an incomplete roster')
    if e180_audit.get('use_tier_b') is not True:
        raise ValueError('Expected the same two E180X tiers as production v4')
    a, b, tier_details = e180_sets(tmp, e180_audit)
    e180_key = ex_keyer()
    record = json.loads(read('vt_lists.json'))
    if set(record) != ids:
        raise ValueError('A sealed error-free Class1 GPU run requires every VT record')
    if any(record[mid] is None for mid in ids):
        raise ValueError('A sealed Class1 query has no usable VT record')
    query = mounted(QUERY_REF.split('/')[1], 'class1_anonymous_queries.parquet')
    if digest(query) != QUERY_SHA:
        raise ValueError('The original anonymous query spectra changed')
    scans = pq.read_table(query, columns=['molecule_id', 'ionization_mode']).to_pandas()
    positives = scans.assign(pos=scans.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby(
        'molecule_id').pos.all().to_dict()
    if set(positives) != ids:
        raise ValueError('The original ionization-mode roster changed')
    evidence = archive / 'frozen_candidate_evidence.parquet'
    raw_pins[evidence.name] = digest(evidence)
    df = pd.read_parquet(evidence, columns=['molecule_id', 'library_max'])
    library = dict(df.groupby(df.molecule_id.astype(str)).library_max.max().items())
    if not set(library) <= ids:
        raise ValueError('Unexpected molecule IDs in library evidence')
    # The final production function consumes only these frozen GPU inputs.
    work = tmp / 'c41'
    work.mkdir()
    for name in ('e004_candidate_inputs.json', 'v43_execution_receipt.json'):
        (work / name).write_bytes(read(name))
    (work / evidence.name).symlink_to(evidence)
    run = json.loads((work / 'v43_execution_receipt.json').read_bytes())
    if (not run['scoring_rerun'] or run['main_errors'] or run['placeholder_rows']
            or run['test']['sha256'] != QUERY_SHA or run['processed_test']['sha256'] != QUERY_SHA
            or len(run['processed_ids']) != COUNT or set(run['processed_ids']) != ids):
        raise ValueError('The GPU trace does not bind all fully processed anonymous queries')
    global _v4_guarded
    _v4_guarded = v4_guard_from_work(work, stock, observed if both else None)
    if _v4_guarded != v4_eligible(run['processed_ids'], library, observed if both else None):
        raise ValueError('Cannot reconstruct the exact production guard from the archive')

    old_ranks, treatment, actions = {}, {}, {}
    for mid in stock:
        post_old = ex_reorder(post_npx[mid], list(map(e180_key, post_npx[mid])), a, b)
        if post_old != pre_vt[mid]:
            raise ValueError(f'Original E180X list differs for {mid}')
        baseline_route = v4_native_route(mid, post_old, library, pre_apex, pre_uniq, positives)
        old_ranks[mid] = merge(post_old, record[mid], STOCK_RULE) if baseline_route else post_old
        npx = v4_npx_order(mid, pre_npx[mid], _v4_guarded, lambda _: post_npx[mid])
        tower = ex_reorder(npx, list(map(e180_key, npx)), a, b)
        active = v4_native_route(mid, tower, library, pre_apex, pre_uniq, positives)
        rule = v4_vt_rule(mid, V4_RULE, _v4_guarded)
        treatment[mid] = merge(tower, align_overlay(record[mid], post_old, tower), rule) if active else tower
        actions[mid] = dict(eligible=mid in _v4_guarded, actual_apex_promotion=pre_apex[mid][0] != post_apex[mid][0],
                            verified_apex=observed.get(mid), strong_library=bool(library.get(mid, 0.) >= .825),
                            any_nonpositive=not positives[mid], stock_vt_active=baseline_route, v4_vt_active=active)
    if old_ranks != stock:
        raise ValueError('Original full VT lists do not replay to the untouched stock control')
    if any(not 1 <= len(slate) <= 25 or not all(slate) for slate in treatment.values()):
        raise ValueError('Invalid treatment candidate budget before C41')
    path = work / 'submission.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('molecule_id', 'smiles'))
        writer.writerows((m, ';'.join(v)) for m, v in treatment.items())
    apply_v80_fixed_c41(work)
    c41 = json.loads((work / 'v80_nofill_c41_production_receipt.json').read_bytes())
    final = rankings(payload(path, c41['output_sha256']))
    if (c41['status'] != 'applied' or c41['new_model_requests'] != 0 or c41['processed'] != COUNT
            or final.keys() != stock.keys() or any(final[m] != stock[m] for m in ids - _v4_guarded)):
        raise ValueError('Exact C41 or protected stock invariance failed')
    arms = {m: {'stock': stock[m], 'v4': final[m], **actions[m]} for m in stock}
    pred = dump(out / PREDICTIONS, arms)
    dump(out / SEAL, dict(status='sealed', cases=COUNT, stock_exact=COUNT, archetype='class1',
                          predictions_sha256=pred, query_sha256=QUERY_SHA, source_v4_sha256=V4_SOURCE_SHA,
                          gpu_sha256=gpu_pin, apex_sha256=apex_pin, both_sources_verified=both,
                          eligible_queries=len(_v4_guarded), changed_queries=sum(final[m] != stock[m] for m in ids),
                          original_snapshots=raw_pins, e180x_tiers=tier_details, c41=c41))


def grade(out, prediction_ref, seal_pin, labels):
    from io import BytesIO
    import pyarrow.parquet as pq

    seal_path = mounted(prediction_ref.split('/')[1], SEAL)
    seal = json.loads(payload(seal_path, seal_pin))
    if (seal['status'] != 'sealed' or seal['archetype'] != 'class1' or seal['cases'] != COUNT
            or seal['stock_exact'] != COUNT or seal['source_v4_sha256'] != V4_SOURCE_SHA
            or seal['query_sha256'] != QUERY_SHA):
        raise ValueError('Wrong Class1 ranking prediction seal')
    arms = json.loads(payload(seal_path.with_name(PREDICTIONS), seal['predictions_sha256']))
    if sha256(labels).hexdigest() != LABEL_SHA:
        raise ValueError('Class1 judgment labels changed')
    gold = pq.read_table(BytesIO(labels), columns=['molecule_id', 'truth_smiles', 'truth_key', 'scaffold']).to_pylist()
    if len(gold) != COUNT or len(arms) != COUNT or set(arms) != {r['molecule_id'] for r in gold}:
        raise ValueError('Prediction and truth populations differ')
    identify = identity_function()
    rows = []
    for row in gold:
        mid = row['molecule_id']
        truth = identify(row['truth_smiles'])
        if truth is None or truth[0] != row['truth_key']:
            raise ValueError('A label fails the official identity normalization')
        sources = arms[mid]
        if not sources['eligible'] and sources['stock'] != sources['v4']:
            raise ValueError('A protected query changed')
        item = dict(molecule_id=mid, scaffold=row['scaffold'])
        for name in ('stock', 'v4'):
            item[name] = next((i for i, smi in enumerate(sources[name], 1) if identify(smi) == truth), 0)
        rows.append(dict(item, **{k: sources[k] for k in sources if k not in ('stock', 'v4')}))
    subsets = dict(all=rows, strong_library=[r for r in rows if r['strong_library']],
                   actual_apex_promotion=[r for r in rows if r['actual_apex_promotion']],
                   eligible=[r for r in rows if r['eligible']], protected=[r for r in rows if not r['eligible']])
    metrics = {name: summary(group, 'v4', 'stock') if group else dict(queries=0) for name, group in subsets.items()}
    rowsfile = out / ROWS
    with rowsfile.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    dump(out / RESULT, dict(status='scored', cases=COUNT, source_pin=seal_pin, labels_sha256=LABEL_SHA,
                            rows_sha256=digest(rowsfile), metrics=metrics))


def frozen_cells(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected frozen notebook: {path}')
    return [''.join(c['source']) for c in json.loads(raw)['cells']]


def extract(cell, names):
    nodes = {n.name: n for n in ast.parse(cell).body if isinstance(n, ast.FunctionDef)}
    return '\n\n'.join(ast.get_source_segment(cell, nodes[key]) for key in names)


def assignment(cell, name):
    node, = (n for n in ast.parse(cell).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    return node.value


def predictor_source():
    archived = frozen_cells(ROOT/'artifacts/075-frontier/class1-0511-jiyujia/gpu/experiment.ipynb', GPU_SOURCE_SHA)
    v4 = frozen_cells(ROOT/'artifacts/075-frontier/production-v80-guarded-npx-v4/experiment.ipynb', V4_SOURCE_SHA)
    e180_names = ('ex_keyer', 'ex_sets', 'ex_reorder')
    e180 = extract(v4[22], e180_names)
    if extract(archived[22], e180_names) != e180:
        raise ValueError('The archived scoring run used a different E180X implementation')
    stock_rule, v4_rule = (ast.literal_eval(assignment(book[23], 'VT_RULE')) for book in (archived, v4))
    bundles = [ast.literal_eval(assignment(book[23], '_VT_FILES')) for book in (archived, v4)]
    configs = [ast.dump(assignment(book[23], 'VT_CFG')) for book in (archived, v4)]
    if (bundles[0] != bundles[1] or configs[0] != configs[1] or stock_rule != {**v4_rule, 'fill': [3, 8]}
            or stock_rule['strat'] != 'notrestpos' or not stock_rule['cmp1']
            or {'NB', 'TAX'} & {ast.literal_eval(key) for key in assignment(v4[23], 'VT_CFG').keys}):
        raise ValueError('VT records cannot be transferred as pure tower permutations')
    merge_source = base64.b64decode(bundles[0]['vt_core.py']).decode()
    expr_line = next(line for line in v4[23].splitlines() if 'strat = {str(m) for m, x' in line)
    expr = expr_line.strip().split(' if ', 1)[1].rsplit('}', 1)[0]
    same = next(l for l in v4[23].splitlines() if '_same = (lambda a, b:' in l).split('#', 1)[0].strip()
    route = f'''def v4_native_route(m, tower, lm, pre_apex, pre_uniq, po):
    x = ';'.join(tower)
    pr = {{m: ';'.join(pre_apex[m])}}
    cur = {{m: ';'.join(pre_uniq[m])}} if m in pre_uniq else {{}}
    VT_RULE = V4_RULE
    {same}
    return not ({expr})'''
    return '\n\n'.join((
        f'STOCK_RULE={stock_rule!r}\nV4_RULE={v4_rule!r}\n_v4_guarded=frozenset()',
        e180, extract(merge_source, ('merge',)), route,
        extract(v4[21], ('v4_eligible', 'v4_guard_from_work', 'v4_npx_order')),
        extract(v4[23], ('v4_vt_rule',)),
        v4[24].rsplit('apply_v80_fixed_c41(Path', 1)[0],
        functions(HERE/'npx_cascade.py', ('e180_sets', 'align_overlay')),
        functions(Path(__file__), ('before_stage', 'predict')),
    ))


def build(args):
    h = run_path(str(HERE.parent/'virtual_np/build.py'))
    path = Path(__file__)
    constants = ('COUNT', 'GPU_REF', 'QUERY_REF', 'QUERY_SHA', 'LABEL_SHA', 'GPU_SOURCE_SHA', 'V4_SOURCE_SHA', 'GPU_SEAL', 'APEX_SEAL',
                 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'COMP', 'TRAIN_SHA', 'POOL_SHA')
    common = ('import base64,csv,hashlib,json,subprocess,sys,tempfile,zlib\nfrom collections import Counter,defaultdict\n'
              'from hashlib import file_digest,sha256\nfrom functools import lru_cache\nfrom io import StringIO\n'
              'from pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n')
    helpers = functions(HERE/'npx_head_protection.py', ('mounted', 'payload', 'dump', 'rankings', 'summary'))
    digest_source = functions(HERE/'npx_cascade.py', ('digest',))
    prefix = '\n\n'.join((common, h['METRIC_BOOTSTRAP'], helpers, digest_source,
                           '\n'.join(f'{k}={globals()[k]!r}' for k in constants)))
    if args.stage == 'predict':
        if (not all(re.fullmatch(r'[a-f0-9]{64}', s or '') for s in (args.gpu_seal, args.apex_seal))
                or not re.fullmatch(rf'jiyujia/{APEX_SLUG}/[1-9][0-9]*', args.apex_ref or '')):
            raise ValueError('Provide the exact Class1 GPU seal and versioned APEX evidence')
        slug = SLUG
        mounts = [GPU_REF, QUERY_REF, args.apex_ref]
        datasets = [h['WHEEL'], f"{h['ASSETS']}/9", 'dmitriigluzdov/casmi26-natural-product-knowledge-table/10']
        competition = [COMPETITION]
        body = predictor_source()
        call = (f"with tempfile.TemporaryDirectory(prefix='class1-v4-') as d:\n"
                f"    predict(Path(d),out,{args.gpu_seal!r},{args.apex_ref!r},{args.apex_seal!r})")
    else:
        if (not re.fullmatch(r'[a-f0-9]{64}', args.predict_seal or '')
                or not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', args.predict_ref or '')):
            raise ValueError('Provide the exact Class1 ranking prediction version and seal')
        labels = args.labels.read_bytes()
        if sha256(labels).hexdigest() != LABEL_SHA:
            raise ValueError('Expected sealed Class1 labels')
        slug, mounts, datasets, competition = SLUG+'-score', [args.predict_ref], [h['WHEEL']], []
        body = '\n\n'.join((functions(HERE.parent/'virtual_np/c39_request_cache.py', ('identity_function',)),
                            functions(path, ('grade',))))
        call = f'grade(out,{args.predict_ref!r},{args.predict_seal!r},zlib.decompress(base64.b64decode({h["pack"](labels)[0]!r})))'
    source = '\n\n'.join((prefix, body, call)) + '\n'
    compile(source, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=h['IMAGE'],
                    competition_sources=competition, dataset_sources=datasets, kernel_sources=mounts)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'run.py').write_text(source)
    (args.out/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return dict(slug=slug, runtime_sha256=sha256(source.encode()).hexdigest(), mounts=mounts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu-seal')
    parser.add_argument('--apex-ref')
    parser.add_argument('--apex-seal')
    parser.add_argument('--predict-ref', '--pred-ref')
    parser.add_argument('--predict-seal', '--pred-seal')
    parser.add_argument('--labels', type=Path, default=Path('/private/tmp/enveda-koushik-class1-blind-staging/private/score_labels.parquet'))
    print(json.dumps(build(parser.parse_args())))
