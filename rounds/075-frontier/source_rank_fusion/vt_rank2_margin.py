"""Compare the published VT tail margin on frozen v80 and protected v4 rankings."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

from npx_cascade_build import extract_author
from npx_vt_c41_joint import CASES, STAGES, VT_FIELDS, compact, read_panel
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-vt-rank2-margin'
AUTHOR_REF = 'gengsr/casmi26-public-mathlete-virtual-np-rank-2-route/1'
AUTHOR_SHA = '0dd705fe9b2d09831081bf61ea2decee82e476c4f9375826b02716b9b1001e92'
MERGE_SHA = '258dd3e3a3cff3507ee83af23d4bca0f80756dbf65dc5a8e0bd3ef22ce3f534d'
SEAL = 'vt_rank2_margin_seal.json'
PREDICTIONS = 'vt_rank2_margin_predictions.json'
RESULT = 'vt_rank2_margin_score.json'
ROWS = 'vt_rank2_margin_rows.csv'
PAIRS = {'stock_margin06': 'stock', 'author_margin06': 'author_margin10', 'v4_margin06': 'v4'}
ARMS = ('stock', 'stock_margin06', 'author_margin10', 'author_margin06', 'v4', 'v4_margin06')
NP60_SCORER = Path('/private/tmp/enveda-1128-vtfill/np60-score/run.py')


def public_rule(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != AUTHOR_SHA:
        raise ValueError('Different public Mathlete notebook version')
    cells = json.loads(raw)['cells']
    source = ''.join(cells[26]['source'])
    assignments = {t.id: n.value for n in ast.parse(source).body if isinstance(n, ast.Assign)
                   for t in n.targets if isinstance(t, ast.Name)}
    module = base64.b64decode(ast.literal_eval(assignments['_VT_FILES'])['vt_core.py']).decode()
    method = next(n for n in ast.parse(module).body if isinstance(n, ast.FunctionDef) and n.name == 'merge')
    rule = ast.literal_eval(assignments['VT_RULE'])
    if (sha256((ast.get_source_segment(module, method) + '\n').encode()).hexdigest() != MERGE_SHA
            or rule != dict(mode='score', c=.6, c1=1.5, pmin=1, kmax=10, strat='notrestpos', fill=[3, 8], cmp1=True)):
        raise ValueError('Public merge or its original rule changed')
    return rule


def supported_tail(candidate, baseline, identify):
    if not candidate or candidate[0] != baseline[0]:
        return baseline, 'rank1_change'
    keys = list(map(identify, candidate))
    if len(keys) != len(baseline) or None in keys or len(set(keys)) != len(keys):
        return baseline, 'identity_or_length'
    return candidate, 'applied' if candidate != baseline else 'unchanged'


def predict(tmp, out, config, evidence, tier, source_rule, mb_library):
    import pandas as pd
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    source = mounted(evidence['ref'].split('/')[1], 'npx_vt_c41_joint_seal.json')
    frozen = checked(source, evidence['seal'])
    history = checked(source.with_name('npx_vt_c41_joint_predictions.json'), frozen['prediction_sha256'])
    if frozen['status'] != 'sealed' or frozen['cases'] != CASES or frozen['prediction_sha256'] != evidence['pred']:
        raise ValueError('Original v4 validation archive changed')
    a, b, actual = e180_sets(tmp, tier['counts'])
    if actual['tables'] != tier['tables']:
        raise ValueError('Original E180X source tables changed')

    keyer, identify = ex_keyer(), identity_function()
    v4_rule = {k: v for k, v in RULE.items() if k != 'fill'}
    stock_lower = {**RULE, 'c': source_rule['c']}
    author_control = {**source_rule, 'c': RULE['c']}
    v4_lower = {**v4_rule, 'c': source_rule['c']}
    all_rows, counts = {}, {}
    for panel, size in CASES.items():
        cfg, rec = config[panel], evidence['panels'][panel]
        trace, vt, protection = read_panel(panel, cfg, tmp)
        reference = history['predictions'][panel]
        if len(trace) != size or any(set(data) != set(trace) for data in (vt, protection, reference)):
            raise ValueError(f'Incorrect frozen roster for {panel}')
        if panel == 'np60':
            path = mounted(cfg['gpu_ref'].split('/')[1], 'frozen_candidate_evidence.parquet')
            if digest(path) != rec['library_sha256']:
                raise ValueError('NP60 reference evidence changed')
            ref = pd.read_parquet(path, columns=['molecule_id', 'library_max'])
            library = ref.groupby(ref.molecule_id.astype(str)).library_max.max().to_dict()
        else:
            library = mb_library
        verified_apex = verified_v4_apex(list(trace), {mid: p['actual_signal'] for mid, p in protection.items()},
                                        {'A', 'B'}, rec['verified_actual_promotions'])
        eligible = v4_eligible(trace, library, verified_apex)
        if not set(trace) <= set(library) or verified_apex is None:
            raise ValueError(f'Unresolved reference protection for {panel}')

        rows, count = all_rows.setdefault(panel, {}), counts.setdefault(panel, Counter())
        for mid, row in trace.items():
            stock_tower, stock = row['pre_vt'], row['stock']
            record, p = vt[mid], protection[mid]
            strong = library[mid] >= .825
            if type(p['has_nonpositive']) is not bool or strong != p['strong_library']:
                raise ValueError(f'Invalid independent route evidence at {mid}')
            old_first = stock_tower[0] if cfg['pre_uniq_missing'] else row['pre_uniq'][0]
            old_live = strong or p['has_nonpositive'] or row['pre_apex'][0] != old_first
            original = merge(stock_tower, record, RULE) if old_live else stock_tower
            if original != stock or stock != reference[mid]['stock'] or old_live != p['stock_route']:
                raise ValueError(f'Untouched original VT order differs at {mid}')

            v4 = reference[mid]['joint_unrestricted'] if mid in eligible else stock
            predictions = dict.fromkeys(ARMS, stock)
            predictions.update(v4=v4, v4_margin06=v4)
            if mid in eligible:
                tower = row['pre_npx']
                tower = ex_reorder(tower, list(map(keyer, tower)), a, b)
                aligned = align_overlay(record, stock_tower, tower)
                before_uniq = tower[0] if cfg['pre_uniq_missing'] else old_first
                live = strong or p['has_nonpositive'] or row['pre_apex'][0] != before_uniq
                pc = dict(enumerate(row['pc'], 1))
                if consensus_allocation(merge(tower, aligned, v4_rule) if live else tower, pc, identify) != v4:
                    raise ValueError(f'Protected no-fill v4 control differs at {mid}')
                if old_live:
                    exact_control = merge(stock_tower, record, author_control)
                    exact_change = merge(stock_tower, record, source_rule)
                    predictions['stock_margin06'], reason = supported_tail(merge(stock_tower, record, stock_lower), stock, identify)
                    count['stock_margin06_' + reason] += 1
                    if exact_control[0] != exact_change[0]:
                        raise ValueError('Published c-only change unexpectedly moved the head')
                    baseline, old_reason = supported_tail(exact_control, stock, identify)
                    new, new_reason = supported_tail(exact_change, stock, identify)
                    if old_reason not in ('rank1_change', 'identity_or_length') and new_reason not in ('rank1_change', 'identity_or_length'):
                        predictions.update(author_margin10=baseline, author_margin06=new)
                    else:
                        count['author_pair_retained'] += 1
                if live:
                    lower = consensus_allocation(merge(tower, aligned, v4_lower), pc, identify)
                    predictions['v4_margin06'], reason = supported_tail(lower, v4, identify)
                    count['v4_margin06_' + reason] += 1
            else:
                live = False
            count['retained_guard'] += mid not in eligible
            count['stock_vt_route'] += old_live
            count['v4_vt_route'] += live
            count['v4_exact'] += 1
            for arm, control in PAIRS.items():
                count[arm + '_different'] += predictions[arm] != predictions[control]
            rows[mid] = dict(arms=predictions, eligible=mid in eligible, stock_vt=old_live, v4_vt=live)
    pin = emit(out / PREDICTIONS, all_rows)
    emit(out / SEAL, dict(status='sealed', cases=CASES, predictions_sha256=pin, new_model_requests=0,
                         competition_submission=False, author_source=AUTHOR_REF, author_sha256=AUTHOR_SHA,
                         author_rule=source_rule, prior=evidence, counts=counts,
                         scope='Same frozen neural VT payloads, fixed rank-one margin in both arms. Author pair uses '
                               'its original kmax and fill, v4 pair keeps no-fill and fixed-slot C41. Previously scored panels.'))


def summarize(rows):
    metrics, contrasts = {}, {}
    for arm in ARMS:
        hits = {k: sum(0 < r[arm] <= k for r in rows) for k in (1, 5, 25)}
        metrics[arm] = dict(mrr25=fsum(1 / r[arm] for r in rows if r[arm]) / len(rows), hits=hits)
    for arm, control in PAIRS.items():
        pairs = [(r[control], r[arm]) for r in rows]
        cutoffs = {k: {'gained': sum(0 < a <= k and not 0 < b <= k for b, a in pairs),
                       'lost': sum(0 < b <= k and not 0 < a <= k for b, a in pairs)} for k in (1, 5, 25)}
        contrasts[arm] = dict(control=control, delta_mrr25=fsum(r[arm + '_delta_rr'] for r in rows) / len(rows),
                             paired_scaffold=paired_scaffold_interval(rows, arm), cutoffs=cutoffs)
    return dict(cases=len(rows), metrics=metrics, contrasts=contrasts)


def grade(tmp, out, prediction, seal_pin, label_pins, controls_pin):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    source = mounted(prediction.split('/')[1], SEAL)
    seal = checked(source, seal_pin)
    frozen = checked(source.with_name(PREDICTIONS), seal['predictions_sha256'])
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['new_model_requests'] != 0
            or seal['author_sha256'] != AUTHOR_SHA or seal['competition_submission'] is not False):
        raise ValueError('Invalid VT margin prediction seal')
    controls = checked(tmp / 'controls.json', controls_pin)
    report, all_rows = {}, []
    for panel, expected in CASES.items():
        label = tmp / (panel + '.parquet')
        if digest(label) != label_pins[panel]:
            raise ValueError('Different paired scoring label file')
        truth = pq.read_table(label, columns=['molecule_id', 'truth_key', 'truth_smiles', 'source', 'scaffold']).to_pylist()
        blind = frozen[panel]
        if len(truth) != expected or {r['molecule_id'] for r in truth} != set(blind):
            raise ValueError(f'Different label roster for {panel}')
        rows = []
        for label in truth:
            mid = label['molecule_id']
            key = identify(label['truth_smiles'])
            if key is None or key[0] != label['truth_key']:
                raise ValueError(f'Wrong official identity for {mid}')
            props = blind[mid]
            ranks = {arm: next((i for i, s in enumerate(props['arms'][arm], 1) if identify(s) == key), 0) for arm in ARMS}
            if [ranks['stock'], ranks['v4']] != controls[panel][mid]:
                raise ValueError(f'Independently graded stock and v4 ranks must be identical for {mid}')
            rr = {a: 1 / rank if rank else 0. for a, rank in ranks.items()}
            delta = {a + '_delta_rr': rr[a] - rr[b] for a, b in PAIRS.items()}
            rows.append(dict(panel=panel, molecule_id=mid, source=label['source'], scaffold=label['scaffold'] or '__acyclic__',
                             **ranks, **delta, **{k: props[k] for k in ('eligible', 'stock_vt', 'v4_vt')}))
        report[panel] = dict(all=summarize(rows), by_source={
            s: summarize([r for r in rows if r['source'] == s]) for s in sorted({r['source'] for r in rows})})
        all_rows.extend(rows)
    table = out / ROWS
    with table.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_rows)
    emit(out / RESULT, dict(status='scored', cases=CASES, prediction_seal_sha256=seal_pin, rows_sha256=digest(table),
                           counts=seal['counts'], metrics=report, new_model_requests=0, competition_submission=False))


def receipt(stem):
    return json.loads((REFS / f'075-{stem}-2026-11-28.json').read_bytes())


def label_assets(joint):
    import csv

    scorer = ast.parse(NP60_SCORER.read_text()).body[-1]
    payload = ast.literal_eval(scorer.body[1].iter.func.value)['labels.parquet']
    labels = {'np60': zlib.decompress(base64.b64decode(payload[0])), 'mb110': CFG['mb110'][2].read_bytes()}
    pins = {p: CFG[p][1] for p in CASES}
    if {p: sha256(raw).hexdigest() for p, raw in labels.items()} != pins:
        raise ValueError('Original independent label bytes not reproduced')
    raw = (REFS / '075-npx-vt-c41-joint-2026-11-28.csv').read_bytes()
    if sha256(raw).hexdigest() != joint['result']['rows_sha256']:
        raise ValueError('Historical v4 scoring ranks changed')
    controls = {p: {} for p in CASES}
    for row in csv.DictReader(raw.decode().splitlines()):
        controls[row['panel']][row['molecule_id']] = [int(row['stock']), int(row['joint_unrestricted'])]
    if {p: len(v) for p, v in controls.items()} != CASES:
        raise ValueError('Previously scored stock and v4 arms have an incomplete roster')
    return {p + '.parquet': b for p, b in labels.items()}, pins, compact(controls)


def build(out, author=None, stock=None, mb_trace=None, mb_vt=None, prediction=None, seal_pin=None):
    h = run_path(str(HERE.parent / 'virtual_np/build.py'))
    joint = receipt('npx-vt-c41-joint')
    if joint['status'] != 'SCORED':
        raise ValueError('Need the frozen, independently graded v4 archive')
    data, competitions = [h['WHEEL'] + '/1'], []
    if prediction or seal_pin:
        if prediction != f'{OWNER}/{SLUG}/1' or seal_pin is None or len(seal_pin) != 64:
            raise ValueError('Supply the exact new blind prediction seal')
        blobs, label_pins, controls = label_assets(joint)
        blobs['controls.json'] = controls
        parents, slug = [prediction], SLUG + '-score'
        bodies = [getsource(summarize), getsource(grade),
                  functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ['paired_scaffold_interval'])]
        invoke = f'grade(tmp,out,{prediction!r},{seal_pin!r},{label_pins!r},{sha256(controls).hexdigest()!r})'
    else:
        rule = public_rule(author)
        prior = joint['prediction_seal']
        cfg, tier = prior['source_pins'], prior['e180x']
        evidence = dict(ref=joint['predict'], seal=joint['prediction_seal_sha256'],
                        pred=prior['prediction_sha256'], panels={})
        for panel, c in cfg.items():
            route = receipt(panel + '-vt-apex-route')
            if sha256(compact(route['prediction_seal'])).hexdigest() != c['route_seal']:
                raise ValueError(f'Prior actual APEX mask changed for {panel}')
            seal = route['prediction_seal']
            evidence['panels'][panel] = dict(verified_actual_promotions=seal['independently_audited_promotions'],
                                           library_sha256=seal['input_sha256']['frozen_candidate_evidence.parquet'])
        t, v = mb_trace.read_bytes(), mb_vt.read_bytes()
        if (sha256(t).hexdigest(), sha256(v).hexdigest()) != (cfg['mb110']['source_trace_sha256'], cfg['mb110']['vt_sha256']):
            raise ValueError('Different original MB110 trace or VT output')
        trace, virtual = json.loads(t), json.loads(v)
        slates = {mid: {k: row['slates'][k] for k in STAGES} for mid, row in trace.items()}
        vt = {mid: {k: row[k] for k in VT_FIELDS} for mid, row in virtual.items()}
        if any(evidence['panels']['mb110']['verified_actual_promotions'] or row['library'] >= .825 for row in trace.values()):
            raise ValueError('The transported MB110 route requires its original zero-promotion weak cohort')
        masks = {mid: dict(actual_signal=False, strong_library=False, has_nonpositive=False,
                           stock_route=r['pre_apex'][0] != r['pre_vt'][0]) for mid, r in slates.items()}
        blobs = {'mb110.json': compact(dict(trace=slates, vt=vt, protection=masks))}
        if sha256(blobs['mb110.json']).hexdigest() != cfg['mb110']['bundle']:
            raise ValueError('MB110 compact transport differs from the independently graded v4 run')
        mb_library = {mid: row['library'] for mid, row in trace.items()}
        bodies = [getsource(read_panel), getsource(supported_tail), getsource(predict), extract_author(stock).decode(),
                  functions(HERE / 'production_v80_guarded_npx.py', ['verified_v4_apex', 'v4_eligible']),
                  functions(HERE / 'npx_cascade.py', ['e180_sets', 'align_overlay']),
                  functions(HERE / 'pc_positions.py', ['consensus_allocation']),
                  "COMP='enveda-casmi26-molecule-id-mass-spectra'\n"
                  "TRAIN_SHA='9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'\n"
                  "POOL_SHA='82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'"]
        invoke = f'predict(tmp,out,{cfg!r},{evidence!r},{tier!r},{rule!r},{mb_library!r})'
        parents, slug = [joint['predict'], cfg['np60']['gpu_ref'], cfg['np60']['route_ref']], SLUG
        data += ['dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
                 'dmitriigluzdov/casmi26-natural-product-knowledge-table/10']
        competitions = ['enveda-CASMI26-molecule-id-mass-spectra']

    prelude = ('import base64,csv,json,random,subprocess,sys,tempfile,zlib\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom math import fsum\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    constants = '\n'.join(f'{k}={globals()[k]!r}' for k in (
        'CASES', 'AUTHOR_REF', 'AUTHOR_SHA', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'PAIRS', 'ARMS'))
    digest_helpers = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ['mounted', 'checked', 'digest', 'emit'])
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function'])
    packed = {name: h['pack'](raw) for name, raw in blobs.items()}
    launch = f'''with tempfile.TemporaryDirectory(prefix='vt-rank2-margin-') as d:
    tmp=Path(d)
    for name,(encoded,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded))
        if sha256(raw).hexdigest()!=pin:raise ValueError('Frozen asset changed: '+name)
        (tmp/name).write_bytes(raw)
    {invoke}'''
    script = '\n\n'.join([prelude, h['METRIC_BOOTSTRAP'], constants, digest_helpers, identity, *bodies, launch])
    compile(script, slug, 'exec')
    if len(script.encode()) >= 1_000_000:
        raise ValueError('Kaggle source exceeds its 1 MB limit')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=parents, dataset_sources=data,
                competition_sources=competitions, docker_image=h['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(script)
    meta_bytes = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(meta_bytes)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(script.encode()).hexdigest(), runtime_bytes=len(script.encode()),
                metadata_sha256=sha256(meta_bytes).hexdigest(), kernel_sources=parents,
                outputs=[RESULT, ROWS] if prediction else [SEAL, PREDICTIONS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    for name in ('author', 'stock', 'mb-trace', 'mb-vt'):
        cli.add_argument('--' + name, type=Path)
    cli.add_argument('--prediction')
    cli.add_argument('--seal-pin')
    print(json.dumps(build(**vars(cli.parse_args()))))
