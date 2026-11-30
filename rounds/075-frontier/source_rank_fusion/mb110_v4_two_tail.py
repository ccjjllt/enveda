"""Reuse frozen MassBank v4 B and C34 predictions, adding the unchanged CPU FPNet-A tail."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_fpnet_a_tail as fp
import casmi2022_v4_two_tail as fusion
from deep_c34_pareto import checked, mounted
import mb110_v4_deep_direct as deep
import mb110_v4_head_tail_complement as baseline
from mb110_v80_deep_c34_transfer import submission_lists
import production_v80_dual_margin_fpnet_tail as production
from np60_main_fullwindow_transfer import novel_prefix, tail_order
from real_trace_build import functions
from v4_pc_dual_margin_replay import packed_json


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-mb110-v4-two-tail'
PREDICTIONS = 'mb110_v4_two_tail_predictions.json'
SEAL = 'mb110_v4_two_tail_seal.json'
RESULT = 'mb110_v4_two_tail_result.json'
ROWS = 'mb110_v4_two_tail_rows.csv'
CASES = 110
SCANS = 170
POLICY = ('Preserve B ranks 1–20 and 25 total candidates. Use the same fixed CASMI two-tail merger, and require '
          'the same .825 weak-library and APEX guard. The independently sealed direct C34 nominee can occupy '
          'rank 25. Run only the original FPNet-A CPU worker, using the same measured query bytes and native '
          'C34 shortlist cap before source exclusion. No labels, fitting, additional physical model calls or submission.')


def replay(inputs, out, pins, packed_query, worker):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(any(inputs.rglob(name)) for name in ('labels.parquet', 'score_labels.parquet')):
        raise ValueError('The MassBank held labels cannot be mounted in the blind replay')
    gpu = mounted(inputs, pins['gpu_ref'], 'mb110_koushik_seal.json')
    seal = json.loads(checked(gpu, pins['gpu_seal']))
    if (seal['status'] != 'sealed' or seal['queries'] != CASES or seal['queries_sha256'] != pins['query']
            or seal['hashes']['koushik_stock.csv'] != pins['sources']['koushik_stock.csv']
            or seal['hashes']['submission_before_vt.csv'] != pins['sources']['submission_before_vt.csv']
            or seal['native']['provenance_sha256'] != pins['sources']['final_top5_c41_provenance.json']):
        raise ValueError('The MassBank GPU source does not prove the exact measured inputs')
    raw = {name: checked(gpu.with_name(name), pin) for name, pin in pins['sources'].items()}
    pc, branches, vt, evidence, e004 = (json.loads(raw[name]) for name in (
        'pc_lists.json', 'four_source_lists.json', 'vt_lists.json', 'final_top5_c41_provenance.json',
        'e004_candidate_inputs.json'))
    library = evidence['library']
    direct_path = mounted(inputs, pins['c34_ref'], DIRECT_SEAL)
    direct_seal = json.loads(checked(direct_path, pins['c34_seal']))
    head_path = mounted(inputs, pins['b_ref'], B_SEAL)
    head_seal = json.loads(checked(head_path, pins['b_seal']))
    if (head_seal['status'] != 'sealed' or head_seal['cases'] != CASES or head_seal['no_labels'] is not True
            or head_seal['new_model_requests'] != 0 or head_seal['predictions_sha256'] != pins['b_predictions']
            or head_seal['inputs']['predictions']['tail']['ref'] != pins['c34_ref']
            or head_seal['inputs']['predictions']['tail']['seal_sha256'] != pins['c34_seal']
            or direct_seal['status'] != 'sealed' or direct_seal['cases'] != CASES
            or direct_seal['model_forward_requests'] != 0 or direct_seal['predictions_sha256'] != pins['c34_predictions']
            or direct_seal['stock_sha256'] != pins['sources']['koushik_stock.csv']):
        raise ValueError('B and direct C34 do not use the same label-free ancestor')
    heads = json.loads(checked(head_path.with_name(B_PREDICT), pins['b_predictions']))
    depths = json.loads(checked(direct_path.with_name(DIRECT_PREDICT), pins['c34_predictions']))
    roster = sorted(heads)
    stock, pre_vt = [submission_lists(raw[name]) for name in ('koushik_stock.csv', 'submission_before_vt.csv')]
    if (len(roster) != CASES or not heads.keys() == depths.keys() == branches.keys() == library.keys()
            or not heads.keys() == stock.keys() == pre_vt.keys()
            or not pc.keys() <= heads.keys() or not vt.keys() <= heads.keys()):
        raise ValueError('The three measured MassBank prediction rosters differ')
    identify = identity_function()
    rows, requests, blocked = {}, {}, {}
    for mid in roster:
        head, depth = heads[mid], depths[mid]
        v4, b = (head['orders'][name] for name in ('v4', 'head'))
        direct = depth['nominee']
        strength = library[mid]
        protected = head['protected']
        guarded = not protected and type(strength) in (int, float) and isfinite(strength) and strength < LIBRARY
        keys = list(map(identify, b))
        if (type(protected) is not bool or depth['protected'] is not protected or stock[mid] != head['orders']['stock']
                or stock[mid] != depth['orders']['stock'] or v4 != depth['orders']['v4']
                or not len(v4) == len(b) == len(set(keys)) == 25 or None in keys
                or b[5:] != v4[5:] or set(v4) != set(b) or (not guarded and b != v4)):
            raise ValueError(f'The original B slate, stock, or strong reference guard differs at {mid}')
        raw_c34 = v4[:-1] + [direct] if direct is not None else v4
        if (raw_c34 != depth['orders']['direct_at25'] or direct is not None and (protected
                or depth['eligible'] is not True or depth['same_raw_spectra'] is not True
                or identify(direct) is None or identify(direct) in keys)):
            raise ValueError(f'The prior exact C34 nominee cannot be replayed at {mid}')
        nominee = direct if guarded else None
        branch = branches[mid]
        pc_reordered = e004['pubchem'][mid]
        expected = dict(main=e004['base_tail'][mid][:25], prefusion=e004['prefusion'][mid],
                        engine2=e004['engine2'][mid].get('smiles', []), pubchem=pc_reordered.get('pc', []))
        if branch != expected or not matches_pubchem_capture(pc_reordered, pc.get(mid)):
            raise ValueError(f'The C34 and four native branches do not agree with their source capture at {mid}')
        rows[mid] = dict(guarded=guarded, c34=nominee, raw_c34=direct, v4=v4, head=b, additions=[])
        if not guarded or mid not in pc:
            continue
        sources = (*branch.values(), b, stock[mid], pre_vt[mid], pc[mid]['pc'], vt.get(mid, {}).get('smiles', []))
        target = pc[mid]['target']
        if (not all(isinstance(group, list) and all(isinstance(s, str) and s for s in group) for group in sources)
                or type(target) not in (int, float) or not isfinite(target) or target <= 0):
            raise ValueError(f'Invalid exact MassBank source block list or C34 mass at {mid}')
        blocked[mid] = {identify(s) for group in sources for s in group}
        requests[mid] = target
    if not requests:
        raise ValueError('No guarded MassBank query supports the unchanged FPNet-A input contract')
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='mb110-v4-two-tail-', dir=out) as tmp:
        work = Path(tmp)
        query = work / 'test.parquet'
        query.write_bytes(zlib.decompress(base64.b64decode(packed_query, validate=True)))
        if file_pin(query) != pins['query']:
            raise ValueError('The original anonymous query bytes changed during packaging')
        (work / 'probe_core2.py').symlink_to(gpu.with_name('probe_core2.py'))
        (work / 'pc_lists.json').write_bytes(raw['pc_lists.json'])
        asset = ASSETS.split('/')[1]
        model, = {p.resolve() for p in inputs.rglob('fpnet_0.pt')
                  if asset in p.parts and p.parent.name == 'casmi26-v3-models'}
        pool = model.parent.parent / 'casmi26-v2-pool'
        write_atomic(work / CONTEXT, dict(code=str(model.parent / 'code'), models=str(model.parent),
                     pool=str(pool), query=str(query), pc_sha256=pins['sources']['pc_lists.json']))
        response = score_shortlists(work, worker, requests)
    for mid, shortlist in response['lists'].items():
        if not isinstance(shortlist, list) or len(shortlist) > CAP or any(not s or ';' in s for s in shortlist):
            raise ValueError(f'Invalid original cap24 shortlist at {mid}')
        rows[mid]['additions'] = novel_prefix(shortlist, blocked[mid], identify, 25 - HEAD)
    count = Counter()
    for row in rows.values():
        b, c34, additions = (row.pop(k) for k in ('head', 'c34', 'additions'))
        fpnet = tail_order(b, additions)
        combined = merge_tail(b, fpnet, c34, identify)
        orders = dict(head=b, c34_at25=b[:-1] + [c34] if c34 is not None else b,
                      head_fpnet=fpnet, combined=combined)
        normalized = {arm: set(map(identify, slate)) for arm, slate in orders.items()}
        if any(len(slate) != 25 or slate[:HEAD] != b[:HEAD] or len(normalized[arm]) != 25
               or None in normalized[arm] for arm, slate in orders.items()):
            raise ValueError('A MassBank candidate changed the exact prefix, identity uniqueness or budget')
        row.update(orders=orders, has_c34=c34 is not None, fpnet_added=len(additions))
        count.update(guarded=int(row['guarded']), c34=int(c34 is not None), fpnet=int(bool(additions)),
                     both=int(c34 is not None and bool(additions)), combined_changed=int(combined != b))
    count['requested'] = len(requests)
    stats = {name: data for name, data in response.items() if name != 'lists'}
    stats['shortlists_sha256'] = sha256(packed_json(response['lists'])).hexdigest()
    result = dict(status='sealed', cases=CASES, scans=SCANS, pins=pins, policy=POLICY, no_labels=True,
                  competition_submission=False, new_ice_gl_requests=0, protected_prefix=HEAD,
                  predictions_sha256=write_json(out / PREDICTIONS, rows), counts=dict(count), worker=stats)
    write_json(out / SEAL, result)
    print(json.dumps(result['counts']), flush=True)


def grade(inputs, out, ref, pin, pins, controls):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    seal_path = mounted(inputs, ref, SEAL)
    seal = json.loads(checked(seal_path, pin))
    expected = dict(status='sealed', cases=CASES, scans=SCANS, pins=pins, policy=POLICY, no_labels=True,
                    competition_submission=False, new_ice_gl_requests=0, protected_prefix=HEAD)
    if any(seal[k] != v for k, v in expected.items()):
        raise ValueError('The blind MassBank candidate and acquisition boundaries changed')
    predictions = json.loads(checked(seal_path.with_name(PREDICTIONS), seal['predictions_sha256']))
    labels = label_data(mounted(inputs, LABEL_REF, 'labels.parquet').parent)
    prior = read_score_controls(inputs, controls)
    if not predictions.keys() == prior['head'].keys() == prior['tail'].keys() == {r['molecule_id'] for r in labels}:
        raise ValueError('The independently graded MassBank roster changed')
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label['molecule_id']
        record = predictions[mid]
        truth = identify(label['truth_smiles'])
        if truth is None or truth[0] != label['candidate_id']:
            raise ValueError(f'The independent truth identity changed at {mid}')
        keys = {arm: list(map(identify, slate)) for arm, slate in record['orders'].items()}
        if set(keys) != set(ARMS) or any(len(order) != 25 or len(set(order)) != 25 or None in order
                                       or order[:HEAD] != keys['head'][:HEAD] for order in keys.values()):
            raise ValueError(f'Invalid paired MassBank slate or protected head at {mid}')
        ranks = {arm: order.index(truth) + 1 if truth in order else 0 for arm, order in keys.items()}
        h, c = prior['head'][mid], prior['tail'][mid]
        v4 = list(map(identify, record['v4']))
        v4_rank = v4.index(truth) + 1 if truth in v4 else 0
        direct = record['raw_c34']
        raw_c34_rank = v4_rank
        if direct is not None:
            raw_c34_rank = 25 if truth == identify(direct) else 0 if v4_rank == 25 else v4_rank
        c34_b_rank = raw_c34_rank if record['has_c34'] and ranks['head'] in (0, 25) else ranks['head']
        if (ranks['head'] != int(h['normalized_margin']) or h['source'] != label['source'] or c['source'] != label['source']
                or v4_rank != int(c['v4']) or v4_rank != int(h['joint'])
                or raw_c34_rank != int(c['direct_at25']) or c34_b_rank != ranks['c34_at25']):
            raise ValueError(f'The B or direct C34 truth rank does not match the independent control at {mid}')
        rows.append(dict(molecule_id=mid, source=label['source'], scaffold=label['scaffold'],
                         guarded=record['guarded'], has_c34=record['has_c34'], fpnet_added=record['fpnet_added'], **ranks))
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    groups = dict(all=rows, guarded=[r for r in rows if r['guarded']],
                  both=[r for r in rows if r['has_c34'] and r['fpnet_added']])
    result = dict(status='scored', cases=CASES, prediction_ref=ref, prediction_seal_sha256=pin,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), competition_submission=False,
                  new_ice_gl_requests=0, controls=controls, counts=seal['counts'], policy=POLICY,
                  cohorts={name: summarize(group) for name, group in groups.items()},
                  by_source={name: summarize([r for r in rows if r['source'] == name]) for name in SOURCES})
    write_json(out / RESULT, result)
    print(json.dumps(result['cohorts']['all']), flush=True)


def pins_for_replay():
    def receipt(name, date='2026-11-29'):
        return json.loads((REFS / f'075-{name}-{date}.json').read_bytes())

    archive = receipt('0511-mb110-native-top5', '2026-11-28')
    c34 = receipt('mb110-v4-deep-direct')
    b = receipt('mb110-v4-head-tail-complement')
    inventory = receipt('mb110-v80-deep-c34-transfer')['predict']
    trace = receipt('mb110-real-stage-replay', '2026-11-28')['result']['blind']
    proof = b['prediction']['inputs']['predictions']
    if (b['status'] != 'VERIFIED' or c34['status'] != 'SCORED' or archive['gpu_status'] != 'COMPLETE'
            or proof['tail']['seal_sha256'] != c34['prediction_seal_sha256']
            or archive['gpu_notebook'] != inventory['stock_ref']
            or archive['result']['seal_sha256'] != inventory['stock_seal_sha256']
            or trace['gpu_sha256'] != inventory['stock_seal_sha256']
            or archive['manifest']['output_sha256']['test.parquet'] != archive['gpu_receipt']['queries_sha256']
            or archive['manifest']['spectrum_count'] != SCANS or archive['manifest']['molecule_count'] != CASES):
        raise ValueError('The sealed candidate routes or anonymous input roles changed')
    names = ('four_source_lists.json', 'pc_lists.json', 'vt_lists.json', 'final_top5_c41_provenance.json',
             'koushik_stock.csv', 'submission_before_vt.csv')
    pins = dict(gpu_ref=archive['gpu_notebook'], gpu_seal=inventory['stock_seal_sha256'],
                query=archive['gpu_receipt']['queries_sha256'], sources={n: inventory['input_hashes'][n] for n in names},
                b_ref=b['predict_ref'], b_seal=b['prediction_seal_sha256'], b_predictions=b['prediction']['predictions_sha256'],
                c34_ref=c34['predict_ref'], c34_seal=c34['prediction_seal_sha256'],
                c34_predictions=c34['prediction']['predictions_sha256'])
    pins['sources']['e004_candidate_inputs.json'] = trace['source_files']['e004_candidate_inputs.json']
    _, controls = baseline.references()
    return pins, controls


def build(out, query, prediction_ref, prediction_seal):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    pins, controls = pins_for_replay()
    constants = {name: globals()[name] for name in ('SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'POLICY', 'CASES', 'SCANS')}
    constants.update({name: getattr(fusion, name) for name in ('ARMS', 'PRIMARY', 'HEAD')})
    constants.update({name: getattr(production, name) for name in ('LIBRARY', 'CAP', 'CONTEXT', 'MAX_SECONDS')})
    constants.update({name: getattr(baseline.baseline, name) for name in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
    constants.update(ASSETS=fp.ASSETS, DIRECT_SEAL=deep.SEAL, DIRECT_PREDICT=deep.PREDICTIONS,
                     B_SEAL=baseline.SEAL, B_PREDICT=baseline.PREDICTIONS, QUERY_PIN=pins['query'])
    prelude = ('import base64,csv,json,random,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
               'from math import fsum,isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    source = [prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
              functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
              *(getsource(f) for f in (mounted, checked, baseline.write_json))]
    datasets = [common['WHEEL'] + '/1']
    if prediction_ref is None:
        if prediction_seal is not None or query is None:
            raise ValueError('Blind replay needs the frozen anonymous query artifact and no grade inputs')
        raw = checked(query, pins['query'])
        packed, _ = common['pack'](raw)
        source += [getsource(f) for f in (packed_json, fp.file_pin, fp.matches_pubchem_capture, submission_lists,
                   production.write_atomic, fp.score_shortlists, novel_prefix, tail_order, fusion.merge_tail, replay)]
        source.append(f'replay(inputs,out,{pins!r},{packed!r},{fp.worker_source()!r})')
        slug, mounts, outputs = SLUG, [pins[k] for k in ('gpu_ref', 'b_ref', 'c34_ref')], [SEAL, PREDICTIONS]
        datasets.append(fp.ASSETS)
    else:
        if (query is not None or not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', prediction_ref)
                or not re.fullmatch('[0-9a-f]{64}', prediction_seal or '')):
            raise ValueError('Grade needs an exact bound prediction and separate labels')
        source += [functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',)),
                   *(getsource(f) for f in (baseline.baseline.label_data, baseline.read_score_controls, fusion.summarize, grade)),
                   f'grade(inputs,out,{prediction_ref!r},{prediction_seal!r},{pins!r},{controls!r})']
        slug, mounts, outputs = SLUG + '-score', [prediction_ref, baseline.baseline.LABEL_REF,
                                               *(role['ref'] for role in controls.values())], [RESULT, ROWS]
    runtime = '\n\n'.join(source) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, outputs=outputs, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--query', type=Path)
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(cli.parse_args()))))
