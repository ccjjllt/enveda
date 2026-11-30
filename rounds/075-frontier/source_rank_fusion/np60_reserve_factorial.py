"""Compare two sealed NP60 reserve sources at the same original 25-slot budget."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

import np60_c34_reserve_transfer as np60
import np60_main_fullwindow_transfer as main
from deep_c34_pareto import checked, mounted
from np60_main_fullwindow_transfer import tail_order
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-np60-reserve-factorial'
MAIN_REF = f'jiyujia/{main.SLUG}/1'
DEEP_REF = f'jiyujia/{np60.SLUG}/1'
PREDICTIONS = 'np60_reserve_factorial_predictions.json'
SEAL = 'np60_reserve_factorial_seal.json'
RESULT, ROWS = 'np60_reserve_factorial_result.json', 'np60_reserve_factorial_rows.csv'
MAIN_ARM, DEEP_ARM, DEEP_TAIL = main.PRIMARY, np60.PRIMARY, np60.TAIL
HEAD, BUDGET = main.HEAD, np60.BUDGET
JOINT_HEAD, JOINT_TAIL = 'joint_at6', 'joint_at25'
ARMS = ('v4', MAIN_ARM, DEEP_ARM, JOINT_HEAD, JOINT_TAIL)
POLICY = ('Retain the exact v4 first 20 identities and their relative order. The sealed C34 nominee uses one slot; '
          'the remaining budget takes up to four frozen FPNet-A proposals in their original order, skipping the '
          'same official identity. Without a C34 nominee both joint orders equal FPNet-A tail. With a nominee, '
          'the joint arms use exactly the same structures and differ only in placement of the nominee.')


def sealed_rows(inputs, reference, filename, predictions, pin):
    path = mounted(inputs, reference, filename)
    seal = json.loads(checked(path, pin))
    rows = json.loads(checked(path.with_name(predictions), seal['predictions_sha256']))
    if seal['status'] != 'sealed' or seal['cases'] != CASES or seal['candidate_budget'] != BUDGET or len(rows) != CASES:
        raise ValueError(f'Unexpected candidate budget or query roster in {reference}')
    return seal, rows


def combine(base, proposals, nominee, identify):
    if nominee is None:
        tail = tail_order(base, proposals)
        return tail, tail, proposals, False
    nominee_key = identify(nominee)
    duplicate = any(identify(s) == nominee_key for s in proposals)
    main_slots = [s for s in proposals if identify(s) != nominee_key][:BUDGET-HEAD-1]
    rest = main_slots + base[HEAD:len(base)-len(main_slots)-1]
    return base[:5] + [nominee] + base[5:HEAD] + rest, base[:HEAD] + rest + [nominee], main_slots, duplicate


def replay(inputs, pins, upstream):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    main_seal, main_rows = sealed_rows(inputs, MAIN_REF, MAIN_SEAL, MAIN_PREDICTIONS, upstream['main_seal'])
    deep_seal, deep_rows = sealed_rows(inputs, DEEP_REF, DEEP_SEAL, DEEP_PREDICTIONS, upstream['deep_seal'])
    joint, actions = read_joint(inputs, pins)
    source = main_seal['source_pins']
    if (main_seal['primary'] != MAIN_ARM or main_seal['protected_head'] != HEAD
            or main_seal['model_forward_requests'] != 0 or main_seal['arms'] != list(MAIN_ARMS)
            or any(source[k] != pins[k] for k in ('archive', 'query', 'joint', 'joint_orders', 'slates'))
            or deep_seal['primary'] != DEEP_ARM or deep_seal['arms'] != list(DEEP_ARMS)
            or deep_seal['joint_ref'] != JOINT or deep_seal['joint_seal_sha256'] != pins['joint']
            or deep_seal['archive_ref'] != ARCHIVE or deep_seal['archive_seal_sha256'] != pins['archive']
            or deep_seal['model_device'] != 'cpu' or not (joint.keys() == main_rows.keys() == deep_rows.keys())):
        raise ValueError('The original v4 and sealed reserve rosters do not agree')
    results = {}
    for mid, joint_row in joint.items():
        base, stock = joint_row['joint_unrestricted'], joint_row['stock']
        mrow, drow = main_rows[mid], deep_rows[mid]
        protected = actions[mid]['protected']
        main_orders, deep_orders = mrow['orders'], drow['orders']
        proposals = mrow['proposals'][MAIN_ARM]
        change = drow['change']
        nominee = change['nominee'] if change else None
        if (not 1 <= len(base) == len(stock) <= BUDGET or type(mrow['strong_or_unknown']) is not bool
                or any(row['protected'] is not protected for row in (mrow, drow))
                or any(orders['v4'] != base or orders['stock'] != stock for orders in (main_orders, deep_orders))
                or not 0 <= len(proposals) == mrow['slots'] <= max(0,len(base)-HEAD)
                or ((protected or mrow['strong_or_unknown']) and (proposals or nominee))
                or (nominee is not None and (len(base) != BUDGET or not drow['guarded'] or not drow['requested']
                                             or drow['library_max'] >= LIBRARY))):
            raise ValueError(f'Unstable v4 or an unauthorized reserve action for {mid}')
        expected_deep = base[:5] + [nominee] + base[5:-1] if nominee else base
        expected_tail = base[:-1] + [nominee] if nominee else base
        if (main_orders[MAIN_ARM] != tail_order(base,proposals) or deep_orders[DEEP_ARM] != expected_deep
                or deep_orders[DEEP_TAIL] != expected_tail):
            raise ValueError(f'The upstream slot order changed for {mid}')
        at6, at25, main_used, duplicate = combine(base, proposals, nominee, identify)
        orders = {'v4':base, MAIN_ARM:main_orders[MAIN_ARM], DEEP_ARM:expected_deep, JOINT_HEAD:at6, JOINT_TAIL:at25}
        keys = {key:list(map(identify,value)) for key,value in orders.items()}
        if (any(len(value) != len(base) or None in value or len(set(value)) != len(base)
                or value[:5] != keys['v4'][:5] for value in keys.values())
                or set(keys[JOINT_HEAD]) != set(keys[JOINT_TAIL])):
            raise ValueError(f'Invalid original budget, protected head or paired membership for {mid}')
        first = set(keys['v4'][:HEAD])
        if any([key for key in keys[arm] if key in first] != keys['v4'][:HEAD] for arm in (JOINT_HEAD,JOINT_TAIL)):
            raise ValueError(f'Joint order lost an original first-20 identity for {mid}')
        results[mid] = dict(orders=orders, protected=protected, main_slots=len(proposals), joint_main_slots=len(main_used),
                            deep_used=nominee is not None, shared_nominee=duplicate)
    return results


def predict(inputs, out, pins, upstream):
    rows = replay(inputs,pins,upstream)
    fingerprint = write_json(out/PREDICTIONS,rows)
    write_json(out/SEAL,dict(status='sealed',cases=CASES,arms=list(ARMS),primary=JOINT_HEAD,label_free=True,
                            candidate_budget=BUDGET,protected_original_head=HEAD,upstream=upstream,
                            predictions_sha256=fingerprint,new_model_requests=0,policy=POLICY))


def report(rows):
    if not rows:
        return {}
    metrics = {arm:dict(mrr25=fsum(reciprocal(row[arm]) for row in rows)/len(rows),
                        top1=sum(row[arm] == 1 for row in rows), top5=sum(0 < row[arm] <= 5 for row in rows),
                        top25=sum(row[arm] > 0 for row in rows)) for arm in ARMS}
    paired = {}
    for arm, control in ((MAIN_ARM,'v4'),(DEEP_ARM,'v4'),(JOINT_HEAD,'v4'),(JOINT_HEAD,MAIN_ARM),
                         (JOINT_HEAD,DEEP_ARM),(JOINT_HEAD,JOINT_TAIL)):
        deltas = [dict(row, change_delta_rr=reciprocal(row[arm])-reciprocal(row[control])) for row in rows]
        paired[f'{arm}_vs_{control}'] = dict(delta_mrr25=fsum(r['change_delta_rr'] for r in deltas)/len(rows),
            interval=paired_scaffold_interval(deltas,'change'),
            gained=[r['molecule_id'] for r in rows if r[arm] and not r[control]],
            lost=[r['molecule_id'] for r in rows if r[control] and not r[arm]])
    return dict(cases=len(rows),metrics=metrics,comparisons=paired)


def grade(inputs, out, ref, pin, pins, upstream, label_blob, controls, main_control):
    import pyarrow.parquet as pq

    if sha256(label_blob).hexdigest() != LABEL_PIN:
        raise ValueError('Changed independent NP60 labels')
    seal, rows = sealed_rows(inputs,ref,SEAL,PREDICTIONS,pin)
    if (seal['upstream'] != upstream or seal['policy'] != POLICY or seal['arms'] != list(ARMS)
            or seal['label_free'] is not True or seal['primary'] != JOINT_HEAD
            or rows != replay(inputs,pins,upstream)):
        raise ValueError('The label-free joint ranking does not reproduce its two sealed inputs')
    labels = pq.read_table(BytesIO(label_blob),columns=['molecule_id','truth_smiles','truth_key','scaffold','source']).to_pylist()
    if len(labels) != CASES or {label['molecule_id'] for label in labels} != rows.keys():
        raise ValueError('The independent scorer does not cover the entire NP60 roster')
    identify = identity_function()
    results = []
    for label in labels:
        mid = label['molecule_id']
        truth = identify(label['truth_smiles'])
        row = rows[mid]
        ranks = {key:next((k for k,s in enumerate(value,1) if identify(s) == truth),0)
                 for key,value in row['orders'].items()}
        if (truth is None or truth[0] != label['truth_key'] or (ranks['v4'],row['protected']) != controls[mid][3:]
                or (label['source'],label['scaffold']) != controls[mid][:2] or ranks[MAIN_ARM] != main_control[mid]):
            raise ValueError(f'The independent v4 or main reference ranks changed for {mid}')
        results.append(dict(molecule_id=mid,source=label['source'],scaffold=label['scaffold'],
                            **{k:v for k,v in row.items() if k != 'orders'},**ranks))
    cold = [r for r in results if not r['v4']]
    main_gain = {r['molecule_id'] for r in cold if r[MAIN_ARM]}
    deep_gain = {r['molecule_id'] for r in cold if r[DEEP_ARM]}
    joint_gain = {r['molecule_id'] for r in cold if r[JOINT_HEAD]}
    attribution = dict(main_only=sorted(main_gain-deep_gain),deep_only=sorted(deep_gain-main_gain),
                       recovered_by_both=sorted(main_gain&deep_gain),
                       separate_gain_displaced=sorted((main_gain|deep_gain)-joint_gain),
                       joint_gain_absent_from_both_separate=sorted(joint_gain-(main_gain|deep_gain)))
    table = out/ROWS
    with table.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    write_json(out/RESULT,dict(status='scored',cases=CASES,primary=JOINT_HEAD,prediction_seal_sha256=pin,
                               upstream=upstream,labels_sha256=LABEL_PIN,rows_sha256=sha256(table.read_bytes()).hexdigest(),
                               overall=report(results),v4_misses=report(cold),attribution=attribution,
                               by_source={source:report([r for r in results if r['source'] == source])
                                          for source in sorted({r['source'] for r in results})}))


def package(out, deep_seal, prediction_seal=None, labels=None):
    for pin in (deep_seal,prediction_seal):
        if pin is not None and not re.fullmatch(r'[a-f0-9]{64}',pin):
            raise ValueError('Supply exact versioned seal SHA-256 values')
    receipt = json.loads((np60.REFS/'075-np60-main-fullwindow-tail-2026-11-29.json').read_bytes())
    pins = np60.receipts()
    if receipt['status'] != 'SCORED' or receipt['predict_ref'] != MAIN_REF or receipt['result']['labels_sha256'] != np60.LABEL_PIN:
        raise ValueError('Expected the independently scored NP60 main tail')
    upstream = dict(main=MAIN_REF,main_seal=receipt['prediction_seal_sha256'],deep=DEEP_REF,
                    deep_seal=deep_seal,v4=np60.JOINT,v4_seal=pins['joint'])
    constants = {k:globals()[k] for k in ('MAIN_REF','DEEP_REF','PREDICTIONS','SEAL','RESULT','ROWS','MAIN_ARM','DEEP_ARM',
                                         'DEEP_TAIL','JOINT_HEAD','JOINT_TAIL','ARMS','POLICY')}
    constants.update(MAIN_SEAL=main.SEAL, MAIN_PREDICTIONS=main.PREDICTIONS, MAIN_ARMS=main.ARMS,
                     DEEP_SEAL=np60.SEAL, DEEP_PREDICTIONS=np60.PREDICTIONS, DEEP_ARMS=np60.ARMS, HEAD=main.HEAD,
                     **{k:getattr(np60,k) for k in ('ARCHIVE','JOINT','JOINT_SEAL','JOINT_PREDICTIONS','CASES',
                                                    'BUDGET','LIBRARY')})
    common = run_path(str(np60.VIRTUAL/'build.py'))
    chunks = ['import base64,csv,json,random,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO\n'
              'from math import fsum\nfrom pathlib import Path\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',common['METRIC_BOOTSTRAP'],
              functions(np60.VIRTUAL/'c39_request_cache.py',('identity_function','write_json')),
              *(getsource(f) for f in (mounted,checked,np60.read_joint,main.tail_order,sealed_rows,combine,replay))]
    mounts = [MAIN_REF,DEEP_REF,np60.JOINT]
    if prediction_seal is None:
        slug, outputs = SLUG,[PREDICTIONS,SEAL]
        chunks.extend((getsource(predict),f'predict(inputs,out,{pins!r},{upstream!r})'))
    else:
        slug, outputs = SLUG+'-score',[RESULT,ROWS]
        ref = f'jiyujia/{SLUG}/1'
        mounts.insert(0,ref)
        constants.update(LABEL_PIN=np60.LABEL_PIN)
        old_rows = (np60.REFS/'075-np60-main-fullwindow-tail-2026-11-29.csv').read_bytes()
        if sha256(old_rows).hexdigest() != receipt['result']['rows_sha256']:
            raise ValueError('Changed independent NP60 main-tail controls')
        main_ranks = {r['molecule_id']:int(r[MAIN_ARM]) for r in csv.DictReader(StringIO(old_rows.decode()))}
        label = common['pack'](np60.label_bytes(labels or np60.LABEL_SOURCE))[0]
        chunks.extend((functions(HERE.parent/'four_arm/retrieval_pilot_score.py',('reciprocal','paired_scaffold_interval')),
                       getsource(report),getsource(grade),f'grade(inputs,out,{ref!r},{prediction_seal!r},{pins!r},'
                       f'{upstream!r},zlib.decompress(base64.b64decode({label!r})),{np60.controls()!r},{main_ranks!r})'))
    chunks.insert(1,'\n'.join(f'{k}={v!r}' for k,v in constants.items()))
    program = '\n\n'.join(chunks)+'\n'
    compile(program,slug,'exec')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(program)
    meta = dict(id=f'jiyujia/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
                is_private=True,enable_gpu=False,enable_internet=False,competition_sources=[],kernel_sources=mounts,
                dataset_sources=[common['WHEEL']+'/1'],docker_image=common['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return dict(ref=meta['id'],runtime_sha256=sha256(program.encode()).hexdigest(),mounts=mounts,artifacts=outputs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--deep-seal',required=True,help='Exact NP60 C34 independent prediction seal')
    cli.add_argument('--prediction-seal',help='Exact label-free factorial seal to build the scorer')
    cli.add_argument('--labels',type=Path,help='Optional official NP60 label Parquet or archived score source')
    print(json.dumps(package(**vars(cli.parse_args()))))
