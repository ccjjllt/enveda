"""Blind fixed-member PubChem rank-two replay on the sealed Class1 v4 cohort."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

from class1_v4_rank_replay import APEX_SEAL, COUNT, GPU_REF, GPU_SEAL, LABEL_SHA, QUERY_SHA, V4_SOURCE_SHA
from class1_v4_rank_replay import PREDICTIONS as BASE_PREDICTIONS, SEAL as BASE_SEAL
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
BASE_RECEIPT = REFS / '075-class1-v4-joint-replay-2026-11-29.json'
SLUG = 'enveda-075-class1-v4-pc-rank2'
SEAL = 'class1_v4_pc_rank2_seal.json'
PREDICTIONS = 'class1_v4_pc_rank2_predictions.json'
RESULT = 'class1_v4_pc_rank2_result.json'
ROWS = 'class1_v4_pc_rank2_rows.csv'
POLICY = ('Class1 exact v4 guard. If the first valid C41 PubChem identity is in stock ranks 2–5 '
          'and v4 ranks 3–5, transpose it with v4 rank 2. Preserve rank 1 and all candidate identities.')


def near_slot(order, nominee, identify):
    keys = list(map(identify, order))
    if not 1 <= len(keys) <= 25 or None in keys or len(set(keys)) != len(keys):
        raise ValueError('Invalid frozen official candidate identities')
    return next((i for i, k in enumerate(keys[:5], 1) if i > 1 and k == nominee), 0)


def rank2_order(v4, slot):
    if slot == 0:
        return v4
    if not 3 <= slot <= min(5, len(v4)):
        raise ValueError('Rank-two transposition exceeds the fixed top-five band')
    result = v4.copy()
    result[1], result[slot - 1] = result[slot - 1], result[1]
    return result


def predict(out, pins):
    import math
    import pandas as pd

    def checked(ref, filename, pin):
        path = mounted(ref.split('/')[1], filename)
        return path, json.loads(payload(path, pin))

    base_path, base = checked(pins['v4_ref'], BASE_SEAL, pins['v4'])
    gpu_path, gpu = checked(GPU_REF, GPU_SEAL, pins['gpu'])
    apex_path, apex_seal = checked(pins['apex_ref'], APEX_SEAL, pins['apex'])
    if (base['status'] != 'sealed' or base['cases'] != COUNT or base['stock_exact'] != COUNT
            or base['source_v4_sha256'] != V4_SOURCE_SHA or base['query_sha256'] != QUERY_SHA
            or base['gpu_sha256'] != pins['gpu'] or base['apex_sha256'] != pins['apex']
            or base['both_sources_verified'] is not True or gpu['status'] != 'sealed'
            or gpu['queries'] != COUNT or gpu['queries_sha256'] != QUERY_SHA or apex_seal['status'] != 'sealed'
            or apex_seal['gpu_ref'] != GPU_REF or apex_seal['gpu_seal_sha256'] != pins['gpu']
            or apex_seal['queries_sha256'] != QUERY_SHA or apex_seal['matched_original_heads'] != COUNT
            or apex_seal['both_sources_verified'] is not True):
        raise ValueError('Class1 v4, GPU and APEX seals do not bind the same confirmed archive')
    snapshots = base['original_snapshots']
    names = ('koushik_stock.csv', 'e004_candidate_inputs.json', 'v43_execution_receipt.json')
    if any(name in gpu['hashes'] and snapshots[name] != gpu['hashes'][name] for name in names):
        raise ValueError('Class1 source snapshots differ between the frozen runs')
    paths = {name: payload(gpu_path.with_name(name), snapshots[name]) for name in names}
    stock = rankings(paths[names[0]])
    pc = json.loads(paths[names[1]])['pubchem']
    processed = json.loads(paths[names[2]])['processed_ids']
    evidence = gpu_path.with_name('frozen_candidate_evidence.parquet')
    payload(evidence, snapshots[evidence.name])
    ev = pd.read_parquet(evidence, columns=['molecule_id', 'library_max'])
    library = dict(ev.groupby(ev.molecule_id.astype(str)).library_max.max().items())
    apex = json.loads(payload(apex_path.with_name('class1_v4_apex_observed.json'), apex_seal['observed_sha256']))
    observed = apex['observed']
    baseline = json.loads(payload(base_path.with_name(BASE_PREDICTIONS), base['predictions_sha256']))
    if (len(stock) != COUNT or len(processed) != COUNT or not stock.keys() == pc.keys() == baseline.keys() == set(processed)
            or not set(library) <= stock.keys() or not set(observed) <= stock.keys()
            or apex['both_sources_verified'] is not True or len(observed) != apex_seal['observed_queries']
            or any(type(v) is not bool for v in observed.values())):
        raise ValueError('Inconsistent Class1 query, C41 or original APEX records')
    eligible = v4_eligible(processed, library, observed)
    if len(eligible) != base['eligible_queries']:
        raise ValueError('The archive does not reproduce the original v4 guard count')
    identify = identity_function()
    rows = {}
    counts = Counter()
    for mid, row in baseline.items():
        weak = mid in eligible
        strong = bool(library.get(mid, 0.) >= .825)
        v4 = row['v4']
        if (row['stock'] != stock[mid] or row['eligible'] is not weak or row['verified_apex'] is not observed.get(mid)
                or row['strong_library'] is not strong or (mid in observed and row['actual_apex_promotion'] is not observed[mid])
                or (not weak and v4 != stock[mid]) or len(v4) != len(stock[mid])):
            raise ValueError(f'Frozen Class1 v4 routing or stock changed at {mid}')
        c41 = pc[mid]['pc']
        if not isinstance(c41, list) or not all(isinstance(s, str) and s for s in c41):
            raise ValueError(f'Invalid C41 archive at {mid}')
        head = next((s for s in c41[:25] if identify(s) is not None), None)
        old_slot = near_slot(stock[mid], identify(head) if head is not None else None, identify)
        new_slot = near_slot(v4, identify(head) if head is not None else None, identify)
        slot = new_slot if weak and old_slot and new_slot >= 3 else 0
        ranks = rank2_order(v4, slot)
        finite = library.get(mid)
        rows[mid] = dict(v4=v4, rank2=ranks, c41_head=head, stock_pc_slot=old_slot, v4_pc_slot=new_slot,
                         slot=slot, eligible=weak, library_max=finite if finite is not None and math.isfinite(finite) else None,
                         strong_library=strong, verified_apex=observed.get(mid),
                         actual_apex_promotion=row['actual_apex_promotion'])
        counts.update(eligible=int(weak), protected=int(not weak), c41_heads=int(head is not None),
                      eligible_stock_near=int(weak and bool(old_slot)),
                      eligible_both_near=int(weak and bool(old_slot and new_slot)), swaps=int(bool(slot)))
    prediction_pin = dump(out / PREDICTIONS, rows)
    dump(out / SEAL, dict(status='sealed', cases=COUNT, cohort='class1', new_model_requests=0, no_labels=True,
                          inputs=pins, source_snapshots={name: snapshots[name] for name in (*names, evidence.name)},
                          prediction_sha256=prediction_pin, counts=dict(counts), policy=POLICY))


def grade(out, ref, pin, labels, baseline_csv, baseline_pin, expected_pins):
    from io import BytesIO
    import pyarrow.parquet as pq

    path = mounted(ref.split('/')[1], SEAL)
    seal = json.loads(payload(path, pin))
    if (seal['status'] != 'sealed' or seal['cases'] != COUNT or seal['cohort'] != 'class1'
            or seal['new_model_requests'] != 0 or seal['no_labels'] is not True
            or seal['policy'] != POLICY or seal['inputs'] != expected_pins):
        raise ValueError('Unexpected frozen rank-two prediction')
    choices = json.loads(payload(path.with_name(PREDICTIONS), seal['prediction_sha256']))
    if sha256(labels).hexdigest() != LABEL_SHA or sha256(baseline_csv).hexdigest() != baseline_pin:
        raise ValueError('Independent Class1 labels or v4 baseline ranks differ')
    gold = pq.read_table(BytesIO(labels), columns=['molecule_id', 'truth_smiles', 'truth_key', 'scaffold']).to_pylist()
    before = {r['molecule_id']: r for r in csv.DictReader(StringIO(baseline_csv.decode()))}
    if len(choices) != COUNT or len(gold) != COUNT or not choices.keys() == before.keys() == {r['molecule_id'] for r in gold}:
        raise ValueError('Independent Class1 truth and prediction rosters differ')
    identify = identity_function()
    rows = []
    for g in gold:
        mid, scaffold = g['molecule_id'], g['scaffold']
        truth = identify(g['truth_smiles'])
        if truth is None or truth[0] != g['truth_key']:
            raise ValueError('A Class1 label fails official identity normalization')
        row = choices[mid]
        v4, slot = row['v4'], row['slot']
        nominee = identify(row['c41_head']) if row['c41_head'] is not None else None
        expected = near_slot(v4, nominee, identify)
        if (row['v4_pc_slot'] != expected or row['rank2'] != rank2_order(v4, slot) or row['rank2'][0] != v4[0]
                or (slot and (slot != expected or not 2 <= row['stock_pc_slot'] <= 5 or not row['eligible']
                              or row['strong_library'] or row['verified_apex'] is not False or row['actual_apex_promotion']
                              or row['library_max'] is None or row['library_max'] >= .825))):
            raise ValueError(f'Class1 treatment violates the frozen evidence or transposition at {mid}')
        ranks = {name: next((i for i, s in enumerate(row[name], 1) if identify(s) == truth), 0)
                 for name in ('v4', 'rank2')}
        if ranks['v4'] != int(before[mid]['v4']) or scaffold != before[mid]['scaffold']:
            raise ValueError(f'Historical v4 independent score differs at {mid}')
        rows.append(dict(molecule_id=mid, scaffold=scaffold, **ranks, eligible=row['eligible'], slot=slot,
                         stock_pc_slot=row['stock_pc_slot'], v4_pc_slot=expected, strong_library=row['strong_library'],
                         verified_apex=row['verified_apex'], actual_apex_promotion=row['actual_apex_promotion']))
    if sum(bool(r['slot']) for r in rows) != seal['counts']['swaps']:
        raise ValueError('Class1 action count differs from its prediction seal')
    groups = dict(all=rows, eligible=[r for r in rows if r['eligible']],
                  protected=[r for r in rows if not r['eligible']], swapped=[r for r in rows if r['slot']],
                  strong_library=[r for r in rows if r['strong_library']],
                  actual_apex_promotion=[r for r in rows if r['actual_apex_promotion']])
    metrics = {group: dict(v4=summary(items, 'v4', 'v4'), rank2=summary(items, 'rank2', 'v4'),
                           promoted=sum(0 < r['rank2'] < r['v4'] for r in items),
                           demoted=sum(0 < r['v4'] < r['rank2'] for r in items)) if items else dict(queries=0)
               for group, items in groups.items()}
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    dump(out / RESULT, dict(status='scored', cases=COUNT, prediction_seal_sha256=pin, labels_sha256=LABEL_SHA,
                            v4_control_csv_sha256=baseline_pin, rows_sha256=sha256(table.read_bytes()).hexdigest(),
                            counts=seal['counts'], metrics=metrics,
                            scope='Known-identity Class1 independent transfer of the fixed rank-two rule. '
                                  'An unchanged or inactive result measures this holdout coverage only.'))


def build(out, stage, ref=None, pin=None, labels=CFG['class1'][2]):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    base = json.loads(BASE_RECEIPT.read_bytes())
    if (base['status'] != 'SCORED' or base['pred_status'] != 'COMPLETE' or base['apex_status'] != 'COMPLETE'
            or base['gpu_status'] != 'COMPLETE' or base['parent_gpu'] != GPU_REF):
        raise ValueError('Expected the completed, scored Class1 v4 archive')
    pins = dict(v4=base['pred_sha256'], v4_ref=base['pred_ref'], gpu=base['gpu_seal_sha256'],
                apex=base['apex_sha256'], apex_ref=base['apex_ref'])
    constants = ('COUNT', 'GPU_REF', 'GPU_SEAL', 'APEX_SEAL', 'BASE_SEAL', 'BASE_PREDICTIONS', 'QUERY_SHA',
                 'V4_SOURCE_SHA', 'LABEL_SHA', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'POLICY')
    source = ['import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from hashlib import sha256\nfrom functools import lru_cache\nfrom io import StringIO\n'
              'from pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
              '\n'.join(f'{k}={globals()[k]!r}' for k in constants),
              functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'dump', 'rankings', 'summary')),
              functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
              functions(Path(__file__), ('near_slot', 'rank2_order'))]
    slug = SLUG
    if stage == 'predict':
        mounts = [pins['v4_ref'], GPU_REF, pins['apex_ref']]
        source.extend((functions(HERE / 'production_v80_guarded_npx.py', ('v4_eligible',)),
                       functions(Path(__file__), ('predict',)), f'predict(out,{pins!r})'))
    else:
        if not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', ref or '') or not re.fullmatch(r'[a-f0-9]{64}', pin or ''):
            raise ValueError('Supply the exact Class1 rank-two Kaggle prediction version and seal')
        label_data = labels.read_bytes()
        controls = BASE_RECEIPT.with_suffix('.csv').read_bytes()
        baseline_pin = base['result']['rows_sha256']
        if sha256(label_data).hexdigest() != LABEL_SHA or sha256(controls).hexdigest() != baseline_pin:
            raise ValueError('Class1 held-out labels or independent control CSV differ')
        slug, mounts = SLUG + '-score', [ref]
        label_b64, controls_b64 = (common['pack'](raw)[0] for raw in (label_data, controls))
        source.extend(('import base64,zlib', functions(Path(__file__), ('grade',)),
                       f'grade(out,{ref!r},{pin!r},zlib.decompress(base64.b64decode({label_b64!r})),'
                       f'zlib.decompress(base64.b64decode({controls_b64!r})),{baseline_pin!r},{pins!r})'))
    program = '\n\n'.join(source) + '\n'
    compile(program, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=mounts, docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=metadata['id'], runtime_sha256=sha256(program.encode()).hexdigest(), mounts=mounts,
                artifacts=[SEAL, PREDICTIONS] if stage == 'predict' else [RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--ref')
    cli.add_argument('--pin', '--seal')
    cli.add_argument('--labels', type=Path, default=CFG['class1'][2])
    print(json.dumps(build(**vars(cli.parse_args()))))
