"""Replay a physical PubChem head swap on the frozen guarded NPX joint slate."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from runpy import run_path

from pc_near_factorial import REFS, swap
from real_trace_build import functions
from source_head_loso_build import freeze_inputs


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-npx-pc-head-interaction'
SEAL = 'npx_pc_head_interaction_seal.json'
PREDICTIONS = 'npx_pc_head_interaction_predictions.json'
RESULT = 'npx_pc_head_interaction_result.json'
ROWS = 'npx_pc_head_interaction_rows.csv'
V3_ROWS = 'npx_pc_head_interaction_v3_rows.csv'
COUNTS = {'np60': 60, 'mb110': 110}
ARMS = ('joint', 'joint_pc', 'joint_pc_agree', 'joint_pc_stock_near')


def predict(out, tmp, configs, npx, prior):
    identify = identity_function()
    npx_path = mounted(npx['ref'].split('/')[1], 'npx_vt_c41_joint_seal.json')
    npx_seal = json.loads(payload(npx_path, npx['seal']))
    previous_path = mounted(prior['ref'].split('/')[1], 'pc_near_factorial_seal.json')
    earlier = json.loads(payload(previous_path, prior['seal']))
    if (npx_seal['status'] != 'sealed' or npx_seal['cases'] != COUNTS or npx_seal['new_model_requests']
            or npx_seal['prediction_sha256'] != npx['pred'] or earlier['status'] != 'sealed'
            or earlier['prediction_sha256'] != prior['pred'] or earlier['new_model_requests']):
        raise ValueError('Unrecognized blind predictions')
    locked = json.loads(payload(npx_path.with_name('npx_vt_c41_joint_predictions.json'), npx['pred']))
    verified = json.loads(payload(previous_path.with_name('pc_near_factorial_predictions.json'), prior['pred']))
    predictions, counts = {}, {}
    for panel, size in COUNTS.items():
        cfg = configs[panel]
        trace_file = (tmp / 'mb110-head-only.json' if panel == 'mb110'
                      else mounted(cfg['trace_slug'], 'real_stage_predictions.json'))
        trace = json.loads(payload(trace_file, cfg.get('reduced_pin', cfg['pred_pin'])))
        previous, base, actions = verified[panel], locked['predictions'][panel], locked['actions'][panel]
        if not (len(base) == size and set(base) == set(trace) == set(actions) == set(previous)
                and earlier['panels'][panel] == size and cfg['apex']['independently_audited_promotions'] == 0):
            raise ValueError(f'Incomplete original reference or roster evidence at {panel}')
        selected = predictions[panel] = {}
        stats = counts[panel] = Counter()
        for mid, row in base.items():
            slates = trace[mid]['slates']
            stock, joint = row['stock'], row['joint_unrestricted']
            control = previous[mid]
            if stock != slates['stock'] or stock != control['stock'] or len(stock) != len(joint):
                raise ValueError(f'Frozen roster changed at {panel}/{mid}')
            reference = trace[mid]['library']
            strong_or_unknown = not (isinstance(reference, (int, float))
                                     and math.isfinite(reference) and reference < .825)
            guarded = actions[mid]['protected']
            if type(guarded) is not bool or (guarded and joint != stock):
                raise ValueError(f'NPX guard did not retain the stock slate at {panel}/{mid}')
            if not guarded and row['downstream_unrestricted'] != control['joint']:
                raise ValueError(f'Prior VT/C41 slate differs at {panel}/{mid}')
            physical = next((key for s in slates['pc'][:25] if (key := identify(s)) is not None), None)
            raw = identify(slates['raw_pc'][0]) if slates['raw_pc'] else None
            stock_control, slot = swap(stock, None if strong_or_unknown else physical, identify)
            if stock_control != control['stock_pc'] or slot != control['slots'][0]:
                raise ValueError(f'Prior physical PubChem action did not reproduce at {panel}/{mid}')
            protected = strong_or_unknown or guarded
            nominee = None if protected else physical
            altered, a = swap(joint, nominee, identify)
            agree, b = swap(joint, nominee if nominee == raw else None, identify)
            initially_near, c = swap(joint, nominee if slot else None, identify)
            if (any(Counter(slate) != Counter(joint) for slate in (altered, agree, initially_near))
                    or (protected and (a or b or c))):
                raise ValueError(f'Candidate budget or lock violation at {panel}/{mid}')
            selected[mid] = dict(joint=joint, joint_pc=altered, joint_pc_agree=agree,
                                 joint_pc_stock_near=initially_near, slots=(a, b, c), protected=protected)
            stats.update(protected=int(protected), joint_pc=int(bool(a)), joint_pc_agree=int(bool(b)),
                         joint_pc_stock_near=int(bool(c)))
    pin = dump(out / PREDICTIONS, predictions)
    dump(out / SEAL, dict(status='sealed', panels=COUNTS, prediction_sha256=pin, counts=counts,
                          npx=npx, prior_pc=prior, new_model_requests=0,
                          scope='NP60 and MassBank 110. Class1 native evidence is absent.'))


def grade(out, tmp, parent, pin, history_pin, prior_pin):
    path = mounted(parent.split('/')[1], SEAL)
    seal = json.loads(payload(path, pin))
    if seal['status'] != 'sealed' or seal['panels'] != COUNTS or seal['new_model_requests']:
        raise ValueError('Unexpected blind prediction')
    predictions = json.loads(payload(path.with_name(PREDICTIONS), seal['prediction_sha256']))
    history = json.loads(payload(tmp / 'baseline-ranks.json', history_pin))
    all_rows, by_panel = [], {}
    for panel, cases in predictions.items():
        truth = history[panel]
        if set(truth) != set(cases):
            raise ValueError('Independent rank-control roster differs')
        rows = []
        for mid, arms in cases.items():
            joint = arms['joint']
            rank, source, scaffold = truth[mid]
            if not 0 <= rank <= len(joint) <= 25 or len(joint) < 1:
                raise ValueError(f'Invalid independently scored rank at {panel}/{mid}')
            row = dict(panel=panel, molecule_id=mid, source=source, scaffold=scaffold, joint=rank,
                       protected=arms['protected'], pc_slot=arms['slots'][0], pc_agree_slot=arms['slots'][1],
                       pc_stock_near_slot=arms['slots'][2])
            for arm, slot in zip(ARMS[1:], arms['slots'], strict=True):
                ordered = joint.copy()
                changed_rank = rank
                if slot:
                    if arms['protected'] or not 2 <= slot <= min(5, len(joint)):
                        raise ValueError(f'Invalid swap at {panel}/{mid}')
                    ordered[0], ordered[slot - 1] = ordered[slot - 1], ordered[0]
                    changed_rank = slot if rank == 1 else 1 if rank == slot else rank
                if ordered != arms[arm]:
                    raise ValueError(f'Rank transfer requires exactly the sealed transposition at {panel}/{mid}')
                row[arm] = changed_rank
            rows.append(row)
        all_rows.extend(rows)
        by_panel[panel] = {arm: summary(rows, arm, 'joint') for arm in ARMS}
    prior = json.loads(payload(tmp / 'v3-ranks.json', prior_pin))
    v3_annotation, v3_rows = {}, []
    for panel, rows in prior['panels'].items():
        eligible = []
        for row in rows:
            rank, slot = row['joint'], row['joint_pc_slot']
            if slot and not 2 <= slot <= 5:
                raise ValueError('Archived v3 action was outside the audited band')
            expected = (slot if rank == 1 else 1 if rank == slot else rank) if slot else rank
            if expected != row['joint_pc']:
                raise ValueError('Archived v3 true rank was not an exact transposition')
            initial_slot = row['stock_pc_slot']
            if initial_slot and not 2 <= initial_slot <= 5:
                raise ValueError('Archived stock action was outside the audited band')
            apply = bool(initial_slot and slot)
            eligible.append(dict(panel=panel, **row, joint_pc_stock_near=expected if apply else rank, applied=apply))
        v3_rows.extend(eligible)
        v3_annotation[panel] = dict(swaps=sum(r['applied'] for r in eligible),
                                    prior_rank_file_sha256=prior['source_sha256'],
                                    metric=summary(eligible, 'joint_pc_stock_near', 'joint'))
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    v3_table = out / V3_ROWS
    with v3_table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(v3_rows[0]))
        writer.writeheader()
        writer.writerows(v3_rows)
    dump(out / RESULT, dict(status='scored', by_panel=by_panel, counts=seal['counts'],
                            v3_stock_near_control=v3_annotation, v3_rows_sha256=sha256(v3_table.read_bytes()).hexdigest(),
                            rows_sha256=sha256(table.read_bytes()).hexdigest(), prediction_seal_sha256=pin,
                            scope='Exact rank transfer from independent joint score after verifying every literal '
                                  'transposition. The stock-near criterion was proposed after viewing the v3 outcomes '
                                  'and uses retrospective cohorts. Class1 is untested.'))


def build(out, trace=None, parent=None, pin=None):
    h = run_path(str(HERE.parent / 'virtual_np/build.py'))
    npx_file = REFS / '075-npx-vt-c41-joint-2026-11-28.json'
    npx = json.loads(npx_file.read_bytes())
    if npx['status'] != 'SCORED':
        raise ValueError('Require the independently scored unrestricted joint')
    contents, refs = {}, []
    if parent:
        refs.append(parent)
        control = npx_file.with_suffix('.csv').read_bytes()
        if sha256(control).hexdigest() != npx['result']['rows_sha256']:
            raise ValueError('Original joint rank control changed')
        history = {panel: {} for panel in COUNTS}
        for row in csv.DictReader(StringIO(control.decode())):
            history[row['panel']][row['molecule_id']] = (int(row['joint_unrestricted']), row['source'], row['scaffold'])
        contents['baseline-ranks.json'] = json.dumps(history, separators=(',', ':')).encode()
        hp = sha256(contents['baseline-ranks.json']).hexdigest()
        prior_file = REFS / '075-v80-pc-near-factorial-2026-11-28.json'
        prior = json.loads(prior_file.read_bytes())
        prior_rows = prior_file.with_suffix('.csv').read_bytes()
        if prior['status'] != 'SCORED' or sha256(prior_rows).hexdigest() != prior['result']['rows_sha256']:
            raise ValueError('Original independent v3 score rows changed')
        panels = {}
        for row in csv.DictReader(StringIO(prior_rows.decode())):
            fields = ('joint', 'joint_pc', 'joint_pc_slot', 'stock_pc_slot')
            panels.setdefault(row['panel'], []).append(dict(molecule_id=row['molecule_id'], scaffold=row['scaffold'],
                                                            **{key: int(row[key]) for key in fields}))
        contents['v3-ranks.json'] = json.dumps(dict(panels=panels, source_sha256=sha256(prior_rows).hexdigest()),
                                               separators=(',', ':')).encode()
        vp = sha256(contents['v3-ranks.json']).hexdigest()
        call = f'grade(out,tmp,{parent!r},{pin!r},{hp!r},{vp!r})'
        bodies = (functions(Path(__file__), ['grade']),)
    else:
        configs, _, mb = freeze_inputs(trace)
        configs = {panel: configs[panel] for panel in COUNTS}
        mb_cases = {mid: dict(library=row['library'], slates={k: row['slates'][k] for k in ('stock', 'pc', 'raw_pc')})
                    for mid, row in json.loads(mb).items()}
        reduced = json.dumps(mb_cases, separators=(',', ':'), allow_nan=False).encode()
        contents['mb110-head-only.json'] = reduced
        configs['mb110']['reduced_pin'] = sha256(reduced).hexdigest()
        prior = json.loads((REFS / '075-v80-pc-near-factorial-2026-11-28.json').read_bytes())
        if prior['predict_status'] != 'COMPLETE':
            raise ValueError('Require the independently frozen physical head control')
        p = dict(ref=prior['predict'], seal=prior['prediction_seal_sha256'], pred=prior['prediction_seal']['prediction_sha256'])
        n = dict(ref=npx['predict'], seal=npx['prediction_seal_sha256'], pred=npx['prediction_seal']['prediction_sha256'])
        refs.extend((configs['np60']['trace_ref'], n['ref'], p['ref']))
        call = f'predict(out,tmp,{configs!r},{n!r},{p!r})'
        bodies = (functions(HERE / 'pc_near_factorial.py', ['swap']), functions(Path(__file__), ['predict']))
    source = ('import base64,csv,json,math,random,subprocess,sys,tempfile,zlib\nfrom io import BytesIO\n'
              'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import sha256\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\n'
              'out=Path("/kaggle/working")')
    declarations = '\n'.join(f'{k}={globals()[k]!r}' for k in ('SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'V3_ROWS', 'ARMS', 'COUNTS'))
    helper = functions(HERE / 'npx_head_protection.py', ['payload', 'mounted', 'dump', 'summary'])
    metric = () if parent else (h['METRIC_BOOTSTRAP'], functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function']))
    packed = {name: h['pack'](raw) for name, raw in contents.items()}
    launch = f'''with tempfile.TemporaryDirectory(prefix='npx-pc-head-interaction-') as folder:
    tmp=Path(folder)
    for name,(packed,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(packed))
        if sha256(raw).hexdigest()!=pin:raise ValueError('Frozen data payload differs')
        (tmp/name).write_bytes(raw)
    {call}'''
    code = '\n\n'.join((source, declarations, helper, *metric, *bodies, launch))
    slug = SLUG + ('-score' if parent else '')
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                    kernel_sources=list(dict.fromkeys(refs)), dataset_sources=[] if parent else [h['WHEEL']], competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(code.encode()).hexdigest()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--trace', type=Path)
    cli.add_argument('--parent')
    cli.add_argument('--seal')
    args = cli.parse_args()
    if args.stage == 'predict' and args.trace is None or args.stage == 'grade' and not (args.parent and args.seal):
        cli.error('Require the exact blind MB110 trace or the pinned predecessor')
    print(build(args.out, args.trace, args.parent, args.seal))
