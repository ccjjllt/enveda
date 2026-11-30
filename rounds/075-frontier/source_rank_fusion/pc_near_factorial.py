"""Replay the physical PubChem head on the frozen v80 and VT/C41 slates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import CFG, functions
from source_head_loso_build import COHORTS, E180_LABELS, freeze_inputs


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-pc-near-factorial'
SEAL = 'pc_near_factorial_seal.json'
PREDICTION = 'pc_near_factorial_predictions.json'
RESULT = 'pc_near_factorial_result.json'
ROWS = 'pc_near_factorial_rows.csv'
ARMS = ('stock', 'stock_pc', 'joint', 'joint_pc', 'joint_pc_agree')
COUNTS = {'np60': 60, 'mb110': 110, 'e18057': 57}


def swap(slate, nominee, identify):
    if nominee is None:
        return slate, 0
    keys = list(map(identify, slate))
    if not 1 <= len(keys) <= 25 or None in keys or len(set(keys)) != len(keys):
        raise ValueError('Invalid input candidate roster')
    for slot in range(1, min(5, len(keys))):
        if keys[slot] == nominee:
            updated = slate.copy()
            updated[0], updated[slot] = updated[slot], updated[0]
            return updated, slot + 1
    return slate, 0


def predict(out, tmp, configs, previous, factorial):
    identify = identity_function()
    prior = mounted(previous['ref'].split('/')[1], 'source_head_loso_prediction_seal.json')
    if json.loads(payload(prior, previous['seal']))['prediction_sha256'] != previous['pred']:
        raise ValueError('Source-head prediction does not match its seal')
    decisions = json.loads(payload(prior.with_name('source_head_loso_prediction.json'), previous['pred']))
    predictions, counts = {}, {}
    for panel, cfg in configs.items():
        f = factorial[panel]
        path = mounted(f['ref'].split('/')[1], 'vt_c41_factorial_seal.json')
        recorded = json.loads(payload(path, f['seal']))
        if recorded['prediction_sha256'] != f['pred'] or recorded['new_model_requests'] != 0:
            raise ValueError('VT/C41 prediction differs from its fixed archive')
        base = json.loads(payload(path.with_name('vt_c41_factorial_predictions.json'), f['pred']))[panel]
        raw = (tmp / 'mb110_head_only.json' if panel == 'mb110'
               else mounted(cfg['trace_slug'], 'real_stage_predictions.json'))
        trace = json.loads(payload(raw, cfg.get('reduced_pin', cfg['pred_pin'])))
        old = decisions[panel]
        if (len(base) != COUNTS[panel] or set(base) != set(trace) or set(base) != set(old)
                or cfg['apex']['independently_audited_promotions'] != 0):
            raise ValueError('Roster or original APEX protection cannot be attributed')
        chosen = predictions[panel] = {}
        statistics = counts[panel] = Counter()
        for mid, case in base.items():
            reference, slates = old[mid], trace[mid]['slates']
            stock, joint = case['stock'], case['joint']
            if stock != reference['stock'] or stock != slates['stock'] or len(stock) != len(joint):
                raise ValueError(f'Frozen slate changed at {panel}/{mid}')
            strength = reference['library_max']
            unlocked = isinstance(strength, (int, float)) and math.isfinite(strength) and strength < .825
            if unlocked == reference['locked'] or strength != trace[mid]['library']:
                raise ValueError('Archived reference guard differs')
            pc_head = next((key for s in slates['pc'][:25] if (key := identify(s)) is not None), None)
            raw_head = identify(slates['raw_pc'][0]) if slates['raw_pc'] else None
            nominee = pc_head if unlocked else None
            old_pc, a = swap(stock, nominee, identify)
            if a != reference['bands']['near']['swaps']['pc']:
                raise ValueError(f'Known stock action did not reproduce at {panel}/{mid}')
            new_pc, b = swap(joint, nominee, identify)
            supported, c = swap(joint, nominee if nominee == raw_head else None, identify)
            chosen[mid] = dict(stock=stock, stock_pc=old_pc, joint=joint, joint_pc=new_pc,
                               joint_pc_agree=supported, slots=(a, b, c))
            statistics.update(locked=int(not unlocked), stock_pc=int(bool(a)), joint_pc=int(bool(b)),
                              joint_pc_agree=int(bool(c)))
    pin = dump(out / PREDICTION, predictions)
    dump(out / SEAL, dict(status='sealed', prediction_sha256=pin, panels={p: len(v) for p, v in predictions.items()},
                          source_head=previous, factorial=factorial, counts=counts, new_model_requests=0))


def grade(out, tmp, parent, pin, labels):
    path = mounted(parent.split('/')[1], SEAL)
    seal = json.loads(payload(path, pin))
    if seal['status'] != 'sealed' or seal['new_model_requests'] != 0:
        raise ValueError('Unexpected PC swap experiment')
    cases = json.loads(payload(path.with_name(PREDICTION), seal['prediction_sha256']))
    identify = identity_function()
    summary_by_panel, all_rows = {}, []
    for panel, lists in cases.items():
        label_path, label_pin = labels[panel]
        truth = read_labels(label_path, label_pin, panel, identify)
        if set(truth) != set(lists):
            raise ValueError('Prediction and truth rosters differ')
        rows = []
        for mid, arm_lists in lists.items():
            target = truth[mid]
            row = dict(molecule_id=mid, panel=panel, source=target['source'], scaffold=target['scaffold'])
            for arm in ARMS:
                row[arm] = next((i for i, s in enumerate(arm_lists[arm], 1)
                                 if identity_token(identify(s)) == target['truth']), 0)
            row.update(zip(('stock_pc_slot', 'joint_pc_slot', 'joint_pc_agree_slot'), arm_lists['slots'], strict=True))
            rows.append(row)
        all_rows.extend(rows)
        summary_by_panel[panel] = dict(
            relative_to_stock={arm: summary(rows, arm, 'stock') for arm in ARMS},
            incremental_over_joint={arm: summary(rows, arm, 'joint') for arm in ('joint_pc', 'joint_pc_agree')})
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    dump(out / RESULT, dict(status='scored', by_panel=summary_by_panel, counts=seal['counts'],
                            prediction_seal_sha256=pin, rows_sha256=sha256(table.read_bytes()).hexdigest(),
                            scope='Frozen v80 retrospective queries, selection after viewing the standalone head comparison.'))


def build(out, mb_trace=None, parent=None, pin=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    helper = functions(HERE / 'npx_head_protection.py', ['payload', 'mounted', 'dump', 'summary'])
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function'])
    source = HERE / 'source_head_loso.py'
    contents, refs = {}, []
    if parent:
        refs.extend((parent, E180_LABELS))
        labels = []
        for panel in COHORTS:
            _, label_pin, local, _ = CFG[panel]
            if local:
                raw = local.read_bytes()
                if sha256(raw).hexdigest() != label_pin:
                    raise ValueError(f'Frozen {panel} label bytes differ')
                name = panel + '.parquet'
                contents[name] = raw
                location = f'tmp / {name!r}'
            else:
                location = f'mounted({E180_LABELS.split("/")[1]!r}, "labels.parquet")'
            labels.append(f'{panel!r}: ({location}, {label_pin!r})')
        call = f'grade(out,tmp,{parent!r},{pin!r},{{{", ".join(labels)}}})'
        bodies = (functions(source, ['identity_token', 'read_labels']), functions(Path(__file__), ['grade']))
    else:
        cfg, _, mb_bytes = freeze_inputs(mb_trace)
        mb_cases = {mid: dict(library=row['library'], slates={name: row['slates'][name] for name in ('stock', 'pc', 'raw_pc')})
                    for mid, row in json.loads(mb_bytes).items()}
        mb_record = json.dumps(mb_cases, separators=(',', ':'), allow_nan=False).encode()
        contents['mb110_head_only.json'] = mb_record
        cfg['mb110']['reduced_pin'] = sha256(mb_record).hexdigest()
        for panel in ('np60', 'e18057'):
            refs.append(cfg[panel]['trace_ref'])
        prior = json.loads((REFS / '075-v80-source-head-loso-2026-11-28.json').read_bytes())
        previous = dict(ref=prior['predict'], seal=prior['predict_seal_sha256'],
                        pred=prior['predict_seal']['prediction_sha256'])
        refs.append(previous['ref'])
        factorial = {}
        for panel in COHORTS:
            stem = 'e18057-vt-c41-factorial' if panel == 'e18057' else 'v80-vt-c41-factorial'
            earlier = json.loads((REFS / f'075-{stem}-2026-11-28.json').read_bytes())
            factorial[panel] = dict(ref=earlier['prediction'], seal=earlier['prediction_seal_sha256'],
                                    pred=earlier['prediction_seal']['prediction_sha256'])
            refs.append(earlier['prediction'])
        call = f'predict(out,tmp,{cfg!r},{previous!r},{factorial!r})'
        bodies = (functions(Path(__file__), ['swap', 'predict']),)
    declarations = '\n'.join(f'{k}={globals()[k]!r}' for k in ('SEAL', 'PREDICTION', 'RESULT', 'ROWS', 'ARMS', 'COUNTS'))
    imports = ('import base64,csv,json,math,random,subprocess,sys,tempfile,zlib\nfrom io import BytesIO\n'
               'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import sha256\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\n'
               'out=Path("/kaggle/working")')
    packed = {name: common['pack'](data) for name, data in contents.items()}
    launch = f'''with tempfile.TemporaryDirectory(prefix='pc-near-factorial-') as folder:
    tmp=Path(folder)
    for name,(packed,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(packed))
        if sha256(raw).hexdigest()!=pin:raise ValueError('Frozen data payload differs')
        (tmp/name).write_bytes(raw)
    {call}'''
    code = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'], declarations, helper, identity, *bodies, launch))
    slug = SLUG + ('-score' if parent else '')
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(code)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                kernel_sources=list(dict.fromkeys(refs)), dataset_sources=[common['WHEEL']], competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    return sha256(code.encode()).hexdigest()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--mb-trace', type=Path)
    cli.add_argument('--parent')
    cli.add_argument('--seal')
    args = cli.parse_args()
    if args.stage == 'predict' and args.mb_trace is None or args.stage == 'grade' and not (args.parent and args.seal):
        cli.error('Require the immutable raw trace for predict or its exact archived predecessor for grade')
    print(build(args.out, args.mb_trace, args.parent, args.seal))
