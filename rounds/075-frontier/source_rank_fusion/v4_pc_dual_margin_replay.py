"""Replay the original-stock-near PubChem head swap with archived physical evidence."""

import argparse
import base64
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path
import zlib

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v4-pc-dual-margin'
SEAL = 'v4_pc_dual_margin_seal.json'
PREDICTIONS = 'v4_pc_dual_margin_predictions.json'
RESULT = 'v4_pc_dual_margin_result.json'
ROWS = 'v4_pc_dual_margin_rows.csv'
COUNTS = {'np60': 60, 'mb110': 110}
MODELS = ('ice', 'gl')
ARMS = ('joint', 'stock_near', 'dual_positive', 'normalized_margin')
MIN_SUPPORT = 5
MARGIN = .05
POLICY = (
    'Start with the sealed v4 replay. Nominate only the same C41 head ranked 2–5 in both the original '
    'stock and joint slates; honor the original v4 APEX and 0.825 weak-reference guard. Preserve all '
    'candidates and exchange only the incumbent and challenger. Require exact candidate literals in '
    'both source score maps, the same nonempty ordered native spectra including collision energy, '
    'and strict positive challenger-minus-incumbent scores in both models. A separate preset arm '
    'requires both gaps to reach 0.05 of their within-request 10th-to-90th percentile span on the '
    'same finite literal pool, with at least five literals and a positive span in both models. '
    'No thresholds fitted. Anonymous native artifacts identify accepted scans by full payload SHA-256, '
    'including both original and model energy fields. Original accession IDs are absent from native '
    'scoring requests. NP60 and MB110 are retrospective development panels.'
)


def packed_json(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False) + '\n').encode()


def digest(raw):
    return sha256(raw).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f'Unexpected archive bytes for {path.name}')
    return raw


def mounted(ref, name):
    slug = ref.split('/')[1]
    path, = [p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    return path


def freeze_native(root, scores_root, config):
    seal_path = root / config['seal_name']
    seal = json.loads(checked(seal_path, config['seal_pin']))
    stock_raw = checked(root / 'koushik_stock.csv', seal['hashes']['koushik_stock.csv'])
    reader = csv.DictReader(StringIO(stock_raw.decode()))
    rows = list(reader)
    stock = {row['molecule_id']: row['smiles'].split(';') for row in rows}
    if (seal['status'] != 'sealed' or seal['queries'] != config['cases']
            or seal['native']['provenance_sha256'] != config['provenance_pin']
            or reader.fieldnames != ['molecule_id', 'smiles'] or not len(stock) == len(rows) == config['cases']):
        raise ValueError('Native stock seal and roster differ')
    provenance = json.loads(checked(root / 'final_top5_c41_provenance.json', config['provenance_pin']))
    if set(provenance['library']) != stock.keys():
        raise ValueError('Native reference evidence has a different query roster')
    requests, maps, lanes = {}, {}, {}
    for model in MODELS:
        work = f'{model}_work/'
        names = [work + model + suffix for suffix in ('_in.json', '_out.json', '_out.json.meta.json')]
        paths = [root / names[0], *(scores_root / name for name in names[1:])]
        request, scores, meta = (json.loads(checked(path, provenance['file_sha256'][name]))
                                 for path, name in zip(paths, names, strict=True))
        if meta['status'] not in ('ok', 'budget') or not meta['device'].startswith('cuda'):
            raise ValueError(f'Unexpected original lane state for {model}')
        table = {str(row['mid']): row for row in request}
        if (len(table) != len(request) or not scores.keys() <= table.keys() or not table.keys() <= stock.keys()
                or any(not isinstance(record, dict) or not record.keys() <= set(table[mid]['cands'])
                       for mid, record in scores.items())):
            raise ValueError(f'Unexpected native literal evidence in {model}')
        requests[model], maps[model] = table, scores
        lanes[model] = {name: provenance['file_sha256'][name] for name in names}
    cases = {}
    energy_keys = ('ce_ev', 'ce_orig', 'ce_units', 'instrument', 'adduct', 'mode', 'prec')
    for mid, slate in stock.items():
        a, b = (requests[name].get(mid, {}).get('spectra') for name in MODELS)
        same_scans = bool(a and b and packed_json(a) == packed_json(b))
        cases[mid] = dict(stock=slate, library=provenance['library'][mid],
                          scan_ids=[digest(packed_json(scan)) for scan in a] if same_scans else [],
                          energy_sha256=digest(packed_json([{k: scan.get(k) for k in energy_keys} for scan in a]))
                          if same_scans else None,
                          scores={name: {key: val for key, val in maps[name].get(mid, {}).items()
                                         if type(val) in (int, float) and isfinite(val)} for name in MODELS}
                          if same_scans else {})
    return dict(archive=config, lanes=lanes, rows=cases)


def assess(mid, row, evidence, identify):
    stock = evidence['stock']
    joint, comparator = (row[name] for name in ('joint', 'joint_pc_stock_near'))
    slot = row['slots'][2]
    protected = row['protected']
    if type(protected) is not bool or not 1 <= len(joint) == len(stock) <= 25:
        raise ValueError(f'The original stock or v4 guard differs for {mid}')
    if slot == 0:
        if comparator != joint:
            raise ValueError(f'The nonaction PC comparator changed {mid}')
        return dict(slot=0, reason='protected' if protected else 'not_stock_near')
    library = evidence['library']
    if (protected or type(library) not in (int, float) or not isfinite(library) or library >= .825
            or not 2 <= slot <= min(5, len(joint))):
        raise ValueError(f'The stock-near comparator promoted a protected query {mid}')
    swapped = joint[:]
    swapped[0], swapped[slot-1] = swapped[slot-1], swapped[0]
    nominee = identify(swapped[0])
    if comparator != swapped or nominee is None or nominee not in [identify(s) for s in stock[1:5]]:
        raise ValueError(f'The original comparator did not make exactly the sealed swap for {mid}')
    receipt = dict(slot=slot, reason='missing_common_scans', scans=evidence['scan_ids'],
                   energy_sha256=evidence['energy_sha256'])
    if not evidence['scan_ids']:
        return receipt
    maps = evidence['scores']
    incumbent, challenger = joint[0], swapped[0]
    if any(incumbent not in maps[model] or challenger not in maps[model] for model in MODELS):
        return dict(receipt, reason='missing_finite_literal_pair')
    margins = {model: maps[model][challenger] - maps[model][incumbent] for model in MODELS}
    common = sorted(set.intersection(*(set(maps[model]) for model in MODELS)))
    norms = {}
    if len(common) >= MIN_SUPPORT:
        from numpy import quantile

        for model in MODELS:
            lo, hi = quantile([maps[model][s] for s in common], [.10, .90])
            if hi > lo:
                norms[model] = float(margins[model] / (hi - lo))
    return dict(receipt, reason='paired', gaps=margins, normalized=norms, support=len(common))


def predict(out, config, mb):
    parent = config['prior']
    parent_path = mounted(parent['ref'], 'npx_pc_head_interaction_seal.json')
    seal = json.loads(checked(parent_path, parent['seal']))
    old = json.loads(checked(parent_path.with_name('npx_pc_head_interaction_predictions.json'), parent['pred']))
    if (seal['status'] != 'sealed' or seal['panels'] != COUNTS or seal['prediction_sha256'] != parent['pred']
            or seal['new_model_requests'] != 0 or set(old) != set(COUNTS) or mb['archive'] != config['mb110']):
        raise ValueError('The frozen original stock-near comparator differs')
    path = mounted(config['np60']['ref'], config['np60']['seal_name'])
    archives = {'np60': freeze_native(path.parent, path.parent, config['np60']), 'mb110': mb}
    identify = identity_function()
    predictions, counts = {}, {}
    for panel, prior in old.items():
        archive = archives[panel]['rows']
        if len(prior) != COUNTS[panel] or prior.keys() != archive.keys():
            raise ValueError(f'The physical and prior prediction rosters differ in {panel}')
        choices, tally = {}, Counter()
        predictions[panel] = choices
        for mid, row in sorted(prior.items()):
            decision = assess(mid, row, archive[mid], identify)
            slot = decision['slot']
            paired = decision['reason'] == 'paired'
            dual = paired and all(gap > 0 for gap in decision['gaps'].values())
            normalized = dual and len(decision['normalized']) == len(MODELS) and min(decision['normalized'].values()) >= MARGIN
            joint, swapped = row['joint'], row['joint_pc_stock_near']
            choices[mid] = dict(decision=decision, stock_near_slot=slot, dual_positive_slot=slot if dual else 0,
                                normalized_margin_slot=slot if normalized else 0,
                                joint=joint, stock_near=swapped, dual_positive=swapped if dual else joint,
                                normalized_margin=swapped if normalized else joint)
            tally[decision['reason']] += 1
            tally.update(stock_near=bool(slot), dual_positive=dual, normalized_margin=normalized)
        if tally['stock_near'] != seal['counts'][panel]['joint_pc_stock_near']:
            raise ValueError(f'The archived comparator action count differs for {panel}')
        counts[panel] = dict(tally)
    raw = packed_json(predictions)
    (out / PREDICTIONS).write_bytes(raw)
    output = dict(status='sealed', cases=sum(COUNTS.values()), panels=COUNTS, policy=POLICY, inputs=config,
                  new_model_requests=0, predictions_sha256=digest(raw), decisions=counts,
                  lane_pins={panel: archive['lanes'] for panel, archive in archives.items()})
    (out / SEAL).write_bytes(packed_json(output))
    print(json.dumps(counts), flush=True)


def grade(out, prior, parent_ref, parent_pin, ranks, rank_pin):
    path = mounted(parent_ref, SEAL)
    seal = json.loads(checked(path, parent_pin))
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal['predictions_sha256']))
    if (seal['status'] != 'sealed' or seal['panels'] != COUNTS or seal['cases'] != sum(COUNTS.values())
            or seal['policy'] != POLICY or seal['inputs']['prior'] != prior or seal['new_model_requests'] != 0
            or digest(ranks) != rank_pin):
        raise ValueError('The independently graded parent changed')
    for panel, rows in predictions.items():
        if isinstance(rows, list):
            if (parent_ref != f'jiyujia/{SLUG}/2' or len(rows) != 2 or not isinstance(rows[0], dict)
                    or rows[1] != seal['decisions'][panel]):
                raise ValueError(f'Unexpected archived prediction wrapper in {panel}')
            predictions[panel] = rows[0]
    controls = list(csv.DictReader(StringIO(ranks.decode())))
    if len(controls) != seal['cases'] or len({(r['panel'], r['molecule_id']) for r in controls}) != len(controls):
        raise ValueError('Repeated or missing held score rows')
    rows, by_panel = [], defaultdict(list)
    for control in controls:
        panel, mid = (control[name] for name in ('panel', 'molecule_id'))
        item = predictions[panel][mid]
        original_rank = int(control['joint'])
        pc_slot = int(control['pc_stock_near_slot'])
        if item['stock_near_slot'] != pc_slot or not 0 <= original_rank <= len(item['joint']):
            raise ValueError(f'Historical independently scored comparator differs for {mid}')
        row = dict(panel=panel, molecule_id=mid, source=control['source'], scaffold=control['scaffold'],
                   joint=original_rank, reason=item['decision']['reason'])
        for arm in ARMS[1:]:
            new = item['joint'][:]
            slot = item[arm + '_slot']
            if slot:
                if slot != pc_slot or not 2 <= slot <= len(new):
                    raise ValueError(f'{arm} exceeds the frozen swap budget at {mid}')
                new[0], new[slot-1] = new[slot-1], new[0]
            if new != item[arm]:
                raise ValueError(f'{arm} did not perform the sealed literal swap at {mid}')
            row[arm + '_slot'] = slot
            row[arm] = slot if slot and original_rank == 1 else 1 if slot and original_rank == slot else original_rank
        if row['stock_near'] != int(control['joint_pc_stock_near']):
            raise ValueError(f'The historical true-rank control differs for {mid}')
        rows.append(row)
        by_panel[panel].append(row)

    def measures(group):
        result = {}
        for arm in ARMS:
            result[arm] = summary(group, arm, 'joint')
            if arm != 'joint':
                result[arm]['actions'] = sum(bool(row[arm + '_slot']) for row in group)
        return result

    panels = {}
    for panel, group in by_panel.items():
        if len(group) != COUNTS[panel] or {r['molecule_id'] for r in group} != predictions[panel].keys():
            raise ValueError(f'Unmatched independent rows in {panel}')
        sources = defaultdict(list)
        for row in group:
            sources[row['source']].append(row)
        panels[panel] = dict(overall=measures(group), by_source={source: measures(items) for source, items in sources.items()})
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', cases=len(rows), policy=POLICY, prediction_seal_sha256=parent_pin,
                  rows_sha256=digest(table.read_bytes()), control_rows_sha256=rank_pin, by_panel=panels)
    (out / RESULT).write_bytes(packed_json(result))
    print(json.dumps({panel: value['overall'] for panel, value in panels.items()}), flush=True)


def build(stage, out, mb_archive=None, mb_scores=None, predict_ref=None, predict_pin=None):
    controls = REFS / '075-npx-pc-head-interaction-2026-11-29.json'
    record = json.loads(controls.read_bytes())
    if record['status'] != 'SCORED' or record['result']['prediction_seal_sha256'] != record['prediction_seal_sha256']:
        raise ValueError('Require the independently graded archived stock-near comparator')
    prior = dict(ref=record['predict'], seal=record['prediction_seal_sha256'], pred=record['prediction_seal']['prediction_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    imports = ('import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
               'from hashlib import sha256\nfrom functools import lru_cache\nfrom io import StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    shared = functions(Path(__file__), ['packed_json', 'digest', 'checked', 'mounted'])
    constants = ('SLUG', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'COUNTS', 'MODELS', 'ARMS', 'MIN_SUPPORT', 'MARGIN', 'POLICY')
    declarations = '\n'.join(f'{name}={globals()[name]!r}' for name in constants)
    if stage == 'predict':
        if mb_archive is None or mb_scores is None:
            raise ValueError('Provide the archived MB110 requests/provenance and native score files')
        official = {panel: json.loads((REFS / f'075-0511-{panel}-native-top5-2026-11-28.json').read_bytes()) for panel in COUNTS}
        config = {'prior': prior}
        for panel, receipt in official.items():
            if receipt['gpu_status'] != 'COMPLETE':
                raise ValueError(f'Native score archive is still open for {panel}')
            config[panel] = dict(ref=receipt['gpu_notebook'], cases=COUNTS[panel], seal_name=panel+'_koushik_seal.json',
                                 provenance_pin=receipt['gpu_receipt']['native']['provenance_sha256'])
        config['np60']['seal_pin'] = json.loads((REFS / '075-np60-main-head-consensus-2026-11-28.json').read_bytes())['parent_seal_sha256']
        config['mb110']['seal_pin'] = '456188fddd5d2a0a2b416076491bcf88d236cb5c6c696d6800f08026d1696e9b'
        compact = packed_json(freeze_native(mb_archive, mb_scores, config['mb110']))
        script = [common['METRIC_BOOTSTRAP'],
                  functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function']),
                  functions(Path(__file__), ['freeze_native', 'assess', 'predict'])]
        call = f'predict(out,{config!r},json.loads(raw))'
        mounts = [prior['ref'], config['np60']['ref']]
        datasets = [common['WHEEL']+'/1']
    else:
        if (not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', predict_ref or '')
                or not re.fullmatch(r'[0-9a-f]{64}', predict_pin or '')):
            raise ValueError('Provide the exact blind prediction ref and seal SHA-256')
        compact = checked(controls.with_suffix('.csv'), record['result']['rows_sha256'])
        script = [functions(HERE/'npx_head_protection.py', ['summary']), functions(Path(__file__), ['grade'])]
        call = f'grade(out,{prior!r},{predict_ref!r},{predict_pin!r},raw,{digest(compact)!r})'
        mounts, datasets = [predict_ref], []
    compressed = base64.b64encode(zlib.compress(compact, 9)).decode()
    load = f'raw=zlib.decompress(base64.b64decode({compressed!r}))\nif digest(raw)!={digest(compact)!r}: raise ValueError("Packed input changed")'
    source = '\n\n'.join([imports, declarations, shared, *script, load, call]) + '\n'
    slug = SLUG + ('-score' if stage == 'grade' else '')
    compile(source, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out/'run.py').write_text(source)
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                    kernel_sources=mounts, dataset_sources=datasets, competition_sources=[], docker_image=common['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return dict(ref=metadata['id'], runtime_sha256=digest(source.encode()), bytes=len(source.encode()), mounts=mounts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--mb-archive', type=Path)
    cli.add_argument('--mb-scores', type=Path)
    cli.add_argument('--predict-ref')
    cli.add_argument('--predict-pin')
    args = cli.parse_args()
    print(json.dumps(build(args.stage, args.out, args.mb_archive, args.mb_scores, args.predict_ref, args.predict_pin)))
