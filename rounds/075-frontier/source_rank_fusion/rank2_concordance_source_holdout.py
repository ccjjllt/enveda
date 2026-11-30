"""Replicate the fixed rank-two concordance rule on one omitted acquisition source at a time."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions
import riken_rank2_concordance as concordance
import v4_pc_dual_margin_replay as dual


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-rank2-concordance-source-holdout'
SCORE_SLUG = 'enveda-075-rank2-concordance-source-score'
SEAL = 'rank2_concordance_source_holdout_seal.json'
PRED = 'rank2_concordance_source_holdout_predictions.json'
RESULT = 'rank2_concordance_source_holdout_result.json'
ROWS = 'rank2_concordance_source_holdout_rows.csv'
ARMS = ('fixed_05', 'source_held', 'matched_permutation')
POLICY = ('Freeze the archived v4 ranks 1 and 2, the weak-library protection and the original native model scores. '
          'Use the RIKEN 5% dual finite margin and peer Kendall rule. For each omitted acquisition source use the median '
          'of the other source medians with the exact RIKEN coverage requirements. Join Eawag across both panels. '
          'Permute concordance within the same source and nomination group to preserve the number of actions. '
          'Only the independent score stage sees original v4 outcome ranks.')


def source_name(value):
    return 'Eawag' if value == 'MassBank_Eawag' else value


def predict_rank2_sources(pins, source_by_panel):
    identify = identity_function()
    original, choices = exact_records(pins['development'], DEV_SEAL, DEV_PRED)
    if original['cases'] != 170 or original['panels'] != PANEL_CASES:
        raise ValueError('Different original label-free development archive')
    rows, values = {}, defaultdict(list)
    for panel, n in PANEL_CASES.items():
        selected = choices[panel]
        if (not isinstance(selected, list) or len(selected) != 2 or not isinstance(selected[0], dict)
                or selected[1] != original['decisions'][panel]):
            raise ValueError(f'Unexpected exact prediction wrapper in {panel}')
        selected = selected[0]
        config = original['inputs'][panel]
        root = find_mounted(config['seal_name'], config['ref'].split('/')[1]).parent
        archive = freeze_native(root, root, config)
        sources = source_by_panel[panel]
        if (len(selected) != n or not selected.keys() == archive['rows'].keys() == sources.keys()
                or archive['lanes'] != original['lane_pins'][panel]):
            raise ValueError(f'Archived lane digests or anonymous roster changed in {panel}')
        for mid, row in sorted(selected.items()):
            evidence = archive['rows'][mid]
            library = evidence['library']
            protected = (row['decision']['reason'] == 'protected' or type(library) not in (int, float)
                         or not isfinite(library) or library >= .825)
            q = case_evidence(row['joint'], protected, bool(evidence['scan_ids']),
                              *(evidence['scores'].get(model, {}) for model in MODELS), identify)
            source = sources[mid]
            if q['concordance'] is not None:
                values[source].append(q['concordance'])
            branch = 'c41_stock_near' if row['stock_near_slot'] == 2 else 'other'
            rows[panel + '/' + mid] = dict(q, panel=panel, molecule_id=mid, source=source, branch=branch)
    medians = {source: dict(pairs=len(group), median=median(group)) for source, group in sorted(values.items())}
    thresholds = {}
    for source in sorted({q['source'] for q in rows.values()}):
        groups = [g for k, g in medians.items() if k != source and g['pairs'] >= MIN_SOURCE]
        thresholds[source] = (median([g['median'] for g in groups])
                              if len(groups) >= 2 and sum(g['pairs'] for g in groups) >= MIN_DEVELOPMENT else None)
    blocks = defaultdict(list)
    for key, q in rows.items():
        cut, value = thresholds[q['source']], q['concordance']
        q['eligible_permutation'] = q['fixed_05'] and value is not None and cut is not None
        q['source_held'] = q['eligible_permutation'] and value >= cut
        q['matched_permutation'] = False
        if q['eligible_permutation']:
            blocks[q['source'], q['branch']].append(key)
    rng = Random(SEED)
    for (source, _), ids in sorted(blocks.items()):
        values = [rows[key]['concordance'] for key in ids]
        rng.shuffle(values)
        for key, value in zip(ids, values, strict=True):
            rows[key]['matched_permutation'] = value >= thresholds[source]
        if sum(rows[k]['source_held'] for k in ids) != sum(rows[k]['matched_permutation'] for k in ids):
            raise ValueError('Blocked permutation changed the action budget')
    out.mkdir(parents=True, exist_ok=True)
    payload = write_json(out / PRED, rows)
    write_json(out / SEAL, dict(status='sealed', cases=len(rows), policy=POLICY, pins=pins, no_labels=True,
                               competition_submission=False, new_model_requests=0, source_medians=medians,
                               thresholds=thresholds, predictions_sha256=payload,
                               actions={arm: sum(q[arm] for q in rows.values()) for arm in ARMS}))


def grade_rank2_sources(pins):
    ref, pin = pins['prediction']
    path = find_mounted(SEAL, ref.split('/')[1])
    seal = checked_json(path, pin)
    choices = checked_json(path.with_name(PRED), seal['predictions_sha256'])
    prior_ref, prior_pin = pins['grade']
    path = find_mounted(PREV_RESULT, prior_ref.split('/')[1])
    prior = checked_json(path, prior_pin)
    raw = read_bound(path.with_name(PREV_ROWS), prior['rows_sha256'])
    original = list(csv.DictReader(StringIO(raw.decode())))
    if (seal['status'] != 'sealed' or seal['cases'] != 170 or not seal['no_labels'] or seal['new_model_requests'] != 0
            or seal['policy'] != POLICY or seal['competition_submission'] is not False
            or len(original) != len(choices) or prior['status'] != 'scored'
            or prior['prediction_seal_sha256'] != seal['pins']['development'][1]
            or prior['rows_sha256'] != seal['pins']['source_rows_sha256']
            or set(choices) != {r['panel'] + '/' + r['molecule_id'] for r in original}):
        raise ValueError('Original score or independently sealed rank-two decisions changed')
    rows = []
    for base in original:
        q = choices[base['panel'] + '/' + base['molecule_id']]
        if (q['source'] != source_name(base['source']) or q['protected'] and any(q[a] for a in ARMS)
                or (not q['same_formula'] and any(q[a] for a in ARMS))
                or any(q[a] and not q['eligible_permutation'] for a in ARMS[1:])):
            raise ValueError('A query escaped the original source, structural or protection boundary')
        rank = int(base['joint'])
        row = dict(panel=base['panel'], source=q['source'], molecule_id=q['molecule_id'], scaffold=base['scaffold'],
                   branch=q['branch'], protected=q['protected'], status=q['status'], peers=q['peers'], tau=q['concordance'],
                   joint=rank, original_B=int(base['normalized_margin']))
        for arm in ARMS:
            row[arm] = 3 - rank if q[arm] and rank in (1, 2) else rank
            row[arm + '_action'] = q[arm]
        rows.append(row)
    if any(sum(r[a + '_action'] for r in rows) != seal['actions'][a] for a in ARMS):
        raise ValueError('Action census does not match prediction seal')
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    grouped = {'all': rows}
    grouped.update({s: [r for r in rows if r['source'] == s] for s in sorted({r['source'] for r in rows})})
    result = dict(status='scored', cases=len(rows), prediction_ref=ref, prediction_seal_sha256=pin, policy=POLICY,
                  thresholds=seal['thresholds'], source_medians=seal['source_medians'], actions=seal['actions'],
                  cohorts={source: {arm: summary(group, arm, 'joint') for arm in ('joint', 'original_B', *ARMS)}
                           for source, group in grouped.items()}, rows_sha256=sha256(table.read_bytes()).hexdigest(),
                  competition_submission=False, new_model_requests=0)
    write_json(out / RESULT, result)
    print(json.dumps(result['actions']), flush=True)


def build(out, prediction_pin, prediction_version=1):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    dev = json.loads((REFS / '075-v4-pc-dual-margin-2026-11-29.json').read_bytes())
    if dev['status'] != 'VERIFIED' or dev['predict_ref'] != 'jiyujia/enveda-075-v4-pc-dual-margin/2':
        raise ValueError('The exact development prediction and score must be verified')
    constants = {name: globals()[name] for name in ('SEAL', 'PRED', 'RESULT', 'ROWS', 'ARMS', 'POLICY')}
    constants.update({name: getattr(concordance, name) for name in ('MIN_PEERS', 'MIN_DEVELOPMENT', 'MIN_SOURCE', 'SEED')})
    constants.update(PANEL_CASES=dual.COUNTS, MODELS=dual.MODELS, MARGIN=dual.MARGIN, MIN_SUPPORT=dual.MIN_SUPPORT,
                     DEV_SEAL=dual.SEAL, DEV_PRED=dual.PREDICTIONS, PREV_RESULT=dual.RESULT, PREV_ROWS=dual.ROWS)
    imports = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\nfrom random import Random\nfrom statistics import median\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    file_helpers = functions(HERE.parent / 'library_support/riken_fp_uniq.py', ('digest', 'mounted', 'checked', 'write_json'))
    shared = [file_helpers.replace('def mounted(', 'def find_mounted(', 1),
              'def read_bound(path,pin):\n    return checked(path,pin).read_bytes()\n\n'
              'def digest_bytes(raw):\n    return sha256(raw).hexdigest()',
              functions(HERE / 'pc_guard_blind_score.py', ('checked_json',))]
    if prediction_pin is None:
        raw = (REFS / dev['rows']).read_bytes()
        if sha256(raw).hexdigest() != dev['result']['rows_sha256']:
            raise ValueError('The source roster bytes differ from the original scored archive')
        sources = {panel: {} for panel in dual.COUNTS}
        for row in csv.DictReader(StringIO(raw.decode())):
            sources[row['panel']][row['molecule_id']] = source_name(row['source'])
        if {panel: len(value) for panel, value in sources.items()} != dual.COUNTS:
            raise ValueError('The expected source-only roster is incomplete')
        pins = dict(development=(dev['predict_ref'], dev['prediction_seal_sha256']), source_rows_sha256=sha256(raw).hexdigest())
        lanes = functions(HERE / 'v4_pc_dual_margin_replay.py', ('packed_json', 'freeze_native'))
        lanes = lanes.replace('checked(', 'read_bound(').replace('digest(packed_json(', 'digest_bytes(packed_json(')
        stages = [common['METRIC_BOOTSTRAP'], lanes, functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                  *(getsource(f) for f in (concordance.neutral_formula, concordance.case_evidence, concordance.exact_records,
                                           predict_rank2_sources)), f'predict_rank2_sources({pins!r}, {sources!r})']
        slug, mounts, datasets = SLUG, [dev['predict_ref'], *(dev['prediction']['inputs'][p]['ref'] for p in dual.COUNTS)], [common['WHEEL'] + '/1']
    else:
        if not re.fullmatch('[a-f0-9]{64}', prediction_pin):
            raise ValueError('Use exact independent blind seal SHA256')
        ref = f'jiyujia/{SLUG}/{prediction_version}'
        pins = dict(prediction=(ref, prediction_pin), grade=(dev['grade_ref'], dev['result_sha256']))
        stages = [functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(source_name),
                  getsource(grade_rank2_sources), f'grade_rank2_sources({pins!r})']
        slug, mounts, datasets = SCORE_SLUG, [ref, dev['grade_ref']], []
    code = '\n\n'.join((imports, *(f'{k} = {v!r}' for k, v in constants.items()), *shared, *stages)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    version = prediction_version if prediction_pin is None else 1
    return dict(ref=f"{meta['id']}/{version}", mounts=mounts, runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--prediction-pin')
    cli.add_argument('--prediction-version', type=int, choices=range(1, 1000), default=1, metavar='VERSION')
    print(json.dumps(build(**vars(cli.parse_args()))))
