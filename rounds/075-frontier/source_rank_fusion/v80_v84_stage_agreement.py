"""Replay the public V84 tail rule on sealed v80 stocks, then grade the permutation."""

import argparse
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from math import log
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
PUBLIC = 'yunlong/casmi26-v84-t509-agree-public/2'
SLUG = 'enveda-075-v80-v84-stage-agreement'
STOCK = 'koushik_stock.csv'
STAGES = ('variants/submission_CUSTOM.csv', 'submission_before_rr8.csv',
          'submission_pre_apex_extlib.csv', 'submission_before_vt.csv')
VT = 'vt_lists.json'
RANKS = 'real_stage_rows.csv'
SEAL = 'v84_stage_agreement_seal.json'
PLAN = 'v84_stage_agreement_positions.json'
REPORT = 'v84_stage_agreement_score.json'
PANELS = {'jiyujia': {'np60': 60, 'e18057': 57}, 'ccjjllt': {'mb110': 110}}
ARMS = ('vote', 'rollback', 'pre_vt_rank_only', 'joint')
POLICY = (
    'Replay the published V84 tail rule on the existing exact v80 stocks as a transfer. Read literal SMILES '
    'positions from the author-named CUSTOM, pre-RR8, pre-APEX, pre-VT and virtual lists. Require at least four '
    'stock candidates and two available channels per row and at least 20 eligible rows per panel. The vote adds '
    '0.5 to -1.5 log rank for at least two top-three positions. Rollback restores at most three supported '
    'candidates from pre-VT ranks up to 12 after a drop of more than three positions. Compare vote alone, '
    'vote-gated rollback alone, rollback with the same thresholds and no vote, and the author joint rule. '
    'Clamp a return to the old first place to rank two because the source implementation can otherwise '
    'overwrite its claimed first-place protection. Every arm preserves the first position and stock multiset. No model requests.'
)


def read_pin(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Frozen file differs: {path.name}')
    return raw


def mounted(inputs, ref, name):
    _, slug, _ = ref.split('/')
    matches = {p.resolve() for p in inputs.rglob(Path(name).name)
               if slug in p.parts and p.as_posix().endswith('/' + name)}
    if len(matches) != 1:
        raise ValueError(f'Expected one exact mounted file: {ref}/{name}')
    return matches.pop()


def orders(raw):
    rows = csv.DictReader(StringIO(raw.decode()))
    if rows.fieldnames != ['molecule_id', 'smiles']:
        raise ValueError('Archived candidate list columns changed')
    result = {}
    for row in rows:
        mid = row['molecule_id']
        if not mid or mid in result:
            raise ValueError('Invalid archived candidate-list roster')
        result[mid] = [item for item in row['smiles'].split(';') if item]
    return result


def positions(order):
    return {literal: rank for rank, literal in enumerate(order, 1)}


def virtual_positions(raw):
    table = json.loads(raw)
    if not isinstance(table, dict):
        raise ValueError('Expected the archived dictionary of virtual lists')
    result = {}
    for mid, value in table.items():
        literals = value.get('smiles') if isinstance(value, dict) else value
        if isinstance(literals, list):
            if any(not isinstance(item, str) for item in literals):
                raise ValueError('Virtual list contains a nonliteral item')
            result[mid] = positions(literals)
    return result


def restore(base, stock, before, support):
    result = list(base)
    for _ in range(3):
        for index, slot in enumerate(result[1:], 1):
            rank = before.get(stock[slot])
            if rank and rank <= 12 and support[slot] and index + 1 > rank + 3:
                result.insert(max(1, rank - 1), result.pop(index))
                break
        else:
            break
    return result


def prediction(stock, channels, before):
    base = list(range(len(stock)))
    if len(stock) < 4 or len(channels) < 2:
        return dict.fromkeys(ARMS, base), False
    support = [sum(1 for stage in channels if 1 <= stage.get(literal, 999) <= 3) >= 2 for literal in stock]
    voted = [0, *sorted(base[1:], key=lambda slot: 1.5 * log(slot + 1) - 0.5 * support[slot])]
    return dict(vote=voted, rollback=restore(base, stock, before, support),
                pre_vt_rank_only=restore(base, stock, before, [True] * len(stock)),
                joint=restore(voted, stock, before, support)), True


def equivalence(stock, identify):
    representatives = {}
    result = []
    for index, literal in enumerate(stock):
        key = identify(literal)
        result.append(representatives.setdefault(key, index) if key is not None else index)
    return result


def checked_permutation(order, width):
    if len(order) != width or order[0] != 0 or sorted(order) != list(range(width)):
        raise ValueError('An arm changed the original first position or candidate multiset')


def write(out, name, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    (out / name).write_bytes(raw)
    return sha256(raw).hexdigest()


def blind(inputs, out, specs):
    if any(inputs.rglob(RANKS)) or any(inputs.rglob('labels.parquet')):
        raise ValueError('The replay cannot mount the detached rankings or truth')
    identify = identity_function()
    panels, stats = {}, {}
    for panel, spec in specs.items():
        seal = mounted(inputs, spec['archive'], spec['archive_seal'])
        record = json.loads(read_pin(seal, spec['archive_sha256']))
        if record['status'] != 'sealed' or record.get('queries', record.get('molecules')) != spec['cases']:
            raise ValueError('Unexpected stock archive seal')
        raw = {name: read_pin(seal.parent / name, pin) for name, pin in spec['files'].items()}
        stock = orders(raw[STOCK])
        source_lists = [orders(raw[name]) for name in STAGES]
        vt = virtual_positions(raw[VT])
        if len(stock) != spec['cases'] or any(table.keys() != stock.keys() for table in source_lists) or not vt.keys() <= stock.keys():
            raise ValueError('The author-named stages do not cover the sealed stock roster')
        rows, eligible, repeated, pre_vt_head_dropped = {}, 0, 0, 0
        for mid, row in stock.items():
            if not 1 <= len(row) <= 25:
                raise ValueError('Expected the original bounded terminal width')
            lookups = [positions(table[mid]) for table in source_lists]
            channels = [stage for stage in lookups if stage]
            if mid in vt:
                channels.append(vt[mid])
            arms, valid = prediction(row, channels, lookups[-1])
            eligible += valid
            repeated += valid and len({tuple(sorted(stage.items())) for stage in channels}) < len(channels)
            pre_vt_head_dropped += valid and any(lookups[-1].get(literal) == 1 for literal in row[4:])
            rows[mid] = dict(eligible=valid, eq=equivalence(row, identify), arms=arms)
        if eligible < 20:
            for row in rows.values():
                row['arms'] = dict.fromkeys(ARMS, list(range(len(row['eq']))))
        changes = dict.fromkeys(ARMS, 0)
        for row in rows.values():
            width = len(row['eq'])
            for arm, order in row['arms'].items():
                checked_permutation(order, width)
                changes[arm] += order != list(range(width))
        panels[panel] = rows
        stats[panel] = dict(cases=len(stock), vt_rows=len(vt), usable=eligible, repeated_stage_map=repeated,
                            pre_vt_head_dropped_past_four=pre_vt_head_dropped,
                            author_global_gate=eligible >= 20, changed_lists=changes,
                            archive=spec['archive'], archive_sha256=spec['archive_sha256'], source_sha256=spec['files'])
    plan = write(out, PLAN, panels)
    summary = dict(status='sealed', public_source=PUBLIC, policy=POLICY, cases=sum(len(rows) for rows in panels.values()),
                   competition_submission=False, no_labels=True, new_model_requests=0, plan_sha256=plan, panels=stats)
    write(out, SEAL, summary)
    print(json.dumps(summary), flush=True)


def result_stats(rows, arm, reference):
    import numpy as np

    def reciprocal(rank):
        return 1 / rank if rank else 0

    changes = defaultdict(list)
    for row in rows:
        changes[row['scaffold']].append(reciprocal(row[arm]) - reciprocal(row[reference]))
    sums = np.array([sum(group) for group in changes.values()])
    sizes = np.array([len(group) for group in changes.values()])
    draw = np.random.default_rng(20261130).integers(0, len(sums), (4000, len(sums)))
    interval = np.quantile(sums[draw].sum(1) / sizes[draw].sum(1), [.025, .975]).tolist()
    return dict(cases=len(rows), scaffold_groups=len(sums), mrr25=sum(reciprocal(row[arm]) for row in rows) / len(rows),
                delta_mrr25=float(sums.sum()) / len(rows), paired_scaffold_ci95=interval,
                changed_ranks=sum(row[arm] != row[reference] for row in rows),
                cutoffs={k: dict(count=sum(0 < row[arm] <= k for row in rows),
                                 gained=sum(0 < row[arm] <= k and not 0 < row[reference] <= k for row in rows),
                                 lost=sum(0 < row[reference] <= k and not 0 < row[arm] <= k for row in rows))
                         for k in (1, 5, 25)})


def grade(inputs, out, specs, blind_ref, blind_pin):
    seal_path = mounted(inputs, blind_ref, SEAL)
    seal = json.loads(read_pin(seal_path, blind_pin))
    if (seal['status'], seal['public_source'], seal['policy'], seal['no_labels'], seal['new_model_requests'],
            seal['competition_submission']) != ('sealed', PUBLIC, POLICY, True, 0, False):
        raise ValueError('The author-rule blind seal differs')
    plans = json.loads(read_pin(seal_path.with_name(PLAN), seal['plan_sha256']))
    if plans.keys() != specs.keys() or seal['panels'].keys() != specs.keys() or seal['cases'] != sum(s['cases'] for s in specs.values()):
        raise ValueError('The sealed panel selection changed')
    result = {}
    for panel, spec in specs.items():
        plans_for_panel = plans[panel]
        provenance = seal['panels'][panel]
        if (provenance['archive'], provenance['archive_sha256'], provenance['source_sha256']) != (
                spec['archive'], spec['archive_sha256'], spec['files']):
            raise ValueError('Detached rank audit and blind archive do not match')
        payload = read_pin(mounted(inputs, spec['ranks_ref'], RANKS), spec['ranks_sha256'])
        reader = csv.DictReader(StringIO(payload.decode()))
        ranks = list(reader)
        if len(ranks) != spec['cases'] or {r['molecule_id'] for r in ranks} != plans_for_panel.keys():
            raise ValueError('The separately verified rank roster changed')
        rows = []
        for known in ranks:
            mid = known['molecule_id']
            choice = plans_for_panel[mid]
            width = len(choice['eq'])
            stock = int(known['stock'])
            if not 0 <= stock <= width <= 25 or set(choice['arms']) != set(ARMS):
                raise ValueError('Invalid sealed position or original truth rank')
            eq = choice['eq']
            if stock and eq[stock - 1] != stock - 1:
                raise ValueError('The stock rank is not the first official-equivalent position')
            row = dict(stock=stock, scaffold=known['scaffold'] or mid, source=known['source'])
            for arm, order in choice['arms'].items():
                checked_permutation(order, width)
                row[arm] = next(i for i, slot in enumerate(order, 1) if eq[slot] == stock - 1) if stock else 0
                if (row[arm] == 1) != (stock == 1) or bool(row[arm]) != bool(stock):
                    raise ValueError('A tail permutation changed first place or top-25 coverage')
            rows.append(row)
        stock = result_stats(rows, 'stock', 'stock')
        if abs(stock['mrr25'] - spec['stock_mrr']) > 1e-12 or any(
                stock['cutoffs'][k]['count'] != spec['stock_cutoffs'][k] for k in (1, 5, 25)):
            raise ValueError('Original truth metrics differ from the sealed independent scores')
        groups = {'all': rows}
        for source in sorted({row['source'] for row in rows}):
            group = [row for row in rows if row['source'] == source]
            if len(group) != len(rows):
                groups['source:' + source] = group
        result[panel] = dict(blind=provenance, original_rank_count=len(rows),
                             groups={name: {**{arm: result_stats(group, arm, 'stock') for arm in ('stock', *ARMS)},
                                            'joint_vs_rank_only': result_stats(group, 'joint', 'pre_vt_rank_only'),
                                            'rollback_vs_rank_only': result_stats(group, 'rollback', 'pre_vt_rank_only')}
                                     for name, group in groups.items()})
    report = dict(status='scored', cases=seal['cases'], original_rank_parity=seal['cases'], no_individual_rows=True,
                  competition_submission=False, new_model_requests=0, public_source=PUBLIC, policy=POLICY,
                  blind_seal_sha256=blind_pin, panels=result)
    write(out, REPORT, report)
    print(json.dumps(report), flush=True)


def configs(owner):
    result = {}
    for panel, count in PANELS[owner].items():
        prior = json.loads((REFS / f'075-{panel}-real-stage-replay-2026-11-28.json').read_bytes())
        route = json.loads((REFS / f'075-{panel}-vt-apex-route-2026-11-28.json').read_bytes())
        evidence = prior['result']['blind']
        vts = route['prediction_seal']
        hashes = evidence['source_files']
        if (prior['status'] != 'SCORED' or evidence['gpu_sha256'] != vts['original_gpu_seal_sha256']
                or any(ref.split('/')[0] != owner or not ref.endswith('/1') for ref in (route['parent'], prior['ref']))
                or any(hashes[path] != vts['input_sha256'][path] for path in (STOCK, *STAGES[-2:]))):
            raise ValueError('Expected same-owner rank and stage receipts from one exact immutable archive')
        files = {name: hashes[name] for name in (STOCK, *STAGES)}
        files[VT] = vts['input_sha256'][VT]
        stock = prior['result']['stage_metrics']['stock']
        result[panel] = dict(archive=route['parent'], archive_sha256=evidence['gpu_sha256'], cases=count, files=files,
                             archive_seal='e180_confirm_seal.json' if panel == 'e18057' else panel + '_koushik_seal.json',
                             ranks_ref=prior['ref'], ranks_sha256=prior['result']['per_query_sha256'],
                             stock_mrr=stock['mrr25'], stock_cutoffs={k: stock[f'top{k}']['count'] for k in (1, 5, 25)})
    return result


def build(stage, owner, out, blind_pin):
    shared = run_path(str(HERE.parent / 'virtual_np/build.py'))
    specs = configs(owner)
    constants = {k: globals()[k] for k in ('PUBLIC', 'STOCK', 'STAGES', 'VT', 'RANKS', 'SEAL', 'PLAN', 'REPORT', 'ARMS', 'POLICY')}
    blind_ref = f'{owner}/{SLUG}/1'
    common = (read_pin, mounted, checked_permutation, write)
    paths = 'inputs, Path("/kaggle/working")'
    if stage == 'blind':
        excluded = {'ranks_ref', 'ranks_sha256', 'stock_mrr', 'stock_cutoffs'}
        roster = {panel: {k: v for k, v in row.items() if k not in excluded} for panel, row in specs.items()}
        helpers = (*common, orders, positions, virtual_positions, restore, prediction, equivalence, blind)
        identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
        recipe = (shared['METRIC_BOOTSTRAP'], identity, *(getsource(fn) for fn in helpers), f'blind({paths}, {roster!r})')
        mounts, datasets = [spec['archive'] for spec in specs.values()], [shared['WHEEL'] + '/1']
        slug, outputs = SLUG, (SEAL, PLAN)
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Detached scoring requires the actual completed blind seal SHA-256')
        helpers = (*common, result_stats, grade)
        recipe = (*(getsource(fn) for fn in helpers), f'grade({paths}, {specs!r}, {blind_ref!r}, {blind_pin!r})')
        mounts, datasets = [blind_ref, *(spec['ranks_ref'] for spec in specs.values())], []
        slug, outputs = SLUG + '-score', (REPORT,)
    imports = ('import csv, json, subprocess, sys\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import sha256\nfrom io import StringIO\nfrom math import log\nfrom pathlib import Path')
    code = '\n\n'.join((imports, 'inputs=Path("/kaggle/input")',
                         '\n'.join(f'{k}={v!r}' for k, v in constants.items()), *recipe)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=shared['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{owner}/{slug}/1', mounts=mounts, outputs=outputs,
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--owner', choices=PANELS, default='jiyujia')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    args = parser.parse_args()
    print(json.dumps(build(args.stage, args.owner, args.out, args.blind_pin)))
