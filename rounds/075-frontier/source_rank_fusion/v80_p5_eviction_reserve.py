"""Freeze a post-VT reserve for exact P5 evictions and grade only from prior ranks."""

import argparse
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions
from v80_v84_stage_agreement import REFS, configs as archive_configs, mounted, orders, read_pin, result_stats, write


HERE = Path(__file__).resolve().parent
PUBLIC = 'koushikrudra/lb-0-511-casmi-v80/1'
SOURCE_SHA256 = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
SLUG = 'enveda-075-v80-p5-eviction-reserve'
PANELS = {'ccjjllt': 'mb110', 'jiyujia': 'np60'}
STAGES = {'pre_apex': 'submission_pre_apex_extlib.csv', 'pre_aprior': 'submission_pre_aprior.csv',
          'stock': 'koushik_stock.csv'}
E004 = 'e004_candidate_inputs.json'
RANKS = 'real_stage_rows.csv'
SEAL = 'v80_p5_eviction_reserve_seal.json'
PLAN = 'v80_p5_eviction_reserve_plan.json'
REPORT = 'v80_p5_eviction_reserve_score.json'
ARMS = ('pre_rank', 'lane_count')
LOCK = 20
CAP = 5
POLICY = (
    'Use the same no-tier rule for every archived query. Bind the input to P5 and the output of FR to the exact '
    'stage bytes, with APEX excluded and FR preserving literal membership. At terminal, protect ranks 1–20 '
    'and replace only slots occupied by valid metric identities added at P5. Donors are valid metric identities '
    'present before P5 and absent after P5 and from terminal stock. Put up to five donors into ascending eligible '
    'slot order. Both arms use the same per-query budget. Order donors by original pre-P5 rank, or by decreasing '
    'count of C41 and Engine 2 witnesses with original pre-P5 rank as the only tie-breaker. Independently '
    'count each lane at most once per identity. The grade receives only sealed anonymous identity positions '
    'and previously scored stage ranks. No new model requests or competition submission.'
)


def audit_chain(root, raw, counts):
    p5, fr, apex = (json.loads((root / name).read_bytes()) for name in (
        'p5tail_audit.json', 'fr3to25_audit.json', 'apex_extlib_audit.json'))
    pre = sha256(raw[STAGES['pre_apex']]).hexdigest()
    post = sha256(raw[STAGES['pre_aprior']]).hexdigest()
    if (apex['status'], p5['status'], fr['status']) != ('excluded by source', 'applied', 'applied'):
        raise ValueError('APEX, P5 or FR status differs from the original archive')
    if (p5['input_sha256'] != pre or p5['output_sha256'] != fr['input_sha256']
            or fr['output_sha256'] != post or p5['counts'] != counts):
        raise ValueError('The P5 and FR byte chain differs from the prior stage audit')
    return [pre, p5['output_sha256'], post]


def row_arms(stages, support):
    before, after, stock = (stages[name] for name in STAGES)
    previous, continued, terminal = set(before), set(after), set(stock)
    newcomers = continued - previous
    donor_keys = previous - continued - terminal
    eligible = [i for i, key in enumerate(stock) if i >= LOCK and key > 0 and key in newcomers]
    donors = list(dict.fromkeys(key for key in before if key > 0 and key in donor_keys))
    if set(support) != set(donors) or any(value not in (0, 1, 2) for value in support.values()):
        raise ValueError('Invalid frozen independent-lane counts')
    budget = min(len(eligible), len(donors), CAP)
    slots = eligible[:budget]
    alternatives = (donors, sorted(donors, key=lambda key: -support[key]))
    arms = {}
    for name, ranked in zip(ARMS, alternatives):
        plan = stock.copy()
        for index, key in zip(slots, ranked[:budget]):
            plan[index] = key
        arms[name] = plan
    return arms, donors, sum(key > 0 for key in newcomers), len(eligible), budget


def freeze_row(literals, lanes, identify):
    before, after, stock = (literals[name] for name in STAGES)
    if (any(not 1 <= len(row) <= 25 for row in literals.values())
            or before[:2] != after[:2]):
        raise ValueError('Invalid candidate width or altered pre-P5 top two')
    old, new = Counter(before), Counter(after)
    entrants = new - old
    survivors = new - entrants
    if survivors != Counter(before[:sum(survivors.values())]):
        raise ValueError('P5 removed something outside the original tail prefix')
    keys, invalid = {}, {}

    def token(literal):
        identity = identify(literal)
        if identity is None:
            return invalid.setdefault(literal, -len(invalid) - 1)
        return keys.setdefault(identity, len(keys) + 1)

    stages = {name: [token(literal) for literal in values] for name, values in literals.items()}
    eligible = (set(stages['pre_apex']) - set(stages['pre_aprior']) - set(stages['stock']))
    lane_keys = [{identify(literal) for literal in lane} - {None} for lane in lanes] if eligible else []
    support = {str(key): sum(identity in lane for lane in lane_keys) for identity, key in keys.items() if key in eligible}
    arms, donors, canonical_entrants, slots, budget = row_arms(stages, {int(k): v for k, v in support.items()})
    row = dict(stages=stages, arms=arms, lane_counts=support)
    counts = dict(literal_changed=int(old != new), literal_inserted=sum(entrants.values()),
                  canonical_entrants=canonical_entrants, canonical_donors=len(donors), eligible_slots=slots,
                  changed_queries=int(bool(budget)), replacements_per_arm=budget,
                  arm_disagreements=int(arms[ARMS[0]] != arms[ARMS[1]]))
    return row, counts


def blind(inputs, out, spec):
    if any(inputs.rglob(RANKS)) or any(inputs.rglob('labels.parquet')) or any(inputs.rglob('score_labels.parquet')):
        raise ValueError('The blind reserve may only mount unscored candidate archives')
    archive_path = mounted(inputs, spec['archive'], spec['archive_seal'])
    archive = json.loads(read_pin(archive_path, spec['archive_sha256']))
    if archive['status'] != 'sealed' or archive.get('queries', archive.get('molecules')) != spec['cases']:
        raise ValueError('Unexpected terminal archive seal')
    root = archive_path.parent
    raw = {name: read_pin(root / name, pin) for name, pin in spec['files'].items()}
    chain = audit_chain(root, raw, spec['p5_counts'])
    stages = {name: orders(raw[filename]) for name, filename in STAGES.items()}
    roster = stages['stock'].keys()
    lanes = json.loads(raw[E004])
    pc, engine2 = lanes['pubchem'], lanes['engine2']
    if len(roster) != spec['cases'] or any(table.keys() != roster for table in stages.values()) or pc.keys() != roster or not engine2.keys() <= roster:
        raise ValueError('Stock, P5, FR and upstream lanes do not share one frozen roster')
    identify = identity_function()
    rows, summary = {}, Counter()
    for mid in roster:
        literals = {name: table[mid] for name, table in stages.items()}
        choices = (pc[mid]['pc'], engine2.get(mid, {}).get('smiles', []))
        rows[mid], counts = freeze_row(literals, choices, identify)
        summary.update(counts)
    if (summary['literal_changed'], summary['literal_inserted']) != (spec['p5_counts']['molecules_changed'], spec['p5_counts']['inserted']):
        raise ValueError('Observed literal membership changes disagree with the P5 audit')
    plan_sha = write(out, PLAN, rows)
    seal = dict(status='sealed', no_labels=True, new_model_requests=0, competition_submission=False,
                source=PUBLIC, source_sha256=SOURCE_SHA256, policy=POLICY, source_spec=spec, plan_sha256=plan_sha,
                p5_fr_byte_chain=chain, counts=dict(summary), cases=len(rows))
    write(out, SEAL, seal)
    print(json.dumps(seal), flush=True)


def truth_token(known, stages):
    ranked = {name: int(known[name]) for name in STAGES}
    if any(not 0 <= rank <= len(stages[name]) <= 25 for name, rank in ranked.items()):
        raise ValueError('One original truth rank exceeds the frozen list width')
    votes = {stages[name][rank - 1] for name, rank in ranked.items() if rank}
    if not votes:
        return 0
    truth, = votes
    if truth <= 0 or any(stage_rank(order, truth) != ranked[name] for name, order in stages.items()):
        raise ValueError('The independent archive ranks disagree on the same official identity')
    return truth


def stage_rank(order, truth):
    return next((rank for rank, key in enumerate(order, 1) if key == truth), 0)


def grade(inputs, out, spec, frozen, blind_ref, blind_pin):
    seal_path = mounted(inputs, blind_ref, SEAL)
    seal = json.loads(read_pin(seal_path, blind_pin))
    expected = ('sealed', True, 0, False, PUBLIC, SOURCE_SHA256, POLICY, frozen, spec['cases'])
    if tuple(seal[k] for k in ('status', 'no_labels', 'new_model_requests', 'competition_submission', 'source',
                               'source_sha256', 'policy', 'source_spec', 'cases')) != expected:
        raise ValueError('Blind seal does not match the preregistered reserve')
    plans = json.loads(read_pin(seal_path.with_name(PLAN), seal['plan_sha256']))
    old_ranks = read_pin(mounted(inputs, spec['ranks_ref'], RANKS), spec['ranks_sha256'])
    independent = list(csv.DictReader(StringIO(old_ranks.decode())))
    if len(independent) != spec['cases'] or {r['molecule_id'] for r in independent} != plans.keys():
        raise ValueError('Independent original ranks do not share the frozen roster')
    rows, audit = [], Counter()
    overlap = {name: dict(recovered=0, outside_old_tail=0, outside_old_expanded_consensus=0) for name in ARMS}
    for known in independent:
        mid = known['molecule_id']
        plan = plans[mid]
        stages = {name: plan['stages'][name] for name in STAGES}
        orders_frozen, donors, _, _, budget = row_arms(stages, {int(k): v for k, v in plan['lane_counts'].items()})
        if plan['arms'] != orders_frozen:
            raise ValueError('The sealed arms differ from the fixed equal-budget rule')
        truth = truth_token(known, stages)
        row = {name: int(known[name]) for name in STAGES}
        row.update(scaffold=known['scaffold'] or mid, source=known['source'])
        lost_at_p5 = bool(row['pre_apex'] and not row['pre_aprior'])
        audit['lost_at_p5'] += lost_at_p5
        audit['absent_at_terminal_after_p5_loss'] += lost_at_p5 and not row['stock']
        audit['loss_with_eligible_terminal_slot'] += lost_at_p5 and bool(budget) and truth in donors
        audit['equal_budget_opportunities'] += bool(budget)
        audit['replacements_per_arm'] += budget
        for name, order in orders_frozen.items():
            row[name] = stage_rank(order, truth)
            if min(row[name] or 26, LOCK + 1) != min(row['stock'] or 26, LOCK + 1):
                raise ValueError('A protected terminal truth rank changed')
            if not row['stock'] and row[name]:
                if not lost_at_p5:
                    raise ValueError('A recovered truth did not originate in P5 evictions')
                overlap[name]['recovered'] += 1
                overlap[name]['outside_old_tail'] += int(known['tail']) == 0
                overlap[name]['outside_old_expanded_consensus'] += int(known['expanded_consensus']) == 0
        rows.append(row)
    for name, expected in spec['original_metrics'].items():
        observed = result_stats(rows, name, 'stock')
        if abs(observed['mrr25'] - expected['mrr25']) > 1e-12 or any(
                observed['cutoffs'][k]['count'] != value for k, value in expected['cutoffs'].items()):
            raise ValueError('Original stage metrics differ from the independent audit')
    groups = {'all': rows}
    for source in sorted({row['source'] for row in rows}):
        group = [row for row in rows if row['source'] == source]
        if len(group) < len(rows):
            groups['source:' + source] = group
    metrics = {name: {**{arm: result_stats(group, arm, 'stock') for arm in ('stock', *ARMS)},
                      'lane_count_vs_pre_rank': result_stats(group, 'lane_count', 'pre_rank')}
               for name, group in groups.items()}
    report = dict(status='scored', cases=len(rows), panel=spec['panel'], original_rank_parity=len(rows),
                  blind_seal_sha256=blind_pin, source=PUBLIC, source_sha256=SOURCE_SHA256, policy=POLICY,
                  no_individual_rows=True, new_model_requests=0, competition_submission=False,
                  displacement=dict(audit), prior_control_overlap=overlap, metrics=metrics)
    write(out, REPORT, report)
    print(json.dumps(report), flush=True)


def config(owner):
    panel = PANELS[owner]
    archive = archive_configs(owner)[panel]
    receipt = json.loads((REFS / f'075-{panel}-real-stage-replay-2026-11-28.json').read_bytes())['result']
    reference = receipt['blind']
    audits = reference['stage_audits']
    if (audits['apex_extlib_audit']['status'], audits['p5tail_audit']['status'], audits['fr3to25_audit']['status']) != (
            'excluded by source', 'applied', 'applied'):
        raise ValueError('This frozen archive does not isolate exact P5 membership changes')
    blind_spec = {name: archive[name] for name in ('cases', 'archive', 'archive_sha256', 'archive_seal')}
    blind_spec.update(panel=panel, files={name: reference['source_files'][name] for name in (*STAGES.values(), E004)},
                      p5_counts=audits['p5tail_audit']['counts'])
    grade_spec = {name: archive[name] for name in ('cases', 'ranks_ref', 'ranks_sha256')}
    original_metrics = {}
    for name in STAGES:
        stat = receipt['stage_metrics'][name]
        original_metrics[name] = dict(mrr25=stat['mrr25'], cutoffs={k: stat[f'top{k}']['count'] for k in (1, 5, 25)})
    grade_spec.update(panel=panel, original_metrics=original_metrics)
    return blind_spec, grade_spec


def build(stage, owner, out, blind_pin):
    shared = run_path(str(HERE.parent / 'virtual_np/build.py'))
    frozen, known = config(owner)
    common = (read_pin, mounted, write, row_arms)
    imports = ('import csv, json, subprocess, sys\nfrom collections import Counter, defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\nfrom pathlib import Path')
    constants = ('PUBLIC', 'SOURCE_SHA256', 'STAGES', 'E004', 'RANKS', 'SEAL', 'PLAN', 'REPORT', 'ARMS', 'LOCK', 'CAP', 'POLICY')
    values = '\n'.join(f'{name} = {globals()[name]!r}' for name in constants)
    paths = 'inputs, Path("/kaggle/working")'
    blind_ref = f'{owner}/{SLUG}/1'
    if stage == 'blind':
        identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
        helpers = (*common, orders, audit_chain, freeze_row, blind)
        entry = (shared['METRIC_BOOTSTRAP'], identity, *(getsource(fn) for fn in helpers), f'blind({paths}, {frozen!r})')
        slug, mounts, datasets, outputs = SLUG, [frozen['archive']], [shared['WHEEL'] + '/1'], (SEAL, PLAN)
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Detached grade requires the completed blind seal SHA-256')
        helpers = (*common, truth_token, stage_rank, result_stats, grade)
        entry = (*(getsource(fn) for fn in helpers), f'grade({paths}, {known!r}, {frozen!r}, {blind_ref!r}, {blind_pin!r})')
        slug, mounts, datasets, outputs = SLUG + '-score', [blind_ref, known['ranks_ref']], [], (REPORT,)
    code = '\n\n'.join((imports, 'inputs = Path("/kaggle/input")', values, *entry)) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=shared['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{owner}/{slug}/1', mounts=mounts, outputs=outputs, runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--owner', required=True, choices=PANELS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    args = parser.parse_args()
    print(json.dumps(build(args.stage, args.owner, args.out, args.blind_pin)))
