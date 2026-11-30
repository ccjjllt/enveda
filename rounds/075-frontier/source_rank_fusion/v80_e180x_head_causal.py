"""Measure the terminal head and candidate effects of E180X Tier A on frozen slates."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_e180x_vt_witness as base


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-v80-e180x-head-causal'
BLIND_REF = f'{base.OWNER}/{SLUG}-blind/1'
SEAL = 'v80_e180x_head_causal_seal.json'
ORDERS = 'v80_e180x_head_causal_orders.json'
RESULT = 'v80_e180x_head_causal_grade.json'
ARMS = ('stock', 'tier_a_off', 'spectral_head')
PHASE_EXPECTED = {'riken80': (25, 0), 'e18096': (95, 43)}
POLICY = (
    'Prove the exact author Tier A plus Tier B permutation and terminal CSV on both existing anonymous '
    'archives. Disable only A for the broad mechanism diagnostic. For the narrower head policy exempt '
    'only the author key of a displaced pre-E180X head. The restored head and archived post-E180X head '
    'must share a neutral molecular formula and each frozen physical lane must favor restoration by '
    'at least 5% of its original interdecile span on the same measured acquisitions. Preserve original '
    'APEX-promoted and unknown-APEX rows. Keep the author VT predicate, candidate library, weights and '
    'merge rule; re-evaluate that predicate for each altered seed. Abstain when a newly active route '
    'lacks an archived score record. Log the anonymous path from each source head through the VT output. '
    'Only the detached CPU score reopens labels, including an independent E18096 truth tier check.'
)


def supported_head(mid, before, post, scans, lanes, identify):
    from numpy import quantile

    previous, rival = before[0], post[0]
    if previous == rival:
        return 'no_head_change'
    formula = molecular_formula(previous)
    if not formula or formula != molecular_formula(rival):
        return 'different_formula'
    a, b = identify(previous), identify(rival)
    expected = [scan for _, scan in scans[mid]]
    if a is None or b is None or a == b:
        return 'unresolved_head_identity'
    for requests, scores, _ in lanes.values():
        if requests.get(mid, {}).get('spectra') != expected:
            return 'missing_identical_spectra'
        row = scores.get(mid, {})
        da = [value for literal, value in row.items() if identify(literal) == a]
        db = [value for literal, value in row.items() if identify(literal) == b]
        if len(da) != 1 or len(db) != 1 or any(not isfinite(value) for value in row.values()):
            return 'missing_unique_scores'
        low, high = quantile(tuple(row.values()), (.10, .90))
        if high <= low or da[0] - db[0] < .05 * (high - low):
            return 'insufficient_margin'
    return 'supported'


def align_record(record, original, seed):
    if Counter(original) != Counter(seed):
        raise ValueError('E180X must remain a permutation before VT')
    positions = defaultdict(list)
    for index, candidate in enumerate(original):
        positions[candidate].append(index)
    used, order = Counter(), []
    for candidate in seed:
        order.append(positions[candidate][used[candidate]])
        used[candidate] += 1
    aligned = dict(record)
    for field in ('tower_keys', 'tower_fz'):
        values = record[field]
        if len(values) != len(original):
            raise ValueError('Incomplete frozen VT tower evidence')
        aligned[field] = [values[index] for index in order]
    return aligned


def replay_head(seed, original, stock, record, was_active, route):
    newly_active = route(seed)
    if seed == original:
        return stock, newly_active, 'unchanged_seed'
    if newly_active and record is None and not was_active:
        return stock, newly_active, 'newly_active_without_scores'
    if newly_active and record is not None:
        return merge(seed, align_record(record, original, seed), RULE), newly_active, 'vt_merge'
    return seed, newly_active, 'active_without_candidates' if newly_active else 'vt_inactive'


def phase(inputs, vt_spec, native_spec, tier_data):
    post, stock, records, active, strong, apex, _ = verify_panel(vt_spec)
    native_stock, _, scans, _, lanes, _ = load_panel(native_spec)
    path = file_for(inputs, native_spec['archive'], BLIND_SEAL)
    manifest = checked_json(path.with_name(ARCHIVE), native_spec['gpu'])
    hashes = manifest['hashes']

    def rankings(name):
        return archived_rankings(checked(path.with_name(name), hashes[name]), stock)

    pre, pre_apex, pre_uniq = map(rankings, (PRE_EX, PRE_APEX, PRE_UNIQ))
    audit = checked_json(path.with_name('e180x_audit.json'), hashes['e180x_audit.json'])
    tier_a, tier_b, source = tier_data
    observed = (sum(pre[mid] != post[mid] for mid in stock), sum(pre[mid][0] != post[mid][0] for mid in stock))
    if (native_stock != stock or manifest['stage_status']['e180x'] != 'applied'
            or (audit['status'], audit['molecules'], audit['use_tier_b']) != ('applied', len(stock), True)
            or observed != PHASE_BY_ARCHIVE[native_spec['archive']]
            or observed != (audit['changed_lists'], audit['top1_changed'])
            or pre.keys() != stock.keys() or post.keys() != stock.keys()
            or any(audit[name] != val for name, val in source['counts'].items() if name != 'sets_s')):
        raise ValueError('The exact archived E180X phase or native models changed')
    author_key = ex_keyer()
    identify = identity_function()

    def digests(slate):
        return [None if key is None else identity_digest(key) for key in map(identify, slate)]

    rows, counters = {}, Counter()
    for mid, terminal in stock.items():
        before, original = pre[mid], post[mid]
        keys = list(map(author_key, before))
        lost_head = before[0] != original[0]
        if (ex_reorder(before, keys, tier_a, tier_b, True) != original
                or (lost_head and keys[0] not in tier_a)):
            raise ValueError('The author tiers did not reproduce the literal order and head cause')

        def route(seed):
            comparator = pre_uniq[mid] if manifest['used_author_pre_uniq'] else seed
            return strong[mid] or pre_apex[mid][0] != comparator[0]

        was_active = mid in active
        if route(original) != was_active:
            raise ValueError('The stock VT predicate did not reproduce')
        guarded = apex[mid] is not False
        decision = 'apex_protected' if guarded else supported_head(mid, before, original, scans, lanes, identify)
        seeds = {'tier_a_off': original, 'spectral_head': original}
        if not guarded:
            seeds['tier_a_off'] = ex_reorder(before, keys, (), tier_b, True)
            if decision == 'supported':
                # Exempt only the witness key from the same author Tier A list.
                seeds['spectral_head'] = ex_reorder(before, keys, tier_a - {keys[0]}, tier_b, True)
        stages = dict(pre_e180x=digests(before), pre_vt=digests(original), stock=digests(terminal))
        witness_path = dict(apex_protected=guarded, witnessed=decision, stock_vt_active=was_active)
        counters.update(direct_phase_head=lost_head, apex_protected=guarded,
                        head_change_eligible=lost_head and not guarded, **{'physical_' + decision: 1})
        for arm, seed in seeds.items():
            slate, planned_route, step = replay_head(seed, original, terminal, records.get(mid), was_active, route)
            if not slate or len(slate) > 25:
                raise ValueError('A VT counterfactual exceeded the original rule width')
            stages[arm] = order = digests(slate)
            head_changed = order[0] != stages['stock'][0]
            membership_changed = set(order) != set(stages['stock'])
            witness_path[arm] = dict(seed_head=digests(seed[:1])[0], planned_vt_active=planned_route,
                                     path=step, final_head=order[0], final_head_changed=head_changed,
                                     final_membership_changed=membership_changed)
            counters.update({f'{arm}_seed_head': seed[0] != original[0], f'{arm}_route_flip': planned_route != was_active,
                             f'{arm}_head': head_changed, f'{arm}_members': membership_changed,
                             f'{arm}_{step}': 1})
        rows[mid] = dict(orders=stages, path=witness_path)
    return rows, dict(cases=len(rows), archive=native_spec['archive'], stock_csv_byte_parity=True,
                      input_hash=hashes[PRE_EX], output_hash=vt_spec['pre_vt_sha256'], counters=dict(counters))


def grade_metrics(ledger, truth, panel, expected_ex):
    if ledger.keys() != truth.keys() or len(ledger) != panel['cases']:
        raise ValueError('Detached truth and E180X counterfactual roster differ')
    rows = []
    scope = defaultdict(list)
    for mid, data in ledger.items():
        identity, scaffold, original, pre_vt = truth[mid]
        target = identity_digest(identity)
        slates, trace = data['orders'], data['path']
        if set(slates) != {*ARMS, 'pre_vt', 'pre_e180x'} or any(not slate or len(slate) > 25 for slate in slates.values()):
            raise ValueError('Unexpected sealed arms or slate budgets')
        if trace['apex_protected'] and any(slates[arm] != slates['stock'] for arm in ARMS):
            raise ValueError('Counterfactual changed an APEX-protected row')
        for arm in ARMS[1:]:
            detail = trace[arm]
            if (detail['final_head'] != slates[arm][0]
                    or detail['final_head_changed'] != (slates[arm][0] != slates['stock'][0])
                    or detail['final_membership_changed'] != (set(slates[arm]) != set(slates['stock']))):
                raise ValueError('Sealed terminal path does not match its output')
        ranks = {name: slate.index(target) + 1 if target in slate else 0 for name, slate in slates.items()}
        if (ranks['stock'], ranks['pre_vt']) != (original, pre_vt) or (expected_ex and ranks['pre_e180x'] != expected_ex[mid]):
            raise ValueError('Independent original ranks failed parity')
        row = dict(molecule_id=mid, scaffold=scaffold, **ranks)
        rows.append(row)
        if slates['pre_e180x'][0] != slates['pre_vt'][0]:
            scope['direct_e180x_head_change'].append(row)

    def compare(group, arm, baseline):
        stats = summary(group, arm, baseline)
        stats['cutoffs'] = {k: dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost']))
                            for k, v in stats['cutoffs'].items()}
        return stats

    def arms(group):
        return {arm: compare(group, arm, 'stock') for arm in ARMS} if group else {}

    return dict(cases=len(rows), original_rank_parity=len(rows), pre_vt_rank_parity=len(rows),
                observed_phase=compare(rows, 'pre_vt', 'pre_e180x'), arms=arms(rows),
                direct_head_cases=arms(scope['direct_e180x_head_change']),
                spectral_vs_tier_a_off=compare(rows, 'spectral_head', 'tier_a_off'))


def grade_e180_tiers(truth, tier_data):
    tier_a, tier_b, _ = tier_data
    key = ex_keyer()
    results = {representation: Counter(dict(tier_a=0, tier_b=0, neither=0))
               for representation in ('author_connectivity', 'released_raw_connectivity', 'metric_connectivity')}
    for item in truth.values():
        keys = (key(item['author_input_smiles']), item['released_raw_key'], item['identity'][0])
        if any(value is None or not re.fullmatch('[A-Z]{14}', value) for value in keys):
            raise ValueError('An independent E18096 truth key is unavailable')
        for counts, value in zip(results.values(), keys, strict=True):
            counts['tier_a' if value in tier_a else 'tier_b' if value in tier_b else 'neither'] += 1
    return {representation: dict(counts) for representation, counts in results.items()}


def _entry_score(entry, e180_code):
    marker = "train_scaffold_disjoint=bool(scaffold and scaffold not in train_scaffolds))"
    if e180_code.count(marker) != 1:
        raise ValueError('The exact E18096 independent truth construction changed')
    old = repr(e180_code)
    e180_code = e180_code.replace(marker, marker[:-1] + ", author_input_smiles=origin['smiles'], released_raw_key=origin['ik14'])")
    if entry.count(old) != 1:
        raise ValueError('The detached score call did not bind its exact local source')
    return entry.replace(old, repr(e180_code))


def build(stage, out, author, blind_pin):
    if sha256(author.read_bytes()).hexdigest() != base.vt.attribution.archived.V80_SHA:
        raise ValueError('Requires the exact public V80 source')
    refs = base.detached.REFS
    receipt = json.loads((refs / '075-v80-e180x-vt-witness-blind-2026-11-30.json').read_bytes())
    if receipt['status'] != 'VERIFIED_BLIND' or receipt['result']['no_labels'] is not True:
        raise ValueError('The verified first E180X replication is required')
    panels = receipt['result']['panels']
    if {name: (row['counters']['phase_changed'], row['counters']['phase_head'])
            for name, row in panels.items()} != PHASE_EXPECTED:
        raise ValueError('The frozen E180X phase evidence changed')
    with TemporaryDirectory(prefix='v80-e180x-head-causal-') as folder:
        prior = Path(folder) / 'prior'
        base.build(stage, prior, author, blind_pin, tier_b_ablation=True)
        script = (prior / 'run.py').read_text()
        meta = json.loads((prior / 'kernel-metadata.json').read_bytes())
    parsed = ast.parse(script)
    constants = {name: globals()[name] for name in ('BLIND_REF', 'SEAL', 'ORDERS', 'RESULT', 'ARMS', 'POLICY')}
    dropout = {'reorder_record', 'terminal_replay', 'witness', 'phase'} if stage == 'blind' else {'grade_metrics', 'score'}
    code = []
    for node in parsed.body[:-1]:
        if isinstance(node, ast.FunctionDef) and node.name in dropout:
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in constants:
                continue
        code.append(ast.get_source_segment(script, node))
    if stage == 'blind':
        constants['PHASE_BY_ARCHIVE'] = {row['archive']: PHASE_EXPECTED[name] for name, row in panels.items()}
    code.append('\n'.join(f'{name} = {value!r}' for name, value in constants.items()))
    entry = ast.get_source_segment(script, parsed.body[-1])
    if stage == 'blind':
        code.extend(map(getsource, (supported_head, align_record, replay_head, phase)))
    else:
        code.extend(map(getsource, (grade_metrics, grade_e180_tiers)))
        # Reuse the detached rank proof and add the training-table membership audit after label qualification.
        scorer = getsource(base.score)
        original = "    prior = cfg['e180_grade']"
        if scorer.count(original) != 1:
            raise ValueError('The exact detached membership proof hook changed')
        scorer = scorer.replace(original, '    tiers = rebuild_tiers()\n'
                                '    if tiers[2]["tables"] != seal["tier_source"]["tables"]:\n'
                                '        raise ValueError("Detached tier source differs from the sealed blind run")\n'
                                '    e180_tier_membership = grade_e180_tiers(labels, tiers)\n' + original)
        scorer = scorer.replace('panels=reports,', 'panels=reports, e18096_truth_tier_membership=e180_tier_membership,')
        code.append(scorer)
        assert isinstance(parsed.body[-1], ast.Expr) and isinstance(parsed.body[-1].value, ast.Call)
        entry = _entry_score(entry, ast.literal_eval(parsed.body[-1].value.args[-1]))
        tier = json.loads((refs / '075-npx-vt-c41-joint-2026-11-28.json').read_bytes())['prediction_seal']['e180x']
        author_src = json.loads(author.read_bytes())['cells'][22]['source']
        author_src = ''.join(author_src)
        code.extend(ast.get_source_segment(author_src, node) for node in ast.parse(author_src).body
                    if isinstance(node, ast.FunctionDef) and node.name in ('ex_sets', 'ex_keyer'))
        code.extend((functions(base.vt.attribution.archived.SUPPORT / 'riken_fp_uniq.py', ('digest',)),
                     f'TRAIN_SHA = {tier["training_sha256"]!r}\nPOOL_SHA = {tier["tables"]["pool_meta"]!r}\n'
                     'COMP = "enveda-casmi26-molecule-id-mass-spectra"',
                     'def tier_mount(scope, name):\n'
                     '    paths = sorted(p for p in Path("/kaggle/input").rglob(name) if scope in p.parts)\n'
                     '    path, = paths\n    return path',
                     functions(HERE / 'npx_cascade.py', ('e180_sets',)).replace('mounted(', 'tier_mount('),
                     'def rebuild_tiers():\n    with TemporaryDirectory(prefix="v80-head-truth-tier-") as folder:\n'
                     f'        return e180_sets(Path(folder), {tier["counts"]!r})'))
        meta['dataset_sources'] = list(dict.fromkeys((*meta['dataset_sources'],
            'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
            'dmitriigluzdov/casmi26-natural-product-knowledge-table/10')))
        meta['kernel_sources'] = [BLIND_REF if ref.endswith('e180x-vt-witness-tier-b-blind/1') else ref
                                  for ref in meta['kernel_sources']]
    code.append(entry)
    slug = f'{SLUG}-{stage}'
    runtime = '\n\n'.join(code) + '\n'
    compile(runtime, slug, 'exec')
    meta.update(id=f'{base.OWNER}/{slug}', title=slug)
    outputs = [SEAL, ORDERS] if stage == 'blind' else [RESULT]
    return write_package(out, meta, runtime.encode(), dict(device='CPU', outputs=outputs, new_model_requests=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'score'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--author', default=base.vt.attribution.AUTHOR, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
