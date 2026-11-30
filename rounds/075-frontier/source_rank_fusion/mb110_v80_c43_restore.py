"""Test a rank-two restoration of C41 candidates lost at C43 using archived native scores."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_maxsim_deep_grade as detached
import mb110_maxsim_deep_recall as normalized
import mb110_v80_deep_c34_score as massbank
import mb110_v80_first_formula_physics as physics
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken80_v80_archived_pooled_head import emit


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'qingyu1232'
SLUG = 'enveda-075-mb110-v80-c43-restore'
SEAL = 'mb110_c43_restore_seal.json'
PLAN = 'mb110_c43_restore_plan.json'
RESULT = 'mb110_c43_restore_grade.json'
WIDTH, HIGH = 25, 2
SELECTORS = ('author_order', 'reassigned', 'native')
ARMS = ('stock', 'historical_last_five', *(f'{name}_at{rank}' for rank in (HIGH, WIDTH) for name in SELECTORS))
POLICY = (
    'Use actual v80 C41, C43 prefusion, C45, native H1 and post-VT on the source-masked MassBank panel. '
    'Keep strong-library queries and original first rank. From the literal C41 order take identities absent '
    'from C43, C45 and the terminal, matching the neutral formula of terminal rank two. Require at least two '
    'donors and a fully finite pair of archived, identical measured protonated score lanes for each donor '
    'and the rank-two incumbent. Normalize each score difference to its original p90−p10 score span. '
    'Open every matched arm only if a paired score vector exceeds the incumbent by at least 0.05 in both lanes. '
    'Use the top C41 rank, a circular reassignment of the matched paired scores, or the real score vector '
    'with greatest weaker-lane margin. Insert the selected donor once at rank two or 25, dropping only the '
    'same original final slot. The historical five-tail map is a separate archival reference. '
    'This is a terminal intervention on exact stock, with zero new model requests and no C43 rerun.'
)


def archive_tail(stock, early, identify):
    keys = {identify(s) for s in stock}
    fresh = []
    for literal in early:
        key = identify(literal)
        if key is not None and key not in keys:
            keys.add(key)
            fresh.append(literal)
    n = min(len(fresh), max(0, len(stock) - 20), 5)
    return stock[:-n] + fresh[:n] if n else stock


def choose(stock, c41, c43, c45, scores, identify):
    from numpy import quantile

    anchor = stock[HIGH - 1]
    composition = formula(anchor)
    if composition is None:
        return 'unsupported_anchor', [], {}
    excluded = {None, *(identify(s) for s in stock + c43 + c45)}
    lost = []
    for rank, literal in enumerate(c41, 1):
        key = identify(literal)
        if key in excluded:
            continue
        excluded.add(key)
        lost.append((rank, literal))
    donors = [(rank, literal) for rank, literal in lost
              if formula(literal) == composition and all(finite_score(model.get(literal)) for model in scores)]
    if len(donors) < 2:
        return 'fewer_than_two_same_formula_donors', lost, {}
    common = sorted(scores[0].keys() & scores[1].keys())
    common = [literal for literal in common if all(finite_score(model[literal]) for model in scores)]
    if len(common) < 5 or anchor not in common:
        return 'no_exact_score_span_or_anchor', lost, {}
    low, high = quantile([[model[literal] for literal in common] for model in scores], [.1, .9], axis=1)
    spans = high - low
    if any(not isfinite(span) or span <= 0 for span in spans):
        return 'no_exact_score_span_or_anchor', lost, {}
    margins = [tuple((model[literal] - model[anchor]) / span for model, span in zip(scores, spans, strict=True))
               for _, literal in donors]
    if max(min(values) for values in margins) < .05:
        return 'no_dual_margin', lost, {}

    def select(shift):
        def priority(index):
            a, b = margins[(index + shift) % len(donors)]
            return -min(a, b), -(a + b), donors[index][0]

        return min(range(len(donors)), key=priority)

    selected = dict(author_order=donors[0], reassigned=donors[select(1)], native=donors[select(0)])
    return 'nominated', lost, selected


def freeze():
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('labels.parquet')):
        raise ValueError('The exact identity runtime and label-free input mount are required')
    data = load_archive(inputs, CONFIG['archive'])
    archive = file_for(inputs, STOCK_REF, 'mb110_koushik_seal.json').parent
    e004 = json.loads(checked(archive / 'e004_candidate_inputs.json', CONFIG['archive']['files']['e004_candidate_inputs.json']))
    c45 = original_slates(checked(archive / 'baseline_submission.csv', CONFIG['c45']))
    if not data['stock'].keys() == e004['prefusion'].keys() == c45.keys():
        raise ValueError('The exact original C43, C45 and terminal rosters differ')
    for name, pins in CONFIG['lanes'].items():
        for filename, pin in pins.items():
            checked(archive / filename, pin)
        if data['requests'][name].keys() != data['stock'].keys():
            raise ValueError('The original physical lane roster changed')

    identify = identity_function()
    plan, counts, positions = {}, Counter(), Counter()
    for mid, stock in data['stock'].items():
        early, prefusion = data['c41'][mid]['pc'], e004['prefusion'][mid]
        if data['branches'][mid]['pubchem'] != early:
            raise ValueError('The original PubChem shortlist does not agree with the branch archive')
        a = data['requests']['ice'][mid]['spectra']
        b = data['requests']['gl'][mid]['spectra']
        literal_keys = [identify(s) for s in stock]
        if len(stock) != WIDTH or None in literal_keys or len(set(literal_keys)) != WIDTH:
            raise ValueError('The original independently scoreable terminal width or identities changed')
        reason, lost, selected = 'protected_library_or_proxy', [], {}
        if not set(early) <= set(data['c34'][mid]['pc']):
            reason = 'not_original_c34_members'
        elif data['library'][mid] < LIBRARY and mid not in data['proxies']:
            reason = 'unmatched_worker_spectra'
            if a and a == b and all(scan['adduct'] == '[M+H]+' and scan['mode'] == 'positive' for scan in a):
                reason, lost, selected = choose(stock, early, prefusion, c45[mid],
                                                [data['scores'][model][mid] for model in MODELS], identify)
        plan[mid] = dict(stock=stock, historical=archive_tail(stock, early, identify), lost=lost,
                         reason=reason, selected=selected)
        counts[reason] += 1
        for name, (rank, _) in selected.items():
            positions[name] += rank
    pin = emit(out / PLAN, plan)
    report = dict(status='sealed', cases=CASES, scans=SCANS, policy=POLICY, config=CONFIG, counts=dict(counts),
                  selection_rank_sums=dict(positions), plan_sha256=pin, labels_mounted=False,
                  new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(seal_sha256=emit(out / SEAL, report), report=report)), flush=True)


def ranked(case, identify):
    stock, proposed = case['stock'], case['selected']
    arms = dict(stock=stock, historical_last_five=case['historical'])
    if arms['historical_last_five'][:20] != stock[:20]:
        raise ValueError('Historical reference moved its protected prefix')
    if proposed and (set(proposed) != set(SELECTORS) or any(pair not in case['lost'] for pair in proposed.values())):
        raise ValueError('A sealed nomination does not belong to the frozen lost C41 list')
    for rank in (HIGH, WIDTH):
        for name in SELECTORS:
            slate = stock if not proposed else stock[:rank - 1] + [proposed[name][1]] + stock[rank - 1:-1]
            if slate[0] != stock[0] or len(slate) != WIDTH or len(set(map(identify, slate))) != WIDTH:
                raise ValueError('Protected first rank, native identity or original width changed')
            arms[f'{name}_at{rank}'] = slate
    return arms


def assess(rows):
    metrics = {name: dict(mrr25=fsum(reciprocal(row[name]) for row in rows) / max(1, len(rows)),
                          top1=sum(row[name] == 1 for row in rows), top5=sum(0 < row[name] <= 5 for row in rows),
                          top25=sum(bool(row[name]) for row in rows)) for name in ARMS}
    comparisons = [(name, 'stock') for name in ARMS[1:]]
    comparisons += [(f'native_at{r}', f'{control}_at{r}') for r in (HIGH, WIDTH)
                    for control in ('author_order', 'reassigned')]
    contrasts = {}
    for arm, control in comparisons:
        gains = [dict(scaffold=row['scaffold'], d_delta_rr=reciprocal(row[arm]) - reciprocal(row[control]))
                 for row in rows]
        contrasts[f'{arm}_vs_{control}'] = dict(delta=metrics[arm]['mrr25'] - metrics[control]['mrr25'],
                                                gained=sum(not row[control] and bool(row[arm]) for row in rows),
                                                lost=sum(bool(row[control]) and not row[arm] for row in rows),
                                                scaffold_ci95=paired_scaffold_interval(gains, 'd') if gains else None)
    return dict(cases=len(rows), nominated=sum(row['selected'] for row in rows),
                available_lost_truth=sum(row['lost_truth'] for row in rows), metrics=metrics, contrasts=contrasts)


def detached_score(blind_pin):
    seal_path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(seal_path, blind_pin))
    plan = json.loads(checked(seal_path.with_name(PLAN), seal['plan_sha256']))
    if ((seal['status'], seal['cases'], seal['scans'], seal['policy'], seal['config'], seal['labels_mounted'],
         seal['new_model_requests'], seal['competition_submission'])
            != ('sealed', CASES, SCANS, POLICY, CONFIG, False, 0, False)
            or len(plan) != CASES or dict(Counter(case['reason'] for case in plan.values())) != seal['counts']):
        raise ValueError('The independent score does not have the exact original sealed prediction')
    truths, stocks = grade_truths(inputs)
    if plan.keys() != truths.keys() or any(case['stock'] != stocks[mid] for mid, case in plan.items()):
        raise ValueError('The independently scored original terminal does not match the blind cohort')
    identify = identity_function()
    rows = []
    for mid, case in plan.items():
        truth, _, label = truths[mid]
        truth_rank = lambda slate: next((i for i, s in enumerate(slate, 1) if identity_key(identify(s)) == truth), 0)
        values = {name: truth_rank(slate) for name, slate in ranked(case, identify).items()}
        if (values['stock'], values['historical_last_five']) != (CONTROL[mid][0], OLD_TAIL_RANKS[mid]):
            raise ValueError('Stock or historical five-tail rank differs from the independent original score')
        rows.append(dict(**values, source=label['source'], scaffold=label['scaffold'], selected=bool(case['selected']),
                         lost_truth=bool(truth_rank([s for _, s in case['lost']]))))
    groups = dict(all=rows, nominated=[row for row in rows if row['selected']],
                  stock_miss=[row for row in rows if not row['stock']],
                  eawag=[row for row in rows if row['source'] == 'Eawag'],
                  other=[row for row in rows if row['source'] != 'Eawag'])
    report = dict(status='scored', cases=len(rows), policy=POLICY, blind_seal_sha256=blind_pin,
                  plan_sha256=seal['plan_sha256'], results={name: assess(group) for name, group in groups.items()},
                  no_individual_rows=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(result_sha256=emit(out / RESULT, report), report=report)), flush=True)


def build(stage, out, blind_pin=None):
    witnesses = json.loads((REFS / '075-c45-terminal-witness-2026-11-29.json').read_bytes())['prediction']['inputs']['mb110']
    lanes = json.loads((REFS / '075-v4-pc-dual-margin-2026-11-29.json').read_bytes())['prediction']['lane_pins']['mb110']
    config = dict(archive=physics.source_pins(), c45=witnesses['files']['baseline_submission.csv'], lanes=lanes)
    constants = {name: globals()[name] for name in ('SEAL', 'PLAN', 'RESULT', 'WIDTH', 'HIGH', 'ARMS', 'SELECTORS', 'POLICY')}
    constants.update(CONFIG=config, CASES=physics.CASES, SCANS=physics.SCANS, LIBRARY=physics.LIBRARY,
                     STOCK_REF=massbank.BASE_REF, STOCK_PIN=massbank.BASE_STOCK_PIN, MODELS=physics.MODELS)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    shared = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
              functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)), getsource(emit)]
    mounts = [massbank.BASE_REF]
    if stage == 'blind':
        helpers = [functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)),
                   functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                   functions(HERE / 'v80_depth_forward.py', ('read_native',)),
                   functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                   *map(getsource, (physics.load_archive, archive_tail, choose, freeze))]
        slug, outputs, entry = SLUG, [SEAL, PLAN], 'freeze()'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Use the exact completed blind seal SHA-256')
        constants.update({n: getattr(massbank, n) for n in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES',
                                                            'BASE_REF', 'BASE_STOCK_PIN')})
        control = massbank.frozen_control()
        receipt = json.loads((REFS / massbank.BASE_RECEIPT).read_bytes())['result']
        old_tail = {row['molecule_id']: row['tail_stock'] for row in receipt['per_query']}
        if (receipt['pubchem_tail_blind']['source_sha256'] != config['archive']['files']['e004_candidate_inputs.json']
                or old_tail.keys() != control.keys() or sum(bool(rank) for rank in old_tail.values()) != 58):
            raise ValueError('The previous exact five-tail comparison does not match its verified archive')
        constants.update(CONTROL=control, OLD_TAIL_RANKS=old_tail, BLIND_REF=f'{OWNER}/{SLUG}/1')
        mounts.extend((constants['BLIND_REF'], massbank.LABEL_REF))
        helpers = [functions(FRONTIER / 'four_arm/retrieval_pilot_score.py', ('reciprocal', 'paired_scaffold_interval')),
                   *map(getsource, (massbank.label_data, normalized.identity_key, detached.grade_truths,
                                    ranked, assess, detached_score))]
        slug, outputs, entry = SLUG + '-grade', [RESULT], f'detached_score({blind_pin!r})'
    prelude = ('import csv,json,random,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
               'from io import StringIO,BytesIO\nfrom math import fsum,isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    code = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                        '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                        *shared, *helpers, entry)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
