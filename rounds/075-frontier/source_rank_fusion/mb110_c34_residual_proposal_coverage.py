"""Freeze and independently measure matched MassBank C34 deep proposal coverage."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_c34_spectral_residual as residual
import mb110_maxsim_deep_grade as detached
import mb110_maxsim_deep_recall as deep
import mb110_v80_deep_c34_score as massbank
from real_trace_build import functions
import sim_pair_real_blind as blind


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = residual.OWNER
SLUG = 'enveda-075-mb110-residual-proposal-coverage'
ARMS = ('c34', 'residual', 'shifted')
CAP, ANCHOR_COUNT, LIBRARY_LIMIT = 24, 5, .825
PLAN = 'mb110_residual_proposal_plan.json'
SEAL = 'mb110_residual_proposal_seal.json'
RESULT = 'mb110_residual_proposal_score.json'
POLICY = (
    'Freeze the existing MassBank author reservoir and consider original C34 ranks strictly past 100. '
    'For author order use the full normalized reservoir. For real-minus-shift and symmetric shifted use '
    'only their frozen top 100 plus the one sealed first eligible deep offer if outside that prefix. '
    'Exclude all original terminal members and require a same-formula original terminal top-five anchor. '
    'Keep only the minimum common available budget across the three arms, at most 24 per query. '
    'Require a finite original library strength below 0.825, source-masked APEX and no GLACIER proxy. '
    'Report proposal membership before new physics, with no slate insertion or ranking claim.'
)


def read_stock(inputs, config):
    current = file_for(inputs, BASE_REF, 'mb110_koushik_seal.json')
    archive = json.loads(checked(current, config['archive_seal']))
    if ((archive['status'], archive['queries'], archive['queries_sha256'], archive['hashes']['koushik_stock.csv'],
         archive['native']['provenance_sha256']) != ('sealed', CASES, config['query'], BASE_STOCK_PIN,
                                                     config['files']['final_top5_c41_provenance.json'])):
        raise ValueError('Wrong immutable MassBank original slate or provenance')
    stock = original_slates(checked(current.with_name('koushik_stock.csv'), BASE_STOCK_PIN))

    def load(name):
        return checked(current.with_name(name), config['files'][name])

    library = json.loads(load('final_top5_c41_provenance.json'))['library']
    apex = json.loads(load('apex_extlib_audit.json'))
    archive_evidence = pq.read_table(BytesIO(load('frozen_candidate_evidence.parquet')),
                                     columns=['molecule_id', 'processed', 'proxy_gl']).to_pylist()
    if ((apex['status'], sorted(apex['sources']), apex['molecules']) !=
            ('excluded by source', ['gnps', 'massbank'], CASES)
            or len(stock) != CASES or library.keys() != stock.keys()
            or {row['molecule_id'] for row in archive_evidence} != stock.keys()
            or any(type(row['processed']) is not bool or type(row['proxy_gl']) is not bool
                   for row in archive_evidence)):
        raise ValueError('The MassBank original APEX, library and native proxy proof differs')
    return stock, library, {row['molecule_id'] for row in archive_evidence if row['proxy_gl'] or not row['processed']}


def frozen_prefixes(case, ledger, stock_keys):
    support = case['scoreable']
    tops, deep, members = (case[name] for name in ('top100', 'deep', 'members'))
    has_deep = any(rank > TOP and key not in stock_keys for rank, (_, key) in ledger.items())
    expected_deep = set(RESIDUAL_VIEWS) if has_deep else set()
    ranks = {rank for order in tops.values() for rank in order} | set(deep.values())
    if (support != len(ledger) or set(tops) != set(RESIDUAL_VIEWS)
            or any(len(order) != min(TOP, support) or len(set(order)) != len(order) for order in tops.values())
            or tops['c34'] != list(ledger)[:TOP] or {str(rank) for rank in ranks} != members.keys()
            or any(rank not in ledger or ledger[rank][1] != members[str(rank)] for rank in ranks)
            or set(deep) != expected_deep):
        raise ValueError('Frozen spectral prefixes, matches or scoreable candidate order changed')
    for view, rank in deep.items():
        recorded = next((v for v in tops[view] if v > TOP and ledger[v][1] not in stock_keys), None)
        if rank <= TOP or ledger[rank][1] in stock_keys or (recorded is not None and rank != recorded):
            raise ValueError('Frozen first deep candidate inconsistent with the displayed prefix')
    return {view: list(dict.fromkeys([*tops[view], *([deep[view]] if view in deep else [])]))
            for view in ARMS if view != 'c34'}


def compatible_orders(ledger, prefixes, stock_keys, anchors):
    @lru_cache(maxsize=None)
    def anchor_for(rank):
        smiles, identity = ledger[rank]
        if rank <= TOP or identity in stock_keys:
            return None
        return formula(smiles)

    offers = {}
    for arm in ARMS:
        orders = ledger if arm == 'c34' else prefixes[arm]
        picked = []
        for rank in orders:
            same = anchor_for(rank)
            if same in anchors:
                smiles, identity = ledger[rank]
                picked.append([rank, identity, smiles, same])
                if len(picked) == CAP:
                    break
        offers[arm] = picked
    return offers


def freeze(inputs, config):
    path = file_for(inputs, RESIDUAL_REF, RESIDUAL_SEAL)
    receipt = json.loads(checked(path, config['residual_seal']))
    raw = checked(path.with_name(RESIDUAL_FILE), receipt['output']['sha256'])
    if ((receipt['status'], receipt['no_labels'], receipt['competition_submission'], receipt['policy'],
         receipt['pins'], receipt['cases'], receipt['scans'], receipt['output']['bytes']) !=
            ('sealed', True, False, RESIDUAL_POLICY, config['upstream'], CASES, SCANS, len(raw))):
        raise ValueError('Expected the exact prior C34 spectral-residual source')
    residual_rows = json.loads(raw)
    old = config['upstream']
    path = file_for(inputs, old['spectra'], BLIND_SEAL)
    spectra = json.loads(checked(path, old['spectra_seal']))
    cases = json.loads(checked(path.with_name(BLIND_SPECTRA), old['spectra_sha256']))['mb110']
    pool, table = read_reservoir(inputs, old['reservoir'], old['reservoir_seal'])
    stock, library, unconfirmed_native = read_stock(inputs, config)
    expected = {mid: values['normalized'] for mid, values in pool['counts'].items()}
    if (spectra['no_labels'] is not True or case_digest(cases) != old['case_sha256']
            or pool['totals']['normalized'] != old['candidates']
            or pool['source']['inputs']['archive_ref'] != BASE_REF
            or pool['source']['inputs']['archive_sha256'] != config['archive_seal']
            or cases.keys() != stock.keys() or residual_rows.keys() != stock.keys()
            or set(expected) | set(pool['abstained']) != stock.keys()
            or sum(len(case['scans']) for case in cases.values()) != SCANS):
        raise ValueError('Stock, normalized reservoir and authentic anonymous scans have different lineage')

    identify = identity_function()
    plans = {}
    for mid, slate in sorted(stock.items()):
        case, score, strength = cases[mid], residual_rows[mid], library[mid]
        protected = type(strength) not in (int, float) or not isfinite(strength) or strength >= LIBRARY_LIMIT
        keys = [identify(literal) for literal in slate]
        if (not 1 <= len(slate) <= 25 or None in keys or len(set(keys)) != len(slate) or case['stock'] != slate
                or case['protected'] is not protected or score['protected'] is not protected
                or [identity_key(value).hex() for value in keys] != score['stock']
                or score['candidate_count'] != expected.get(mid, 0)):
            raise ValueError('The native stock width, official identity, or source mask drifted')
        plans[mid] = dict(reason='reservoir_abstention', budget=0, anchors={},
                          available=dict.fromkeys(ARMS, 0), offers={arm: [] for arm in ARMS})

    for mid, batch in cases_from_row_groups(table, expected, ('molecule_id', 'rank', 'smiles', 'identity')):
        case, scores, current = cases[mid], residual_rows[mid], plans[mid]
        current['reason'] = 'native_guard'
        if (case['protected'] or mid in unconfirmed_native or scores['distinct_spectral_control'] is not True
                or not case['scans'] or any(s['signature'][1] != '[M+H]+' or not s['peaks'][0]
                                            or len(s['peaks'][0]) != len(s['peaks'][1]) for s in case['scans'])):
            continue
        anchors = defaultdict(list)
        for literal in stock[mid][:ANCHOR_COUNT]:
            if composition := formula(literal):
                anchors[composition].append(literal)
        ledger = dict(zip(batch['rank'], zip(batch['smiles'], (key.hex() for key in batch['identity']), strict=True),
                          strict=True))
        if len({key for _, key in ledger.values()}) != len(ledger):
            raise ValueError('Duplicate official identity in the normalized candidate pool')
        stock_keys = set(scores['stock'])
        prefixes = frozen_prefixes(scores, ledger, stock_keys)
        offers = compatible_orders(ledger, prefixes, stock_keys, anchors)
        budget = min(map(len, offers.values()))
        current.update(reason='matched' if budget else 'no_common_anchored_offers', budget=budget,
                       anchors=dict(anchors), available={arm: len(rows) for arm, rows in offers.items()},
                       offers={arm: rows[:budget] for arm, rows in offers.items()})
    return plans


def support(plans):
    pairwise = {}
    for left, right in combinations(ARMS, 2):
        both = sum(min(case['available'][left], case['available'][right]) > 0 for case in plans.values())
        common = sum(len({offer[1] for offer in case['offers'][left]}
                         & {offer[1] for offer in case['offers'][right]}) for case in plans.values())
        pairwise[f'{left}_and_{right}'] = dict(both_supported_before_common_cut=both, common_selected_positions=common)
    return dict(cases=len(plans), eligible_all=sum(case['budget'] > 0 for case in plans.values()),
                budget_per_arm=sum(case['budget'] for case in plans.values()),
                reasons=dict(Counter(case['reason'] for case in plans.values())), capped_arm_support={
                    arm: dict(cases=sum(case['available'][arm] > 0 for case in plans.values()),
                              offers=sum(case['available'][arm] for case in plans.values())) for arm in ARMS},
                pairwise=pairwise)


def write_blind(inputs, out, config):
    require_blind(inputs)
    plans = freeze(inputs, config)
    digest = write_json(out / PLAN, plans)
    report = dict(status='sealed', no_labels=True, competition_submission=False, scans=SCANS, cap=CAP,
                  source_top_cutoff=TOP, inputs=config, policy=POLICY, plan_sha256=digest, support=support(plans))
    pin = write_json(out / SEAL, report)
    print(json.dumps(dict(report, seal_sha256=pin), allow_nan=False), flush=True)


def coverage(rows):
    arms = {arm: sum(row[arm] for row in rows) for arm in ARMS}
    pairwise = {f'{left}_vs_{right}': dict(both=sum(r[left] and r[right] for r in rows),
                                          gained=sum(r[left] and not r[right] for r in rows),
                                          lost=sum(r[right] and not r[left] for r in rows))
                for left, right in combinations(ARMS, 2)}
    return dict(cases=len(rows), matched=sum(bool(row['budget']) for row in rows),
                budget_per_arm=sum(row['budget'] for row in rows), stock_hits=sum(bool(row['stock']) for row in rows),
                arm_hits=arms, pairwise=pairwise, any_hit=sum(any(row[arm] for arm in ARMS) for row in rows))


def grade(inputs, out, config, pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    sealed = json.loads(checked(path, pin))
    plans = json.loads(checked(path.with_name(PLAN), sealed['plan_sha256']))
    if ((sealed['status'], sealed['no_labels'], sealed['competition_submission'], sealed['inputs'], sealed['policy'],
         sealed['cap'], sealed['source_top_cutoff']) != ('sealed', True, False, config, POLICY, CAP, TOP)
            or freeze(inputs, config) != plans or support(plans) != sealed['support']):
        raise ValueError('The detached scorer did not reproduce every fixed proposal and common budget')
    truths, _ = grade_truths(inputs)
    if truths.keys() != plans.keys():
        raise ValueError('The independently normalized MassBank roster differs')
    rows = []
    for mid, plan in plans.items():
        truth, _, label = truths[mid]
        rows.append(dict(budget=plan['budget'], stock=CONTROL[mid][0], source=label['source'], **{
            arm: any(offer[1] == truth.hex() for offer in plan['offers'][arm]) for arm in ARMS}))
    misses = [row for row in rows if not row['stock']]
    matched = [row for row in rows if row['budget']]
    scopes = dict(all=rows, common_support=matched, stock_misses=misses,
                  matched_stock_misses=[row for row in misses if row['budget']],
                  eawag_stock_misses=[row for row in misses if row['source'] == 'Eawag'],
                  other_stock_misses=[row for row in misses if row['source'] != 'Eawag'])
    report = dict(status='scored', competition_submission=False, candidate_only=True,
                  blind_seal_sha256=pin, plan_sha256=sealed['plan_sha256'], original_rank_parity=len(truths),
                  cap=CAP, support=sealed['support'], metrics={name: coverage(items) for name, items in scopes.items()})
    score_pin = write_json(out / RESULT, report)
    print(json.dumps(dict(report, result_sha256=score_pin), allow_nan=False), flush=True)


def build(out, stage, pin=None):
    def read(name):
        return json.loads((REFS / f'075-{name}-2026-11-30.json').read_bytes())

    previous = read('mb110-c34-spectral-residual')
    physical = read('mb110-v80-first-formula-physics-relay')
    source = previous['seal']
    original = physical['stages']['blind']['seal']['native_archive']
    if ((previous['ref'], previous['status'], previous['kaggle_status'], physical['status'],
         source['counts']['scored_candidates'], source['pins']['candidates']) !=
            (residual.REF, 'VERIFIED', 'COMPLETE', 'VERIFIED', 355534, 355534)
            or source['pins'] != previous['package']['pins'] or source['no_labels'] is not True):
        raise ValueError('Expected prior verified label-free proposal and native v80 receipts')
    config = dict(residual_seal=previous['seal_sha256'], upstream=source['pins'], archive_seal=original['seal'],
                  query=original['query'], files={key: original['files'][key] for key in (
                      'final_top5_c41_provenance.json', 'apex_extlib_audit.json', 'frozen_candidate_evidence.parquet')})
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    values = {name: globals()[name] for name in ('ARMS', 'CAP', 'ANCHOR_COUNT', 'LIBRARY_LIMIT', 'POLICY', 'PLAN',
                                                'SEAL', 'RESULT')}
    values.update({name: getattr(deep, name) for name in ('CASES', 'SCANS', 'LIMIT', 'PREP_FILE', 'PREP_SEAL')},
                  BASE_REF=massbank.BASE_REF, BASE_STOCK_PIN=massbank.BASE_STOCK_PIN, RESIDUAL_REF=residual.REF,
                  RESIDUAL_SEAL=residual.SEAL, RESIDUAL_FILE=residual.PREDICTIONS, RESIDUAL_VIEWS=residual.VIEWS,
                  RESIDUAL_POLICY=residual.POLICY, TOP=residual.TOP, BLIND_SEAL=blind.SEAL, BLIND_SPECTRA=blind.SPECTRA)
    mounts = [residual.REF, source['pins']['reservoir'], source['pins']['spectra'], massbank.BASE_REF]
    helpers = [blind.checked, blind.file_for, blind.original_slates, deep.identity_key, deep.case_digest,
               deep.checked_parquet, deep.cases_from_row_groups, deep.read_reservoir,
               read_stock, frozen_prefixes, compatible_orders, freeze, support]
    if stage == 'grade':
        if not re.fullmatch(r'[a-f0-9]{64}', pin or ''):
            raise ValueError('Independent scoring requires the verified blind receipt SHA-256')
        values.update({name: getattr(massbank, name) for name in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')},
                      BLIND_REF=f'{OWNER}/{SLUG}/1', CONTROL=massbank.frozen_control())
        mounts.extend((values['BLIND_REF'], massbank.LABEL_REF))
        helpers.extend((massbank.label_data, detached.grade_truths, coverage, grade))
        name, outputs, launch = SLUG + '-score', (RESULT,), f'grade(inputs, out, {config!r}, {pin!r})'
    else:
        helpers.extend((deep.require_blind, write_blind))
        name, outputs, launch = SLUG, (SEAL, PLAN), f'write_blind(inputs, out, {config!r})'
    imports = ('import csv,json,re,subprocess,sys,pyarrow.parquet as pq\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from itertools import combinations\nfrom math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
                           'from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula',
                           '\n'.join(f'{name}={value!r}' for name, value in values.items()),
                           functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
                           functions(HERE.parent / 'virtual_np/final_native_top5.py', ('formula',)),
                           *(getsource(helper) for helper in helpers), launch)) + '\n'
    return deep.package(out, OWNER, name, mounts, common, runtime, outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--pin')
    parser.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
