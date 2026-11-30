"""Compare measured sodium references inside the frozen v80 top five."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re

from c45_terminal_witness import molecular_formula
from sodium_v80_terminal_transfer import acquisition, asset_pin, frozen_stock, original, selected_references
from sodium_v80_terminal_transfer import sodium_bank, terminal_queries, write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = acquisition.REFS
OWNER = acquisition.OWNER
SLUG = 'enveda-075-riken64-msg-sodium-onslate'
BLIND_REF = f'{OWNER}/{SLUG}-blind/1'
BLIND_SEAL = 'riken64_msg_sodium_onslate_seal.json'
PLAN = 'riken64_msg_sodium_onslate_slots.json'
RESULT = 'riken64_msg_sodium_onslate_score.json'
SOURCE, CASES, SCANS = 'riken', 64, 112
HEAD_SCORE, HEAD_MARGIN = .90, .08
POLICY = (
    'On the exact source-masked RIKEN64 v80 ranking, keep candidate identities and every position except a '
    'possible transposition of rank 1 and one original same-formula rank 2–5. Keep the original finite '
    'library_max < .825, observed no APEX promotion and verified stage-coverage requirements. Compare '
    'only measured MassSpecGym sodium references inside the same-formula top five, with the original '
    'neutral precursor check, 10 ppm plus .002 Da reference window, four distinct references per identity, '
    'four aligned peaks and near-copy rejection. Require measured incumbent and challenger in both '
    'independent query scans and the same challenger with cosine >= .90 and margin >= .08 over all '
    'measured rivals on each scan. A separate same-device 10 ppm real/wrong diagnostic uses one scan '
    'per side with a common bank excluding copies of either scan and original score/margin thresholds. '
    'No labels or new model requests for prediction. Only aggregate detached grading.'
)


def same_formula_slots(order, identify):
    first = molecular_formula(order[0])
    if not first:
        return {}
    return {identify(smiles): slot for slot, smiles in enumerate(order[:5], 1)
            if molecular_formula(smiles) == first}


def scan_scores(scans, refs, positions):
    ranked = []
    for center, observed in scans:
        scores = {}
        for key, references in refs.items():
            for _, mass, spectrum, _ in references:
                if abs(mass - center) > center * 1e-5 + .002:
                    continue
                score, aligned = dot(observed, spectrum)
                if aligned >= 4:
                    slot = positions[key]
                    scores[slot] = max(score, scores.get(slot, 0.))
        ranked.append(scores)
    return ranked


def decision(scores):
    winners = set()
    for row in scores:
        if 1 not in row or len(row) < 2:
            return 0
        first, second = sorted(row.items(), key=lambda value: (-value[1], value[0]))[:2]
        if first[0] == 1 or first[1] < HEAD_SCORE or first[1] - second[1] < HEAD_MARGIN:
            return 0
        winners.add(first[0])
    return next(iter(winners)) if len(winners) == 1 else 0


def verified_stock(cfg):
    stock, _, _, routes, pin_value = frozen_stock(cfg['archive'])
    if pin_value != cfg['stock_pin'] or len(stock) != CASES:
        raise ValueError('Exact original sodium terminal denominator changed')
    return stock, routes


def predict(inputs, out, cfg):
    verify_runtime()
    stock, routes = verified_stock(cfg)
    roster = terminal_queries(inputs, cfg, stock)
    identify = identity_function()
    census = Counter()
    table = peak_asset(inputs, cfg['asset'], cfg['asset_metadata'])
    all_ids = {mid: set(map(identify, order[:5])) for mid, order in stock.items()}
    if any(None in keys or len(keys) != min(5, len(stock[mid])) for mid, keys in all_ids.items()):
        raise ValueError('Invalid original top-five identities')
    # The existing sodium loader checks the complete mass window. Select only
    # original same-formula positions before comparing peaks or choosing refs.
    bank = sodium_bank(table, roster, routes, dict.fromkeys(stock, ()), identify, census)
    plan = {}
    for mid, (real, anchor, wrong) in roster.items():
        order, eligible = stock[mid], routes[mid]['eligible']
        positions = same_formula_slots(order, identify)
        candidates = {key: refs for key, refs in bank[mid].items() if key in positions}
        refs = selected_references(real, None, candidates, {}, census)
        scores = scan_scores(real, refs, positions)
        slot = decision(scores) if eligible and len(real) == 2 else 0
        pair = None
        if wrong is not None:
            common = selected_references(real, [wrong], candidates, {}, census)
            pair = {name: decision(scan_scores([view], common, positions)) if eligible else 0
                    for name, view in (('paired_real', anchor), ('paired_wrong', wrong))}
        available = sorted(positions[key] for key in refs)
        measured_both = sorted(set.intersection(*(set(row) for row in scores)))
        plan[mid] = dict(swap=slot, paired=pair, reference_slots=available, measured_all_scans=measured_both)
        census['eligible_cases'] += eligible
        census['eligible_two_scans'] += eligible and len(real) == 2
        census['same_formula_rivals'] += eligible and len(positions) > 1
        census['reference_incumbent'] += 1 in available
        census['reference_incumbent_and_rival'] += 1 in available and len(available) > 1
        census['two_scans_measured_incumbent_and_rival'] += len(real) == 2 and 1 in measured_both and len(measured_both) > 1
        census['paired_cases'] += pair is not None
        census['actions'] += bool(slot)
    output_pin = dump(out / PLAN, plan)
    seal = dict(status='sealed', source=SOURCE, cases=CASES, scans=SCANS, policy=POLICY,
                archive=cfg['archive'], stock_sha256=cfg['stock_pin'], prep=cfg['prep'], asset=cfg['asset'],
                plan_sha256=output_pin, no_labels=True, competition_submission=False, new_model_requests=0,
                counts=dict(census))
    print(json.dumps(dict(seal, seal_sha256=dump(out / BLIND_SEAL, seal)), allow_nan=False), flush=True)


def validate_slot(slot, same_formula, eligible):
    if type(slot) is not int or (slot != 0 and (not eligible or slot < 2 or slot not in same_formula)):
        raise ValueError('A protected candidate or noncomparable position was moved')


def rank_after_swap(rank, slot):
    if slot:
        if rank == 1:
            return slot
        if rank == slot:
            return 1
    return rank


def grade(inputs, out, cfg):
    verify_runtime()
    path = pin(kernel_file(inputs, BLIND_REF, BLIND_SEAL), cfg['blind_pin'])
    seal = json.loads(path.read_bytes())
    expected = dict(status='sealed', source=SOURCE, cases=CASES, scans=SCANS, policy=POLICY, archive=cfg['archive'],
                    stock_sha256=cfg['stock_pin'], prep=cfg['prep'], asset=cfg['asset'], no_labels=True,
                    competition_submission=False, new_model_requests=0)
    if any(seal.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected the separately sealed sodium same-slate plan')
    plan = json.loads(pin(path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    stock, routes = verified_stock(cfg)
    aliases = chosen_aliases(inputs, cfg['prep'], SOURCE, CASES)
    if plan.keys() != stock.keys() or stock.keys() != {'m_' + alias for alias in aliases}:
        raise ValueError('Sodium candidate and truth rosters differ')
    train = pq.ParquetFile(source_train(inputs))
    offsets = {query['offset'] for query in aliases.values()}
    offsets.update(query['donor'][0] for query in aliases.values() if query['donor'] is not None)
    labels = fetch(train, offsets, tuple(dict.fromkeys((*META_COLUMNS, 'ionization_mode'))))
    identify, describe = identity_function(), chemistry_factory()
    rows, paired, truths, reach = [], [], set(), Counter()
    for alias, query in aliases.items():
        mid, label = 'm_' + alias, labels[query['offset']]
        info = describe(label['normalized_smiles'])
        answer = identify(label['normalized_smiles'])
        if (info is None or not info[2] or answer is None or answer in truths or label['adduct'] != ADDUCT
                or norm(label['ionization_mode']) != 'positive' or channel(label) != (SOURCE, query['device'])
                or label['precursor_mz'] != query['scan']['precursor_mz']):
            raise ValueError('Detached truth diverges from frozen RIKEN sodium acquisition')
        truths.add(answer)
        order = stock[mid]
        keys = list(map(identify, order))
        if not 1 <= len(keys) <= 25 or None in keys or len(set(keys)) != len(keys):
            raise ValueError('Invalid exact stock candidate identities')
        options = set(same_formula_slots(order, identify).values())
        action = plan[mid]
        eligible = routes[mid]['eligible']
        reference, measured = map(set, (action['reference_slots'], action['measured_all_scans']))
        if not measured <= reference <= options or not eligible and reference:
            raise ValueError('Expected only same-formula eligible measured slots')
        slot = action['swap']
        validate_slot(slot, options, eligible)
        if slot and not {1, slot} <= measured:
            raise ValueError('A swapped position lacked measured comparator coverage')
        rank = keys.index(answer) + 1 if answer in keys else 0
        row = dict(scaffold=info[1], eligible=eligible, stock=rank, onslate=rank_after_swap(rank, slot))
        reach['eligible_cases'] += eligible
        reach['eligible_true_same_formula_rival'] += eligible and rank > 1 and rank in options
        reach['true_with_references'] += rank in reference
        reach['measured_true_rival_with_incumbent'] += rank > 1 and {1, rank} <= measured
        reach['actions'] += bool(slot)
        rows.append(row)
        control = action['paired']
        if query['donor'] is None:
            if control is not None:
                raise ValueError('Unfrozen control acquisition')
            continue
        donor = labels[query['donor'][0]]
        donor_info = describe(donor['normalized_smiles'])
        if (donor_info is None or not donor_info[2] or donor_info[0] == info[0] or donor_info[1] == info[1]
                or channel(donor) != (SOURCE, query['device']) or donor['adduct'] != ADDUCT or control is None
                or control.keys() != {'paired_real', 'paired_wrong'}):
            raise ValueError('Wrong spectrum does not reproduce the independently frozen control')
        for key, ctl_slot in control.items():
            validate_slot(ctl_slot, options, eligible)
            reach[key + '_actions'] += bool(ctl_slot)
        paired.append(dict(row, **{key: rank_after_swap(rank, value) for key, value in control.items()}))
    baseline = metrics(rows, 'stock', 'stock')
    if baseline != cfg['original_metrics'] or len(paired) != seal['counts']['paired_cases']:
        raise ValueError('Independent old ranking or paired case count changed')
    scoped = [row for row in rows if row['eligible']]
    result = dict(status='scored', source=SOURCE, cases=CASES, scans=SCANS, policy=POLICY,
                  stock_sha256=cfg['stock_pin'], blind_seal_sha256=cfg['blind_pin'], original_rank_parity=CASES,
                  individual_rows_exported=False, competition_submission=False, reach=dict(reach), counts=seal['counts'],
                  all=dict(stock=baseline, onslate=metrics(rows, 'onslate', 'stock')),
                  eligible={arm: metrics(scoped, arm, 'stock') for arm in ('stock', 'onslate')},
                  paired={arm: metrics(paired, arm, 'stock') for arm in ('stock', 'paired_real', 'paired_wrong')},
                  paired_real_vs_wrong=metrics(paired, 'paired_real', 'paired_wrong'))
    print(json.dumps(dict(result, result_sha256=dump(out / RESULT, result)), allow_nan=False), flush=True)


def receipt(name, status, ref):
    verified = json.loads((REFS / f'075-msg-sodium-riken-{name}-2026-11-30.json').read_bytes())
    if (verified['status'], verified['ref'], verified['kaggle_status']) != (status, ref, 'COMPLETE'):
        raise ValueError(f'Missing independently verified {name} receipt')
    return verified['result'], verified['aggregate_sha256']


def build(stage, out, blind_pin=None, blind_version=1):
    archive_ref = 'ccjjllt/enveda-075-msg-sodium-riken-v80-archive/1'
    bridge_ref = f'{OWNER}/enveda-075-msg-sodium-riken-bridge/2'
    archive, archive_pin = receipt('v80-source-held', 'VERIFIED_ARCHIVE', archive_ref)
    bridge, bridge_pin = receipt('bridge-v2', 'VERIFIED_BRIDGE', bridge_ref)
    previous, _ = receipt('terminal-score', 'VERIFIED', f'{OWNER}/enveda-075-msg-sodium-riken-terminal-score/1')
    query_pin = bridge['output_sha256']['test.parquet']
    prep = acquisition.prep_pin()
    if ((archive['cases'], archive['scans'], archive['bridge_sha256'], archive['query_sha256']) !=
            (CASES, SCANS, bridge_pin, query_pin) or archive['new_model_requests'] or not archive['stock_last']
            or (bridge['status'], bridge['source'], bridge['adduct'], bridge['cases'], bridge['scans']) !=
            ('BRIDGED', SOURCE, acquisition.ADDUCT, CASES, SCANS) or bridge['labels_exported']
            or bridge['identity_audit_sha256'] != prep['sha256'] or bridge['audited_queries_sha256'] != prep['projection_sha256']
            or (previous['matched_stock_ranks'], previous['cases'], previous['scans']) != (CASES, CASES, SCANS)):
        raise ValueError('Pinned original sodium archive, measurements and truth baseline disagree')
    config = dict(source=SOURCE, archive=dict(archive_ref=archive_ref, archive_pin=archive_pin, gpu_pin=archive['gpu_archive_sha256'],
                               query_pin=query_pin, bridge_ref=bridge_ref, bridge_pin=bridge_pin),
                  prep=prep, stock_pin=previous['stock_sha256'])
    common, shared = acquisition.runtime_parts()
    base, public = acquisition.base, acquisition.public
    spec, asset = asset_pin(OWNER)
    config['asset'] = spec
    declarations = {key: globals()[key] for key in ('BLIND_REF', 'BLIND_SEAL', 'PLAN', 'RESULT', 'SOURCE', 'CASES',
                                                     'SCANS', 'HEAD_SCORE', 'HEAD_MARGIN', 'POLICY')}
    declarations['BLIND_REF'] = f'{OWNER}/{SLUG}-blind/{blind_version}'
    declarations.update(V80=acquisition.BASE_SHA, MAX_REFS=base.MAX_REFS, MAX_ALTERNATIVES=base.MAX_ALTERNATIVES,
                        SEED=base.SEED, META_COLUMNS=base.META_COLUMNS, FIT_QUERY=base.FIT_QUERY, HELD_QUERY=base.HELD_QUERY,
                        ARCHIVE_SEAL=original.BLIND_SEAL, ARCHIVE=original.ARCHIVE, STOCK=original.STOCK,
                        PRE=original.PRE_APEX, POST=original.POST_APEX, APEX=original.APEX,
                        ACTIONS=original.ACTIONS, LIBRARY=original.LIBRARY)
    helpers = (functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'rankings', 'dump')),
               functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               *map(getsource, (frozen_stock, molecular_formula, verified_stock, same_formula_slots)))
    if stage == 'blind':
        config.update(bridge=bridge, asset_metadata=asset['metadata'])
        declarations.update(ASSET=public.ASSET, ASSET_SEAL=public.ASSET_SEAL, FIELDS=public.public.FIELDS,
                            RELEASE_SHA=asset['release_sha256'], RELEASE_MD5=asset['release_md5'],
                            SOURCE_COUNTS=asset['sources'], EXPECTED_ADDUCTS=asset['adducts'])
        parts = (public.peak_asset, terminal_queries, sodium_bank, selected_references, scan_scores, decision, predict)
        mounts, outputs, competition = [archive_ref, bridge_ref, prep['ref'], spec['ref']], [BLIND_SEAL, PLAN], []
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Detached grading requires the exact completed blind seal digest')
        config.update(blind_pin=blind_pin, original_metrics=previous['all']['stock'])
        parts = (base.chemistry_factory, base.channel, base.metrics, validate_slot, rank_after_swap, grade)
        mounts, outputs, competition = [archive_ref, prep['ref'], declarations['BLIND_REF']], [RESULT], [base.COMPETITION]
    entry = predict if stage == 'blind' else grade
    code = '\n\n'.join(('import csv, math\nfrom functools import lru_cache\nfrom io import BytesIO, StringIO', *shared,
                         'from rdkit import Chem', '\n'.join(f'{k} = {v!r}' for k, v in declarations.items()),
                         *helpers, *map(getsource, parts), f'{entry.__name__}(inputs, out, {config!r})')) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competition,
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    report = write_package(out, meta, code.encode(), dict(device='CPU', source=SOURCE, cases=CASES, scans=SCANS,
                           labels_mounted=bool(competition), outputs=outputs, timeout_seconds=1200))
    if stage == 'blind':
        report['ref'] = declarations['BLIND_REF']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--blind-version', type=int, choices=(1, 2), default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
