"""Place the original CASMI C53 donor at rank five or retain the C52 order."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import c53_pubchem_support as support
import casmi2022_c34_formula_reachability as reach
import casmi2022_c34_msbuddy_same_account_score as public
import casmi2022_holdout_assets as acquisition
import casmi2022_native_ce_stage_trace as trace
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c32_c53_isolation as isolation
import casmi2022_v80_c32_terminal_transfer as terminal
import casmi2022_v80_c34_formula_supply as supply
from pluskal_v80_acquisition_archive import write_package


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v80-c53-placement'
REF = f'{public.OWNER}/{SLUG}/1'
SEAL = 'casmi2022_v80_c53_placement_seal.json'
LEDGER = 'casmi2022_v80_c53_placement_orders.json'
RESULT = 'casmi2022_v80_c53_placement_score.json'
POLICY = ('Verify the prior exact 177-row CASMI C52 and C53 replay, including the original Engine2 donor. '
          'Compare untouched C52, original C53 rank two, and the same donor at rank five. '
          'Rank five holds the original C53 candidate membership, first rank, and other relative positions fixed. '
          'A slate shorter than five retains its C53 order. Evaluate the existing 42-case holdout at this stage alone.')


def move_donor(stock, active):
    return stock[:1] + stock[2:5] + stock[1:2] + stock[5:] if active and len(stock) >= 5 else stock


def source_orders(inputs):
    src = file_for(inputs, PRIOR_REF, PRIOR_SEAL)
    original = json.loads(checked(src, PRIOR_PIN))
    if original != PRIOR_RESULT:
        raise ValueError('The exact previous blind seal differs')
    orders = json.loads(checked(src.with_name(PRIOR_LEDGER), original['ledger_sha256']))
    if len(orders) != CASES or roster(orders) != ROSTER_PIN:
        raise ValueError('The prior blind stage roster differs')
    return orders


def blind(inputs, out):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABEL_FILE)):
        raise ValueError('Expected the pinned chemistry runtime and no mounted labels')
    RDLogger.DisableLog('rdApp.*')
    previous = source_orders(inputs)
    archive = file_for(inputs, ARCHIVE['ref'], BLIND_SEAL)
    manifest = json.loads(checked(archive, ARCHIVE['seal']))
    if ((manifest['status'], manifest['cases'], manifest['roster_sha256'], manifest['query_sha256'],
         manifest['no_labels'], manifest['competition_submission']) !=
            ('sealed', CASES, ROSTER_PIN, QUERY_PIN, True, False)):
        raise ValueError('The original blind candidate archive differs')
    buffers = {name: read_slates(checked(archive.with_name(file), STOCK_FILES[file]), sorted(previous))
               for name, file in (('c52', C52_FILE), ('stock', C53_FILE))}
    evidence = json.loads(checked(archive.with_name(E004), STOCK_FILES[E004]))
    engine = evidence['engine2']
    pubchem = evidence.get('pubchem', {})
    if engine.keys() != previous.keys():
        raise ValueError('Unexpected Engine2 candidate roster')
    offers = {}
    selected = changed = short = external = 0
    for mid, recorded in previous.items():
        raw_before = buffers['c52'][mid]
        before = branch_keys(raw_before, metric_identity, strict=True)
        stock = branch_keys(buffers['stock'][mid], metric_identity, strict=True)
        literals = engine[mid]['smiles']
        listed = [literal for literal in literals if literal and literal != 'CCO']
        donor = fingerprint(metric_identity, listed[0]) if listed else None
        active = bool(raw_before[0] != 'CCO' and donor is not None and donor != before[0])
        other = [key for key in before if key != donor] if active else before
        overlay = (other[:1] + [donor] + other[1:])[:25] if active else before
        if (overlay != stock or stock[0] != before[0] or [before, stock] != [recorded['c52'], recorded['stock']]
                or branch_keys(literals, metric_identity) != recorded['c32_stock']):
            raise ValueError('A sealed stock candidate or exact C53 donor decision differs')
        late = move_donor(stock, active)
        if len(late) != len(stock) or set(late) != set(stock) or late[0] != stock[0]:
            raise ValueError('A placement-only intervention changed candidate membership or first rank')
        selected += active
        changed += late != stock
        short += active and len(stock) < 5
        outside_c52 = active and donor not in before
        external += outside_c52
        offer = dict(active=active, late=late)
        if SUPPORT_ARM:
            donor_literal = listed[0] if listed else None
            offer.update(support_for(active, donor_literal, raw_before[0], stock, pubchem.get(mid), metric_identity),
                         external=outside_c52)
            offer[SUPPORT_ARM] = late if offer['support'] == 'unsupported' else stock
        offers[mid] = offer
    if selected != PRIOR_RESULT['stock_overlay']['inserted'] or selected != changed + short:
        raise ValueError('The exact author decisions or rank-five fallback did not reproduce')
    digest = write_json(out / LEDGER, offers)
    result = dict(status='sealed', cases=CASES, roster_sha256=ROSTER_PIN, policy=POLICY, ledger_sha256=digest,
                  prior_isolation_seal_sha256=PRIOR_PIN, exact_c53_stock_byte_parity=True,
                  original_c53_decisions=selected, rank5_order_changes=changed, short_fallbacks=short,
                  external_donors=external, no_labels=True, new_model_requests=0, competition_submission=False)
    if SUPPORT_ARM:
        result['support_counts'] = {name: sum(row['support'] == name for row in offers.values())
                                    for name in ('inactive', 'short', 'unknown', 'supported', 'unsupported')}
    print(json.dumps(dict(result, seal_sha256=write_json(out / SEAL, result))), flush=True)


def grade(inputs, out):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the pinned chemistry runtime')
    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, REF, SEAL)
    seal = json.loads(checked(path, BLIND_PIN_PLACEMENT))
    if ((seal['status'], seal['cases'], seal['roster_sha256'], seal['policy'], seal['prior_isolation_seal_sha256'],
         seal['exact_c53_stock_byte_parity'], seal['original_c53_decisions'], seal['no_labels'],
         seal['new_model_requests'], seal['competition_submission']) !=
            ('sealed', CASES, ROSTER_PIN, POLICY, PRIOR_PIN, True, 95, True, 0, False)):
        raise ValueError('The independently frozen placement seal differs')
    previous = source_orders(inputs)
    placed = json.loads(checked(path.with_name(LEDGER), seal['ledger_sha256']))
    if placed.keys() != previous.keys() or sum(row['active'] for row in placed.values()) != 95:
        raise ValueError('The independently frozen placement roster differs')
    for mid, row in placed.items():
        if row['late'] != move_donor(previous[mid]['stock'], row['active']):
            raise ValueError('The sealed candidate placement differs')
        if SUPPORT_ARM:
            expected = row['late'] if row['support'] == 'unsupported' else previous[mid]['stock']
            if row[SUPPORT_ARM] != expected:
                raise ValueError('The sealed C41-supported arm differs from its prespecified position')
    exposure = file_for(inputs, GRADE['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, GRADE['exposure']))
    witness = audit['eligible_ids']
    eligible = json.loads(checked(exposure.with_name(witness['file']), GRADE['eligible']))
    if (audit['status'] != 'AUDITED' or audit['cases'] != CASES or audit['blind_roster_sha256'] != ROSTER_PIN
            or audit['assets']['blind'] != dict(ref=ORIGINAL_BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or witness['sha256'] != GRADE['eligible'] or (len(eligible), len(set(eligible))) != (42, 42)):
        raise ValueError('The independent CASMI scaffold holdout differs')
    labels = reproduce_labels(inputs, GRADE['public_release'])
    if labels.keys() != previous.keys() or not set(eligible) <= labels.keys():
        raise ValueError('The exact external label roster differs')
    ranks = []
    for mid in eligible:
        truth = fingerprint(metric_identity, labels[mid])
        if truth is None:
            raise ValueError('A detached truth cannot be normalized')
        stages = dict(c52=previous[mid]['c52'], stock=previous[mid]['stock'], rank5=placed[mid]['late'])
        if SUPPORT_ARM:
            stages[SUPPORT_ARM] = placed[mid][SUPPORT_ARM]
        ranked = {arm: slate.index(truth) + 1 if truth in slate else 0 for arm, slate in stages.items()}
        if SUPPORT_ARM:
            ranked.update({key: placed[mid][key] for key in ('active', 'support', 'formula', 'external')})
        ranks.append(ranked)
    policies = [('c52', 'stock'), ('c52', 'rank5'), ('stock', 'rank5')]
    if SUPPORT_ARM:
        policies.extend((('stock', SUPPORT_ARM), ('rank5', SUPPORT_ARM)))

    def compare(group):
        return {f'{base}->{arm}': score_stage([dict(stock_rank=row[base], guarded_rank=row[arm])
                                               for row in group], 'rank') for base, arm in policies} if group else {}

    comparisons = compare(ranks)
    stock_to_late = comparisons['stock->rank5']
    if (comparisons['c52->stock'] != GRADE['previous_c52_stock']
            or any(stock_to_late[key][direction] for key in ('top1', 'top25') for direction in ('gained', 'lost'))):
        raise ValueError('The historical C52/C53 metrics or protected placement cutoffs differ')
    result = dict(status='scored', policy=POLICY, blind_seal_sha256=BLIND_PIN_PLACEMENT, blind_cases=CASES, graded_cases=42,
                  original_c53_decisions=seal['original_c53_decisions'], short_fallbacks=seal['short_fallbacks'],
                  exact_c53_stock_byte_parity=True, previous_c52_stock_reproduced=True, comparisons=comparisons,
                  individual_rows_exported=False, new_model_requests=0, competition_submission=False)
    if SUPPORT_ARM:
        result['groups'] = {name: dict(cases=len(group), comparisons=compare(group))
                            for name, group in selected_groups(ranks).items()}
    print(json.dumps(dict(result, result_sha256=write_json(out / RESULT, result))), flush=True)


def build(stage, out, author, blind_pin=None, pubchem_support=False):
    prior = json.loads((REFS / '075-casmi2022-v80-c32-c53-isolation-blind-2026-11-30.json').read_bytes())
    prior_score = json.loads((REFS / '075-casmi2022-v80-c32-c53-isolation-score-2026-11-30.json').read_bytes())
    source = prior['result']
    if ((prior['ref'], prior['status'], source['policy'], source['cases'], source['roster_sha256'],
         source['stock_files'], source['c53_stock_byte_parity'], source['stock_overlay']['inserted']) !=
            (isolation.BLIND, 'VERIFIED_BLIND', isolation.POLICY, panel.CASES, panel.ROSTER_PIN,
             isolation.STOCK_FILES, True, 95)
            or (prior_score['status'], prior_score['result']['blind_seal_sha256'], prior_score['result']['graded_cases']) !=
            ('VERIFIED', prior['aggregate_sha256'], 42)):
        raise ValueError('The verified prior C53 parity and score receipts are required')
    pins = trace.input_pins()
    archive = pins['missing']
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    metric, _ = isolation.author_cells(author)
    values = {name: getattr(panel, name) for name in ('CASES', 'ROSTER_PIN', 'QUERY_PIN', 'BLIND_SEAL', 'BLIND_PIN',
              'LABEL_REF', 'LABEL_FILE', 'LABEL_PIN', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'EXPOSURE_FILE')}
    values.update({name: globals()[name] for name in ('REF', 'SEAL', 'LEDGER', 'RESULT', 'POLICY')})
    slug = SLUG
    if pubchem_support:
        slug = SLUG.replace('c53-placement', 'c53-pc-support')
        values.update(REF=f'{public.OWNER}/{slug}/1', POLICY=POLICY + ' ' + support.POLICY)
        for name in ('SEAL', 'LEDGER', 'RESULT'):
            values[name] = values[name].replace('c53_placement', 'c53_pc_support')
    values['SUPPORT_ARM'] = support.ARM if pubchem_support else None
    values.update(PRIOR_REF=isolation.BLIND, PRIOR_SEAL=isolation.SEAL, PRIOR_LEDGER=isolation.LEDGER,
                  PRIOR_RESULT=source, PRIOR_PIN=prior['aggregate_sha256'], ARCHIVE=archive, STOCK_FILES=isolation.STOCK_FILES,
                  C52_FILE=isolation.C52_FILE, C53_FILE=isolation.C53_FILE, E004='e004_candidate_inputs.json')
    header = ('from pathlib import Path\nfrom hashlib import sha256\nfrom math import fsum\n'
              'import csv, json, subprocess, sys\nfrom io import StringIO\n'
              'inputs = Path("/kaggle/input"); out = Path("/kaggle/working")')
    helpers = [*map(getsource, (reach.file_for, reach.checked, trace.roster, trace.write_json, trace.fingerprint,
                                source_orders, move_donor)), metric]
    if stage == 'blind':
        prefix = ''
        names, entry = [values['SEAL'], values['LEDGER']], 'blind(inputs,out)'
        mounts = [isolation.BLIND, archive['ref']]
        helpers.extend(map(getsource, (terminal.read_slates, trace.branch_keys, blind)))
        if pubchem_support:
            helpers.append(getsource(support.support_for))
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Use the exact completed placement blind SHA-256')
        public_asset = json.loads((REFS / '075-casmi2022-msbuddy-public-grade-asset-2026-11-30.json').read_bytes())
        if (public_asset['status'], public_asset['ref']) != ('VERIFIED', public.PUBLIC_REF):
            raise ValueError('The independent public label witness is unavailable')
        detached = {name: pins[name] for name in ('exposure_ref', 'exposure', 'eligible')}
        detached.update(public_release=public_asset['expected_archive'],
                        previous_c52_stock=prior_score['result']['comparisons']['c52->stock'])
        values.update(GRADE=detached, BLIND_PIN_PLACEMENT=blind_pin, ORIGINAL_BLIND_REF=panel.BLIND_REF,
                      BLIND_FILE=panel.BLIND_FILE, MIRROR=supply.MIRROR, PUBLIC_REF=public.PUBLIC_REF,
                      PUBLIC_SEAL=public.PUBLIC_SEAL, ARMS=('stock', 'guarded'))
        prefix = Path(acquisition.__file__).read_text().split('\ndef package(destination):', 1)[0] + '\npublic_roster=roster'
        score = getsource(trace.score_stage).replace('missing', 'stock').replace('measured', 'guarded')
        helpers += [score, *map(getsource, (public.acquisition_key, public.reproduce_labels, grade))]
        slug, names, entry = slug + '-score', [values['RESULT']], 'grade(inputs,out)'
        mounts = [values['REF'], isolation.BLIND, supply.MIRROR, public.PUBLIC_REF, detached['exposure_ref']]
        if pubchem_support:
            helpers.append(getsource(support.selected_groups))
    runtime = '\n\n'.join((prefix, header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key}={value!r}' for key, value in values.items()), *helpers, entry)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{public.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', outputs=names, labels_mounted=stage == 'grade',
                                                          timeout_seconds=1500, new_model_requests=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--author', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--pubchem-support', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
