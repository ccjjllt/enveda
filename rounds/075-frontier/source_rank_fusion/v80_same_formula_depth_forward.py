"""Compare a frozen shallow and deep GLACIER deck under the same request budget."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import v80_same_formula_depth_budget as deck


OWNER = deck.OWNER
SLUG = deck.SLUG + '-forward'
SCORE_SLUG = 'enveda-075-v80-depth-glacier-score'
SEAL, ORDERS, SCORE = ('v80_same_formula_depth_forward_' + name + '.json' for name in ('seal', 'orders', 'score'))
SLOTS = ('shallow', 'extended')
VIEWS = ('real', 'shift', 'paired_real', 'paired_wrong')
POLICY = (
    'Use the frozen equal structure-by-measured-eV budgets, two positive candidate-exclusive GLACIER '
    'energy witnesses, and original measured/mass-shift/same-eV equal-peak wrong-spectrum controls. '
    'Never alter the incumbent or guarded rows. An exclusive nominee moves to second by stable insertion. '
    'Both arms abstain if any same-energy comparison is missing from the shared prediction cache.'
)


def forward():
    frozen, seal = read_deck(DECK_REF, DECK_PIN)
    started = monotonic()
    requests, decks, logical = set(), {}, Counter()
    with TemporaryDirectory(prefix='glacier-depth-') as tmp:
        model, predictor, rdkit, torch = load_model(Path(tmp))
        if any(model.instr_token({'instrument': name}) != INSTRUMENT for name in ('QTOF', 'timsTOF')):
            raise ValueError('The native instrument aliases changed')
        for panel, load in (('e180121', e180_inputs), ('mb110', mb_inputs)):
            stock, scans, _, _, _ = load()
            choices = {}
            for mid, row in frozen[panel].items():
                by_energy = {}
                for scan in scans[mid]:
                    by_energy.setdefault(scan['collision_energy_ev'][0], scan)
                if sorted(by_energy) != row['ev'] or len(row['shallow']) != len(row['extended']):
                    raise ValueError('Frozen budget or measured energies changed')
                candidates = {name: {slot: stock[mid][slot] for slot in row[name]} for name in SLOT_ARMS}
                union = set(candidates['shallow'].values()) | set(candidates['extended'].values())
                for name in SLOT_ARMS:
                    logical[panel, name] += len(candidates[name]) * len(by_energy)
                if not all(model.smiles_ok(literal)[0] for literal in union):
                    choices[mid] = None
                    continue
                jobs = {(literal, ION, INSTRUMENT, energy) for energy in by_energy for literal in union}
                choices[mid] = (list(by_energy.values()), candidates, jobs)
                requests.update(jobs)
            expected = seal['panels'][panel]['per_arm_conditions']
            if any(logical[panel, name] != expected for name in SLOT_ARMS):
                raise ValueError('The two arms did not preserve measured model-condition budget')
            decks[panel] = (choices, scan_donors(scans))
        predictions = prediction_jobs(model, predictor, requests)
    results, counts = {}, {}
    for panel, (choices, donors) in decks.items():
        orders, actions = {}, Counter()
        for mid, row in choices.items():
            if row is None:
                actions['invalid_literal'] += 1
                continue
            scans, candidates, jobs = row
            if any(predictions.get(job) is None for job in jobs):
                actions['missing_prediction'] += 1
                continue
            first, second = [evaluate(scans, candidates[name], predictions, donors) for name in SLOT_ARMS]
            if first[1:] != second[1:] or first[1] != len(scans):
                actions['missing_common_conditions'] += 1
                continue
            paired = len(first[2]) >= 2
            decision = {name: {view: metrics['exclusive'] for view, metrics in result.items()}
                        for name, (result, _, _) in zip(SLOT_ARMS, (first, second), strict=True)}
            orders[mid] = dict(paired=paired, donors=first[2] if paired else [], decisions=decision)
            actions['scoreable'] += 1
            actions['paired'] += paired
            for name, recipe in decision.items():
                for view, slot in recipe.items():
                    actions[name + '/' + view] += slot > 1
        results[panel], counts[panel] = orders, dict(actions)
    report = dict(status='sealed', policy=FORWARD_POLICY, deck_ref=DECK_REF, deck_sha256=DECK_PIN,
                  orders_sha256=emit(out / FORWARD_ORDERS, results), counts=counts, model_conditions=len(requests),
                  logical_conditions={panel: {name: logical[panel, name] for name in SLOT_ARMS} for panel in decks},
                  weight_sha256=WEIGHTS, runtime_rdkit=rdkit, runtime_torch=torch, seconds=round(monotonic()-started, 3),
                  labels_mounted=False, competition_submission=False, individual_literals_exported=False)
    emit(out / FORWARD_SEAL, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def position_after_insertion(rank, slot):
    if slot > 1 and rank == slot + 1:
        return 2
    if slot > 1 and 2 <= rank < slot + 1:
        return rank + 1
    return rank


def grade():
    frozen, _ = read_deck(DECK_REF, DECK_PIN)
    path = file_for(inputs, FORWARD_REF, FORWARD_SEAL)
    seal = json.loads(read_bytes_checked(path, FORWARD_PIN))
    if (seal['status'], seal['policy'], seal['deck_sha256'], seal['labels_mounted']) != (
            'sealed', FORWARD_POLICY, DECK_PIN, False):
        raise ValueError('The blind forward outputs changed')
    orders = json.loads(read_bytes_checked(path.with_name(FORWARD_ORDERS), seal['orders_sha256']))
    identify = identity_function()
    e180_truth, mb_truth, truth_pin = read_truth(identify)
    combined_truth = {(panel, mid): value for panel, truth in (('e180121', e180_truth), ('mb110', mb_truth))
                      for mid, value in truth.items()}
    exposed_identities, exposed_scaffolds, exposure = roster_exposure(combined_truth, identify)
    result = {}
    for panel, load, truth in (('e180121', e180_inputs, e180_truth), ('mb110', mb_inputs, mb_truth)):
        stock = load()[0]
        if stock.keys() != truth.keys() or not orders[panel].keys() <= frozen[panel].keys():
            raise ValueError('Unexpected detached truth or deck decision membership')
        rows, paired, distinct, roster_disjoint = [], [], [], []
        for mid, slate in sorted(stock.items()):
            answer = truth[mid]
            rank = next((i for i, literal in enumerate(slate, 1) if identify(literal) == answer['identity']), 0)
            if panel == 'mb110' and rank != MB_RANK[mid]:
                raise ValueError('The exact independently graded stock did not reproduce')
            row = dict(molecule_id=mid, stock=rank, scaffold=answer['scaffold'] or mid, actions={'stock': False})
            decision = orders[panel].get(mid)
            for name in SLOT_ARMS:
                for view in VIEWS:
                    slot = decision['decisions'][name][view] if decision else 0
                    if slot and (slot not in frozen[panel][mid][name] or not 0 < slot < len(slate)
                                 or formula(slate[slot]) != formula(slate[0])):
                        raise ValueError('A forward decision escapes its frozen same-formula deck')
                    key = name + '/' + view
                    row[key] = position_after_insertion(rank, slot)
                    row['actions'][key] = slot > 1
            rows.append(row)
            if answer['identity'] not in exposed_identities and answer['scaffold'] and answer['scaffold'] not in exposed_scaffolds:
                roster_disjoint.append(row)
            if decision and decision['paired']:
                links = [other for other, _ in decision['donors']]
                if len(links) < 2 or any(truth[other]['identity'] == answer['identity'] for other in links):
                    raise ValueError('A wrong spectrum donor matched the actual held identity')
                paired.append(row)
                if answer['scaffold'] and all(truth[other]['scaffold'] and truth[other]['scaffold'] != answer['scaffold']
                                              for other in links):
                    distinct.append(row)
        comparisons = {}
        for label, members, uses_paired_control in (
            ('all', rows, False), ('released_scaffold_and_identity_disjoint', roster_disjoint, False),
            ('paired', paired, True), ('wrong_scaffold_disjoint', distinct, True),
        ):
            if members:
                arms = ('paired_real', 'paired_wrong') if uses_paired_control else ('real', 'shift')
                comparisons[label] = {
                    'stock_mrr25': aggregate(members, 'stock', 'stock')['mrr25'],
                    'extended_vs_shallow': {view: aggregate(members, 'extended/'+view, 'shallow/'+view) for view in arms},
                    'extended_real_vs_control': aggregate(members, 'extended/'+arms[0], 'extended/'+arms[1])}
        result[panel] = comparisons
    report = dict(status='scored', forward_ref=FORWARD_REF, forward_sha256=FORWARD_PIN, panels=result,
                  roster=dict(**ROSTER, **exposure, checkpoint_specific=False),
                  e180_truth_sha256=truth_pin, competition_submission=False, individual_rows_exported=False)
    emit(out / FORWARD_SCORE, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def build(role, out, relay_dir, deck_pin, forward_pin):
    common = run_path(str(deck.FRONTIER / 'virtual_np/build.py'))
    names, code, mounts = deck.runtime_setup(relay_dir)
    glacier = deck.glacier
    model = glacier.glacier
    names.update(DECK_REF=f'{OWNER}/{deck.SLUG}/1', DECK_PIN=deck_pin, SLOT_ARMS=SLOTS, VIEWS=VIEWS,
                 FORWARD_POLICY=POLICY, FORWARD_SEAL=SEAL, FORWARD_ORDERS=ORDERS, FORWARD_SCORE=SCORE)
    code.append(getsource(deck.read_deck))
    mounts.append(names['DECK_REF'])
    if role == 'blind':
        names.update(INSTRUMENT=model.INSTRUMENT, WEIGHTS=model.WEIGHTS, RUNNER=model.RUNNER,
                     OBJECTIVES=glacier.OBJECTIVES)
        formula = deck.FRONTIER / 'formula_fiddle'
        code.extend(('from tempfile import TemporaryDirectory\nfrom time import monotonic\nfrom math import fsum\n'
                     'import numpy as np',
                     deck.functions(formula / 'catalog_prior.py', ('mounted',)),
                     deck.functions(formula / 'catalog_glacier_rank.py', ('load_model', 'clean_peaks', 'cosine')),
                     deck.functions(formula / 'catalog_np234_glacier.py', ('prediction_jobs',)),
                     *map(getsource, (glacier.peak_matches, glacier.exclusive_signal, glacier.limit_peaks,
                                      glacier.scan_donors, glacier.evaluate, forward))))
        datasets, slug, image, outputs, entry = [model.GLACIER, model.WHEELS], SLUG, model.GL_IMAGE, [SEAL, ORDERS], 'forward()'
    else:
        if not forward_pin or len(forward_pin) != 64:
            raise ValueError('Need the exact verified anonymous forward result')
        names.update(FORWARD_REF=f'{OWNER}/{SLUG}/1', FORWARD_PIN=forward_pin)
        mounts.append(names['FORWARD_REF'])
        datasets = [common['WHEEL'] + '/1']
        deck.scoring_setup(common, names, code, mounts, datasets)
        roster = json.loads(deck.calibrated.ROSTER_RECEIPT.read_bytes())
        if (roster['source_status'], roster['source_receipt']['license']) != ('COMPLETE', 'MIT'):
            raise ValueError('The exact author released roster must be available for the exposure proxy')
        receipt = roster['source_receipt']
        names['ROSTER'] = dict(ref=roster['source'], sha256=receipt['sha256'], revision=receipt['publisher_revision'],
                               filters='MSG release train/validation simulation challenge, known eV')
        mounts.append(names['ROSTER']['ref'])
        code.extend((deck.functions(deck.HERE / 'npx_head_protection.py', ('summary',)),
                     getsource(deck.calibrated.aggregate), getsource(deck.calibrated.roster_exposure),
                     getsource(position_after_insertion), getsource(grade)))
        slug, image, outputs, entry = SCORE_SLUG, common['IMAGE'], [SCORE], 'grade()'
    code.extend(('\n'.join(f'{key}={value!r}' for key, value in names.items()), entry, ''))
    runtime = '\n\n'.join(code).encode()
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=image)
    return deck.write_package(out, meta, runtime, dict(outputs=outputs, labels_mounted=role != 'blind', device='CPU'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('blind', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--relay-dir', type=Path, required=True)
    parser.add_argument('--deck-pin', required=True)
    parser.add_argument('--forward-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
