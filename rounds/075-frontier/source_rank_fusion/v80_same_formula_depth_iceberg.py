"""Assess the frozen same-formula depth deck with the released ICEBERG 2.1 model."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import v80_same_formula_depth_budget as deck
import v80_same_formula_depth_forward as comparison


OWNER = deck.OWNER
SLUG = 'enveda-075-depth-iceberg21'
SEAL, ORDERS, SCORE = (f'v80_depth_iceberg21_{part}.json' for part in ('seal', 'orders', 'score'))
POLICY = (
    'Use the exact same frozen equal-budget depth decks and candidate-exclusive thresholds as the GLACIER '
    'experiment. Simulate protonated candidates using the sealed author ICEBERG 2.1 MSG known-energy weights, '
    'the query scan precursor, and exact measured eV; map the two frozen instruments to QTOF. Use separate '
    'observed, +0.073 Da shift, and same-instrument same-eV wrong-spectrum views with matched peak counts. '
    'Preserve the incumbent and guarded rows; move at most one candidate to second by stable insertion. '
    'Skip both decks for the query if any frozen condition lacks a usable prediction.'
)


def forward():
    frozen, seal = read_deck(DECK_REF, DECK_PIN)
    start = monotonic()
    requests, planned, budgets, energies = set(), {}, Counter(), {}
    for panel, load in (('e180121', e180_inputs), ('mb110', mb_inputs)):
        stock, scans, _, _, _ = load()
        choices, levels = {}, Counter()
        for mid, row in frozen[panel].items():
            by_energy = {}
            for scan in scans[mid]:
                by_energy.setdefault(scan['collision_energy_ev'][0], scan)
            width = len(row['shallow'])
            if (sorted(by_energy) != row['ev'] or not 2 <= width == len(row['extended']) <= 5
                    or any(row[arm][0] != 0 for arm in SLOT_ARMS)):
                raise ValueError('Frozen depth candidate budget or measured energy changed')
            slots = {arm: {slot: stock[mid][slot] for slot in row[arm]} for arm in SLOT_ARMS}
            literals = set(slots['shallow'].values()) | set(slots['extended'].values())
            jobs = {(literal, ION, INSTRUMENT, energy): (literal, scan['precursor_mz'], energy)
                    for energy, scan in by_energy.items() for literal in literals}
            if any(not isfinite(mass) or mass <= 0 for _, mass, _ in jobs.values()):
                raise ValueError('Unexpected frozen measured precursor')
            for arm in SLOT_ARMS:
                budgets[panel, arm] += len(slots[arm]) * len(by_energy)
            for energy in by_energy:
                levels[str(energy)] += width
            choices[mid] = (list(by_energy.values()), slots, jobs)
            requests.update(jobs.values())
        if any(budgets[panel, arm] != seal['panels'][panel]['per_arm_conditions'] for arm in SLOT_ARMS):
            raise ValueError('ICEBERG changed the exact logical forward budget')
        planned[panel], energies[panel] = (choices, scan_donors(scans)), dict(levels)

    conditions = sorted(requests)
    with TemporaryDirectory(prefix='iceberg-depth-') as tmp:
        predicted, runtime = native_predictions(Path(tmp), conditions)

    decisions, counts = {}, {}
    for panel, (choices, donors) in planned.items():
        positions, actions = {}, Counter(planned=len(choices))
        for mid, (scans, slots, jobs) in choices.items():
            estimates = {condition: predicted[request] for condition, request in jobs.items()}
            if any(result is None for result in estimates.values()):
                actions['missing_prediction'] += 1
                continue
            first, second = [evaluate(scans, slots[arm], estimates, donors) for arm in SLOT_ARMS]
            if first[1:] != second[1:] or first[1] != len(scans):
                actions['missing_common_conditions'] += 1
                continue
            paired = len(first[2]) >= 2
            choice = {arm: {view: metrics['exclusive'] for view, metrics in results.items()}
                      for arm, (results, _, _) in zip(SLOT_ARMS, (first, second), strict=True)}
            positions[mid] = dict(paired=paired, donors=first[2] if paired else [], decisions=choice)
            actions['scoreable'] += 1
            actions['paired'] += paired
            for arm, views in choice.items():
                for view, slot in views.items():
                    actions[arm + '/' + view] += slot > 1
        decisions[panel], counts[panel] = positions, dict(actions)

    report = dict(status='sealed', policy=FORWARD_POLICY, deck_ref=DECK_REF, deck_sha256=DECK_PIN,
                  orders_sha256=emit(out / FORWARD_ORDERS, decisions), counts=counts,
                  model_conditions=len(conditions), nonempty_conditions=sum(bool(value and any(value[1]))
                                                                            for value in predicted.values()),
                  condition_sha256=sha256(json.dumps(conditions, allow_nan=False).encode()).hexdigest(),
                  logical_conditions={panel: {arm: budgets[panel, arm] for arm in SLOT_ARMS} for panel in planned},
                  per_arm_conditions_by_ev=energies, asset_sha256=ASSET['seal'], runtime_sha256=RUNTIME['seal'],
                  environment=runtime, seconds=round(monotonic()-start, 3), labels_mounted=False,
                  competition_submission=False, individual_literals_exported=False)
    emit(out / FORWARD_SEAL, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def author_setup():
    ice = deck.calibrated
    asset = json.loads(ice.ASSET_RECEIPT.read_bytes())
    runtime = json.loads((deck.REFS / '075-iceberg21-cpu-runtime-2026-12-01.json').read_bytes())
    weights, environment = asset['result'], runtime['result']
    smoke = environment['smoke']
    if ((asset['status'], asset['kaggle_status'], runtime['status'], runtime['kaggle_status']) != (
            'VERIFIED_ASSET_SEAL', 'COMPLETE', 'VERIFIED_RUNTIME_SEAL', 'COMPLETE')
            or weights['training']['supported_adducts'] != [ice.ION]
            or ice.INSTRUMENT not in weights['training']['supported_instruments']
            or environment['source_asset_seal_sha256'] != asset['aggregate_sha256']
            or smoke['checkpoint_weights_only'] is not True):
        raise ValueError('Require sealed author assets and the verified compatible CPU runtime')
    constants = {name: getattr(ice, name) for name in ('ASSET_SEAL', 'RUNTIME_SEAL', 'GEN', 'INTEN', 'SOURCE_ZIP')}
    constants.update(INSTRUMENT=ice.INSTRUMENT,
                     ASSET=dict(ref=asset['ref'], seal=asset['aggregate_sha256'], commit=weights['source']['commit'],
                                source_pin=weights['source']['sha256'], checkpoints=weights['checkpoints']),
                     RUNTIME=dict(ref=runtime['ref'], seal=runtime['aggregate_sha256'], python=environment['python'],
                                  wheelhouse=environment['wheelhouse'], torch=smoke['versions']['torch'],
                                  rdkit=smoke['versions']['rdkit'],
                                  allowed_checkpoint_metadata=smoke['allowed_checkpoint_metadata']),
                     FORWARD_CODE=getsource(ice.author_forward) + '\n\nimport sys\nauthor_forward(*sys.argv[1:])\n')
    code = [getsource(ice.file_sha256), getsource(ice.native_predictions)]
    return constants, code, [asset['ref'], runtime['ref']]


def build(role, out, relay_dir, deck_pin, forward_pin, forward_version, version):
    common = run_path(str(deck.FRONTIER / 'virtual_np/build.py'))
    names, code, mounts = deck.runtime_setup(relay_dir)
    names.update(DECK_REF=f'{OWNER}/{deck.SLUG}/1', DECK_PIN=deck_pin, SLOT_ARMS=comparison.SLOTS,
                 VIEWS=comparison.VIEWS, FORWARD_POLICY=POLICY, FORWARD_SEAL=SEAL, FORWARD_ORDERS=ORDERS,
                 FORWARD_SCORE=SCORE)
    code.append(getsource(deck.read_deck))
    mounts.append(names['DECK_REF'])
    datasets = [common['WHEEL'] + '/1']
    if role == 'blind':
        constants, author_code, author_mounts = author_setup()
        glacier = deck.glacier
        names.update(constants, OBJECTIVES=glacier.OBJECTIVES)
        code.extend(('from tempfile import TemporaryDirectory\nfrom time import monotonic\nfrom math import fsum\n'
                     'import numpy as np',
                     deck.functions(deck.FRONTIER / 'formula_fiddle/catalog_glacier_rank.py', ('clean_peaks', 'cosine')),
                     *map(getsource, (glacier.peak_matches, glacier.exclusive_signal, glacier.limit_peaks,
                                      glacier.scan_donors, glacier.evaluate)), *author_code, getsource(forward)))
        mounts.extend(author_mounts)
        slug, outputs, entry = SLUG, [SEAL, ORDERS], 'forward()'
    else:
        if not forward_pin or len(forward_pin) != 64:
            raise ValueError('Need the exact completed blind seal')
        names.update(FORWARD_REF=f'{OWNER}/{SLUG}/{forward_version}', FORWARD_PIN=forward_pin)
        mounts.append(names['FORWARD_REF'])
        deck.scoring_setup(common, names, code, mounts, datasets)
        roster = json.loads(deck.calibrated.ROSTER_RECEIPT.read_bytes())
        if (roster['source_status'], roster['source_receipt']['license']) != ('COMPLETE', 'MIT'):
            raise ValueError('The released simulation roster is required for the exposure proxy')
        source = roster['source_receipt']
        names['ROSTER'] = dict(ref=roster['source'], sha256=source['sha256'], revision=source['publisher_revision'],
                               filters='MSG release train/validation simulation challenge, known eV')
        mounts.append(names['ROSTER']['ref'])
        code.extend((deck.functions(deck.HERE / 'npx_head_protection.py', ('summary',)),
                     getsource(deck.calibrated.aggregate), getsource(deck.calibrated.roster_exposure),
                     getsource(comparison.position_after_insertion), getsource(comparison.grade)))
        slug, outputs, entry = SLUG + '-score', [SCORE], 'grade()'
    code.extend(('\n'.join(f'{key}={value!r}' for key, value in names.items()), entry, ''))
    runtime = '\n\n'.join(code).encode()
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return deck.write_package(out, meta, runtime, dict(outputs=outputs, labels_mounted=role == 'score', device='CPU'),
                              version=version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('blind', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--relay-dir', type=Path, required=True)
    parser.add_argument('--deck-pin', required=True)
    parser.add_argument('--forward-pin')
    parser.add_argument('--forward-version', type=int, default=1)
    parser.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
