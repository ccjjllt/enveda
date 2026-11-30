"""Score the sealed late-interaction arms on the original measured holdouts."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as casmi
import mb110_v80_deep_c34_score as massbank
import sim_pair_real_blind as blind
from real_trace_build import functions
from sim_pair_fit import GLACIER_SLUG as GLACIER_FIT_SLUG, SLUG as FIT_SLUG


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-sim-pair-evaluation-score'
GLACIER_SLUG = SLUG + '-glacier'
SEAL = 'sim_pair_evaluation_prediction_seal.json'
PREDICTIONS = 'sim_pair_evaluation_predictions.json'
RESULT = 'sim_pair_evaluation_grade.json'
ROWS = 'sim_pair_evaluation_ranks.csv'
MODELS = ('real_only', 'sim_to_real')
MODEL_COMPARISONS = (('sim_to_real', 'stock'), ('real_only', 'stock'), ('sim_to_real', 'real_only'))
PRIMARY_COMPARISON = 'sim_to_real_real_guarded_vs_real_only_real_guarded'
VIEWS = ('real', 'wrong', 'zero')
MODES = ('raw', 'guarded')
ARMS = ('stock', *(f'{model}_{view}_{mode}' for model in MODELS for view in VIEWS for mode in MODES))
PANEL_CASES = {'mb110': 110, 'casmi42': 177}
SCORING_CASES = {'mb110': 110, 'casmi42': 42}
POLICY = (
    'Recompute original official ranks on the fixed MassBank 110 roster and the audited CASMI 42 subset. '
    'Compare paired real-only and simulation-to-real rankings at equal model budget. Verify the sealed literal orders, '
    'unchanged candidate membership, matched donors, exact top-five formula mask, protections, and zero-view ties. '
    'Separate same-acquisition wrong donors within 10 ppm from the 10–1000 ppm sensitivity subset. Exclude a donor '
    'with unusable corresponding scans or the same official truth identity from wrong-view comparisons only. '
    'Bootstrap by generic scaffold cluster.'
)


def casmi_labels(inputs, pin, roster):
    audit_path = file_for(inputs, pin['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(audit_path, pin['exposure_sha256']))
    members = audit['eligible_ids']
    eligible = json.loads(checked(audit_path.with_name(members['file']), pin['eligible_sha256']))
    path = file_for(inputs, CASMI_LABEL_REF, LABEL_MANIFEST)
    manifest = json.loads(checked(path, LABEL_MANIFEST_PIN))
    labels = list(csv.DictReader(StringIO(checked(path.with_name(LABEL_FILE), CASMI_LABEL_PIN).decode())))
    keys = [row['molecule_id'] for row in labels]
    if (audit['status'] != 'AUDITED' or audit['cases'] != PANEL_CASES['casmi42']
            or audit['blind_roster_sha256'] != ROSTER_PIN or audit['competition_submission'] is not False
            or audit['assets']['blind'] != dict(ref=ORIGINAL_CASMI_BLIND, manifest_sha256=ORIGINAL_CASMI_BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=CASMI_LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or members['sha256'] != pin['eligible_sha256'] or len(eligible) != SCORING_CASES['casmi42']
            or len(set(eligible)) != len(eligible) or not set(eligible) <= set(roster)
            or manifest['status'] != 'sealed' or manifest['mode'] != 'labels' or not manifest['labels_exported']
            or manifest['cohort_roster_sha256'] != ROSTER_PIN or manifest['cases'] != PANEL_CASES['casmi42']
            or manifest['outputs'][LABEL_FILE]['sha256'] != CASMI_LABEL_PIN
            or len(keys) != PANEL_CASES['casmi42'] or set(keys) != set(roster)
            or sha256(''.join(mid + '\n' for mid in keys).encode()).hexdigest() != ROSTER_PIN):
        raise ValueError('CASMI labels or the strict audited 42-case roster differ')
    previous = file_for(inputs, pin['reference_ref'], pin['reference_file'])
    verified = json.loads(checked(previous, pin['reference_sha256']))
    rows = list(csv.DictReader(StringIO(checked(previous.with_name(pin['rank_file']), pin['rank_sha256']).decode())))
    control = {row['molecule_id']: int(row['measured_v4']) for row in rows}
    if (verified['status'] != 'scored' or verified['cases'] != SCORING_CASES['casmi42']
            or verified['competition_submission'] is not False or verified['paired_sha256'] != pin['rank_sha256']
            or verified['measured']['prediction_seal_sha256'] != pin['stock_seal_sha256']
            or verified['measured']['eligible_ids_sha256'] != pin['eligible_sha256']
            or len(rows) != SCORING_CASES['casmi42'] or control.keys() != set(eligible)):
        raise ValueError('The earlier measured-v4 stock score does not bind the audited 42 cases')
    groups = {mid: f'casmi42:{index}' for index, group in enumerate(scaffold_groups(labels, eligible)) for mid in group}
    return labels, control, groups


def verify_orders(mid, predicted, original, literal, donor, has_usable_scans):
    stock = predicted['stock']
    if stock != literal or stock != original['stock'] or not 1 <= len(stock) <= 25:
        raise ValueError(f'Changed literal original stock at {mid}')
    formulae = [molecular_formula(s) for s in stock[:5]]
    same = [pos for pos, formula in enumerate(formulae) if formula is not None and formula == formulae[0]]
    if (type(predicted['protected']) is not bool or predicted['protected'] is not original['protected']
            or predicted['same_formula_top_five'] != original['same_formula_top_five']
            or predicted['same_formula_top_five'] != same or predicted['donor'] != donor):
        raise ValueError(f'Changed original formula, protection, or wrong donor at {mid}')
    canonical = list(range(len(stock)))
    scoreable = predicted['scoreable']
    if (not isinstance(scoreable, list) or any(type(pos) is not int for pos in scoreable)
            or len(scoreable) != len(set(scoreable)) or not set(scoreable) <= set(canonical)
            or (scoreable and not has_usable_scans)):
        raise ValueError(f'Invalid scoreable candidate positions at {mid}')
    orders = predicted['orders']
    if set(orders) != set(ARMS) or orders['stock'] != canonical:
        raise ValueError(f'Wrong prediction arms or stock order at {mid}')
    for model in MODELS:
        for view in VIEWS:
            for mode in MODES:
                order = orders[f'{model}_{view}_{mode}']
                if view == 'wrong' and donor is None:
                    if order is not None:
                        raise ValueError(f'Wrong score without a sealed donor at {mid}')
                    continue
                if (not isinstance(order, list) or any(type(pos) is not int for pos in order)
                        or sorted(order) != canonical):
                    raise ValueError(f'Changed candidate membership at {mid}/{model}/{view}/{mode}')
                if view == 'zero':
                    movable = set()
                elif mode == 'raw':
                    movable = set(scoreable)
                else:
                    movable = (set() if original['protected'] or 0 not in scoreable
                               else set(same).intersection(scoreable))
                if any(index != pos and index not in movable for index, pos in enumerate(order)):
                    raise ValueError(f'Changed an immovable candidate rank at {mid}/{model}/{view}/{mode}')
    return orders


def score_panel(panel, original, predicted, stock, labels, control, groups, identify):
    roster = set(original)
    truths = {label['molecule_id']: identify(label['truth_smiles']) for label in labels}
    if (len(original) != PANEL_CASES[panel] or set(predicted) != roster or set(stock) != roster
            or len(labels) != len(truths) or truths.keys() != roster or None in truths.values()
            or len(control) != SCORING_CASES[panel] or control.keys() != groups.keys()
            or len({truths[mid] for mid in control}) != len(control)):
        raise ValueError(f'Candidate, blind, and independently scored rosters differ for {panel}')
    labels = {label['molecule_id']: label for label in labels}

    def usable(scan):
        try:
            _, mask = prepare_peaks(*scan['peaks'])
            return bool(mask.any())
        except ValueError:
            return False

    scan_support = {mid: [usable(r) for r in datum['scans']] for mid, datum in original.items()}
    rows = []
    for mid, datum in original.items():
        case = predicted[mid]
        use = [index for index, valid in enumerate(scan_support[mid]) if valid]
        donor = datum['donor']
        donor_group = 'none'
        observed = donor
        if donor is not None:
            other, maximum, mean, strict = (donor[key] for key in ('id', 'maximum_ppm', 'mean_ppm', 'strict'))
            if (other not in truths or other == mid or not isfinite(mean) or not isfinite(maximum)
                    or not 0 <= mean <= maximum <= 1000 or type(strict) is not bool or strict != (maximum <= 10)):
                raise ValueError(f'Invalid matched wrong-spectrum metadata at {mid}')
            if (not use or len(scan_support[other]) != len(scan_support[mid])
                    or any(not scan_support[other][index] for index in use)):
                observed, donor_group = None, 'unscorable'
            elif truths[mid] == truths[other]:
                donor_group = 'same_identity'
            else:
                donor_group = 'strict10' if strict else 'sensitivity10to1000'
        orders = verify_orders(mid, case, datum, stock[mid], observed, bool(use))
        if mid not in control:
            continue
        ids = [identify(literal) for literal in stock[mid]]
        if len(ids) != len(set(ids)) or None in ids:
            raise ValueError(f'Invalid official candidate identities at {mid}')
        truth, label = truths[mid], labels[mid]
        if panel == 'mb110' and truth[0] != label['candidate_id']:
            raise ValueError(f'MassBank official identity differs at {mid}')
        index = ids.index(truth) if truth in ids else -1
        ranks = {arm: (None if order is None else order.index(index) + 1 if index >= 0 else 0)
                 for arm, order in orders.items()}
        expected = control[mid]
        if panel == 'mb110':
            if (ranks['stock'], label['source'], label['scaffold']) != tuple(expected):
                raise ValueError(f'MassBank previously scored stock parity changed at {mid}')
        elif ranks['stock'] != expected:
            raise ValueError(f'CASMI previously scored measured stock parity changed at {mid}')
        rows.append(dict(panel=panel, molecule_id=mid, source=label.get('source', 'CASMI2022'),
                         scaffold=groups[mid], protected=datum['protected'], scoreable=len(case['scoreable']),
                         all_candidates=len(ids), donor_group=donor_group, donor=donor['id'] if donor else None,
                         donor_maximum_ppm=donor['maximum_ppm'] if donor else None, **ranks))
    return rows


def compare(rows, arm, control, draws):
    import numpy as np

    def rr(rank):
        return 1. / rank if rank else 0.

    difference = [rr(row[arm]) - rr(row[control]) for row in rows]
    by_scaffold = defaultdict(list)
    for row, delta in zip(rows, difference, strict=True):
        by_scaffold[row['scaffold']].append((delta, int(row[arm] == 1) - int(row[control] == 1)))
    groups = sorted(by_scaffold)
    sums = np.array([[fsum(values) for values in zip(*by_scaffold[group], strict=True)] for group in groups])
    sizes = np.array([len(by_scaffold[group]) for group in groups])
    intervals = np.quantile(sums[draws].sum(1) / sizes[draws].sum(1)[:, None], [.025, .975], axis=0).T.tolist()
    names = [f"{row['panel']}/{row['molecule_id']}" for row in rows]
    effects = {}
    for depth in (1, 25):
        gained, lost = [], []
        for name, row in zip(names, rows, strict=True):
            t, c = 0 < row[arm] <= depth, 0 < row[control] <= depth
            if t and not c:
                gained.append(name)
            if c and not t:
                lost.append(name)
        effects[f'top{depth}'] = dict(gained=len(gained), lost=len(lost), gained_ids=gained, lost_ids=lost)
    return dict(cases=len(rows), scaffold_clusters=len(groups), delta_mrr25=fsum(difference) / len(rows),
                paired_scaffold_ci95=intervals[0], paired_r_at_1_scaffold_ci95=intervals[1],
                delta_r_at_1=(effects['top1']['gained'] - effects['top1']['lost']) / len(rows), **effects)


def summarize(rows, donor_controls=False):
    import numpy as np

    if not rows:
        return dict(cases=0, scaffold_clusters=0, arms={}, comparisons={})
    scopes = tuple(a for a in ARMS if donor_controls or '_wrong_' not in a)
    arms = {}
    for arm in scopes:
        ranks = [row[arm] for row in rows]
        if None in ranks:
            raise ValueError(f'Incompletely matched rows in a paired comparison: {arm}')
        n = len(ranks)
        top1, top25 = ranks.count(1), sum(rank > 0 for rank in ranks)
        arms[arm] = dict(mrr25=fsum(1. / rank for rank in ranks if rank) / n, r_at_1=top1 / n,
                         top1=top1, top25=top25)
    comparisons = []
    views = VIEWS if donor_controls else ('real', 'zero')
    for mode in MODES:
        for view in views:
            comparisons.extend((f'{arm}_{view}_{mode}', 'stock' if control == 'stock' else f'{control}_{view}_{mode}')
                               for arm, control in MODEL_COMPARISONS)
        if donor_controls:
            comparisons.extend((f'{model}_real_{mode}', f'{model}_wrong_{mode}') for model in MODELS)
    count = len({row['scaffold'] for row in rows})
    draw = np.random.default_rng(20261130).integers(0, count, (4096, count))
    return dict(cases=len(rows), scaffold_clusters=count, arms=arms,
                comparisons={f'{arm}_vs_{control}': compare(rows, arm, control, draw) for arm, control in comparisons})


def grade(inputs, out, prediction_ref, prediction_pin, blind_ref, pins):
    from rdkit import RDLogger

    path = file_for(inputs, prediction_ref, SEAL)
    sealed = json.loads(checked(path, prediction_pin))
    if (sealed['status'] != 'sealed' or sealed['no_labels'] is not True or sealed['competition_submission'] is not False
            or sealed['blind']['ref'] != blind_ref or not re.fullmatch('[a-f0-9]{64}', sealed['blind']['sha256'])
            or not re.fullmatch(rf'[a-z0-9_-]+/{FIT_SLUG}/[1-9][0-9]*', sealed['fit']['ref'])
            or not re.fullmatch('[a-f0-9]{64}', sealed['fit']['sha256']) or sealed['output']['file'] != PREDICTIONS):
        raise ValueError('Expected the sealed independent late-interaction predictions')
    raw = checked(path.with_name(PREDICTIONS), sealed['output']['sha256'])
    predicted = json.loads(raw)
    path = file_for(inputs, blind_ref, BLIND_SEAL)
    frozen = json.loads(checked(path, sealed['blind']['sha256']))
    peaks = checked(path.with_name(BLIND_SPECTRA), frozen['output']['sha256'])
    original = json.loads(peaks)
    if (len(raw) != sealed['output']['bytes'] or frozen['status'] != 'sealed' or frozen['no_labels'] is not True
            or frozen['competition_submission'] is not False or frozen['new_model_requests'] or frozen['policy'] != BLIND_POLICY
            or frozen['output']['file'] != BLIND_SPECTRA or len(peaks) != frozen['output']['bytes']
            or set(original) != set(predicted) or set(original) != set(PANEL_CASES)):
        raise ValueError('Sealed predictions and original blind candidate assets differ')
    mb_pin, ca_pin = pins['mb110'], pins['casmi42']
    stock = {}
    for panel, config in pins.items():
        source = frozen['inputs'][panel]
        if (source['ref'] != config['stock_ref'] or source['seal_sha256'] != config['stock_seal_sha256']
                or source['files'].get(config['stock_file']) != config['stock_sha256']):
            raise ValueError(f'Wrong original stock archive for {panel}')
        path = file_for(inputs, config['stock_ref'], config['stock_file'])
        stock[panel] = original_slates(checked(path, config['stock_sha256']))

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    mb = label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent)
    mb_groups = {row['molecule_id']: f"mb110:{row['scaffold']}" for row in mb}
    ca, ca_control, ca_groups = casmi_labels(inputs, ca_pin, original['casmi42'])
    rows = {
        'mb110': score_panel('mb110', original['mb110'], predicted['mb110'], stock['mb110'],
                             mb, mb_pin['expected'], mb_groups, identify),
        'casmi42': score_panel('casmi42', original['casmi42'], predicted['casmi42'], stock['casmi42'],
                               ca, ca_control, ca_groups, identify),
    }
    joined = rows['mb110'] + rows['casmi42']
    grouped = {}
    for panel, population in {**rows, 'combined': joined}.items():
        grouped[panel] = dict(overall=summarize(population),
                              wrong_strict_10ppm=summarize([r for r in population if r['donor_group'] == 'strict10'], True),
                              wrong_sensitivity_10to1000ppm=summarize([
                                  r for r in population if r['donor_group'] == 'sensitivity10to1000'], True),
                              wrong_same_identity_excluded=sum(r['donor_group'] == 'same_identity' for r in population),
                              wrong_unscorable=sum(r['donor_group'] == 'unscorable' for r in population),
                              protected=sum(r['protected'] for r in population))
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(joined[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(joined)
    result = dict(status='scored', scope=POLICY, prediction_ref=prediction_ref, prediction_seal_sha256=prediction_pin,
                  blind=sealed['blind'], fit=sealed['fit'], stock_rank_parity={k: len(v) for k, v in rows.items()},
                  stock_literal_parity={k: len(v) for k, v in original.items()}, cases=len(joined),
                  primary_comparison=PRIMARY_COMPARISON, groups=grouped,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), competition_submission=False)
    (out / RESULT).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value['overall']['arms'] for key, value in grouped.items()}), flush=True)


def controls():
    mb = json.loads((REFS / massbank.BASE_RECEIPT).read_bytes())
    native = json.loads((REFS / '075-casmi2022-v4-native-ce-2026-11-29.json').read_bytes())
    exposure = json.loads((REFS / '075-casmi2022-holdout-exposure-2026-11-29.json').read_bytes())
    witness = json.loads((REFS / '075-c45-terminal-witness-2026-11-29.json').read_bytes())
    measured = native['result']['measured']
    if (native['status'] != 'VERIFIED' or exposure['status'] != 'VERIFIED' or witness['status'] != 'VERIFIED'
            or native['same_input_except_acquisition'] is not True
            or (measured['exposure_ref'], measured['exposure_sha256'], measured['eligible_ids_sha256']) != (
                exposure['ref'], exposure['result_sha256'], exposure['eligible_ids_sha256'])
            or measured['prediction_seal_sha256'] != native['prediction_seal_sha256']
            or [sha256((REFS / native['rows']).read_bytes()).hexdigest(), measured['cases']]
                != [native['result']['paired_sha256'], SCORING_CASES['casmi42']]):
        raise ValueError('The independently scored comparison receipts differ')
    m = witness['prediction']['inputs']['mb110']
    return dict(mb110=dict(stock_ref=mb['gpu_notebook'], stock_file='koushik_stock.csv',
                           stock_sha256=massbank.BASE_STOCK_PIN, stock_seal_sha256=m['seal_sha256'],
                           expected=massbank.frozen_control()),
                casmi42=dict(stock_ref=native['ref'], stock_file='casmi2022_v4.csv',
                             stock_seal_sha256=native['prediction_seal_sha256'],
                             stock_sha256=native['prediction']['hashes']['casmi2022_v4.csv'],
                             reference_ref=native['score_package']['ref'], reference_sha256=native['result_sha256'],
                             reference_file='casmi2022_v4_native_ce_comparison.json',
                             rank_file='casmi2022_v4_native_ce_paired.csv', rank_sha256=native['result']['paired_sha256'],
                             exposure_ref=exposure['ref'], exposure_sha256=exposure['result_sha256'],
                             eligible_sha256=exposure['eligible_ids_sha256']))


def build(out, prediction_ref, prediction_pin, blind_ref=None, candidate_adaptation=False):
    from sim_pair_evaluation_predict import CANDIDATE_ARMS, CANDIDATE_SLUG, SLUG as PREDICT_SLUG
    from sim_pair_evaluation_predict import GLACIER_SLUG as GLACIER_PREDICT_SLUG

    prediction_slug, slug = PREDICT_SLUG, SLUG
    if candidate_adaptation:
        prediction_slug, slug = CANDIDATE_SLUG, 'enveda-075-sim-pair-candidate-evaluation-score'
    elif (prediction_ref or '').split('/')[1:2] == [GLACIER_PREDICT_SLUG]:
        prediction_slug, slug = GLACIER_PREDICT_SLUG, GLACIER_SLUG
    pattern = rf'{OWNER}/{prediction_slug}/[1-9][0-9]*'
    if blind_ref is None:
        source = REFS / '075-sim-pair-real-blind-2026-11-30.json'
        receipt = json.loads(source.read_bytes()) if source.is_file() else {}
        blind_ref = receipt['ref'] if receipt.get('status') == 'VERIFIED' else blind.REF
    if (not re.fullmatch(pattern, prediction_ref or '') or not re.fullmatch('[a-f0-9]{64}', prediction_pin or '')
            or not re.fullmatch(rf'{OWNER}/{blind.SLUG}/[1-9][0-9]*', blind_ref or '')):
        raise ValueError('Independent grading requires exact versioned prediction and blind references and the seal hash')
    pins = controls()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'MODELS', 'VIEWS', 'MODES', 'ARMS',
                                           'PANEL_CASES', 'SCORING_CASES', 'POLICY', 'FIT_SLUG', 'MODEL_COMPARISONS',
                                           'PRIMARY_COMPARISON')}
    if slug == GLACIER_SLUG:
        constants['FIT_SLUG'] = GLACIER_FIT_SLUG
    if candidate_adaptation:
        from sim_pair_candidate_adapt import SLUG as ADAPT_SLUG

        constants.update(
            FIT_SLUG=ADAPT_SLUG, MODELS=CANDIDATE_ARMS,
            ARMS=('stock', *(f'{arm}_{view}_{mode}' for arm in CANDIDATE_ARMS for view in VIEWS for mode in MODES)),
            MODEL_COMPARISONS=(('candidate_hard', 'candidate_permuted'), ('candidate_hard', 'sim_to_real'),
                               ('candidate_permuted', 'sim_to_real'), ('candidate_hard', 'stock'),
                               ('candidate_permuted', 'stock'), ('sim_to_real', 'stock')),
            PRIMARY_COMPARISON='candidate_hard_real_guarded_vs_candidate_permuted_real_guarded',
            POLICY=POLICY.replace('Compare paired real-only and simulation-to-real rankings at equal model budget.',
                                  'Compare same-formula and permuted-negative adaptation with the original sim-to-real weights.'))
    constants.update(BLIND_SEAL=blind.SEAL, BLIND_SPECTRA=blind.SPECTRA, BLIND_POLICY=blind.POLICY,
                     CASES=massbank.CASES, SOURCES=massbank.SOURCES, LABEL_REF=massbank.LABEL_REF,
                     LABEL_PIN=massbank.LABEL_PIN, QUERIES_PIN=massbank.QUERIES_PIN, CASMI_LABEL_REF=casmi.LABEL_REF,
                     CASMI_LABEL_PIN=casmi.LABEL_PIN, LABEL_FILE=casmi.LABEL_FILE, LABEL_MANIFEST=casmi.LABEL_MANIFEST,
                     LABEL_MANIFEST_PIN=casmi.LABEL_MANIFEST_PIN, ROSTER_PIN=casmi.ROSTER_PIN,
                     ORIGINAL_CASMI_BLIND=casmi.BLIND_REF, ORIGINAL_CASMI_BLIND_PIN=casmi.BLIND_PIN,
                     EXPOSURE_FILE=casmi.EXPOSURE_FILE, MAX_PEAKS=64)
    runtime = '\n\n'.join((
        "import csv,json,re,subprocess,sys\nimport numpy as np\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\nfrom math import fsum,isfinite\n"
        "from pathlib import Path\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'c45_terminal_witness.py', ('molecular_formula',)),
        functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
        functions(HERE / 'casmi2022_v4_acquisition_factorial.py', ('scaffold_groups',)),
        functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
        functions(HERE / 'sim_pair_encoder.py', ('prepare_peaks',)),
        *(getsource(fn) for fn in (massbank.label_data, casmi_labels, verify_orders, score_panel, compare, summarize, grade)),
        f'grade(inputs,out,{prediction_ref!r},{prediction_pin!r},{blind_ref!r},{pins!r})\n',
    ))
    compile(runtime, slug, 'exec')
    mounts = [prediction_ref, blind_ref, massbank.LABEL_REF, casmi.LABEL_REF, pins['casmi42']['exposure_ref'],
              pins['casmi42']['reference_ref'], *(pin['stock_ref'] for pin in pins.values())]
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{OWNER}/{slug}/1', mounts=mounts, outputs=[RESULT, ROWS], prediction_ref=prediction_ref,
                prediction_seal_sha256=prediction_pin, blind_ref=blind_ref, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prediction-ref', required=True)
    cli.add_argument('--prediction-pin', required=True)
    cli.add_argument('--blind-ref')
    cli.add_argument('--candidate-adaptation', action='store_true')
    print(json.dumps(build(**vars(cli.parse_args()))))
