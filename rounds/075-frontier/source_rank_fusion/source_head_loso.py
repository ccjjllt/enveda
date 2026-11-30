"""Compare source heads on source-, identity-, and scaffold-disjoint panels."""

from collections import Counter, defaultdict
import csv
from io import BytesIO
import json
import math

from metric_identity import identity_function
from npx_helpers import dump, mounted, payload, summary


DESIGN = 'source_head_loso_design.json'
DESIGN_SEAL = 'source_head_loso_design_seal.json'
PREDICTION = 'source_head_loso_prediction.json'
PREDICTION_SEAL = 'source_head_loso_prediction_seal.json'
RESULT = 'source_head_loso_result.json'
ROWS = 'source_head_loso_rows.csv'
COUNTS = {'np60': 60, 'mb110': 110, 'e18057': 57}
BRANCHES = ('pc', 'main', 'engine2')
RANK_FEATURES = ('main', 'engine2', 'pc')
BANDS = {'near': (2, 5), 'deep': (6, 25)}
ARMS = ('model', 'priority', *BRANCHES)
LOCK = 0.825
THRESHOLD = 0.75
PROTOCOL = (
    'Fixed author v80 terminal slates. Nominate first official identities independently '
    'from physical PubChem, post-forward main and Engine2. Evaluate ranks 2–5 and 6–25 '
    'separately. Challenger minus incumbent reciprocal rank in each of the three branches, '
    'plus challenger minus incumbent raw/physical PubChem head agreement. C=1 unweighted L2 '
    'logistic fits use only training pairs with one correct seat. Freeze one unique winner '
    'of probability at least 0.75. All available pairs participate in blind prediction. '
    'Each action is one literal transposition with rank one. Require finite library maximum '
    'below 0.825 and a verified APEX zero/full-roster guard. NP60 and MB110 train reciprocally '
    'after all held-out sources, normalized truth identities and generic scaffolds are removed. '
    'E18057 is a transfer from both panels with the missing post-forward main branch removed '
    'from training and inference. Class1 requires its own completed archive.'
)


def identity_token(identity):
    return json.dumps(identity, separators=(',', ':')) if identity is not None else None


def read_labels(path, pin, cohort, identify):
    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold as murcko

    if cohort == 'e18057':
        fields = ['molecule_id', 'truth_smiles', 'truth_key', 'heavy']
    else:
        fields = ['molecule_id', 'truth_smiles', 'truth_key', 'source']
    tautomer = rdMolStandardize.TautomerEnumerator()
    labels = {}
    for row in pq.read_table(BytesIO(payload(path, pin)), columns=fields).to_pylist():
        mid = row['molecule_id']
        key = identify(row['truth_smiles'])
        if not key or key[0] != row['truth_key'] or mid in labels:
            raise ValueError(f'Malformed label in {cohort}: {mid}')
        if cohort == 'e18057':
            if key[1] != tuple((str(symbol), int(count)) for symbol, count in json.loads(row['heavy'])):
                raise ValueError(f'Prospective label formula differs for {mid}')
            row['source'] = 'E180'
        if row['source'] == 'MassBank_Eawag':
            row['source'] = 'Eawag'
        if not row['source']:
            raise ValueError(f'Missing holdout group for {mid}')
        mol = Chem.MolFromSmiles(row['truth_smiles'])
        Chem.RemoveStereochemistry(mol)
        core = murcko.GetScaffoldForMol(tautomer.Canonicalize(mol))
        generic = murcko.GetScaffoldForMol(murcko.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else core
        scaffold = Chem.MolToSmiles(generic, isomericSmiles=False) or '__acyclic__'
        labels[mid] = dict(source=row['source'], scaffold=scaffold, truth=identity_token(key))
    if len(labels) != COUNTS[cohort]:
        raise ValueError(f'Incomplete label roster for {cohort}')
    return labels


def slate_rows(trace, cohort, identify):
    def positions(slate):
        ranks = {}
        for pos, smiles in enumerate(slate[:25], 1):
            key = identify(smiles)
            if key is not None:
                ranks.setdefault(identity_token(key), pos)
        return ranks

    rows = {}
    has_main = cohort != 'e18057'
    for mid, item in trace.items():
        slates = item['slates']
        if ('main' in slates) != has_main:
            raise ValueError(f'Frozen post-forward main coverage differs for {cohort}')
        stock = slates['stock']
        order = [identity_token(identify(smiles)) for smiles in stock]
        if not 1 <= len(order) <= 25 or None in order or len(set(order)) != len(order):
            raise ValueError(f'Malformed stock roster in {cohort}: {mid}')
        ranked = {branch: positions(slates.get(branch, [])) for branch in BRANCHES}
        raw = positions(slates['raw_pc'][:1])
        physical_head = next(iter(ranked['pc']), None)
        agree = physical_head if physical_head == next(iter(raw), None) else None
        score = item['library']
        lock = (not isinstance(score, (int, float)) or not math.isfinite(score) or score >= LOCK)
        rows[mid] = dict(stock=stock, order=order, ranked=ranked, raw_pc_agreement=agree,
                         locked=lock, library_max=score)
    if len(rows) != COUNTS[cohort]:
        raise ValueError(f'Incomplete candidate roster for {cohort}')
    return rows


def examples(row, bounds, branches):
    order = row['order']
    locations = {key: slot for slot, key in enumerate(order, 1)}
    incumbent = order[0]
    branch_slot = {}
    pairs = {}
    for branch in branches:
        nominee = next(iter(row['ranked'][branch]), None)
        slot = locations.get(nominee, 0)
        if not bounds[0] <= slot <= bounds[1]:
            continue
        branch_slot[branch] = slot
        if slot in pairs:
            continue
        features = []
        for source in RANK_FEATURES:
            ranks = row['ranked'][source] if source in branches else {}
            before = 1 / ranks[incumbent] if incumbent in ranks else 0.0
            after = 1 / ranks[nominee] if nominee in ranks else 0.0
            features.append(after - before)
        agree = row['raw_pc_agreement']
        features.append(int(nominee == agree) - int(incumbent == agree))
        pairs[slot] = features
    return pairs, branch_slot


def verified_apex(config):
    seal = config['apex']
    if (seal['status'] != 'sealed' or seal['cohort'] != config['cohort']
            or seal['query_rows'] != COUNTS[config['cohort']]
            or seal['stock_exact'] != COUNTS[config['cohort']]
            or seal['original_gpu_seal_sha256'] != config['gpu_pin']
            or seal['independently_audited_promotions'] != 0):
        raise ValueError('The held-out cohort needs a verified zero-promotion APEX guard')
    return seal['apex_head_recovery']


def freeze(out, configs, raw_mb, label_assets):
    identify = identity_function()
    all_cases = {}
    apex = {}
    for cohort, config in configs.items():
        apex[cohort] = verified_apex(config)
        if cohort == 'mb110':
            trace = json.loads(payload(raw_mb, config['pred_pin']))
        else:
            seal_path = mounted(config['trace_slug'], 'real_stage_seal.json')
            seal = json.loads(payload(seal_path))
            if seal['status'] != 'sealed' or seal['gpu_sha256'] != config['gpu_pin'] or seal['prediction_sha256'] != config['pred_pin']:
                raise ValueError(f'Unrecognized original run for {cohort}')
            trace_path = seal_path.parent / 'real_stage_predictions.json'
            trace = json.loads(payload(trace_path, config['pred_pin']))
            apex_path = mounted(config['apex_slug'], 'vt_apex_route_seal.json')
            if json.loads(payload(apex_path, config['apex_pin'])) != config['apex']:
                raise ValueError(f'Unrecognized APEX guard for {cohort}')
        all_cases[cohort] = slate_rows(trace, cohort, identify)

    # Source nominations and absolute slots are sealed before any ground truth is read.
    folds = {}
    for held, cases in all_cases.items():
        branches = tuple(b for b in BRANCHES if b != 'main' or held != 'e18057')
        folds[held] = dict(branches=branches, cases={
            mid: dict(stock=row['stock'], locked=row['locked'], library_max=row['library_max'], bands={
                band: examples(row, bounds, branches) for band, bounds in BANDS.items()})
            for mid, row in cases.items()
        })
    candidate_pin = dump(out / 'source_head_loso_candidates.json', folds)

    labels = {cohort: read_labels(*label_assets[cohort], cohort, identify) for cohort in configs}
    if any(set(all_cases[cohort]) != set(rows) for cohort, rows in labels.items()):
        raise ValueError('Frozen label roster differs from archived ranks')
    fold_train = {}
    for held, fold in folds.items():
        held_options = labels[held].values()
        exclusions = {name: {r[name] for r in held_options} for name in ('source', 'scaffold', 'truth')}
        train = {'np60': ('mb110',), 'mb110': ('np60',), 'e18057': ('np60', 'mb110')}[held]
        fitting = {band: [] for band in BANDS}
        counts = Counter()
        for cohort in train:
            for mid, outcome in labels[cohort].items():
                counts['available'] += 1
                rejected = [key for key, values in exclusions.items() if outcome[key] in values]
                if rejected:
                    counts['excluded_any'] += 1
                    counts.update('excluded_' + reason for reason in rejected)
                    continue
                row = all_cases[cohort][mid]
                if row['locked']:
                    counts['protection_lock'] += 1
                    continue
                counts['eligible_training_queries'] += 1
                for band, bounds in BANDS.items():
                    pairs, _ = examples(row, bounds, fold['branches'])
                    for slot, features in pairs.items():
                        before = row['order'][0] == outcome['truth']
                        after = row['order'][slot - 1] == outcome['truth']
                        if before or after:
                            fitting[band].append((features, int(after)))
        fold_train[held] = dict(train_panels=train, held_sources=sorted(exclusions['source']),
                                exclusions=dict(counts), training_pairs=fitting)
    # Anonymous training feature rows and holdout cases are the only files used for fitting.
    # No held-out truth or per-training-pair molecular identity is serialized here.
    design_pin = dump(out / DESIGN, fold_train)
    dump(out / DESIGN_SEAL, dict(status='sealed', candidate_sha256=candidate_pin, design_sha256=design_pin,
                                protocol=PROTOCOL, inputs=configs, apex=apex,
                                scope='Stage reads labels only after freezing candidates and serializes only permitted training X/y.'))


def predict(out, parent, seal_pin):
    from sklearn.linear_model import LogisticRegression

    design_path = mounted(parent, DESIGN_SEAL)
    seal = json.loads(payload(design_path, seal_pin))
    if seal['status'] != 'sealed' or seal['protocol'] != PROTOCOL:
        raise ValueError('Different frozen design')
    folds = json.loads(payload(design_path.with_name('source_head_loso_candidates.json'), seal['candidate_sha256']))
    fit_table = json.loads(payload(design_path.with_name(DESIGN), seal['design_sha256']))
    decisions = {}
    reports = {}
    for held, fold in folds.items():
        fit_config = fit_table[held]
        models = {}
        fit_report = {}
        for band, pairs in fit_config['training_pairs'].items():
            fit_report[band] = dict(pairs=len(pairs), challenger=sum(y for _, y in pairs))
            if len({y for _, y in pairs}) != 2:
                fit_report[band]['status'] = 'insufficient_class_support'
                continue
            features, labels = zip(*pairs)
            model = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000)
            model.fit(features, labels)
            models[band] = model
            fit_report[band].update(status='fit', coefficients=model.coef_[0].tolist(),
                                    intercept=float(model.intercept_[0]))
        reports[held] = dict(branches=fold['branches'], split={k: v for k, v in fit_config.items()
                             if k != 'training_pairs'}, fit=fit_report)
        held_decisions = {}
        for mid, row in fold['cases'].items():
            bands = {}
            for band, (pairs, slots) in row['bands'].items():
                pair_list = list(pairs)
                picks = {arm: 0 for arm in ARMS}
                probabilities = {}
                if not row['locked']:
                    picks.update(slots)
                    picks['priority'] = next((slots[b] for b in fold['branches'] if b in slots), 0)
                    if pairs and band in models:
                        probs = models[band].predict_proba(list(pairs.values()))[:, 1]
                        probabilities = dict(zip(pair_list, map(float, probs), strict=True))
                        winner = max(probabilities.values())
                        winners = [slot for slot, p in probabilities.items() if abs(winner - p) <= 1e-12]
                        if winner >= THRESHOLD and len(winners) == 1:
                            picks['model'] = int(winners[0])
                bands[band] = dict(nominations=slots, probabilities=probabilities, swaps=picks)
            held_decisions[mid] = dict(stock=row['stock'], locked=row['locked'],
                                       library_max=row['library_max'], bands=bands)
        decisions[held] = held_decisions
    prediction_pin = dump(out / PREDICTION, decisions)
    dump(out / PREDICTION_SEAL, dict(status='sealed', prediction_sha256=prediction_pin,
                                   design_seal_sha256=seal_pin, protocol=PROTOCOL, folds=reports,
                                   scope='Fits use permitted anonymous training pair labels. No held-out labels mounted.'))


def grade(out, parent, seal_pin, label_assets):
    from hashlib import sha256

    prediction_path = mounted(parent, PREDICTION_SEAL)
    seal = json.loads(payload(prediction_path, seal_pin))
    if seal['status'] != 'sealed' or seal['protocol'] != PROTOCOL:
        raise ValueError('Different frozen predictions')
    frozen = json.loads(payload(prediction_path.with_name(PREDICTION), seal['prediction_sha256']))
    identify = identity_function()
    all_rows = []
    panels = {}
    for cohort, candidates in frozen.items():
        labels = read_labels(*label_assets[cohort], cohort, identify)
        if set(candidates) != set(labels):
            raise ValueError(f'Incomplete holdout prediction for {cohort}')
        rows = []
        for mid, decision in candidates.items():
            label = labels[mid]
            stock = decision['stock']
            rank = next((i for i, s in enumerate(stock, 1) if identity_token(identify(s)) == label['truth']), 0)
            row = dict(cohort=cohort, molecule_id=mid, source=label['source'], scaffold=label['scaffold'],
                       stock=rank, locked=decision['locked'], library_max=decision['library_max'])
            for band, decision_band in decision['bands'].items():
                lo, hi = BANDS[band]
                nominations = decision_band['nominations']
                row[band + '_nominated'] = bool(nominations)
                row[band + '_max_probability'] = max(decision_band['probabilities'].values(), default=None)
                for arm, slot in decision_band['swaps'].items():
                    if slot and (decision['locked'] or not lo <= slot <= min(hi, len(stock))
                                 or slot not in nominations.values()):
                        raise ValueError(f'Changed a locked query or unapproved slot: {mid}')
                    name = band + '_' + arm
                    row[name + '_swap_slot'] = slot
                    row[name] = (slot if rank == 1 else 1 if rank == slot else rank) if slot else rank
            rows.append(row)
        all_rows.extend(rows)
        stratified = {'all': rows, **{source: [r for r in rows if r['source'] == source]
                                     for source in sorted({r['source'] for r in rows})}}
        panel = {}
        for group, subset in stratified.items():
            arms = {'stock': summary(subset, 'stock', 'stock')}
            for band in BANDS:
                for arm in ARMS:
                    name = band + '_' + arm
                    stats = summary(subset, name, 'stock')
                    stats['swapped'] = sum(r[name + '_swap_slot'] > 0 for r in subset)
                    stats['nominated'] = sum(r[band + '_nominated'] for r in subset)
                    if stats['cutoffs'][25]['gained'] or stats['cutoffs'][25]['lost']:
                        raise ValueError('A transposition changed the candidate membership')
                    arms[name] = stats
            panel[group] = arms
        panels[cohort] = panel
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    dump(out / RESULT, dict(status='scored', prediction_seal_sha256=seal_pin,
                            rows_sha256=sha256(table.read_bytes()).hexdigest(), panels=panels,
                            folds=seal['folds'], protocol=PROTOCOL,
                            scope='Source-disjoint exploratory transfer on previously used v80 retrospective panels. '
                                  'Independent from each fitted fold only. No hidden or official leaderboard results.'))
