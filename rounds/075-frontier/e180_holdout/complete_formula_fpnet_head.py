"""Rank the complete bounded feasible formula sets with a frozen FPNet spectrum view."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e18057-complete-formula-head'
CATALOG = 'jiyujia/enveda-075-formula-catalog-prior/1'
CAT_SEAL = '72a7a72f33202be1925579080aa0c84ff3df94c75117c9aa026ccdce25aef66e'
RANKINGS = 'complete_formula_predictions.json'
SEAL = 'complete_formula_seal.json'
WEIGHTS = 'complete_formula_head.npz'
RESULT = 'complete_formula_result.json'
ROWS = 'complete_formula_rows.csv'
ARMS = ('mass', 'catalog', 'fiddle', 'c34', 'formula', 'spectral', 'wrong_spectrum')
RIDGE = 0.02
PCA_WIDTH = 12
MIN_TRAIN_IDENTITIES = 100
MIN_TRAIN_COMPONENTS = 50
MAX_DONOR_DA = 10.0


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def mounted(reference, name):
    slug = reference.split('/')[1]
    path, = (candidate for candidate in Path('/kaggle/input').rglob(name) if slug in candidate.parts)
    return path


def checked(path, pin):
    if not re.fullmatch(r'[0-9a-f]{64}', pin) or digest(path) != pin:
        raise ValueError(f'Frozen input mismatch {path.name}')
    return path


def read(reference, name, pin):
    return json.loads(checked(mounted(reference, name), pin).read_bytes())


def emit(path, value):
    raw = (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


@lru_cache(maxsize=150_000)
def counts(formula):
    from formula_blind import ELEMENTS, hill_formula

    tokens = re.findall(r'([A-Z][a-z]?)([1-9][0-9]*)?', formula)
    parts = {atom: int(n or 1) for atom, n in tokens}
    if (len(parts) != len(tokens) or ''.join(atom + n for atom, n in tokens) != formula
            or not parts or set(parts) - set(ELEMENTS)):
        return None
    row = tuple(parts.get(atom, 0) for atom in ELEMENTS)
    return row if hill_formula(row) == formula else None


def tolerance(neutral):
    return max(.005, neutral * 1e-5)


def formula_features(atoms, neutral, frequency):
    import numpy as np
    from formula_blind import MASSES, hill_formula

    if not len(atoms):
        return np.empty((0, 13), dtype=float)
    c, h, n, _, p, _, f, cl, br = atoms.T
    rdbe = (2 * c + 2 + n + p - h - f - cl - br) * .5
    mass_error = (atoms @ MASSES - neutral) / tolerance(neutral)
    composition = np.column_stack((atoms, rdbe)) / np.array([12, 20, 3, 6, 2, 2, 2, 2, 2, 5])
    prior = np.log1p([frequency.get(hill_formula(row), 0) for row in atoms]) / 3
    return np.column_stack((composition, mass_error, np.abs(mass_error), prior))


def training(config, frequency):
    import numpy as np
    import pyarrow.parquet as pq
    from formula_blind import MAXIMA, enumerate_formulas
    from statistics import median

    ref = config['training']
    seal = read(ref, 'native_fpnet_features_seal.json', config['training_pin'])
    if (seal['status'] != 'sealed' or seal['stage'] != 'full' or seal['encoded_groups'] != 945
            or seal['encoded_molecules'] != 835 or seal['embedding_dim'] != 1024
            or any(any(panel.values()) for panel in seal['panel_exclusions'].values())):
        raise ValueError('Training source lacks the frozen identity and scaffold exclusion')
    roster = 'native_fpnet_groups.parquet'
    vectors = 'native_fpnet_features.npz'
    cols = ['molecule_id', 'adduct', 'split', 'split_group', 'neutral_formula', 'measured_neutral_mass_da',
            'scans_available', 'scans_encoded']
    labels = pq.read_table(checked(mounted(ref, roster), seal['output_files'][roster]), columns=cols).to_pylist()
    with np.load(checked(mounted(ref, vectors), seal['output_files'][vectors]), allow_pickle=False) as data:
        embeddings = data['embedding']
    if embeddings.shape != (945, 1024) or len(labels) != 945 or not np.isfinite(embeddings).all():
        raise ValueError('Unexpected frozen training vector geometry')
    grouped = defaultdict(list)
    for i, row in enumerate(labels):
        grouped[row['molecule_id']].append((i, row))
    if len(grouped) != 835 or len({(r['molecule_id'], r['adduct']) for r in labels}) != len(labels):
        raise ValueError('Unexpected measure identities or duplicate ion views')
    samples = defaultdict(list)
    seen_components = defaultdict(set)
    for mid, members in sorted(grouped.items()):
        i, row = min(members, key=lambda pair: (-pair[1]['scans_available'], pair[1]['adduct']))
        provenance = {(a['split'], a['split_group'], a['neutral_formula']) for _, a in members}
        if len(provenance) != 1 or row['split'] not in ('train', 'validation'):
            raise ValueError('Measured adduct views disagree about their frozen train label')
        center = median(a['measured_neutral_mass_da'] for _, a in members)
        if not math.isfinite(center) or center <= 0:
            raise ValueError('Measured neutral mass is unavailable')
        atoms, _ = enumerate_formulas(center, tolerance(center), MAXIMA, 1)
        actual = counts(row['neutral_formula'])
        matches = np.flatnonzero(np.all(atoms == actual, axis=1)) if actual is not None else []
        if len(matches) > 1:
            raise ValueError('Duplicate feasible formula in the labeled train roster')
        true = int(matches[0]) if len(matches) else -1
        samples[row['split']].append(dict(id=mid, component=row['split_group'], center=center, ion=row['adduct'],
                                          used_count=row['scans_encoded'], embedding=embeddings[i], truth=true,
                                          features=formula_features(atoms, center, frequency)))
        seen_components[row['split']].add(row['split_group'])
    if seen_components['train'] & seen_components['validation']:
        raise ValueError('Training and validation component overlap')
    return samples


def optimize(samples):
    import numpy as np
    from scipy.optimize import minimize

    eligible = [row for row in samples if row['truth'] >= 0 and len(row['features']) > 1]
    counts_by_group = Counter(s['component'] for s in eligible)
    coverage = dict(identities=len(samples), feasible_truth=sum(s['truth'] >= 0 for s in samples),
                    eligible=len(eligible), eligible_scaffolds=len(counts_by_group),
                    candidates=sum(len(s['features']) for s in samples),
                    max_candidates=max(len(s['features']) for s in samples))
    if len(eligible) < MIN_TRAIN_IDENTITIES or len(counts_by_group) < MIN_TRAIN_COMPONENTS:
        return None, coverage
    train_z = np.stack([s['embedding'] for s in eligible]).astype(float)
    mean = train_z.mean(axis=0)
    _, singular, vt = np.linalg.svd(train_z - mean, full_matrices=False)
    basis = vt[:PCA_WIDTH].T
    scales = singular[:PCA_WIDTH] / np.sqrt(len(eligible) - 1)
    if not (scales > 1e-8).all():
        raise ValueError('Insufficient frozen FPNet projection rank')
    designs = np.clip((train_z - mean) @ basis / scales, -5., 5.)
    lengths = np.asarray([len(s['features']) for s in eligible])
    starts = np.r_[0, lengths.cumsum()[:-1]]
    starts_true = starts + np.asarray([s['truth'] for s in eligible])
    row_group = np.repeat(np.arange(len(eligible)), lengths)
    weights = np.array([1 / counts_by_group[s['component']] for s in eligible], dtype=float)
    weights /= weights.sum()
    x = np.concatenate([s['features'] for s in eligible])
    spectral_x = x[:, :10]

    def train_model(spectral, baseline):
        shape = designs.shape[1], spectral_x.shape[1]
        x_spectral_group = np.empty(shape=(len(eligible), spectral_x.shape[1]))

        def objective(coef):
            if spectral:
                interaction = designs @ coef.reshape(shape)
                score = baseline + np.einsum('nd,nd->n', spectral_x, interaction[row_group])
            else:
                score = x @ coef
            maximum = np.maximum.reduceat(score, starts)
            exps = np.exp(score - maximum[row_group])
            totals = np.add.reduceat(exps, starts)
            nll = weights @ (maximum + np.log(totals) - score[starts_true])
            delta = exps / totals[row_group]
            delta[starts_true] -= 1
            delta *= weights[row_group]
            if spectral:
                for i in range(spectral_x.shape[1]):
                    x_spectral_group[:, i] = np.add.reduceat(delta * spectral_x[:, i], starts)
                gradient = (designs.T @ x_spectral_group).ravel()
            else:
                gradient = x.T @ delta
            return float(nll + .5 * RIDGE * (coef @ coef)), gradient + RIDGE * coef

        size = shape[0] * shape[1] if spectral else x.shape[1]
        result = minimize(objective, np.zeros(size), method='L-BFGS-B', jac=True,
                          options={'maxiter': 220, 'ftol': 1e-10, 'gtol': 1e-6})
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError(f'Full-candidate listwise fit did not converge {result.message}')
        return result.x, dict(iterations=int(result.nit), objective=float(result.fun))

    base, base_audit = train_model(False, None)
    residual, spectral_audit = train_model(True, x @ base)
    coverage.update(formula_fit=base_audit, spectral_fit=spectral_audit)
    return dict(mean=mean, basis=basis, scales=scales, base=base,
                residual=residual.reshape(PCA_WIDTH, spectral_x.shape[1])), coverage


def score(features, vector, model):
    import numpy as np

    base = features @ model['base']
    z = np.clip((vector - model['mean']) @ model['basis'] / model['scales'], -5., 5.)
    return base, base + features[:, :10] @ (z @ model['residual'])


def truth_position(ranking, truth):
    return ranking.index(truth) + 1 if truth in ranking else 0


def validation_metrics(samples, model):
    import numpy as np

    evidence = []
    for row in samples:
        if row['truth'] < 0:
            evidence.append((0, 0))
            continue
        values = score(row['features'], row['embedding'], model)
        evidence.append(tuple(int(np.flatnonzero(np.argsort(-v, kind='stable') == row['truth'])[0]) + 1 for v in values))
    matrix = np.asarray(evidence)
    return dict(identities=len(samples), feasible_truth=int((matrix[:, 0] > 0).sum()),
                scaffold_components=len({s['component'] for s in samples}),
                arms={arm: dict(top1=int((matrix[:, i] == 1).sum()), top5=int(((matrix[:, i] > 0) & (matrix[:, i] <= 5)).sum()))
                      for i, arm in enumerate(('formula', 'spectral'))})


def predict(out, config):
    import numpy as np
    from formula_blind import MASSES
    from threadpoolctl import threadpool_limits

    catalog = read(CATALOG, 'catalog_formula_seal.json', CAT_SEAL)
    frequency = read(CATALOG, 'catalog_formula_counts.json', catalog['counts_sha256'])
    if catalog['status'] != 'sealed' or len(frequency) != 90900:
        raise ValueError('The COCONUT formula prior differs from the frozen baseline')
    samples = training(config, frequency)
    with threadpool_limits(limits=2):
        model, training_audit = optimize(samples['train'])
    if model is None:
        emit(out / SEAL, dict(status='insufficient_training_coverage', inputs=config, training=training_audit))
        return
    validation = validation_metrics(samples['validation'], model)
    data = read(config['formula'], 'e180_catalog_formula_seal.json', config['formula_pin'])
    formula = read(config['formula'], 'e180_catalog_formula_predictions.json', data['predictions_sha256'])
    proposal = read(config['proposal'], 'los_blind_heavy_proposals_seal.json', config['proposal_pin'])
    slates = read(config['proposal'], 'los_blind_heavy_proposals.json', proposal['proposal_sha256'])['per_query']
    feature = read(config['external'], 'e18057_native_adduct_query_seal.json', config['external_pin'])
    if (any(v['status'] != 'sealed' for v in (data, proposal, feature)) or len(formula) != 57 or slates.keys() != formula.keys()
            or data['query_manifest_sha256'] != config['query_manifest']
            or proposal['inputs']['query_manifest'] != config['query_manifest']
            or feature['inputs']['blind'] != config['blind']):
        raise ValueError('External query, candidate and proposal rosters differ')
    with np.load(checked(mounted(config['external'], 'e18057_native_adduct_query_features.npz'), feature['feature_array_sha256']),
                 allow_pickle=False) as arrays:
        values = {field: arrays[field] for field in ('molecule_id', 'adduct', 'observed_count', 'used_count', 'embedding')}
    embed = values['embedding']
    keys = list(zip(values['molecule_id'].tolist(), values['adduct'].tolist(), strict=True))
    if (len(keys) != 64 or len(set(keys)) != len(keys) or {k[0] for k in keys} != formula.keys()
            or embed.shape != (64, 1024) or not np.isfinite(embed).all()):
        raise ValueError('External measured spectrum vector geometry changed')
    primary = {}
    for i in sorted(range(len(keys)), key=lambda i: (-values['observed_count'][i], keys[i])):
        primary.setdefault(keys[i][0], i)
    rankings = {}
    for mid, entry in sorted(formula.items()):
        neutral = entry['neutral']
        mass = entry['ranking']['mass']
        cat = entry['ranking']['catalog']
        old_arms = slates[mid]
        if (not len(mass) or len(mass) != len(set(mass)) or set(cat) != set(mass)
                or old_arms['catalog_top5'] != cat[:5] or any(set(v) - set(mass) for v in old_arms.values())):
            raise ValueError('The complete candidate roster does not match baseline arms')
        atoms = np.asarray([counts(f) for f in mass], dtype=np.int32)
        if atoms.shape != (len(mass), 9) or (np.abs(atoms @ MASSES - neutral) > tolerance(neutral) + 1e-9).any():
            raise ValueError('An archived formula exceeds the measured-mass window')
        x = formula_features(atoms, neutral, frequency)
        i = primary[mid]
        donors = [(abs(formula[other]['neutral'] - neutral), other, j) for j, (other, ion) in enumerate(keys)
                  if other != mid and ion == keys[i][1] and values['used_count'][i] == values['used_count'][j]
                  and abs(formula[other]['neutral'] - neutral) <= MAX_DONOR_DA]
        donor = min(donors) if donors else None
        scores = score(x, embed[i], model)
        wrong = score(x, embed[donor[2]], model)[1] if donor else None
        def order(values):
            return [mass[i] for i in np.argsort(-values, kind='stable')]
        rankings[mid] = dict(adduct=keys[i][1], candidates=len(mass), used_count=int(values['used_count'][i]),
                             donor=donor[1] if donor else None, donor_distance_da=donor[0] if donor else None,
                             arms=dict(mass=mass, catalog=cat, fiddle=old_arms['fiddle_top5'], c34=old_arms['c34_mass_top5'],
                                       formula=order(scores[0]), spectral=order(scores[1]), wrong_spectrum=order(wrong) if donor else []))
    np.savez_compressed(out / WEIGHTS, **model)
    pred = emit(out / RANKINGS, rankings)
    emit(out / SEAL, dict(status='sealed', inputs=config, cases=len(rankings),
                          candidates=sum(v['candidates'] for v in rankings.values()),
                          paired=sum(v['donor'] is not None for v in rankings.values()), rankings_sha256=pred,
                          weights_sha256=digest(out / WEIGHTS), training=training_audit, validation=validation,
                          policy='All formulas in the frozen bounded measured-mass roster receive a score. Use only train components to fit the formula baseline and its 12-dimensional spectrum interactions. Blind donor uses the same ion and encoded scan count within 10 Da.'))


def stats(rows, arms):
    return {arm: {f'top{k}': sum(0 < r[arm] <= k for r in rows) for k in (1, 2, 5)} for arm in arms}


def paired_interval(rows, left, right, cutoff):
    import numpy as np

    if not rows:
        return None
    components = defaultdict(list)
    for row in rows:
        components[row['scaffold']].append(int(0 < row[left] <= cutoff) - int(0 < row[right] <= cutoff))
    sums = np.asarray([sum(g) for g in components.values()])
    sizes = np.asarray([len(g) for g in components.values()])
    resampled = np.random.default_rng(7528).integers(len(sums), size=(4000, len(sums)))
    scores = sums[resampled].sum(axis=1) / sizes[resampled].sum(axis=1)
    return dict(cases=len(rows), scaffold_groups=len(sums), net=int(sums.sum()),
                gains=sum(0 < r[left] <= cutoff and not 0 < r[right] <= cutoff for r in rows),
                losses=sum(0 < r[right] <= cutoff and not 0 < r[left] <= cutoff for r in rows),
                delta=float(sums.sum() / len(rows)), ci95=np.quantile(scores, [.025, .975]).tolist())


def grade(out, config):
    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from formula_blind import hill_formula

    sealed = read(config['prediction'], SEAL, config['prediction_pin'])
    expected = read(config['prediction'], RANKINGS, sealed['rankings_sha256'])
    known = read(config['reachability'], 'los_formula_reachability_result.json', config['reachability_pin'])
    witness_path = checked(mounted(config['reachability'], 'los_formula_reachability_rows.csv'), known['rows_sha256'])
    with witness_path.open(newline='') as stream:
        witnesses = {r['molecule_id']: r for r in csv.DictReader(stream)}
    label_path = checked(mounted(config['labels'], 'labels.parquet'), config['labels_pin'])
    labels = pq.read_table(label_path, columns=['molecule_id', 'truth_smiles', 'generic_murcko']).to_pylist()
    if (sealed['status'] != 'sealed' or known['status'] != 'scored' or known['pins']['labels'] != config['labels_pin']
            or len(labels) != 57 or {r['molecule_id'] for r in labels} != expected.keys() or expected.keys() != witnesses.keys()
            or len({r['generic_murcko'] for r in labels}) != len(labels)):
        raise ValueError('Independent grade and LOTS identity evidence changed')
    rows = []
    for label in labels:
        mid = label['molecule_id']
        mol = Chem.MolFromSmiles(label['truth_smiles'])
        if mol is None:
            raise ValueError('Invalid frozen identity')
        form = counts(CalcMolFormula(mol))
        if form is None:
            raise ValueError('Frozen exact formula lies outside the declared element domain')
        truth = hill_formula(form)
        record = expected[mid]
        ranks = {arm: truth_position(record['arms'][arm], truth) for arm in ARMS}
        witness = witnesses[mid]
        if witness['lot_witness'] not in ('True', 'False'):
            raise ValueError('Unrecognized LOTS raw literal-witness flag')
        if bool(ranks['fiddle']) != (int(witness['fiddle_top5']) > 0) or bool(ranks['c34']) != (int(witness['c34_mass_top5']) > 0):
            raise ValueError('Blind baseline formula reach differs from the independently graded archive')
        rows.append(dict(molecule_id=mid, scaffold=sha256(label['generic_murcko'].encode()).hexdigest(),
                         primary_adduct=record['adduct'], candidate_count=record['candidates'],
                         donor=record['donor'] or '', lot_witness=witness['lot_witness'] == 'True',
                         stock_rank=int(witness['stock_rank']), **ranks))
    matched = [r for r in rows if r['donor']]
    available = [r for r in rows if r['lot_witness'] and r['stock_rank'] == 0]
    if len(matched) != sealed['paired'] or len(available) != known['witnessed_stock_misses']:
        raise ValueError('LOTs witness or same-budget control denominator differs')
    for row in rows:
        row['fiddle_c34_union2'] = min((row[a] for a in ('fiddle', 'c34') if 0 < row[a] <= 2), default=0)
        row['fiddle_c34_union5'] = min((row[a] for a in ('fiddle', 'c34') if 0 < row[a] <= 5), default=0)
    original_arms = tuple(a for a in ARMS if a != 'wrong_spectrum')
    comparisons = (('spectral', 'formula'), ('spectral', 'catalog'), ('spectral', 'fiddle'), ('spectral', 'c34'))
    with (out / ROWS).open('w', newline='') as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    emit(out / RESULT, dict(status='scored', inputs=config, cases=len(rows), training=sealed['training'], validation=sealed['validation'],
                            feasible_truth=sum(r['mass'] > 0 for r in rows), total_candidates=sealed['candidates'],
                            metrics=stats(rows, original_arms),
                            paired={f'{a}_vs_{b}': {f'top{k}': paired_interval(rows, a, b, k) for k in (1, 5)} for a, b in comparisons},
                            matched_wrong=dict(cases=len(matched), metrics=stats(matched, ('spectral', 'wrong_spectrum')),
                                               paired={f'top{k}': paired_interval(matched, 'spectral', 'wrong_spectrum', k) for k in (1, 5)}),
                            witnessed_stock_misses=dict(cases=len(available), metrics=stats(available, original_arms),
                                original_union={f'top{k}': sum(0 < r[f'fiddle_c34_union{k}'] <= k for r in available) for k in (2, 5)},
                                spectral_vs_fiddle={f'top{k}': paired_interval(available, 'spectral', 'fiddle', k) for k in (2, 5)},
                                spectral_vs_original_union={f'top{k}': paired_interval(available, 'spectral', f'fiddle_c34_union{k}', k)
                                                            for k in (2, 5)},
                                added_beyond_original_union={f'top{k}': sum(0 < r['spectral'] <= k and r[f'fiddle_c34_union{k}'] == 0 for r in available)
                                                             for k in (2, 5)}),
                            rows_sha256=digest(out / ROWS),
                            scope='Non-protonated E18057 shares the source with training but frozen identities and generic scaffolds are excluded. Formula access of a raw LOTS literal is not structure ranking or Kaggle leaderboard evidence.'))


def build(stage, out, prediction, pin):
    import ast

    def reference(name):
        return json.loads((REFERENCES / f'075-{name}-2026-11-28.json').read_bytes())

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    train = reference('e180-native-fpnet-features-full')
    query = reference('e18057-native-query-features')
    mass = reference('e18057-catalog-formula')
    old = reference('0511-e18057-confirmation')
    proposals = reference('e180-los-blind-formula-prefix')
    witness = reference('e180-los-formula-reachability')
    if stage == 'predict':
        config = dict(training=train['feature'], training_pin=train['result_sha256'],
                      external=query['feature'], external_pin=query['result_sha256'],
                      formula=mass['prediction'], formula_pin=mass['seal_sha256'], proposal=proposals['proposal'],
                      proposal_pin=proposals['proposal_seal_sha256'], query_manifest=old['blind_manifest_sha256'],
                      blind=old['frozen_queries'])
        mounts = [config[a] for a in ('training', 'external', 'formula', 'proposal')] + [CATALOG]
    else:
        if not prediction or not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', prediction) or not re.fullmatch(r'[0-9a-f]{64}', pin or ''):
            raise ValueError('A sealed anonymous prediction version is required')
        config = dict(prediction=prediction, prediction_pin=pin, labels=old['selection'], labels_pin=old['labels_sha256'],
                      reachability=witness['benchmark'], reachability_pin=witness['result_sha256'])
        mounts = [config[k] for k in ('prediction', 'labels', 'reachability')]
    source = Path(__file__).read_text().split('\ndef build(', 1)[0]
    tree = ast.parse(source)
    selected = {predict.__name__, training.__name__, optimize.__name__, score.__name__, validation_metrics.__name__}
    grade_only = {grade.__name__, stats.__name__, paired_interval.__name__}
    drop = grade_only if stage == 'predict' else selected
    tree.body = [node for node in tree.body
                 if (not isinstance(node, ast.FunctionDef) or node.name not in drop)
                 and (not isinstance(node, ast.Assign) or not any(
                     isinstance(t, ast.Name) and t.id in {'HERE', 'REFERENCES'} for t in node.targets))]
    worker = ast.unparse(tree)
    packed = common['pack']((HERE.parent / 'pure_isolates/formula_blind.py').read_bytes())
    bootstrap = "import subprocess\ninputs = Path('/kaggle/input')\n" + common['METRIC_BOOTSTRAP'] if stage == 'grade' else ''
    wheels = [common['WHEEL']] if stage == 'grade' else []
    target = 'predict' if stage == 'predict' else 'grade'
    slug = SLUG + ('-score' if stage == 'grade' else '')
    runtime = f'''import base64,json,os,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
{bootstrap}
{worker}
with tempfile.TemporaryDirectory(prefix='complete-formula-head-') as d:
    blob,pin={packed!r}
    raw=zlib.decompress(base64.b64decode(blob))
    if sha256(raw).hexdigest()!=pin:raise ValueError('Formula enumerator hash')
    (Path(d)/'formula_blind.py').write_bytes(raw)
    sys.path.insert(0,d)
    {target}(Path('/kaggle/working'),{config!r})
'''
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(runtime)
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    dataset_sources=wheels, competition_sources=[], kernel_sources=mounts)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'runtime_sha256': sha256(runtime.encode()).hexdigest(), 'mounts': mounts, 'inputs': config}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction')
    parser.add_argument('--pin')
    args = parser.parse_args()
    build(args.stage, args.out, args.prediction, args.pin)
