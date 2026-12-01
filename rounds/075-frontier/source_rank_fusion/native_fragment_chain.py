"""Fit and separately score consecutive fragmentation on frozen measured hard isomers."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import native_hard_collision_energy as anchors
import native_reciprocal_fragment_likelihood as marginal
from native_head_training_roster import TRAIN_SHA, checked, digest, mounted


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-native-fragment-chain'
VERSIONS = {'fit': 2, 'score': 1}
MODEL = 'native_fragment_chain_fit.json'
RESULT = 'native_fragment_chain_result.json'
ARMS = ('marginal', 'chain', 'rewired')
ELEMENT_MASS = marginal.ELEMENT_MASS
PROTON = marginal.PROTON
MAX_LINKS = 384
LOSS_BOUNDS = (15., 35., 70., 140.)
POLICY = (
    'Use the exact frozen 40 eV Enveda-180 hard-isomer pair roles. A sequential hypothesis requires a '
    'closed-shell carbon-containing parent product from a bridge cut and a retained subfragment from one '
    'additional cut in that product. Require both neutral losses to be composition- and mass-feasible. '
    'Match the same one-to-one peak assignments in each arm. Compare shared marginal intensity-rank '
    'features with additional joint-match excess terms for true links or degree-preserving rewirings '
    'within loss bands. Fit the same weighted conditional logistic model by formula on the train-only '
    'role, then score individual candidate choices and reciprocal spectrum assignments on the detached '
    'validation role. Outputs contain only trained coefficients and aggregate scores.'
)


def get_role(inputs, spec, role, selection):
    from rdkit import rdBase

    seal, roster, _ = load_anchors(inputs, spec, role, selection)
    source_pin = seal['source_archive']
    source = checked(mounted(inputs, source_pin['ref'], SUPPLY_MANIFEST), source_pin['sha256'])
    record = json.loads(source.read_bytes())
    if (record['pair_export_count'], record['rdkit']) != (13450, rdBase.rdkitVersion):
        raise ValueError('The original dual-energy candidate archive has changed')
    ids = {item['molecule_id'] for _, left, right in roster for item in (left, right)}
    graphs = {}
    rows = checked(source.with_name(SUPPLY_ROWS), record['pair_export_sha256'])
    with rows.open() as stream:
        for n, line in enumerate(stream, 1):
            entry = json.loads(line)
            for side in ('left', 'right'):
                cand = entry[side]
                key = cand['key']
                if key not in ids:
                    continue
                graph = dict(smiles=cand['smiles'], neutral_formula=cand['formula'], neutral_exact_mass_da=cand['mass'])
                if (cand['fold'] == HELD_FOLD) != (role == 'validation') or graph != graphs.setdefault(key, graph):
                    raise ValueError('Selected source graph or archived fold changed')
    if n != record['pair_export_count'] or graphs.keys() != ids:
        raise ValueError('The selected endpoint graphs do not match the sealed dual-energy source')
    return seal, roster, graphs


def loss_band(loss):
    return bisect_right(LOSS_BOUNDS, loss) - 1


def chain_graph(smiles, formula, neutral_mass):
    from rdkit import Chem

    base = dict(fragments(smiles, formula, neutral_mass))
    mol = Chem.MolFromSmiles(smiles)
    if not base:
        return base, ()
    atoms = [Counter({atom.GetSymbol(): 1, 'H': atom.GetTotalNumHs()}) for atom in mol.GetAtoms()]
    total = sum(atoms, Counter())
    adjacency = [[] for _ in atoms]
    bonds, bridges = [], []
    for bond in mol.GetBonds():
        i, j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        bonds.append((i, j, k))
        adjacency[i].append((j, k))
        adjacency[j].append((i, k))
        if not bond.IsInRing():
            bridges.append((i, j, k))

    def compositions(group):
        composition = sum((atoms[i] for i in group), Counter())
        if not composition['C']:
            return ()
        variants = []
        for shift in (-2, -1, 0, 1, 2):
            variant = composition.copy()
            variant['H'] += shift
            if 0 <= variant['H'] <= total['H'] and closed_shell(variant):
                mass = fsum(ELEMENT_MASS[element] * count for element, count in variant.items()) + PROTON
                if MIN_FRAGMENT <= mass <= neutral_mass + PROTON - MIN_LOSS:
                    variants.append((variant, round(mass, 6)))
        return variants

    def contains(parent, child):
        return all(parent[element] >= count for element, count in child.items())

    universe = set(range(len(atoms)))
    links = set()
    for i, j, first in bridges[:MAX_BRIDGES]:
        left = disconnect(adjacency, (first,), i)
        if j in left or not left < universe:
            continue
        for group in (left, universe - left):
            parents = [(comp, mass) for comp, mass in compositions(group)
                       if mass in base and closed_shell(total - comp)]
            if not parents:
                continue
            for u, v, second in bonds:
                if u not in group or v not in group:
                    continue
                child = disconnect(adjacency, (first, second), u)
                if v in child or not child < group:
                    continue
                for subgroup in (child, group - child):
                    for comp, mass in compositions(subgroup):
                        for parent, parent_mass in parents:
                            if (parent_mass - mass >= MIN_LOSS and contains(parent, comp)
                                    and closed_shell(parent - comp)):
                                links.add((parent_mass, mass))
    links = tuple(sorted(links, key=lambda edge: (edge[0] - edge[1], edge))[:MAX_LINKS])
    for _, child in links:
        base.setdefault(child, 'sequential')
    return base, links


def randomize_links(links, seed):
    """Switch endpoints within loss bands without changing a fragment's degree."""
    rng = Random(seed)
    by_band = defaultdict(list)
    original = set(links)
    for edge in links:
        by_band[loss_band(edge[0] - edge[1])].append(edge)
    transformed = set(links)
    for band, group in sorted(by_band.items()):
        if len(group) < 2:
            continue
        for _ in range(len(group) * 16):
            i, j = rng.sample(range(len(group)), 2)
            old_a, old_b = group[i], group[j]
            a, b = (old_a[0], old_b[1]), (old_b[0], old_a[1])
            if (a in transformed or b in transformed or a in original or b in original
                    or a == b or loss_band(a[0] - a[1]) != band or loss_band(b[0] - b[1]) != band):
                continue
            transformed.difference_update((old_a, old_b))
            transformed.update((a, b))
            group[i], group[j] = a, b
    return tuple(sorted(transformed)), len(original - transformed)


def features(base, links, rewired, spectrum):
    observations = measure(tuple(sorted(base.items())), spectrum)
    strengths = {mass: (1. / sqrt(1 << rank) if rank < ABSENT else 0.)
                 for mass, (_, rank) in zip(sorted(base), observations, strict=True)}
    marginal = [[], [], []]
    for mass, kind in base.items():
        index = 0 if kind.startswith('bridge:') else 1 if kind.startswith('ring:') else 2
        marginal[index].append(strengths[mass])
    baseline = [value for scores in marginal for value in (
        fsum(scores) / sqrt(1 + len(scores)),
        sum(x > 0 for x in scores) / sqrt(1 + len(scores)),
        sum(x >= .5 for x in scores) / sqrt(1 + len(scores)),
    )]

    def excess(edges):
        groups = [[] for _ in LOSS_BOUNDS]
        for left, right in edges:
            groups[loss_band(left - right)].append((strengths[left], strengths[right]))
        values = []
        for group in groups:
            if not group:
                values.extend((0., 0.))
                continue
            a, b = zip(*group, strict=True)
            joint = fsum(x * y for x, y in group)
            excess = joint - fsum(a) * fsum(b) / len(group)
            binary = sum(x > 0 and y > 0 for x, y in group)
            binary -= sum(x > 0 for x in a) * sum(y > 0 for y in b) / len(group)
            values.extend((excess / sqrt(len(group)), binary / sqrt(len(group))))
        return values

    return {
        'marginal': baseline,
        'chain': [*baseline, *excess(links)],
        'rewired': [*baseline, *excess(rewired)],
    }, any(strengths[a] and strengths[b] for a, b in links)


def get_margins(inputs, spec, role, selection):
    import numpy as np
    from multiprocessing import get_context
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    seal, roster, identities = get_role(inputs, spec, role, selection)
    tasks = [(pair, (left, right), tuple(identities[x['molecule_id']] for x in (left, right)))
             for pair, left, right in roster]
    with get_context('fork').Pool(4) as pool:
        rows = list(pool.imap(evaluate_pair, tasks, chunksize=4))
    vectors = {arm: np.asarray([row['arms'][arm] for row in rows], dtype=float) for arm in ARMS}
    if any(not np.isfinite(values).all() for values in vectors.values()):
        raise ValueError('Any undefined score invalidates the fixed comparison budget')
    return seal, rows, vectors


def evaluate_pair(task):
    pair, scans, structures = task
    if any(row['neutral_formula'] != pair['neutral_formula'] for row in structures):
        raise ValueError('Graph formula differs from the measured matched pair')
    graphs, coverage = [], []
    for row in structures:
        mass, literal = row['neutral_exact_mass_da'], row['smiles']
        base, links = chain_graph(literal, row['neutral_formula'], mass)
        seed = int.from_bytes(sha256(literal.encode()).digest()[:8], 'little')
        rewired, changes = randomize_links(links, seed)
        graphs.append((base, links, rewired))
        coverage.append((len(base), len(links), changes))
    spectra = [peak_ranks(scan, fsum(s['precursor_mz'] for s in scans) / 2) for scan in scans]
    margins = {arm: [] for arm in ARMS}
    matched = 0
    for i, spectrum in enumerate(spectra):
        correct, support = features(*graphs[i], spectrum)
        wrong, _ = features(*graphs[1 - i], spectrum)
        matched += support
        for arm in ARMS:
            margins[arm].append([a - b for a, b in zip(correct[arm], wrong[arm], strict=True)])
    return dict(formula=pair['neutral_formula'], coverage=coverage, matched=matched, arms=margins)


def report_coverage(rows):
    return dict(pairs=len(rows), with_both_candidate_graphs=sum(all(n > 0 for n, _, _ in row['coverage']) for row in rows),
                with_correct_joint_peaks=sum(row['matched'] > 0 for row in rows),
                with_rewired_relationships=sum(any(n > 0 for _, _, n in row['coverage']) for row in rows),
                edges=sum(e for row in rows for _, e, _ in row['coverage']),
                rewired_edges=sum(n for row in rows for _, _, n in row['coverage']))


def fit(inputs, out, spec, selection):
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    start = monotonic()
    anchor, rows, data = get_margins(inputs, spec, 'train', selection)
    counts = Counter(row['formula'] for row in rows)
    weights = np.repeat([1 / counts[row['formula']] for row in rows], 2)
    model = {}
    for arm, values in data.items():
        d = values.reshape(-1, values.shape[-1])
        scale = np.maximum(np.sqrt(np.average(d * d, axis=0, weights=weights)), .02)
        classifier = LogisticRegression(C=1., fit_intercept=False, max_iter=600, solver='lbfgs')
        classifier.fit(np.concatenate((d / scale, -d / scale)),
                       np.repeat((1, 0), len(d)), sample_weight=np.tile(weights, 2))
        model[arm] = (classifier.coef_[0] / scale).tolist()
    result = dict(status='sealed', policy=POLICY, role=spec, selection=selection,
                  held_formula_sha256=anchor['held_formula_sha256'], coverage=report_coverage(rows),
                  coefficients=model, competition_submission=False, seconds=round(monotonic() - start, 3))
    write_report(out / MODEL, result)


def score(inputs, out, spec, training, selection, fit_ref, fit_pin):
    import numpy as np

    start = monotonic()
    path = checked(mounted(inputs, fit_ref, MODEL), fit_pin)
    model = json.loads(path.read_bytes())
    anchor, rows, data = get_margins(inputs, spec, 'validation', selection)
    if (model['status'], model['policy'], model['role'], model['selection'], model['held_formula_sha256']) != (
            'sealed', POLICY, training, selection, anchor['held_formula_sha256']):
        raise ValueError('Detached scoring roles differ from the fit-only receipt')
    evidence = {arm: d @ np.asarray(model['coefficients'][arm]) for arm, d in data.items()}

    def hit(margin):
        return (margin > 0).astype(float) + (margin == 0) * .5

    def summarize(indices):
        by_formula = defaultdict(list)
        for local_i, i in enumerate(indices):
            by_formula[rows[i]['formula']].append(local_i)
        groups = [np.asarray(v) for v in by_formula.values()]
        draws = np.random.default_rng(20261201).integers(0, len(groups), (4096, len(groups)))
        sizes = np.asarray([len(group) for group in groups])[draws].sum(axis=1)
        values = {arm: margins[indices] for arm, margins in evidence.items()}
        metrics = {arm: dict(top1=float(hit(d).mean()), reciprocal=float(hit(d.sum(axis=1)).mean()),
                             both_correct=int(np.all(d > 0, axis=1).sum()), assignment_ties=int((d.sum(axis=1) == 0).sum()))
                   for arm, d in values.items()}
        contrasts = {}
        for arm, base in (('chain', 'marginal'), ('chain', 'rewired')):
            items = {}
            for metric, observations in (
                    ('top1', {key: hit(d).mean(axis=1) for key, d in values.items()}),
                    ('reciprocal', {key: hit(d.sum(axis=1)) for key, d in values.items()})):
                delta = observations[arm] - observations[base]
                sums = np.asarray([delta[group].sum() for group in groups])[draws].sum(axis=1)
                items[metric] = dict(delta=float(delta.mean()),
                                     formula_bootstrap_ci95=np.quantile(sums / sizes, [.025, .975]).tolist())
            contrasts[f'{arm}_vs_{base}'] = items
        return dict(pairs=len(indices), arms=metrics, contrasts=contrasts)

    all_pairs = np.arange(len(rows))
    matched = [i for i, row in enumerate(rows) if row['matched']]
    rewired = [i for i, row in enumerate(rows) if any(n for _, _, n in row['coverage'])]
    metrics = {name: summarize(idx) for name, idx in
               (('all', all_pairs), ('observed_joint', matched), ('mutable_links', rewired)) if len(idx)}
    result = dict(status='scored', policy=POLICY, validation=spec, training=training,
                  fit=dict(ref=fit_ref, sha256=fit_pin), coverage=report_coverage(rows), metrics=metrics,
                  competition_submission=False, seconds=round(monotonic() - start, 3))
    write_report(out / RESULT, result)


def write_report(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps(value, allow_nan=False), flush=True)


def build(role, out, fit_pin=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    receipt = json.loads((REFS / '075-native-hard-pairs-m060-2026-11-29.json').read_bytes())
    if receipt['status'] != 'VERIFIED' or receipt['kernel_status'] != 'COMPLETE':
        raise ValueError('Both exact measured hard-isomer roles must be verified')
    data = {name: {k: receipt['data'][name][k] for k in ('ref', 'sha256')} for name in ('train', 'validation')}
    selection = receipt['data']['train']['seal']['pair_selection_sha256']
    if selection != receipt['data']['validation']['seal']['pair_selection_sha256']:
        raise ValueError('Training and validation pair selections have different provenance')
    use = 'train' if role == 'fit' else 'validation'
    graph_source = receipt['data'][use]['seal']['source_archive']
    mounts = [data[use]['ref'], graph_source['ref']]
    slug = f'{SLUG}-{role}'
    if role == 'fit':
        output, operation = MODEL, f'fit(inputs, out, {data[use]!r}, {selection!r})'
        endpoint = fit
    else:
        if not re.fullmatch('[a-f0-9]{64}', fit_pin or ''):
            raise ValueError('Detached score needs the exact fit output SHA256')
        fit_ref = f'{OWNER}/{SLUG}-fit/{VERSIONS["fit"]}'
        mounts.append(fit_ref)
        output, endpoint = RESULT, score
        operation = f'score(inputs, out, {data[use]!r}, {data["train"]!r}, {selection!r}, {fit_ref!r}, {fit_pin!r})'
    const = ('TRAIN_SHA', 'MODEL', 'RESULT', 'ARMS', 'ELEMENT_MASS', 'PROTON', 'MAX_LINKS', 'LOSS_BOUNDS', 'POLICY')
    constants = {key: globals()[key] for key in const}
    constants.update({key: getattr(marginal, key) for key in (
        'MAX_ATOMS', 'MAX_BRIDGES', 'MAX_RING_PAIRS', 'MAX_MASSES', 'MAX_PEAKS', 'ABSENT', 'MIN_FRAGMENT', 'MIN_LOSS')})
    constants.update(COHORTS=anchors.COHORTS, ANCHOR=anchors.ANCHOR, ANCHOR_SEED=anchors.hard.SEED,
                     HELD_FOLD=anchors.inventory.HELD_FOLD, SUPPLY_MANIFEST=anchors.inventory.SUPPLY_MANIFEST,
                     SUPPLY_ROWS=anchors.inventory.SUPPLY_ROWS)
    constants.update({key: getattr(anchors.original, key) for key in (
        'SOURCE', 'INSTRUMENT', 'ADDUCT', 'PPM', 'SEAL', 'STRUCTURES', 'SCANS', 'PAIRS')})
    header = ('from bisect import bisect_left,bisect_right\nfrom collections import Counter,defaultdict\n'
              'from hashlib import file_digest,sha256\nfrom itertools import combinations\nimport json,subprocess,sys\n'
              'from math import fsum,isclose,isfinite,sqrt\nfrom pathlib import Path\nfrom random import Random\n'
              'from time import monotonic\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    helper = (mounted, digest, checked, anchors.load_anchors, marginal.cut_class, marginal.disconnect, marginal.closed_shell,
              marginal.fragments, marginal.peak_ranks, marginal.measure, get_role, loss_band, chain_graph,
              randomize_links, features, evaluate_pair, get_margins, report_coverage, write_report, endpoint)
    code = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                         *(getsource(fn) for fn in helper), operation)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{meta["id"]}/{VERSIONS[role]}', runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), mounts=mounts, output=output, device='CPU',
                role=use, graph_source=graph_source, competition_submission=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('fit', 'score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--fit-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
