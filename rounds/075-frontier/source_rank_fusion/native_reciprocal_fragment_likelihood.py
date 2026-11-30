"""Fit a cut-type fragment likelihood on measured and swapped isomer spectra."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from inspect import getsource
from itertools import combinations
import json
from math import fsum, isclose, isfinite, log, sqrt
from pathlib import Path
from random import Random
import re
from runpy import run_path
from time import monotonic

import bond_cut_isomer as acyclic
from candidate_objective_native_pairs import PROTON
import native_reciprocal_pair_fit as paired
from native_head_training_roster import INVENTORY, INVENTORY_SEAL, TRAIN_SHA, checked


HERE = Path(__file__).resolve().parent
FIT_SLUG = 'enveda-075-native-fragment-likelihood-fit'
SCORE_SLUG = 'enveda-075-native-fragment-likelihood-score'
INVENTORY_FILE = 'cr1_official_train_inventory.json'
INVENTORY_STRUCTURES = 'cr1_pilot_structures.parquet'
MODEL = 'native_fragment_likelihood_model.json'
RESULT = 'native_fragment_likelihood_result.json'
ROWS = 'native_fragment_likelihood_rows.json'
ELEMENT_MASS = acyclic.ELEMENT_MASS
PAIR_COUNTS = {'train': (665, 513, 17), 'validation': (59, 57, 1)}
ION_CHANNEL = ('enveda-180', 'timsTOF', '[M+H]+')
SELECTED = ('structure_index', 'molecule_id', 'split', 'split_group', 'neutral_formula', 'neutral_exact_mass_da', 'morgan_r2_1024')
MAX_ATOMS, MAX_BRIDGES, MAX_RING_PAIRS, MAX_MASSES = 120, 64, 160, 192
MAX_PEAKS, ABSENT = 64, 7
MIN_FRAGMENT, MIN_LOSS = 35., 15.
ABSENT_WEIGHT, SMOOTHING = .25, 16.
ARMS = ('likelihood', 'bridge_likelihood', 'match_count')
VIEWS = ('real', 'swap', 'zero')
POLICY = ('Independent approximation inspired by MolDiscovery, trained on sealed official Enveda pairs. '
          'Compare bridges and same-ring two-edge cuts. Estimate log-rank likelihood ratios by cut type '
          'from correctly aligned training scans versus measured matched swapped scans. The missing-fragment '
          'term is discounted and the empty score is subtracted per candidate. Evaluate on separately sealed '
          'formulas, spectra, structures and scaffolds. Both candidates are known by design.')


def read_role(inputs, spec, role):
    import pyarrow.parquet as pq
    from rdkit import rdBase

    path = mounted(inputs, spec['ref'], DATA_SEAL)
    seal = load_json(path, spec['sha256'])
    n, formulas, same_scaffold = PAIR_COUNTS[role]
    if (seal['status'] != 'sealed' or seal['role'] != role or seal['reciprocal_pairs'] != n
            or seal['inventory_ref'] != INVENTORY or seal['inventory_seal_sha256'] != INVENTORY_SEAL
            or seal['train_sha256'] != TRAIN_SHA or seal['competition_submission'] is not False
            or seal['cohorts'][role]['same_scaffold_pairs'] != same_scaffold
            or seal['cohorts'][role]['formulas'] != formulas or tuple(seal['channel']) != ION_CHANNEL
            or set(seal['outputs']) != {STRUCTURES, SCANS, PAIRS}):
        raise ValueError('Expected the exact independently sealed measured pair role')
    structures, scans, pairs = (pq.read_table(check_file(path.with_name(name), seal['outputs'][name])).to_pylist()
                                for name in (STRUCTURES, SCANS, PAIRS))
    expected = {row['molecule_id']: row for row in structures}
    if len(pairs) != n or len(scans) != len(structures) or len(expected) != len(structures) or len(structures) != 2 * n:
        raise ValueError('Unexpected scans or candidate roster size')

    source = mounted(inputs, INVENTORY, INVENTORY_FILE)
    inventory = load_json(source, INVENTORY_SEAL)
    if (inventory['status'] != 'measured' or inventory['training_sha256'] != TRAIN_SHA
            or inventory['rdkit'] != rdBase.rdkitVersion):
        raise ValueError('The molecule graph inventory is not the sealed source chemistry')
    batch = pq.read_table(checked(source.with_name(INVENTORY_STRUCTURES), inventory['files'][INVENTORY_STRUCTURES]),
                          columns=[*SELECTED[1:], 'smiles'], filters=[('split', '=', role), ('molecule_id', 'in', sorted(expected))])
    chemistry = {row['molecule_id']: row for row in batch.to_pylist()}
    if batch.num_rows != len(expected) or chemistry.keys() != expected.keys():
        raise ValueError('Inventory did not recover only the role candidate graphs')
    for index, row in enumerate(structures):
        if (row['structure_index'] != index or row['split'] != role
                or any(row[k] != chemistry[row['molecule_id']][k] for k in SELECTED[1:])):
            raise ValueError('Graph role, fingerprint, formula, mass or scaffold changed')
    return seal, structures, scans, pairs, {mid: item['smiles'] for mid, item in chemistry.items()}


def cut_class(a, b):
    elements = frozenset((a, b))
    if elements == {'C'}:
        return 'CC'
    if elements == {'C', 'N'}:
        return 'CN'
    if elements == {'C', 'O'}:
        return 'CO'
    return 'other'


def disconnect(adjacency, blocked, origin):
    visited, pending = {origin}, [origin]
    while pending:
        j = pending.pop()
        for neighbor, bond in adjacency[j]:
            if bond not in blocked and neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    return visited


def closed_shell(formula):
    dbe2 = (2 * formula['C'] + 2 + formula['N'] + formula['P'] - formula['H']
            - formula['F'] - formula['Cl'] - formula['Br'])
    return dbe2 >= 0 and dbe2 % 2 == 0


def fragments(smiles, formula, neutral_mass):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or CalcMolFormula(mol) != formula or not isclose(CalcExactMolWt(mol), neutral_mass, abs_tol=1e-6, rel_tol=0):
        raise ValueError('Inventory graph chemistry disagrees with its sealed formula or mass')
    n = mol.GetNumAtoms()
    if n > MAX_ATOMS or len(Chem.GetMolFrags(mol)) != 1 or any(
            a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons() or a.GetSymbol() not in ELEMENT_MASS
            or a.GetSymbol() == 'H' for a in mol.GetAtoms()):
        return ()
    atom_symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    atoms = [Counter({symbol: 1, 'H': a.GetTotalNumHs()}) for a, symbol in zip(mol.GetAtoms(), atom_symbols, strict=True)]
    total = sum(atoms, Counter())
    adjacency = [[] for _ in atoms]
    endpoints, chemistry, bridges = [], [], []
    for bond in mol.GetBonds():
        i, j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        endpoints.append((i, j))
        chemistry.append(cut_class(atom_symbols[i], atom_symbols[j]))
        adjacency[i].append((j, k))
        adjacency[j].append((i, k))
        if not bond.IsInRing():
            bridges.append((k,))
    ring_joints = {}
    for ring in mol.GetRingInfo().BondRings():
        for ij in combinations(sorted(ring), 2):
            ring_joints[ij] = min(len(ring), ring_joints.get(ij, len(ring)))
    rings = sorted(ring_joints, key=lambda ij: (ring_joints[ij], ij))[:MAX_RING_PAIRS]
    universe = set(range(n))
    hypotheses = {}
    for cut in (*bridges[:MAX_BRIDGES], *rings):
        i, j = endpoints[cut[0]]
        left = disconnect(adjacency, cut, i)
        right = universe - left
        if j in left or not right or disconnect(adjacency, cut, j) != right:
            continue
        cut_types = sorted(chemistry[k] for k in cut)
        category = ('bridge:' if len(cut) == 1 else 'ring:') + '+'.join(cut_types)
        shifts = (-1, 1) if len(cut) == 1 else (-2, 0, 2)
        for side in (left, right):
            fragment = sum((atoms[i] for i in side), Counter())
            original_h = fragment['H']
            for shift in shifts:
                fragment['H'] = original_h + shift
                if not 0 <= fragment['H'] <= total['H'] or not fragment['C'] or not closed_shell(fragment):
                    continue
                loss = total - fragment
                if not closed_shell(loss):
                    continue
                mass = fsum(ELEMENT_MASS[element] * count for element, count in fragment.items()) + PROTON
                if mass < MIN_FRAGMENT or neutral_mass + PROTON - mass < MIN_LOSS:
                    continue
                rounded = round(mass, 6)
                priority = len(cut), abs(shift), cut, category
                if rounded not in hypotheses or priority < hypotheses[rounded]:
                    hypotheses[rounded] = priority
    selected = sorted(hypotheses, key=lambda mass: (hypotheses[mass], mass))[:MAX_MASSES]
    return tuple(sorted((mass, hypotheses[mass][-1]) for mass in selected))


def peak_ranks(scan, shared_parent):
    peaks = {}
    for mz, intensity in zip(scan['ms2_mzs'], scan['ms2_normalized_intensities'], strict=True):
        if not isfinite(mz) or not isfinite(intensity):
            raise ValueError('Unusable measured peak in sealed spectrum')
        if MIN_FRAGMENT <= mz <= shared_parent - MIN_LOSS and intensity > 0:
            peaks[mz] = max(peaks.get(mz, 0.), intensity)
    by_strength = sorted(peaks, key=lambda mz: (-peaks[mz], mz))[:MAX_PEAKS]
    sorted_masses = sorted(by_strength)
    rank = {mz: i for i, mz in enumerate(by_strength, 1)}
    return sorted_masses, rank


def measure(graph, spectrum):
    masses, ranks = spectrum
    proposals = []
    for idx, (expected, kind) in enumerate(graph):
        tolerance = min(.015, max(.003, expected * 20e-6))
        lo, hi = bisect_left(masses, expected - tolerance), bisect_right(masses, expected + tolerance)
        # Match one graph mass to one measured peak, including alternate cut types.
        for peak in masses[lo:hi]:
            proposals.append((kind.startswith('ring:'), abs(peak - expected) / tolerance, ranks[peak], idx))
    used = set()
    observed = [ABSENT] * len(graph)
    for _, _, rank, idx in sorted(proposals):
        if observed[idx] == ABSENT and rank not in used:
            observed[idx] = rank.bit_length() - 1
            used.add(rank)
    return tuple((category, rank) for (_, category), rank in zip(graph, observed, strict=True))


def observed_pairs(inputs, spec, role):
    seal, structs, scans, pairs, smiles = read_role(inputs, spec, role)
    used_structures, used_scans, pair_ids = set(), set(), set()
    outcomes = []
    for pair in pairs:
        ix, jx = pair['structure_a'], pair['structure_b']
        px, qx = pair['scan_a'], pair['scan_b']
        if not (0 <= ix < len(structs) and 0 <= jx < len(structs) and 0 <= px < len(scans) and 0 <= qx < len(scans)):
            raise ValueError('Measured pair points outside its sealed role')
        a, b = structs[ix], structs[jx]
        p, q = scans[px], scans[qx]
        ev = pair['collision_energy_ev']
        parent = (p['precursor_mz'] + q['precursor_mz']) / 2
        formula = pair['neutral_formula']
        if (ix == jx or px == qx or {ix, jx} & used_structures or {px, qx} & used_scans or pair['pair_id'] in pair_ids
                or not isfinite(ev) or ev <= 0 or not isfinite(parent) or parent <= 0 or pair['split'] != role
                or a['neutral_formula'] != formula or b['neutral_formula'] != formula
                or a['morgan_r2_1024'] == b['morgan_r2_1024']
                or abs(p['precursor_mz'] - q['precursor_mz']) / min(p['precursor_mz'], q['precursor_mz']) > 10.000001e-6):
            raise ValueError('Unexpected measured same-formula, same-energy pair geometry')
        for index, structure_index, spectrum, endpoint in ((px, ix, p, a), (qx, jx, q, b)):
            precursor = spectrum['precursor_mz']
            if (spectrum['scan_index'] != index or spectrum['structure_index'] != structure_index or precursor <= 0
                    or abs(precursor - endpoint['neutral_exact_mass_da'] - PROTON) > precursor * 10.000001e-6
                    or spectrum['collision_energy_ev'] != [ev] or spectrum['split'] != role
                    or spectrum['molecule_id'] != endpoint['molecule_id']
                    or (spectrum['source'], spectrum['instrument_type'], spectrum['adduct']) != ION_CHANNEL):
                raise ValueError('Measured spectra, graph identities or acquisition channels disagree')
        used_structures.update((ix, jx))
        used_scans.update((px, qx))
        pair_ids.add(pair['pair_id'])
        graph = [fragments(smiles[r['molecule_id']], formula, r['neutral_exact_mass_da']) for r in (a, b)]
        same_scaffold = a['split_group'] == b['split_group']
        real, zero = (), ()
        if all(graph):
            spectra = [peak_ranks(scan, parent) for scan in (p, q)]
            real = tuple(tuple(measure(g, s) for g in graph) for s in spectra)
            zero = tuple(measure(g, ((), {})) for g in graph)
        outcomes.append((pair, same_scaffold, real, zero))
    _, n_formulas, n_shared = PAIR_COUNTS[role]
    if (len({p['neutral_formula'] for p, *_ in outcomes}) != n_formulas
            or sum(same for _, same, _, _ in outcomes) != n_shared):
        raise ValueError('Held isolation or expected paired group sizes changed')
    return seal, outcomes


def fit_ratios(outcomes):
    classes = [defaultdict(Counter) for _ in range(2)]
    pooled = [Counter(), Counter()]
    usable = [pair for pair, _, real, _ in outcomes if real]
    formulas = Counter(pair['neutral_formula'] for pair in usable)
    if not usable:
        raise ValueError('No informative training pair has two supported fragment graphs')
    for pair, _, real, _ in outcomes:
        if not real:
            continue
        weight = 1 / formulas[pair['neutral_formula']]
        for label, assignments in enumerate(((real[0][0], real[1][1]), (real[0][1], real[1][0]))):
            for measured in assignments:
                for cut, rank in measured:
                    classes[label][cut][rank] += weight
                    pooled[label][rank] += weight
    probabilities = [[(counts[k] + .5) / (fsum(counts.values()) + (ABSENT + 1) * .5)
                      for k in range(ABSENT + 1)] for counts in pooled]
    default = [log(a / b) for a, b in zip(*probabilities, strict=True)]
    ratios = {}
    for cut in sorted(classes[0].keys() | classes[1].keys()):
        distributions = []
        for group, prior in zip(classes, probabilities, strict=True):
            counts = group[cut]
            denom = fsum(counts.values()) + SMOOTHING
            distributions.append([(counts[k] + SMOOTHING * prior[k]) / denom for k in range(ABSENT + 1)])
        ratios[cut] = [log(a / b) for a, b in zip(*distributions, strict=True)]
    by_rank = {name: {cut: dict(group[cut]) for cut in sorted(group)}
               for name, group in zip(('measured', 'swap'), classes, strict=True)}
    return dict(default=default, ratios=ratios, counts=by_rank, pairs=len(usable), formulas=len(formulas))


def score_fragments(observed, fit, arm):
    if not observed:
        return 0.
    if arm == 'match_count':
        return float(sum(rank != ABSENT for _, rank in observed))
    selected = tuple((kind, rank) for kind, rank in observed if arm != 'bridge_likelihood' or kind.startswith('bridge:'))
    score = []
    for kind, rank in selected:
        if rank != ABSENT:
            values = fit['ratios'].get(kind, fit['default'])
            score.append(values[rank] - ABSENT_WEIGHT * values[ABSENT])
    return fsum(score) / sqrt(len(selected)) if selected else 0.


def margins(matrix, fit, arm):
    xx, xy = (score_fragments(item, fit, arm) for item in matrix[0])
    yx, yy = (score_fragments(item, fit, arm) for item in matrix[1])
    return xx - xy, yy - yx


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def train_fragments(inputs, out, spec):
    start = monotonic()
    seal, outcomes = observed_pairs(inputs, spec, 'train')
    fit = fit_ratios(outcomes)
    out.mkdir(parents=True, exist_ok=True)
    model = dict(status='sealed', policy=POLICY, scope='fit_only', train=spec, train_pairs=len(outcomes),
                 train_formula_count=PAIR_COUNTS['train'][1], fitting=fit,
                 held_formula_sha256=seal['held_formula_sha256'], pair_selection_sha256=seal['pair_selection_sha256'],
                 competition_submission=False, seconds=round(monotonic() - start, 3))
    write_json(out / MODEL, model)
    print(json.dumps({k: model[k] for k in ('status', 'train_pairs', 'train_formula_count', 'seconds')}), flush=True)


def score_fragments_holdout(inputs, out, spec, model_ref, model_pin, train):
    start = monotonic()
    path = mounted(inputs, model_ref, MODEL)
    model = load_json(path, model_pin)
    seal, outcomes = observed_pairs(inputs, spec, 'validation')
    if (model['status'] != 'sealed' or model['scope'] != 'fit_only' or model['policy'] != POLICY
            or model['competition_submission'] is not False or model['train'] != train
            or model['train_pairs'] != PAIR_COUNTS['train'][0] or model['train_formula_count'] != PAIR_COUNTS['train'][1]
            or any(model[k] != seal[k] for k in ('held_formula_sha256', 'pair_selection_sha256'))):
        raise ValueError('Fragment model has a different fit role or measured-pair split')
    fit = model['fitting']
    rows = []
    for pair, same_scaffold, real, zero in outcomes:
        row = dict(pair_id=pair['pair_id'], formula=pair['neutral_formula'], eV=pair['collision_energy_ev'],
                   morgan_tanimoto=pair['morgan_tanimoto'], same_scaffold=same_scaffold, supported=bool(real),
                   proposals=[len(a) for a in zero], ring_proposals=[sum(k.startswith('ring:') for k, _ in a) for a in zero])
        for arm in ARMS:
            results = (margins(real, fit, arm), margins(real[::-1], fit, arm), margins((zero, zero), fit, arm)) if real else ((0., 0.),) * 3
            values = dict(zip(VIEWS, results, strict=True))
            if values['zero'] != (0., 0.) or values['swap'] != tuple(-m for m in values['real'][::-1]):
                raise ValueError('A candidate-only signal survived the identical zero or swap control')
            row.update({f'{arm}_{view}': value for view, value in values.items()})
        rows.append(row)
    eligible = [r for r in rows if r['supported']]
    metrics, contrasts = {}, {}
    for key, values in (('all', rows), ('supported', eligible)):
        if values:
            metrics[key] = {arm: {view: compare(values, f'{arm}_{view}', None) for view in VIEWS} for arm in ARMS}
            contrasts[key] = {arm: compare(values, 'likelihood_real', f'{arm}_real') for arm in ARMS[1:]}
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    write_json(table, rows)
    result = dict(status='scored', policy=POLICY, model={'ref': model_ref, 'sha256': model_pin}, held=spec,
                  pairs=len(rows), pairs_supported=len(eligible), metrics=metrics, contrasts=contrasts,
                  rows=artifact(table), competition_submission=False, seconds=round(monotonic() - start, 3))
    write_json(out / RESULT, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(role, out, fit_pin):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    source = json.loads((HERE.parents[2] / 'data/references/075-native-reciprocal-assignment-2026-11-29.json').read_bytes())['data']
    for split, record in source.items():
        if (record['ref'] != f'jiyujia/enveda-075-native-reciprocal-pairs-{split}/1'
                or record['seal']['role'] != split or record['seal']['reciprocal_pairs'] != PAIR_COUNTS[split][0]
                or record['seal']['inventory_ref'] != INVENTORY or record['seal']['inventory_seal_sha256'] != INVENTORY_SEAL):
            raise ValueError('Expected exact reciprocal pair roles')
    data_role = 'train' if role == 'fit' else 'validation'
    spec = {key: source[data_role][key] for key in ('ref', 'sha256')}
    mounts = [spec['ref'], INVENTORY]
    if role == 'fit':
        if fit_pin is not None:
            raise ValueError('Fit must use only the independent training role')
        slug, outputs, funcs = FIT_SLUG, [MODEL], (fit_ratios, train_fragments)
        invocation = f'train_fragments(inputs, out, {spec!r})'
    else:
        if not re.fullmatch('[a-f0-9]{64}', fit_pin or ''):
            raise ValueError('A detached validation needs the exact fit receipt SHA256')
        fit_ref = f'jiyujia/{FIT_SLUG}/1'
        train = {key: source['train'][key] for key in ('ref', 'sha256')}
        mounts.append(fit_ref)
        slug, outputs = SCORE_SLUG, [RESULT, ROWS]
        funcs = (paired.pair_metrics, paired.compare, score_fragments, margins, score_fragments_holdout)
        invocation = f'score_fragments_holdout(inputs, out, {spec!r}, {fit_ref!r}, {fit_pin!r}, {train!r})'
    const = ('INVENTORY', 'INVENTORY_SEAL', 'TRAIN_SHA', 'INVENTORY_FILE', 'INVENTORY_STRUCTURES', 'MODEL', 'RESULT', 'ROWS',
             'ELEMENT_MASS', 'PROTON', 'PAIR_COUNTS', 'ION_CHANNEL', 'SELECTED', 'MAX_ATOMS', 'MAX_BRIDGES', 'MAX_RING_PAIRS',
             'MAX_MASSES', 'MAX_PEAKS', 'ABSENT', 'MIN_FRAGMENT', 'MIN_LOSS', 'ABSENT_WEIGHT', 'SMOOTHING', 'ARMS', 'VIEWS', 'POLICY')
    constants = {name: globals()[name] for name in const} | {name: getattr(paired, name) for name in ('DATA_SEAL', 'STRUCTURES', 'SCANS', 'PAIRS')}
    constants['SEED'] = paired.base.SEED
    header = ('from bisect import bisect_left,bisect_right\nfrom collections import Counter,defaultdict\n'
              'from hashlib import file_digest\nfrom itertools import combinations\nimport json,subprocess,sys\n'
              'from math import fsum,isclose,isfinite,log,sqrt\nfrom pathlib import Path\n'
              'from random import Random\nfrom time import monotonic\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    helpers = (paired.base.digest, paired.base.mounted, paired.base.check_file, paired.base.artifact, paired.load_json, checked,
               read_role, cut_class, disconnect, closed_shell, fragments, peak_ranks, measure, observed_pairs, write_json)
    run = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                       *(getsource(fn) for fn in (*helpers, *funcs)), invocation)) + '\n'
    compile(run, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(run)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(run.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), mounts=mounts, outputs=outputs, pair_source=spec)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('fit', 'score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--fit-pin')
    print(json.dumps(build(**vars(cli.parse_args()))))
