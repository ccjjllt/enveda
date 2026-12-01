"""Blind fixed-budget JESTR tail ranking and detached E180121 grading."""

import argparse
import base64
from hashlib import sha1
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import e180121_glacier_diagnostic_peaks as diagnostic
from e180121_v80_bridge_exact_mirror import qualified_bridge
import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as truth_proof
import e180121_v80_split_acquisition as held
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-e180121-jestr-tail'
WEIGHT_REF = 'danieludekwe/jestr-massspecgym-weights/1'
AUTHOR_COMMIT = 'a5619c18a85a49171d60ead079684ae667cc0dd0'
SPLIT_BLOB = '7862dc775bf941599722e035c6b7fa90d358e027'
WEIGHTS = {'inter': (2793311, 'a96e27969be80ec0bf66f4c0a55c191c1d933178'),
           'mol_enc': (7743984, 'dcc502ddfda09ea632c7a9c36bc496f21683bfb4'),
           'spec_enc': (10400383, 'c5e81e643b75e043eadee2605282af3aeea63dfd')}
POSITIONS = 'e180121_jestr_tail_positions.json'
BLIND_SEAL = 'e180121_jestr_tail_seal.json'
GRADE = 'e180121_jestr_tail_grade.json'
VIEWS = ('real', 'precursor', 'zero', 'shift_minus', 'shift_plus', 'wrong_real', 'wrong',
         'real_cosine', 'precursor_cosine', 'kaggle_scale_real', 'kaggle_scale_precursor')
POLICY = ('Terminal stock protected rank 1 and credible library/APEX; same-formula fixed slots 2–5; '
          'stock group order plus 0.2 × full tail width × population-z JESTR score over the frozen tail.')


def git_blob(data):
    return sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def load_weights():
    weights, digests = {}, {}
    for kind, (size, git_sha) in WEIGHTS.items():
        name = f'pretrained_{kind}_model_1741546103623_best.pt'
        raw = file_for(inputs, WEIGHT_REF, name).read_bytes()
        if (len(raw), git_blob(raw)) != (size, git_sha):
            raise ValueError(f'Public mount and official GitHub blob differ for {kind}')
        weights[kind] = torch.load(BytesIO(raw), weights_only=True, map_location='cpu')
        digests[kind] = sha256(raw).hexdigest()
    return weights, digests


def encode_molecule(smiles, weights):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None

    def onehot(value, choices, unknown=False):
        return [float(value == candidate) for candidate in choices] + ([float(value not in choices)] if unknown else [])

    hybrid = Chem.HybridizationType
    bond = Chem.BondType
    chiral = Chem.ChiralType
    rows = []
    for atom in mol.GetAtoms():
        bond_types = {edge.GetBondType() for edge in atom.GetBonds()}
        rows.append([atom.GetMass() / 100.] +
                    onehot(atom.GetSymbol(), ('H','C','O','N','P','S','Cl','F','Br','I','Si','B','As','Se'), True) +
                    [float(kind in bond_types) for kind in (bond.SINGLE,bond.DOUBLE,bond.TRIPLE,bond.AROMATIC)] +
                    onehot(atom.GetDegree(), range(11)) + onehot(atom.GetTotalDegree(), range(6)) +
                    onehot(atom.GetValence(Chem.ValenceType.EXPLICIT), range(1, 7)) +
                    onehot(atom.GetValence(Chem.ValenceType.IMPLICIT), range(7)) +
                    onehot(atom.GetHybridization(), (hybrid.SP,hybrid.SP2,hybrid.SP3,hybrid.SP3D,hybrid.SP3D2)) +
                    onehot(atom.GetTotalNumHs(), range(5)) + onehot(atom.GetFormalCharge(), range(-2, 3)) +
                    onehot(atom.GetNumRadicalElectrons(), range(5)) + onehot(atom.GetIsAromatic(), (False, True)) +
                    onehot(atom.IsInRing(), (False, True)) + onehot(atom.GetChiralTag(), (
                        chiral.CHI_UNSPECIFIED,chiral.CHI_TETRAHEDRAL_CW,chiral.CHI_TETRAHEDRAL_CCW,chiral.CHI_OTHER)))
    features = torch.tensor(rows, dtype=torch.float32)
    if features.shape[1] != 78:
        raise ValueError('Wrong released atom feature width')
    adjacency = torch.eye(len(rows), dtype=torch.float32)
    for edge in mol.GetBonds():
        i, j = edge.GetBeginAtomIdx(), edge.GetEndAtomIdx()
        adjacency[i, j] = adjacency[j, i] = 1.
    for layer in range(3):
        prefix = f'GNN.gnn_layers.{layer}.'
        neighbours = torch.relu((adjacency @ features) @ weights[prefix + 'graph_conv.weight'] +
                                weights[prefix + 'graph_conv.bias'])
        residual = torch.relu(project(features, weights, prefix + 'res_connection'))
        prefix += 'bn_layer.'
        features = F.batch_norm(neighbours + residual, weights[prefix + 'running_mean'],
                                weights[prefix + 'running_var'], weights[prefix + 'weight'],
                                weights[prefix + 'bias'], training=False)
    return project(torch.relu(project(features.max(dim=0).values, weights, 'fc1_graph')), weights, 'fc2_graph')


def project(data, weights, name):
    return F.linear(data, weights[name + '.weight'], weights[name + '.bias'])


def spectrum_vector(mz, intensities, scale=999.):
    mz, intensities = np.asarray(mz, float), np.asarray(intensities, float)
    valid = (mz >= 1.) & (mz <= 1000.) & np.isfinite(mz) & np.isfinite(intensities) & (intensities > 0.)
    mz, intensities = mz[valid], intensities[valid]
    fractions = (intensities / intensities.max() if scale == 999. and len(intensities) else intensities) * scale
    bins = np.bincount((mz - 1.).astype(int), weights=fractions, minlength=1000).astype(np.float32)
    return np.log10(bins + 1.) / 3.


def jestr_scores(candidates, vectors, weights, cosine=False):
    features = torch.from_numpy(np.stack(vectors))
    for layer in range(1, 4):
        features = project(features, weights['spec_enc'], f'mz_fc{layer}')
        if layer < 3:
            features = torch.relu(features)
    if cosine:
        result = F.normalize(features, dim=1) @ F.normalize(candidates, dim=1).T
    else:
        result = torch.cat((candidates[None, :, :].expand(len(features), -1, -1),
                            features[:, None, :].expand(-1, len(candidates), -1)), dim=-1)
        for layer in range(1, 6):
            result = project(result, weights['inter'], f'fp_fc{layer}')
            if layer < 5:
                result = torch.relu(result)
        result = torch.sigmoid(result[..., 0])
    return result.mean(dim=0).numpy().astype(float)


def scan_peaks(row, count=None):
    masses = np.asarray(row['ms2_mzs'], dtype=float)
    intensities = np.asarray(row['ms2_normalized_intensities'], dtype=float)
    valid = np.isfinite(masses) & (masses >= 1.) & (masses <= 1000.) & np.isfinite(intensities) & (intensities > 0.)
    masses, intensities = masses[valid], intensities[valid]
    order = np.argsort(-intensities, kind='stable')[:count]
    return masses[order], intensities[order]


def matched_donor(mid, query, scans):
    options = []
    for other, rows in scans.items():
        if other == mid:
            continue
        for row in rows:
            separation = abs(query['precursor_mz'] - row['precursor_mz'])
            if row['collision_energy_ev'] == query['collision_energy_ev'] and separation <= query['precursor_mz'] * 1e-5:
                options.append((separation, other, row['spectrum_id'], row))
    if not options:
        return None
    _, other, _, row = min(options)
    return other, row


def reassign(groups, scores, size):
    ordering = list(range(size))
    values = np.asarray(scores)
    if not np.isfinite(values).all() or values.std() <= 1e-8:
        return ordering
    signal = (values - values.mean()) / values.std()
    for slots in groups:
        fused = -np.arange(len(slots)) + .2 * (size - 1) * signal[np.asarray(slots) - 1]
        for index, selected in zip(slots, np.argsort(-fused, kind='stable'), strict=True):
            ordering[index] = slots[selected]
    return ordering


def blind():
    from time import monotonic
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Unexpected RDKit version')
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    stock, archive, files = frozen_stock()
    scans = read_acquisitions(inputs, CONFIG['bridge'], CONFIG['bridge_pin'])
    if stock.keys() != scans.keys() or len(stock) != 121:
        raise ValueError('Original slate and anonymous scans differ')
    library = pq.read_table(BytesIO(read_bytes_checked(archive / 'frozen_candidate_evidence.parquet',
                                                       files['frozen_candidate_evidence.parquet'])),
                            columns=['molecule_id', 'library_max']).to_pandas().groupby('molecule_id').library_max.max()
    apex = json.loads(read_bytes_checked(archive / 'pc_guard_apex_provenance.json',
                                        files['pc_guard_apex_provenance.json']))
    if apex['verified_both_sources'] is not True:
        raise ValueError('APEX protection is missing')
    weights, digests = load_weights()
    cases, counts, molecules = {}, Counter(), {}
    with torch.inference_mode():
        for mid, slate in stock.items():
            strength = library.get(mid)
            if apex['observed'].get(mid) is not False or strength is None or not np.isfinite(strength) or strength >= .9:
                counts['protected'] += 1
                continue
            groups = defaultdict(list)
            size = min(5, len(slate))
            for i in range(1, size):
                composition = formula(slate[i])
                if composition:
                    groups[composition].append(i)
            groups = [slots for slots in groups.values() if len(slots) >= 2]
            if not groups:
                counts['no_same_formula_pair'] += 1
                continue
            rows = sorted(scans[mid], key=lambda row: (-len(row['ms2_mzs']), row['spectrum_id']))[:4]
            bins, donors = defaultdict(list), []
            for row in rows:
                mz, it = scan_peaks(row)
                precursor = row['precursor_mz']
                bins['real'].append(spectrum_vector(mz, it))
                bins['precursor'].append(spectrum_vector([precursor], [1.]))
                bins['zero'].append(spectrum_vector([], []))
                bins['kaggle_scale_real'].append(spectrum_vector(mz, it, scale=1.))
                bins['kaggle_scale_precursor'].append(spectrum_vector([precursor], [1.], scale=1.))
                fragment = abs(mz - precursor) > precursor * 1e-5
                for view, shift in (('shift_minus', -1.1), ('shift_plus', 1.1)):
                    shifted = spectrum_vector(mz + fragment * shift, it)
                    counts[view + '_changed'] += not np.array_equal(shifted, bins['real'][-1])
                    bins[view].append(shifted)
                donor = matched_donor(mid, row, scans)
                if donor:
                    other, wrong_row = donor
                    dm, di = scan_peaks(wrong_row, len(mz))
                    n = len(dm)
                    if n > 0:
                        bins['wrong'].append(spectrum_vector(dm, di))
                        bins['wrong_real'].append(spectrum_vector(mz[:n], it[:n]))
                        donors.append(other)
            bins['real_cosine'] = bins['real']
            bins['precursor_cosine'] = bins['precursor']
            for smiles in slate[1:size]:
                if smiles not in molecules:
                    molecules[smiles] = encode_molecule(smiles, weights['mol_enc'])
            prepared = [molecules[smiles] for smiles in slate[1:size]]
            if any(features is None or not torch.isfinite(features).all() for features in prepared):
                counts['candidate_encoding_failure'] += 1
                continue
            candidates = torch.stack(prepared)
            orders = {arm: reassign(groups, jestr_scores(candidates, bins[arm], weights, arm.endswith('cosine')), size)
                      for arm in VIEWS if bins[arm]}
            cases[mid] = dict(orders=orders, donors=donors)
            counts['scoreable'] += 1
            counts['scans_used'] += len(rows)
            counts['strict_wrong_cases'] += bool(donors)
            for arm, order in orders.items():
                counts[arm + '_actions'] += order != list(range(size))
    positions = emit(out / POSITIONS, cases)
    report = dict(status='sealed', policy=POLICY, positions_sha256=positions, stock_sha256=STOCK_PIN,
                  labels_mounted=False, competition_submission=False, cases=len(stock), counts=dict(counts),
                  weights_sha256=digests, author_commit=AUTHOR_COMMIT, rdkit=rdBase.rdkitVersion,
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  elapsed_seconds=round(monotonic() - started, 3))
    emit(out / BLIND_SEAL, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def exposure_row(literal):
    mol = Chem.MolFromSmiles(literal)
    if mol is None:
        return None
    formula = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != 'H').items()))
    Chem.RemoveStereochemistry(mol)
    canonical = TAUT.Canonicalize(mol)
    key = Chem.MolToInchiKey(canonical)[:14]
    if len(key) != 14:
        return None
    raw = generic_mol(MurckoScaffold.GetScaffoldForMol(mol))
    core = generic_mol(MurckoScaffold.GetScaffoldForMol(canonical))
    return (key, formula), raw, core


def author_exposure():
    from multiprocessing import get_context
    import os
    import pickle

    class PrimitiveUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            raise pickle.UnpicklingError(f'Unexpected global {module}.{name} in the sealed roster')

    raw = zlib.decompress(base64.b64decode(AUTHOR_SPLIT))
    if git_blob(raw) != SPLIT_BLOB:
        raise ValueError('Author split changed')
    split = PrimitiveUnpickler(BytesIO(raw)).load()
    if not isinstance(split, dict) or set(split) != {'train', 'valid', 'test'}:
        raise ValueError('Unexpected author split keys')
    if any(not isinstance(rows, list) or not all(isinstance(x, str) for x in rows) for rows in split.values()):
        raise ValueError('Author split is not a fold-to-SMILES list')
    literals = sorted(set(split['train']) | set(split['valid']))
    stride = max(1, len(literals) // 128)
    checked_count = 0
    for literal in literals[::stride][:128]:
        profile = describe(literal)
        actual = exposure_row(literal)
        if profile is None:
            if actual is not None:
                raise ValueError('Shared canonicalization changed an excluded training structure')
        else:
            mol = Chem.MolFromSmiles(literal)
            Chem.RemoveStereochemistry(mol)
            raw_core = generic_mol(MurckoScaffold.GetScaffoldForMol(mol))
            if actual != (identify(literal), raw_core, profile[3]):
                raise ValueError('Shared canonicalization differs from the frozen identity/scaffold rule')
        checked_count += 1
    seen, scaffolds, invalid = set(), set(), 0
    workers = min(4, len(os.sched_getaffinity(0)))
    with get_context('fork').Pool(workers) as pool:
        for i, result in enumerate(pool.imap_unordered(exposure_row, literals, chunksize=32), 1):
            if result is None:
                invalid += 1
            else:
                identity, raw_core, canonical_core = result
                seen.add(identity)
                scaffolds.update(core for core in (raw_core, canonical_core) if core)
            if i % 4000 == 0:
                print(f'Normalized {i} of {len(literals)} official JESTR training structures', flush=True)
    return seen, scaffolds, dict(fold_rows={fold: len(rows) for fold, rows in split.items()},
                                 unparseable_training_literals=invalid, author_split_sha256=sha256(raw).hexdigest(),
                                 author_commit=AUTHOR_COMMIT, normalization_parity_cases=checked_count,
                                 evaluated_literals=len(literals), workers=workers,
                                 scope='Author-bundled positive and validation SMILES roster')


def grade():
    path = file_for(inputs, BLIND_REF, BLIND_SEAL)
    seal = json.loads(read_bytes_checked(path, BLIND_PIN))
    if seal['policy'] != POLICY or seal['labels_mounted'] or seal['stock_sha256'] != STOCK_PIN:
        raise ValueError('Sealed predictions do not match the protocol')
    positions = json.loads(read_bytes_checked(path.with_name(POSITIONS), seal['positions_sha256']))
    stock, _, _ = frozen_stock()
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if truth_pin != TRUTH_SHA or truth.keys() != stock.keys() or not positions.keys() <= stock.keys():
        raise ValueError('The independent label binding changed')
    identities, scaffolds, training = author_exposure()
    strict = {mid for mid, label in truth.items() if label['identity'] not in identities and label['scaffold']
              and label['scaffold'] not in scaffolds}
    identity_held = {mid for mid, label in truth.items() if label['identity'] not in identities}
    rows, wrong_rows = {}, {}
    for mid, slate in stock.items():
        identities_at_rank = [identify(smiles) for smiles in slate]
        target = truth[mid]['identity']
        rank = next((i for i, value in enumerate(identities_at_rank, 1) if value == target), 0)
        item = dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, stock=rank)
        case = positions.get(mid, {})
        used = case.get('orders', {})
        for arm in VIEWS:
            order = used.get(arm, list(range(min(5, len(slate)))))
            if (sorted(order) != list(range(min(5, len(slate)))) or order[0] != 0
                    or any(i != j and formula(slate[i]) != formula(slate[j]) for i, j in enumerate(order))):
                raise ValueError('Blind results changed a protected position, formula or candidate')
            item[arm] = order.index(rank - 1) + 1 if 0 < rank <= len(order) else rank
        rows[mid] = item
        if case.get('donors') and all(truth[other]['identity'] != target for other in case['donors']):
            wrong_rows[mid] = item
    comparisons = tuple((arm, 'stock') for arm in VIEWS if not arm.startswith('wrong')) + (
        ('real','precursor'), ('real','zero'), ('real','shift_minus'), ('real','shift_plus'),
        ('real_cosine','precursor_cosine'), ('kaggle_scale_real','kaggle_scale_precursor'))
    result = {}
    for name, members in (('all', set(stock)), ('identity_held', identity_held), ('strict_scaffold_held', strict)):
        chosen = [rows[mid] for mid in sorted(members)]
        paired = [wrong_rows[mid] for mid in sorted(members.intersection(wrong_rows))]
        comparisons_this_group = {arm + '_vs_' + base: aggregate(chosen, arm, base)
                                  for arm, base in comparisons} if chosen else {}
        if paired:
            comparisons_this_group['strict_wrong_pair'] = aggregate(paired, 'wrong_real', 'wrong')
        result[name] = dict(cases=len(chosen), model_scoreable=len(members & positions.keys()),
                            stock_truth_in_tail=sum(2 <= row['stock'] <= 5 for row in chosen),
                            strict_wrong_pairs=len(paired), comparisons=comparisons_this_group)
    report = dict(status='scored', policy=POLICY, blind_ref=BLIND_REF, blind_sha256=BLIND_PIN,
                  truth_binding=binding, truth_sha256=truth_pin, training=training, results=result,
                  individual_rows_exported=False, competition_submission=False,
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    emit(out / GRADE, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def aggregate(rows, arm, base):
    result = summary(rows, arm, base)
    for counts in result['cutoffs'].values():
        for key in ('gained', 'lost'):
            counts[key] = len(counts[key])
    result['rank_gains'] = sum(row[arm] != row[base] and row[arm] and (row[arm] < row[base] or not row[base]) for row in rows)
    result['rank_losses'] = sum(row[arm] != row[base] and row[base] and (row[base] < row[arm] or not row[arm]) for row in rows)
    return result


def build(stage, out, blind_receipt=None, author_split=None, version=1):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    config = held.frozen_config()
    bridge, _ = qualified_bridge()
    if bridge['aggregate_sha256'] != config['bridge_pin']:
        raise ValueError('E180121 anonymous bridge changed')
    config['bridge'] = bridge['ref']
    declarations = {name: globals()[name] for name in ('WEIGHT_REF', 'WEIGHTS', 'AUTHOR_COMMIT', 'SPLIT_BLOB',
                                                       'POSITIONS', 'BLIND_SEAL', 'GRADE', 'POLICY', 'VIEWS')}
    declarations.update(CONFIG=config, STOCK_PIN=diagnostic.STOCK_PIN, NATIVE_FILES=held.NATIVE_FILES)
    code = [
        'import base64,csv,json,re,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import sha1,sha256\nfrom pathlib import Path\n'
        'from io import BytesIO,StringIO\nimport numpy as np\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
        functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
        'read_bytes_checked = checked',
        functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest', 'emit')),
        *map(getsource, (held.archive_manifest, held.split.e180_head.formula, diagnostic.frozen_stock, git_blob)),
        *truth_proof.proof_runtime(common, 'public'),
    ]
    mounts = [config['archive'], config['bridge']]
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        code += ['import torch\nfrom torch.nn import functional as F',
                 *map(getsource, (load_weights, encode_molecule, project, spectrum_vector, jestr_scores,
                                  scan_peaks, matched_donor, reassign, blind))]
        slug, outputs, entry = SLUG, [BLIND_SEAL, POSITIONS], 'blind()'
        datasets.append(WEIGHT_REF)
    else:
        receipt = json.loads(blind_receipt.read_bytes())
        if receipt['status'] != 'VERIFIED_BLIND' or receipt['result']['policy'] != POLICY:
            raise ValueError('Complete exact blind run before grading')
        raw_split = author_split.read_bytes()
        if git_blob(raw_split) != SPLIT_BLOB:
            raise ValueError('Expected exact official published JESTR split pickle')
        truth = public_grade.verified_truth()
        declarations.update(TRUTH=truth, TRUTH_SHA=public_grade.TRUTH_SHA, BLIND_REF=receipt['ref'],
                            BLIND_PIN=receipt['aggregate_sha256'],
                            AUTHOR_SPLIT=base64.b64encode(zlib.compress(raw_split, 9)).decode())
        code += [functions(HERE / 'npx_head_protection.py', ('summary',)),
                 *map(getsource, (exposure_row, author_exposure, grade, aggregate)), 'identify = identity_function()']
        mounts.append(receipt['ref'])
        datasets.append(truth['compact_ref'])
        slug, outputs, entry = SLUG + '-score', [GRADE], 'grade()'
    code += ['\n'.join(f'{k} = {v!r}' for k, v in declarations.items()), entry]
    runtime = '\n\n'.join(code) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(device='CPU', outputs=outputs,
                                                               labels_mounted=stage == 'grade'), version=version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-receipt', type=Path)
    parser.add_argument('--author-split', type=Path)
    parser.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
