"""Score fixed same-formula, same-scaffold MassSpecGym candidates with MADGEN."""

from collections import Counter, defaultdict
from hashlib import md5, sha256
import json
from importlib.util import find_spec
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
if find_spec('rdkit') is None:
    subprocess.run((sys.executable, '-m', 'pip', '-q', 'install', 'rdkit==2026.3.3'), check=True)
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
import torch
from torch import nn
from torch.nn import functional as F


COMMIT = '0099dcbd34cb177b493b177537bf41f6e3f3b41c'
RECORD = '17115068'
ARTIFACTS = {'msgym.ckpt': '734a3bbf0ce452d8b0ffc1eda7132215',
             'msgym.pkl': '22f1ef6b01dbec3735781b46810130c0'}
ATOMS = ('N', 'P', 'B', 'I', 'As', 'Se', 'Cl', 'C', 'F', 'S', 'Br', 'O', 'Si')
BONDS = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
MAX_PAIRS = 64
MIN_PEAKS = 5
FORMATS = {'[M+H]+', '[M+Na]+'}


def command(*args):
    subprocess.run(args, check=True)


def download(scratch):
    for name, expected in ARTIFACTS.items():
        path = scratch / name
        command('curl', '-fLsS', '--retry', '3', '--max-time', '270',
                f'https://zenodo.org/api/records/{RECORD}/files/{name}/content', '-o', str(path))
        with path.open('rb') as stream:
            actual = md5()
            for chunk in iter(lambda: stream.read(2**20), b''):
                actual.update(chunk)
        if actual.hexdigest() != expected:
            raise ValueError(f'Author checksum differs for {name}: {actual.hexdigest()}')


def fit_free_load(scratch):
    if find_spec('torch_geometric') is None:
        command(sys.executable, '-m', 'pip', '-q', 'install', 'torch-geometric==2.6.1')
    source = scratch / 'source'
    command('git', 'clone', '-q', 'https://github.com/HassounLab/MADGEN.git', str(source))
    command('git', '-C', str(source), 'checkout', '-q', COMMIT)
    sys.path.insert(0, str(source))
    from src.features.extra_features import ExtraFeatures
    from src.models.transformer_model import GraphTransformer

    # Only the published author archive with its verified checksum reaches the loader.
    checkpoint = torch.load(scratch / 'msgym.ckpt', map_location='cpu', weights_only=False)
    weights = {key[6:]: value for key, value in checkpoint['state_dict'].items() if key.startswith('model.')}
    input_dims = {key: weights[f'mlp_in_{key}.0.weight'].shape[1] for key in ('X', 'E', 'y', 's')}
    output_dims = {key: weights[f'mlp_out_{key}.2.weight'].shape[0] for key in ('X', 'E', 'y')}
    if (output_dims['X'], output_dims['E']) != (len(ATOMS), len(BONDS)):
        raise ValueError(f'Unexpected author atom or edge vocabulary: {output_dims}')
    model = GraphTransformer(n_layers=5, input_dims=input_dims, output_dims=output_dims,
                             hidden_mlp_dims=dict(X=256, E=128, y=128, s=256),
                             hidden_dims=dict(dx=64, de=64, dy=64, ds=64, n_head=8,
                                              dim_ffX=256, dim_ffE=128, dim_ffy=128),
                             act_fn_in=nn.ReLU(), act_fn_out=nn.ReLU(), condition=True)
    model.load_state_dict(weights, strict=True)
    extra = ExtraFeatures('all', SimpleNamespace(max_n_nodes=71))
    return model.eval(), extra, dict(epoch=checkpoint.get('epoch'), tensors=len(weights),
                                    input_dims=input_dims, output_dims=output_dims)


def scaffold_key(molecule):
    core = MurckoScaffold.GetScaffoldForMol(molecule)
    return Chem.MolToSmiles(core)


def generic_key(molecule, scaffold):
    if not scaffold:
        return ''
    core = MurckoScaffold.GetScaffoldForMol(molecule)
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))


def molecular_index(rows):
    cache, split_topology, split_literal = {}, defaultdict(set), defaultdict(set)
    tautomer = rdMolStandardize.TautomerEnumerator()
    for fold, literal in zip(rows['source'], rows['smiles'], strict=True):
        split_literal[fold].add(literal)
    for fold, literals in split_literal.items():
        for literal in sorted(literals):
            if literal not in cache:
                mol = Chem.MolFromSmiles(literal)
                if mol is None or len(Chem.GetMolFrags(mol)) != 1:
                    cache[literal] = None
                    continue
                Chem.RemoveStereochemistry(mol)
                identity = Chem.MolToInchiKey(tautomer.Canonicalize(mol))[:14]
                scaffold = scaffold_key(mol)
                generic = generic_key(mol, scaffold)
                formula = rdMolDescriptors.CalcMolFormula(mol)
                cache[literal] = (identity, formula, scaffold, generic)
            profile = cache[literal]
            if profile is not None:
                split_topology[fold].add(profile)
        print('Normalized fold', fold, len(literals), len(split_topology[fold]), flush=True)
    return cache, split_topology, {fold: len(literals) for fold, literals in split_literal.items()}


def shared_graph(literal, scaffold):
    molecule = Chem.MolFromSmiles(literal)
    Chem.RemoveStereochemistry(molecule)
    core = Chem.MolFromSmiles(scaffold)
    matched = molecule.GetSubstructMatch(core)
    if len(matched) != core.GetNumAtoms():
        return None
    excess = sorted(set(range(molecule.GetNumAtoms())) - set(matched),
                    key=lambda index: (molecule.GetAtomWithIdx(index).GetSymbol(), index))
    molecule = Chem.RenumberAtoms(molecule, matched + tuple(excess))
    core_symbols = tuple(atom.GetSymbol() for atom in core.GetAtoms())
    symbols = tuple(atom.GetSymbol() for atom in molecule.GetAtoms())
    if symbols[:len(core_symbols)] != core_symbols or set(symbols) - set(ATOMS):
        return None
    x = F.one_hot(torch.tensor([ATOMS.index(symbol) for symbol in symbols]), len(ATOMS)).float()
    n = len(symbols)
    matrices = []
    for graph in (core, molecule):
        Chem.Kekulize(graph, clearAromaticFlags=True)
        ed = torch.zeros(n, n, dtype=torch.long)
        for bond in graph.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            ed[i, j] = ed[j, i] = BONDS.index(bond.GetBondType())
        matrices.append(ed)
    base, target = matrices
    if not torch.equal(base[base != 0], target[base != 0]):
        return None
    return x, base, target


def build_pairs(rows, profiles, exposure):
    groups = defaultdict(list)
    fields = ('source', 'smiles', 'adduct', 'instrument_type', 'identifier', 'ms')
    covered = {profile[0] for profile in exposure}
    generic_seen = {profile[3] for profile in exposure if profile[3]}
    for fold, literal, adduct, device, identifier, peaks in zip(*(rows[key] for key in fields), strict=True):
        if fold != 'test' or adduct not in FORMATS or profiles[literal] is None:
            continue
        identity, formula, scaffold, generic = profiles[literal]
        if identity in covered or not scaffold:
            continue
        peaks = np.asarray(peaks[:50], dtype=np.float32)
        if len(peaks) >= MIN_PEAKS and peaks.shape[1:] == (2,) and np.isfinite(peaks).all():
            groups[(formula, scaffold, adduct, str(device))].append((identity, literal, str(identifier), peaks, generic))
    options = []
    for key, scans in sorted(groups.items()):
        by_identity = defaultdict(list)
        for row in sorted(scans, key=lambda scan: (scan[0], scan[2])):
            by_identity[row[0]].append(row)
        identities = sorted(by_identity)
        for i, left in enumerate(identities):
            for right in identities[i+1:]:
                matches = [(abs(len(x[3]) - len(y[3])), -min(len(x[3]), len(y[3])), x[2], y[2], x, y)
                           for x in by_identity[left] for y in by_identity[right] if not np.array_equal(x[3], y[3])]
                if matches:
                    match = min(matches, key=lambda item: item[:4])
                    options.append((match[:4], key, match[-2], match[-1]))
    used, pairs = set(), []
    for _, (_, scaffold, _, _), left, right in sorted(options, key=lambda row: (row[0][:2], row[1])):
        if {left[0], right[0]} & used:
            continue
        graph = [shared_graph(row[1], scaffold) for row in (left, right)]
        if any(row is None for row in graph):
            continue
        if not all(torch.equal(a, b) for a, b in zip(graph[0][:2], graph[1][:2], strict=True)):
            continue
        if torch.equal(graph[0][2], graph[1][2]):
            continue
        pairs.append((graph[0][0], graph[0][1], torch.stack([g[2] for g in graph]),
                      left[3], right[3], left[4] not in generic_seen))
        used.update((left[0], right[0]))
        if len(pairs) == MAX_PAIRS:
            break
    return pairs, len(groups), len(options)


@torch.inference_mode()
def score_pair(model, extra, graph):
    x, base, targets, a, b, _ = graph
    common_peaks = min(len(a), len(b))
    spectra = np.full((3, 50, 2), -1000, dtype=np.float32)
    spectra[0, :common_peaks] = a[:common_peaks]
    spectra[1, :common_peaks] = b[:common_peaks]
    spectra[2, :common_peaks] = 0
    peak_mask = torch.from_numpy(spectra != -1000)
    # Mirror the official CFG comparison: zero values with the same token mask.
    spectra[2] = 0
    count = x.size(0)
    node_mask = torch.ones(3, count, dtype=torch.bool)
    x = x[None].expand(3, -1, -1)
    e = F.one_hot(base, len(BONDS)).float()
    e[torch.arange(count), torch.arange(count)] = 0
    e = e[None].expand(3, -1, -1, -1)
    feature = extra(dict(X_t=x, E_t=e, node_mask=node_mask))
    logits = model(torch.cat((x, feature.X, x), dim=-1), torch.cat((e, feature.E, e), dim=-1),
                  torch.cat((feature.y, torch.zeros(3, 1)), dim=-1), node_mask,
                  torch.from_numpy(spectra.reshape((3, 100))), peak_mask).E
    edge_mask = torch.triu((base == 0) & (targets[0] != targets[1]), diagonal=1)
    if not edge_mask.any():
        raise ValueError('Accepted a pair with no varying modifiable bonds')
    log_prob = logits[:, edge_mask].log_softmax(dim=-1)
    scores = [log_prob.gather(-1, target[edge_mask][None, :, None].expand(3, -1, -1)).squeeze(-1).mean(dim=-1)
              for target in targets]
    margin = (scores[0] - scores[1]).tolist()
    if not np.isfinite(margin).all():
        raise ValueError('Nonfinite author model scores')
    return margin


def main():
    started = monotonic()
    torch.set_num_threads(4)
    RDLogger.DisableLog('rdApp.*')
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        download(scratch)
        model, extra, architecture = fit_free_load(scratch)
        print('Verified checkpoint', architecture, flush=True)
        with (scratch / 'msgym.pkl').open('rb') as stream:
            rows = pickle.load(stream)
        profiles, split, counts = molecular_index(rows)
        exposure = split['train'] | split['val']
        if not exposure or not split['test']:
            raise ValueError('Author split is missing')
        pairs, groups, options = build_pairs(rows, profiles, exposure)
        arms = defaultdict(Counter)
        margins = defaultdict(list)
        for graph in pairs:
            a, b, null = score_pair(model, extra, graph)
            for cohort in (('identity_held', 'scaffold_held') if graph[-1] else ('identity_held',)):
                arms[cohort].update(pairs=1, measured_hits=int(a > 0) + int(b < 0),
                                    wrong_hits=int(b > 0) + int(a < 0),
                                    corrected_measured_hits=int(a > null) + int(b < null),
                                    corrected_wrong_hits=int(b > null) + int(a < null),
                                    correct_reciprocal=int(a > 0 and b < 0),
                                    corrected_reciprocal=int(a > null and b < null),
                                    pair_direction_wins=int(a > b), pair_direction_ties=int(a == b))
                margins[cohort].append(a - b)
    result = dict(status='scored', author_commit=COMMIT, zenodo_record=RECORD, author_md5=ARTIFACTS,
                  architecture=architecture, split_literals=counts, matched_groups=groups,
                  eligible_pair_options=options, cohorts=arms,
                  mean_reciprocal_margin={key: float(np.mean(value)) for key, value in margins.items()},
                  matched_on=['same formula', 'same scaffold', 'adduct', 'instrument', 'equal peak count'],
                  collision_energy_in_archive='energy' in rows,
                  scope='Author public test set. Rank changes in the competition are unmeasured.',
                  competition_submission=False, runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  elapsed_seconds=round(monotonic() - started, 2))
    output = json.dumps(result, indent=2, allow_nan=False)
    Path('/kaggle/working/madgen_shared_scaffold.json').write_text(output + '\n')
    print(output, flush=True)


if __name__ == '__main__':
    main()
