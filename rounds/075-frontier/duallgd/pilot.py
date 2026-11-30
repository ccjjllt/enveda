"""Prepare a target-free WHUF payload and sample the pinned DualLGD model."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace


REVISION = '6caa282d743fd593b651ea8564388c49b656e886'
SPECTRA_SHA = 'e35f07323544e2432fb9ca3af69ff060d3b820a862f813d881a8c3196818bf30'
FORMULAS_SHA = '3ade2eff7093135fbf003714c9aa3080f5fa6659835819d3f8bc5f84bc17b1b6'
CURATION_SHA = 'f86bc68fe952b74057c05709b3f0129c2d78740242d163c2cea8d503c94a8066'
SCAN_FIELDS = {'query_id', 'scan_id', 'precursor_mz', 'ion_type', 'instrument', 'peaks'}
DRAWS = 8
TRANSITIONS = 10
PROJECTION_SEED = 112901


def digest(path):
    result = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def read_json(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f'Frozen input digest differs for {path.name}')
    return json.loads(content)


def counts(formula):
    matches = re.findall(r'([A-Z][a-z]?)([1-9][0-9]*)?', formula)
    if not matches or ''.join(atom + count for atom, count in matches) != formula:
        raise ValueError('Expected an uncharged elemental formula')
    result = {atom: int(count or 1) for atom, count in matches}
    if len(result) != len(matches):
        raise ValueError('A formula must have only one count per element')
    return result


def write_json(path, record):
    raw = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def prepare(artifacts, out):
    blind = artifacts / 'whuf-four/blind'
    scans = read_json(blind / 'anonymous_spectra.json', SPECTRA_SHA)
    order = read_json(blind / 'curation_seal.json', CURATION_SHA)['selection']
    formulas = read_json(artifacts / 'formula-catalog-prior/catalog_formula_predictions.json', FORMULAS_SHA)['whuf']
    scans = {row['query_id']: row for row in scans}
    if scans.keys() != formulas.keys() or set(scans) != {row['query_id'] for row in order} or len(scans) != 4:
        raise ValueError('The four-case WHUF blind roster changed')
    selected = []
    for entry in sorted(order, key=lambda row: row['selection_sha256'])[:2]:
        query = entry['query_id']
        scan = scans[query]
        formula = formulas[query]['catalog'][0]
        counts(formula)
        selected.append({'scan': {key: scan[key] for key in sorted(SCAN_FIELDS)}, 'predicted_formula': formula})
    payload = {'source': 'WHUF MSV000096272 CC0, sealed curation order, catalog rank 1', 'cases': selected}
    print('blind_input_sha256', write_json(out, payload), flush=True)


def load_model(checkpoint, checkpoint_sha, device):
    import torch
    from omegaconf import DictConfig, ListConfig, OmegaConf
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode, BooleanNode, FloatNode, IntegerNode, StringNode
    from typing import Any

    from src.analysis.visualization import MolecularVisualization
    from src.datasets.spec2mol_dataset import Spec2MolDatasetInfos
    from src.diffusion.distributions import DistributionNodes
    from src.diffusion.extra_features import DummyExtraFeatures, EigenFeatures, ExtraFeatures, KNodeCycles, NodeCycleFeatures
    from src.diffusion.extra_features_molecular import ChargeFeature, ExtraMolecularFeatures, ValencyFeature, WeightFeature
    from src.diffusion_model_spec2mol import Spec2MolDenoisingDiffusion

    if digest(checkpoint) != checkpoint_sha:
        raise ValueError('Published member digest changed')
    allowed = [Any, DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, BooleanNode, FloatNode,
               IntegerNode, StringNode, Spec2MolDatasetInfos, DistributionNodes, torch.distributions.Categorical,
               MolecularVisualization, DummyExtraFeatures, EigenFeatures, ExtraFeatures, KNodeCycles, NodeCycleFeatures,
               ChargeFeature, ExtraMolecularFeatures, ValencyFeature, WeightFeature]
    names = {f'{item.__module__}.{item.__qualname__}' for item in allowed}
    unknown = set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)) - names
    if unknown:
        raise ValueError(f'Review additional checkpoint globals before loading: {sorted(unknown)}')
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)

    saved = payload['hyper_parameters']
    cfg = OmegaConf.create(OmegaConf.to_container(saved['cfg'], resolve=False))
    info = saved['dataset_infos']
    lineage = {key: cfg.general.get(key) for key in ('encoder', 'decoder')}
    lineage.update(dataset=cfg.dataset.name, augmentation=cfg.dataset.get('augment_data'), checkpoint_sha256=checkpoint_sha)
    if cfg.dataset.name != 'canopus' or cfg.dataset.spec_features != 'peakformula' or not cfg.model.duallgd.edge_diffusion_only:
        raise ValueError('The saved configuration differs from the planned CANOPUS DualLGD mode')
    cfg.general.encoder = None
    cfg.general.decoder = None
    cfg.general.inference_sampling_method = 'exact_long_range'
    cfg.general.inference_sampling_schedule = 'num_steps'
    cfg.general.inference_sampling_num_steps = TRANSITIONS
    cfg.general.wandb = 'disabled'
    extras = (DummyExtraFeatures() if cfg.model.extra_features is None else ExtraFeatures(cfg.model.extra_features, info))
    model = Spec2MolDenoisingDiffusion(cfg, info, None, MolecularVisualization(info.remove_h, info), extras,
                                       ExtraMolecularFeatures(info))
    model.load_state_dict(payload['state_dict'], strict=True)
    return model.eval().to(device), lineage


def condition(model, scan, formula, temporary, device):
    import numpy as np
    import torch
    from src.mist.data.data import Spectra
    from src.mist.data.featurizers import PeakFormula
    from src.mist.utils.spectra_utils import assign_subforms, process_spec_file

    if scan.keys() != SCAN_FIELDS or scan['ion_type'] != '[M+H]+':
        raise ValueError('Expected only the sealed anonymous protonated scan fields')
    peaks = np.asarray(scan['peaks'], dtype=np.float64)
    if peaks.ndim != 2 or peaks.shape[1] != 2 or not np.isfinite(peaks).all() or float(peaks[:, 1].max()) <= 0:
        raise ValueError('Invalid experimental peak array')
    peaks = process_spec_file({'parentmass': scan['precursor_mz']}, [(scan['scan_id'], peaks)])
    if peaks is None or not len(peaks):
        raise ValueError('No usable peaks after the author preprocessor')
    tree = assign_subforms(formula, peaks, scan['ion_type'], mass_diff_thresh=20)
    assigned = len(tree['output_tbl']['formula']) if tree['output_tbl'] else 0
    name = scan['scan_id']
    (temporary / f'{name}.json').write_text(json.dumps(tree))
    spectrum = Spectra(spectra_name=name, spectra_formula=formula, instrument=scan['instrument'])
    featurizer = PeakFormula(subform_folder=str(temporary), cls_type='ms1', inten_transform='float', magma_modulo=512)
    batch = featurizer.collate_fn([featurizer.featurize(spectrum, train_mode=False)])
    batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
    output, auxiliary = model.encoder(batch)
    if model.merge == 'mist_fp':
        encoded = auxiliary['int_preds'][-1]
    elif model.merge in ('merge-encoder_output-linear', 'merge-encoder_output-mlp'):
        encoded = model.merge_function(auxiliary['h0'])
    elif model.merge == 'downproject_4096':
        encoded = model.merge_function(output)
    else:
        raise ValueError('Saved merge leaves the author test path on real-structure fingerprints')
    if encoded.shape != (1, model.ydim_output) or not torch.isfinite(encoded).all():
        raise ValueError('Invalid spectrum-only conditioning tensor')
    return SimpleNamespace(y=encoded), len(peaks), assigned


def sample_case(model, case, device):
    import torch
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    scan, formula = case['scan'], case['predicted_formula']
    atoms = counts(formula)
    vocabulary = model.dataset_info.atom_decoder
    if not set(atoms) <= set(vocabulary):
        raise ValueError('Predicted formula uses an unsupported element')
    hill = [atom for atom in sorted(atoms, key=lambda item: (item != 'C', item)) if atom != 'H' for _ in range(atoms[atom])]
    if not 1 <= len(hill) <= model.dataset_info.max_n_nodes:
        raise ValueError('Predicted atom count is outside the saved training geometry')
    indices = sorted(range(len(hill)), key=lambda index: sha256(f'DualLGD-order-control-v1:{index}'.encode()).digest())
    arms = {'hill': hill, 'formula_hash_order': [hill[index] for index in indices]}
    seed = int.from_bytes(sha256(f'DualLGD-draw-v1:{scan["scan_id"]}'.encode()).digest()[:4], 'big')
    with TemporaryDirectory(prefix='duallgd-formula-') as temp:
        data, peaks, assigned = condition(model, scan, formula, Path(temp), device)
    result = {'scan_id': scan['scan_id'], 'formula': formula, 'peaks': peaks, 'assigned_fragments': assigned, 'arms': {}}
    for label, tokens in arms.items():
        start = monotonic()
        torch.manual_seed(seed)
        codes = torch.tensor([[vocabulary.index(atom) for atom in tokens]], device=device)
        grid = SimpleNamespace(X=torch.nn.functional.one_hot(codes, num_classes=model.Xdim_output).float())
        node_mask = torch.ones(codes.shape, dtype=torch.bool, device=device)
        generated, = model.sample_batch(data, num_samples=DRAWS, dense_data=grid, node_mask=node_mask)
        kept = Counter()
        rejected = Counter()
        for mol in generated:
            try:
                if mol is None:
                    raise ValueError('Empty graph')
                Chem.SanitizeMol(mol)
                if len(Chem.GetMolFrags(mol)) != 1:
                    rejected['disconnected'] += 1
                elif counts(CalcMolFormula(mol)) != atoms:
                    rejected['formula_mismatch'] += 1
                else:
                    kept[Chem.MolToSmiles(mol, isomericSmiles=False)] += 1
            except (RuntimeError, ValueError):
                rejected['invalid'] += 1
        result['arms'][label] = {'tokens': tokens, 'seed': seed, 'seconds': monotonic() - start,
                                 'draws': len(generated), 'rejected': dict(rejected), 'valid_smiles_counts': dict(kept)}
    return result


def run(repo, checkpoint, checkpoint_sha, lineage_path, payload, payload_sha, out, device):
    git = ['git', '-C', str(repo)]
    revision = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION or subprocess.check_output([*git, 'status', '--porcelain', '--untracked-files=no'], text=True):
        raise ValueError('Expected the unchanged pinned author repository')
    sys.path[:0] = [str(repo), str(repo / 'src')]
    import torch
    from src.models.duallgd_transformer import PerformerFeatureMap

    lineage = json.loads(lineage_path.read_bytes())
    if (lineage['record'] != '10.5281/zenodo.20281201' or lineage['no_nist_lineage_verified'] is not True
            or lineage['observed_config']['checkpoint_sha256'] != checkpoint_sha):
        raise ValueError('Resolve checkpoint training lineage before running the network')
    if device.type == 'cpu':
        torch.set_num_threads(4)
    model, observed = load_model(checkpoint, checkpoint_sha, device)
    if observed != lineage['observed_config']:
        raise ValueError('Provenance receipt does not describe the loaded checkpoint')
    cases = read_json(payload, payload_sha)['cases']
    started = monotonic()
    torch.manual_seed(PROJECTION_SEED)
    with torch.inference_mode():
        for module in model.decoder.modules():
            if isinstance(module, PerformerFeatureMap):
                if module.redraw_on_forward:
                    raise ValueError('Cannot share identical projection buffers between the two frozen arms')
                module._get_random_features(torch.empty(0, device=device, dtype=torch.float32))
        predictions = {case['scan']['query_id']: sample_case(model, case, device) for case in cases}
    write_json(out, {'source': revision, 'input_sha256': payload_sha, 'weights_sha256': checkpoint_sha,
                     'lineage_sha256': digest(lineage_path), 'step_plan': model.inference_sampling_plan.describe(),
                     'projection_seed': PROJECTION_SEED, 'device': str(device), 'seconds': monotonic() - started,
                     'predictions': predictions})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare_args = commands.add_parser('prepare')
    prepare_args.add_argument('--artifacts', type=Path, required=True)
    prepare_args.add_argument('--out', type=Path, required=True)
    run_args = commands.add_parser('run')
    for name in ('repo', 'checkpoint', 'lineage_path', 'payload', 'out'):
        run_args.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    for name in ('checkpoint-sha', 'payload-sha'):
        run_args.add_argument('--' + name, required=True)
    run_args.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = vars(parser.parse_args())
    mode = args.pop('command')
    if mode == 'prepare':
        prepare(**args)
    else:
        import torch

        args['device'] = torch.device(args['device'])
        run(**args)
