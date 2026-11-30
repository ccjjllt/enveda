"""Replay the exact completed Step B v2 model on the frozen E180121 study."""

import argparse
import json
from pathlib import Path

from timstof_np_e180121 import build as build_experiment


SLUG = 'enveda-075-timstof-np-v2-e180121'
ASSET = 'hukumjailer/casmi26-step-b-v2-multifp-timstof-dual-encoder/1'
STEM = 'timstof_np_v2_e180121'
ASSET_PINS = {
    'final_model.pt': '28fe9c1d2da5c61502ccdfe50a8474fc3e2b76b6cf293b78a582fb62a46b9b10',
    'config_used.json': '73b06d5f80b3687bc99228538876ec53f1db6023b40c5df9d3375fbbcea37a83',
    'model.py': 'b570f46e8054fe55be035b96f6968245f0dc0eaae4e0c68430b52a69ae22e23f',
    'features.py': '33bcae019fc44f84d9c3057d144735a95c688ecad70951b50b977a0264aa8710',
    'training_result.json': 'f2dd8e3720a4bd23f56916b7da13a278e2f0db92c439d90c8240ef1b809d309f',
}
VIEWS = ('cosine', 'combined')
POLICY = (
    'Freeze the exact E180121 C41 slate, measured acquisitions, donor controls, and ranking rules shared with v1. '
    'Run Step B v2 SWA with training-cache spectrum precision and four concatenated fingerprint families. '
    'Compare cosine and the published temperature-scaled cosine plus raw fingerprint logits over the same scores. '
    'Aggregate per-scan scores by max and mean. Wrong controls swap only peak lists within matched adduct/energy '
    'multisets and 10 Da maximum precursor gaps. Report 10 ppm and distinct scaffold subsets separately. '
    'Protected orders preserve rank 1 and slots outside ranks 2–5 sharing the first C34 formula. '
    'No fitting, candidate expansion, or competition submission.'
)
EXPOSURE = (
    'The exact Step B v2 notebook logged the fixed official train SHA, feature preparation, training, and SWA export. '
    'The public NP knowledge compilation supplies an NP indicator for sampling the official train identities. '
    'The fit-roster audit uses all nonfold-zero official keys outside the panel, a superset of valid fit molecules. '
    'The C41 candidates were originally selected using the measured query. The author fold score used a candidate '
    'pool formed with the known target mass and formula and is a distinct experiment.'
)


def load_scorer(device):
    import importlib.util

    import torch

    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('This package requested a CUDA runtime')
    torch.set_num_threads(4)
    root = mounted(ASSET.split('/')[1], 'final_model.pt').parent
    for name, expected in ASSET_PINS.items():
        if digest(root / name) != expected:
            raise ValueError(f'Changed Step B v2 public asset {name}')
    cfg = json.loads((root / 'config_used.json').read_bytes())
    authored = json.loads((root / 'training_result.json').read_bytes())
    if (authored['final_winner'] != 'swa' or cfg != authored['cfg']
            or cfg['fp_dims'] != [2048, 1024, 1024, 167] or cfg['peak_channels'] != 6):
        raise ValueError('Unexpected Step B v2 public training or feature receipt')
    modules = {}
    for name in ('model', 'features'):
        spec = importlib.util.spec_from_file_location(f'timstof_v2_author_{name}', root / f'{name}.py')
        modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modules[name])
    model = modules['model'].SpectrumCandidateModelV2(cfg)
    checkpoint = torch.load(root / 'final_model.pt', map_location='cpu', weights_only=True)
    if (checkpoint['cfg'] != cfg or checkpoint['swa_count'] < 2
            or len(checkpoint['state_dict']) != 101 or root.joinpath('final_model.pt').stat().st_size != 71449419):
        raise ValueError('Unexpected Step B v2 SWA checkpoint schema')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if sum(p.numel() for p in model.parameters()) != authored['n_params']:
        raise ValueError('Step B v2 architecture and author parameter census differed')
    model.to(device).eval()
    return model, modules['features'], cfg, checkpoint


def spectrum_tensors(scans, features, max_peaks, device):
    import numpy as np
    import torch

    valid, columns = [], []
    for row in scans:
        prefix = features.spectrum_features(row['ms2_mzs'], row['ms2_normalized_intensities'],
                                            float(np.float32(row['precursor_mz'])), row['adduct'],
                                            row['ionization_mode'], row['collision_energy_ev'], max_peaks,
                                            float(row['instrument_type'] == 'timsTOF'))
        if prefix is not None:
            peak, length, meta, adduct = prefix
            valid.append(row['spectrum_id'])
            columns.append((peak.astype(np.float16).astype(np.float32), length, meta, adduct))
    return valid, tuple(torch.as_tensor(np.stack(c), device=device)
                        for c in zip(*columns, strict=True)) if columns else None


def predict(device):
    from time import monotonic

    import torch
    from rdkit import RDLogger, rdBase

    started = monotonic()
    if (rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABELS))
            or any(inputs.rglob('e180_fresh_d3_panel.parquet'))):
        raise ValueError('The blind model requires the metric runtime and anonymous spectra')
    RDLogger.DisableLog('rdApp.*')
    model, features, cfg, checkpoint = load_scorer(device)

    groups = read_scans()
    slate = first_formula_slots(groups)
    donors = matching_donors(groups)
    predictions = {}
    with torch.inference_mode():
        for q, case in slate.items():
            group = groups[q]
            scans = {'real': group}
            donor = donors.get(q)
            if donor:
                scans['wrong'] = [dict(row, ms2_mzs=wrong['ms2_mzs'],
                                       ms2_normalized_intensities=wrong['ms2_normalized_intensities'])
                                  for row, wrong in zip(group, groups[donor['id']], strict=True)]
            fingerprints, ok = features.multifp_batch(case['c41'])
            if fingerprints.shape != (BUDGET, cfg['fp_bits']) or not ok.all():
                raise ValueError('Published v2 could not fingerprint every fixed C41 candidate')
            fingerprints = torch.as_tensor(fingerprints, device=device)
            structures = model.encode_molecules(fingerprints)
            binary = (fingerprints > 0).to(fingerprints.dtype)
            scores, valid = {}, {}
            for source, spectra in scans.items():
                scan_ids, batch = spectrum_tensors(spectra, features, cfg['max_peaks'], device)
                if batch is None:
                    raise ValueError('Published v2 could not encode any scan for a fixed query')
                embeddings, logits = model.encode_spectra(*batch)
                cosine = embeddings @ structures.T
                combined = cosine / cfg['temperature'] + cfg['fp_score_weight'] * (logits @ binary.T) / cfg['fp_bits']
                for view, matrix in zip(VIEWS, (cosine, combined), strict=True):
                    valid[f'{view}_{source}'] = scan_ids
                    scores[f'{view}_{source}_max'] = matrix.amax(dim=0).cpu().tolist()
                    scores[f'{view}_{source}_mean'] = matrix.mean(dim=0).cpu().tolist()
            predictions[q] = dict(donor=donor, valid=valid, scores=scores,
                                  orders=rank_orders(scores, case['positions']))
    payload = emit(out / f'{STEM}_predictions.json', predictions)
    seal = dict(status='sealed', policy=POLICY, pins=PINS, cases=CASES, scans=SCANS, paired=len(donors),
                device=device, torch=torch.__version__, rdkit=rdBase.rdkitVersion, no_labels=True,
                competition_submission=False, predictions_sha256=payload, seconds=monotonic() - started,
                checkpoint_contract=dict(tensor_count=len(checkpoint['state_dict']), swa_count=checkpoint['swa_count'],
                                         parameters=authored['n_params']))
    emit(out / f'{STEM}_seal.json', seal)
    print(json.dumps(seal), flush=True)


def build(out, **options):
    names = ('ASSET', 'ASSET_PINS', 'STEM', 'VIEWS', 'POLICY', 'EXPOSURE')
    variant = dict(slug=SLUG, notebook_asset=True, constants={name: globals()[name] for name in names},
                   predict_functions=(load_scorer, spectrum_tensors, predict))
    return build_experiment(out, variant=variant, **options)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--capsule', type=Path)
    parser.add_argument('--prediction')
    parser.add_argument('--seal')
    parser.add_argument('--snapshot', type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
