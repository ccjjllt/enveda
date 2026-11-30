"""CPU smoke with one public, blinded spectrum and its frozen first-ranked formula."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
import requests
import torch


OUTPUT = Path('/kaggle/working')
SCRATCH = Path('/kaggle/temp/msflow-whuf')
REPOS = {
    'MSFlow': ('https://github.com/ghaith-mq/MSFlow.git', '457eb641975fee31ec6982a25306fdfcfbefc8e9'),
    'DiffMS': ('https://github.com/coleygroup/DiffMS.git', '6d62bbe8a72469e55f923a34f20c1370ddc56fcc'),
}
FILES = {
    'encoder_canpous_cddd.pt': ('1z3CZKFPRKJ028FAt6P7n2oLPIaOh8dTz', 9_650_427,
                                '4defc0d292f2e000485b22f84484967b66e925b6d6f5458ff160e63dd29e6d95'),
    'MSFlow_cddds.ckpt': ('1EPnoE-GsNJRHhXGWmbE0lJLjpa7YqRyO', 666_677_795,
                          'd3d26afa946ae5d2155317dba0a6f28caa9428398b3c28669b77f51f0cd34bb4'),
}


def save_json(name, data):
    content = (json.dumps(data, indent=2, ensure_ascii=False) + '\n').encode()
    (OUTPUT / name).write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def download(name, file_id, expected_size, expected_sha256):
    destination = SCRATCH / name
    partial = destination.with_suffix('.tmp')
    locations = (
        'https://drive.usercontent.google.com/download',
        'https://drive.google.com/uc',
        'https://docs.google.com/uc',
    )
    errors = []
    for location in locations:
        try:
            with requests.get(location, params={'id': file_id, 'export': 'download', 'confirm': 't'},
                              timeout=(20, 120), stream=True) as response:
                response.raise_for_status()
                reported_size = int(response.headers.get('Content-Length') or 0)
                if 'text/html' in response.headers.get('Content-Type', '') or reported_size not in (0, expected_size):
                    raise ValueError('Unexpected download type or length')
                digest = hashlib.sha256()
                count = 0
                with partial.open('wb') as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if count == 0 and not chunk.startswith(b'PK\x03\x04'):
                            raise ValueError('Expected PyTorch zip checkpoint')
                        count += len(chunk)
                        if count > expected_size:
                            raise ValueError('Download exceeds upper byte bound')
                        handle.write(chunk)
                        digest.update(chunk)
                if count != expected_size:
                    raise ValueError(f'Unexpected byte count: {count}')
                if digest.hexdigest() != expected_sha256:
                    raise ValueError('Checkpoint SHA-256 differs from the anonymous v1 download')
            with zipfile.ZipFile(partial) as archive:
                members = archive.namelist()
                if not any(member.endswith('/data.pkl') for member in members):
                    raise ValueError('Archive lacks a PyTorch state index')
            partial.rename(destination)
            return {'file_id': file_id, 'download_endpoint': location, 'bytes': count,
                    'sha256': digest.hexdigest(), 'state_index': next(m for m in members if m.endswith('/data.pkl'))}
        except (requests.RequestException, ValueError, zipfile.BadZipFile) as exc:
            partial.unlink(missing_ok=True)
            errors.append(f'{location}: {type(exc).__name__}: {exc}')
            print(errors[-1], flush=True)
    raise RuntimeError(f'Failed to fetch {name}: {errors}')


def fetch_repo(name):
    url, revision = REPOS[name]
    path = SCRATCH / name
    subprocess.run(['git', 'init', '-q', str(path)], check=True)
    subprocess.run(['git', '-C', str(path), 'fetch', '--depth', '1', url, revision], check=True, timeout=120)
    subprocess.run(['git', '-C', str(path), 'checkout', '--detach', 'FETCH_HEAD'], check=True)
    return path


def install(*packages):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '-q', *packages],
                   check=True, timeout=240)


def encode(spectrum, formula, source):
    sys.path.insert(0, str(source / 'src'))
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula
    from mist.models.spectra_encoder import SpectraEncoderGrowing
    from mist.utils.spectra_utils import assign_subforms, max_inten_spec

    peaks = np.asarray(spectrum['peaks'], dtype=np.float64)
    peaks = peaks[(peaks[:, 0] < spectrum['precursor_mz']) & (peaks[:, 1] > 0)]
    peaks = max_inten_spec(peaks, max_num_inten=50)
    peaks[:, 1] /= peaks[:, 1].max()
    table = assign_subforms(formula, peaks, spectrum['ion_type'])
    num_assigned = len(table['output_tbl']['formula']) if table['output_tbl'] else 0
    subform_path = SCRATCH / 'subformulas'
    subform_path.mkdir(exist_ok=True)
    key = spectrum['query_id']
    (subform_path / f'{key}.json').write_text(json.dumps(table))
    spec = Spectra(spectra_name=key, spectra_formula=formula, instrument=spectrum['instrument'])
    featurizer = PeakFormula(str(subform_path), cls_type='ms1', inten_transform='float', magma_modulo=512)
    features = featurizer.collate_fn([featurizer.featurize(spec, train_mode=False)])
    model = SpectraEncoderGrowing(
        inten_transform='float', inten_prob=0.1, remove_prob=0.5, peak_attn_layers=2,
        num_heads=8, pairwise_featurization=True, embed_instrument=False, cls_type='ms1',
        set_pooling='cls', spec_features='peakformula', mol_features='fingerprint',
        form_embedder='pos-cos', output_size=512, hidden_size=256, spectra_dropout=0.0,
        top_layers=1, refine_layers=4, magma_modulo=512,
    )
    state = torch.load(SCRATCH / 'encoder_canpous_cddd.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state['model_state_dict'])
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.Sigmoid):
                setattr(module, name, torch.nn.Tanh())
    with torch.inference_mode():
        embedding, _ = model.eval()(features)
    if list(embedding.shape) != [1, 512] or not torch.isfinite(embedding).all():
        raise ValueError(f'Unexpected CDDD embedding: {list(embedding.shape)}')
    return embedding.squeeze(0), len(peaks), num_assigned


def decode(condition, source):
    sys.path.insert(0, str(source))
    os.chdir(source)
    from configs import ID2TOK, TOK2ID, PAD
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import PolynomialConvexScheduler
    from models.cfg_molbert import CondFlowMolBERT
    from utils.functions import canonicalize
    from utils.metrics import decode_tokens_to_smiles
    from utils.sample import cond_generate_mols

    allowed = [MixtureDiscreteProbPath, PolynomialConvexScheduler, torch.nn.CrossEntropyLoss, set]
    archive = SCRATCH / 'MSFlow_cddds.ckpt'
    with torch.serialization.safe_globals(allowed):
        print('DECODER_CHECKPOINT_GLOBALS', torch.serialization.get_unsafe_globals_in_checkpoint(archive), flush=True)
        state = torch.load(archive, map_location='cpu', weights_only=True, mmap=True)
    params = state['hyper_parameters']
    model = CondFlowMolBERT(params['vocab_size'], params['cond_dim'], params['time_dim'],
                            params['hidden_dim'], params['n_layers'], params['n_heads'], params['mlp'],
                            max_len=params['max_len'], dropout=params['dropout'])
    model.load_state_dict({name[6:]: value for name, value in state['state_dict'].items() if name.startswith('model.')})
    torch.manual_seed(85104)
    with torch.inference_mode():
        draws = cond_generate_mols(model.eval(), condition, guidance_scale=1.5, num_samples=8, steps=32,
                                   device='cpu', source_distribution='uniform', temperature=1.0)
    _, smiles = decode_tokens_to_smiles(draws, ID2TOK=ID2TOK, TOK2ID=TOK2ID, PAD=PAD)
    return list(dict.fromkeys(result for value in smiles if value and (result := canonicalize(value))))


def run(payload):
    started = time.monotonic()
    OUTPUT.mkdir(exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(85104)
    metadata = {'device': 'cpu', 'authors': REPOS, 'torch_version': torch.__version__,
                'input': payload['source'], 'query_id': payload['spectrum']['query_id'],
                'formula_rank': payload['formula_rank'], 'formula': payload['formula'], 'weights': {}}
    metadata['input_payload_sha256'] = save_json('blind_input.json', payload)
    try:
        for name, file_details in FILES.items():
            metadata['weights'][name] = download(name, *file_details)
            print(name, metadata['weights'][name], flush=True)
        metadata['phase'] = 'weights_verified'
        save_json('readiness.json', metadata)
        install('rdkit==2025.3.2', 'flow-matching==1.0.10', 'safe-mol==0.1.13', 'datamol==0.12.5',
                'transformers==4.51.3', 'tokenizers==0.21.1', 'huggingface-hub==0.31.4')
        from transformers import __version__ as transformers_version
        if transformers_version != '4.51.3':
            raise RuntimeError(f'Unexpected in-process Transformers version: {transformers_version}')
        metadata.update(transformers_version=transformers_version, numpy_version=np.__version__)
        diffms_source = fetch_repo('DiffMS')
        if importlib.util.find_spec('torch_geometric') is None:
            install('torch-geometric==2.6.1')
        embedding, peaks, assigned = encode(payload['spectrum'], payload['formula'], diffms_source)
        metadata.update(phase='encoder_completed', top_peaks=peaks, assigned_subformulas=assigned)
        metadata['embedding_sha256'] = save_json('embedding.json', {'query_id': metadata['query_id'],
                                                                  'cddd': embedding.tolist()})
        save_json('readiness.json', metadata)
        print('ENCODER', metadata['embedding_sha256'], peaks, assigned, flush=True)
        msflow_source = fetch_repo('MSFlow')
        smiles = decode(embedding, msflow_source)
        metadata['frozen_predictions_sha256'] = save_json('blind_predictions.json', {
            'query_id': metadata['query_id'], 'seed': 85104, 'draws': 8, 'steps': 32,
            'canonical_candidates': smiles,
        })
        metadata.update(phase='decoder_completed', candidate_count=len(smiles))
    except Exception as error:
        metadata['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        metadata['seconds'] = round(time.monotonic() - started, 3)
        print('READINESS_SHA256', save_json('readiness.json', metadata), flush=True)
