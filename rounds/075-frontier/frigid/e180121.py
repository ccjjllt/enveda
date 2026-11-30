"""Generate and independently grade FRIGID-base on sealed E180121 protonated spectra."""

import argparse
import csv
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from inspect import getsource
import json
from math import fsum, isfinite, prod
import os
from pathlib import Path
import random
import re
from runpy import run_path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import assets


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-frigid-e180121'
DEPS = f'{OWNER}/enveda-075-frigid-offline-deps/2'
ASSETS = f'{OWNER}/{assets.SLUG}/1'
BLIND = f'{OWNER}/enveda-075-e180-full-blind-input/1'
POOL = f'{OWNER}/enveda-075-e180121-catalog-pool/1'
LABELS = f'{OWNER}/enveda-075-e180121-catalog-pool-score/1'
STOCK = f'{OWNER}/enveda-075-first-formula-baseline-e180/2'
QUERY_SHA = '6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b'
QUERY_SEAL_SHA = 'b1cba573bce9b7420ff0c888f245f5f5462aa24aff752789233c231a305211e4'
POOL_SEAL_SHA = '95a18c6d6dd1752205e423bf3c9a6869990fc4597e4c26ced27fcbc4f7fb15df'
FORMULAS_SHA = 'f6b5c7d36e9ef7bda7a7a0c861373162b0f19baa41972de8a757820e0ecb4b21'
LABEL_SEAL_SHA = '5bc8d3f093d28f8dd2bb24e0a545c83b081f3ab5301417d00177c2d28e17c16e'
LABEL_SHA = '10f64f7caaefc607e13644cb566c803adf31f6fa7e48db36a6cde78c382686e6'
STOCK_SHA = '7fc3f74d2f88c9952e11b931ef6624e3fd51c374203d1828b691bed94e1a39c7'
DEPS_SEAL = 'frigid_offline_wheels.json'
ASSETS_SEAL = assets.SEAL
SEAL = 'frigid_e180121_prediction_seal.json'
PREDICTIONS = 'frigid_e180121_predictions.json'
RESULT = 'frigid_e180121_score.json'
ROWS = 'frigid_e180121_rows.csv'
MIST_MODEL = 'mist_canopus_aug.ckpt'
CASES, SCANS, BATCH, DRAWS, BUDGET = 121, 299, 16, 64, 25
PROTON = 1.007276466621
PPM = 10.
FP_THRESHOLD = .187
MAX_SUBFORMULAS = 2_000_000
ARMS = ('real', 'formula_only', 'matched_wrong')
LENGTH_FACTORS = (.95, 1.2, 1.45, 1.7, 2., 2.3, 2.65, 3.)
MIST_INSTRUMENT = 'Bruker Q-ToF (LCMS)'
POLICY = (
    'Use the first sealed blind C34 formula and the original recorded scan closest to 40 eV. '
    'Use fresh published CANOPUS augmented MIST EMA and exact author FRIGID DLM EMA. '
    'Formula-only and real-fingerprint arms receive the same 64 draws, explicit formula-only '
    'length grid, per-batch random seeds, temperature 1 and randomness 10. '
    'The matched wrong-spectrum arm replaces the fragments while retaining the original precursor, '
    'formula, instrument and single recorded energy. No token-length model, benchmark labels, '
    'correct formula or ICEBERG refinement enters the prediction. The final sequence must be '
    'a neutral connected molecule with the predicted formula and observed mass within 10 ppm. '
    'Rank by draw frequency and first occurrence, identically across all conditions.'
)
REQUIREMENTS = (
    'bionemo-moco==0.0.2.1', 'numpy==1.26.4', 'pyarrow==19.0.1', 'pandas==2.2.3',
    'scipy==1.15.3', 'POT==0.9.5', 'scikit-learn==1.6.1', 'jaxtyping==0.2.38',
    'einops==0.7.0', 'datasets==2.18.0', 'hydra-core==1.3.2', 'omegaconf==2.3.0',
    'lightning==2.5.1', 'torchmetrics==1.6.3', 'transformers==4.52.4',
    'safe-mol==0.1.14', 'datamol==0.12.5', 'selfies==2.2.0', 'rdkit==2026.3.3',
)
MOCO_WHEEL = 'bionemo_moco-0.0.2.1-py3-none-any.whl'
MOCO_SHA = '929bedcfa71d6cf2eb529efb327545943cb969bf4b1c490d4598fa660296bb4e'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Artifact fingerprint differs for {path.name}')
    return path


def mounted(inputs, ref, basename):
    slug = ref.split('/')[1]
    path, = {p.resolve() for p in inputs.rglob(basename) if slug in p.parts}
    return path


def emit(path, value):
    data = json.dumps(value, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)
    return sha256(data).hexdigest()


def verify_wheelhouse(root, files):
    if (not isinstance(files, dict) or files.get(MOCO_WHEEL) != MOCO_SHA
            or {p.name for p in root.glob('*.whl')} != set(files)):
        raise ValueError('FRIGID wheelhouse is incomplete or changed')
    return [str(checked(root / name, files[name])) for name in sorted(files)]


def install_wheels(site, packages):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                    '--disable-pip-version-check', '--target', str(site), *packages], check=True)


def prepare_dependencies(out):
    from importlib.metadata import version

    if sys.version_info[:2] != (3, 12):
        raise ValueError('The staged FRIGID wheelhouse requires Kaggle Python 3.12')
    with TemporaryDirectory(prefix='frigid-deps-') as directory:
        scratch = Path(directory)
        resolver, constraints = (scratch / name for name in ('report.json', 'constraints.txt'))
        base = {name: version(name) for name in ('torch', 'torchvision', 'torchaudio', 'triton')}
        constraints.write_text('\n'.join(f'{name}=={value}' for name, value in base.items()) + '\n')
        pip = [sys.executable, '-m', 'pip', '--disable-pip-version-check']
        subprocess.run([*pip, 'install', '--dry-run', '--report', str(resolver), '-c', str(constraints),
                        *REQUIREMENTS], check=True)
        resolved = {item['metadata']['name'].lower().replace('_', '-'): item['metadata']['version']
                    for item in json.loads(resolver.read_bytes())['install']}
        if any(name in base or name.startswith('nvidia-') for name in resolved):
            raise ValueError('FRIGID wheelhouse must preserve the Kaggle accelerator stack')
        wanted = sorted(set(REQUIREMENTS) | {f'{name}=={value}' for name, value in resolved.items()})
        wheels = out / 'frigid_wheels'
        wheels.mkdir()
        subprocess.run([*pip, 'wheel', '--no-deps', '--wheel-dir', str(wheels), *wanted], check=True)
        files = {path.name: digest(path) for path in sorted(wheels.glob('*.whl'))}
        site = scratch / 'site'
        install_wheels(site, verify_wheelhouse(wheels, files))
        probe = (
            'import torch, numpy, pyarrow, pandas, datasets, lightning, safe, transformers; '
            'from bionemo.moco.interpolants import MDLM; '
            'from rdkit import rdBase; '
            'from transformers import BertForMaskedLM; '
            'assert numpy.__version__ == "1.26.4" and pyarrow.__version__ == "19.0.1"; '
            'assert rdBase.rdkitVersion == "2026.03.3"; '
            'assert torch.from_numpy(numpy.ones(2)).numel() == 2; '
            'print(torch.__version__, numpy.__version__, pyarrow.__version__, rdBase.rdkitVersion)'
        )
        environment = {**os.environ, 'PYTHONPATH': str(site), 'PYTHONNOUSERSITE': '1'}
        observed = subprocess.check_output([sys.executable, '-c', probe], env=environment, text=True).strip()
    result = dict(status='verified', requirements=wanted, files=files, base=base, import_probe=observed,
                  competition_submission=False, input_data=False)
    emit(out / DEPS_SEAL, result)
    print(json.dumps(dict(import_probe=observed, wheels=len(files))), flush=True)


def open_author(inputs, scratch, pin):
    path = checked(mounted(inputs, ASSETS, ASSETS_SEAL), pin)
    seal = json.loads(path.read_bytes())
    arc = seal['frigid_archive']
    if (seal['status'] != 'verified' or seal['competition_submission'] is not False
            or seal['frigid_commit'] != FRIGID_COMMIT or seal['mist_commit'] != MIST_COMMIT
            or seal['tokenizer_revision'] != TOKENIZER_REVISION or seal['mist_record'] != 23303289
            or arc['zenodo_record'] != 23543494 or arc['md5'] != ARCHIVE_MD5
            or seal['files'][MIST_MODEL]['sha256'] != MIST_SHA):
        raise ValueError('The revised author release does not match the frozen inputs')
    names = ('DLM.ckpt', 'frigid-author-source.zip', MIST_MODEL,
             *('frigid-tokenizer/' + name for name in TOKENIZER_FILES))
    paths = {}
    for name in names:
        entry = seal['files'][name]
        source = path.parent / name
        if source.stat().st_size != entry['bytes']:
            raise ValueError(f'Unexpected author asset length for {name}')
        paths[name] = checked(source, entry['sha256'])

    author = scratch / 'author'
    root = 'FRIGID-' + FRIGID_COMMIT
    with ZipFile(paths['frigid-author-source.zip']) as archive:
        if archive.comment.decode() != FRIGID_COMMIT:
            raise ValueError('The staged FRIGID source commit changed')
        archive.extractall(author, [n for n in archive.namelist() if n.startswith(root + '/src/')])
    sys.path.insert(0, str(author / root / 'src'))
    cache = scratch / 'hf' / 'models--datamol-io--safe-gpt'
    (cache / 'refs').mkdir(parents=True)
    (cache / 'snapshots').mkdir()
    (cache / 'refs/main').write_text(TOKENIZER_REVISION)
    (cache / 'snapshots' / TOKENIZER_REVISION).symlink_to(path.parent / 'frigid-tokenizer', target_is_directory=True)
    os.environ.update(HF_HUB_CACHE=str(cache.parent), HUGGINGFACE_HUB_CACHE=str(cache.parent),
                      HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    return paths['DLM.ckpt'], paths[MIST_MODEL], seal


def load_models(decoder, encoder_path, device):
    from dlm import sampler as author
    from mist.models.checkpoint import load_mist_checkpoint

    def strict_load(path, map_location, **kwargs):
        return author.DLM.load_from_checkpoint(path, map_location='cpu', strict=True, **kwargs)

    fallback = author._load_checkpoint_with_fallback
    author._load_checkpoint_with_fallback = strict_load
    try:
        sampler = author.Sampler(str(decoder))
    finally:
        author._load_checkpoint_with_fallback = fallback
    model = sampler.model.eval()
    if (model.device != device or not model.use_formula_conditioning or not model.use_fingerprint_conditioning
            or sampler.fingerprint_bits != 4096 or model.ema is None or sampler.token_count_model is not None):
        raise ValueError('The author decoder lacks its exact EMA, conditioning or offline configuration')
    encoder = load_mist_checkpoint(encoder_path, device=device)
    if encoder.output_size != 4096 or encoder.dataset_name not in ('canopus', 'canopus_all', 'canopus_train'):
        raise ValueError('Expected the 4096-bit author CANOPUS MIST EMA')
    return sampler, encoder, dict(decoder_parameters=sum(p.numel() for p in model.parameters()),
                                  mist_parameters=sum(p.numel() for p in encoder.parameters()),
                                  mist_model_config=encoder.model_config)


def query_inputs(inputs):
    import pyarrow.parquet as pq

    path = checked(mounted(inputs, BLIND, 'e180_blind_input.json'), QUERY_SEAL_SHA)
    manifest = json.loads(path.read_bytes())
    pool = checked(mounted(inputs, POOL, 'e180121_catalog_pool_seal.json'), POOL_SEAL_SHA)
    pool_info = json.loads(pool.read_bytes())
    query = checked(path.with_name('test.parquet'), QUERY_SHA)
    source = checked(pool.with_name('e180121_catalog_pool.json'), FORMULAS_SHA)
    formula_inputs = json.loads(source.read_bytes())
    if ((manifest['molecules'], manifest['spectra'], manifest['sha256']['test.parquet'])
            != (CASES, SCANS, QUERY_SHA) or pool_info['status'] != 'sealed'
            or (pool_info['cases'], pool_info['scans'], pool_info['query_sha256'], pool_info['prediction_sha256'])
            != (CASES, SCANS, QUERY_SHA, FORMULAS_SHA)):
        raise ValueError('The frozen E180121 inputs do not reconcile')
    read = ('molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'instrument_type', 'collision_energy_orig',
            'collision_energy_orig_units', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities')
    table = pq.read_table(query, columns=list(read)).to_pylist()
    groups, seen = defaultdict(list), set()
    for row in table:
        mid, uid, ce = row['molecule_id'], row['spectrum_id'], row['collision_energy_ev']
        if (not re.fullmatch('[A-Za-z0-9_-]+', mid) or uid in seen or row['adduct'] != '[M+H]+'
                or row['instrument_type'] != 'timsTOF' or row['collision_energy_orig_units'] != 'eV'
                or len(ce) != 1 or ce[0] not in (20., 40., 60.) or ce[0] != float(row['collision_energy_orig'])
                or not PROTON < row['precursor_mz'] < 2000
                or len(row['ms2_mzs']) < 4 or len(row['ms2_mzs']) != len(row['ms2_normalized_intensities'])
                or any(not isfinite(mz) or not isfinite(it) or mz <= 0 or it < 0
                       for mz, it in zip(row['ms2_mzs'], row['ms2_normalized_intensities'], strict=True))):
            raise ValueError('Invalid measured spectrum in the fixed protonated panel')
        groups[mid].append(row)
        seen.add(uid)
    if (len(table) != SCANS or len(groups) != CASES
            or not groups.keys() == formula_inputs['queries'].keys() == formula_inputs['selections'].keys()):
        raise ValueError('Blind measured spectra and original C34 formula records differ')

    selected, proposals = {}, {}
    for mid, group in sorted(groups.items()):
        chosen = min(group, key=lambda row: (abs(row['collision_energy_ev'][0] - 40), row['spectrum_id']))
        selection = dict(spectrum_id=chosen['spectrum_id'], recorded_single_ev=chosen['collision_energy_ev'][0],
                         instrument=chosen['instrument_type'], precursor_mz=chosen['precursor_mz'],
                         adduct=chosen['adduct'])
        formula, = formula_inputs['queries'][mid]['catalog']
        if (selection != formula_inputs['selections'][mid]
                or formula != formula_inputs['queries'][mid]['c34_formulas'][0] or not formula):
            raise ValueError(f'Frozen C34 formula or measured scan changed at {mid}')
        proposals[mid] = formula
        selected[mid] = chosen
    return selected, proposals


def closest_wrong(selected):
    signatures = {mid: sha256(json.dumps(sorted(zip(row['ms2_mzs'], row['ms2_normalized_intensities'],
                                                      strict=True))).encode()).hexdigest()
                  for mid, row in selected.items()}
    paired = {}
    for mid, row in selected.items():
        precursor = row['precursor_mz']
        candidates = []
        for other, donor in selected.items():
            if (signatures[mid] == signatures[other]
                    or donor['collision_energy_ev'] != row['collision_energy_ev']):
                continue
            ppm = 1e6 * abs(donor['precursor_mz'] - precursor) / precursor
            if ppm <= PPM:
                candidates.append((ppm, other))
        if candidates:
            ppm, other = min(candidates)
            paired[mid] = dict(id=other, precursor_gap_ppm=ppm)
    return paired


def formula_counts(formula):
    fields = re.findall(r'([A-Z][a-z]?)([1-9][0-9]*)?', formula)
    if not fields or len(dict(fields)) != len(fields) or ''.join(a + n for a, n in fields) != formula:
        raise ValueError(f'Unexpected neutral Hill formula: {formula}')
    return {symbol: int(n or 1) for symbol, n in fields}


def author_features(scratch, selected, proposals, pairs):
    import numpy as np
    from mist import utils
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula

    folder = scratch / 'subformulae'
    folder.mkdir()
    requests, skipped = {}, {}
    for mid, scan in selected.items():
        formula = proposals[mid]
        counts = formula_counts(formula)
        if not utils.has_valid_els(formula):
            skipped[mid] = 'unsupported_elements'
            continue
        if prod(n + 1 for n in counts.values()) > MAX_SUBFORMULAS:
            skipped[mid] = 'subformula_budget'
            continue
        spectra = {'real': scan}
        if mid in pairs:
            spectra['matched_wrong'] = selected[pairs[mid]['id']]
        for arm, record in spectra.items():
            name = mid + '_' + arm
            prec = scan['precursor_mz']
            peaks = np.column_stack([record['ms2_mzs'], record['ms2_normalized_intensities']]).astype(np.float64)
            peaks = peaks[(peaks[:, 0] <= prec + 1) & (peaks[:, 1] > 0)]
            observed = utils.process_spec_file({'parentmass': prec}, [('ms2', peaks)], max_peaks=60)
            assignments = utils.get_output_dict(name, observed, formula, 'ppm', 20., '[M+H]+')
            emit(folder / (name + '.json'), assignments)
            assigned = len((assignments['output_tbl'] or {}).get('formula', []))
            requests.setdefault(mid, {})[arm] = (Spectra(spectra_name=name, spectra_formula=formula,
                                                         instrument=MIST_INSTRUMENT), assigned)
    features = PeakFormula(subform_folder=str(folder), max_peaks=10, cls_type='ms1', inten_transform='float')
    return features, requests, skipped


def fingerprints(encoder, features, requests, device):
    import numpy as np
    import torch

    result = {}
    for mid, record in requests.items():
        keys = tuple(record)
        rows = [features.featurize(record[arm][0], train_mode=False) for arm in keys]
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                 for key, value in features.collate_fn(rows).items()}
        with torch.inference_mode():
            values, _ = encoder(batch)
        probability = values.float().cpu().numpy()
        if (probability.shape != (len(keys), 4096) or not np.isfinite(probability).all()
                or np.any((probability < 0) | (probability > 1))):
            raise ValueError('MIST did not return calibrated-size fingerprint probabilities')
        result[mid] = {key: (value >= FP_THRESHOLD).astype(np.float32)
                       for key, value in zip(keys, probability, strict=True)}
    return result


def generate_arm(sampler, mid, formula, mass, fingerprint, identify):
    import numpy as np
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    counts = formula_counts(formula)
    heavy = sum(value for element, value in counts.items() if element != 'H')
    maxlen = sampler.max_position_embeddings
    grid = tuple(min(maxlen, max(10, round(heavy * factor) + 2)) for factor in LENGTH_FACTORS)
    generated = []
    for offset in range(0, DRAWS, BATCH):
        seed = int.from_bytes(sha256(f'frigid-e180121-a:{mid}:{offset}'.encode()).digest()[:4], 'big')
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        samples = sampler.unified_conditioned_generation(
            formula=formula, fingerprint=fingerprint, num_samples=BATCH, softmax_temp=1., randomness=10.,
            target_lengths=[grid[i % len(grid)] for i in range(offset, offset + BATCH)], min_add_len=2)
        if not isinstance(samples, list) or len(samples) > BATCH:
            raise ValueError('The author sampler exceeded or changed the planned draw budget')
        generated.extend(samples)

    frequency = Counter()
    accepted = {}
    statistics = Counter(decoded=len(generated))
    for smiles in generated:
        mol = Chem.MolFromSmiles(smiles)
        if (mol is None or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1
                or any(atom.GetAtomicNum() == 0 or atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())):
            continue
        statistics['valid_neutral'] += 1
        if rdMolDescriptors.CalcMolFormula(mol) != formula:
            continue
        statistics['formula_match'] += 1
        error = 1e6 * (rdMolDescriptors.CalcExactMolWt(mol) - mass) / mass
        if abs(error) > PPM:
            continue
        key = identify(smiles)
        if key is None:
            continue
        statistics['formula_and_mass_match'] += 1
        frequency[key] += 1
        accepted.setdefault(key, dict(smiles=smiles, ppm=error, first=len(accepted)))
    order = sorted(accepted, key=lambda key: (-frequency[key], accepted[key]['first']))
    return dict(requested_draws=DRAWS, lengths=grid, counts=dict(statistics),
                candidates=[dict(accepted[key], frequency=frequency[key]) for key in order])


def predict(inputs, out, asset_pin, deps_pin):
    from importlib.metadata import version
    import torch
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3' or not torch.cuda.is_available():
        raise ValueError('Expected the official RDKit wheel and Kaggle CUDA')
    dep_path = checked(mounted(inputs, DEPS, DEPS_SEAL), deps_pin)
    dependency = json.loads(dep_path.read_bytes())
    if any(version(name) != value for name, value in dependency['base'].items()):
        raise ValueError('CPU and GPU notebook environments use different base accelerator packages')
    if any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('The FRIGID predictor may only receive anonymous spectra and blind formulas')
    selected, proposals = query_inputs(inputs)
    wrong = closest_wrong(selected)
    started = monotonic()
    device = torch.device('cuda:0')
    with TemporaryDirectory(prefix='frigid-inference-') as directory:
        scratch = Path(directory)
        decoder, encoder_path, assets = open_author(inputs, scratch, asset_pin)
        sampler, encoder, model = load_models(decoder, encoder_path, device)
        features, requests, skipped = author_features(scratch, selected, proposals, wrong)
        fp = fingerprints(encoder, features, requests, device)
        print(json.dumps(dict(ready=len(fp), abstained=len(skipped), matched_wrong=len(wrong), models=model)), flush=True)
        identify = identity_function()
        predictions = {}
        for i, (mid, scan) in enumerate(selected.items(), 1):
            row = dict(formula=proposals[mid], spectrum_id=scan['spectrum_id'],
                       energy_ev=scan['collision_energy_ev'][0], precursor_mz=scan['precursor_mz'],
                       donor=wrong.get(mid), status=skipped.get(mid, 'generated'), arms={})
            if mid in fp:
                fingerprints_by_arm = dict(fp[mid], formula_only=None)
                for arm in ARMS:
                    if arm in fingerprints_by_arm:
                        vector = fingerprints_by_arm[arm]
                        record = generate_arm(sampler, mid, row['formula'], scan['precursor_mz'] - PROTON, vector, identify)
                        record['fp_on_bits'] = int(vector.sum()) if vector is not None else None
                        record['assigned_fragments'] = requests[mid][arm][1] if vector is not None else None
                        row['arms'][arm] = record
            predictions[mid] = row
            if i % 10 == 0 or i == CASES:
                print(f'Processed {i}/{CASES} frozen measured queries', flush=True)

    result = dict(status='sealed', competition_submission=False, labels_exported=False, cases=CASES, scans=SCANS,
                  query_sha256=QUERY_SHA, pool_seal_sha256=POOL_SEAL_SHA, formula_artifact_sha256=FORMULAS_SHA,
                  assets_ref=ASSETS, asset_sha256=asset_pin, deps_ref=DEPS, deps_sha256=deps_pin,
                  dlm_sha256=assets['files']['DLM.ckpt']['sha256'], mist_sha256=MIST_SHA, frigid_commit=FRIGID_COMMIT,
                  mist_commit=MIST_COMMIT, ready=len(fp), matched_wrong=len(wrong), arms=list(ARMS),
                  actual_arms={arm: sum(arm in r['arms'] for r in predictions.values()) for arm in ARMS},
                  planned_draws=DRAWS, policy=POLICY, models=model, gpu=torch.cuda.get_device_name(device),
                  elapsed_s=round(monotonic() - started, 2))
    if not result['ready'] or result['actual_arms']['real'] != result['actual_arms']['formula_only']:
        raise ValueError('No valid equal-budget measured and formula-only arm completed')
    result['prediction_sha256'] = emit(out / PREDICTIONS, predictions)
    emit(out / SEAL, result)
    print(json.dumps(result), flush=True)


def build(out, stage, asset_pin=None, deps_pin=None, input_seal=None):
    helpers = ('digest', 'checked', 'mounted', 'emit', 'verify_wheelhouse', 'install_wheels')
    constants = ('OWNER', 'SLUG', 'DEPS', 'ASSETS', 'BLIND', 'POOL', 'LABELS', 'STOCK',
                 'QUERY_SHA', 'QUERY_SEAL_SHA', 'POOL_SEAL_SHA', 'FORMULAS_SHA', 'LABEL_SEAL_SHA',
                 'LABEL_SHA', 'STOCK_SHA', 'DEPS_SEAL', 'ASSETS_SEAL', 'SEAL', 'PREDICTIONS', 'RESULT',
                 'ROWS', 'MIST_MODEL', 'CASES', 'SCANS', 'BATCH', 'DRAWS', 'BUDGET', 'PROTON',
                 'PPM', 'FP_THRESHOLD', 'MAX_SUBFORMULAS', 'ARMS', 'LENGTH_FACTORS', 'MIST_INSTRUMENT',
                 'POLICY', 'REQUIREMENTS', 'MOCO_WHEEL', 'MOCO_SHA')
    pinned = {name: globals()[name] for name in constants}
    pinned.update({name: getattr(assets, name) for name in
                   ('FRIGID_COMMIT', 'MIST_COMMIT', 'TOKENIZER_REVISION', 'ARCHIVE_MD5', 'TOKENIZER_FILES')})
    pinned['MIST_SHA'] = assets.CHECKPOINTS[MIST_MODEL][1]
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    identity = run_path(str(HERE.parent / 'virtual_np/c39_request_cache.py'))['identity_function']
    extractor = run_path(str(HERE.parent / 'source_rank_fusion/real_trace_build.py'))['functions']
    imports = (
        'import csv, json, os, random, re, subprocess, sys\n'
        'from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest, sha256\nfrom math import fsum, isfinite, prod\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic\n'
        'from zipfile import ZipFile\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")'
    )
    bootstrap, launch, sections, kernels, datasets = '', '', [], [], []
    reused = ''
    image = assets.IMAGE
    slug = SLUG
    if stage == 'deps':
        slug = DEPS.split('/')[1]
        sections = [prepare_dependencies]
        launch = 'prepare_dependencies(out)'
        outputs = [DEPS_SEAL, 'frigid_wheels']
    elif stage == 'predict':
        if not all(isinstance(pin, str) and re.fullmatch('[a-f0-9]{64}', pin) for pin in (asset_pin, deps_pin)):
            raise ValueError('Supply the exact SHA-256 receipts of both verified public asset stages')
        kernels = [ASSETS, DEPS, BLIND, POOL]
        datasets = [common['WHEEL'] + '/1']
        sections = [identity, open_author, load_models, query_inputs, closest_wrong, formula_counts,
                    author_features, fingerprints, generate_arm, predict]
        bootstrap = common['METRIC_BOOTSTRAP']
        launch = (
            "if os.environ.get('ENVEDA_FRIGID_SITE_READY') != '1':\n"
            "    with TemporaryDirectory(prefix='frigid-offline-site-') as directory:\n"
            "        site = Path(directory)\n"
            f"        wheel_seal = checked(mounted(inputs, DEPS, DEPS_SEAL), {deps_pin!r})\n"
            "        manifest = json.loads(wheel_seal.read_bytes())\n"
            "        if manifest['status'] != 'verified' or manifest['input_data'] is not False:\n"
            "            raise ValueError('Unverified public wheelhouse')\n"
            "        wheels = verify_wheelhouse(wheel_seal.parent / 'frigid_wheels', manifest['files'])\n"
            "        install_wheels(site, wheels)\n"
            "        env = {**os.environ, 'PYTHONPATH': str(site), 'PYTHONNOUSERSITE': '1',\n"
            "               'ENVEDA_FRIGID_SITE_READY': '1'}\n"
            "        subprocess.run([sys.executable, __file__], env=env, check=True)\n"
            "else:\n"
            f"    predict(inputs, out, {asset_pin!r}, {deps_pin!r})"
        )
        outputs = [SEAL, PREDICTIONS]
    else:
        if not isinstance(input_seal, str) or not re.fullmatch('[a-f0-9]{64}', input_seal):
            raise ValueError('Supply the exact SHA-256 of the completed blind generation receipt')
        slug += '-score'
        image = common['IMAGE']
        kernels = [f'{OWNER}/{SLUG}/1', LABELS, STOCK, BLIND, POOL]
        datasets = [common['WHEEL'] + '/1']
        reused = extractor(HERE.parent / 'four_arm/retrieval_pilot_score.py', ('paired_scaffold_interval',))
        sections = [identity, query_inputs, closest_wrong, grade_candidates, rank, protected_tail,
                    summarize, grade]
        bootstrap = common['METRIC_BOOTSTRAP']
        launch = f'grade(inputs, out, {input_seal!r})'
        outputs = [RESULT, ROWS]

    runtime = '\n\n'.join((imports, '\n'.join(f'{name} = {value!r}' for name, value in pinned.items()),
                             *(getsource(globals()[name]) for name in helpers),
                             *(getsource(fn) for fn in sections), reused, bootstrap, launch))
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=stage == 'predict', enable_internet=stage == 'deps', enable_tpu=False,
                dataset_sources=datasets, kernel_sources=kernels, competition_sources=[], model_sources=[],
                docker_image=image)
    if stage == 'predict':
        meta['machine_shape'] = 'NvidiaTeslaT4'
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=DEPS if stage == 'deps' else meta['id'] + '/1', stage=stage,
                runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), kernel_sources=kernels, datasets=datasets,
                outputs=outputs)


def grade_candidates(record, formula, precursor, identify):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    candidates = record['candidates']
    stats = record['counts']
    counts = [stats.get(name, 0) for name in ('formula_and_mass_match', 'formula_match', 'valid_neutral', 'decoded')]
    if (record['requested_draws'] != DRAWS or len(record['lengths']) != len(LENGTH_FACTORS)
            or len(candidates) > DRAWS or counts != sorted(counts) or counts[-1] > DRAWS
            or sum(row['frequency'] for row in candidates) != counts[0]
            or candidates != sorted(candidates, key=lambda row: (-row['frequency'], row['first']))
            or sorted(row['first'] for row in candidates) != list(range(len(candidates)))):
        raise ValueError('The sealed generation failed an equal-budget or ranking invariant')
    keys = {}
    target = precursor - PROTON
    for row in candidates:
        smiles = row['smiles']
        mol = Chem.MolFromSmiles(smiles)
        key = identify(smiles)
        if (not key or key in keys or mol is None or Chem.GetFormalCharge(mol) != 0
                or len(Chem.GetMolFrags(mol)) != 1
                or rdMolDescriptors.CalcMolFormula(mol) != formula
                or type(row['frequency']) is not int or row['frequency'] <= 0):
            raise ValueError('The ranked generation contains a repeated or ineligible structure')
        error = 1e6 * (rdMolDescriptors.CalcExactMolWt(mol) - target) / target
        if not isfinite(row['ppm']) or abs(error) > PPM or abs(error - row['ppm']) > 1e-7:
            raise ValueError('The sealed generated mass differs from the official RDKit runtime')
        keys[key] = smiles
    return list(keys)


def rank(order, truth):
    return next((i for i, item in enumerate(order, 1) if item == truth), 0)


def protected_tail(stock, order):
    blocked = set(stock)
    inserted = [item for item in order if item not in blocked][:5]
    return stock[:20] + inserted + stock[20:BUDGET - len(inserted)]


def summarize(rows):
    names = ('c41', *ARMS, *(arm + '_tail' for arm in ARMS))
    result = {}
    for name in names:
        cohort = [row for row in rows if row[name] is not None]
        if not cohort:
            result[name] = dict(cases=0)
            continue
        result[name] = dict(
            cases=len(cohort),
            mrr25=fsum(1. / row[name] for row in cohort if 0 < row[name] <= 25) / len(cohort),
            hits={k: sum(0 < row[name] <= k for row in cohort) for k in (1, 5, 25, 64)},
            hits_when_c41_absent=sum(0 < row[name] <= 25 and not row['c41'] for row in cohort),
            lost_c41_hits=sum(row['c41'] > 0 and not row[name] for row in cohort),
        )
    paired = {}
    for a, b in (('real', 'formula_only'), ('real', 'matched_wrong'), ('real_tail', 'c41'),
                 ('formula_only_tail', 'c41'), ('matched_wrong_tail', 'c41')):
        common = [row for row in rows if row[a] is not None and row[b] is not None]
        if common:
            def rr(rank_value):
                return 1. / rank_value if 0 < rank_value <= 25 else 0.
            differences = [dict(row, pair_delta_rr=rr(row[a]) - rr(row[b])) for row in common]
            paired[f'{a}_vs_{b}'] = dict(cases=len(common),
                delta_mrr25=fsum(r['pair_delta_rr'] for r in differences) / len(common),
                interval=paired_scaffold_interval(differences, 'pair'))
    return dict(cases=len(rows), metrics=result, comparisons=paired)


def grade(inputs, out, input_seal):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The independent scorer requires the official RDKit release')
    path = checked(mounted(inputs, f'{OWNER}/{SLUG}/1', SEAL), input_seal)
    seal = json.loads(path.read_bytes())
    roster, formulas = query_inputs(inputs)
    wrong = closest_wrong(roster)
    truth_path = checked(mounted(inputs, LABELS, 'e180121_score_only_labels_seal.json'), LABEL_SEAL_SHA)
    label_seal = json.loads(truth_path.read_bytes())
    labels = json.loads(checked(truth_path.with_name('e180121_score_only_labels.json'), LABEL_SHA).read_bytes())
    stock = json.loads(checked(mounted(inputs, STOCK, 'e004_candidate_inputs.json'), STOCK_SHA).read_bytes())['pubchem']
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal['prediction_sha256']).read_bytes())
    if (seal['status'] != 'sealed' or seal['labels_exported'] is not False
            or seal['competition_submission'] is not False or seal['arms'] != list(ARMS) or seal['policy'] != POLICY
            or (seal['cases'], seal['scans'], seal['planned_draws'], seal['matched_wrong']) != (CASES, SCANS, DRAWS, len(wrong))
            or seal['query_sha256'] != QUERY_SHA or seal['pool_seal_sha256'] != POOL_SEAL_SHA
            or seal['formula_artifact_sha256'] != FORMULAS_SHA or label_seal['label_sha256'] != LABEL_SHA
            or label_seal['pool_seal_sha256'] != POOL_SEAL_SHA or label_seal['query_sha256'] != QUERY_SHA
            or not predictions.keys() == labels.keys() == roster.keys() == stock.keys()
            or sum(label['scaffold_disjoint'] for label in labels.values()) != 115):
        raise ValueError('The exact independent scoring lineage differs')
    identify = identity_function()
    truth_by_id = {mid: identify(item['smiles']) for mid, item in labels.items()}
    if None in truth_by_id.values() or len(set(truth_by_id.values())) != CASES:
        raise ValueError('Expected 121 distinct identified reference structures')

    rows = []
    for mid, item in predictions.items():
        label, scan, truth = labels[mid], roster[mid], truth_by_id[mid]
        official = label['official_identity']
        if (truth != (official[0], tuple(tuple(value) for value in official[1]))
                or item['formula'] != formulas[mid] or item['spectrum_id'] != scan['spectrum_id']
                or item['precursor_mz'] != scan['precursor_mz'] or item['energy_ev'] != scan['collision_energy_ev'][0]
                or item['donor'] != wrong.get(mid)):
            raise ValueError(f'Measured query or independently frozen structure changed at {mid}')
        donor = item['donor']['id'] if item['donor'] else None
        if donor and truth_by_id[donor] == truth:
            raise ValueError('The matched wrong spectrum represents the same official molecular identity')
        membership = (set(ARMS) if donor else set(ARMS[:2])) if item['status'] == 'generated' else set()
        if (item['status'] not in {'generated', 'unsupported_elements', 'subformula_budget'}
                or set(item['arms']) != membership or (membership and
                len({tuple(arm['lengths']) for arm in item['arms'].values()}) != 1)):
            raise ValueError(f'Generation conditions or length grid were not held fixed at {mid}')
        original = [identify(smiles) for smiles in stock[mid]['pc']]
        if len(original) != BUDGET or None in original:
            raise ValueError(f'The stock C41 slate changed at {mid}')
        expected_formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(label['smiles']))
        scaffold = label['generic_scaffold']
        row = dict(molecule_id=mid, scaffold=scaffold or 'acyclic:' + truth[0],
                   scaffold_disjoint=label['scaffold_disjoint'], c41=rank(original, truth),
                   first_formula_correct=item['formula'] == expected_formula, status=item['status'],
                   donor=donor, donor_distinct_scaffold=bool(donor and
                   (not scaffold or labels[donor]['generic_scaffold'] != scaffold)))
        for arm in ARMS:
            evidence = item['arms'].get(arm)
            if evidence is None:
                row[arm] = 0 if arm != 'matched_wrong' else None
                row[arm + '_tail'] = row['c41'] if arm != 'matched_wrong' else None
                row[arm + '_unique'] = 0
                continue
            ordered = grade_candidates(evidence, item['formula'], item['precursor_mz'], identify)
            supplemented = protected_tail(original, ordered)
            if len(supplemented) != BUDGET or supplemented[:20] != original[:20]:
                raise ValueError('The protected C41 prefix changed')
            row[arm] = rank(ordered, truth)
            row[arm + '_tail'] = rank(supplemented, truth)
            row[arm + '_unique'] = len(ordered)
        rows.append(row)
    hits = sum(0 < r['c41'] <= 25 for r in rows)
    mrr = fsum(1. / r['c41'] for r in rows if r['c41']) / len(rows)
    if ((hits, sum(r['c41'] == 1 for r in rows), sum(r['first_formula_correct'] for r in rows)) != (108, 85, 116)
            or abs(mrr - 0.7615172706081796) > 1e-12):
        raise ValueError('The original independently scored ranking and formula anchors changed')
    groups = dict(all=rows, c41_absent=[r for r in rows if not r['c41']],
                  scaffold_disjoint=[r for r in rows if r['scaffold_disjoint']],
                  first_formula_correct=[r for r in rows if r['first_formula_correct']],
                  paired=[r for r in rows if r['matched_wrong'] is not None],
                  paired_distinct_scaffold=[r for r in rows if r['matched_wrong'] is not None
                                            and r['donor_distinct_scaffold']])
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', cases=CASES, competition_submission=False, rows_sha256=digest(table),
                  prediction_seal_sha256=input_seal, label_seal_sha256=LABEL_SEAL_SHA, stock_sha256=STOCK_SHA,
                  groups={name: summarize(group) for name, group in groups.items()},
                  exposure='E180121 reference identities and scaffolds were independently frozen. '
                           'Exposure to author DLM pretraining and CANOPUS augmented training stays unresolved.')
    emit(out / RESULT, result)
    print(json.dumps(dict(status='scored', cases=CASES, metrics=result['groups']['all']['metrics'])), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('deps', 'predict', 'score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--asset-pin')
    cli.add_argument('--deps-pin')
    cli.add_argument('--input-seal')
    print(json.dumps(build(**vars(cli.parse_args()))))
