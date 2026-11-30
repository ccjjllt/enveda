"""Package a label-free cache of the three native C34 query models on E18057."""

import argparse
import ast
import base64
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = 'jiyujia'
SLUG = 'enveda-075-e18057-c34-query-cache'
BLIND = 'jiyujia/enveda-075-e180-nonprotonated-blind/2'
C34 = 'jiyujia/enveda-075-0511-e18057-confirmation/1'
ASSETS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets'
FOLD = 'dmitriigluzdov/casmi26-fold-safe-fpnet'
QUERY_MANIFEST = '6e186305b998e7a6fba5b71204730487cfdc9c57919574fc76d8694d1c14f950'
QUERY_PIN = '1bf6570d2684bd6f6c831daa08598503d892d75b3bc8dd6be4347e9c63370235'
C34_SEAL = '0f86122dec37ab6778d9f71f25107876cc11a1b7a59e7b95cf2e077f16bb0d26'
C34_LISTS = '365b28ec7bf3705f942fc412a4036b6f742eb9153bed1ad97feffa691ccd0e12'
DONOR_PIN = 'f5f6910a6fee804aaa77c94e8ff62192337f4a94932e54f2f9ec7e4968b4da83'
CELL_PIN = '78ff9a9406a3cbc306c871246e63217f52b2f8c4afaf7df6bff5717073756a5f'
HELPER_PIN = 'e3d6474361cb1082f64dcc0d64de90cddd7a23ba9458b118e0edd0c6f540e8b6'
BIT_PIN = 'c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677'
N_BITS = 10226
CHECKPOINTS = {
    'fpnet_0.pt': 'edccf479a2a2e53461a06bc5e1aee4341b22abb32302c4f6d2c45281000d742a',
    'fpnet_1.pt': '6f60a22b3c3b21aa48d47328bb9523bdf07cc004bfb72966e0f9713507c24f2e',
    'fpnet_fold0.pt': 'ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0',
}
ARRAY = 'e18057_c34_query_logits.npz'
SEAL = 'e18057_c34_query_logits_seal.json'


def digest(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def mounted(inputs, name, *namespaces):
    path, = (p for p in inputs.rglob(name) if all(n in p.parts for n in namespaces))
    return path


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Frozen C34 input differs: {path.name}')
    return path


def raw_fz_audit(archive, by_molecule, bits, chem):
    differences, errors_by_molecule = [], {}
    for mid, row in archive.items():
        values = []
        evidence = row['promotion_evidence']
        keys = row['pc_keys']
        if len(keys) > 25 or len(keys) != len(evidence) or set(keys) != set(evidence):
            raise ValueError('Unexpected native C34 candidate accounting')
        for key, smiles in zip(keys, row['pc'], strict=True):
            entry = evidence[key]
            if entry['smiles'] != smiles or not np.isfinite(entry['raw_fz']):
                raise ValueError('Native C34 raw score does not bind the same candidate')
            raw = chem.raw_fingerprint(smiles)
            if raw is None or len(raw) != chem.FP_RAW_BITS:
                raise ValueError('The released scorer did not featurize a native control')
            fz = float(raw[bits].astype(np.float32) @ by_molecule[mid])
            values.append(fz - entry['raw_fz'])
        if values:
            differences.extend(values)
            errors_by_molecule[mid] = dict(candidates=len(values), max_abs_error=max(map(abs, values)))
    if not differences or not np.isfinite(differences).all():
        raise ValueError('No usable paired native raw f.z scores')
    absolute = np.abs(differences)
    return dict(candidates=len(absolute), cases=len(errors_by_molecule),
                mean_signed_error=float(np.mean(differences)), mean_abs_error=float(absolute.mean()),
                p95_abs_error=float(np.quantile(absolute, .95)), max_abs_error=float(absolute.max()),
                per_molecule=errors_by_molecule,
                scope='CPU float32 versus archived GPU autocast, identical retained raw f.z inputs. '
                      'Published pc_fz includes popularity and is not used. This audit measures numerical drift.')


def capture(inputs, out):
    import time
    import torch
    from rdkit import rdBase

    started = time.monotonic()
    blind = mounted(inputs, 'blind_manifest.json', BLIND.split('/')[1])
    manifest = json.loads(checked(blind, QUERY_MANIFEST).read_bytes())
    if (manifest['molecules'], manifest['spectra'], manifest['with_collision_energy'],
        manifest['files']['test.parquet']) != (57, 201, 201, QUERY_PIN):
        raise ValueError('Unexpected frozen E18057 observations')
    queries = checked(blind.with_name('test.parquet'), QUERY_PIN)
    source = mounted(inputs, 'e180_confirm_seal.json', C34.split('/')[1])
    seal = json.loads(checked(source, C34_SEAL).read_bytes())
    if (seal['status'], seal['molecules'], seal['blind_manifest_sha256']) != ('sealed', 57, QUERY_MANIFEST):
        raise ValueError('The C34 archive does not bind these spectra')
    archive = json.loads(checked(source.with_name('pc_lists.json'), C34_LISTS).read_bytes())
    model_dir = mounted(inputs, 'fpnet_0.pt', ASSETS.split('/')[1], 'casmi26-v3-models').parent
    native = sorted(model_dir.glob('fpnet_*.pt'))
    if [p.name for p in native] != ['fpnet_0.pt', 'fpnet_1.pt']:
        raise ValueError('Expected exactly two checkpoints in the original C34 bank')
    fold = mounted(inputs, 'fpnet_fold0.pt', FOLD.split('/')[1])
    checkpoints = [checked(p, CHECKPOINTS[p.name]) for p in [*native, fold]]
    code = model_dir / 'code'
    for name, pin in V3_HASHES.items():
        checked(code / 'casmi' / name, pin)
    sys.path.insert(0, str(code))
    from casmi import chem, fpnet

    ordered_bits = mounted(inputs, 'fp_bits.npy', ASSETS.split('/')[1], 'casmi26-v2-pool')
    bits = np.load(checked(ordered_bits, BIT_PIN), allow_pickle=False)
    fold_bits = fold.with_name('fp_bits.npy')
    if (bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer)
            or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS or len(np.unique(bits)) != N_BITS
            or not np.array_equal(bits, np.load(fold_bits, allow_pickle=False))):
        raise ValueError('Cascade and Fold0 do not share the native ordered fingerprint indices')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the metric RDKit release')
    all_scans = pd.read_parquet(queries, columns=['molecule_id', 'adduct', 'collision_energy_ev'])
    groups = observations(queries, archive, chem)
    if (len(groups), len(all_scans), sum(map(len, groups.values()))) != (57, 201, 201):
        raise ValueError('Unexpected C34 scan coverage or acquisition cutoff')
    if ('[M+H]+' in set(all_scans.adduct) or any(not len(energy) for energy in all_scans.collision_energy_ev)):
        raise ValueError('The input must remain the original nonprotonated panel with measured energy')
    torch.set_num_threads(4)
    bank = fpnet.ModelBank(list(map(str, checkpoints)), device='cpu')
    if bank.nbits != N_BITS or any(model.nbits != N_BITS for model in bank.models):
        raise ValueError('A checkpoint has different selected raw fingerprint bits')
    ids = list(groups)
    by_molecule = {mid: molecule_logits(bank, scans) for mid, scans in groups.items()}
    logits = np.stack([by_molecule[mid] for mid in ids])
    if logits.shape != (57, N_BITS) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError('Incomplete native three-checkpoint logits')
    numerical = raw_fz_audit(archive, by_molecule, bits, chem)
    target_mass = np.asarray([archive[mid]['target'] for mid in ids], dtype=np.float64)
    np.savez_compressed(out / ARRAY, molecule_id=np.asarray(ids), logits=logits,
                        selected_raw_bits=bits, target_mass=target_mass)
    result = dict(status='sealed', device='cpu', cases=57, scans=201, vector_shape=list(logits.shape),
                  vector_dtype=str(logits.dtype), logits_sha256=digest(out / ARRAY),
                  source=dict(blind=BLIND, query_manifest_sha256=QUERY_MANIFEST, query_sha256=QUERY_PIN,
                              archive=C34, archive_seal_sha256=C34_SEAL, lists_sha256=C34_LISTS,
                              donor_notebook_sha256=DONOR_PIN, native_cell_sha256=CELL_PIN,
                              helper_sha256=HELPER_PIN, runtime_source_sha256=V3_HASHES,
                              ordered_bits_sha256=BIT_PIN, fold_ordered_bits_sha256=digest(fold_bits),
                              checkpoints=CHECKPOINTS),
                  policy='Native C34 measured adducts and collision energies in original row order, '
                         'at most sixteen scans, separate polarity merges and native A/B plus half Fold0 scaling.',
                  c34_raw_fz_audit=numerical, torch=torch.__version__, rdkit=rdBase.rdkitVersion,
                  elapsed_seconds=time.monotonic()-started)
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def literals(text, *names):
    values = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(text).body
              if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) in names}
    if set(values) != set(names):
        raise ValueError('The expected source definitions are missing')
    return values


def function(text, name):
    node, = (node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(text, node)


def build(donor, out):
    reference = json.loads((ROOT / 'data/references/075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
    if (reference['gpu']['status'], reference['gpu']['ref'], reference['gpu']['source_sha256'],
        reference['gpu']['seal_sha256'], reference['frozen_queries']) != ('COMPLETE', C34, DONOR_PIN, C34_SEAL, BLIND):
        raise ValueError('The C34 donor or blind source does not match the run receipt')
    book = json.loads(checked(donor, DONOR_PIN).read_bytes())
    wrapper = literals(''.join(book['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = zlib.decompress(base64.b64decode(wrapper['FROZEN_B64']))
    if sha256(inner).hexdigest() != wrapper['FROZEN_SHA256']:
        raise ValueError('The native notebook was not extracted intact')
    cell = ''.join(json.loads(inner)['cells'][34]['source'])
    native = function(literals(cell, 'CORE')['CORE'], 'molecule_logits')
    if sha256(cell.encode()).hexdigest() != CELL_PIN or sha256(native.encode()).hexdigest() != HELPER_PIN:
        raise ValueError('Unexpected native C34 cell or molecular aggregation helper')
    original_score = (HERE.parent / 'virtual_np/score.py').read_text()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('BLIND', 'C34', 'ASSETS', 'FOLD', 'QUERY_MANIFEST', 'QUERY_PIN', 'C34_SEAL', 'C34_LISTS',
             'DONOR_PIN', 'CELL_PIN', 'HELPER_PIN', 'BIT_PIN', 'N_BITS', 'CHECKPOINTS', 'ARRAY', 'SEAL')
    constants = ({name: globals()[name] for name in names}
                 | literals(original_score, 'SPECTRUM_FIELDS', 'V3_HASHES'))
    program = '\n\n'.join((
        'from hashlib import file_digest\nimport json,subprocess,sys\nfrom pathlib import Path\n'
        'inputs = Path("/kaggle/input")\nwork = Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        'import numpy as np\nimport pandas as pd',
        '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
        *(getsource(f) for f in (digest, mounted, checked, raw_fz_audit, capture)),
        function(original_score, 'observations'), native, 'capture(inputs, work)\n',
    ))
    compile(program, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(program)
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    dataset_sources=[ASSETS, FOLD, common['WHEEL']],
                    kernel_sources=[BLIND, C34], competition_sources=[], docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(program.encode()).hexdigest()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--donor', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(build(**vars(cli.parse_args())))
