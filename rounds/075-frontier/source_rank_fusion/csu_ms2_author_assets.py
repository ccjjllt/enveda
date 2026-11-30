"""Seal the public CSU-MS2 weights after exercising the author inference on Kaggle CPU."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path


COMMIT = 'fcfc861e4ae576ed6ebce9b5368ff61cd60a0560'
REPO = 'https://raw.githubusercontent.com/tingxiecsu/CSU-MS2/' + COMMIT + '/'
QTOF_COMMIT = '0084a09e47a111566582316f5b6341b34d5e11e1'
QTOF_REPO = 'https://raw.githubusercontent.com/tingxiecsu/CSU-MS2/' + QTOF_COMMIT + '/'
SLUG = 'enveda-075-csu-ms2-author-cpu'
SEAL = 'csu_ms2_author_cpu_seal.json'
ARCHIVE = 'csu_ms2_author_assets.tar'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
SOURCE = {
    'infer.py': ('309af430b709fb7a90b4415014c5cc4177805472', 4587),
    'CSU-MS2/model.py': ('55bc2e4bbe0eb32776d88dc164aaca8b9ae62d0d', 11109),
    'CSU-MS2/dataloader/dataset_wrapper.py': ('f6e5889a1ffda9e3c144c4e696ff5429688b71b9', 14288),
    'CSU-MS2/nn_utils/__init__.py': ('3b65f3b652784e231d255c9de92c5bfd55045bed', 58),
    'CSU-MS2/nn_utils/nn_utils.py': ('347fab431c30f6e2d79d53f6e91159a29798262e', 2860),
    'CSU-MS2/nn_utils/transformer_layers.py': ('bbfb2e997526738b8b79816d1d73d450e5eeacda', 28178),
}
QTOF_SOURCE = {
    'legacy/CSU-MS2/model.py': ('a79dab2fb5c9b37b4dac5413110ffc98e09b2b53', 11110),
    'legacy/CSU-MS2/dataloader/dataset_wrapper.py': ('c2e959939629c70e8e0d4c780f43e9d99a7d736e', 14288),
}
MODELS = {
    'hcd/high': ('3500eaa4d717068130333ef7894cb7312063487c', 552, '8cf9b22ea9fd447045a86e39bc58dd214328b588', 21327230),
    'hcd/low': ('335b7f5309a3b82455fab2c024705d560d554eb0', 551, '20fe6b525731552484a06167af8c8939f5380454', 21327230),
    'hcd/median': ('d73165b813d705a95970efa0c529bab5f8506fd7', 551, '25e26ec125e176e73dfd6b6506971af49664179f', 21327230),
    'qtof/high': ('02e0f11fcbd4f8848255b60242c22e79b98f678d', 812, '81b92fbfce22b349021c40b513fe06e0fccdaf92', 21324862),
    'qtof/low': ('c1d9c8ca609d6ee2050348318fd88d621c52e840', 808, 'e94873d6f28dadbcf3274c40ed10cb12315ee710', 21324862),
    'qtof/median': ('2a1ea629a2ecc491ba33adbb829b7f3237ea27cc', 808, '8eea2f5c61e2198d426ee8287f909f9d639fa39d', 21324862),
}
WHEEL = 'torch_geometric-2.5.1-py3-none-any.whl'
WHEEL_ROOT = 'https://files.pythonhosted.org/packages/c6/52/1230fbcdfa27a75211b0e6d40feade0bceb793ec57e5cbd5ecf460af2652/'
WHEEL_SHA256 = '8dcdc67a7541c1fd3d6939efa4b302029cb30301fea7bd5b4a240f95a85a4810'
WHEEL_BYTES = 1097606
RDKIT = 'rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl'
RDKIT_ROOT = 'https://files.pythonhosted.org/packages/6f/ec/550313f340b10501e72e69faf7a04223f99e4877c1cab7972eb3fbac3617/'
RDKIT_SHA256 = 'c69a40ad52a2489cf592d55b41f5f6fa482f028341c038f3ed7d6b46834d1d3d'
RDKIT_BYTES = 37188323


def get(path, url, size, expected, git_blob):
    from hashlib import sha1, sha256
    from time import sleep
    from urllib.error import URLError
    from urllib.request import urlopen

    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        digest = sha1(f'blob {size}\0'.encode(), usedforsecurity=False) if git_blob else sha256()
        content = sha256()
        received = 0
        try:
            with urlopen(url, timeout=45) as response, path.open('wb') as output:
                for blob in iter(lambda: response.read(1024 * 1024), b''):
                    received += len(blob)
                    if received > size:
                        raise ValueError(f'Unexpected asset length for {path.name}')
                    digest.update(blob)
                    content.update(blob)
                    output.write(blob)
            if (received, digest.hexdigest()) != (size, expected):
                raise ValueError(f'Exact asset pin mismatched for {path.name}')
            return dict(bytes=received, sha256=content.hexdigest(), **({'git_blob_sha1': expected} if git_blob else {}))
        except (URLError, TimeoutError, OSError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def files():
    paths = SOURCE | QTOF_SOURCE
    for family_energy, (config_pin, config_size, model_pin, model_size) in MODELS.items():
        family, energy = family_energy.split('/')
        prefix = f'model/{family}_model/{energy}_energy/checkpoints/'
        paths[prefix + 'config.yaml'] = config_pin, config_size
        paths[prefix + 'model.pth'] = model_pin, model_size
    return paths


def author_inference(root, family):
    import ast
    from importlib.util import module_from_spec, spec_from_file_location
    import sys
    from types import ModuleType

    import numpy as np
    from rdkit import Chem
    from rdkit.Chem.rdchem import BondType
    import torch
    from torch_geometric.data import Data

    module_root = root / 'CSU-MS2'
    family_root = root / 'legacy/CSU-MS2' if family == 'qtof' else module_root
    # The public package folder differs from the original training import aliases.
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))
    for name in ('ConSS', 'dataloader'):
        package = ModuleType(name)
        package.__path__ = [str(family_root if name == 'ConSS' else family_root / name)]
        sys.modules[name] = package
    model_spec = spec_from_file_location('ConSS.model', family_root / 'model.py')
    model = module_from_spec(model_spec)
    sys.modules[model.__name__] = model
    model_spec.loader.exec_module(model)

    path = family_root / 'dataloader/dataset_wrapper.py'
    tree = ast.parse(path.read_bytes())
    constants = {'ATOM_LIST', 'CHIRALITY_LIST', 'HYBRID_TYPE', 'VALENCE_LIST', 'DRGREE_LIST', 'BOND_LIST', 'BONDDIR_LIST'}
    body = [node for node in tree.body if (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants)
            or isinstance(node, ast.FunctionDef) and node.name == 'MolToGraph']
    if len(body) != len(constants) + 1:
        raise ValueError('Authenticated author graph wrapper layout differs')
    graph = ModuleType('dataloader.dataset_wrapper')
    graph.__dict__.update(Chem=Chem, BT=BondType, torch=torch, np=np, Data=Data)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), graph.__dict__)
    sys.modules[graph.__name__] = graph
    spec = spec_from_file_location('csu_author_infer', root / 'infer.py')
    inference = module_from_spec(spec)
    spec.loader.exec_module(inference)
    return inference


def prove(out, ref):
    from hashlib import file_digest
    from importlib.metadata import PackageNotFoundError, version
    import os
    import platform
    import subprocess
    import sys
    import tarfile
    from tempfile import TemporaryDirectory
    from time import monotonic
    from types import SimpleNamespace

    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    if sys.version_info[:2] != (3, 12) or platform.machine() != 'x86_64':
        raise RuntimeError('Expected the confirmed Kaggle CPU interpreter for the pinned RDKit wheel')
    start = monotonic()

    def sha(path):
        with path.open('rb') as stream:
            return file_digest(stream, 'sha256').hexdigest()

    with TemporaryDirectory(prefix='enveda-csu-ms2-') as temporary:
        work = Path(temporary)
        assets = work / 'assets'
        sources = {name: get(assets / name, (QTOF_REPO + name.removeprefix('legacy/')
                        if name in QTOF_SOURCE else REPO + name), size, git_sha, True)
                   for name, (git_sha, size) in files().items()}
        print(f'Pinned author blobs acquired: {len(sources)}', flush=True)
        dependency_wheels = (
            ('torch-geometric', '2.5.1', WHEEL, WHEEL_ROOT, WHEEL_BYTES, WHEEL_SHA256),
            ('rdkit', '2026.3.3', RDKIT, RDKIT_ROOT, RDKIT_BYTES, RDKIT_SHA256),
        )
        target = work / 'packages'
        sys.path.insert(0, str(target))
        for name, required, filename, origin, size, pin in dependency_wheels:
            # Store the two authenticated wheels for subsequent offline reproduction.
            wheel = assets / 'wheels' / filename
            sources['wheels/' + filename] = get(wheel, origin + filename, size, pin, False)
            try:
                installed = version(name)
            except PackageNotFoundError:
                installed = ''
            if installed == required:
                continue
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--target',
                            str(target), str(wheel)], check=True, timeout=120)
        import numpy as np
        from rdkit import rdBase
        import torch
        import torch_geometric
        import yaml

        if torch.cuda.is_available() or torch_geometric.__version__ != '2.5.1' or rdBase.rdkitVersion != '2026.03.3':
            raise RuntimeError('Expected CPU and the pinned PyG and RDKit versions')
        torch.set_num_threads(2)
        engines = {family: author_inference(assets, family) for family in ('hcd', 'qtof')}
        scans = [SimpleNamespace(mz=np.array(mz), intensities=np.array(signal)) for mz, signal in (
            ([52.07, 66.02, 85.03, 122.04], [.3, .6, 1.0, .25]),
            ([44.02, 68.03, 79.05, 92.03, 104.09], [.4, .2, .34, .8, 1.0]))]
        molecules = ['CC(=O)Oc1ccccc1C(=O)O', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O']
        checks = {}
        for name in MODELS:
            family, energy = name.split('/')
            api = engines[family]
            checkpoint = assets / f'model/{family}_model/{energy}_energy/checkpoints'
            with (checkpoint / 'config.yaml').open() as stream:
                config = yaml.safe_load(stream)
            runner = api.ModelInference.__new__(api.ModelInference)
            runner.device = torch.device('cpu')
            runner.config = config
            runner.model = api.ModelCLR(**config['model_config']).to(runner.device)
            state = torch.load(checkpoint / 'model.pth', map_location='cpu', weights_only=True)
            if not isinstance(state, dict) or not state or not all(isinstance(x, torch.Tensor) for x in state.values()):
                raise ValueError(f'Expected tensor-only author model weights for {name}')
            runner.model.load_state_dict(state, strict=True)
            runner.model.eval()
            spectra = runner.ms2_encode(scans)
            structures = runner.smiles_encode(molecules)
            scores = runner.get_cos_distance(spectra, structures)
            for vectors in (spectra, structures):
                if (vectors.shape != (2, 256) or not torch.isfinite(vectors).all()
                        or not torch.allclose(vectors.norm(dim=-1), torch.ones(2), atol=1e-5)):
                    raise ValueError(f'Unexpected author embedding output for {name}')
            if (scores.shape != (2, 2) or not torch.isfinite(scores).all()
                    or torch.equal(spectra[0], spectra[1]) or torch.equal(structures[0], structures[1])):
                raise ValueError(f'Unexpected or invariant author cosine output for {name}')
            checks[name] = dict(tensor_keys=len(state), spectrum_shape=list(spectra.shape),
                                structure_shape=list(structures.shape), scores=scores.tolist(),
                                author_code_commit=QTOF_COMMIT if family == 'qtof' else COMMIT)
            print(f'CPU embedding OK: {name}', flush=True)

        path = out / ARCHIVE
        with tarfile.open(path, 'w') as bundle:
            for name in sorted(sources):
                bundle.add(assets / name, arcname=name, recursive=False)
        report = dict(status='verified', ref=ref, commit=COMMIT, qtof_commit=QTOF_COMMIT, device='CPU', no_competition_inputs=True,
                      no_external_spectra=True, no_labels=True, competition_submission=False, sources=sources,
                      archive={'filename': ARCHIVE, 'sha256': sha(path), 'bytes': path.stat().st_size},
                      checked=checks, environment=dict(python=platform.python_version(), torch=torch.__version__,
                      rdkit=rdBase.rdkitVersion, pyg=torch_geometric.__version__, numpy=np.__version__),
                      elapsed_s=monotonic() - start)
        (out / SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def build(out, owner):
    ref = f'{owner}/{SLUG}/3'
    declaration = {key: globals()[key] for key in ('COMMIT', 'REPO', 'QTOF_COMMIT', 'QTOF_REPO', 'SEAL', 'ARCHIVE',
                                                   'SOURCE', 'QTOF_SOURCE', 'MODELS',
                                                   'WHEEL', 'WHEEL_ROOT', 'WHEEL_SHA256', 'WHEEL_BYTES',
                                                   'RDKIT', 'RDKIT_ROOT', 'RDKIT_SHA256', 'RDKIT_BYTES')}
    runtime = '\n\n'.join(('import json\nfrom pathlib import Path', '\n'.join(f'{k}={v!r}' for k, v in declaration.items()),
                           *(getsource(fn) for fn in (get, files, author_inference, prove)),
                           f'prove(Path("/kaggle/working"), {ref!r})\n'))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, dataset_sources=[], kernel_sources=[],
                competition_sources=[], docker_image=IMAGE)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    metadata = json.dumps(meta, indent=2) + '\n'
    (out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=ref, commit=COMMIT, qtof_commit=QTOF_COMMIT, files=files(), outputs=[SEAL, ARCHIVE],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(metadata.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=('zhuating', 'qingyu1232'), default='zhuating')
    print(json.dumps(build(**vars(parser.parse_args()))))
