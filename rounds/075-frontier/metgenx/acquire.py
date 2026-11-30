"""Acquire only the author's MassSpecGym MetGenX assets and check CPU candidate likelihoods."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import zlib


SLUG = 'enveda-075-metgenx-msg-author-cpu-assets'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
RECORD = 'https://zenodo.org/records/18907370'
ZIP_URL = 'https://zenodo.org/api/records/18907370/files/MetGenX.zip/content'
ZIP_BYTES = 1265197262
PUBLISHER_MD5 = '9a0fca70f5e8350a273e4280d50facb2'
COMMIT = '89dbcb02b44c71b61a54925bb619aa865ea50907'
SOURCE = 'https://github.com/ZhuMetLab/MetGenX/tree/' + COMMIT
RAW = 'https://raw.githubusercontent.com/ZhuMetLab/MetGenX/' + COMMIT + '/'
MSG = 'MassSpecGym/MassSpecGym_weights/'
GEN = MSG + 'results_weights/generation/'
W2V = MSG + 'results_weights/word2vec/'
# Exact local-header offset, compressed length, plain length and CRC from the remote ZIP directory.
MEMBERS = {
    MSG + 'Finetuning/MetGenX.ckpt': (177664383, 105389325, 125098850, 0xe9dd277c),
    GEN + 'config.json': (493813801, 329, 705, 0x61407198),
    GEN + 'config_generation.json': (493814575, 151, 260, 0xed6bfaca),
    GEN + 'Convert_dict.dict': (493814837, 147, 219, 0x7d25772d),
    GEN + 'Fingerprints.tsv': (493815090, 268798, 641154, 0xf9bfdce5),
    GEN + 'vocab.txt': (494083993, 529, 1005, 0xd5f25358),
    W2V + 'SpecEmbed_model': (504051700, 180135, 789249, 0x73fb8077),
    W2V + 'SpecEmbed_model.syn1neg.npy': (504231937, 44767178, 48255104, 0x237d758),
    W2V + 'SpecEmbed_model.wv.vectors.npy': (548999229, 44824167, 48255104, 0x2713d28a),
}
SOURCE_PINS = {
    'LICENSE.md': '40afb0570049e143a1ca754d19172bfeecdfe256f0339a2862d902ef771d80e8',
    'Model/BART/BART.py': '4c64f927cfdbac4e09f69699d5197d6bd13a1cb04fded974f4dc31558d73d303',
    'Model/BART/BART_transformer.py': '1ac476441234ad65dff9b93bb19b43e5572ca6658c91dfa83ea0d6c195dfb0bc',
    'Model/BART/base.py': '3a0ffd93311d61082af521941e268291ff606b8a038d881efd08b4f624d5a2ae',
    'Model/BART/Generation.py': 'dfec739aba5016db195f4457d6439b24eddb2092c9b26c3ef9f21b4f0e7db9bd',
    'Model/Configs/config.py': '64665491c87e1299b6e126057adf5065b42ab8863e1171f891940f73c6e8bb12',
    'Model/datasets/Tokenizer.py': '72efe473029aa4b3ab7cecf38116b124d3a5faa532726a306b57f0c4b1f76699',
    'Model/datasets/Vocabulary.py': '68208d241148a30bdeb4d569492306be677738f599708f4e56a9c2962e5f97be',
    'Model/datasets/ProcessingFormula.py': '681414818d939bd63c64b52306c9745255ef401d23d4bc19a75d0befad0c69af',
    'TemplateSearch/Embedding.py': '66a2b89f7831b41af5338d06721582d46851f1424d6690420b7e44129a2c02dd',
    'Model/MassSpecGym/BART.py': '6d8e4b087799cff3febe8be9c33872ef7c8dd67d5faa79b1a56f6cef34aec361',
}
PYTHON_URL = ('https://github.com/astral-sh/python-build-standalone/releases/download/20261124/'
              'cpython-3.11.18%2B20261124-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz')
PYTHON_PIN = 'd873f435e58d396a18858d4f52a335f1abe8cea385cb9d411ec511f958249d54'
TORCH_NAME = 'torch-2.4.1+cpu-cp311-cp311-linux_x86_64.whl'
TORCH_URL = 'https://download-r2.pytorch.org/whl/cpu/' + TORCH_NAME.replace('+', '%2B')
TORCH_PIN = '2b03e20f37557d211d14e3fb3f71709325336402db132a1e0dd8b47392185baf'
REQS = ('torch==2.4.1+cpu', 'transformers==4.42.3', 'pytorch-lightning==2.2.5',
        'torchmetrics==1.4.0.post0', 'numpy==1.26.4', 'scipy==1.12.0',
        'pandas==2.2.3', 'gensim==4.3.2', 'rdkit==2023.9.5', 'six==1.16.0',
        'more-itertools==10.5.0', 'setuptools==75.8.2')
SEAL = 'metgenx_msg_assets_manifest.json'


def digest(path):
    value = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return dict(bytes=path.stat().st_size, sha256=value.hexdigest())


def response(url, *, span=None):
    headers = {'User-Agent': 'Enveda private research asset acquisition'}
    if span is not None:
        offset, length = span
        end = offset + length - 1
        headers['Range'] = f'bytes={offset}-{end}'
    result = urlopen(Request(url, headers=headers), timeout=150)
    if span is not None and (result.status != 206 or result.headers.get('Content-Range') != f'bytes {offset}-{end}/{ZIP_BYTES}'):
        result.close()
        raise ValueError(f'Expected bounded publisher byte range for offset {offset}')
    return result


def fetch(url, dest, pin):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with response(url) as connection, dest.open('wb') as stream:
        for block in iter(lambda: connection.read(1 << 20), b''):
            stream.write(block)
    if digest(dest)['sha256'] != pin:
        raise ValueError(f'Changed pinned source or environment asset {dest.name}')


def extract_member(name, entry, dest):
    offset, compressed, size, crc = entry
    with response(ZIP_URL, span=(offset, 30)) as source:
        magic, _, flags, compression, _, _, stored_crc, stored_compressed, stored_plain, name_len, extra_len = (
            struct.unpack('<4s5H3I2H', source.read()))
    if (magic != b'PK\x03\x04' or flags not in (0, 2048) or compression != 8
            or (stored_crc, stored_compressed, stored_plain) != (crc, compressed, size)
            or name_len != len(name.encode())):
        raise ValueError(f'Changed publisher ZIP header for {name}')
    payload_start = offset + 30 + name_len + extra_len
    with response(ZIP_URL, span=(offset + 30, name_len)) as source:
        if source.read().decode() != name:
            raise ValueError(f'Changed publisher ZIP member name for {name}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dec = zlib.decompressobj(-zlib.MAX_WBITS)
    seen, plain, file_crc = 0, 0, 0
    with response(ZIP_URL, span=(payload_start, compressed)) as source, dest.open('wb') as stream:
        for block in iter(lambda: source.read(1 << 20), b''):
            seen += len(block)
            data = dec.decompress(block)
            plain += len(data)
            if plain > size:
                raise ValueError(f'ZIP member expands past its expected size for {name}')
            file_crc = zlib.crc32(data, file_crc)
            stream.write(data)
        final = dec.flush()
        plain += len(final)
        file_crc = zlib.crc32(final, file_crc)
        stream.write(final)
    if not dec.eof or dec.unused_data or (seen, plain, file_crc) != (compressed, size, crc):
        raise ValueError(f'Publisher ZIP bytes or CRC changed for {name}')


def load_tensor_state(checkpoint):
    import pickle
    from types import ModuleType

    import torch

    omitted = set()

    class TrainingMetadata:
        def __init__(self, *args, **kwargs):
            pass

    class CheckpointUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'massspecgym' or module.startswith('massspecgym.'):
                omitted.add(f'{module}.{name}')
                return TrainingMetadata
            return super().find_class(module, name)

    loader = ModuleType('metgenx_checkpoint_pickle')
    loader.Unpickler = CheckpointUnpickler
    loader.load = pickle.load
    checkpoint_data = torch.load(checkpoint, map_location='cpu', weights_only=False, pickle_module=loader)
    state = checkpoint_data['state_dict']
    if not isinstance(state, dict) or not state or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise ValueError('The author checkpoint does not have the expected tensor state')
    return state, sorted(omitted)


def smoke(root):
    sys.path.insert(0, str(root / 'source'))
    import numpy as np
    import torch
    from gensim.models import Word2Vec
    from Model.BART.BART import BARTModel
    from Model.Configs.config import Config
    from Model.datasets.Tokenizer import SMILESTokenizer
    from Model.datasets.Vocabulary import Vocabulary

    torch.set_num_threads(2)
    assets = root / 'members'
    gen = assets / GEN
    config_path = gen / 'config.json'
    if digest(config_path)['sha256'] != '8ebcd5fe7c5cc045d81e06c7937c1ff28461b476a1b7937264591d9d1ba03f28':
        raise ValueError('The audited MSG architecture config changed')
    config = Config.from_json_file(str(config_path))
    if (config.n_fingerprint, config.n_elements, config.vocab_size, config.pretrained_weights) != (3878, 10, 120, None):
        raise ValueError('Unexpected MSG code/weights contract')
    vocab = Vocabulary(special_tokens=['<bos>', '<eos>'])
    vocab.Load_vocab(str(gen / 'vocab.txt'))
    conversion = np.load(gen / 'Convert_dict.dict', allow_pickle=True)
    tokenizer = SMILESTokenizer(vocab=vocab, hydrate=True, Convert_dict=conversion)
    w2v = Word2Vec.load(str(assets / W2V / 'SpecEmbed_model'))
    model = BARTModel(model_config=config, use_pretrained=False, use_formula=True).eval()
    state, omitted = load_tensor_state(assets / MSG / 'Finetuning/MetGenX.ckpt')
    model.load_state_dict(state, strict=True)
    forms = torch.ones((1, 2, config.n_elements))
    fp = torch.zeros((1, 2, config.n_fingerprint))
    fp[0, 0, 7] = fp[0, 1, 12] = 1
    inputs = dict(FP_vec=fp, form_vec=forms, diff_form_vec=torch.zeros_like(forms),
                  num_peaks=torch.tensor([[2]]), score=torch.tensor([[0.80, 0.60]]))
    samples = ['CCO', 'COC']
    with torch.inference_mode():
        memory, mask = model.encoder(inputs)
        if memory.ndim == 2:
            memory = memory.unsqueeze(1)
        scores = []
        for tokens in tokenizer.tokenize_smiles(samples):
            prefix = tokenizer.tokens_to_ids([['<bos>'] + tokens[:-1]])[0]
            if not prefix or max(prefix) >= config.vocab_size or vocab.unk_idx in prefix:
                raise ValueError('Unexpected synthetic candidate token IDs')
            ids = torch.tensor([prefix])
            trace = model.decoder(memory, ids, mask)[0]
            logits = torch.log_softmax(model.lm_head(trace), dim=-1)
            actual = logits[0, torch.arange(len(prefix)), torch.tensor(prefix[1:] + [config.eos_token_id])]
            scores.append(float(actual.mean()))
    if (len(scores) != 2 or not np.isfinite(scores).all() or scores[0] == scores[1]
            or not w2v.wv.vector_size or not len(w2v.wv)):
        raise ValueError('MSG candidate-likelihood CPU smoke did not produce finite distinct outputs')
    return dict(device='cpu', torch=torch.__version__, architecture_state_keys=len(state), candidates=samples,
                unused_training_metadata=omitted,
                score_mean_log_likelihood=scores, word2vec_size=len(w2v.wv),
                word2vec_vector_size=w2v.wv.vector_size, template_inputs='two synthetic fingerprint/formula observations',
                packages={p: importlib.metadata.version(p.split('==')[0]) for p in REQS})


def acquire(out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='metgenx-msg-', dir=out) as tmp:
        root = Path(tmp)
        for name, entry in MEMBERS.items():
            dest = root / 'members' / name
            extract_member(name, entry, dest)
        for name, pin in SOURCE_PINS.items():
            fetch(RAW + name, root / 'source' / name, pin)
        python_tar = root / 'metgenx_msg_python311.tar.gz'
        fetch(PYTHON_URL, python_tar, PYTHON_PIN)
        with tarfile.open(python_tar) as archive:
            archive.extractall(root, filter='data')
        python = root / 'python/bin/python3.11'
        wheelhouse = root / 'wheelhouse'
        wheelhouse.mkdir()
        fetch(TORCH_URL, wheelhouse / TORCH_NAME, TORCH_PIN)
        subprocess.run([str(python), '-m', 'pip', 'download', '--only-binary=:all:', '--find-links',
                        str(wheelhouse), '--dest', str(wheelhouse), *REQS], check=True)
        subprocess.run([str(python), '-m', 'pip', 'install', '--no-index', '--find-links',
                        str(wheelhouse), *REQS], check=True)
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2')
        report = subprocess.check_output([str(python), str(Path(__file__).resolve()), 'smoke', '--out', str(root)],
                                         env=env, text=True)
        proof = json.loads(report.splitlines()[-1])
        if proof['device'] != 'cpu' or proof['torch'] != '2.4.1+cpu':
            raise ValueError('Unexpected author smoke runtime')
        paths = [root / 'members' / p for p in MEMBERS] + [root / 'source' / p for p in SOURCE_PINS]
        members = {str(p.relative_to(root)): digest(p) for p in paths}
        wheels = {p.name: digest(p) for p in sorted(wheelhouse.glob('*.whl'))}
        for filename, paths_to_pack in (
                ('metgenx_msg_author_members.tar', paths),
                ('metgenx_msg_wheelhouse.tar', sorted(wheelhouse.glob('*.whl')))):
            with tarfile.open(out / filename, 'w') as archive:
                for p in paths_to_pack:
                    archive.add(p, arcname=p.relative_to(root))
        python_tar.replace(out / python_tar.name)
        files = {p.name: digest(p) for p in out.glob('metgenx_msg_*.tar*')}
        seal = dict(status='sealed', zenodo=RECORD, publisher_archive_bytes=ZIP_BYTES,
                    publisher_archive_md5_metadata_only=PUBLISHER_MD5, full_zip_acquired=False,
                    publisher_archive_access='pinned HTTP 206 member ranges; ZIP CRC plus computed SHA256',
                    source=SOURCE, code_license='CC-BY-NC-ND-4.0',
                    weight_license='No license field exposed in the Zenodo metadata; private research only',
                    private_research=True, competition_submission=False, default_nist_members_acquired=False,
                    training_claim='Author MassSpecGym retrieval checkpoint; no template dataset mounted',
                    members=members, wheels=wheels, proof=proof, files=files)
        (out / SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
        print(json.dumps(proof, allow_nan=False), flush=True)


def package(out):
    source = Path(__file__).read_bytes()
    compile(source, str(out / 'run.py'), 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_bytes(source)
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_tpu=False,
                    enable_internet=True, competition_sources=[], dataset_sources=[], kernel_sources=[],
                    docker_image=IMAGE)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(id=metadata['id'], runtime_sha256=sha256(source).hexdigest(), seal=SEAL,
                members=len(MEMBERS), source_files=len(SOURCE_PINS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('package', 'acquire', 'smoke'), nargs='?', default='acquire')
    parser.add_argument('--out', type=Path, default=Path('/kaggle/working'))
    args = parser.parse_args()
    if args.stage == 'acquire':
        acquire(args.out)
    elif args.stage == 'smoke':
        print(json.dumps(smoke(args.out), allow_nan=False))
    else:
        print(json.dumps(package(args.out)))
