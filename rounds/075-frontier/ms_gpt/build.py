"""Package the anonymous MS-GPT comparison for a private, disconnected Kaggle T4."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib

HERE = Path(__file__).resolve().parent
ASSETS = "flyfish666/casmi26-ms-gpt-20261031-public-assets"
MANIFEST_SHA = "bbadf84786bd6258f521286e61690ddacfa13bfd1f2725b264d911b09643bcc8"
REVISION = "ec032f87dcaa54c6380176c2f959e11335440ae5"
FORMULA_SEAL_SHA = "c322aa7d7852c81669b9102e2e802244113071e67f1833289294f828b4ebf29e"
SLUG = "enveda-whuf-four-msgpt-v2"
OWNER = "zhuating"


def build(blind, author, manifest, out):
    if sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Public mirror manifest changed")
    published = json.loads(manifest.read_bytes())
    if published["msgpt_revision"] != REVISION:
        raise ValueError("Unexpected MS-GPT revision")
    paths = ["configs/mlm_pretraining.yaml", "density_calibration/mist_official/canonical_band.json"]
    paths.extend(str(path.relative_to(author)) for path in (author / "src/ms_gpt").rglob("*.py"))
    if len(paths) < 30:
        raise ValueError("The review copy of the source is incomplete")
    for name in paths:
        source_bytes = (author / name).read_bytes().replace(b"\r\n", b"\n")
        acceptable = {sha256(data).hexdigest() for data in
                      (source_bytes, source_bytes.replace(b"\n", b"\r\n"))}
        if published["files"]["msgpt-source/" + name]["sha256"] not in acceptable:
            raise ValueError("Kaggle mirror differs from reviewed author code: " + name)
    files = {name: (blind / name).read_bytes() for name in
             ("anonymous_spectra.json", "formula_ranks.json", "formula_seal.json")}
    if sha256(files["formula_seal.json"]).hexdigest() != FORMULA_SEAL_SHA:
        raise ValueError("Expected the previous MARLIN experiment's fixed blind spectra and formula proposals")
    frontier = HERE.parent
    subset = run_path(str(frontier / "pure_isolates/build_positive.py"))["code_subset"]
    files.update({
        "predict.py": (HERE / "predict.py").read_bytes(),
        "formula_blind.py": (frontier / "pure_isolates/formula_blind.py").read_bytes(),
        "metric_keys.py": subset(frontier / "virtual_np/c39_request_cache.py", {"identity_function"}),
    })
    blobs = {name: (base64.b64encode(zlib.compress(data, 9)), sha256(data).hexdigest()) for name, data in files.items()}
    source = f"""import base64, hashlib, json, os, subprocess, sys, tempfile, zlib
from pathlib import Path

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

inputs = Path('/kaggle/input')
manifest, = (p for p in inputs.rglob('manifest.json') if {ASSETS.split("/")[-1]!r} in p.parts)
if digest(manifest) != {MANIFEST_SHA!r}:
    raise ValueError('Incorrect public assets manifest')
assets = manifest.parent
audit = json.loads(manifest.read_bytes())['files']
for name, info in audit.items():
    if name.startswith(('models/', 'msgpt-source/', 'wheels/')):
        path = assets / name
        if path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
            raise ValueError('Incorrect public asset: ' + name)
wheels = sorted((assets / 'wheels').glob('*.whl'))
wheel, = (p for p in inputs.rglob('rdkit-2026.3.3-*.whl')
          if 'rdkit-2026-3-3-wheel' in p.parts and f'cp{{sys.version_info.major}}{{sys.version_info.minor}}' in p.name)
wheels.append(wheel)
with tempfile.TemporaryDirectory() as d:
    temp = Path(d)
    for name, (blob, want) in {blobs!r}.items():
        path = temp / name
        path.write_bytes(zlib.decompress(base64.b64decode(blob)))
        if digest(path) != want:
            raise ValueError('Incorrect experiment source: ' + name)
    site = temp / 'site'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                    '--no-index', '--no-deps', '--target', str(site), *map(str, wheels)], check=True)
    env = {{**os.environ, 'PIP_NO_INDEX': '1', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
           'PYTHONPATH': os.pathsep.join(map(str, (site, assets / 'msgpt-source/src', temp)))}}
    subprocess.run([
        sys.executable, '-c',
        'from pathlib import Path; import sys; from predict import run; run(*map(Path,sys.argv[1:]))',
        str(assets), str(temp), '/kaggle/working',
    ], env=env, check=True)
"""
    compile(source, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    image = run_path(str(frontier / "whuf_pilot/build_assets.py"))["IMAGE"]
    metadata = dict(
        id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=True, enable_internet=False,
        machine_shape="NvidiaTeslaT4", docker_image=image,
        dataset_sources=[ASSETS + "/1", "metric/rdkit-2026-3-3-wheel/1"],
        kernel_sources=[], competition_sources=[],
    )
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("blind", "author", "manifest", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.blind, args.author, args.manifest, args.out)
