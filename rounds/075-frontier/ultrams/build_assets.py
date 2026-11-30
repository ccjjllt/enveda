"""Package a private Kaggle download and byte verification of the author UltraMS assets."""

import argparse
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OWNER = "jiyujia"
SLUG = "enveda-075-ultrams-open-assets"
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
ASSET_DIR = "ultrams_open_assets"
SEAL = "ultrams_open_assets_seal.json"
GITHUB_REPO = "https://github.com/Dsadd4/UltraMS"
GITHUB_COMMIT = "b96fa822bf3eb76b1a1fba2d8968f3e77b224b77"
GITHUB_TREE = "57377fd0fc2b418041826d3d4a5d81c7edf77022"
CORE_REVISION = "c61d7a0f878a57549abd5a35e10c7964cc8cccea"
HEAD_REVISION = "a3260593308fe502d2da3a5644c1a552a3ad03f6"
CHEM_REVISION = "f5c45f44d3061f0346888f5c09db17ec1146d29d"
CORE_REPO = "https://huggingface.co/dsadd4/UltraMS-Unsupervised"
HEAD_REPO = "https://huggingface.co/datasets/dsadd4/UltraMS-Benchmark-Assets"
CHEM_REPO = "https://huggingface.co/DeepChem/ChemBERTa-100M-MLM"
REPORTED = "benchmarks/molecular_identification/source_code/"
ORIGINAL = REPORTED + "original/"
TRAIN_MODEL = "training/ultrams_training/model/"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

LAYOUT = dict(
    source_dir=f"{ASSET_DIR}/author",
    backbone=f"{ASSET_DIR}/core/model.pt",
    projection=f"{ASSET_DIR}/heads/single_spectrum_projection.pt",
    chemberta_dir=f"{ASSET_DIR}/chem",
)
VERSIONS = dict(
    github=dict(repo=GITHUB_REPO, commit=GITHUB_COMMIT, tree=GITHUB_TREE, version="0.3.2", license="Apache-2.0"),
    core=dict(repo=CORE_REPO, revision=CORE_REVISION, license="Apache-2.0"),
    heads=dict(repo=HEAD_REPO, revision=HEAD_REVISION, license="Apache-2.0 per the pinned card for UltraMS weights"),
    chem=dict(repo=CHEM_REPO, revision=CHEM_REVISION, license="MIT per the pinned model card"),
)

# Paths are relative to the asset directory. The source subset retains upstream
# paths so the evaluator can resolve its local pretraining model imports.
CORE_FILES = (
    ("model.pt", 834498963, "33fee6cde5e9847b011cb0ff1ca7c3c621db95990c0b2730597f6f434e795d36"),
    ("README.md", 1581, "9fc907a9eafa31e6ebf93134c3ced66cc13c91f6305976566f7d9d883e1c741a"),
)
CHEM_FILES = (
    ("model.safetensors", 368569864, "cb04edf30124fbd44817ba7715b174aa80b1981b423f721bc8a6007a0c798a99"),
    ("README.md", 502, "f88ad2a16685c626b1be18ee71ab3bcbca47e8f395bc5c2148d60b8461484d64"),
    ("config.json", 636, "eac5ce0c6cd8369fcc27788ba4637f2e3e5359302b45f9cc75aee8e7753654b5"),
    ("merges.txt", 101307, "711b94fe4512ea656c3e849b9cbad47033bcc9521e0042bad5bf807d7d990020"),
    ("special_tokens_map.json", 957, "8293ae960b0a0852d4d3813118030a1149a3ed9fe37bc2e1e7b3c2e62eb2d4b7"),
    ("tokenizer.json", 384023, "5c2d36c785a2ebe814fb9dca9b12e7ae7661ab1e2113eb613d549cf57f3d49ba"),
    ("tokenizer_config.json", 1269, "2a73d80d3a3699dca9a567a3499de0425f717659076eedc1b04ebc87d3420012"),
    ("vocab.json", 148693, "9f82021617fc361ccdcb7e7a695d3940b38d342ef39af666f5b6817eb56c5df3"),
)
CODE_FILES = (
    ("LICENSE", 11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    ("README.md", 12672, "3cfb362613b281ec016b6b3ad769c682a703a46d9d7cb11dbc598415d0b8a768"),
    ("pyproject.toml", 1440, "17cf9c523a8582bb24205264a9aebe936bc90ed619c6ca38a652e943845fdbbe"),
    ("src/ultrams/__init__.py", 543, "953a893f5906091192a1e29ef3f7cff44d10aacf324df08aa5c22e823972de4d"),
    ("src/ultrams/_architecture.py", 9652, "9e395626c8a6fb23902c531650172dc79ea069a95b6d7c356136181e0ec63c82"),
    ("src/ultrams/inference.py", 16044, "d2e46e45daf5c90547733cdd8d1403bf2730f003ef0c16a4b5a934ae4d607490"),
    ("src/ultrams/finetune.py", 9170, "a934f51e0a50f72777f9ef0c5f8dc403556f31088156aff008ecfc2826c03ebf"),
    ("src/ultrams/spectra.py", 5577, "693486ca5f69f6b1e25d78d3c7cf18ebcd9e94786c8fd4522e8186f37148d100"),
    ("benchmarks/molecular_identification/README.md", 17138, "fef964815e12d8f3b5305e3cd2f8ff33ca389ed3f8a5db615302524455ee50b9"),
    (REPORTED + "fetch_public_inputs.py", 16533, "ee8941827065ae9dfb57f867d61492773ec1228745e08e489224d17cc5ecbc23"),
    (REPORTED + "run_public_single_spectrum_reported.sh", 2967, "0241a02caf5bde64ad07e317f0c7e880781386332d6c816d046de32e0b46f802"),
    (ORIGINAL + "evaluate_molecule_identification.py", 34558, "404e0441c728a169cad4f9a1fb5cadb8529a545fabf64ea437ac0d5afe571e49"),
    (ORIGINAL + "baseline_common.py", 12495, "f0c9cbb853b0f99de880f53a9881f0758a6b33bfc027ee2aef99f274a0b120dc"),
    (ORIGINAL + "backbone_utils/common.py", 12292, "0d01d33dda3c014d879f9f2bc73a0e5a1f8f05e8d0bb8857ae438e2bf957234b"),
    (TRAIN_MODEL + "train/ultrams_pretraining_model.py", 19002, "4ccc230299573b5d958acbba72a5eeac296ac6216a08d40fb9add7dd14960a61"),
    (TRAIN_MODEL + "models/__init__.py", 0, EMPTY_SHA256),
    (TRAIN_MODEL + "models/spectrum_decoder.py", 36550, "31bd1bad7169367186cc7e12ab8e7193b15d7df778b9e429a7437b32edb4efb6"),
    (TRAIN_MODEL + "models/feature/__init__.py", 0, EMPTY_SHA256),
    (TRAIN_MODEL + "models/feature/fourier.py", 1733, "db4a059e5faa7ca859a1d274fc3f05ff34f7b46012fb211539227e55d618d236"),
)
ASSETS = (
    *(("core", f"core/{name}", f"{CORE_REPO}/resolve/{CORE_REVISION}/{name}", size, pin)
      for name, size, pin in CORE_FILES),
    ("heads", "heads/single_spectrum_projection.pt",
     f"{HEAD_REPO}/resolve/{HEAD_REVISION}/molecular_identification/single_spectrum_projection.pt",
     10505021, "619cc886b6dc6b11c22f97d203a2788eb4ff2eb32cfb475e110500c39dbfd786"),
    ("heads", "heads/README.md", f"{HEAD_REPO}/resolve/{HEAD_REVISION}/README.md",
     5161, "61a630b63902626a315e12e3ddfd17e2b11300d8c83f8e62685e3f66e8acfc20"),
    *(("chem", f"chem/{name}", f"{CHEM_REPO}/resolve/{CHEM_REVISION}/{name}", size, pin)
      for name, size, pin in CHEM_FILES),
    *(("code", f"author/{name}", f"https://raw.githubusercontent.com/Dsadd4/UltraMS/{GITHUB_COMMIT}/{name}", size, pin)
      for name, size, pin in CODE_FILES),
)


def fetch(path, source, expected_bytes, expected_sha256):
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(source, headers={"User-Agent": "CASMI26 UltraMS archive", "Accept-Encoding": "identity"})
    for attempt in range(5):
        delay = 15 * (attempt + 1)
        digest = sha256()
        size = 0
        try:
            with urlopen(request, timeout=120) as response, path.open("wb") as stream:
                while block := response.read(4 * 1024 * 1024):
                    size += len(block)
                    if size > expected_bytes:
                        raise ValueError(f"{path.name} exceeds its pinned byte count")
                    digest.update(block)
                    stream.write(block)
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise
            retry_after = error.headers.get("Retry-After", "")
            sleep(max(delay, int(retry_after)) if retry_after.isdecimal() else delay)
            continue
        except (URLError, TimeoutError, ConnectionError, HTTPException):
            if attempt == 4:
                raise
            sleep(delay)
            continue
        if size == expected_bytes and digest.hexdigest() == expected_sha256:
            return
        if size == expected_bytes or attempt == 4:
            raise ValueError(f"{path.name} differs from its pinned size or SHA-256")
        sleep(delay)


def stage(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / ASSET_DIR).exists() or (out / SEAL).exists():
        raise ValueError("Choose a working directory without an existing UltraMS archive")
    files = {}
    with TemporaryDirectory(prefix="ultrams-assets-", dir=out) as scratch:
        work = Path(scratch)
        for scope, relative, source, size, pin in ASSETS:
            path = Path(relative)
            if path.is_absolute() or not path.parts or ".." in path.parts:
                raise ValueError("The asset path must stay inside the archive")
            name = str(Path(ASSET_DIR) / path)
            if name in files:
                raise ValueError(f"Duplicate asset path: {name}")
            fetch(work / name, source, size, pin)
            files[name] = dict(bytes=size, sha256=pin, source=source, scope=scope)
            print(f"Verified {name} ({size:,} bytes)", flush=True)
        result = dict(
            status="sealed", layout=LAYOUT, versions=VERSIONS, files=files,
            scope=["core", "chem", "heads", "code"],
            projection_training_reference="https://doi.org/10.5281/zenodo.23963488",
            pretraining_inventory="https://doi.org/10.5281/zenodo.23966050",
            upstream_evaluator=LAYOUT["source_dir"] + "/" + ORIGINAL + "evaluate_molecule_identification.py",
            competition_license_review="pending",
            training_exposure_review="pending",
            checkpoint_execution=False,
        )
        (work / SEAL).write_text(json.dumps(result, indent=2) + "\n")
        (work / ASSET_DIR).rename(out / ASSET_DIR)
        (work / SEAL).rename(out / SEAL)


def build(out):
    source = Path(__file__).read_text().split("\ndef build(out):", 1)[0]
    source += '\n\nif __name__ == "__main__":\n    stage(Path("/kaggle/working"))\n'
    compile(source, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(source)
    metadata = dict(
        id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
        is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[],
        kernel_sources=[], dataset_sources=[], docker_image=IMAGE,
    )
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(source.encode()).hexdigest(), files=len(ASSETS), layout=LAYOUT, versions=VERSIONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    print(json.dumps(build(parser.parse_args().out)))
