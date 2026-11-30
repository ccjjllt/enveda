"""Build the published Lots of SMILES canonicalizer on a private Kaggle CPU."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = "jiyujia"
SLUG = "enveda-075-los-canonicalizer-asset"
REVISION = "0ab24e08b558eb851d173c27c32e040807ff47c4"
PARSER_REVISION = "1eecaa8f1e792bc7f15f3e68d3b6834a7a8b0feb"
REPOSITORY = "earth-metabolome-initiative/lots-of-smiles"
SOURCE_SHA = "9689f3e45caa1a6ca75b54e70257382875fcf829243dec8b3c801a6cc0c50aa6"
SOURCE_FILES = {
    "Cargo.toml": "ff08e4e857d7c74982cbaa2449fadd1e5f62a1a930cc758c336382210e83127a",
    "Cargo.lock": "eea840a3900dccaa1378d75857cb455fd090746a89a72d1a6bbeebc94c38c665",
    "src/bin/canonicalize.rs": "223d6b211d197f8d03137e0a206f602eebacf445f5c5fed177b71217a6f2e8af",
}
RUST = "1.96.0"
RUST_MANIFEST_SHA = "9af50610e1d82699f78a40b985c9277ae1a2c5a0bec86ae430cfe58832038285"
RUST_COMPONENTS = {
    "rustc": "7d7fa1d0cfb0fab71a956bb78f41107202c17f30ab56c45288e869a37fd9633d",
    "cargo": "dee75c3c8f9f600ad75bc0c93249e767d3047845a4dd668327ce43ab039ba266",
    "rust-std": "c09c7c646248f14f473f5f7a029af15ee57c3a9f9bc93dfa72d9621938586b82",
}
TARGET = "x86_64-unknown-linux-gnu"


def digest(path):
    from hashlib import file_digest

    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fetch(url, path, expected):
    import time
    import requests

    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(25, 75)) as response:
                response.raise_for_status()
                with path.open("wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            if digest(path) != expected:
                raise ValueError(f"Public asset checksum mismatch: {path.name}")
            return
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def stage(tmp, out):
    import os
    import platform
    import shutil
    import subprocess
    import tarfile
    import time
    import tomllib

    started = time.monotonic()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The published runner artifact targets x86_64 Linux")
    source = tmp / "author.tar.gz"
    fetch(f"https://codeload.github.com/{REPOSITORY}/tar.gz/{REVISION}", source, SOURCE_SHA)
    with tarfile.open(source) as archive:
        archive.extractall(tmp, filter="data")
    work = tmp / f"lots-of-smiles-{REVISION}"
    if any(digest(work / path) != pin for path, pin in SOURCE_FILES.items()):
        raise ValueError("Frozen author source files changed")
    lock = tomllib.loads((work / "Cargo.lock").read_text())
    parser, = (r for r in lock["package"] if r["name"] == "smiles-parser")
    formula, = (r for r in lock["package"] if r["name"] == "molecular-formulas")
    if not parser["source"].endswith(f"#{PARSER_REVISION}") or formula["version"] != "0.1.10":
        raise ValueError("Unexpected published canonicalization dependency lock")

    manifest = tmp / "rust-distribution.toml"
    fetch(f"https://static.rust-lang.org/dist/channel-rust-{RUST}.toml", manifest, RUST_MANIFEST_SHA)
    dist = tomllib.loads(manifest.read_text())
    prefix = tmp / "rust"
    for name, pin in RUST_COMPONENTS.items():
        component = dist["pkg"][name]["target"][TARGET]
        url = component["xz_url"]
        if component["xz_hash"] != pin or not url.startswith("https://static.rust-lang.org/dist/"):
            raise ValueError(f"Rust distribution component changed: {name}")
        path = tmp / url.rsplit("/", 1)[1]
        fetch(url, path, pin)
        with tarfile.open(path) as archive:
            archive.extractall(tmp, filter="data")
        component_root = tmp / path.name.removesuffix(".tar.xz")
        subprocess.run(["bash", str(component_root / "install.sh"), f"--prefix={prefix}", "--disable-ldconfig"],
                       check=True, timeout=180)
        path.unlink()
        shutil.rmtree(component_root)

    env = {**os.environ, "PATH": str(prefix / "bin") + os.pathsep + os.environ.get("PATH", ""),
           "CARGO_HOME": str(tmp / "cargo"), "CARGO_NET_GIT_FETCH_WITH_CLI": "true", "CARGO_NET_RETRY": "5",
           "CARGO_HTTP_TIMEOUT": "90", "CARGO_TERM_COLOR": "never"}
    rustc = subprocess.check_output(["rustc", "--version"], env=env, text=True).strip()
    cargo = subprocess.check_output(["cargo", "--version"], env=env, text=True).strip()
    if not rustc.startswith(f"rustc {RUST} ") or not cargo.startswith(f"cargo {RUST} "):
        raise ValueError("Mismatched build toolchain")
    command = ["cargo", "build", "--locked", "--release", "--bin", "lots-of-smiles", "-j", "4"]
    compile_started = time.monotonic()
    subprocess.run(command, cwd=work, env=env, check=True, timeout=2100)
    compile_seconds = time.monotonic() - compile_started
    if digest(work / "Cargo.lock") != SOURCE_FILES["Cargo.lock"]:
        raise ValueError("Cargo mutated the author lockfile")

    binary = work / "target/release/lots-of-smiles"
    flags = ["canonicalize", "--threads", "1", "--batch", "1"]
    failed = tmp / "unparsed.tsv"
    specimens = "CCO\nOCC\nCCF\nFCC\n"
    smoke = subprocess.run([binary, *flags, "--failed", failed], input=specimens,
                           capture_output=True, text=True, check=True, timeout=60)
    values = smoke.stdout.splitlines()
    if len(values) != 4 or not values[0] or not values[2] or values[0] != values[1] or values[2] != values[3] or values[0] == values[2] or failed.read_bytes():
        raise ValueError("Canonicalization changed ordering, lost rows or conflated different molecules")
    repeated = subprocess.run([binary, *flags], input=smoke.stdout, capture_output=True, text=True, check=True, timeout=60)
    if repeated.stdout != smoke.stdout:
        raise ValueError("Canonicalization is not idempotent for the smoke inputs")

    artifact = out / "lots-of-smiles"
    shutil.copyfile(binary, artifact)
    artifact.chmod(0o755)
    shutil.copy2(work / "LICENSE", out / "lots-of-smiles-LICENSE")
    artifact_version = subprocess.check_output([artifact, "--version"], text=True).strip()
    result = dict(status="built_and_smoked", binary=artifact.name, binary_sha256=digest(artifact),
                  binary_bytes=artifact.stat().st_size, version=artifact_version, revision=REVISION,
                  source_url=f"https://github.com/{REPOSITORY}/tree/{REVISION}", archive_sha256=SOURCE_SHA,
                  source_files=SOURCE_FILES, parser_revision=PARSER_REVISION, formula_crate=formula["version"],
                  target=TARGET, rustc=rustc, cargo=cargo, rust_manifest_sha256=RUST_MANIFEST_SHA,
                  rust_components=RUST_COMPONENTS, compile_command=command, compile_seconds=compile_seconds,
                  elapsed_seconds=time.monotonic()-started, ordered_flags=flags, smoke_rows=values,
                  smoke_input=specimens.splitlines(), smoke_idempotent=True, smoke_parse_failures=0,
                  license="MIT", license_sha256=digest(out / "lots-of-smiles-LICENSE"),
                  scope="Unmodified author CLI built from the release-day source and lockfile. Contains no spectrum, truth identity or archive record.")
    (out / "los_canonicalizer_asset.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def build(out):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    pins = ("REVISION", "PARSER_REVISION", "REPOSITORY", "SOURCE_SHA", "SOURCE_FILES", "RUST", "RUST_MANIFEST_SHA", "RUST_COMPONENTS", "TARGET")
    constants = "\n".join(f"{name}={globals()[name]!r}" for name in pins)
    source = ("import json,tempfile\nfrom pathlib import Path\n" + constants + "\n\n"
              + "\n\n".join(getsource(f) for f in (digest, fetch, stage))
              + "\n\nwith tempfile.TemporaryDirectory(prefix='los-author-build-') as d:\n"
              + "    stage(Path(d), Path('/kaggle/working'))\n")
    compile(source, SLUG, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(source)
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=True, docker_image=common["IMAGE"],
                    kernel_sources=[], dataset_sources=[], competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
