"""Measure bounded Kaggle streaming for the fixed public Lots of SMILES release."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = "jiyujia"
SLUG = "enveda-075-los-stream-prefix"
REPOSITORY = "EarthMetabolomeInitiative/lots-of-smiles"
REVISION = "b9a1f24cb837fc9219cec32cee943fee0a322564"
FIRST = "corpus.canonical.smi.zst.part-aa"
CORPUS_SHA = "8924d2a171562d8ef23649ef49c5b5790c795fe4c952071761d6209380d091e2"
CORPUS_ROWS = 15_260_616_134
LIMIT = 256 * 1024 * 1024


def probe(out):
    from hashlib import sha256
    import re
    import resource
    import shutil
    import subprocess
    import sys
    import tempfile
    import time
    import requests

    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{FIRST}?download=true"
    if shutil.which("zstd") is not None:
        decoder = ["zstd", "-d", "-c", "--long=31"]
        implementation = subprocess.run(["zstd", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    else:
        import zstandard

        decoder = [sys.executable, "-c", "import shutil,sys,zstandard; "
                   "r=zstandard.ZstdDecompressor(max_window_size=2147483648).stream_reader(sys.stdin.buffer); "
                   "shutil.copyfileobj(r,sys.stdout.buffer,1024*1024)"]
        implementation = f"python-zstandard {zstandard.__version__}"
    size = 0
    checksum = sha256()
    requested_range = f"bytes=0-{LIMIT - 1}"
    expected_range = f"bytes 0-{LIMIT - 1}/{PARTS[FIRST]['bytes']}"
    started = time.monotonic()
    with tempfile.TemporaryFile() as errors, requests.get(url, stream=True, headers={"Range": requested_range}, timeout=(30, 90)) as response:
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
            raise ValueError("Publisher mirror did not return the exact bounded prefix")
        identity = next((step.headers["X-Linked-ETag"].strip('"') for step in response.history if "X-Linked-ETag" in step.headers), None)
        if identity is not None and identity != PARTS[FIRST]["sha256"]:
            raise ValueError("Redirected asset does not match its immutable LFS pointer")
        with subprocess.Popen(decoder, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors) as decompressor:
            with subprocess.Popen(["wc", "-l", "-c"], stdin=decompressor.stdout, stdout=subprocess.PIPE) as counter:
                decompressor.stdout.close()
                try:
                    for block in response.iter_content(2 * 1024 * 1024):
                        if not block:
                            continue
                        size += len(block)
                        if size > LIMIT:
                            raise ValueError("Source exceeded its promised range")
                        checksum.update(block)
                        decompressor.stdin.write(block)
                finally:
                    decompressor.stdin.close()
                counted = counter.communicate(timeout=300)[0]
                row_count, decoded = map(int, counted.split())
                decoder_status = decompressor.wait(timeout=300)
                errors.seek(0)
                diagnostic = errors.read().decode(errors="replace").strip()
                if counter.returncode or decoder_status and not re.search(r"premature end|unexpected end|incomplete", diagnostic, re.I):
                    raise RuntimeError("Invalid Zstandard prefix or wc failure: " + diagnostic[-400:])
    seconds = time.monotonic() - started
    if size != LIMIT or row_count <= 0 or decoded <= 0:
        raise ValueError("Incomplete range or no decoded data")
    result = dict(status="measured_prefix", revision=REVISION, source=REPOSITORY, dataset_doi="10.5281/zenodo.20799971",
                  license="CC BY 4.0", parts=PARTS, corpus_sha256=CORPUS_SHA, expected_corpus_rows=CORPUS_ROWS,
                  first_part=FIRST, requested_range=requested_range, response_content_range=expected_range,
                  publisher_redirect_sha256=identity, compressed_prefix_sha256=checksum.hexdigest(), compressed_prefix_bytes=size,
                  decoded_bytes=decoded, complete_smiles_lines=row_count, elapsed_seconds=seconds,
                  compressed_mib_per_second=size / seconds / 2**20, decoded_mib_per_second=decoded / seconds / 2**20,
                  subprocess_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, decoder=implementation,
                  decoder_exit=decoder_status, decoder_note=diagnostic[-500:],
                  scope="This reads the first compressed range of a byte-sorted public corpus. It measures egress, decompression and memory only; no truth, identities or spectra were supplied and the prefix is not a coverage sample.",
                  attribution="Luca Cappelletti, Earth Metabolome Initiative. PubChem, ZINC20, and Enamine REAL Database. REAL is a registered trademark of Enamine.")
    (out / "los_prefix_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def build(out):
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    reference = HERE.parents[2] / "data/references/075-e180-open-structure-catalogs-2026-11-28.json"
    frozen = json.loads(reference.read_bytes())["lots_of_smiles"]
    if (frozen["mirror_revision"], frozen["compressed_sha256"], frozen["rows"], frozen["license"]) != (REVISION, CORPUS_SHA, CORPUS_ROWS, "CC BY 4.0"):
        raise ValueError("Unexpected public catalog release pins")
    parts = {item["file"]:{k:item[k] for k in ("bytes", "sha256")} for item in frozen["parts"]}
    expected = {f"corpus.canonical.smi.zst.part-a{letter}" for letter in "abcdefghi"}
    if parts.keys() != expected or sum(p["bytes"] for p in parts.values()) != frozen["bytes"] or parts[FIRST]["bytes"] < LIMIT:
        raise ValueError("Incomplete indexed catalog part manifest")
    names = ("REPOSITORY", "REVISION", "FIRST", "CORPUS_SHA", "CORPUS_ROWS", "LIMIT")
    defs = "\n".join(f"{name}={globals()[name]!r}" for name in names) + f"\nPARTS={parts!r}"
    source = ("import json\nfrom pathlib import Path\n" + defs + "\n\n"
              + getsource(probe) + "\nprobe(Path('/kaggle/working'))\n")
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
