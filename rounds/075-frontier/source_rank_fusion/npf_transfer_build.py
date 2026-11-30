"""Build independent CPU prediction and scoring scripts for the NPF transfer."""

import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import CFG

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / "data/references"
FAMILY_TABLE = "dmitriigluzdov/casmi26-natural-product-knowledge-table"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
AUTHOR_V168_SHA = "fdc8b56f50cd5d29691e3ad2e529d9f3350574a68b581fdd15bf034f488ddfc6"
NPF_CELL_SHA = "04786b945bef317ceb18076bb776c62700ff1532c5bdff73e41b69a472ac61dc"
PREDICT = "enveda-075-mb110-v168-npf"
SCORE = PREDICT + "-score"
GPU = "enveda-075-0511-mb110-native-top5"


def extract_author(source):
    notebook = source.read_bytes()
    if sha256(notebook).hexdigest() != AUTHOR_V168_SHA:
        raise ValueError("Incorrect author notebook version")
    cells = ["".join(cell["source"]) for cell in json.loads(notebook)["cells"]]
    if sha256(cells[39].encode()).hexdigest() != NPF_CELL_SHA:
        raise ValueError("Incorrect NPF cell")
    npf = [node for node in ast.parse(cells[39]).body if isinstance(node, (ast.Assign, ast.FunctionDef))]
    npx = next(node for node in ast.parse(cells[37]).body
               if isinstance(node, ast.FunctionDef) and node.name == "npx_featurizer")
    sections = [ast.get_source_segment(cells[37], npx)]
    sections.extend(ast.get_source_segment(cells[39], node) for node in npf)
    return ("\n\n".join(sections) + "\n").encode()


def build(phase, output, author, seal, version):
    helper = run_path(str(HERE.parent / "virtual_np/build.py"))
    owner, label_sha, label_path, _ = CFG["mb110"]
    source = {
        "npf_transfer.py": (HERE / "npf_transfer.py").read_bytes(),
        "c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes(),
    }
    if phase == "predict":
        if author is None:
            raise ValueError("The original v168 notebook download is required")
        module = source["author_npf.py"] = extract_author(author)
        reference = json.loads((REFERENCES / "075-mb110-real-stage-replay-2026-11-28.json").read_bytes())
        blind = reference["result"]["blind"]
        seal = blind["gpu_sha256"]
        phases = {key: blind["source_files"][key] for key in ("submission_pre_e180x.csv",)}
        args = f"out, {GPU!r}, {seal!r}, 110, {phases!r}, {sha256(module).hexdigest()!r}"
        slug, parent = PREDICT, GPU
        datasets = [helper["WHEEL"], FAMILY_TABLE + "/10"]
        competition = [COMPETITION]
    else:
        if not seal or len(seal) != 64:
            raise ValueError("The completed prediction seal is required")
        source["labels.parquet"] = label_path.read_bytes()
        if sha256(source["labels.parquet"]).hexdigest() != label_sha:
            raise ValueError("Unexpected independent labels")
        old = REFERENCES / "075-mb110-real-stage-replay-2026-11-28.csv"
        if sha256(old.read_bytes()).hexdigest() != "068605eb432bd0c5a9e762357cd4a1c0c5635772dc7323fbc2bb6f975f517e7e":
            raise ValueError("Unexpected baseline ranks")
        reader = csv.DictReader(old.read_text().splitlines())
        controls = {r["molecule_id"]: {"post_npx": int(r["pre_e180x"]), "stock": int(r["stock"])} for r in reader}
        source["controls.json"] = json.dumps(controls, separators=(",", ":")).encode()
        args = f"out, {PREDICT!r}, {seal!r}, tmp / 'labels.parquet', {label_sha!r}, tmp / 'controls.json'"
        slug, parent = SCORE, PREDICT
        datasets, competition = [helper["WHEEL"]], []
    bundle = {name: helper["pack"](data) for name, data in source.items()}
    entry = f"""import base64,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
{helper['METRIC_BOOTSTRAP']}
out = Path('/kaggle/working')
with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    for name, (compressed, pin) in {bundle!r}.items():
        raw = zlib.decompress(base64.b64decode(compressed))
        if sha256(raw).hexdigest() != pin:
            raise ValueError(name)
        (tmp / name).write_bytes(raw)
    sys.path.insert(0, directory)
    from npf_transfer import {phase}
    {phase}({args})
"""
    for name, data in source.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    compile(entry, slug, "exec")
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.py").write_text(entry)
    metadata = dict(id=f"{owner}/{slug}", title=slug, language="python", code_file="run.py", kernel_type="script",
                    enable_gpu=False, enable_internet=False, is_private=True, dataset_sources=datasets,
                    competition_sources=competition, kernel_sources=[f"{owner}/{parent}/{version}"],
                    docker_image=helper["IMAGE"])
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("predict", "score"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author", type=Path)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(**vars(parser.parse_args()))
