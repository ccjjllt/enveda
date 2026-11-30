"""Build anonymous formula inference on zhuating or an offline audit on jiyujia."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib

HERE = Path(__file__).resolve().parent
ISOLATES = HERE.parent / "pure_isolates"
COMMON = run_path(str(HERE.parent / "virtual_np/build.py"))
FORMULA = "enveda-075-sinularia-formula"
COVERAGE = "enveda-075-sinularia-covered-formula"
AUTHOR_SCORE = "enveda-075-sinularia-author-score"


def frozen_index_helpers():
    source = (ISOLATES / "coverage.py").read_text()
    funcs = {"digest", "find", "scan", "store"}
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in funcs]
    if len(nodes) != len(funcs):
        raise ValueError("Frozen structural index helper program changed")
    header = """from collections import Counter
from hashlib import file_digest
from pathlib import Path
import numpy as np
from rdkit import Chem
from c39_request_cache import identity_function
ROOT=Path('/kaggle/input')
TRAIN='7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'
MAIN='82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
identity=identity_function()
"""
    return (header + "\n".join(ast.unparse(node) for node in nodes)).encode()


def author_score_bundle(out, cards):
    if cards is None:
        raise ValueError("A directory containing the four official NP-MRD SDF files is required")
    tree = ast.parse((HERE / "sinularia_score.py").read_text())
    names = {"summary", "formula_results"}
    functions = [ast.unparse(node) for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(functions) != len(names):
        raise ValueError("Expected the frozen formula scoring functions")
    files = {
        "formula_results.py": ("from sinularia_blind import measured_neutral\n" + "\n\n".join(functions)).encode(),
        "sinularia_author_cards.py": (HERE / "sinularia_author_cards.py").read_bytes(),
        "sinularia_blind.py": (HERE / "sinularia_blind.py").read_bytes(),
        "formula_blind.py": (ISOLATES / "formula_blind.py").read_bytes(),
    }
    for accession in ("NP0352097", "NP0352098", "NP0352100", "NP0352102"):
        name = accession + ".sdf"
        files[name] = (cards / name).read_bytes()
    for name, body in files.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    payload = {name: COMMON["pack"](body) for name, body in files.items()}
    runner = f"""import base64, hashlib, sys, tempfile, zlib
from pathlib import Path
with tempfile.TemporaryDirectory(prefix='sinularia-score-') as d:
    tmp=Path(d)
    for name, (encoded, pin) in {payload!r}.items():
        body=zlib.decompress(base64.b64decode(encoded))
        if hashlib.sha256(body).hexdigest() != pin:
            raise ValueError(name)
        (tmp/name).write_bytes(body)
    sys.path.insert(0,d)
    from sinularia_author_cards import score
    score(Path('/kaggle/input'), Path('/kaggle/working'), tmp)
"""
    compile(runner, AUTHOR_SCORE, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(runner)
    meta = dict(id="zhuating/" + AUTHOR_SCORE, title=AUTHOR_SCORE, code_file="run.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[], dataset_sources=[],
                kernel_sources=["zhuating/enveda-075-sinularia-raw-blind/2", "zhuating/enveda-075-sinularia-formula/1"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def build(stage, raw_dir, out, prediction_dir=None, cards=None):
    if stage == "author-score":
        author_score_bundle(out, cards)
        return
    if raw_dir is None:
        raise ValueError("A source-curation directory is required")
    files = {
        "sinularia_blind.py": (HERE / "sinularia_blind.py").read_bytes(),
        "formula_blind.py": (ISOLATES / "formula_blind.py").read_bytes(),
        "query.json": (raw_dir / "anonymous_sinularia_queries.json").read_bytes(),
    }
    preparation = (raw_dir / "sinularia_preparation.json").read_bytes()
    source = json.loads(preparation)
    seal = source["query_sha256"]
    queries = json.loads(files["query.json"])
    if sha256(files["query.json"]).hexdigest() != seal or not queries:
        raise ValueError("Need authentic nonempty sealed source spectra")
    if len({record["molecule_id"] for record in queries}) > 4:
        raise ValueError("Unexpected number of source injections")
    labels = {"query": seal}
    if stage == "formula":
        slug, owner = FORMULA, "zhuating"
        dataset_sources, kernel_sources = [], []
        bootstrap = ""
        payload = f"""from sinularia_blind import formula_rank
    formula_rank((tmp/'query.json').read_bytes(), {seal!r}, out)"""
    else:
        slug, owner = COVERAGE, "jiyujia"
        files["preparation.json"] = preparation
        files["formula_seal.json"] = (prediction_dir / "sinularia_formula_seal.json").read_bytes()
        files["formula_predictions.json"] = (prediction_dir / "sinularia_formula_predictions.json").read_bytes()
        confirmed = json.loads(files["formula_seal.json"])
        if (confirmed["status"] != "sealed" or confirmed["query_sha256"] != seal or
                confirmed["driver_sha256"] != sha256(files["sinularia_blind.py"]).hexdigest() or
                confirmed["fragment_model_sha256"] != sha256(files["formula_blind.py"]).hexdigest() or
                confirmed["prediction_sha256"] != sha256(files["formula_predictions.json"]).hexdigest()):
            raise ValueError("Formula prediction package is unbound or incomplete")
        files["cards.json"] = cards.read_bytes()
        files["sinularia_score.py"] = (HERE / "sinularia_score.py").read_bytes()
        files["snapshot_windows.py"] = (ISOLATES / "snapshot_windows.py").read_bytes()
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        files["frozen_indexes.py"] = frozen_index_helpers()
        keys = ("query", "preparation", "formula_seal", "formula_predictions", "cards")
        labels = {name: sha256(files[name + ".json"]).hexdigest() for name in keys}
        bootstrap = COMMON["METRIC_BOOTSTRAP"]
        dataset_sources = [COMMON["WHEEL"], COMMON["ASSETS"], "dmitriigluzdov/casmi26-natural-product-panel-benchmark/10",
                           "dmitriigluzdov/casmi26-pubchem-popularity-prior", "ishankarnick/casmi26-vt0/1"]
        kernel_sources = ["jiyujia/enveda-075-coconut-2026-full-source/1",
                          "jiyujia/enveda-075-npmrd-2025-source/1"]
        payload = f"""from sinularia_score import run
    run(*[(tmp/(k+'.json')).read_bytes() for k in {keys!r}], {labels!r}, out)"""
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    packed = {name: (base64.b64encode(zlib.compress(data, 9)).decode(), sha256(data).hexdigest())
              for name, data in files.items()}
    runner = f"""import base64, hashlib, subprocess, sys, tempfile, zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{bootstrap}
with tempfile.TemporaryDirectory(prefix='sinularia-') as d:
    tmp=Path(d)
    for name, (encoded, digest) in {packed!r}.items():
        data=zlib.decompress(base64.b64decode(encoded))
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,d)
    {payload}
"""
    compile(runner, slug, "exec")
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.py").write_text(runner)
    metadata = dict(id=owner+"/"+slug, title=slug, code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=False, enable_internet=False,
                    competition_sources=[], dataset_sources=dataset_sources, kernel_sources=kernel_sources)
    if dataset_sources:
        metadata["docker_image"] = COMMON["IMAGE"]
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("formula", "score", "author-score"))
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--cards", type=Path)
    build(**vars(parser.parse_args()))
