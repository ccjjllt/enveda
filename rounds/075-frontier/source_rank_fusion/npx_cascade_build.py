"""Build private CPU-only prediction and scoring jobs for the NPX cascade."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import functions

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
VT = run_path(str(FRONTIER / "vt_fill/build.py"))
H = VT["H"]
COUNT = {"mb110": 110, "np60": 60, "class1": 48}


def extract_author(path):
    merge = VT["auth_merge"](path).decode()
    book = json.loads(path.read_bytes())
    e180_source, vt_source = ("".join(book["cells"][i]["source"]) for i in (22, 23))
    tree = ast.parse(e180_source)
    functions = [ast.get_source_segment(e180_source, a) for a in tree.body
                 if isinstance(a, ast.FunctionDef) and a.name in {"ex_sets", "ex_keyer", "ex_reorder"}]
    assignments = {n.targets[0].id: n.value for n in ast.parse(vt_source).body
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    rule = ast.literal_eval(assignments["VT_RULE"])
    cfg_keys = {ast.literal_eval(key) for key in assignments["VT_CFG"].keys}
    if len(functions) != 3 or {"NB", "TAX"} & cfg_keys or not (rule["cmp1"] and rule["strat"] == "notrestpos"):
        raise ValueError("VT can only be replayed with the frozen list-independent candidate scores")
    return ("\n\n".join([*functions, merge, "RULE = " + repr(rule)]) + "\n").encode()


def build(args):
    cohort = args.cohort
    owner, gpu, source, query_sha, label_sha = VT["CONFIG"][cohort]
    if args.npf_seal and cohort != "mb110":
        raise ValueError("Only MB110 has the frozen NPF stage archive")
    family = "npf" if args.npf_seal else "npx"
    slug = f"enveda-075-{cohort}-{family}-cascade"
    frozen_npx = f"enveda-075-{cohort}-npx-head-protection"
    wheel = H["WHEEL"]
    if len(args.seal_sha) != 64 or not all(ch in "0123456789abcdef" for ch in args.seal_sha):
        raise ValueError("Expected a bound source seal SHA256")
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "rankings", "summary"])
    parts = {
        "npx_helpers.py": ("from collections import defaultdict\nfrom hashlib import sha256\n"
                           "from pathlib import Path\nfrom io import StringIO\nimport csv,json\n" + helpers).encode(),
        "npx_cascade.py": (HERE / "npx_cascade.py").read_bytes(),
        "author_cascade.py": extract_author(args.author),
    }
    sources, data, competition = [], [wheel], []
    if args.stage == "predict":
        if args.knowledge_version < 1:
            raise ValueError("Pin the natural-product knowledge-table version")
        sources = [f"{owner}/{gpu}/1", f"{owner}/{frozen_npx}/{args.version}"]
        if args.npf_seal:
            sources.append(f"{owner}/enveda-075-mb110-v168-npf/1")
        data.extend([
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9",
            f"dmitriigluzdov/casmi26-natural-product-knowledge-table/{args.knowledge_version}",
        ])
        competition.append(VT["COMP"])
        query = (Path(source) / "blind/test.parquet").read_bytes()
        if sha256(query).hexdigest() != query_sha:
            raise ValueError("Unexpected frozen anonymous spectra")
        parts["query.parquet"] = query
        call = f"predict(tmp, {cohort!r}, {frozen_npx!r}, {gpu!r}, {args.seal_sha!r}, {query_sha!r}, {args.npf_seal!r})"
    else:
        sources = [f"{owner}/{slug}/{args.version}"]
        label_file = "labels.parquet" if cohort == "np60" else "score_labels.parquet"
        labels = (Path(source) / "private" / label_file).read_bytes()
        if sha256(labels).hexdigest() != label_sha:
            raise ValueError("Unexpected separate labels")
        parts["labels.parquet"] = labels
        parts["c39_request_cache.py"] = (FRONTIER / "virtual_np/c39_request_cache.py").read_bytes()
        call = f"grade(tmp, {slug!r}, {args.seal_sha!r}, {label_sha!r})"
        slug += "-score"
    for name, content in parts.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    packed = {name: H["pack"](content) for name, content in parts.items()}
    program = f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{H['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='npx-cascade-') as d:
    tmp=Path(d)
    for name,(compressed,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(compressed))
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    from npx_cascade import predict,grade
    {call}
"""
    compile(program, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(program)
    meta = dict(id=f"{owner}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=data,
                kernel_sources=sources, competition_sources=competition, docker_image=H["IMAGE"])
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=COUNT)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal-sha", required=True)
    parser.add_argument("--knowledge-version", type=int, default=0)
    parser.add_argument("--npf-seal", help="Replay the frozen v168 stage arm and its table-only comparison.")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--author", type=Path, default=Path(
        "/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb"))
    build(parser.parse_args())
