"""Package the fixed MB110 factorial and its independent Kaggle CPU grader."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from npx_cascade_build import H, VT, extract_author, functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / "data/references"
SLUG = "enveda-075-mb110-vt-stratum-factorial"
AUTHOR = Path("/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb")


def build(args):
    owner, gpu, source, query_sha, label_sha = VT["CONFIG"]["mb110"]
    npx = "enveda-075-mb110-npx-head-protection"
    cascade = "enveda-075-mb110-npx-cascade"
    paired = json.loads((REFERENCES / "075-npx-cascade-2026-11-28.json").read_bytes())
    if paired["prediction"] != f"{owner}/{cascade}/1" or paired["blind"]["query_sha256"] != query_sha:
        raise ValueError("Unexpected MB110 cascade pin")
    config = dict(gpu_slug=gpu, npx_slug=npx, cascade_slug=cascade, cascade_sha256=paired["seal_sha256"])
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "rankings", "summary"])
    files = {
        "npx_helpers.py": ("from collections import defaultdict\nfrom hashlib import sha256\n"
                           "from pathlib import Path\nfrom io import StringIO\nimport csv,json\n" + helpers).encode(),
        "npx_cascade.py": (HERE / "npx_cascade.py").read_bytes(),
        "author_cascade.py": extract_author(args.author),
        "vt_stratum_factorial.py": (HERE / "vt_stratum_factorial.py").read_bytes(),
    }
    datasets, competition = [H["WHEEL"]], []
    slug = SLUG
    if args.stage == "predict":
        refs = [f"{owner}/{name}/1" for name in (gpu, npx, cascade)]
        datasets.extend(["dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9",
                         "dmitriigluzdov/casmi26-natural-product-knowledge-table/10"])
        competition.append(VT["COMP"])
        query = (Path(source) / "blind/test.parquet").read_bytes()
        if sha256(query).hexdigest() != query_sha:
            raise ValueError("Different anonymous query package")
        files["query.parquet"] = query
        call = f"predict(tmp, out, {config!r})"
    else:
        if not args.seal_sha or len(args.seal_sha) != 64 or any(c not in "0123456789abcdef" for c in args.seal_sha):
            raise ValueError("Pin the completed anonymous prediction seal before scoring")
        refs = [f"{owner}/{SLUG}/{args.version}"]
        slug += "-score"
        labels = (Path(source) / "private/score_labels.parquet").read_bytes()
        if sha256(labels).hexdigest() != label_sha:
            raise ValueError("Different scoring labels")
        files["labels.parquet"] = labels
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        call = f"grade(tmp, out, {SLUG!r}, {args.seal_sha!r}, {label_sha!r})"
    for name, content in files.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    bundle = {name: H["pack"](content) for name, content in files.items()}
    program = f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{H['METRIC_BOOTSTRAP']}
out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='vt-stratum-factorial-') as d:
    tmp=Path(d)
    for name,(compressed,pin) in {bundle!r}.items():
        raw=zlib.decompress(base64.b64decode(compressed))
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    from vt_stratum_factorial import predict,grade
    {call}
"""
    compile(program, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(program)
    metadata = dict(id=f"{owner}/{slug}", title=slug, code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=False, enable_internet=False,
                    dataset_sources=datasets, competition_sources=competition, kernel_sources=refs,
                    docker_image=H["IMAGE"])
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "score"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seal-sha")
    cli.add_argument("--version", type=int, default=1)
    cli.add_argument("--author", type=Path, default=AUTHOR)
    build(cli.parse_args())
