"""Build separate prediction and scoring notebooks for the APEX routing replication."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
VT = run_path(str(FRONTIER / "vt_fill/build.py"))
H = VT["H"]
COUNTS = {"mb110": 110, "np60": 60, "class1": 48, "e18057": 57}
E180_ANON = "jiyujia/enveda-075-e180-nonprotonated-blind/2"
E180_LABELS = "jiyujia/enveda-075-e180-nonprotonated-select/2"
E180_QUERY_SHA = "1bf6570d2684bd6f6c831daa08598503d892d75b3bc8dd6be4347e9c63370235"
CLASS1_ANON = "jiyujia/enveda-075-class1-query-only/1"
MB_CONTROL = "ccjjllt/enveda-075-mb110-vt-stratum-factorial/1"
MB_CONTROL_SHA = "580aab77a77ea465c7efaffefc26e4ba9a65104d47cca6163c63bdfaed564132"


def build(args):
    c = args.cohort
    owner, label_sha, label_file, _ = CFG[c]
    n = COUNTS[c]
    slug = f"enveda-075-{c}-vt-apex-route"
    if len(args.seal) != 64 or any(ch not in "0123456789abcdef" for ch in args.seal):
        raise ValueError("Pin the source or the completed blind seal")
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "rankings", "summary"])
    files = {
        "npx_helpers.py": ("from collections import defaultdict\nfrom hashlib import sha256\n"
                           "from pathlib import Path\nfrom io import StringIO\nimport csv,json\n" + helpers).encode(),
        "vt_apex_route_transfer.py": (HERE / "vt_apex_route_transfer.py").read_bytes(),
        "author_merge.py": VT["auth_merge"](args.author),
    }
    datasets = []
    bootstrap = ""
    if args.stage == "predict":
        gpu = f"enveda-075-0511-{c}-native-top5" if c != "e18057" else "enveda-075-0511-e18057-confirmation"
        refs = [f"{owner}/{gpu}/{args.version}"]
        if c in ("class1", "e18057"):
            ref, name = (CLASS1_ANON, "class1_anonymous_queries.parquet") if c == "class1" else (E180_ANON, "test.parquet")
            refs.append(ref)
            query = f"mounted({ref.split('/')[1]!r}, {name!r})"
        else:
            anonymous = (Path(VT["CONFIG"][c][2]) / "blind/test.parquet").read_bytes()
            if sha256(anonymous).hexdigest() != VT["CONFIG"][c][3]:
                raise ValueError("The anonymous query pack changed")
            files["query.parquet"] = anonymous
            query = "tmp/'query.parquet'"
        query_sha = E180_QUERY_SHA if c == "e18057" else VT["CONFIG"][c][3]
        if c == "mb110":
            refs.append(MB_CONTROL)
        call = f"predict({query}, out, {c!r}, {gpu!r}, {args.seal!r}, {n!r}, {query_sha!r}, {MB_CONTROL_SHA if c=='mb110' else None!r})"
    else:
        if args.seal == "0" * 64:
            raise ValueError("Read labels only after the actual prediction is sealed")
        refs = [f"{owner}/{slug}/{args.version}"]
        slug += "-score"
        datasets = [H["WHEEL"]]
        bootstrap = H["METRIC_BOOTSTRAP"]
        if c == "e18057":
            refs.append(E180_LABELS)
            labels = f"mounted({E180_LABELS.split('/')[1]!r}, 'labels.parquet')"
        else:
            data = label_file.read_bytes()
            if sha256(data).hexdigest() != label_sha:
                raise ValueError("The original label pack changed")
            files["labels.parquet"] = data
            labels = "tmp/'labels.parquet'"
        files["c39_request_cache.py"] = (FRONTIER / "virtual_np/c39_request_cache.py").read_bytes()
        call = f"grade({labels}, out, {slug.removesuffix('-score')!r}, {args.seal!r}, {label_sha!r}, {c!r})"
    for name, content in files.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    bundle = {name: H["pack"](content) for name, content in files.items()}
    program = f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{bootstrap}
out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='vt-apex-route-') as d:
    tmp=Path(d)
    for name,(compressed,pin) in {bundle!r}.items():
        raw=zlib.decompress(base64.b64decode(compressed))
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    from npx_helpers import mounted
    from vt_apex_route_transfer import predict,grade
    {call}
"""
    compile(program, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(program)
    metadata = dict(id=f"{owner}/{slug}", title=slug, code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=False, enable_internet=False,
                    dataset_sources=datasets, competition_sources=[], kernel_sources=refs,
                    docker_image=H["IMAGE"])
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=COUNTS)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--author", type=Path, default=Path(
        "/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb"))
    build(parser.parse_args())
