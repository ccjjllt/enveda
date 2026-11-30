"""Build CPU-only C41/NPX prediction and scoring notebooks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import CFG, functions

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent


def build(args):
    owner, label_sha, label_path, _ = CFG[args.cohort]
    stem = f"enveda-075-{args.cohort}"
    slug = stem + "-cascade-consensus"
    npx = stem + "-npx-cascade"
    real = stem + "-real-stage-replay"
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "summary"])
    parts = {
        "cascade_consensus.py": (HERE / "cascade_consensus.py").read_bytes(),
        "frozen.py": ("import json\nfrom collections import defaultdict\nfrom pathlib import Path\n"
                      "from hashlib import sha256\n" + helpers).encode(),
        "c39_request_cache.py": (FRONTIER / "virtual_np/c39_request_cache.py").read_bytes(),
        "allocations.py": ("\n\n".join([
            functions(HERE / "protected_tail.py", ["last_five_new"]),
            functions(HERE / "pc_positions.py", ["consensus_allocation"]),
            functions(HERE / "expanded_consensus.py", ["expanded_consensus"]),
        ])).encode(),
    }
    if args.stage == "predict":
        pins = (args.npx_seal, args.trace_seal)
        parents = [f"{owner}/{npx}/{args.npx_version}", f"{owner}/{real}/{args.trace_version}"]
        call = f"predict({args.cohort!r}, {npx!r}, {args.npx_seal!r}, {real!r}, {args.trace_seal!r})"
    else:
        pins = (args.seal,)
        parents = [f"{owner}/{slug}/{args.version}"]
        labels = label_path.read_bytes()
        if sha256(labels).hexdigest() != label_sha:
            raise ValueError("Wrong private labels")
        parts["labels.parquet"] = labels
        call = f"score(tmp, {slug!r}, {args.seal!r}, {label_sha!r})"
        slug += "-score"
    if any(p is None or len(p) != 64 or any(c not in "0123456789abcdef" for c in p) for p in pins):
        raise ValueError("Pin the exact source seal SHA256")
    common = run_path(str(FRONTIER / "virtual_np/build.py"))
    for name, content in parts.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    archive = {name: common["pack"](content) for name, content in parts.items()}
    program = f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='cascade-consensus-') as directory:
    tmp=Path(directory)
    for filename,(encoded,digest) in {archive!r}.items():
        data=zlib.decompress(base64.b64decode(encoded))
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(filename)
        (tmp/filename).write_bytes(data)
    sys.path.insert(0,directory)
    from cascade_consensus import predict,score
    {call}
"""
    compile(program, slug, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(program)
    meta = dict(id=f"{owner}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_internet=False, enable_gpu=False, kernel_sources=parents,
                dataset_sources=[common["WHEEL"]], competition_sources=[], docker_image=common["IMAGE"])
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("mb110", "np60", "class1"))
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--npx-seal")
    parser.add_argument("--trace-seal")
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--npx-version", type=int, default=1)
    parser.add_argument("--trace-version", type=int, default=1)
    build(parser.parse_args())
