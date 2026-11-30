"""Stage the frozen NPX treatments in the original scoring notebook."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from production import build_candidate, definition, source_code
from production_expanded import source_code as expanded_source_code

HERE = Path(__file__).resolve().parent


def protect_head(before, after, raw_pc, reranked_pc, identify):
    if before[0] == after[0] or not raw_pc or not reranked_pc:
        return after
    old = identify(before[0])
    new = identify(after[0])
    if old is None or new is None or old == new:
        return after
    if old != identify(raw_pc[0]) or old != identify(reranked_pc[0]):
        return after
    index = next((i for i, smiles in enumerate(after) if identify(smiles) == old), None)
    if index is None:
        raise ValueError("The original NPX head must remain in the candidate slate")
    return [after[index], *after[:index], *after[index + 1:]]


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("Expected one occurrence of the audited upstream source")
    return source.replace(before, after)


def patch_npx(source, mode):
    if mode == "without":
        return replace_once(source, "_NPX_ON = True", "_NPX_ON = False")
    normalizer = definition(HERE.parent / "virtual_np/c39_request_cache.py", "identity_function")
    guard = definition(Path(__file__), "protect_head")
    source = replace_once(source, "def npx_run(", normalizer + "\n\n" + guard + "\n\ndef npx_run(")
    lookup = """                try:
                    _pc_raw = json.loads((Path(work) / "pc_lists.json").read_bytes())
                    _pc_fit = json.loads((Path(work) / "e004_candidate_inputs.json").read_bytes())["pubchem"]
                    _identify = identity_function()
                except (OSError, ValueError, KeyError):
                    _pc_raw, _pc_fit, _identify = {}, {}, None
                output = {}
                _npx_guard_count = 0
"""
    source = replace_once(source, "                output = {}\n", lookup)
    before = "                    output[mid] = npx_reorder(cands, p, tab)"
    after = """                    natural_order = npx_reorder(cands, p, tab)
                    output[mid] = (
                        protect_head(cands, natural_order, _pc_raw.get(mid, {}).get("pc", []),
                                     _pc_fit.get(mid, {}).get("pc", []), _identify)
                        if _identify else natural_order
                    )
                    _npx_guard_count += output[mid] != natural_order
                audit["protected_heads"] = _npx_guard_count"""
    source = replace_once(source, before, after)
    imports = "from collections import Counter\nfrom functools import lru_cache\n"
    return imports + source


def build(args):
    label = f"{args.npx}-npx"
    c41 = ""
    if args.c41:
        label += "-c41"
        c41 = source_code() + "\napply_rule(Path('/kaggle/working'))\n"
    if args.expanded_c41:
        label += "-expanded-c41"
        c41 = expanded_source_code()
    slug = "enveda-075-koushik-" + label
    build_candidate(args.source, args.metadata, args.out, args.owner, slug, "npx-replay-treatment", c41)
    path = args.out / "experiment.ipynb"
    book = json.loads(path.read_bytes())
    npx = "".join(book["cells"][21]["source"])
    if "def npx_run(" not in npx:
        raise ValueError("Expected the original NPX scoring cell")
    result = patch_npx(npx, args.npx)
    compile(result, label, "exec")
    book["cells"][21]["source"] = result.splitlines(keepends=True)
    if not c41:
        book["cells"].pop()
    raw = (json.dumps(book, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    if len(raw) >= 1_000_000:
        raise ValueError("The resulting notebook exceeds the observed Kaggle source limit")
    path.write_bytes(raw)
    print(f"{args.owner}/{slug} {len(raw)} bytes {sha256(raw).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "metadata", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--owner", default="jiyujia")
    parser.add_argument("--npx", choices=("protected", "without"), required=True)
    allocation = parser.add_mutually_exclusive_group()
    allocation.add_argument("--c41", action="store_true")
    allocation.add_argument("--expanded-c41", action="store_true")
    build(parser.parse_args())
