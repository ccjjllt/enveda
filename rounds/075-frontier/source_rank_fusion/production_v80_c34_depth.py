"""Export the next 75 C34 candidates from the frozen v4 scoring pass."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path

from production_npx import replace_once


V4_SOURCE_SHA = "9411e9065d97696f68fcde749f05b403d7fd923f3a651b33a0860d0d3c8589bf"
V4_META_SHA = "2cb696a4e739541b1a0ea6d2c9c20cfe1e123e702eb976cc3ddf6d128e9fc4a9"
SLUG = "enveda-075-v80-c34-depth-capture"
ARCHIVE_CELL, C34_CELL = 4, 34
DEPTH_FILE = "pc_depth.json"
DEPTH_RECEIPT = "pc_depth_sidecar_receipt.json"


def archived_literal(cell, name):
    values = [node.value for node in ast.parse(cell).body if isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name]
    value, = values
    return ast.get_source_segment(cell, value), ast.literal_eval(value)


def serialize(notebook):
    return (json.dumps(notebook, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def patch_selection(v17):
    stock_loop = "    for j in order:\n"
    frontier = "    frontier = iter(order)\n    for j in frontier:\n"
    v17 = replace_once(v17, stock_loop, frontier)
    stock_return = "    return mid, out, out_s, out_k, diag\n"
    tail = """    try:
        deep_tail, deep_seen = [], set(seen)
        for row in frontier:
            deep_key = keyc[row] if row in keyc else chem.score_key(smis[idx[row]])
            if deep_key is None or deep_key in deep_seen or deep_key in _W['pool_keys']:
                continue
            deep_seen.add(deep_key)
            deep_tail.append((smis[idx[row]], float(sc[row]), deep_key))
            if len(deep_tail) >= 75:
                break
        diag['depth_tail'] = deep_tail
    except Exception:
        diag['depth_tail_failed'] = True
"""
    return replace_once(v17, stock_return, tail + stock_return)


def patch_runner(runner):
    runner = replace_once(runner, "    res = {}\n", "    res, depth = {}, {}\n    depth_errors = 0\n")
    after_record = "            if (k + 1) % 25 == 0 or k + 1 == len(tasks):\n"
    runner = replace_once(runner, after_record, """            tail = d.get('depth_tail', ())
            depth_errors += int(d.get('depth_tail_failed', False))
            depth[mid] = dict(pc=smis + [t[0] for t in tail], pc_fz=fzs + [t[1] for t in tail],
                              pc_keys=keys + [t[2] for t in tail], target=extra[mid]['target'])
""" + after_record)
    old_write = "    json.dump(res, open(OUT, 'w'))\n"
    new_write = f"""    try:
        from hashlib import file_digest
        from pathlib import Path
        target = Path(OUT).with_name({DEPTH_FILE!r})
        scratch = target.with_suffix('.json.tmp')
        with scratch.open('w') as handle:
            json.dump(depth, handle, separators=(',', ':'), allow_nan=False)
        with scratch.open('rb') as handle:
            depth_pin = file_digest(handle, 'sha256').hexdigest()
        with open(OUT, 'rb') as handle:
            head_pin = file_digest(handle, 'sha256').hexdigest()
        scratch.replace(target)
        manifest = dict(status='exported', depth_sha256=depth_pin, stock_sha256=head_pin,
                        molecules=len(depth), limit=100, original_limit=25,
                        tails=sum(max(0, len(row['pc'])-25) for row in depth.values()),
                        per_query_failures=depth_errors)
        report = target.with_name({DEPTH_RECEIPT!r})
        temporary = report.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(manifest, indent=2)+'\\n')
        temporary.replace(report)
    except Exception as exc:
        print('C34 reservoir export failed', type(exc).__name__, flush=True)
"""
    return replace_once(runner, old_write, old_write + new_write)


def patch_archive(cell):
    source_token, encoded = archived_literal(cell, "FROZEN_B64")
    digest_token, expected = archived_literal(cell, "FROZEN_SHA256")
    raw = base64.b64decode(encoded, validate=True)
    if sha256(raw).hexdigest() != expected:
        raise ValueError("The authentic inner v4 notebook hash differs")
    notebook = json.loads(raw)
    before = ["".join(c["source"]) for c in notebook["cells"]]
    block = before[C34_CELL]
    _, core = archived_literal(block, "CORE")
    if core.count("K = 25\n") != 1:
        raise ValueError("The original 25-candidate C34 limit differs")
    for name, patch in (("V17_PATCH", patch_selection), ("RUNNER", patch_runner)):
        token, value = archived_literal(block, name)
        extension = patch(value)
        compile(extension, f"{SLUG}:{name}", "exec")
        block = replace_once(block, token, repr(extension))
    compile(block, f"{SLUG}:inner{C34_CELL}", "exec")
    notebook["cells"][C34_CELL]["source"] = block.splitlines(keepends=True)
    after = ["".join(c["source"]) for c in notebook["cells"]]
    if [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b] != [C34_CELL]:
        raise ValueError("Unexpected inner pipeline change outside the C34 exporter")
    extended = serialize(notebook)
    sha = sha256(extended).hexdigest()
    cell = replace_once(cell, source_token, repr(base64.b64encode(extended).decode("ascii")))
    cell = replace_once(cell, digest_token, repr(sha))
    compile(cell, f"{SLUG}:outer{ARCHIVE_CELL}", "exec")
    return cell, expected, sha


def build(base, out):
    source = (base / "experiment.ipynb").read_bytes()
    meta = (base / "kernel-metadata.json").read_bytes()
    if sha256(source).hexdigest() != V4_SOURCE_SHA or sha256(meta).hexdigest() != V4_META_SHA:
        raise ValueError("Use the same frozen v4 notebook and metadata already in the Kaggle queue")
    notebook, metadata = json.loads(source), json.loads(meta)
    cell = notebook["cells"][ARCHIVE_CELL]
    extended, frozen_pin, inner_pin = patch_archive("".join(cell["source"]))
    cell["source"] = extended.splitlines(keepends=True)
    payload = serialize(notebook)
    if len(payload) >= 1_000_000:
        raise ValueError("The candidate-export notebook is over the Kaggle byte limit")
    metadata.update(id=f"jiyujia/{SLUG}", title=SLUG)
    metadata_raw = (json.dumps(metadata, indent=2) + "\n").encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / "experiment.ipynb").write_bytes(payload)
    (out / "kernel-metadata.json").write_bytes(metadata_raw)
    result = dict(status="packaged", candidate=metadata["id"], original_sha256=V4_SOURCE_SHA,
                  original_inner_sha256=frozen_pin, patched_inner_sha256=inner_pin,
                  notebook_sha256=sha256(payload).hexdigest(), metadata_sha256=sha256(metadata_raw).hexdigest(),
                  notebook_bytes=len(payload), changed_outer_cells=[ARCHIVE_CELL], changed_inner_cells=[C34_CELL],
                  sidecars=[DEPTH_FILE, DEPTH_RECEIPT], competition_submission=False)
    (out / "c34_depth_candidate_seal.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
