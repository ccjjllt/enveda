"""Extend the fixed native-adduct ranking comparison to the verified ammonium windows."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

import native_adduct_listwise_probe as original


SLUG = "enveda-075-e180-native-ammonium-probe"
AMMONIUM = "[M+NH4]+"


def build(out, feature_ref, feature_pin, candidate_ref, candidate_pin):
    base_pin = original.build(out, feature_ref, feature_pin, candidate_ref, candidate_pin)
    runtime = out / "run.py"
    source = runtime.read_text()
    node, = (n for n in ast.parse(source).body if isinstance(n, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == "IONS" for target in n.targets))
    if ast.literal_eval(node.value) != original.IONS or sha256(source.encode()).hexdigest() != base_pin:
        raise ValueError("The original three-adduct fit must be reproducible before adding ammonium")
    lines = source.splitlines(keepends=True)
    ions = (*original.IONS, AMMONIUM)
    lines[node.lineno - 1:node.end_lineno] = [f"IONS = {ions!r}\n"]
    updated = "".join(lines)
    compile(updated, SLUG, "exec")
    runtime.write_text(updated)

    path = out / "kernel-metadata.json"
    metadata = json.loads(path.read_bytes())
    metadata.update(id=f"jiyujia/{SLUG}", title=SLUG)
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(updated.encode()).hexdigest(), base_runtime_sha256=base_pin, ions=ions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--feature-ref", required=True)
    cli.add_argument("--feature-pin", required=True)
    cli.add_argument("--candidate-ref", required=True)
    cli.add_argument("--candidate-pin", required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
