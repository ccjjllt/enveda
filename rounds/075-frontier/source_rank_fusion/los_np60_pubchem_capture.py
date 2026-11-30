"""Slice the sealed PubChem CID/SMILES archive for the blind NP60 formula arms."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import los_np60_pubchem_formula_proposals as np60
import los_pubchem_direct_capture as shared
from los_prefix_formula_candidates import replace_once


SLUG = "enveda-075-np60-pubchem-capture"
PROPOSAL_REF = f"{np60.OWNER}/{np60.SLUG}/1"
SNAPSHOT_REF = f"{shared.OWNER}/{shared.SLUG}/1"
SNAPSHOT_SEAL = "65922f01701478901864e32d004882c428e6b7d7ee16ec5414a7a162ac1a98af"
SCANNER_SHA = "297e56ebd79a3cf3beafe2a46cf6d5decb183e7e8cd09c546b6db94411533986"


def proposal_formulas(pin, shard_index, shard_count):
    if (shard_index, shard_count) != (0, 1):
        raise ValueError("The NP60 package scans one complete formula shard")
    root = mounted(PROPOSAL_REF.split("/")[1], PROPOSAL_SEAL)
    seal = checked(root, pin)
    payload = checked(root.with_name(PROPOSAL_FILE), seal["proposal_sha256"])
    roster = payload["per_query"]
    if (payload.keys() != {"per_query", "formula_to_heavy"}
            or seal["status"] != "sealed" or seal["cohort"] != "np60"
            or seal["inputs"] != NP60_PINS or seal["sources"] != NP60_SOURCES
            or (seal["cases"], seal["spectra"], len(roster)) != (CASES, SPECTRA, CASES)
            or seal["arms"] != list(ARMS) or seal["counters"]["catalog_abstain"] != 13
            or any(not mid or row.keys() != set(ARMS) for mid, row in roster.items())
            or any(not isinstance(items, list) or len(items) > 5
                   or any(not isinstance(formula, str) or hill(formula) != formula for formula in items)
                   or len(set(items)) != len(items) for row in roster.values() for items in row.values())
            or seal["queries_with_proposals"] != {arm: sum(bool(row[arm]) for row in roster.values()) for arm in ARMS}):
        raise ValueError("The sealed NP60 nominations differ from the two frozen blind arms")

    formulas = sorted({formula for row in roster.values() for items in row.values() for formula in items})
    compositions = {formula: heavy(formula) for formula in formulas}
    if (not formulas or len(formulas) != seal["distinct_formulas"]
            or compositions != payload["formula_to_heavy"]
            or len(set(compositions.values())) != seal["distinct_heavy_compositions"]):
        raise ValueError("The NP60 formula union differs from its sealed heavy compositions")
    assignment_sha = sha256(json.dumps([formulas], separators=(",", ":")).encode()).hexdigest()
    return seal, formulas, compositions, assignment_sha, [0]


def np60_runtime(source, proposal_ref, proposal_seal):
    tree = ast.parse(source)
    launch, = (node for node in ast.walk(tree) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Name) and node.func.id == "capture_pubchem")
    if len(launch.args) != 5 or launch.keywords:
        raise ValueError("The shared PubChem launcher's scan entry point changed")
    launch_source = ast.get_source_segment(source, launch)
    native_cap, pending_cap = map(ast.literal_eval, launch.args[3:])
    # The common offline launcher already embeds the pinned C++ scanner and stream verification.
    # Replace only the cohort-specific nomination reader and its inputs.
    replacements = {
        "CASES": f"CASES={np60.CASES!r}",
        "SPECTRA": f"SPECTRA={np60.SPECTRA!r}",
        "ARMS": f"ARMS={np60.ARMS!r}",
        "PROPOSAL_SLUG": f"PROPOSAL_REF={proposal_ref!r}",
        "E180_PINS": f"NP60_PINS={np60.PINS!r}\nNP60_SOURCES={np60.SOURCES!r}",
        "PREFIX_WEIGHTS": "",
    }
    nodes = {node.targets[0].id: ast.get_source_segment(source, node) for node in tree.body
             if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id in replacements}
    if nodes.keys() != replacements.keys():
        raise ValueError("The shared PubChem launcher's nomination configuration changed")
    for name, replacement in replacements.items():
        source = replace_once(source, nodes[name], replacement)
    source = replace_once(source, getsource(shared.capture.proposal_formulas), getsource(proposal_formulas))
    source = replace_once(source, getsource(shared.capture.partition), "")
    source = replace_once(source, 're.search(r"H([1-9][0-9]*)?", formula)',
                          're.search(r"H(?![a-z])([1-9][0-9]*)?", formula)')
    source = replace_once(source, "baseline = dict(proposal_seal_sha256=pin,",
                          'baseline = dict(cohort="np60", proposal_ref=PROPOSAL_REF, proposal_seal_sha256=pin,')
    return replace_once(source, launch_source,
                        f"capture_pubchem(tmp,out,{proposal_seal!r},{native_cap},{pending_cap})")


def build(out, proposal_ref, proposal_seal, snapshot_ref, snapshot_seal,
          native_cap=shared.NATIVE_CAP, pending_cap=shared.PENDING_CAP):
    if proposal_ref != PROPOSAL_REF or not re.fullmatch(r"[0-9a-f]{64}", proposal_seal or ""):
        raise ValueError("Provide the exact NP60 proposal /1 and its seal SHA-256")
    if (snapshot_ref, snapshot_seal) != (SNAPSHOT_REF, SNAPSHOT_SEAL):
        raise ValueError("Use the verified PubChem raw archive /1 and its capture seal SHA-256")
    with TemporaryDirectory(prefix="np60-pubchem-base-") as tmp:
        base = Path(tmp)
        package = shared.build(base, native_cap=native_cap, pending_cap=pending_cap,
                               snapshot_ref=snapshot_ref, snapshot_seal=snapshot_seal)
        if package["scanner_sha256"] != SCANNER_SHA:
            raise ValueError("The shared PubChem scanner differs from the frozen E180 archive capture")
        source = np60_runtime((base / "run.py").read_text(), proposal_ref, proposal_seal)
        metadata = json.loads((base / "kernel-metadata.json").read_bytes())
    if (metadata["kernel_sources"][-1] != snapshot_ref or len(metadata["kernel_sources"]) != 2
            or metadata["enable_internet"] or metadata["enable_gpu"] or not metadata["is_private"]
            or metadata["competition_sources"] or metadata["dataset_sources"]):
        raise ValueError("The shared PubChem launcher no longer produces the required offline CPU package")
    metadata.update(id=f"{np60.OWNER}/{SLUG}", title=SLUG, kernel_sources=[proposal_ref, snapshot_ref])
    compile(source, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(source)
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(source.encode()).hexdigest(), slug=SLUG,
                mounts=metadata["kernel_sources"], archive_sha256=shared.CORPUS_SHA, scanner_sha256=SCANNER_SHA,
                artifacts=[shared.capture.NATIVE, shared.capture.PENDING, shared.capture.SEAL])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--proposal-ref", required=True)
    cli.add_argument("--proposal-seal", required=True)
    cli.add_argument("--snapshot-ref", required=True)
    cli.add_argument("--snapshot-seal", required=True)
    cli.add_argument("--native-cap", type=int, default=shared.NATIVE_CAP)
    cli.add_argument("--pending-cap", type=int, default=shared.PENDING_CAP)
    print(json.dumps(build(**vars(cli.parse_args()))))
