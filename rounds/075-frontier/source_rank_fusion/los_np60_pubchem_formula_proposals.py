"""Seal the anonymous NP60 C34 and COCONUT formula arms for PubChem capture."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from los_blind_formula_probe import PROPOSAL_FILE, PROPOSAL_SEAL, heavy
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-np60-pubchem-proposals"
CASES = 60
SPECTRA = 98
ARMS = ("catalog_top5", "c34_mass_top5")
SOURCES = {
    "koushik": "jiyujia/enveda-075-0511-np60-native-top5/1",
    "formula": "jiyujia/enveda-075-np60-catalog-novelty/1",
}
PINS = {
    "query_sha256": "2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4",
    "koushik_seal": "8f08c9f303cac913ddb946dc95bc8bd09ad306e9b5898afb058b902f89dd4de7",
    "c34_lists": "ee1b424851860bc77d293fdb16fd0c80d288337a9c1428caf9c205cad9f63f7f",
    "formula_seal": "881eac86ae4b7bf00921cb1bb9d01d5d7ea031dddc8310c315bfc4bbb6fca959",
    "formula_pool": "da8eb9627c79d428cbd4974e768c1685d2e8564d077d45df3d7690802a2eb2b8",
}
POLICY = (
    "The COCONUT arm preserves the first five formula proposals from its sealed protonated-only ranking; "
    "queries without a protonated acquisition abstain. The C34 arm preserves the first five distinct "
    "neutral single-component Hill formulas without explicit isotopes in the original C34 structure order. "
    "The C34 arm is independent of the COCONUT protonated roster and neither arm supplies structures or labels."
)


def proposal(out):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Unexpected competition RDKit revision")
    RDLogger.DisableLog("rdApp.*")
    c34_path = mounted(SOURCES["koushik"].split("/")[1], "np60_koushik_seal.json")
    catalog_path = mounted(SOURCES["formula"].split("/")[1], "np60_catalog_novelty_seal.json")
    c34 = checked(c34_path, PINS["koushik_seal"])
    catalog = checked(catalog_path, PINS["formula_seal"])
    archived = checked(c34_path.with_name("pc_lists.json"), PINS["c34_lists"])
    proposed = checked(catalog_path.with_name("np60_catalog_novelty_pool.json"), PINS["formula_pool"])["queries"]
    if (any(seal["status"] != "sealed" or seal["queries_sha256"] != PINS["query_sha256"]
            for seal in (c34, catalog))
            or (c34["queries"], catalog["cases"], catalog["scans"]) != (CASES, CASES, SPECTRA)
            or catalog["pool_sha256"] != PINS["formula_pool"]
            or len(archived) != CASES or archived.keys() != proposed.keys()
            or catalog["protonated_cases"] != 47 or sum(row is not None for row in proposed.values()) != 47):
        raise ValueError("The sealed C34 lists and COCONUT proposals do not cover the same NP60 cohort")

    per_query, signatures = {}, {}
    counters = {"catalog_abstain": 0, "c34_invalid_or_charged_or_disconnected": 0, "c34_explicit_isotope": 0}
    for mid in sorted(archived):
        source = proposed[mid]
        if source is None:
            counters["catalog_abstain"] += 1
        catalog_order = [hill(text) for text in source["catalog"][:5]] if source is not None else []
        if None in catalog_order or len(set(catalog_order)) != len(catalog_order):
            raise ValueError("Invalid or repeated sealed COCONUT formula")

        c34_order = []
        for smiles in archived[mid]["pc"]:
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
                counters["c34_invalid_or_charged_or_disconnected"] += 1
                continue
            if any(atom.GetIsotope() for atom in mol.GetAtoms()):
                counters["c34_explicit_isotope"] += 1
                continue
            formula = hill(CalcMolFormula(mol))
            if formula is None:
                raise ValueError("Cannot derive a neutral formula from a valid C34 candidate")
            if formula not in c34_order:
                c34_order.append(formula)
                if len(c34_order) == 5:
                    break
        per_query[mid] = dict(zip(ARMS, (catalog_order, c34_order), strict=True))
        for formula in (*catalog_order, *c34_order):
            signatures[formula] = heavy(formula)

    if not signatures or not any(arms["c34_mass_top5"] for arms in per_query.values()):
        raise ValueError("No valid C34 formulas for the NP60 transfer")
    payload_sha = emit(out / PROPOSAL_FILE, dict(per_query=per_query, formula_to_heavy=signatures))
    seal_sha = emit(out / PROPOSAL_SEAL, dict(
        status="sealed", cohort="np60", cases=CASES, spectra=SPECTRA, arms=list(ARMS), inputs=PINS, sources=SOURCES,
        proposal_sha256=payload_sha, distinct_formulas=len(signatures),
        distinct_heavy_compositions=len(set(signatures.values())), counters=counters,
        queries_with_proposals={arm: sum(bool(row[arm]) for row in per_query.values()) for arm in ARMS}, policy=POLICY,
    ))
    print(json.dumps(dict(proposal_sha256=payload_sha, seal_sha256=seal_sha, cases=CASES), sort_keys=True), flush=True)


def build(out):
    references = ROOT / "data/references"
    stock = json.loads((references / "075-0511-np60-native-top5-2026-11-28.json").read_bytes())
    trace = json.loads((references / "075-np60-real-stage-replay-2026-11-28.json").read_bytes())["result"]["blind"]
    catalog = json.loads((references / "075-np60-catalog-novelty-2026-11-28.json").read_bytes())
    if (stock["gpu_status"] != "COMPLETE" or stock["gpu_notebook"] != SOURCES["koushik"]
            or stock["input_sha256"] != PINS["query_sha256"] or stock["gpu_seal_sha256"] != PINS["koushik_seal"]
            or trace["status"] != "sealed" or trace["gpu_sha256"] != PINS["koushik_seal"]
            or trace["source_files"]["pc_lists.json"] != PINS["c34_lists"]
            or catalog["prediction_status"] != "COMPLETE" or catalog["prediction"] != SOURCES["formula"]
            or catalog["seal_sha256"] != PINS["formula_seal"] or catalog["seal"]["pool_sha256"] != PINS["formula_pool"]
            or catalog["seal"]["queries_sha256"] != PINS["query_sha256"]):
        raise ValueError("The locally verified NP60 source receipts do not match the fixed input versions")

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("CASES", "SPECTRA", "ARMS", "SOURCES", "PINS", "POLICY", "PROPOSAL_FILE", "PROPOSAL_SEAL")
    source = "\n\n".join((
        "from functools import lru_cache\nfrom hashlib import sha256\nimport json,re,subprocess,sys\n"
        "from pathlib import Path\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"],
        "\n".join(f"{name} = {globals()[name]!r}" for name in names),
        functions(HERE.parent / "formula_fiddle/catalog_prior.py", ("checked", "mounted", "digest", "emit", "hill")),
        getsource(heavy), getsource(proposal), "proposal(out)\n",
    ))
    compile(source, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                    competition_sources=[], kernel_sources=list(SOURCES.values()), dataset_sources=[common["WHEEL"]])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return sha256(source.encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(build(parser.parse_args().out))
