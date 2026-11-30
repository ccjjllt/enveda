"""Measure structure recall after the recent NP-MRD accession search is sealed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from npmrd_accession_delta import ISO_SHA, OWNER, ROOT, SIN_SHA, SLUG


def proof_labels():
    refs = ROOT / "data/references"
    evidence = json.loads((refs / "075-sinularia-formula-and-coverage-2026-11-28.json").read_bytes())
    sealed = evidence["result"]
    if evidence["status"] != "SCORED" or sealed["source_hashes"]["query"] != SIN_SHA:
        raise ValueError("Unbound Sinularia author cards")
    labels = {row["query"]: dict(accession=acc, identity=row["identity"], scans=row["expected_scans"])
              for acc, row in sealed["labels"].items() if row["query"] is not None}
    directory = ROOT / "artifacts/075-frontier/pure-isolates-2026/independent-scoring"
    seal = json.loads((directory / "scoring_seal.json").read_bytes())
    signed = (directory / "scoring_labels.json").read_bytes()
    old = json.loads((refs / "075-2026-new-natural-products-2026-11-28.json").read_bytes())
    if sha256(signed).hexdigest() != seal["scoring_labels_sha256"] or old["source_seal_sha256"] != seal["source_seal_sha256"]:
        raise ValueError("Unbound other author isolates")
    metrics = {r["raw_inchikey"]: [r["key"], r["heavy"]] for r in old["coverage"]["rows"]}
    cards = {record["full_structure_key"]: record["structure_card"].rsplit("/", 1)[-1] for record in old["sources"]}
    for query, row in json.loads(signed).items():
        raw = row["author_full_inchikey"]
        labels[query] = dict(accession=cards[raw], identity=metrics[raw], scans=sorted(row["source_spectra"]))
    if len(labels) != 5 or sum(len(row["scans"]) for row in labels.values()) != 10:
        raise ValueError("Exact author and query roster required")
    return labels


def grade(seal_pin, labels):
    from c39_request_cache import identity_function
    from rdkit import RDLogger

    def output(name, expected):
        p, = (p for p in Path("/kaggle/input").rglob(name) if SLUG in p.parts)
        raw = p.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Changed sealed search output " + name)
        return json.loads(raw)

    seal = output("npmrd_delta_seal.json", seal_pin)
    if seal["status"] != "sealed" or seal["query_hashes"] != {"sinularia": SIN_SHA, "two_other_isolates": ISO_SHA}:
        raise ValueError("Unbound public mass windows")
    delta = output("npmrd_delta_candidates.json", seal["candidates_sha256"])
    directory = output("npmrd_delta_metadata.json", seal["metadata_sha256"])
    if delta["windows"].keys() != labels.keys() or len(directory) != seal["catalog_rows"]:
        raise ValueError("Unexpected candidate or author record population")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    candidates = {k: identify(r["smiles"]) for k, r in delta["candidate_cards"].items()}
    rows = []
    for q, label in labels.items():
        source_scans = sorted(r["scan"] for r in delta["ranges"][q])
        if sorted(label["scans"]) != source_scans:
            raise ValueError("Author labels no longer bind to sealed scans")
        truth = (label["identity"][0], tuple(tuple(x) for x in label["identity"][1]))
        results = dict(accession=label["accession"], present_in_recent_browse=label["accession"] in directory,
                       has_monoisotopic_mass=directory.get(label["accession"]) is not None, cases=len(source_scans))
        for tag in ("native", "widened"):
            eligible = [r["accession"] for r in delta["windows"][q] if r[tag + "_scans"]]
            results[tag] = dict(rows=len(eligible), unique_structures=len({candidates[k] for k in eligible} - {None}),
                                true_accessions=[k for k in eligible if candidates[k] == truth])
        rows.append(results)
    report = dict(status="scored", queries=len(rows), seal_sha256=seal_pin, records=seal["catalog_rows"],
                  catalog_target_cards=sum(x["present_in_recent_browse"] for x in rows),
                  native_recall=sum(bool(x["native"]["true_accessions"]) for x in rows),
                  widened_recall=sum(bool(x["widened"]["true_accessions"]) for x in rows),
                  rows=rows, license=seal["license"],
                  scope="Retrospective catalog recency diagnostic. The five source-published isolate identities were known before choosing this recent accession lane. Only hashed precursor fields enter retrieval. No result extrapolates to held-out competition structures.")
    (Path("/kaggle/working") / "npmrd_delta_result.json").write_text(json.dumps(report, indent=2) + "\n")


def build(out, seal, version):
    from inspect import getsource

    if len(seal) != 64 or not all(c in "0123456789abcdef" for c in seal):
        raise ValueError("Pin the completed candidate search seal before joining labels")
    common = run_path(str(ROOT / "rounds/075-frontier/virtual_np/build.py"))
    identity = (ROOT / "rounds/075-frontier/virtual_np/c39_request_cache.py").read_text()
    code = ("import json,sys,subprocess,tempfile\nfrom hashlib import sha256\nfrom pathlib import Path\n"
            "inputs=Path('/kaggle/input')\n" + common["METRIC_BOOTSTRAP"] + "\n"
            + f"SLUG={SLUG!r}\nISO_SHA={ISO_SHA!r}\nSIN_SHA={SIN_SHA!r}\n"
            + getsource(grade)
            + f"\nwith tempfile.TemporaryDirectory() as d:\n    Path(d,'c39_request_cache.py').write_text({identity!r})\n"
              f"    sys.path.insert(0,d)\n    grade({seal!r},{proof_labels()!r})\n")
    name = SLUG + "-score"
    compile(code, name, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    cfg = dict(id=OWNER + "/" + name, title=name, code_file="run.py", language="python", kernel_type="script",
               is_private=True, enable_internet=False, enable_gpu=False, docker_image=common["IMAGE"],
               dataset_sources=[common["WHEEL"]], competition_sources=[], kernel_sources=[f"{OWNER}/{SLUG}/{version}"])
    (out / "kernel-metadata.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--version", default=1, type=int)
    build(**vars(parser.parse_args()))
