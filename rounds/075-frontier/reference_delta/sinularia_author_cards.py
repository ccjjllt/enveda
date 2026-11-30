"""Recover public NP-MRD entries and score the previously frozen formula ranks."""

from hashlib import sha256
import json
import math
import re

from sinularia_blind import load_queries
from formula_results import formula_results

RAW = "enveda-075-sinularia-raw-blind"
FORMULA = "enveda-075-sinularia-formula"
QUERY_SHA = "6d0a7e272a33380db8d0df2a62bba02d848406bcab9f5a70f1df6abf5de0fd20"
PREDICTION_SHA = "210e2d3cee58f9d691b02b4a7034d6ff6244847f91c866d7b68a1f127e5f4271"
SEAL_SHA = "c64c779b19403520ab1d29b26a6e8ec3e9baf00abdc5f5763bb4cf317491e223"
SITE = "https://np-mrd.org"
ACCESSIONS = ("NP0352097", "NP0352098", "NP0352100", "NP0352102")


def mount(root, slug, filename, digest=None):
    path, = [p for p in root.rglob(filename) if slug in p.parts]
    content = path.read_bytes()
    if digest is not None and sha256(content).hexdigest() != digest:
        raise ValueError(f"Content changed for {slug}/{filename}")
    return content


def verified_card(record, body):
    accession = record["npmrd"]
    text = body.decode("utf-8")
    fields = dict(re.findall(r"^>\s+<([A-Z_]+)>[^\S\r\n]*\r?\n([^\r\n]+)", text, flags=re.MULTILINE))
    mass = float(fields["EXACT_MASS"])
    if (fields["DATABASE_ID"] != accession or fields["DATABASE_NAME"] != "NP-MRD"
        or fields["INCHI_KEY"] != record["raw_inchikey"] or not text.rstrip().endswith("$$$$")
        or fields["INCHI_IDENTIFIER"].split("/")[1] != fields["FORMULA"]
        or not math.isfinite(mass) or mass <= 0 or not fields["SMILES"]):
        raise ValueError(f"Author source does not describe frozen identity {accession}")
    return dict(source=f"{SITE}/structures/natural_products/{accession}/download.sdf",
                sha256=sha256(body).hexdigest(), smiles=fields["SMILES"], formula=fields["FORMULA"], mass=mass,
                raw_inchikey=fields["INCHI_KEY"], inchi=fields["INCHI_IDENTIFIER"])


def score(root, out, source_dir):
    query = mount(root, RAW, "anonymous_sinularia_queries.json", QUERY_SHA)
    prep_blob = mount(root, RAW, "sinularia_preparation.json")
    preparation = json.loads(prep_blob)
    seal = json.loads(mount(root, FORMULA, "sinularia_formula_seal.json", SEAL_SHA))
    prediction = json.loads(mount(root, FORMULA, "sinularia_formula_predictions.json", PREDICTION_SHA))
    if seal["query_sha256"] != QUERY_SHA or seal["prediction_sha256"] != PREDICTION_SHA or preparation["query_sha256"] != QUERY_SHA:
        raise ValueError("Sealed source and predictions no longer match")
    groups = load_queries(query, QUERY_SHA)
    if groups.keys() != prediction.keys() or len(groups) != 3:
        raise ValueError("Unexpected A/B/D prediction roster")
    out.mkdir(parents=True, exist_ok=True)
    labels, cards, unavailable = {}, {}, {}
    if {r["npmrd"] for r in preparation["receipts"]} != set(ACCESSIONS):
        raise ValueError("Unexpected set of published structures")
    for record in preparation["receipts"]:
        acc = record["npmrd"]
        card_blob = (source_dir / f"{acc}.sdf").read_bytes()
        card = verified_card(record, card_blob)
        cards[acc] = card
        (out / f"{acc}.sdf").write_bytes(card_blob)
        selected = record.get("selection", [])
        if not selected:
            unavailable[acc] = "no_retained_spectra"
            continue
        ids = {scan["molecule_id"] for scan in selected}
        if len(ids) != 1 or len(selected) != record["selected_scans"]:
            raise ValueError(f"Ambiguous study-to-spectrum assignment for {acc}")
        query_id, = ids
        labels[acc] = dict(query=query_id, expected_scans=sorted(r["spectrum_id"] for r in selected), **card)
    if {r["query"] for r in labels.values()} != groups.keys() or len(labels) != len(groups):
        raise ValueError("Source card labels do not cover the frozen spectral roster exactly once")
    result = dict(status="scored",
                  raw="zhuating/" + RAW + "/2", prediction="zhuating/" + FORMULA + "/1",
                  query_sha256=QUERY_SHA, prediction_sha256=PREDICTION_SHA, seal_sha256=SEAL_SHA,
                  preparation_sha256=sha256(prep_blob).hexdigest(),
                  formula=formula_results(labels, prediction, groups),
                  cards=cards, unavailable=unavailable)
    (out / "sinularia_author_score.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
