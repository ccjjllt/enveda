"""Package blind UltraMS scoring on the exact archived E180121 C41 slots."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import sys


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-ultrams-e180121-blind"
PREDICTIONS = "ultrams_e180121_predictions.json"
SEAL = "ultrams_e180121_prediction_seal.json"
PAIRED_WRONG_CASES = 112
METHODS = ("c41", "ultrams", "rrf25", "rrf25_hold_head", "wrong_spectrum")
POLICY = (
    "Use all 299 measured protonated timsTOF spectra and the exact 25 archived C41 PubChem candidate "
    "literals per query. Score each candidate by average cosine over its measured spectra using the "
    "released author projection. Fuse the original and UltraMS ranks equally with offset 25, using "
    "the original C41 order for ties. The held-head arm restores original slot zero to the top of the "
    "fused order. Match wrong-fragment donors by the frozen CR1 rule, keeping the recipient precursor "
    "and number of scans fixed. Every arm keeps the same 25 archived slots."
)


def scoring_spectrum(target, fragments):
    return dict(mz=fragments["ms2_mzs"], intensity=fragments["ms2_normalized_intensities"],
                precursor_mz=target["precursor_mz"])


def collect_spectra(groups, donors=None):
    spans, rows = {}, []
    for q, scans in groups.items():
        if donors is not None and q not in donors:
            continue
        fragments = scans if donors is None else groups[donors[q]["id"]]
        start = len(rows)
        rows.extend(scoring_spectrum(target, source) for target, source in zip(scans, fragments, strict=True))
        spans[q] = slice(start, len(rows))
    return rows, spans


def score_order(scores):
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))


def make_orders(stock, measured, wrong):
    ultrams = score_order(measured)
    by_ultrams = {i: rank for rank, i in enumerate(ultrams, 1)}
    joint = sorted(range(len(stock)), key=lambda i: (-(1 / (26 + i) + 1 / (25 + by_ultrams[i])), i))
    held = [0] + [i for i in joint if i != 0]
    ranks = dict(ultrams=ultrams, rrf25=joint, rrf25_hold_head=held)
    orders = dict(c41=list(stock), **{key: [stock[i] for i in order] for key, order in ranks.items()})
    orders["wrong_spectrum"] = [stock[i] for i in score_order(wrong)] if wrong is not None else None
    return orders


def predict(out, pins):
    from time import monotonic

    import numpy as np
    from rdkit import RDLogger, rdBase

    from author_scoring import AuthorScorer
    from ultrams_assets import locate_assets

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("The candidate audit requires the official RDKit runtime")
    RDLogger.DisableLog("rdApp.*")
    start = monotonic()
    groups = read_scans()
    donors = matching_donors(groups)
    representatives = {q: min(group, key=lambda r: (abs(r["collision_energy_ev"][0] - 40), r["spectrum_id"]))
                       for q, group in groups.items()}
    baseline = first_formula_slots(representatives)
    measured_scans, measured_spans = collect_spectra(groups)
    wrong_scans, wrong_spans = collect_spectra(groups, donors)
    if (baseline.keys() != groups.keys() or len(measured_scans) != SCANS or len(donors) != PAIRED_WRONG_CASES
            or wrong_spans.keys() != donors.keys()):
        raise ValueError("The archived spectra, candidate pool or donor matches changed")

    scorer = AuthorScorer(*locate_assets(pins["assets_ref"], pins["assets"]), device="cpu")
    measured_rows = scorer.encode_spectra(measured_scans, batch_size=32)
    wrong_rows = scorer.encode_spectra(wrong_scans, batch_size=32)
    literals = sorted({literal for case in baseline.values() for literal in case["c41"]})
    candidate_rows = scorer.encode_smiles(literals, batch_size=16)
    sizes = (len(measured_scans), len(wrong_scans), len(literals))
    if any(rows.shape != (size, 768) or not np.isfinite(rows).all()
           for rows, size in zip((measured_rows, wrong_rows, candidate_rows), sizes, strict=True)):
        raise ValueError("The released encoders returned an invalid embedding array")

    literal_rows = {literal: i for i, literal in enumerate(literals)}
    predictions = {}
    for q, scans in groups.items():
        stock = baseline[q]["c41"]
        candidates = candidate_rows[[literal_rows[literal] for literal in stock]]
        measured = scorer.cosine_scores(measured_rows[measured_spans[q]], candidates).mean(axis=0)
        wrong = (scorer.cosine_scores(wrong_rows[wrong_spans[q]], candidates).mean(axis=0)
                 if q in donors else None)
        if any(values.shape != (BUDGET,) or not np.isfinite(values).all()
               for values in (measured, wrong) if values is not None):
            raise ValueError(f"Missing candidate scores for {q}")
        orders = make_orders(stock, measured, wrong)
        if any(Counter(order) != Counter(stock) for order in orders.values() if order is not None):
            raise ValueError(f"An order changed the fixed C41 slots for {q}")
        predictions[q] = dict(stock=stock, orders=orders, donor=donors.get(q),
                              measured_scores=measured.tolist(), wrong_scores=None if wrong is None else wrong.tolist(),
                              scans=[r["spectrum_id"] for r in scans],
                              energies=[r["collision_energy_ev"][0] for r in scans])
    pin = emit(out / PREDICTIONS, predictions)
    seal = dict(status="sealed", cases=CASES, scans=SCANS, paired_wrong_cases=len(donors),
                query_sha256=QUERY, c41_sha256=C41, c34_sha256=C34, predictions_sha256=pin,
                inputs=pins, methods=list(METHODS), candidate_budget=BUDGET, distinct_literals=len(literals),
                wrong_scans=len(wrong_scans), device="cpu", seconds=monotonic() - start, policy=POLICY)
    emit(out / SEAL, seal)
    print(json.dumps(seal), flush=True)


def build(out, assets_ref, assets_seal):
    sys.path[:0] = [str(FRONTIER / "formula_fiddle"), str(FRONTIER / "source_rank_fusion")]
    import catalog_e180121_pubchem as prior
    import cr1_e180121 as archive
    from real_trace_build import functions

    assets_receipt = json.loads((ROOT / "data/references/075-ultrams-mb110-open-transfer-2026-11-29.json").read_bytes())
    if (assets_ref, assets_seal) != (assets_receipt["asset_ref"], assets_receipt["asset_seal_sha256"]):
        raise ValueError("Provide the verified UltraMS acquisition and exact artifact seal")
    common = run_path(str(FRONTIER / "virtual_np/build.py"))
    pins = dict(assets_ref=assets_ref, assets=assets_seal, spectra=prior.BLIND, candidate=prior.BASE)
    names = ("BASE", "BLIND", "CASES", "SCANS", "ENERGY_COUNTS", "MANIFEST", "QUERY", "ION", "C34", "C41", "BUDGET")
    constants = {name: getattr(prior, name) for name in names}
    constants.update({name: globals()[name] for name in ("PREDICTIONS", "SEAL", "METHODS", "PAIRED_WRONG_CASES", "POLICY")})
    constants["MATCH_DA"] = archive.MATCH_DA
    protocols = "\n\n".join(getsource(method) for method in (
        prior.checked, prior.digest, prior.emit, prior.hill, prior.mounted, prior.blind_query,
        prior.first_formula_slots, archive.read_scans, archive.matching_donors,
        scoring_spectrum, collect_spectra, score_order, make_orders, predict,
    ))
    metric = functions(FRONTIER / "virtual_np/c39_request_cache.py", ["identity_function"])
    metric = "from collections import Counter\nfrom functools import lru_cache\n\n" + metric
    assets = "\n\n".join((
        "import json\nfrom hashlib import sha256\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"
        "ASSET_SEAL='ultrams_open_assets_seal.json'",
        functions(HERE / "mb110_probe.py", ["checked", "mounted", "locate_assets"]),
    ))
    modules = {"c39_request_cache.py": metric, "ultrams_assets.py": assets,
               "author_scoring.py": (HERE / "author_scoring.py").read_text()}
    for filename, source in modules.items():
        compile(source, filename, "exec")
    header = """import json,os,re,subprocess,sys,tempfile
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[name] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '2'"""
    launch = f"""with tempfile.TemporaryDirectory(prefix='ultrams-e180121-') as work:
    for filename, source in {modules!r}.items():
        Path(work, filename).write_text(source)
    sys.path.insert(0, work)
    predict(out, {pins!r})"""
    runtime = "\n\n".join((header, common["METRIC_BOOTSTRAP"],
                            "\n".join(f"{name}={value!r}" for name, value in constants.items()),
                            protocols, launch)) + "\n"
    compile(runtime, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    mounts = [assets_ref, prior.BLIND, prior.BASE]
    metadata = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                    competition_sources=[], kernel_sources=mounts, dataset_sources=[common["WHEEL"] + "/1"],
                    docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), mounts=mounts,
                artifacts=[PREDICTIONS, SEAL], cases=prior.CASES, scans=prior.SCANS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets-ref", required=True)
    parser.add_argument("--assets-seal", required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
