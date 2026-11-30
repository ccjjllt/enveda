"""Test catalog-only additions to the final five slots of frozen Koushik v1."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_prior import SOURCE, SOURCE_RECEIPT
from catalog_prior_whuf import CATALOG, CAT_SEAL
from mist_mb110_transfer import COLS, OWNER, ROOT, STAGING, STOCK


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-mb110-mist-protected-supply"
ARMS = ("stock", "catalog_tail", "mist_tail", "shifted_tail")


def catalog_formula(scans, counts):
    from statistics import median

    from formula_blind import MAXIMA, PROTON, enumerate_formulas, hill_formula

    if not scans:
        return None
    center = median(scan["precursor_mz"] - PROTON for scan in scans)
    rows, errors = enumerate_formulas(center, max(.005, center * 10e-6), MAXIMA, 1)
    names = (hill_formula(row) for row in rows)
    candidates = ((-counts.get(name, 0), float(error), name) for name, error in zip(names, errors, strict=True))
    best = min(candidates, default=None)
    return best[2] if best is not None and best[0] < 0 else None


def eligible_spectra(scans):
    seen = set()
    distinct = []
    for scan in scans:
        mz = scan["precursor_mz"]
        if (scan["adduct"] != "[M+H]+" or not str(scan["ionization_mode"]).lower().startswith("pos")
                or not 1.007276466621 < mz < float("inf")):
            continue
        peaks = tuple(zip(scan["ms2_mzs"], scan["ms2_normalized_intensities"], strict=True))
        if not peaks or (mz, peaks) in seen:
            continue
        seen.add((mz, peaks))
        distinct.append(dict(query_id=scan["spectrum_id"], instrument="unknown", precursor_mz=mz,
                             ion_type=scan["adduct"], peaks=peaks))
    return distinct


def additions(stock, scans, formula, records, identify, generator, encoder, scratch):
    from rdkit import Chem, DataStructs

    stock_keys = {identify(s) for s in stock}
    if None in stock_keys:
        raise ValueError("Frozen stock contained a structure without an official identity")
    keys = [(r["identity"][0], tuple(map(tuple, r["identity"][1]))) for r in records]
    eligible = [(key, r) for key, r in zip(keys, records, strict=True) if key not in stock_keys]
    candidates = [r["variants"][0]["smiles"] for _, r in eligible]
    indexes = list(range(len(candidates)))
    orders = {arm: indexes for arm in ARMS if arm != "stock"}
    used = {"mist_tail": 0, "shifted_tail": 0}
    if len(candidates) > 1:
        fps = []
        for _, record in eligible:
            variants = [Chem.MolFromSmiles(v["smiles"]) for v in record["variants"]]
            if any(m is None for m in variants):
                raise ValueError("Unable to parse a complete-catalog molecular variant")
            fps.append([generator.GetFingerprint(m) for m in variants])
        for arm, shift in (("mist_tail", 0.0), ("shifted_tail", .035)):
            scores = [0.0] * len(candidates)
            for scan in scans:
                signal = dict(scan, query_id=scan["query_id"]+"_"+arm,
                              peaks=[(mz + shift, intensity) for mz, intensity in scan["peaks"]])
                bits, detail = fingerprint(signal, formula, encoder, scratch)
                if bits is None or not bits.any() or not detail["assigned_subformulae"]:
                    continue
                used[arm] += 1
                query = DataStructs.ExplicitBitVect(4096)
                query.SetBitsFromList([i for i, bit in enumerate(bits) if bit])
                for i, variants in enumerate(fps):
                    scores[i] += max(DataStructs.BulkTanimotoSimilarity(query, variants))
            # Every variant score is divided by the same number of usable spectra.
            orders[arm] = sorted(indexes, key=lambda i: (-scores[i], i))
    slates = {"stock": stock}
    for arm, order in orders.items():
        if sorted(order) != indexes:
            raise ValueError("A ranking arm did not use the same full candidate pool")
        new = [candidates[i] for i in order[:5]]
        slates[arm] = stock[:25-len(new)] + new
        if slates[arm][:min(20, len(stock))] != stock[:20] or len(slates[arm]) > 25:
            raise ValueError("A protected original candidate moved")
    return dict(slates=slates, catalog_size=len(keys), novel_catalog_keys=[key for key, _ in eligible],
                catalog_stock_keys=[key for key in keys if key in stock_keys],
                formula=formula, usable_mist=used["mist_tail"], usable_shifted=used["shifted_tail"])


def predict(tmp, out, stock_pin, query_pin):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    staged, model_pin, encoder = load_encoder(tmp)
    verify(tmp/"stock.csv", stock_pin)
    verify(tmp/"test.parquet", query_pin)
    stock = rankings((tmp/"stock.csv").read_bytes())
    rows = pq.read_table(tmp/"test.parquet", columns=list(COLS)).to_pylist()
    by_query = defaultdict(list)
    for row in rows:
        by_query[row["molecule_id"]].append(row)
    if len(rows) != 170 or len({r["spectrum_id"] for r in rows}) != 170 or len(stock) != 110 or by_query.keys() != stock.keys():
        raise ValueError("Frozen physical query and stock roster changed")
    counts_path = mounted(CATALOG, "catalog_formula_counts.json")
    counts_seal = checked(mounted(CATALOG, "catalog_formula_seal.json"), CAT_SEAL)
    counts = checked(counts_path, counts_seal["counts_sha256"])
    if counts_seal["status"] != "sealed" or len(counts) != counts_seal["inventory"]["unique_formulas"]:
        raise ValueError("Frozen catalog formula frequencies changed")
    scans = {mid: eligible_spectra(by_query[mid]) for mid in stock}
    formulas = {mid: catalog_formula(scans[mid], counts) for mid in stock}
    wanted = {name for name in formulas.values() if name is not None}
    pool, stats, receipt = scan_catalog(wanted)
    if receipt["sha256"] != counts_seal["release_sha256"]:
        raise ValueError("Formula counts and candidate structures came from different catalog snapshots")
    identify = identity_function()
    generator = GetMorganGenerator(radius=2, fpSize=4096)
    scratch = tmp/"subformula_assignments"
    scratch.mkdir()
    data = {}
    for i, (mid, original) in enumerate(stock.items(), 1):
        formula = formulas[mid]
        data[mid] = additions(original, scans[mid], formula, pool.get(formula, []), identify, generator, encoder, scratch)
        if i % 10 == 0:
            print(f"Ranked protected catalog additions for {i}/110 frozen slates", flush=True)
    pin = emit(out/"mb110_protected_predictions.json", data)
    emit(out/"mb110_protected_seal.json", dict(status="sealed", cases=len(data), spectra=len(rows),
         model_sha256=model_pin, stock_sha256=stock_pin, query_sha256=query_pin, prediction_sha256=pin,
         runtime_sha256=digest(staged), catalog_release_sha256=receipt["sha256"], catalog_frequency_sha256=counts_seal["counts_sha256"],
         catalog_records=dict(stats), distinct_formulas=len(wanted), formula_assigned=sum(name is not None for name in formulas.values()),
         protocol="Highest COCONUT count among WHUF-policy mass-compatible formulas; ties use mass error then Hill string. Keep original first 20 literal SMILES. Rank one shared novel official-identity pool by catalog order or average of MIST similarities on distinct positive protonated spectra. Shifted spectra move peaks by .035 Da only. Add at most five unique candidates, removing stock tail overflow."))


def grade(tmp, out, seal_pin, label_pin, stock_pin, query_pin):
    from statistics import median
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    path = mounted(SLUG, "mb110_protected_seal.json")
    seal = checked(path, seal_pin)
    data = checked(path.with_name("mb110_protected_predictions.json"), seal["prediction_sha256"])
    if (seal["status"] != "sealed" or seal["cases"] != 110 or seal["spectra"] != 170
            or seal["stock_sha256"] != stock_pin or seal["query_sha256"] != query_pin or digest(tmp/"labels.parquet") != label_pin):
        raise ValueError("Sealed prediction, literal stock, or score labels changed")
    original = rankings((tmp/"stock.csv").read_bytes())
    labels = pq.read_table(tmp/"labels.parquet", columns=["molecule_id", "truth_key", "truth_smiles", "source", "scaffold"]).to_pylist()
    if len(labels) != 110 or data.keys() != original.keys() or data.keys() != {r["molecule_id"] for r in labels}:
        raise ValueError("Mismatched anonymous and official metric rosters")
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"]:
            raise ValueError("Unbound official MassBank truth")
        current = data[mid]
        stock = original[mid]
        stock_keys = {identify(s) for s in stock}
        novel = {(key, tuple(map(tuple, heavy))) for key, heavy in current["novel_catalog_keys"]}
        overlap = {(key, tuple(map(tuple, heavy))) for key, heavy in current["catalog_stock_keys"]}
        if (novel & stock_keys or not overlap <= stock_keys or len(novel) + len(overlap) != current["catalog_size"]
                or len(novel) != len(current["novel_catalog_keys"]) or current["slates"]["stock"] != stock):
            raise ValueError("The addition pool differs from the frozen 0.511 stock")
        row = dict(molecule_id=mid, source=label["source"], scaffold=label["scaffold"], formula=current["formula"],
                   full_catalog_pool=current["catalog_size"], novel_pool=len(novel), novel_truth=truth in novel,
                   full_catalog_truth=truth in novel or truth in overlap,
                   usable_mist=current["usable_mist"], usable_shifted=current["usable_shifted"])
        for arm in ARMS:
            slate = current["slates"][arm]
            keys = [identify(s) for s in slate]
            added = set(keys) - stock_keys
            expected = 0 if arm == "stock" else min(len(novel), 5)
            if (slate[:min(len(stock), 20)] != stock[:20] or len(slate) > 25 or not added <= novel
                    or len(added) != expected or keys[len(keys)-expected:] != list(dict.fromkeys(keys[len(keys)-expected:]))):
                raise ValueError("Final slate contains too many entries, moved its protected prefix, or injected an ineligible candidate")
            row[arm] = keys.index(truth) + 1 if truth in keys else 0
            row[arm+"_insertions"] = len(added)
        rows.append(row)
    output = out/"mb110_protected_rows.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    scores = {arm: summary(rows, arm, "stock") for arm in ARMS}
    stock_results = scores["stock"]
    if abs(stock_results["mrr25"] - 0.3063341204250295) > 1e-12 or stock_results["cutoffs"][25]["count"] != 53:
        raise ValueError("Prior exact stock score was not reproduced")
    emit(out/"mb110_protected_result.json", dict(status="scored", cases=len(rows), seal_sha256=seal_pin, labels_sha256=label_pin,
         per_query_sha256=digest(output), protected_prefix_all_cases=True, metrics=scores,
         inventory=dict(full_catalog_query_identity_pairs=sum(r["full_catalog_pool"] for r in rows),
             novel_query_identity_pairs=sum(r["novel_pool"] for r in rows), novel_median=median(r["novel_pool"] for r in rows),
             full_catalog_true_structures=sum(r["full_catalog_truth"] for r in rows), novel_true_structures=sum(r["novel_truth"] for r in rows),
             stock_or_full_catalog_true_structures=sum(r["stock"] > 0 or r["novel_truth"] for r in rows),
             queries_with_novel=sum(r["novel_pool"] > 0 for r in rows),
             injection_counts={arm: sum(r[arm+"_insertions"] for r in rows) for arm in ARMS}),
         scope="This freeze measures physical MassBank positive spectra on existing 0.511 held-out identities. Older public MIST training exposure is unverified; catalog identity overlap measures candidate supply. No hidden competition data or synthetic spectra enter these estimates."))


def build(stage, out, seal, version):
    import sys

    sys.path.insert(0, str(HERE.parent/"source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent/"virtual_np/build.py"))
    marlin = run_path(str(HERE.parent/"marlin/build.py"))
    receipt = json.loads((ROOT/"data/references/075-0511-mb110-native-top5-2026-11-28.json").read_bytes())
    frozen = receipt["manifest"]["output_sha256"]
    stock_pin = receipt["gpu_receipt"]["hashes"]["koushik_stock.csv"]
    stock = STOCK.read_bytes()
    if sha256(stock).hexdigest() != stock_pin:
        raise ValueError("Literal Koushik v1 stock file does not match its receipt")
    names = ("SLUG", "ARMS", "COLS", "SOURCE", "SOURCE_RECEIPT", "CATALOG", "CAT_SEAL")
    settings = "\n".join(f"{name}={globals()[name]!r}" for name in names)+"\n"
    helpers = functions(HERE/"catalog_prior.py", ["checked", "digest", "emit", "mounted", "hill"])
    baseline = functions(HERE.parent/"source_rank_fusion/npx_head_protection.py", ["rankings", "summary"])
    files = {"stock.csv": stock, "c39_request_cache.py": (HERE.parent/"virtual_np/c39_request_cache.py").read_bytes()}
    slug = SLUG
    if stage == "predict":
        query = (STAGING/"blind/test.parquet").read_bytes()
        if sha256(query).hexdigest() != frozen["test.parquet"]:
            raise ValueError("Frozen anonymous MassBank spectra changed")
        files["test.parquet"] = query
        files["formula_blind.py"] = (HERE.parent/"pure_isolates/formula_blind.py").read_bytes()
        prepare = run_path(str(HERE.parent/"pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"] = prepare(HERE.parent/"marlin/pilot.py", {"STAGE", "VERSION", "MIST_SHA", "locate", "verify", "digest", "runtime"})
        fingerprint = functions(HERE.parent/"whuf_pilot/run_t4.py", ["fingerprint"])
        fingerprint = fingerprint.replace("if scan['instrument']!='qTof' or utils.instrument_to_type['Q-ToF (LCMS)']!='qtof':", "if scan['instrument']!='unknown':")
        fingerprint = fingerprint.replace("instrument='Q-ToF (LCMS)'", "instrument='unknown'")
        base = ("import csv,json,re\nfrom collections import defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n"
                "from io import StringIO\nfrom math import prod\nfrom pathlib import Path\nimport numpy as np\nfrom marlin_runtime import verify\n")
        loader = functions(HERE/"catalog_mist_rank.py", ["load_encoder"])
        scanner = functions(HERE/"catalog_whuf_structure.py", ["scan_catalog"])
        local = functions(Path(__file__), ["catalog_formula", "eligible_spectra", "additions", "predict"])
        code = [base, settings, helpers, baseline, fingerprint, loader, scanner, local,
                f"predict(Path(__file__).parent,Path('/kaggle/working'),{stock_pin!r},{frozen['test.parquet']!r})\n"]
        files["blind_supply.py"] = "\n\n".join(code).encode()
        image, wheels = marlin["IMAGE"], ["kvswim/frigidckpts-casmi26/1"]
        deps = [marlin["STAGE"], marlin["PREP"]+"/3", f"{OWNER}/{SOURCE}/1", f"{OWNER}/{CATALOG}/1"]
        post = functions(HERE/"catalog_mist_rank.py", ["install_mist_runtime"])+"\ninstall_mist_runtime(inputs,tmp,'blind_supply.py')\n"
    else:
        if not seal or len(seal) != 64:
            raise ValueError("Pin the completed blind protected-tail run")
        slug += "-score"
        files["labels.parquet"] = (STAGING/"private/score_labels.parquet").read_bytes()
        if sha256(files["labels.parquet"]).hexdigest() != frozen["score_labels.parquet"]:
            raise ValueError("Frozen labels changed")
        image, wheels, deps = common["IMAGE"], [common["WHEEL"]], [f"{OWNER}/{SLUG}/{version}"]
        post = "\n\n".join([common["METRIC_BOOTSTRAP"],
             "import csv,re\nfrom collections import defaultdict\nfrom functools import lru_cache\nfrom io import StringIO\n", settings, helpers, baseline,
             getsource(grade), f"grade(tmp,out,{seal!r},{frozen['score_labels.parquet']!r},{stock_pin!r},{frozen['test.parquet']!r})\n"])
    packed = {name: common["pack"](data) for name, data in files.items()}
    script = f"""import base64,json,os,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='mb110-protected-supply-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packed!r}.items():
        payload=zlib.decompress(base64.b64decode(blob))
        if sha256(payload).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(payload)
    sys.path.insert(0,directory)
{indent(post, '    ')}"""
    compile(script, slug, "exec")
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out/"run.py").write_text(script)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=image,
                    kernel_sources=deps, dataset_sources=wheels, competition_sources=[])
    (out/"kernel-metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(**vars(parser.parse_args()))
