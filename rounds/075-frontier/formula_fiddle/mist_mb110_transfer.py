"""Measure MIST same-formula structure reranking on frozen Koushik v1 output."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-mb110-mist-transfer"
ARMS = ("stock", "mist_top5", "shifted_top5", "mist_top25", "shifted_top25")
COLS = ("molecule_id", "spectrum_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities")
STAGING = Path("/private/tmp/enveda-koushik-mb110-blind-staging")
STOCK = Path("/private/tmp/enveda-075-koushik-fr-interfaces/koushik_stock.csv")


def compare(stock, scans, encoder, scratch):
    from rdkit import Chem, DataStructs
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    molecules = [Chem.MolFromSmiles(s) for s in stock]
    if any(m is None for m in molecules):
        raise ValueError("Invalid archived stock candidate")
    result = dict.fromkeys(ARMS, stock)
    head = molecules[0]
    formula = CalcMolFormula(head)
    if len(Chem.GetMolFrags(head)) != 1 or Chem.GetFormalCharge(head) or any(a.GetIsotope() for a in head.GetAtoms()):
        return result, dict(status="unsupported_head")
    positions = [i for i, m in enumerate(molecules) if CalcMolFormula(m) == formula
                 and len(Chem.GetMolFrags(m)) == 1 and not Chem.GetFormalCharge(m)
                 and not any(a.GetIsotope() for a in m.GetAtoms())]
    if len(positions) < 2:
        return result, dict(status="single_same_formula_candidate", formula=formula)
    generator = GetMorganGenerator(radius=2, fpSize=4096)
    structure_bits = [generator.GetFingerprint(molecules[i]) for i in positions]
    diagnostics = dict(status="scored", formula=formula, shared_top5=sum(i < 5 for i in positions), shared_top25=len(positions))
    for prefix, offset in (("mist", 0.0), ("shifted", .035)):
        all_scores = []
        seen = set()
        for scan in scans:
            mz = scan["precursor_mz"]
            if scan["adduct"] != "[M+H]+" or not str(scan["ionization_mode"]).lower().startswith("pos") or not 0 < mz < float("inf"):
                continue
            peaks = tuple(zip(scan["ms2_mzs"], scan["ms2_normalized_intensities"], strict=True))
            if not peaks or (mz, peaks) in seen:
                continue
            seen.add((mz, peaks))
            signals = dict(query_id=scan["spectrum_id"]+"_"+prefix, instrument="unknown", precursor_mz=mz,
                           ion_type=scan["adduct"], peaks=[(m+offset, i) for m, i in peaks])
            fp, detail = fingerprint(signals, formula, encoder, scratch)
            if fp is None or not fp.any() or not detail["assigned_subformulae"]:
                continue
            bits = DataStructs.ExplicitBitVect(4096)
            bits.SetBitsFromList([i for i, bit in enumerate(fp) if bit])
            all_scores.append(DataStructs.BulkTanimotoSimilarity(bits, structure_bits))
        diagnostics[prefix+"_scans"] = len(all_scores)
        if not all_scores:
            continue
        mean_scores = [sum(col)/len(all_scores) for col in zip(*all_scores, strict=True)]
        for limit in (5, 25):
            applicable = [i for i in positions if i < limit]
            ranked = [i for i, _ in sorted(zip(positions, mean_scores, strict=True), key=lambda p: (-p[1], p[0])) if i < limit]
            slate = stock.copy()
            for index, substitute in zip(applicable, ranked, strict=True):
                slate[index] = stock[substitute]
            result[f"{prefix}_top{limit}"] = slate
    return result, diagnostics


def predict(tmp, out, stock_pin, query_pin):
    from collections import Counter, defaultdict
    import pyarrow.parquet as pq

    staged, _, encoder = load_encoder(tmp)
    verify(tmp/"stock.csv", stock_pin)
    verify(tmp/"test.parquet", query_pin)
    stock = rankings((tmp/"stock.csv").read_bytes())
    scans = pq.read_table(tmp/"test.parquet", columns=list(COLS)).to_pylist()
    grouped = defaultdict(list)
    for scan in scans:
        grouped[scan["molecule_id"]].append(scan)
    if len(scans) != 170 or len({s["spectrum_id"] for s in scans}) != 170 or len(stock) != 110 or grouped.keys() != stock.keys():
        raise ValueError("Stock and anonymous held-out spectra differ")
    scratch = tmp/"subformula_assignments"
    scratch.mkdir()
    data = {}
    for i, (mid, slate) in enumerate(stock.items(), 1):
        ranks, diagnostics = compare(slate, grouped[mid], encoder, scratch)
        if any(Counter(s) != Counter(slate) for s in ranks.values()):
            raise ValueError("Changed candidate membership")
        data[mid] = dict(ranks=ranks, diagnostics=diagnostics)
        if i % 10 == 0:
            print(f"Predicted {i}/110 frozen candidate slates", flush=True)
    pin = emit(out/"mb110_mist_predictions.json", data)
    emit(out/"mb110_mist_seal.json", dict(status="sealed", cases=110, spectra=170, model_sha256=MIST_SHA,
         stock_sha256=stock_pin, query_sha256=query_pin, prediction_sha256=pin, runtime_sha256=digest(staged),
         protocol="Same-formula structures compete only in their stock positions within first 5 (primary) and 25. Equal mean of Tanimoto similarity on distinct protonated spectra, unknown instrument token, MIST threshold .187. Control shifts fragment peaks +.035 Da."))


def grade(tmp, out, seal_pin, label_pin):
    import csv
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    path = mounted(SLUG, "mb110_mist_seal.json")
    seal = checked(path, seal_pin)
    data = checked(path.with_name("mb110_mist_predictions.json"), seal["prediction_sha256"])
    if digest(tmp/"labels.parquet") != label_pin:
        raise ValueError("Unexpected held-out label bytes")
    labels = pq.read_table(tmp/"labels.parquet", columns=["molecule_id", "truth_key", "truth_smiles", "source", "scaffold"]).to_pylist()
    if len(labels) != 110 or seal["cases"] != 110 or data.keys() != {r["molecule_id"] for r in labels}:
        raise ValueError("Mismatched candidate and label rosters")
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"]:
            raise ValueError("Unbound MassBank truth")
        r = data[mid]
        row = dict(molecule_id=mid, source=label["source"], scaffold=label["scaffold"], **r["diagnostics"])
        for arm in ARMS:
            slate = r["ranks"][arm]
            row[arm] = next((i for i, s in enumerate(slate, 1) if identify(s) == truth), 0)
            row[arm+"_changed"] = slate != r["ranks"]["stock"]
        rows.append(row)
    output = out/"mb110_mist_rows.csv"
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    emit(out/"mb110_mist_result.json", dict(status="scored", cases=len(rows), seal_sha256=seal_pin,
         labels_sha256=label_pin, per_query_sha256=digest(output),
         metrics={a: summary(rows, a, "stock") for a in ARMS}, changed={a: sum(r[a+"_changed"] for r in rows) for a in ARMS},
         scope="Positive MassBank panel with unverified exposure to public MIST spectral training. Measures paired same-formula structure ranking with the exact frozen Koushik v1 roster."))


def build(stage, out, seal, version):
    import sys

    sys.path.insert(0, str(HERE.parent/"source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent/"virtual_np/build.py"))
    marlin = run_path(str(HERE.parent/"marlin/build.py"))
    reference = ROOT/"data/references/075-0511-mb110-native-top5-2026-11-28.json"
    receipt = json.loads(reference.read_bytes())
    pins = receipt["manifest"]["output_sha256"]
    helpers = functions(HERE/"catalog_prior.py", ["checked", "digest", "emit", "mounted"])
    settings = f"SLUG={SLUG!r}\nARMS={ARMS!r}\nCOLS={COLS!r}\n"
    files = {}
    slug = SLUG
    if stage == "predict":
        stock_pin = receipt["gpu_receipt"]["hashes"]["koushik_stock.csv"]
        for name, path, pin in (("stock.csv", STOCK, stock_pin), ("test.parquet", STAGING/"blind/test.parquet", pins["test.parquet"])):
            files[name] = path.read_bytes()
            if sha256(files[name]).hexdigest() != pin:
                raise ValueError("Archival input changed: "+name)
        prepare = run_path(str(HERE.parent/"pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"] = prepare(HERE.parent/"marlin/pilot.py", {"STAGE", "VERSION", "MIST_SHA", "locate", "verify", "digest", "runtime"})
        fingerprint = functions(HERE.parent/"whuf_pilot/run_t4.py", ["fingerprint"])
        fingerprint = fingerprint.replace("if scan['instrument']!='qTof' or utils.instrument_to_type['Q-ToF (LCMS)']!='qtof':", "if scan['instrument']!='unknown':")
        fingerprint = fingerprint.replace("instrument='Q-ToF (LCMS)'", "instrument='unknown'")
        base = "import csv,json,re\nfrom hashlib import sha256\nfrom io import StringIO\nfrom math import prod\nfrom pathlib import Path\nimport numpy as np\nfrom marlin_runtime import MIST_SHA,verify\n"
        load = functions(HERE/"catalog_mist_rank.py", ["load_encoder"])
        rank = functions(HERE.parent/"source_rank_fusion/npx_head_protection.py", ["rankings"])
        files["transfer.py"] = (base+settings+helpers+fingerprint+load+rank+getsource(compare)+getsource(predict)
                              +f"\npredict(Path(__file__).parent,Path('/kaggle/working'),{stock_pin!r},{pins['test.parquet']!r})\n").encode()
        image, wheels, deps = marlin["IMAGE"], ["kvswim/frigidckpts-casmi26/1"], [marlin["STAGE"], marlin["PREP"]+"/3"]
        post = functions(HERE/"catalog_mist_rank.py", ["install_mist_runtime"])+"\ninstall_mist_runtime(inputs,tmp,'transfer.py')\n"
    else:
        if not seal or len(seal) != 64:
            raise ValueError("Pin the completed blind prediction")
        slug += "-score"
        files["labels.parquet"] = (STAGING/"private/score_labels.parquet").read_bytes()
        if sha256(files["labels.parquet"]).hexdigest() != pins["score_labels.parquet"]:
            raise ValueError("Held-out label file changed")
        files["c39_request_cache.py"] = (HERE.parent/"virtual_np/c39_request_cache.py").read_bytes()
        image, wheels, deps = common["IMAGE"], [common["WHEEL"]], [f"{OWNER}/{SLUG}/{version}"]
        summary_code = functions(HERE.parent/"source_rank_fusion/npx_head_protection.py", ["summary"])
        post = common["METRIC_BOOTSTRAP"]+"\nfrom collections import defaultdict\n"+settings+helpers+summary_code+getsource(grade)+f"\ngrade(tmp,out,{seal!r},{pins['score_labels.parquet']!r})\n"
    packed = {k: common["pack"](v) for k, v in files.items()}
    source = f"""import base64,json,os,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='mb110-mist-transfer-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packed!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(post, '    ')}"""
    compile(source, slug, "exec")
    for key, package in files.items():
        if key.endswith(".py"):
            compile(package, key, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out/"run.py").write_text(source)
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
