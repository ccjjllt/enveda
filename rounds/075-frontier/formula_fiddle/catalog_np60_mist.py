"""Transfer frozen COCONUT MIST proposals to the real Koushik NP60 shortlist."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_mist_rank import PEAK_SHIFT, install_mist_runtime, load_encoder
from catalog_mist_soft_rank import rank_bits, variant_bits
from catalog_np60_novelty import COHORT, LABEL_PIN, OWNER, QUERY_PIN, ROOT, SLUG as POOL, metric_key


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np60-catalog-mist"
STOCK = "enveda-075-0511-np60-native-top5"
STANDALONE = ("catalog", "mist", "shifted_mist")
INTEGRATED = ("stock", "catalog_tail", "mist_tail", "shifted_tail")


def predict(tmp, out, pool_pin):
    from collections import defaultdict
    import numpy as np
    import pyarrow.parquet as pq
    from mist_features import fingerprint

    path = mounted(POOL, "np60_catalog_novelty_seal.json")
    seal = checked(path, pool_pin)
    pool = checked(path.with_name("np60_catalog_novelty_pool.json"), seal["pool_sha256"])
    data = tmp / "queries.parquet"
    if digest(data) != QUERY_PIN or seal["queries_sha256"] != QUERY_PIN or seal["cases"] != 60 or seal["scans"] != 98:
        raise ValueError("Anonymous NP60 scan and candidate manifests differ")
    cols = ["molecule_id", "spectrum_id", "adduct", "instrument_type", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    queries = pq.read_table(data, columns=cols).to_pylist()
    scans = defaultdict(list)
    for row in queries:
        if row["adduct"] == "[M+H]+":
            scans[row["molecule_id"]].append(row)
    if len(scans) != 47 or len(queries) != 98 or scans.keys() != {q for q,v in pool["queries"].items() if v is not None}:
        raise ValueError("The protonated frozen subpanel differs")
    stage, weight, encoder = load_encoder(tmp)
    scratch = tmp / "assignments"
    scratch.mkdir()
    ranks, selections = {}, {}
    for index, (q, proposal) in enumerate(pool["queries"].items(), 1):
        formula = proposal["catalog"][:1] if proposal is not None else []
        groups = variant_bits(pool["formula_structures"][formula[0]]) if formula else []
        original = list(range(len(groups)))
        ranks[q] = dict.fromkeys(STANDALONE, original)
        if q not in scans:
            continue
        row = min(scans[q], key=lambda r:r["spectrum_id"])
        selections[q] = {key:row[key] for key in ("spectrum_id", "instrument_type", "adduct", "precursor_mz")}
        if groups:
            peaks = list(zip(row["ms2_mzs"], row["ms2_normalized_intensities"], strict=True))
            for arm, shift in (("mist", 0.), ("shifted_mist", PEAK_SHIFT)):
                scan = dict(query_id=row["spectrum_id"] + ("_shifted" if shift else ""), instrument="unknown", ion_type=row["adduct"],
                            peaks=[(mz+shift, intensity) for mz, intensity in peaks], precursor_mz=row["precursor_mz"])
                bits, details = fingerprint(scan, formula[0], encoder, scratch)
                selections[q][arm+"_assigned"] = details.get("assigned_subformulae", 0)
                if bits is not None:
                    ranks[q][arm] = rank_bits(groups, bits.astype(np.int32))
        if any(sorted(r) != original for r in ranks[q].values()):
            raise ValueError("MIST changed the frozen NP60 candidate budget")
        if index % 10 == 0:
            print(f"Scored {index}/60 anonymous NP60 candidates", flush=True)
    pin = emit(out / "np60_catalog_mist_predictions.json", dict(ranks=ranks, selections=selections))
    emit(out / "np60_catalog_mist_seal.json", dict(status="sealed", cases=len(ranks), eligible=len(selections),
         pool_seal_sha256=pool_pin, pool_sha256=seal["pool_sha256"], prediction_sha256=pin,
         query_sha256=QUERY_PIN, model_sha256=weight, staged_sha256=digest(stage),
         protocol="Frozen complete COCONUT first-formula candidates. Choose the lowest stable spectrum ID with positive protonation. MIST uses its unknown-instrument convention, with archived device retained separately. Published binary .187 radius-2 Morgan similarity max over literal variants. The matched spectrum control shifts fragment masses by +.035 Da."))


def score(tmp, out, pin, pool_pin, stock_seal_pin):
    import csv
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    path = mounted(SLUG, "np60_catalog_mist_seal.json")
    sealed = checked(path, pin)
    pred = checked(path.with_name("np60_catalog_mist_predictions.json"), sealed["prediction_sha256"])
    path = mounted(POOL, "np60_catalog_novelty_seal.json")
    roster = checked(path, pool_pin)
    data = checked(path.with_name("np60_catalog_novelty_pool.json"), roster["pool_sha256"])
    path = mounted(STOCK, "np60_koushik_seal.json")
    reference = checked(path, stock_seal_pin)
    stock_file = path.with_name("koushik_stock.csv")
    if (digest(stock_file) != reference["hashes"]["koushik_stock.csv"] or reference["queries_sha256"] != QUERY_PIN
            or sealed["query_sha256"] != QUERY_PIN or sealed["pool_seal_sha256"] != pool_pin
            or digest(tmp / "labels.parquet") != LABEL_PIN or sealed["cases"] != 60 or sealed["eligible"] != 47):
        raise ValueError("Actual Koushik candidate or independent labels changed")
    with stock_file.open(newline="") as f:
        stock = {r["molecule_id"]:r["smiles"].split(";") for r in csv.DictReader(f)}
    labels = pq.read_table(tmp / "labels.parquet", columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if len(labels) != 60 or stock.keys() != pred["ranks"].keys() or {r["molecule_id"] for r in labels} != stock.keys():
        raise ValueError("The three independent NP60 rosters differ")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    rows = []
    for label in labels:
        q = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"]:
            raise ValueError("Unbound independent truth identity")
        fixed = [identify(smiles) for smiles in stock[q]]
        if None in fixed or len(fixed) != len(set(fixed)) or not 1 <= len(fixed) <= 25:
            raise ValueError("Original stock contains invalid candidate membership")
        original = set(fixed)
        proposal = data["queries"][q]
        index = proposal["catalog"][:1] if proposal else []
        candidates = [metric_key(r["identity"]) for r in data["formula_structures"][index[0]]] if index else []
        row = dict(molecule_id=q, scaffold=label["scaffold"], eligible=q in pred["selections"], truth_in_full_pool=truth in candidates,
                   stock=next((i for i,s in enumerate(fixed,1) if s==truth),0), candidates=len(candidates), novel_candidates=len(set(candidates)-original))
        for predicted, integrated in zip(STANDALONE,INTEGRATED[1:],strict=True):
            order = pred["ranks"][q][predicted]
            if sorted(order) != list(range(len(candidates))):
                raise ValueError("The predicted ranking changed the fixed catalog membership")
            ranked = [candidates[i] for i in order]
            additional = [identity for identity in ranked if identity not in original][:5]
            merged = fixed[:25-len(additional)] + additional
            if merged[:20] != fixed[:20] or len(merged)>25 or len(merged)!=len(set(merged)):
                raise ValueError("Integrated ranking changed protected stock positions")
            row[predicted] = next((i for i,s in enumerate(ranked,1) if s==truth),0)
            row[integrated] = next((i for i,s in enumerate(merged,1) if s==truth),0)
        rows.append(row)
    p = out / "np60_catalog_mist_rows.csv"
    with p.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    arms = (*INTEGRATED, *STANDALONE)
    capped = [dict(r, **{arm:r[arm] if r[arm] <= 25 else 0 for arm in arms}) for r in rows]
    panels = {"all":capped, "protonated":[r for r in capped if r["eligible"]]}
    emit(out / "np60_catalog_mist_result.json", dict(status="scored", cases=len(rows), seal_sha256=pin,
         pool_seal_sha256=pool_pin, stock_seal_sha256=stock_seal_pin, labels_sha256=LABEL_PIN, per_query_sha256=digest(p),
         available_0511_misses=sorted(r["molecule_id"] for r in rows if not r["stock"] and r["truth_in_full_pool"]),
         metrics={name:{arm:summary(subset,arm,"stock") for arm in arms} for name,subset in panels.items()},
         scope="Paired ranking on the independently archived NP60 real 0.511 stock. Catalog membership is kept fixed. First twenty stock positions are held for all integrated arms. Public pretraining exposure remains incompletely documented."))


def build(args):
    import sys
    sys.path.insert(0,str(HERE.parent/"source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent/"virtual_np/build.py"))
    setup = run_path(str(HERE.parent/"marlin/build.py"))
    refs = ROOT/"data/references"
    pool = json.loads((refs/"075-np60-catalog-novelty-2026-11-28.json").read_bytes())
    stock = json.loads((refs/"075-0511-np60-native-top5-2026-11-28.json").read_bytes())
    if pool["prediction_status"]!="COMPLETE" or stock["gpu_status"]!="COMPLETE":
        raise ValueError("Use the two verified independent parent runs")
    helpers = functions(HERE/"catalog_prior.py", ["checked","digest","mounted","emit"])
    consts = "\n".join(f"{k}={globals()[k]!r}" for k in ("POOL","STOCK","SLUG","QUERY_PIN","LABEL_PIN","PEAK_SHIFT","STANDALONE","INTEGRATED"))
    shared = "import json\nfrom hashlib import sha256\nfrom pathlib import Path\n"+consts+"\n"+helpers
    files = {}
    deps = [pool["prediction"]]
    slug = SLUG
    if args.stage=="predict":
        query = (COHORT/"blind/test.parquet").read_bytes()
        if sha256(query).hexdigest()!=QUERY_PIN:
            raise ValueError("Source NP60 acquisitions differ")
        files["queries.parquet"]=query
        subset=run_path(str(HERE.parent/"pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"]=subset(HERE.parent/"marlin/pilot.py",{"STAGE","VERSION","MIST_SHA","locate","verify","digest","runtime"})
        fp=functions(HERE.parent/"whuf_pilot/run_t4.py",["fingerprint"])
        fp=fp.replace("if scan['instrument']!='qTof' or utils.instrument_to_type['Q-ToF (LCMS)']!='qtof':", "if scan['instrument']!='unknown':")
        fp=fp.replace("instrument='Q-ToF (LCMS)'", "instrument='unknown'")
        files["mist_features.py"]=("from math import prod\nimport json,re\nimport numpy as np\n"+fp).encode()
        methods="\n".join(map(getsource,(load_encoder, variant_bits, rank_bits, predict)))
        files["predict.py"]=(shared+methods+f"\npredict(Path(__file__).parent,Path('/kaggle/working'),{pool['seal_sha256']!r})\n").encode()
        deps.extend([setup["STAGE"],setup["PREP"]+"/3"])
        image,wheels=setup["IMAGE"],["kvswim/frigidckpts-casmi26/1"]
        call=getsource(install_mist_runtime)+"\ninstall_mist_runtime(inputs,tmp,'predict.py')\n"
    else:
        if not args.seal or len(args.seal)!=64 or len(stock["gpu_seal_sha256"])!=64:
            raise ValueError("Pin both the MIST and original-production archives")
        labels=(COHORT/"private/labels.parquet").read_bytes()
        if sha256(labels).hexdigest()!=LABEL_PIN:
            raise ValueError("Source NP60 label roster differs")
        slug+="-score"
        files["labels.parquet"]=labels
        files["c39_request_cache.py"]=(HERE.parent/"virtual_np/c39_request_cache.py").read_bytes()
        deps.extend([f"{OWNER}/{SLUG}/{args.version}",stock["gpu_notebook"]])
        image,wheels=common["IMAGE"],[common["WHEEL"]]
        summary=functions(HERE.parent/"source_rank_fusion/npx_head_protection.py",["summary"])
        call=(common["METRIC_BOOTSTRAP"]+"\nfrom collections import defaultdict\n"+shared+getsource(metric_key)+"\n"+summary
              +getsource(score)+f"\nscore(tmp,out,{args.seal!r},{pool['seal_sha256']!r},{stock['gpu_seal_sha256']!r})\n")
    packed={k:common["pack"](v) for k,v in files.items()}
    source=f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='np60-catalog-mist-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(call,'    ')}"""
    compile(source,slug,"exec")
    for key, value in files.items():
        if key.endswith(".py"):
            compile(value,key,"exec")
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"run.py").write_text(source)
    meta=dict(id=f"{OWNER}/{slug}",title=slug,code_file="run.py",language="python",kernel_type="script",is_private=True,
              enable_gpu=False,enable_internet=False,docker_image=image,dataset_sources=wheels,kernel_sources=deps,competition_sources=[])
    (args.out/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","grade"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--version",type=int,default=1)
    parser.add_argument("--seal")
    build(parser.parse_args())
