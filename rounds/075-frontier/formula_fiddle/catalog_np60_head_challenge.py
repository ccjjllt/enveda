"""Challenge the frozen weak-library NP60 head with measured-spectrum GLACIER evidence."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_glacier_rank import ION, RUNNER, SHIFT, WEIGHTS, clean_peaks, cosine, load_model
from catalog_np234_glacier import prediction_jobs
from catalog_np60_glacier import ACQUISITIONS, ENERGY, SLUG as FORWARD, STOCK_MRR
from catalog_np60_mist import SLUG as MIST, STOCK
from catalog_np60_novelty import COHORT, LABEL_PIN, OWNER, QUERY_PIN, ROOT, SLUG as POOL, metric_key
from catalog_prior import checked, digest, emit, mounted


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-np60-catalog-head-challenge"
MARGIN = .12
MIN_MATCH = .50
NOMINATE = 8
ARMS = ("stock", "forward_challenge", "paired_challenge", "shifted_challenge", "shifted_paired_challenge")


def load_sealed(slug, stem, pin, payload, field):
    path = mounted(slug, stem + "_seal.json")
    seal = checked(path, pin)
    return seal, checked(path.with_name(stem+payload), seal[field])


def predict(tmp, out, pool_pin, forward_pin, mist_pin, stock_pin):
    import csv
    import pyarrow.parquet as pq

    forward, order = load_sealed(FORWARD,"np60_catalog_glacier",forward_pin,"_predictions.json","prediction_sha256")
    prior, pool = load_sealed(POOL,"np60_catalog_novelty",pool_pin,"_pool.json","pool_sha256")
    previous, mist = load_sealed(MIST,"np60_catalog_mist",mist_pin,"_predictions.json","prediction_sha256")
    p = mounted(STOCK,"np60_koushik_seal.json")
    origin = checked(p,stock_pin)
    stock = p.with_name("koushik_stock.csv")
    queries = tmp/"queries.parquet"
    if (digest(stock)!=origin["hashes"]["koushik_stock.csv"] or origin["queries_sha256"]!=QUERY_PIN or digest(queries)!=QUERY_PIN
            or prior["queries_sha256"]!=QUERY_PIN or previous["query_sha256"]!=QUERY_PIN or forward["query_sha256"]!=QUERY_PIN
            or forward["pool_seal_sha256"]!=pool_pin or forward["mist_seal_sha256"]!=mist_pin
            or forward["weights_sha256"]!=WEIGHTS or origin["native"]["counts"]["weak_library"]!=60):
        raise ValueError("Measured query binding, released model or weak-library domain differs")
    with stock.open(newline="") as f:
        stock = {r["molecule_id"]:r["smiles"].split(";") for r in csv.DictReader(f)}
    acquisitions={s["spectrum_id"]:s for s in pq.read_table(queries).to_pylist()}
    if len(stock)!=60 or len(acquisitions)!=98 or stock.keys()!=order["ranks"].keys() or stock.keys()!=pool["queries"].keys():
        raise ValueError("Frozen matched panels differ")
    cases, jobs = {}, set()
    for q, use in order["audit"].items():
        if not use["spectrum_id"]:
            continue
        scan = acquisitions[use["spectrum_id"]]
        token, _ = ACQUISITIONS[scan["instrument_type"]]
        if (scan["molecule_id"]!=q or scan["adduct"]!=ION or token!=use["model_instrument"]
                or use["inference_eV"]!=ENERGY or use["spectrum_id"]!=mist["selections"][q]["spectrum_id"]):
            raise ValueError("Changed GLACIER conditions or measured acquisition")
        formula, = pool["queries"][q]["catalog"][:1]
        records = pool["formula_structures"][formula]
        choices = {label:order["ranks"][q][label][:NOMINATE] for label in ("glacier","shifted_glacier")}
        indexes = set(choices["glacier"]) | set(choices["shifted_glacier"])
        heads = stock[q][:5]
        variants = {i:[v["smiles"] for v in records[i]["variants"]] for i in sorted(indexes)}
        literal = set(heads)
        for group in variants.values():
            literal.update(group)
        jobs.update((s,ION,token,ENERGY) for s in literal)
        cases[q]=(scan,token,heads,variants,choices)
    if len(cases)!=47:
        raise ValueError("Unexpected authenticated NP60 acquisition set")
    gl, model, _, _=load_model(tmp)
    estimates=prediction_jobs(gl,model,jobs)
    data={}
    for q, (scan,token,heads,variants,choices) in cases.items():
        mass=scan["precursor_mz"]
        peaks=clean_peaks(scan["ms2_mzs"],scan["ms2_normalized_intensities"],mass)
        predictions={}
        for s in {*heads,*(s for group in variants.values() for s in group)}:
            spectrum=estimates.get((s,ION,token,ENERGY))
            if spectrum is not None:
                prediction=clean_peaks(*spectrum,mass)
                if len(prediction[0]): predictions[s]=prediction
        row={"choices":choices,"mist_top10":mist["ranks"][q]["mist"][:10]}
        for label,delta in (("glacier",0.),("shifted_glacier",SHIFT)):
            query=(peaks[0]+delta,peaks[1])
            raw={s:cosine(query, p) for s,p in predictions.items()} if len(peaks[0])>=4 else {}
            row[label]=dict(stock_scores=[raw.get(s) for s in heads],
                            challenge_scores={str(i):max([raw[s] for s in variants[i] if s in raw],default=None) for i in choices[label]})
        data[q]=row
    pin=emit(out/"np60_head_challenge_predictions.json",data)
    emit(out/"np60_head_challenge_seal.json",dict(status="sealed",cases=47,query_sha256=QUERY_PIN,stock_seal_sha256=stock_pin,
         pool_seal_sha256=pool_pin,mist_seal_sha256=mist_pin,forward_seal_sha256=forward_pin,prediction_sha256=pin,
         conditions=len(jobs),policy="Only authentic weak-library cases. Score sealed GLACIER top eight per actual or perturbed arm and the stock first five on the same scan. Use fixed 40 eV and verified instrument token. Nominees and stock positions are frozen before independent grade."))


def grade(tmp,out,pin,pool_pin,stock_pin):
    import csv
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    seal,data=load_sealed(SLUG,"np60_head_challenge",pin,"_predictions.json","prediction_sha256")
    _,pool=load_sealed(POOL,"np60_catalog_novelty",pool_pin,"_pool.json","pool_sha256")
    p=mounted(STOCK,"np60_koushik_seal.json")
    origin=checked(p,stock_pin)
    fixed=p.with_name("koushik_stock.csv")
    if (seal["stock_seal_sha256"]!=stock_pin or seal["pool_seal_sha256"]!=pool_pin or digest(fixed)!=origin["hashes"]["koushik_stock.csv"]
            or digest(tmp/"labels.parquet")!=LABEL_PIN or len(data)!=47):
        raise ValueError("Post-hoc application does not match the sealed predictions")
    with fixed.open(newline="") as f:
        rows={r["molecule_id"]:r["smiles"].split(";") for r in csv.DictReader(f)}
    RDLogger.DisableLog("rdApp.*")
    identify=identity_function()
    slates={}
    for q, stock in rows.items():
        keys=[identify(s) for s in stock]
        if None in keys or len(keys)!=len(set(keys)) or len(keys)>25:
            raise ValueError("Invalid official identity in the frozen stock")
        result={name:keys for name in ARMS}
        slates[q]=result
        if q not in data:
            continue
        formula,=pool["queries"][q]["catalog"][:1]
        candidates=[metric_key(r["identity"]) for r in pool["formula_structures"][formula]]
        sample=data[q]
        for label, solo, pair in (("glacier","forward_challenge","paired_challenge"),
                                  ("shifted_glacier","shifted_challenge","shifted_paired_challenge")):
            details=sample[label]
            if len(keys)<5 or len(details["stock_scores"])!=5 or any(v is None for v in details["stock_scores"]):
                continue
            threshold=max(MIN_MATCH,max(details["stock_scores"])+MARGIN)
            winners=[i for i in sample["choices"][label] if candidates[i] not in keys
                     and details["challenge_scores"][str(i)] is not None and details["challenge_scores"][str(i)]>=threshold]
            paired=[i for i in winners if i in sample["mist_top10"]]
            for arm,w in ((solo,winners),(pair,paired)):
                if w: result[arm]=[candidates[w[0]],*keys[:24]]
    labels=pq.read_table(tmp/"labels.parquet",columns=["molecule_id","truth_key","truth_smiles","scaffold"]).to_pylist()
    if len(labels)!=60 or {r["molecule_id"] for r in labels}!=slates.keys():
        raise ValueError("Mismatched independent truth cohort")
    output=[]
    for lab in labels:
        q=lab["molecule_id"]
        truth=identify(lab["truth_smiles"])
        if truth is None or truth[0]!=lab["truth_key"]:
            raise ValueError("Unbound truth identity")
        row=dict(molecule_id=q,scaffold=lab["scaffold"],eligible=q in data)
        for name, slate in slates[q].items():
            row[name]=next((i for i,k in enumerate(slate,1) if k==truth),0)
            row[name+"_changed"]=slate!=slates[q]["stock"]
        output.append(row)
    path=out/"np60_head_challenge_rows.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader();writer.writerows(output)
    metrics={name:summary(output,name,"stock") for name in ARMS}
    if abs(metrics["stock"]["mrr25"]-STOCK_MRR)>1e-12:
        raise ValueError("Archived Koushik score differs")
    emit(out/"np60_head_challenge_result.json",dict(status="scored",cases=60,eligible=47,seal_sha256=pin,pool_seal_sha256=pool_pin,
         stock_seal_sha256=stock_pin,labels_sha256=LABEL_PIN,per_query_sha256=digest(path),metrics=metrics,
         changes={arm:sum(r[arm+"_changed"] for r in output) for arm in ARMS},
         protocol="A novel candidate can move to rank one only if fixed-energy forward similarity is ≥0.50 and beats every scoreable stock top-five structure by ≥0.12. Require five valid stock scores. Paired arm also requires MIST top 10; shifted arm repeats the same policy. All parameters fixed before reviewing the challenge outcomes."))


def build(args):
    import sys
    sys.path.insert(0,str(HERE.parent/"source_rank_fusion"))
    from real_trace_build import functions

    common=run_path(str(HERE.parent/"virtual_np/build.py"))
    refs=ROOT/"data/references"
    def read(name):return json.loads((refs/f"075-{name}-2026-11-28.json").read_bytes())
    stock,pool,mist=map(read,("0511-np60-native-top5","np60-catalog-novelty","np60-catalog-mist"))
    deps=[stock["gpu_notebook"],pool["prediction"]]
    slug=SLUG
    files={}
    if args.stage=="predict":
        forward=read("np60-catalog-glacier")
        if forward["prediction_status"]!="COMPLETE" or not forward.get("seal_sha256"):
            raise ValueError("Wait for the completely sealed physical model outputs")
        deps.extend([forward["prediction"],mist["prediction"]])
        query=(COHORT/"blind/test.parquet").read_bytes()
        if sha256(query).hexdigest()!=QUERY_PIN:raise ValueError("Expected the pinned anonymous measured spectra")
        files["queries.parquet"]=query
        body="\n".join(map(getsource,(load_model,clean_peaks,cosine,prediction_jobs,load_sealed,predict)))
        call=("import numpy as np\n"+f"predict(tmp,out,{pool['seal_sha256']!r},{forward['seal_sha256']!r},"
              f"{mist['seal_sha256']!r},{stock['gpu_seal_sha256']!r})\n")
        image=run_path(str(HERE.parent/"marlin/build.py"))["IMAGE"]
        weights=["ahmedberatozer/casmi26-glacier","ahmedberatozer/casmi26-iceberg"]
    else:
        if not args.seal or len(args.seal)!=64:
            raise ValueError("Pin the completely sealed anonymous score comparisons")
        slug+="-score"
        deps.append(f"{OWNER}/{SLUG}/{args.version}")
        labels=(COHORT/"private/labels.parquet").read_bytes()
        if sha256(labels).hexdigest()!=LABEL_PIN:raise ValueError("Expected the independent truth roster")
        files["labels.parquet"]=labels
        files["c39_request_cache.py"]=(HERE.parent/"virtual_np/c39_request_cache.py").read_bytes()
        body=("from collections import defaultdict\n"+functions(HERE.parent/"source_rank_fusion/npx_head_protection.py",["summary"])
              +"\n"+"\n".join(map(getsource,(metric_key,load_sealed,grade))))
        call=common["METRIC_BOOTSTRAP"]+f"\ngrade(tmp,out,{args.seal!r},{pool['seal_sha256']!r},{stock['gpu_seal_sha256']!r})\n"
        image,weights=common["IMAGE"],[common["WHEEL"]]
    names=("SLUG","POOL","MIST","FORWARD","STOCK","STOCK_MRR","RUNNER","WEIGHTS","ION","SHIFT","ENERGY","ACQUISITIONS",
           "QUERY_PIN","LABEL_PIN","ARMS","NOMINATE","MARGIN","MIN_MATCH")
    defs="\n".join(f"{n}={globals()[n]!r}" for n in names)
    helpers="\n".join(map(getsource,(checked,digest,emit,mounted)))
    packs={k:common["pack"](data) for k,data in files.items()}
    script=f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{defs}
{helpers}
{body}
with tempfile.TemporaryDirectory(prefix='np60-catalog-challenge-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
{indent(call, '    ')}"""
    compile(script,slug,"exec")
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"run.py").write_text(script)
    config=dict(id=f"{OWNER}/{slug}",title=slug,code_file="run.py",language="python",kernel_type="script",is_private=True,
                enable_internet=False,enable_gpu=False,docker_image=image,kernel_sources=deps,dataset_sources=weights,competition_sources=[])
    (args.out/"kernel-metadata.json").write_text(json.dumps(config,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","grade"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--seal")
    parser.add_argument("--version",type=int,default=1)
    build(parser.parse_args())
