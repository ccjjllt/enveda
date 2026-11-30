"""Compare spectral support and documented fold overlap across frozen MIST panels."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from catalog_prior import checked, digest, emit, mounted
from catalog_prior_whuf import OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-catalog-mist-domain-audit"
PANELS = {"whuf": "whuf-catalog-mist-rank", "np60": "np60-catalog-mist", "np234": "np234-catalog-mist"}
ARMS = ("catalog", "mist", "shifted_mist")
SUPPORT = ((0, 5), (5, 10), (10, 20), (20, 51))


def rows_for(name, entry):
    import csv

    p = mounted(entry["score_slug"], entry["rows_file"])
    if digest(p) != entry["rows_sha256"]:
        raise ValueError("Existing independent per-query scores differ")
    base = mounted(entry["prediction_slug"], entry["seal_file"])
    seal = checked(base, entry["seal_sha256"])
    data = checked(base.with_name(entry["prediction_file"]), seal["prediction_sha256"])
    with p.open(newline="") as f:
        source = list(csv.DictReader(f))
    if len(source) != entry["cases"] or len({r["molecule_id"] for r in source}) != len(source):
        raise ValueError("Independent score roster differs")
    rows = []
    for r in source:
        q = r["molecule_id"]
        if q not in data["ranks"]:
            raise ValueError("Truth position is outside frozen anonymous rankings")
        if name == "np60" and r["eligible"] != "True":
            continue
        if name == "whuf":
            actual, null = (int(r[k]) if r[k] else None for k in ("assigned_actual", "assigned_shifted"))
        elif name == "np60":
            source_scan = data["selections"][q]
            actual, null = (source_scan.get(k) for k in ("mist_assigned", "shifted_mist_assigned"))
        else:
            actual, null = (data["diagnostics"][q][k].get("assigned_subformulae") for k in ("measured", "shifted"))
        field = "truth_in_full_pool" if name == "np60" else "truth_in_pool"
        rows.append(dict(panel=name, molecule_id=q, truth_in_pool=r[field]=="True", measured_assigned=actual,
                         shifted_assigned=null, listed_canopus=None, measured_ev=bool(r.get("recorded_single_ev")),
                         **{arm:int(r[arm]) for arm in ARMS}))
    return rows


def measures(rows):
    from statistics import median

    if not rows:
        return {"cases":0}
    rank = {a:dict(mrr25=sum(1/r[a] for r in rows if 0<r[a]<=25)/len(rows), top1=sum(r[a]==1 for r in rows),
                  top25=sum(0<r[a]<=25 for r in rows)) for a in ARMS}
    return dict(cases=len(rows), in_pool=sum(r["truth_in_pool"] for r in rows), arms=rank,
                median_assigned={k:median(a) if (a:=[r[k] for r in rows if r[k] is not None]) else None
                                 for k in ("measured_assigned","shifted_assigned")})


def score(out):
    import csv

    p = mounted(EXPOSURE_SLUG, "np234_canopus_exposure.json")
    labels = checked(p, EXPOSURE_PIN)
    if len(labels)!=198 or sum(r["listed_in_train_or_validation"] for r in labels.values())!=111:
        raise ValueError("Unexpected public CANOPUS roster")
    sections = {name:rows_for(name, spec) for name,spec in INPUTS.items()}
    if len(sections["np60"])!=47 or {r["molecule_id"] for r in sections["np234"]}!=labels.keys():
        raise ValueError("Wrong anonymous NP60 subset or NP234 overlap join")
    for r in sections["np234"]:
        r["listed_canopus"]=labels[r["molecule_id"]]["listed_in_train_or_validation"]
    results = {}
    for name, rows in sections.items():
        results[name] = {"all":measures(rows), "true_structure_present":measures([r for r in rows if r["truth_in_pool"]]),
                         "assigned_fragments":{f"{a}-{b-1}":measures([r for r in rows if r["measured_assigned"] is not None
                                                                        and a<=r["measured_assigned"]<b]) for a,b in SUPPORT},
                         "no_assignment_measurement":measures([r for r in rows if r["measured_assigned"] is None])}
    for key,label in ((False,"outside_published_train_or_val"),(True,"in_published_train_or_val")):
        subset=[r for r in sections["np234"] if r["listed_canopus"]==key]
        results["np234"][label]=measures(subset)
        results["np234"][label+"_source_single_ev"]=measures([r for r in subset if r["measured_ev"]])
    table=out/"catalog_mist_domain_audit_rows.csv"
    rows=[r for group in sections.values() for r in group]
    with table.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit(out/"catalog_mist_domain_audit_result.json",dict(status="scored",cases=len(rows), per_query_sha256=digest(table),
         exposure_sha256=EXPOSURE_PIN, input_seals={k:v["seal_sha256"] for k,v in INPUTS.items()}, metrics=results,
         scope="Frozen exact measured and peak-shifted scores by source, absolute subformula count and published compact fold exposure. The compact fold is a documented overlap proxy for legacy MIST, whose exact training exposure is unknown. This is a descriptive audit without selection of deployment thresholds."))


def build(out):
    refs = ROOT/"data/references"
    spec = {}
    deps = []
    for name, reference in PANELS.items():
        d=json.loads((refs/f"075-{reference}-2026-11-28.json").read_bytes())
        if d["status"]!="SCORED":
            raise ValueError(f"Independent {name} score not yet locally verified")
        stem=f"{name}_catalog_mist"
        spec[name]=dict(score_slug=d["scorer"].split("/")[1],prediction_slug=d["prediction"].split("/")[1],
                        rows_file=stem+"_rows.csv",seal_file=stem+"_seal.json",prediction_file=stem+"_predictions.json",
                        rows_sha256=d["result"]["per_query_sha256"],seal_sha256=d["seal_sha256"],cases=d["result"]["cases"])
        deps.extend([d["prediction"],d["scorer"]])
    exposure=json.loads((refs/"075-np234-transfer-canopus-exposure-2026-11-28.json").read_bytes())
    deps.append(exposure["exposure"])
    defs=dict(INPUTS=spec,EXPOSURE_SLUG=exposure["exposure"].split("/")[1],EXPOSURE_PIN=exposure["result"]["exposure_sha256"],
              ARMS=ARMS,SUPPORT=SUPPORT)
    source="\n".join(["import json\nfrom hashlib import sha256\nfrom pathlib import Path",
                       *(f"{key}={value!r}" for key,value in defs.items()),
                       *(getsource(f) for f in (checked,digest,mounted,emit,rows_for,measures,score)),
                       "score(Path('/kaggle/working'))\n"])
    compile(source,SLUG,"exec")
    common=run_path(str(HERE.parent/"virtual_np/build.py"))
    out.mkdir(exist_ok=True,parents=True)
    (out/"run.py").write_text(source)
    meta=dict(id=f"{OWNER}/{SLUG}",title=SLUG,language="python",kernel_type="script",code_file="run.py",
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=common["IMAGE"],
              kernel_sources=deps,dataset_sources=[],competition_sources=[])
    (out/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    build(parser.parse_args().out)
