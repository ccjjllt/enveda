"""Replay frozen GLACIER fusion using the traceable real-only MIST checkpoint."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from catalog_mist_soft_rank import fuse
from catalog_prior import checked, digest, emit, mounted
from catalog_prior_whuf import OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-whuf-audited-mist-glacier"
ARMS = ("glacier", "legacy_fusion", "noaug_fusion", "noaug_0187_fusion", "shifted_noaug_fusion", "shifted_forward_fusion")


def score(out):
    import csv

    old_path = mounted(HARD, "whuf_catalog_mist_seal.json")
    old = checked(old_path, HARD_PIN)
    old_ranks = checked(old_path.with_name("whuf_catalog_mist_predictions.json"), old["prediction_sha256"])["ranks"]
    forward_path = mounted(FORWARD, "whuf_catalog_glacier_seal.json")
    forward = checked(forward_path, GL_PIN)
    gl = checked(forward_path.with_name("whuf_catalog_glacier_predictions.json"), forward["forward_predictions_sha256"])
    noaug_path = mounted(NEW, "whuf_mist_noaug_prediction_seal.json")
    noaug = checked(noaug_path, NEW_PIN)
    ranks = checked(noaug_path.with_name("whuf_mist_noaug_predictions.json"), noaug["predictions_sha256"])
    score_path = mounted(SCORER, "whuf_mist_noaug_rows.csv")
    source_score = json.loads(score_path.with_name("whuf_mist_noaug_result.json").read_bytes())
    metrics_binding = sha256(json.dumps(source_score, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (forward["pool_sha256"] != old["pool_sha256"] or forward["pool_sha256"] != noaug["pool_sha256"]
            or forward["mist_sha256"] != HARD_PIN or source_score["predictions_sha256"] != NEW_PIN
            or digest(score_path) != CSV_PIN or CSV_PIN != source_score["per_query_sha256"] or metrics_binding != METRICS_PIN
            or set(ranks) != set(old_ranks) or set(ranks) != set(gl["ranks"])):
        raise ValueError("Frozen candidates, model rankings or previously validated truth positions differ")
    decisions = {}
    for q, r in ranks.items():
        values = gl["diagnostics"][q]["glacier_scores"]
        shifted = gl["diagnostics"][q]["shifted_scores"]
        previous = fuse(old_ranks[q]["mist"], values)
        if previous != gl["ranks"][q]["mist_glacier"]:
            raise ValueError("Could not replay the original independent fusion")
        new = r["ranks"]
        decisions[q] = dict(glacier=gl["ranks"][q]["glacier"], legacy_fusion=previous,
                            noaug_fusion=fuse(new["noaug"], values), noaug_0187_fusion=fuse(new["noaug_at_0187"], values),
                            shifted_noaug_fusion=fuse(new["shifted_noaug"], values), shifted_forward_fusion=fuse(new["noaug"], shifted))
        if any(sorted(order) != list(range(len(values))) for order in decisions[q].values()):
            raise ValueError("Any fusion arm changed the frozen pool membership")
    with score_path.open(newline="") as f:
        previous = list(csv.DictReader(f))
    rows = []
    for r in previous:
        q = r["molecule_id"]
        position = int(r["legacy_mist"])
        truth = old_ranks[q]["mist"][position - 1] if position else None
        confirmed = (r["truth_in_pool"] == "True")
        if confirmed != (truth is not None) or (ranks[q]["ranks"]["noaug"][int(r["noaug"]) - 1] if int(r["noaug"]) else None) != truth:
            raise ValueError("Previously independently graded model positions do not identify the same truth")
        row = dict(molecule_id=q, train_or_val=r["train_or_val"]=="True", truth_in_pool=confirmed)
        for name, order in decisions[q].items():
            row[name] = order.index(truth) + 1 if truth is not None else 0
        rows.append(row)
    if len(rows)!=37 or sum(r["truth_in_pool"] for r in rows)!=35 or sum(r["train_or_val"] for r in rows)!=6:
        raise ValueError("Unexpected score cohort or inventory")
    p = out/"whuf_audited_mist_glacier_rows.csv"
    with p.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    panels={"all":rows,"outside_published_train_or_val":[r for r in rows if not r["train_or_val"]],
            "in_published_train_or_val":[r for r in rows if r["train_or_val"]]}
    def measures(items):
        return {a:dict(top1=sum(r[a]==1 for r in items),top5=sum(0<r[a]<=5 for r in items),
                       top25=sum(0<r[a]<=25 for r in items),mrr25=sum(1/r[a] for r in items if 0<r[a]<=25)/len(items)) for a in ARMS}
    emit(out/"whuf_audited_mist_glacier_result.json", dict(status="scored", cases=37, previously_unexposed_to_documented_folds=31,
         hard_sha256=HARD_PIN, noaug_sha256=NEW_PIN, forward_sha256=GL_PIN, per_query_sha256=digest(p),
         metrics={name:measures(items) for name,items in panels.items()},
         protocol="Fixed offset-10 equal reciprocal ranks. Apply the same complete pool and forward scores, replace the backward rank with the released real-only calibrated checkpoint. Use independent controls that shift either source of spectral evidence."))


def build(out):
    refs = ROOT/"data/references"
    def read(name):
        data=json.loads((refs/f"075-{name}-2026-11-28.json").read_bytes())
        if data["status"]!="SCORED":
            raise ValueError("The upstream archive has not been independently scored")
        return data
    hard, forward, new = map(read, ("whuf-catalog-mist-rank","whuf-catalog-glacier-rank","whuf-catalog-mist-noaug"))
    deps=[hard["prediction"],forward["prediction"],new["prediction"],new["scorer"]]
    const=dict(HARD=deps[0].split("/")[1],FORWARD=deps[1].split("/")[1],NEW=deps[2].split("/")[1],SCORER=deps[3].split("/")[1],
               HARD_PIN=hard["seal_sha256"],GL_PIN=forward["seal_sha256"],NEW_PIN=new["seal_sha256"],ARMS=ARMS,
               CSV_PIN=new["result"]["per_query_sha256"],
               METRICS_PIN=sha256(json.dumps(new["result"], sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    defs="\n".join(f"{k}={v!r}" for k,v in const.items())
    body="\n".join(map(getsource,(checked,digest,emit,mounted,fuse,score)))
    source=f"import json\nfrom hashlib import sha256\nfrom pathlib import Path\n{defs}\n{body}\nscore(Path('/kaggle/working'))\n"
    compile(source,SLUG,"exec")
    common=run_path(str(HERE.parent/"virtual_np/build.py"))
    out.mkdir(exist_ok=True,parents=True)
    (out/"run.py").write_text(source)
    metadata=dict(id=f"{OWNER}/{SLUG}",title=SLUG,code_file="run.py",language="python",kernel_type="script",is_private=True,
                  enable_gpu=False,enable_internet=False,docker_image=common["IMAGE"],kernel_sources=deps,dataset_sources=[],competition_sources=[])
    (out/"kernel-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    build(parser.parse_args().out)
