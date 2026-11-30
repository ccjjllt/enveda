"""Package NP60 PubChem fingerprint scoring and independently paired evaluation."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path

import los_full_fingerprint_rerank as fp
from los_blind_formula_probe import heavy
from los_prefix_formula_candidates import replace_once
from pc_guard_identity_audit import packed_label
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-np60-pubchem-fingerprint"
C34 = "jiyujia/enveda-075-0511-np60-native-top5/1"
C34_SEAL = "8f08c9f303cac913ddb946dc95bc8bd09ad306e9b5898afb058b902f89dd4de7"
QUERY_PIN = "2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4"
LABEL_PIN = "ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa"
LABEL_ARCHIVE = Path("/private/tmp/enveda-1128-vtfill/np60-score/run.py")
CASES = 60
ARMS = ("catalog_top5", "c34_mass_top5")
PREDICTIONS = "np60_pubchem_fingerprint_predictions.json"
PREDICTION_SEAL = "np60_pubchem_fingerprint_seal.json"
GRADE_FILE = "np60_pubchem_fingerprint_score.json"
GRADE_ROWS = "np60_pubchem_fingerprint_rows.csv"


def original_stock():
    import csv

    path = mounted(C34.split("/")[1], "np60_koushik_seal.json")
    seal = checked(path, C34_SEAL)
    stock = path.with_name(STOCK_FILE)
    if (seal["status"] != "sealed" or seal["queries"] != CASES or seal["queries_sha256"] != QUERY_PIN
            or digest(stock) != seal["hashes"][STOCK_FILE]):
        raise ValueError("The original NP60 stock no longer matches the frozen blind panel")
    with stock.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {row["molecule_id"]: row["smiles"].split(";") for row in rows}
    if len(rows) != CASES or len(result) != CASES or any(
            not 1 <= len(order) <= STOCK_LIMIT or not all(order) for order in result.values()):
        raise ValueError("The original NP60 stock has a different roster or candidate budget")
    return result, seal["hashes"][STOCK_FILE]


def unpack_np60_labels(pin):
    import base64
    import io
    import zlib

    import pyarrow.parquet as pq

    data = zlib.decompress(base64.b64decode(LABEL_BLOB))
    if sha256(data).hexdigest() != pin:
        raise ValueError("The independent NP60 labels do not match the original label digest")
    return pq.read_table(io.BytesIO(data), columns=["molecule_id", "truth_smiles", "truth_key",
                                                   "source", "scaffold"]).to_pylist()


def native_receipt():
    data = json.loads((ROOT / "data/references/075-0511-np60-native-top5-2026-11-28.json").read_bytes())
    if (data["status"] != "SCORED" or data["gpu_notebook"] != C34 or data["gpu_seal_sha256"] != C34_SEAL
            or data["input_sha256"] != QUERY_PIN or data["result"]["labels_sha256"] != LABEL_PIN):
        raise ValueError("The original independently scored NP60 receipt changed")
    return data["result"]["overall"]


def read_label_package(path):
    old = json.loads((ROOT / "data/references/075-vt-fill-2026-11-28.json").read_bytes())["cohorts"]["np60"]["score"]
    if (not old["complete"] or old["ref"] != "jiyujia/enveda-075-vt-fill-np60-score/1"
            or sha256(path.read_bytes()).hexdigest() != old["source_sha256"]):
        raise ValueError("Expected the previously verified independent NP60 label package")
    return packed_label(path, LABEL_PIN)


def np60_grade_source():
    source = getsource(fp.grade)
    source = replace_once(
        source,
        '''    label_path = mounted(pins["label_ref"].split("/")[1], "labels.parquet")
    if digest(label_path) != pins["labels"]:
        raise ValueError("Independent labels changed")
    labels = pq.read_table(label_path, columns=["molecule_id", "truth_smiles", "truth_key", "heavy", "generic_murcko"]).to_pylist()
    if (len(labels) != CASES or len({r["generic_murcko"] for r in labels}) != CASES''',
        '''    labels = unpack_np60_labels(pins["labels"])
    if (len(labels) != CASES or len({r["truth_key"] for r in labels}) != CASES''',
    )
    source = replace_once(
        source,
        '''        expected = (label["truth_key"], tuple(tuple(pair) for pair in json.loads(label["heavy"])))
        if identify(label["truth_smiles"]) != expected:''',
        '''        expected = identify(label["truth_smiles"])
        if expected is None or expected[0] != label["truth_key"]:''',
    )
    source = replace_once(
        source,
        'row = dict(molecule_id=q, stock_rank=first_rank(stock[q], expected, identify), formula_ranks={}, ranks={})',
        'row = dict(molecule_id=q, source=label["source"], scaffold=label["scaffold"], '
        'stock_rank=first_rank(stock[q], expected, identify), formula_ranks={}, ranks={})',
    )
    source = replace_once(
        source,
        '''    if sum(r["stock_rank"] > 0 for r in rows) != 1:
        raise ValueError("Archived stock comparison no longer reproduces the one-hit E18057 control")
    groups = {"all": rows, "stock_misses": [r for r in rows if not r["stock_rank"]]}''',
        '''    if (sum(r["stock_rank"] > 0 for r in rows) != STOCK_HITS
            or not math.isclose(sum(1/r["stock_rank"] for r in rows if r["stock_rank"])/CASES,
                                STOCK_MRR25, abs_tol=1e-12, rel_tol=0.)):
        raise ValueError("Archived stock no longer reproduces the original independent NP60 score")
    groups = {"all": rows, "stock_misses": [r for r in rows if not r["stock_rank"]]}
    groups.update({"source_" + src: [r for r in rows if r["source"] == src]
                   for src in sorted({r["source"] for r in rows})})''',
    )
    source = replace_once(source, 'dict(molecule_id=r["molecule_id"], stock_rank=r["stock_rank"],',
                          'dict(molecule_id=r["molecule_id"], source=r["source"], scaffold=r["scaffold"], '
                          'stock_rank=r["stock_rank"],')
    return replace_once(source, "Fixed external E18057 sample and sealed candidate source, not a leaderboard result.",
                        "Fixed external NP60 sample and independent labels. This score is for the sealed cohort.")


def np60_pair_scores_source():
    body = getsource(fp.paired_scores)
    body = replace_once(body, "draws = np.random.default_rng(20261128).integers(0, len(rows), (5000, len(rows)))",
                        'interval = paired_scaffold_interval([{"scaffold": r["scaffold"], "probe_delta_rr": float(x)} '
                        'for r, x in zip(rows, delta, strict=True)], "probe", draws=5000)')
    return replace_once(body, "np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()", 'interval["percentile_95"]')


def build(stage, out, shortlist_ref, shortlist_seal, cache_ref, cache_seal, proposal_ref, proposal_seal,
          rerank_ref=None, rerank_seal=None, label_archive=LABEL_ARCHIVE):
    import los_np60_pubchem_morgan_rank as rank

    pairs = (
        (shortlist_ref, shortlist_seal, "enveda-075-np60-pubchem-morgan"),
        (cache_ref, cache_seal, "enveda-075-np60-c34-query-cache"),
        (proposal_ref, proposal_seal, "enveda-075-np60-pubchem-proposals"),
    )
    if stage == "grade":
        pairs += ((rerank_ref, rerank_seal, SLUG),)
    elif rerank_ref is not None or rerank_seal is not None:
        raise ValueError("No independent prediction seal enters the prediction package")
    if any(not re.fullmatch(rf"{OWNER}/{slug}/[1-9][0-9]*", ref or "")
           or not re.fullmatch(r"[0-9a-f]{64}", pin or "") for ref, pin, slug in pairs):
        raise ValueError("Use exact NP60 upstream versions and seal SHA-256 values")
    overall = native_receipt()
    stock_mrr = overall["mrr25"]["stock"]
    if overall["stock_top25"] != 48 or not isfinite(stock_mrr):
        raise ValueError("Expected the original scored 48/60 NP60 stock control")
    stock_keys = ("ASSETS", "N_BITS", "BUDGET", "FULL_LIMIT", "STOCK_LIMIT", "STOCK_HEAD", "PPM", "VIEWS",
                  "STOCK_FILE", "SHORTLIST_FILES", "CONTROL_FILES")
    constants = {key: getattr(fp, key) for key in stock_keys}
    constants.update(rank.NP60_RUNTIME_CONSTANTS)
    constants.update(C34=C34, C34_SEAL=C34_SEAL, QUERY_PIN=QUERY_PIN, CASES=CASES, ARMS=ARMS,
                     RERANK_FILE=PREDICTIONS, RERANK_SEAL=PREDICTION_SEAL, GRADE_FILE=GRADE_FILE, GRADE_ROWS=GRADE_ROWS,
                     POLICY=fp.POLICY.replace("LOTS", "PubChem"))
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    pins = dict(shortlist_ref=shortlist_ref, shortlist=shortlist_seal, cache_ref=cache_ref,
                cache=cache_seal, proposal_ref=proposal_ref, proposal=proposal_seal, c34=C34_SEAL, control=False)
    mounts = [C34, cache_ref, proposal_ref, shortlist_ref]
    extra = []
    if stage == "grade":
        mounts.append(rerank_ref)
        pins.update(rerank_ref=rerank_ref, rerank=rerank_seal, labels=LABEL_PIN)
        labels, _ = common["pack"](read_label_package(label_archive))
        constants.update(LABEL_BLOB=labels, STOCK_HITS=48, STOCK_MRR25=stock_mrr)
        extra = [getsource(unpack_np60_labels), getsource(heavy), getsource(fp.first_rank),
                 functions(HERE.parent / "four_arm/retrieval_pilot_score.py", ["paired_scaffold_interval"]),
                 np60_pair_scores_source(), np60_grade_source()]
    else:
        extra = [getsource(fp.best_unique), getsource(fp.predict)]
    identity = ("from collections import Counter\nfrom functools import lru_cache\n"
                + functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"]))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ["checked", "mounted", "digest", "emit"])
    names = "\n".join(f"{key}={value!r}" for key, value in constants.items())
    code = "\n\n".join((
        "import json,os,random,re,subprocess,sys,tempfile\nfrom collections import defaultdict\n"
        "from hashlib import sha256\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n"
        "for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'",
        common["METRIC_BOOTSTRAP"], names, helpers,
        *(getsource(f) for f in (*rank.NP60_RUNTIME_FUNCTIONS, original_stock, fp.load_shortlist, fp.within_native, fp.conservative)),
        *extra,
        f"with tempfile.TemporaryDirectory(prefix='np60-pubchem-fingerprint-') as work:\n"
        f"    Path(work,'official_identity.py').write_text({identity!r})\n    sys.path.insert(0,work)\n    {stage}(out,{pins!r})\n",
    ))
    slug = SLUG + ("-score" if stage == "grade" else "")
    compile(code, slug, "exec")
    compile(identity, "official_identity.py", "exec")
    out.mkdir(exist_ok=False, parents=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common["WHEEL"]] if stage == "grade" else [fp.ASSETS, common["WHEEL"]],
                docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts,
                artifacts=[GRADE_FILE, GRADE_ROWS] if stage == "grade" else [PREDICTIONS, PREDICTION_SEAL])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "grade"))
    cli.add_argument("--out", type=Path, required=True)
    for flag in ("shortlist-ref", "shortlist-seal", "cache-ref", "cache-seal", "proposal-ref", "proposal-seal"):
        cli.add_argument("--" + flag, required=True)
    cli.add_argument("--rerank-ref")
    cli.add_argument("--rerank-seal")
    cli.add_argument("--label-archive", type=Path, default=LABEL_ARCHIVE)
    print(json.dumps(build(**vars(cli.parse_args()))))
