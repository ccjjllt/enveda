"""Replace only the input formula in the sealed WHUF MARLIN pilot."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = ROOT / "artifacts/075-frontier"
BLIND = ARTIFACTS / "whuf-four/blind"
OWNER = "zhuating"
SLUG = "enveda-whuf-four-marlin-catalog"
CATALOG_PIN = "3ade2eff7093135fbf003714c9aa3080f5fa6659835819d3f8bc5f84bc17b1b6"
ASSET_PIN = "f19b2917d593954f14008b669f8f6872f7ecdcae6937f3b77f6f899c6c41415e"
ORIGINAL_RUNNER_PIN = "f65c48bf178986c32396d98d6db0064b2ca80def0a5420b7750cb6e4e13822ff"
ORIGINAL_DRIVER_PIN = "b28f10009effed6458429e04c8f72e49f1e7b24c9f5d7b24abf42f2bc2a3913b"
OLD_SEAL_PIN = "8f2077d0cb7aee531966f88ba1dbf3d0fd458f1cc786f57e402a45527c7ffbae"
OLD_RANKED_PIN = "5bbdc020ee1a37a25260d7292c476f391410e661078302f485cea80a55508909"
SPECTRA_PIN = "e35f07323544e2432fb9ca3af69ff060d3b820a862f813d881a8c3196818bf30"
FORMULAS_PIN = "e468042df75bb9567dbdcc3006309ba7e2cc6838aa7990c4142aebf56cca85e2"
FORMULA_SEAL_PIN = "c322aa7d7852c81669b9102e2e802244113071e67f1833289294f828b4ebf29e"
LABEL_PIN = "231c41f225a92d7b48ffdd214e97e043f7210c7059b308fe59aaf66cd79bad14"


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Input hash differs: " + path.name)
    return raw


def encode(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def substitute(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Sealed MARLIN implementation changed")
    return source.replace(old, new, 1)


def prepare_inputs():
    source = ARTIFACTS / "formula-catalog-prior/catalog_formula_predictions.json"
    catalog = json.loads(checked(source, CATALOG_PIN))["whuf"]
    scans = json.loads(checked(BLIND / "anonymous_spectra.json", SPECTRA_PIN))
    base_ranks = json.loads(checked(BLIND / "formula_ranks.json", FORMULAS_PIN))
    old = json.loads(checked(BLIND / "whuf_gpu_seal.json", OLD_SEAL_PIN))
    old_ranks = json.loads(checked(BLIND / "whuf_ranked_structures.json", OLD_RANKED_PIN))
    choices = {}
    if len(scans) != 4 or {s["query_id"] for s in scans} != catalog.keys() or catalog.keys() != old_ranks.keys():
        raise ValueError("Different fixed pilot rosters")
    for scan in scans:
        q = scan["query_id"]
        fixed = base_ranks[q]
        if not fixed or [r["formula"] for r in fixed] != catalog[q]["fragment"]:
            raise ValueError("Catalog and original fragment formula rosters differ")
        baseline, proposed = fixed[0]["formula"], catalog[q]["catalog"][0]
        previous = old["cases"][q]
        if (previous["scan_id"], previous["blind_formula"], previous["draws"]) != (scan["scan_id"], baseline, 64):
            raise ValueError("Archived baseline does not use the same spectrum, first formula and budget")
        source_rank = next(r["rank"] for r in fixed if r["formula"] == proposed)
        seed = int.from_bytes(sha256(("marlin-mist-c34-20261128" + q).encode()).digest()[:4], "big")
        choices[q] = dict(scan_id=scan["scan_id"], baseline_formula=baseline, catalog_formula=proposed,
                          original_fragment_rank=source_rank, seed=seed)
    return choices


def modified_driver():
    original = checked(HERE / "run_t4.py", ORIGINAL_DRIVER_PIN).decode()
    driver = substitute(original, "    stage,src=runtime(tmp)\n", "    stage,src=runtime(tmp)\n" +
                        f"    verify(stage,{ASSET_PIN!r})\n")
    driver = substitute(driver, "    roster={s['query_id'] for s in scans}\n", """    roster={s['query_id'] for s in scans}
    plan=json.loads((base/'catalog_choices.json').read_bytes())
    old=json.loads(verify(base/'original_gpu_seal.json',OLD_SEAL_PIN).read_bytes())
    old_ranks=json.loads(verify(base/'original_ranked_structures.json',OLD_RANKED_PIN).read_bytes())
    if plan['source_sha256']!=CATALOG_PIN or set(plan['choices'])!=roster or set(old_ranks)!=roster:
        raise ValueError('Different catalog formula or original structure archive')
""")
    driver = substitute(driver, "        proposal=first['formula'];row.update(blind_formula=proposal,formula_rank=1)\n", """        choice=plan['choices'][q]
        if choice['scan_id']!=scan['scan_id'] or choice['baseline_formula']!=first['formula']:
            raise ValueError('Catalog plan does not bind to the current blind spectrum and original formula')
        proposal=choice['catalog_formula']
        if not any(r['formula']==proposal and r['rank']==choice['original_fragment_rank'] for r in ranks[q]):
            raise ValueError('Catalog top formula was not among the original feasible compositions')
        row.update(blind_formula=proposal,formula_rank=1,original_formula=first['formula'],
                   original_fragment_rank=choice['original_fragment_rank'],seed=choice['seed'])
        if proposal==first['formula']:
            output[q]=old_ranks[q]
            row.update(old['cases'][q],status='reused_identical_formula',new_draws=0)
            print(q,'reused sealed 64 draws',flush=True)
            continue
""")
    driver = substitute(driver, "        torch.manual_seed(int.from_bytes(sha256(('marlin-mist-c34-20261128'+q).encode()).digest()[:4],'big'))\n", """        seed=int.from_bytes(sha256(('marlin-mist-c34-20261128'+q).encode()).digest()[:4],'big')
        if seed!=choice['seed']:raise ValueError('Original per-query seed changed')
        torch.manual_seed(seed)
""")
    driver = substitute(driver, "        row.update(status='generated',draws=64,accepted=", "        row.update(status='generated',draws=64,new_draws=64,accepted=")
    driver = substitute(driver, "              ranked_sha256=digest(path),formula_ranks_sha256=", """              source_catalog_sha256=CATALOG_PIN,catalog_choices_sha256=digest(base/'catalog_choices.json'),
              original_gpu_seal_sha256=OLD_SEAL_PIN,original_ranked_sha256=OLD_RANKED_PIN,
              ranked_sha256=digest(path),formula_ranks_sha256=""")
    driver = substitute(driver, "def fingerprint(scan,formula,encoder,tmp):\n", "\n".join(
        f"{name}={value!r}" for name, value in (("CATALOG_PIN", CATALOG_PIN), ("OLD_SEAL_PIN", OLD_SEAL_PIN),
                                                ("OLD_RANKED_PIN", OLD_RANKED_PIN))) + "\n\ndef fingerprint(scan,formula,encoder,tmp):\n")
    compile(driver, "catalog_marlin_driver", "exec")
    return driver.encode()


def gpu(original, out):
    choices = encode(dict(source_sha256=CATALOG_PIN, choices=prepare_inputs()))
    original_runner = checked(original / "run.py", ORIGINAL_RUNNER_PIN).decode()
    driver = modified_driver()
    files = {"catalog_choices.json": choices, "catalog_driver.py": driver,
             "original_gpu_seal.json": checked(BLIND / "whuf_gpu_seal.json", OLD_SEAL_PIN),
             "original_ranked_structures.json": checked(BLIND / "whuf_ranked_structures.json", OLD_RANKED_PIN)}
    packed = {n: (base64.b64encode(zlib.compress(raw, 9)).decode(), sha256(raw).hexdigest()) for n, raw in files.items()}
    marker = "    subprocess.run([sys.executable,str(tmp/'run_t4.py')],env=env,check=True)"
    addition = f"""    for name,(blob,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if hashlib.sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
"""
    source = substitute(original_runner, marker, addition + marker.replace("run_t4.py", "catalog_driver.py"))
    compile(source, SLUG, "exec")
    meta = json.loads((original / "kernel-metadata.json").read_bytes())
    if (meta["id"] != OWNER + "/enveda-whuf-four-marlin-t4" or not meta["enable_gpu"] or meta["enable_internet"]
            or meta["machine_shape"] != "NvidiaTeslaT4" or meta["competition_sources"]):
        raise ValueError("Original research device or input access has changed")
    meta.update(id=OWNER + "/" + SLUG, title=SLUG)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    (out / "kernel-metadata.json").write_bytes(encode(meta))
    return dict(versioned_original="zhuating/enveda-whuf-four-marlin-t4/1", kernel=meta["id"],
                code_sha256=sha256(source.encode()).hexdigest(), driver_sha256=sha256(driver).hexdigest(),
                catalog_prediction_sha256=CATALOG_PIN, choices_sha256=sha256(choices).hexdigest(),
                baseline_sha256=OLD_RANKED_PIN, queries=4, reused=sum(r["catalog_formula"] == r["baseline_formula"]
                for r in json.loads(choices)["choices"].values()), draws_per_query=64, new_gpu_draws=192)


def score(tmp, out, pin, driver_hash):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    from metric_keys import identity_function

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Official identity metric version changed")
    RDLogger.DisableLog("rdApp.*")
    parent, = [p.parent for p in Path("/kaggle/input").rglob("whuf_gpu_seal.json") if SLUG in p.parts]
    seal = json.loads(checked(parent / "whuf_gpu_seal.json", pin))
    new = json.loads(checked(parent / "whuf_ranked_structures.json", seal["ranked_sha256"]))
    old = json.loads(checked(tmp / "original_ranked_structures.json", OLD_RANKED_PIN))
    old_seal = json.loads(checked(tmp / "original_gpu_seal.json", OLD_SEAL_PIN))
    choices = json.loads(checked(tmp / "catalog_choices.json", seal["catalog_choices_sha256"]))["choices"]
    invariants = {"driver_sha256": driver_hash, "source_catalog_sha256": CATALOG_PIN, "anonymous_spectra_sha256": SPECTRA_PIN,
                  "formula_ranks_sha256": FORMULAS_PIN, "formula_seal_sha256": FORMULA_SEAL_PIN,
                  "original_gpu_seal_sha256": OLD_SEAL_PIN, "original_ranked_sha256": OLD_RANKED_PIN,
                  "public_assets_manifest_sha256": ASSET_PIN, "draws_per_ready_query": 64, "queries": 4,
                  "decoder_sha256": old_seal["decoder_sha256"], "mist_sha256": old_seal["mist_sha256"]}
    if seal["status"] != "sealed" or any(seal[k] != v for k, v in invariants.items()):
        raise ValueError("Preserved sampling and provenance invariants differ")
    if choices.keys() != new.keys() or old.keys() != new.keys() or seal["cases"].keys() != new.keys():
        raise ValueError("Incomplete four-query result")
    identify = identity_function()
    for q, choice in choices.items():
        case = seal["cases"][q]
        reuse = choice["catalog_formula"] == choice["baseline_formula"]
        if (case["scan_id"], case["blind_formula"], case["draws"], case["new_draws"], case["seed"]) != (
                choice["scan_id"], choice["catalog_formula"], 64, 0 if reuse else 64, choice["seed"]):
            raise ValueError("The bound spectrum/formula or draw count changed")
        if reuse and (case["status"] != "reused_identical_formula" or old[q] != new[q]):
            raise ValueError("An identical formula did not reuse the old output exactly")
        if not reuse and case["status"] != "generated":
            raise ValueError("Incomplete changed formula generation")
        mass = old_seal["cases"][q]["measured_neutral_mass"]
        if abs(mass - case["measured_neutral_mass"]) > 1e-9:
            raise ValueError("Changed measured mass target")
        for ranked in (old[q], new[q]):
            if len(ranked) > 25 or [r["rank"] for r in ranked] != list(range(1, len(ranked) + 1)):
                raise ValueError("Malformed rank list")
            for r in ranked:
                mol = Chem.MolFromSmiles(r["smiles"])
                identity = identify(r["smiles"])
                expected = (r["key"], tuple(tuple(v) for v in r["heavy"]))
                if mol is None or identity != expected or abs(r["mass_error_ppm"]) > 10.000001:
                    raise ValueError("An original-filter candidate fails independent verification")
                ppm = abs(CalcExactMolWt(mol) - mass) / mass * 1e6
                if ppm > 10.000001 or abs(ppm - abs(r["mass_error_ppm"])) > 1e-6:
                    raise ValueError("Native mass acceptance did not match independent RDKit")
    # The scoring labels enter only after the candidate output and all invariants are verified.
    labels = json.loads(checked(tmp / "separate_scoring_labels.json", LABEL_PIN))
    if labels.keys() != new.keys():
        raise ValueError("Independent author label roster differs")
    rows, metrics = [], {}
    for q, choice in sorted(choices.items()):
        truth = labels[q]
        if truth["anonymous_scan"] != choice["scan_id"]:
            raise ValueError("Author label is bound to a different spectrum")
        row = dict(query_id=q, author_sample=truth["author_sample"], author_formula=truth["normalized_formula"],
                   **choice, reused=seal["cases"][q]["status"] == "reused_identical_formula")
        for a, predictions, info in (("baseline", old, old_seal), ("catalog", new, seal)):
            rs = predictions[q]
            row[a] = dict(candidates=len(rs), accepted_draws=info["cases"][q]["accepted"],
                          rank=next((r["rank"] for r in rs if (r["key"], r["heavy"]) == (truth["key"], truth["heavy"])), None))
        rows.append(row)
    for a in ("baseline", "catalog"):
        rs = [r[a] for r in rows]
        metrics[a] = dict(candidate_queries=sum(bool(r["candidates"]) for r in rs), candidates=sum(r["candidates"] for r in rs),
                          accepted_draws=sum(r["accepted_draws"] for r in rs), top1=sum(r["rank"] == 1 for r in rs),
                          top5=sum(0 < (r["rank"] or 0) <= 5 for r in rs), top25=sum(r["rank"] is not None for r in rs),
                          mrr25=sum(1 / r["rank"] for r in rs if r["rank"]) / len(rows))
    result = dict(status="independently_scored", queries=4, comparison_pred_seal_sha256=pin,
                  baseline_ranked_sha256=OLD_RANKED_PIN, catalog_ranked_sha256=seal["ranked_sha256"],
                  label_sha256=LABEL_PIN, metrics=metrics, rows=rows,
                  scope="Same development identities and unchanged native sampler, seed, 64 draws and 10 ppm. One exactly equivalent archived query was reused. The same ranking policy scores each arm using its own predicted fingerprint. This diagnostic cannot establish wider structural or leaderboard gain.")
    (out / "catalog_marlin_score.json").write_bytes(encode(result))


def build_grade(out, prediction_seal, driver_hash, version):
    from inspect import getsource

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    subset = run_path(str(HERE.parent / "pure_isolates/build_positive.py"))["code_subset"]
    files = {"metric_keys.py": subset(HERE.parent / "virtual_np/c39_request_cache.py", {"identity_function"}),
             "catalog_choices.json": encode(dict(source_sha256=CATALOG_PIN, choices=prepare_inputs())),
             "original_gpu_seal.json": checked(BLIND / "whuf_gpu_seal.json", OLD_SEAL_PIN),
             "original_ranked_structures.json": checked(BLIND / "whuf_ranked_structures.json", OLD_RANKED_PIN),
             "separate_scoring_labels.json": checked(ARTIFACTS / "whuf-four/scoring/separate_scoring_labels.json", LABEL_PIN)}
    contents = {name: common["pack"](data) for name, data in files.items()}
    names = ("SLUG", "CATALOG_PIN", "ASSET_PIN", "OLD_SEAL_PIN", "OLD_RANKED_PIN", "SPECTRA_PIN", "FORMULAS_PIN",
             "FORMULA_SEAL_PIN", "LABEL_PIN")
    constants = "\n".join(f"{n}={globals()[n]!r}" for n in names)
    helpers = "\n".join(getsource(fn) for fn in (checked, encode, score))
    code = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
{constants}
{helpers}
with tempfile.TemporaryDirectory(prefix='catalog-marlin-score-') as d:
    tmp=Path(d)
    for name,(blob,want) in {contents!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=want:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    score(tmp,Path('/kaggle/working'),{prediction_seal!r},{driver_hash!r})
"""
    name = SLUG + "-score"
    compile(code, name, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    (out / "kernel-metadata.json").write_bytes(encode(dict(id=OWNER + "/" + name, title=name,
        code_file="run.py", language="python", kernel_type="script", is_private=True, enable_internet=False,
        enable_gpu=False, docker_image=common["IMAGE"], dataset_sources=[common["WHEEL"]], competition_sources=[],
        kernel_sources=[f"{OWNER}/{SLUG}/{version}"])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("gpu", "grade"))
    cli.add_argument("--original", type=Path, default=Path("/private/tmp/enveda-1128-whuf-pilot/gpu"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--seal")
    cli.add_argument("--driver")
    cli.add_argument("--version", default=1, type=int)
    args = cli.parse_args()
    if args.stage == "gpu":
        print(json.dumps(gpu(args.original, args.out), sort_keys=True))
    else:
        if args.seal is None or args.driver is None or len(args.seal) != 64 or len(args.driver) != 64:
            cli.error("Grade stage requires a completed prediction seal and bound driver digest")
        build_grade(args.out, args.seal, args.driver, args.version)
