"""Compare continuous and binary MIST rankings of the same frozen WHUF candidates."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
import lzma
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_mist_rank import PEAK_SHIFT, POOL, grade, install_mist_runtime, load_encoder, mount_pool
from catalog_prior_whuf import OWNER, PINS, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-whuf-catalog-mist-soft"
HARD = "enveda-075-whuf-catalog-mist-rank"
FORWARD = "enveda-075-whuf-catalog-glacier-rank"
ARMS = ("mist", "soft", "shifted_mist", "shifted_soft", "mist_glacier", "soft_glacier", "shifted_soft_glacier")


def variant_bits(records):
    from rdkit import Chem
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    generator = GetMorganGenerator(radius=2, fpSize=4096)
    groups = []
    for record in records:
        group = []
        for variant in record["variants"]:
            m = Chem.MolFromSmiles(variant["smiles"])
            if m is None:
                raise ValueError("A frozen candidate failed RDKit parsing")
            group.append(list(generator.GetFingerprint(m).GetOnBits()))
        groups.append(group)
    return groups


def rank_bits(groups, values):
    total = float(values.sum())
    order = list(range(len(groups)))
    if not total:
        return order

    def score(bits):
        intersection = float(values[bits].sum())
        return intersection / (total + len(bits) - intersection)

    return sorted(order, key=lambda i: (-max(score(v) for v in groups[i]), i))


def fuse(mist, values):
    forward = sorted((i for i, score in enumerate(values) if score is not None), key=lambda i: (-values[i], i))
    positions = {}
    last = None
    for rank, index in enumerate(forward, 1):
        if rank == 1 or values[index] != last:
            tied_rank = rank
        positions[index] = tied_rank
        last = values[index]
    scores = {i: 1 / (10 + r) + (1 / (10 + positions[i]) if i in positions else 0) for r, i in enumerate(mist, 1)}
    return sorted(mist, key=scores.get, reverse=True)


def predict(tmp, out, pool_pin, hard_pin, gl_pin):
    import numpy as np
    from mist_features import fingerprint

    base, pool = mount_pool(pool_pin)
    hard_file = mounted(HARD, "whuf_catalog_mist_seal.json")
    hard = checked(hard_file, hard_pin)
    original = checked(hard_file.with_name("whuf_catalog_mist_predictions.json"), hard["prediction_sha256"])
    gl_file = mounted(FORWARD, "whuf_catalog_glacier_seal.json")
    forward = checked(gl_file, gl_pin)
    scores = checked(gl_file.with_name("whuf_catalog_glacier_predictions.json"), forward["forward_predictions_sha256"])
    data = lzma.decompress((tmp / "whuf_spectra.xz").read_bytes())
    if (sha256(data).hexdigest() != PINS["whuf_spectra.json"] or hard["pool_sha256"] != pool_pin
            or forward["pool_sha256"] != pool_pin or forward["mist_sha256"] != hard_pin
            or hard["structure_candidates_sha256"] != base["structure_candidates_sha256"]):
        raise ValueError("Frozen WHUF sources differ")
    data = json.loads(data)
    if len(data) != 42 or {r["query"] for r in data} != original["ranks"].keys() or scores["ranks"].keys() != pool["queries"].keys():
        raise ValueError("Unexpected WHUF spectrum roster")
    staged, model, encoder = load_encoder(tmp)
    if model != hard["model_sha256"] or digest(staged) != hard["runtime_sha256"]:
        raise ValueError("Cannot reproduce the binary fingerprint checkpoint/runtime")
    root = tmp / "subformula_assignments"
    root.mkdir()
    ranks, diagnostics = {}, {}
    for index, row in enumerate(data, 1):
        q = row["query"]
        if row["adduct"] != "[M+H]+":
            raise ValueError("The original MIST panel used protonated spectra")
        formula, = pool["queries"][q]["top1"]
        groups = variant_bits(pool["formula_structures"].get(formula, []))
        slate = list(range(len(groups)))
        ranks[q] = {}
        diagnostics[q] = {}
        for offset, hard_arm, soft_arm, detail in ((0.0, "mist", "soft", "actual"),
                                                  (PEAK_SHIFT, "shifted_mist", "shifted_soft", "shifted")):
            scan = dict(query_id=q + ("_shifted" if offset else ""), instrument="qTof", ion_type=row["adduct"],
                        peaks=[[mz + offset, i] for mz, i in row["peaks"]], precursor_mz=row["precursor_mz"])
            p, audit = fingerprint(scan, formula, encoder, root) if groups else (None, {})
            if p is not None and (p.shape != (4096,) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1):
                raise ValueError("Invalid probability vector")
            binary = rank_bits(groups, (p >= .187).astype(np.int32)) if p is not None else slate
            if binary != original["ranks"][q][hard_arm]:
                raise ValueError(f"Binary fingerprint order differs on {q}/{hard_arm}")
            ranks[q][hard_arm] = binary
            ranks[q][soft_arm] = rank_bits(groups, p.astype(np.float64)) if p is not None else slate
            diagnostics[q][detail] = audit
        gl_scores = scores["diagnostics"][q]["glacier_scores"]
        if len(gl_scores) != len(slate):
            raise ValueError("Forward values differ from candidate count")
        ranks[q]["mist_glacier"] = fuse(ranks[q]["mist"], gl_scores)
        if ranks[q]["mist_glacier"] != scores["ranks"][q]["mist_glacier"]:
            raise ValueError(f"Archived hard MIST/GLACIER rank differs on {q}")
        ranks[q]["soft_glacier"] = fuse(ranks[q]["soft"], gl_scores)
        ranks[q]["shifted_soft_glacier"] = fuse(ranks[q]["shifted_soft"], gl_scores)
        if any(sorted(r) != slate for r in ranks[q].values()):
            raise ValueError("Soft ranking changed the fixed candidate roster")
        if index % 7 == 0:
            print(f"Replayed binary and scored continuous MIST on {index}/42 spectra", flush=True)
    payload = emit(out / "whuf_catalog_mist_soft_predictions.json", dict(ranks=ranks, diagnostics=diagnostics))
    emit(out / "whuf_catalog_mist_soft_seal.json", dict(status="sealed", spectra=len(ranks), pool_sha256=pool_pin,
         structure_candidates_sha256=base["structure_candidates_sha256"], hard_seal_sha256=hard_pin,
         glacier_seal_sha256=gl_pin, prediction_sha256=payload, model_sha256=model, query_sha256=PINS["whuf_spectra.json"],
         protocol="Continuous Tanimoto is sum of predicted probabilities over candidate on-bits divided by total probability plus candidate bit count minus overlap. Compare the exact prior binary result and .035 Da shifted control. GLACIER values and equal RRF offset 10 are frozen."))


def build(args):
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    setup = run_path(str(HERE.parent / "marlin/build.py"))
    refs = ROOT / "data/references"
    hard = json.loads((refs / "075-whuf-catalog-mist-rank-2026-11-28.json").read_bytes())
    gl = json.loads((refs / "075-whuf-catalog-glacier-rank-2026-11-28.json").read_bytes())
    pool = json.loads((refs / "075-whuf-catalog-structure-pool-2026-11-28.json").read_bytes())
    if any(ref["status"] != "SCORED" for ref in (hard, gl, pool)):
        raise ValueError("Choose the completed WHUF frozen references")
    pool_pin = pool["seal_sha256"]
    target = SLUG
    deps = [pool["prediction"]]
    files = {}
    constants = {"SLUG": SLUG, "POOL": POOL, "HARD": HARD, "FORWARD": FORWARD, "ARMS": ARMS,
                 "PINS": PINS, "PEAK_SHIFT": PEAK_SHIFT}
    shared = ("import json,lzma\nfrom hashlib import sha256\nfrom pathlib import Path\n"
              + "\n".join(f"{k}={v!r}" for k,v in constants.items()) + "\n"
              + functions(HERE / "catalog_prior.py", ["checked", "mounted", "digest", "emit"])
              + getsource(mount_pool) + "\n")
    if args.stage == "predict":
        image, wheels = setup["IMAGE"], ["kvswim/frigidckpts-casmi26/1"]
        deps.extend([hard["prediction"], gl["prediction"], setup["STAGE"], setup["PREP"] + "/3"])
        data = (args.scratch / "whuf_spectra.json").read_bytes()
        if sha256(data).hexdigest() != PINS["whuf_spectra.json"]:
            raise ValueError("Changed anonymous spectra")
        files["whuf_spectra.xz"] = lzma.compress(data)
        subset = run_path(str(HERE.parent / "pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"] = subset(HERE.parent / "marlin/pilot.py",
                    {"STAGE", "VERSION", "MIST_SHA", "locate", "verify", "digest", "runtime"})
        raw = functions(HERE.parent / "whuf_pilot/run_t4.py", ["fingerprint"])
        if raw.count("return fp,dict(") != 1:
            raise ValueError("The original fingerprint function changed")
        files["mist_features.py"] = ("from math import prod\nimport json,re\nimport numpy as np\n"
                                    + raw.replace("return fp,dict(", "return probability.reshape(-1),dict(")).encode()
        methods = "\n".join(map(getsource, (load_encoder, variant_bits, rank_bits, fuse, predict)))
        files["soft.py"] = (shared + methods + f"\npredict(Path(__file__).parent,Path('/kaggle/working'),{pool_pin!r},"
                            f"{hard['seal_sha256']!r},{gl['seal_sha256']!r})\n").encode()
        run = getsource(install_mist_runtime) + "\ninstall_mist_runtime(inputs,tmp,'soft.py')\n"
    else:
        if not args.seal or len(args.seal) != 64:
            raise ValueError("Pin the completed anonymous soft-score seal")
        target += "-score"
        image, wheels = common["IMAGE"], [common["WHEEL"]]
        deps.append(f"{OWNER}/{SLUG}/{args.version}")
        pilot = ROOT / "artifacts/075-frontier/whuf-four/scoring/separate_scoring_labels.json"
        for p in (args.scratch / "whuf_labels.json", args.scratch / "identity_groups_private.json", pilot):
            content = p.read_bytes()
            if sha256(content).hexdigest() != PINS[p.name]:
                raise ValueError("Changed independent scoring truth")
            files[p.name] = content
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        files["grade.py"] = (shared + getsource(grade).replace("whuf_catalog_mist_", "whuf_catalog_mist_soft_")).encode()
        run = common["METRIC_BOOTSTRAP"] + f"\nfrom grade import grade\ngrade(tmp,out,{pool_pin!r},{args.seal!r})\n"
    packs = {k: common["pack"](data) for k, data in files.items()}
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='whuf-mist-soft-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(run, '    ')}"""
    compile(source, target, "exec")
    for key, blob in files.items():
        if key.endswith(".py"):
            compile(blob, key, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(source)
    meta = dict(id=f"{OWNER}/{target}", title=target, code_file="run.py", language="python", kernel_type="script",
                enable_gpu=False, enable_internet=False, is_private=True, docker_image=image, competition_sources=[],
                kernel_sources=deps, dataset_sources=wheels)
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp/enveda-whuf-dimer"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(parser.parse_args())
