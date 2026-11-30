"""Rank the fixed WHUF COCONUT structure pool with published MIST fingerprints."""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
from runpy import run_path

from catalog_prior_whuf import OWNER, PINS, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-whuf-catalog-mist-rank"
POOL = "enveda-075-whuf-catalog-structure-pool"
ARMS = ("catalog", "mass", "mist", "shifted_mist")
PROTON = 1.007276466621
PEAK_SHIFT = .035


def mount_pool(pin):
    p = mounted(POOL, "whuf_catalog_structure_seal.json")
    archived = checked(p, pin)
    return archived, checked(p.with_name("whuf_catalog_structure_candidates.json"), archived["structure_candidates_sha256"])


def ranks_for_query(scan, formula, records, encoder, scratch, make_fingerprint):
    from rdkit import Chem, DataStructs
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    # Match the author MARLIN sampler's published 4,096-bit, radius-2 fingerprint.
    generator = GetMorganGenerator(radius=2, fpSize=4096)
    mass = float(scan["precursor_mz"]) - PROTON
    indexes = list(range(len(records)))
    masses = [min(abs(v["exact_mass"] - mass) for v in record["variants"]) for record in records]
    closest = sorted(indexes, key=lambda i: (masses[i], i))
    result = dict(catalog=indexes, mass=closest, mist=indexes, shifted_mist=indexes)
    if not records:
        return result, {"status": "no_catalog_structure"}
    representatives = []
    for record in records:
        fps = []
        for variant in record["variants"]:
            m = Chem.MolFromSmiles(variant["smiles"])
            if m is None:
                raise ValueError("Frozen molecular candidate was invalid in the original RDKit runtime")
            fps.append(generator.GetFingerprint(m))
        representatives.append(fps)
    exact, null = {}, {}
    for arm in ("mist", "shifted_mist"):
        copy = dict(scan)
        if arm == "shifted_mist":
            copy["peaks"] = [[m + PEAK_SHIFT, i] for m, i in scan["peaks"]]
            copy["query_id"] = scan["query_id"] + "_shifted"
        fp, detail = make_fingerprint(copy, formula, encoder, scratch)
        if fp is not None and fp.any():
            bits = DataStructs.ExplicitBitVect(4096)
            bits.SetBitsFromList([i for i, bit in enumerate(fp) if bit])
            scores = [max(DataStructs.BulkTanimotoSimilarity(bits, variants)) for variants in representatives]
            result[arm] = sorted(indexes, key=lambda i: (-scores[i], i))
        if arm == "mist":
            exact = detail
        else:
            null = detail
    return result, dict(status="scored_fixed_membership", actual=exact, shifted=null, candidate_identities=len(records))


def load_encoder(tmp):
    from rdkit import RDLogger, rdBase
    import torch
    import yaml
    from marlin_runtime import locate, verify, runtime, MIST_SHA

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected official structure runtime")
    staged, sources = runtime(tmp / "model")
    from marlin.encoders import MistEncoder

    mist = verify(locate("mist_canopus.pt", "frigidckpts-casmi26"), MIST_SHA)
    config = yaml.safe_load((sources / "marlin/configs/infer_nplib1_mist.yaml").read_text())["mist_encoder"]
    config["checkpoint"] = str(mist)
    encoder = MistEncoder(config, "cpu", threshold=.187)
    weights = torch.load(mist, map_location="cpu", weights_only=False)
    weights = weights.get("state_dict", weights)
    weights = {k.removeprefix("encoder."): v for k, v in weights.items() if k.startswith("encoder.")} or weights
    loaded = dict(encoder.model.named_parameters())
    if not loaded or any(n not in weights or not torch.equal(w, weights[n]) for n, w in loaded.items()):
        raise ValueError("Original MIST model weights were not restored")
    return staged, MIST_SHA, encoder


def install_mist_runtime(inputs, tmp, entry):
    import os
    import subprocess
    import sys

    p, = (f for f in inputs.rglob('marlin_wheels.json') if 'enveda-075-marlin-mist-prepare' in f.parts)
    wheels = sorted((p.parent/'marlin_wheels').glob('*.whl'))
    if sys.version_info[:2] != (3, 12) or {w.name: sha256(w.read_bytes()).hexdigest() for w in wheels} != json.loads(p.read_bytes()):
        raise ValueError('Unverified prior MIST wheelhouse')
    site = tmp/'site'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--target', str(site), *map(str, wheels)], check=True)
    env = {**os.environ, 'PYTHONPATH': str(site)+os.pathsep+os.environ.get('PYTHONPATH',''), 'PIP_NO_INDEX': '1',
           'OMP_NUM_THREADS': '2', 'HF_HUB_OFFLINE': '1', 'WANDB_DISABLED': 'true'}
    subprocess.run([sys.executable, str(tmp/entry)], env=env, check=True)


def predict(tmp, out, pool_pin):
    import numpy as np
    from mist_features import fingerprint

    staged, mist_sha, encoder = load_encoder(tmp)
    model_ready = tmp / "subformula_assignments"
    model_ready.mkdir()
    raw = lzma.decompress((tmp / "whuf_spectra.xz").read_bytes())
    if sha256(raw).hexdigest() != PINS["whuf_spectra.json"]:
        raise ValueError("Spectral input differs from the blind source")
    data = json.loads(raw)
    archive, pool = mount_pool(pool_pin)
    if len(data) != 42 or {r["query"] for r in data} != pool["queries"].keys():
        raise ValueError("Spectra and catalog pools come from different panels")
    ranks, diagnostics = {}, {}
    for i, row in enumerate(data, 1):
        q = row["query"]
        first, = pool["queries"][q]["top1"]
        candidates = pool["formula_structures"].get(first, [])
        if row["adduct"] != "[M+H]+" or not np.isfinite(row["precursor_mz"]):
            raise ValueError("Expected the same protonation convention as the previous WHUF MIST pilot")
        scan = dict(query_id=q, instrument="qTof", peaks=row["peaks"],
                    precursor_mz=row["precursor_mz"], ion_type=row["adduct"])
        ranks[q], diagnostics[q] = ranks_for_query(scan, first, candidates, encoder, model_ready, fingerprint)
        if any(sorted(ranking) != list(range(len(candidates))) for ranking in ranks[q].values()):
            raise ValueError("A ranker changed the frozen candidate membership")
        if i % 5 == 0:
            print(f"Scored {i}/{len(data)} anonymous spectra", flush=True)
    rows_sha = emit(out / "whuf_catalog_mist_predictions.json", dict(ranks=ranks, diagnostics=diagnostics))
    emit(out / "whuf_catalog_mist_seal.json", dict(status="sealed", spectra=len(ranks), pool_sha256=pool_pin,
         structure_candidates_sha256=archive["structure_candidates_sha256"], prediction_sha256=rows_sha,
         model_sha256=mist_sha, runtime_sha256=digest(staged), query_sha256=PINS["whuf_spectra.json"],
         protocol="Identical catalog-top1 formula structures in all arms. Use the existing WHUF Q-ToF feature convention and MIST threshold .187, maximum Morgan r2/4096 Tanimoto over structural variants. Shifted control adds 0.035 Da to fragment peaks only."))


def grade(tmp, out, pool_pin, seal_pin):
    import csv
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    p = mounted(SLUG, "whuf_catalog_mist_seal.json")
    seal = checked(p, seal_pin)
    source, pool = mount_pool(pool_pin)
    predictions = checked(p.with_name("whuf_catalog_mist_predictions.json"), seal["prediction_sha256"])
    labels = checked(tmp / "whuf_labels.json", PINS["whuf_labels.json"])
    groups = checked(tmp / "identity_groups_private.json", PINS["identity_groups_private.json"])
    pilot = checked(tmp / "separate_scoring_labels.json", PINS["separate_scoring_labels.json"])
    if (seal["status"] != "sealed" or seal["pool_sha256"] != pool_pin
            or seal["structure_candidates_sha256"] != source["structure_candidates_sha256"]
            or len(labels) != 42 or len(groups) != 41 or predictions["ranks"].keys() != labels.keys()):
        raise ValueError("Prediction, candidate universe or label roster differ")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    withheld = {r["key"] for r in pilot.values()}
    rows = []
    dropped = set()
    for group in groups:
        key, = {identify(labels[q]["smiles"]) for q in group}
        if key is None:
            raise ValueError("Unbound hand-curated truth")
        if key[0] in withheld:
            dropped.add(key[0])
            continue
        q = min(group)
        first, = pool["queries"][q]["top1"]
        structures = pool["formula_structures"].get(first, [])
        identities = [(row["identity"][0], tuple(tuple(item) for item in row["identity"][1])) for row in structures]
        row = dict(molecule_id=q, structural_candidates=len(identities), truth_in_pool=key in identities,
                   assigned_actual=predictions["diagnostics"][q].get("actual", {}).get("assigned_subformulae"),
                   assigned_shifted=predictions["diagnostics"][q].get("shifted", {}).get("assigned_subformulae"))
        for arm in ARMS:
            order = predictions["ranks"][q][arm]
            if sorted(order) != list(range(len(identities))):
                raise ValueError("A score arm has a different structure slate")
            row[arm] = next((i for i, index in enumerate(order, 1) if identities[index] == key), 0)
        rows.append(row)
    if dropped != withheld or len(rows) != 37:
        raise ValueError("Incorrect independent evaluation roster")
    output = out / "whuf_catalog_mist_rows.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {a: dict(top1=sum(r[a] == 1 for r in rows), top5=sum(0 < r[a] <= 5 for r in rows),
                       top25=sum(0 < r[a] <= 25 for r in rows), mrr25=sum(1 / r[a] for r in rows if 0 < r[a] <= 25) / len(rows))
               for a in ARMS}
    emit(out / "whuf_catalog_mist_result.json", dict(status="scored", seal_sha256=seal_pin, pool_sha256=pool_pin,
         cases=len(rows), excluded_pilot=len(dropped), exact_truth_in_pool=sum(r["truth_in_pool"] for r in rows),
         metrics=metrics, labels_sha256=PINS["whuf_labels.json"], per_query_sha256=digest(output),
         scope="WHUF work uses the Q-ToF convention of the four earlier WHUF input spectra. The training exposure of public pretrained MIST and the physical device per scan may be incompletely documented. Shifting spectra probes use of their peaks, without providing a new valid chemical structure or new test cohort."))


def build(stage, scratch, out, pool_pin, seal_pin, version):
    import sys
    from inspect import getsource
    from textwrap import indent

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    setup = run_path(str(HERE.parent / "marlin/build.py"))
    image = common["IMAGE"]
    deps = [f"{OWNER}/{POOL}/1"]
    wheels = [common["WHEEL"]]
    target = SLUG
    constants = {"SLUG": SLUG, "POOL": POOL, "ARMS": ARMS, "PINS": PINS, "PROTON": PROTON, "PEAK_SHIFT": PEAK_SHIFT}
    common_code = ("import json,lzma\nfrom hashlib import sha256\nfrom pathlib import Path\n"
                   + "\n".join(f"{k}={v!r}" for k, v in constants.items()) + "\n"
                   + functions(HERE / "catalog_prior.py", ["checked", "mounted", "digest", "emit"]) + "\n"
                   + getsource(mount_pool) + "\n")
    files = {}
    if stage == "predict":
        raw = (scratch / "whuf_spectra.json").read_bytes()
        if sha256(raw).hexdigest() != PINS["whuf_spectra.json"]:
            raise ValueError("Anonymous input changed")
        files["whuf_spectra.xz"] = lzma.compress(raw, preset=6)
        subset = run_path(str(HERE.parent / "pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"] = subset(HERE.parent / "marlin/pilot.py",
                   {"STAGE", "VERSION", "MIST_SHA", "locate", "verify", "digest", "runtime"})
        files["mist_features.py"] = ("from math import prod\nimport json,re\nimport numpy as np\n"
                         + functions(HERE.parent / "whuf_pilot/run_t4.py", ["fingerprint"])).encode()
        files["ranker.py"] = (common_code + getsource(ranks_for_query) + "\n" + getsource(load_encoder) + "\n" + getsource(predict)
                     + f"\npredict(Path(__file__).parent,Path('/kaggle/working'),{pool_pin!r})\n").encode()
        deps.extend([setup["STAGE"], setup["PREP"] + "/3"])
        wheels = ["kvswim/frigidckpts-casmi26/1"]
        image = setup["IMAGE"]
        run = getsource(install_mist_runtime) + "\ninstall_mist_runtime(inputs,tmp,'ranker.py')\n"
    else:
        if not seal_pin or len(seal_pin) != 64:
            raise ValueError("Expected completed blinded MIST rank seal")
        target += "-score"
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        pilot = ROOT / "artifacts/075-frontier/whuf-four/scoring/separate_scoring_labels.json"
        for p in (scratch / "whuf_labels.json", scratch / "identity_groups_private.json", pilot):
            raw = p.read_bytes()
            if sha256(raw).hexdigest() != PINS[p.name]:
                raise ValueError("Truth file changed: " + p.name)
            files[p.name] = raw
        files["grade.py"] = (common_code + getsource(grade)).encode()
        deps.append(f"{OWNER}/{SLUG}/{version}")
        run = common["METRIC_BOOTSTRAP"] + f"\nfrom grade import grade\ngrade(tmp,out,{pool_pin!r},{seal_pin!r})\n"
    packages = {k: common["pack"](v) for k, v in files.items()}
    source = f"""import base64,json,os,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='whuf-catalog-mist-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packages!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(run, '    ')}"""
    compile(source, target, "exec")
    for key, blob in files.items():
        if key.endswith(".py"):
            compile(blob, key, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    metadata = dict(id=f"{OWNER}/{target}", title=target, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=image,
                    kernel_sources=deps, dataset_sources=wheels, competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--scratch", type=Path, default=Path("/private/tmp/enveda-whuf-dimer"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool-pin", required=True)
    parser.add_argument("--seal-pin")
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()
    if len(args.pool_pin) != 64:
        parser.error("--pool-pin must be the exact sealed catalog artifact SHA-256")
    build(args.stage, args.scratch, args.out, args.pool_pin, args.seal_pin, args.version)
