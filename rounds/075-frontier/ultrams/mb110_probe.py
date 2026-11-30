"""Freeze a blind, fixed-candidate UltraMS comparison on the authentic v80 MassBank archive."""

import argparse
import csv
from hashlib import sha256
from inspect import getsource
import io
import json
from pathlib import Path
import re
from runpy import run_path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
from real_trace_build import functions


OWNER = "jiyujia"
SLUG = "enveda-075-ultrams-mb110-blind"
ASSET_SLUG = "enveda-075-ultrams-open-assets"
ASSET_SEAL = "ultrams_open_assets_seal.json"
DEPTH_REF = "jiyujia/enveda-075b-massbank-pubchem-depth/2"
DEPTH_SHA = "ca1042629166b8935e1f08f726586246c763ee31f64de02865c41a19d5363f24"
STOCK_REF = "ccjjllt/enveda-075-0511-mb110-native-top5/1"
STOCK_SHA = "e0734145d51ec69e012218bc4f10fa74e86c628aab8e01466b9d49925292a4c3"
SPECTRA_SHA = "6d929eaaaa1eba1f9097129ceaf915209adf4ed999e2dc6e376926d6c42bbd26"
PREDICTIONS = "ultrams_mb110_predictions.json"
SEAL = "ultrams_mb110_prediction_seal.json"
METHODS = ("c34", "ultrams", "rrf25", "wrong_spectrum")
CASE_COUNT = 110
SCAN_COUNT = 170
POLICY = (
    "Use the fixed MassBank v80 110 identities and 170 accepted experimental spectra. Use the same "
    "historical physical C34 PubChem top 100 in all arms. Collapse official candidate identities in "
    "C34 order, retain the first literal, and keep the original order as the C34 baseline. Score each "
    "candidate by mean cosine to its original measured spectra. Fuse two ranks with equal 1/(25+rank) "
    "terms. The closest different query with the same recorded instrument and adduct within 10 Da "
    "provides the wrong fragment peaks. Keep each target's measured precursor and number of scans fixed. "
    "Each hybrid preserves the first 20 original candidates "
    "and offers up to five novel identities from the same fixed source."
)


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed sealed archive: {path.name}")
    return raw


def frozen_queries(archive):
    source = ROOT / "data/references"
    receipt = json.loads((source / "075-0511-mb110-fr-transfer-2026-11-28.json").read_bytes())
    original = json.loads((source / "075-0511-mb110-native-top5-2026-11-28.json").read_bytes())
    original_hashes = original["gpu_receipt"]["hashes"]
    provenance = receipt["planner_receipt"]["source_input_sha256"]
    if original["gpu_notebook"] != STOCK_REF or original_hashes["koushik_stock.csv"] != STOCK_SHA:
        raise ValueError("The complete authentic v80 stock archive changed")
    evidence = json.loads(checked(archive / "final_top5_c41_provenance.json", provenance["final_top5_c41_provenance.json"]))
    if any(evidence["file_sha256"][f"{model}_work/{model}_in.json"] != SPECTRA_SHA for model in ("ice", "gl")):
        raise ValueError("The measured v80 spectra do not match the jointly accepted native request")
    stock = csv.DictReader(io.StringIO(checked(archive / "koushik_stock.csv", STOCK_SHA).decode()))
    ordered = {row["molecule_id"]: row["smiles"].split(";") for row in stock}
    native = json.loads(checked(archive / "ice_work/ice_in.json", SPECTRA_SHA))
    pc = json.loads(checked(archive / "pc_lists.json", provenance["pc_lists.json"]))
    queries = {row["mid"]: [{"mz": s["mz"], "intensity": s["it"], "precursor_mz": s["prec"],
                             "adduct": s["adduct"], "instrument": s["instrument"]} for s in row["spectra"]]
               for row in native}
    if (len(native) != CASE_COUNT or len(queries) != CASE_COUNT or queries.keys() != ordered.keys()
            or queries.keys() != pc.keys() or sum(map(len, queries.values())) != SCAN_COUNT
            or any(len(s) != 25 or not all(s) for s in ordered.values())
            or any(not specs or any(s["adduct"] != "[M+H]+" or not s["mz"] or len(s["mz"]) != len(s["intensity"])
                                  for s in specs) for specs in queries.values())):
        raise ValueError("Expected the covered MassBank v80 spectrum and stock roster")
    return dict(stock=ordered, queries=queries,
                heads={mid: {"pc": row["pc"], "target": row["target"]} for mid, row in pc.items()})


def read_blind(inputs, encoded, encoded_sha):
    import base64
    import math
    import zlib

    blind = json.loads(assert_bytes(zlib.decompress(base64.b64decode(encoded)), encoded_sha))
    path = mounted(inputs, DEPTH_REF, "pc_depth.json")
    depth = json.loads(checked(path, DEPTH_SHA))
    stock, spectra, heads = (blind[k] for k in ("stock", "queries", "heads"))
    if len(stock) != CASE_COUNT or not (stock.keys() == spectra.keys() == depth.keys() == heads.keys()):
        raise ValueError("The C34 depth archive has changed query coverage")
    candidates = {}
    for mid, row in depth.items():
        values, target = row["pc"], row["target"]
        head = heads[mid]
        if (len(values) != 100 or len(head["pc"]) != 25 or not all(values)
                or not math.isclose(target, head["target"], rel_tol=0., abs_tol=1e-8)
                or {identify(s) for s in values[:25]} != {identify(s) for s in head["pc"]}):
            raise ValueError(f"The frozen C34 candidate pool differs at {mid}")
        seen = set()
        retained = []
        for literal in values:
            key = identify(literal)
            if key is None:
                raise ValueError(f"The strict C34 candidate has an invalid identity at {mid}")
            if key not in seen:
                retained.append(literal)
                seen.add(key)
        candidates[mid] = retained
    return stock, spectra, candidates, {mid: row["target"] for mid, row in depth.items()}


def assert_bytes(data, expected):
    if sha256(data).hexdigest() != expected:
        raise ValueError("Changed frozen query bytes")
    return data


def mounted(root, ref, name):
    slug = ref.split("/")[1]
    path, = (p for p in root.rglob(name) if slug in p.parts)
    return path


def locate_assets(ref, pin):
    from hashlib import file_digest

    path = mounted(inputs, ref, ASSET_SEAL)
    data = json.loads(checked(path, pin))
    layout = data["layout"]
    if (data["status"] != "sealed"
            or data["versions"]["github"]["commit"] != "b96fa822bf3eb76b1a1fba2d8968f3e77b224b77"
            or any(name not in layout for name in ("source_dir", "backbone", "projection", "chemberta_dir"))
            or any(layout[name] not in data["files"] for name in ("backbone", "projection"))):
        raise ValueError("The release archive does not bind the exact UltraMS source and selected weights")
    root = path.parent.resolve()
    heavy = {layout["backbone"], layout["projection"], str(Path(layout["chemberta_dir"])/"model.safetensors")}
    for name, artifact in data["files"].items():
        item = (root/name).resolve()
        if not item.is_relative_to(root) or item.stat().st_size != artifact["bytes"]:
            raise ValueError("The released UltraMS archive has an unexpected path or file size")
        if name not in heavy:
            with item.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != artifact["sha256"]:
                    raise ValueError(f"Changed author file: {name}")
    return (root/layout["source_dir"]/"src", root/layout["backbone"], root/layout["projection"], root/layout["chemberta_dir"])


def make_donors(spectra, masses):
    from collections import Counter

    dominant = {mid: min(Counter((r["adduct"], r["instrument"]) for r in scans).items(),
                         key=lambda kv: (-kv[1], kv[0]))[0] for mid, scans in spectra.items()}
    matched = {}
    for mid, mass in masses.items():
        candidates = [(abs(mass - other_mass), other) for other, other_mass in masses.items()
                      if other != mid and dominant[mid] == dominant[other] and abs(mass - other_mass) <= 10.]
        matched[mid] = min(candidates)[1] if candidates else None
    return matched


def wrong_fragments(scans, reference):
    output = []
    for i, scan in enumerate(scans):
        pool = [r for r in reference if (r["adduct"], r["instrument"]) == (scan["adduct"], scan["instrument"])] or reference
        donor = pool[i % len(pool)]
        output.append(dict(mz=donor["mz"], intensity=donor["intensity"], precursor_mz=scan["precursor_mz"]))
    return output


def controls(scored, original):
    ultra = sorted(range(len(original)), key=lambda i: (-float(scored[i]), i))
    ranks = {i: rank for rank, i in enumerate(ultra, 1)}
    joint = sorted(range(len(original)), key=lambda i: (-(1/(26+i) + 1/(25+ranks[i])), i))
    return [original[i] for i in ultra], [original[i] for i in joint]


def slates(stock, ranked):
    blocked = {identify(literal) for literal in stock}
    additions = [literal for literal in ranked if identify(literal) not in blocked][:5]
    return dict(full=ranked, pure=ranked[:25], hybrid=stock[:20] + additions + stock[20:25-len(additions)])


def predict(out, pins, packed, use_gpu):
    import importlib
    from time import monotonic

    import numpy as np
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    started = monotonic()
    stock, measured, candidates, targets = read_blind(inputs, *packed)
    asset_source, backbone, projection, chemberta = locate_assets(pins["assets_ref"], pins["assets"])
    runtime = importlib.import_module("author_scoring")
    scorer = runtime.AuthorScorer(asset_source, backbone, projection, chemberta, device="cuda:0" if use_gpu else "cpu")
    donors = make_donors(measured, targets)
    all_scans = [r for scans in measured.values() for r in scans]
    if len(all_scans) != SCAN_COUNT:
        raise ValueError("Changed measured spectrum count")
    query_vectors = scorer.encode_spectra(all_scans, batch_size=32)
    index, end = {}, 0
    for mid, scans in measured.items():
        index[mid] = slice(end, end+len(scans))
        end += len(scans)
    wrong = {mid: wrong_fragments(measured[mid], measured[donor]) for mid, donor in donors.items() if donor is not None}
    wrong_index, wrong_scans = {}, []
    for mid, scans in wrong.items():
        wrong_index[mid] = slice(len(wrong_scans), len(wrong_scans)+len(scans))
        wrong_scans.extend(scans)
    wrong_vectors = scorer.encode_spectra(wrong_scans, batch_size=32) if wrong_scans else np.empty((0, 768))
    literals = sorted({s for pool in candidates.values() for s in pool})
    embeddings = scorer.encode_smiles(literals, batch_size=96 if use_gpu else 16)
    if (query_vectors.shape != (SCAN_COUNT, 768) or embeddings.shape != (len(literals), 768)
            or wrong_vectors.shape != (len(wrong_scans), 768)
            or any(not np.isfinite(x).all() for x in (query_vectors, embeddings, wrong_vectors))):
        raise ValueError("The two frozen author encoders produced an invalid feature array")
    index_lit = {s: i for i, s in enumerate(literals)}
    result = {}
    for mid, pool in candidates.items():
        vector = embeddings[[index_lit[s] for s in pool]]
        scores = scorer.cosine_scores(query_vectors[index[mid]], vector).mean(axis=0)
        ultra, fused = controls(scores, pool)
        donor = donors[mid]
        wrong = None
        if donor is not None:
            values = scorer.cosine_scores(wrong_vectors[wrong_index[mid]], vector).mean(axis=0)
            wrong = [pool[i] for i in sorted(range(len(pool)), key=lambda i: (-float(values[i]), i))]
        lists = dict(c34=pool, ultrams=ultra, rrf25=fused, wrong_spectrum=wrong)
        orders = {k: slates(stock[mid], v) if v is not None else None for k, v in lists.items()}
        if any(o is not None and (set(o["full"])!=set(pool) or len(o["hybrid"])!=25
                                 or o["hybrid"][:20]!=stock[mid][:20]) for o in orders.values()):
            raise ValueError(f"A treatment changed its exact candidate set or protected head at {mid}")
        result[mid] = dict(stock=stock[mid], donor=donor, orders=orders)
    raw = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()+b"\n"
    (out/PREDICTIONS).write_bytes(raw)
    seal = dict(status="sealed", cases=CASE_COUNT, scans=SCAN_COUNT, methods=list(METHODS),
                paired_wrong_cases=sum(d is not None for d in donors.values()), inputs=pins, stock_sha256=STOCK_SHA,
                spectra_sha256=SPECTRA_SHA, candidate_sha256=DEPTH_SHA, blind_payload_sha256=packed[1],
                predictions_sha256=sha256(raw).hexdigest(), distinct_literals=len(literals), budget=100,
                seconds=monotonic()-started, device="cuda" if use_gpu else "cpu", policy=POLICY)
    (out/SEAL).write_text(json.dumps(seal, indent=2)+"\n")
    print(json.dumps(seal), flush=True)


def build(out, assets_ref, assets_seal, archive, cpu=False):
    if (not re.fullmatch(rf"{OWNER}/{ASSET_SLUG}/[1-9][0-9]*", assets_ref or "")
            or not re.fullmatch(r"[0-9a-f]{64}", assets_seal or "")):
        raise ValueError("Provide the completed UltraMS release and its exact artifact seal")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    blind = frozen_queries(archive)
    packed = common["pack"](json.dumps(blind, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())
    pins = dict(assets_ref=assets_ref, assets=assets_seal, candidate=DEPTH_REF, stock=STOCK_REF)
    ident = functions(HERE.parent / "virtual_np/c39_request_cache.py", ["identity_function"])
    author = (HERE / "author_scoring.py").read_text()
    names = ("ASSET_SEAL", "DEPTH_REF", "DEPTH_SHA", "STOCK_SHA", "SPECTRA_SHA", "PREDICTIONS",
             "SEAL", "METHODS", "CASE_COUNT", "SCAN_COUNT", "POLICY")
    constants = "\n".join(f"{name}={globals()[name]!r}" for name in names)
    code = "\n\n".join((
        "import json,os,subprocess,sys,tempfile\nfrom hashlib import sha256\nfrom collections import Counter\n"
        "from functools import lru_cache\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"
        "out=Path('/kaggle/working')\n\nfor key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'): os.environ[key]='1'",
        common["METRIC_BOOTSTRAP"], constants, ident, "identify=identity_function()",
        *(getsource(f) for f in (checked, assert_bytes, mounted, locate_assets, read_blind, make_donors, wrong_fragments,
                                controls, slates, predict)),
        f"with tempfile.TemporaryDirectory(prefix='ultrams-mb110-') as work:\n"
        f"    Path(work,'author_scoring.py').write_text({author!r})\n    sys.path.insert(0,work)\n"
        f"    predict(out,{pins!r},{packed!r},{not cpu!r})\n",
    ))
    slug = SLUG + ("-cpu" if cpu else "")
    compile(code, slug, "exec")
    compile(author, "author_scoring.py", "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=not cpu, enable_internet=False, competition_sources=[],
                kernel_sources=[assets_ref, DEPTH_REF], dataset_sources=[common["WHEEL"]], docker_image=common["IMAGE"])
    if not cpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), mounts=meta["kernel_sources"],
                blind_payload_sha256=packed[1], source_scans=SCAN_COUNT, cases=CASE_COUNT, outputs=[PREDICTIONS, SEAL])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--assets-ref", required=True)
    cli.add_argument("--assets-seal", required=True)
    cli.add_argument("--archive", type=Path, default=Path("/private/tmp/enveda-075-koushik-fr-interfaces"))
    cli.add_argument("--cpu", action="store_true")
    print(json.dumps(build(**vars(cli.parse_args()))))
