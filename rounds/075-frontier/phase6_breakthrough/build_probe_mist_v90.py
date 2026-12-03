"""Tiny <2 min CPU probe on qingyu1232: inspect full MistAdapter API + benchmark MistNet & ScorerV90 CPU speed on 5 MB110 queries."""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

V91_DIR = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/scorer_v91")
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""Probe MistAdapter full source/API & benchmark MistNet + ScorerV90 CPU latency."""
import base64
import inspect
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/probe_mist")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def find_dir(substr: str) -> Path:
    hits = []
    for root, dirs, _ in os.walk(INPUT):
        depth = len(Path(root).relative_to(INPUT).parts)
        for d in dirs:
            if substr.lower() in d.lower():
                hits.append(Path(root) / d)
        if depth >= 2:
            dirs[:] = []
    hits = sorted(set(hits), key=lambda p: len(p.parts))
    assert hits, f"Mount dir not found: {substr}"
    return hits[0]


try:
    from rdkit import rdBase
    need_install = rdBase.rdkitVersion != "2026.03.3"
except ImportError:
    need_install = True
if need_install:
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wdir = find_dir("rdkit-2026-3-3-wheel")
    wheels = sorted(wdir.rglob(f"rdkit-2026.3.3-{tag}-*.whl")) or sorted(wdir.rglob("rdkit-*.whl"))
    assert wheels
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(wheels[0])], check=True)
    from rdkit import rdBase
log("RDKit:", rdBase.rdkitVersion, "torch:", torch.__version__, "threads:", torch.get_num_threads())

# 1. Inspect casmi26-mist-msg-v1 full scorer files
mist_dir = find_dir("casmi26-mist-msg-v1")
scorer_texts = {}
for fn in ("scorer/mist_adapter.py", "scorer/mist_runner.py", "scorer/mist_smoke.py", "scorer/STATIC_REVIEW.md", "scorer/pinned_source_hashes.json"):
    fp = mist_dir / fn
    if fp.is_file():
        scorer_texts[fn] = fp.read_text(errors="replace")

# 2. Inspect v90_benchmark layout & test ScorerV90 CPU speed on 5 MB110 queries
v90_dir = find_dir("scorer-v90-benchmark")
v90_files = sorted(str(p.relative_to(v90_dir)) for p in v90_dir.rglob("*") if p.is_file())
bundle_dir = (v90_dir / "v90_benchmark") if (v90_dir / "v90_benchmark").is_dir() else v90_dir

MOD_DIR = TMP / "v90_mods"
MOD_DIR.mkdir(parents=True, exist_ok=True)
for fn, zb in EMBEDDED_MODS.items():
    (MOD_DIR / fn).write_bytes(zlib.decompress(base64.b64decode(zb)))
sys.path.insert(0, str(MOD_DIR))
from inference_v90 import ScorerV90

mb_dir = find_dir("0511-mb110-native-top5")
qdf = pd.read_parquet(mb_dir / "effective_query_spectra.parquet")
qdf["molecule_id"] = qdf["molecule_id"].astype(str)
stock_df = pd.read_csv(mb_dir / "koushik_stock.csv", dtype=str, keep_default_na=False)
stock_map = {str(m): [x for x in s.split(";") if x][:25] for m, s in zip(stock_df.molecule_id, stock_df.smiles)}
e004 = json.loads((mb_dir / "e004_candidate_inputs.json").read_bytes())

ckpt_name = "best_validation_model.pt" if (bundle_dir / "best_validation_model.pt").is_file() else "final_model.pt"
t_load = time.time()
scorer = ScorerV90(bundle_dir, checkpoint=ckpt_name, device="cpu")
v90_load_s = time.time() - t_load

mids5 = sorted(stock_map)[:5]
v90_bench = []
for mid in mids5:
    g = qdf[qdf["molecule_id"] == mid]
    specs = [
        dict(
            precursor_mz=float(r.precursor_mz),
            adduct=str(r.adduct),
            instrument_type=str(getattr(r, "instrument_type", "")),
            collision_energy=str(getattr(r, "collision_energy", "")),
            ms2_mzs=list(r.ms2_mzs),
            ms2_normalized_intensities=list(r.ms2_normalized_intensities),
        )
        for r in g.itertuples(index=False)
    ]
    cands25 = stock_map[mid][:25]
    ts = time.time()
    sc25 = scorer.score_candidates(specs, cands25)
    dt25 = time.time() - ts
    cands100 = list(dict.fromkeys(cands25 + (e004.get("base_tail", {}).get(mid) or []) + ((e004.get("engine2", {}).get(mid) or {}).get("smiles") or [])))[:100]
    ts2 = time.time()
    sc100 = scorer.score_candidates(specs, cands100)
    dt100 = time.time() - ts2
    v90_bench.append({"mid": mid, "n_scans": len(specs), "n25": len(cands25), "s25": round(dt25, 3), "n100": len(cands100), "s100": round(dt100, 3), "sc25_min_max": [round(float(np.min(sc25)), 4), round(float(np.max(sc25)), 4)]})
log("v90 CPU bench:", v90_bench)

# 3. Test MistAdapter on CPU
sys.path.insert(0, str(mist_dir / "scorer"))
mist_probe = {}
try:
    import mist_adapter as ma
    t_ml = time.time()
    adapter = ma.MistAdapter(mist_dir, TMP / "mist_subforms", device="cpu")
    mist_load_s = time.time() - t_ml
    mist_probe["init_ok"] = True
    mist_probe["load_s"] = round(mist_load_s, 3)
    mist_probe["methods"] = [m for m in dir(adapter) if not m.startswith("_")]
    # Try scoring 1 query using MistAdapter methods (inspect signatures)
    mist_probe["sigs"] = {m: str(inspect.signature(getattr(adapter, m))) for m in mist_probe["methods"] if callable(getattr(adapter, m))}
except Exception as e:
    mist_probe["init_ok"] = False
    mist_probe["error"] = repr(e)
log("MIST probe:", {k: v for k, v in mist_probe.items() if k != "sigs"}, mist_probe.get("sigs"))

out = {
    "status": "COMPLETE_PROBE_MIST_V90",
    "v90_files": v90_files[:30],
    "v90_load_s": round(v90_load_s, 3),
    "v90_bench": v90_bench,
    "mist_probe": mist_probe,
    "mist_scorer_texts": scorer_texts,
    "elapsed_s": round(time.time() - T0, 2),
}
(OUT / "probe_mist_v90.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
log("DONE probe_mist_v90")
'''


def build(out_dir: Path, owner: str = "qingyu1232", slug: str = "enveda-075-phase6-probe-mist") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mods = {}
    for fn in ("features_v90.py", "model_v90.py", "inference_v90.py"):
        raw = (V91_DIR / fn).read_bytes()
        compile(raw, fn, "exec")
        mods[fn] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    entry = f"EMBEDDED_MODS = {mods!r}\n\n" + RUNNER
    compile(entry, slug, "exec")
    (out_dir / "run.py").write_text(entry)
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": [],
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel/1",
            "ahmedberatozer/casmi26-mist-msg-v1/2",
        ],
        "kernel_sources": [
            "qingyu1232/enveda-075-scorer-v90-benchmark/1",
            "ccjjllt/enveda-075-0511-mb110-native-top5/1",
        ],
        "docker_image": CPU_IMAGE,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {"id": meta["id"], "run_bytes": len(entry), "out_dir": str(out_dir)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.out), indent=2))
