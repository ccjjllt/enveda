"""45s ccjjllt CPU Kernel: Test casmi26-mist-msg-v1 on top of 00_bedrock (vtchk_exp355) & v90_benchmark postpipe across 5 panels (N=471)."""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

PBR_PATH = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/scorer_v90/post_pipeline_bayes_rescue.py")
MIST_JSON = Path("/Users/zhaohuaxiang/ccjjllt/enveda/rounds/075-frontier/phase6_breakthrough/outputs/a2_mist_5panel.json")
CPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

RUNNER = r'''"""Joint CPU Evaluation: MIST-MSG-v1 on top of 00_bedrock (vtchk_exp355) & v90_benchmark postpipe."""
import base64
import collections
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as _pc
import pyarrow.parquet as pq

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
TMP = Path("/tmp/joint_mist")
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


def find_file(mount_substr: str, filename: str) -> Path:
    mdir = find_dir(mount_substr)
    hits = sorted(mdir.rglob(filename), key=lambda p: len(p.parts))
    assert hits, f"File {filename} not found in {mdir}"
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
assert rdBase.rdkitVersion == "2026.03.3"

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(256)


@lru_cache(maxsize=250000)
def official_digest(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14]
    heavy = {}
    for a in can.GetAtoms():
        sym = a.GetSymbol()
        if sym != "H":
            heavy[sym] = heavy.get(sym, 0) + 1
    payload = json.dumps([ik14, sorted(heavy.items())], separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=50000)
def scaffold_key(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    try:
        sc = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol))
        return Chem.MolToSmiles(sc) or Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return Chem.MolToInchiKey(mol)[:14]


def peak_signature(precursor, mzs, intensities):
    m = np.asarray(mzs, dtype="<f8")
    it = np.asarray(intensities, dtype="<f8")
    if not math.isfinite(float(precursor)) or float(precursor) <= 0 or m.ndim != 1 or m.shape != it.shape or len(m) < 3:
        return None
    h = hashlib.sha256(np.asarray(float(precursor), dtype="<f8").tobytes())
    h.update(m.tobytes())
    h.update(it.tobytes())
    return h.hexdigest()


def read_csv_rankings(path: Path) -> dict[str, list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [x for x in s.split(";") if x][:25] for m, s in zip(df.molecule_id, df.smiles)}


def query_parquet_from_ice_in(ice_in_path: Path) -> pd.DataFrame:
    items = json.loads(ice_in_path.read_bytes())
    rows = []
    for item in items:
        mid = str(item["mid"])
        for scan in item["spectra"]:
            rows.append(dict(molecule_id=mid, ms2_mzs=list(scan["mz"]), ms2_normalized_intensities=list(scan["it"]), precursor_mz=float(scan["prec"])))
    return pd.DataFrame(rows)


PANEL_SPECS = {
    "e180121": "e180121-v80-source-held",
    "e18096": "e18096-v80-source-held",
    "pluskal64": "pluskal-v80-source-held",
    "riken80": "riken-pc-guard-v80-archive",
    "mb110": "0511-mb110-native-top5",
}
PANEL_ORDER = ("e180121", "e18096", "pluskal64", "riken80", "mb110")

seal_path = find_file("5panel-postpipe-blind", "five_panel_blind_seal.json")
seal = json.loads(seal_path.read_bytes())
with gzip.open(seal_path.with_name(seal["features_file"]), "rb") as f:
    blind_panels = json.loads(f.read().decode("utf-8"))["panels"]

comp_dir = find_dir("enveda-CASMI26-molecule-id-mass-spectra")
train_pq = comp_dir / "train.parquet"
compact_e180 = find_file("casmi26-e180-not-in-train", "e180_not_in_train.parquet")

panel_queries, panel_stock = {}, {}
for pname in PANEL_ORDER:
    pdir = find_dir(PANEL_SPECS[pname])
    panel_stock[pname] = read_csv_rankings(pdir / "koushik_stock.csv")
    if (pdir / "effective_query_spectra.parquet").is_file():
        qdf = pd.read_parquet(pdir / "effective_query_spectra.parquet")
    else:
        qdf = query_parquet_from_ice_in(pdir / "ice_work/ice_in.json")
    qdf["molecule_id"] = qdf["molecule_id"].astype(str)
    panel_queries[pname] = qdf


def bind_e180_truth(pname: str):
    qdf = panel_queries[pname]
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins
        wanted.update(pins)
    cdf = pd.read_parquet(compact_e180, columns=["adduct", "mode", "precursor_mz", "mzs", "intensities", "smiles"])
    matches = {}
    for r in cdf.itertuples():
        if r.adduct != "[M+H]+" or r.mode != "positive":
            continue
        p = peak_signature(r.precursor_mz, r.mzs, r.intensities)
        if p in wanted:
            dg = official_digest(r.smiles)
            if dg:
                matches.setdefault(p, {})[dg] = str(r.smiles)
    truth = {}
    for mid, pins in obs.items():
        common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
        assert len(common) == 1
        dg = next(iter(common))
        truth[mid] = (dg, f"{pname}:{scaffold_key(matches[pins[0]][dg])}")
    return truth


def bind_pluskal_truth():
    rows = json.loads(find_file("native-head-training-roster-labels", "native_head_training_labels.json").read_bytes())
    return {str(r["molecule_id"]): (official_digest(r["truth_smiles"]), f"pluskal64:{scaffold_key(r['truth_smiles'])}") for r in rows if r.get("source") == "pluskal_ms2"}


def bind_riken_truth():
    qdf = panel_queries["riken80"]
    obs, wanted = {}, set()
    for mid, g in qdf.groupby("molecule_id", sort=False):
        pins = [peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()]
        obs[mid] = pins
        wanted.update(pins)
    score_csv = pd.read_csv(find_file("riken-pc-guard-blind-score", "pc_guard_blind_score_rows.csv"))
    stock_rank_map = {str(r.molecule_id): int(r.stock) for r in score_csv.itertuples()}
    matches = {}
    pf = pq.ParquetFile(train_pq)
    for b in pf.iter_batches(batch_size=65536, columns=["ingest_lib", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "normalized_smiles"]):
        mask = _pc.equal(b.column("ingest_lib"), "riken")
        if not _pc.any(mask).as_py():
            continue
        bf = b.filter(mask)
        for prec, mz, it, smi in zip(
            bf.column("precursor_mz").to_pylist(),
            bf.column("ms2_mzs").to_pylist(),
            bf.column("ms2_normalized_intensities").to_pylist(),
            bf.column("normalized_smiles").to_pylist(),
        ):
            p = peak_signature(prec, mz, it)
            if p in wanted:
                dg = official_digest(smi)
                if dg:
                    matches.setdefault(p, {})[dg] = str(smi)
    truth = {}
    for mid, pins in obs.items():
        st_rank = stock_rank_map[mid]
        sets = [set(matches.get(p, {}).keys()) for p in pins if p in matches]
        dig = next(iter(set.intersection(*sets))) if sets and len(set.intersection(*sets)) == 1 else None
        if dig is not None:
            smi = matches[[p for p in pins if dig in matches.get(p, {})][0]][dig]
            truth[mid] = (dig, f"riken80:{scaffold_key(smi)}")
        elif st_rank > 0:
            smi = panel_stock["riken80"][mid][st_rank - 1]
            truth[mid] = (official_digest(smi), f"riken80:{scaffold_key(smi)}")
        else:
            truth[mid] = (f"UNMATCHED:{mid}", f"riken80:UNM_{mid}")
    return truth


def bind_mb110_truth():
    df = pd.read_parquet(find_file("external-massbank-202611", "labels.parquet"), columns=["molecule_id", "truth_smiles"])
    return {str(r.molecule_id): (official_digest(r.truth_smiles), f"mb110:{scaffold_key(r.truth_smiles)}") for r in df.itertuples(index=False)}


truths = {
    "e180121": bind_e180_truth("e180121"),
    "e18096": bind_e180_truth("e18096"),
    "pluskal64": bind_pluskal_truth(),
    "riken80": bind_riken_truth(),
    "mb110": bind_mb110_truth(),
}
log("Bound all 471 truth digests")

# Unpack embedded MIST scores & post_pipeline_bayes_rescue module
mist_scores = json.loads(zlib.decompress(base64.b64decode(EMBEDDED_MIST_B64)).decode("utf-8"))
(TMP / "post_pipeline_bayes_rescue.py").write_bytes(zlib.decompress(base64.b64decode(EMBEDDED_PBR_B64)))
sys.path.insert(0, str(TMP))
import post_pipeline_bayes_rescue as pbr

# Build digest-keyed MIST score maps per (panel, mid) using stock digests
mist_by_dig = {p: {} for p in PANEL_ORDER}
for pname in PANEL_ORDER:
    for mid, rec in mist_scores[pname].items():
        smis = panel_stock[pname][mid][:25]
        dmap_r, dmap_w, fmap = {}, {}, {}
        for i, s in enumerate(smis):
            dg = official_digest(s)
            if dg:
                if rec["scores_real"][i] is not None and dg not in dmap_r:
                    dmap_r[dg] = rec["scores_real"][i]
                if rec["scores_wrong"][i] is not None and dg not in dmap_w:
                    dmap_w[dg] = rec["scores_wrong"][i]
                if rec["forms"][i] is not None and dg not in fmap:
                    fmap[dg] = rec["forms"][i]
        mist_by_dig[pname][mid] = {"real": dmap_r, "wrong": dmap_w, "form": fmap}


def eval_slates(slates_by_key: dict[tuple[str, str], list[str]], base_by_key: dict[tuple[str, str], list[str]], seed=42):
    rows = {}
    for (p, m), sl in slates_by_key.items():
        t_dig, scaf = truths[p][m]
        mrr = (1.0 / (sl[:25].index(t_dig) + 1)) if t_dig in sl[:25] else 0.0
        rows[(p, m)] = (mrr, int(mrr == 1.0), int(mrr >= 0.2), int(mrr > 0.0), scaf)
    base_rows = {}
    for (p, m), sl in base_by_key.items():
        t_dig, scaf = truths[p][m]
        mrr = (1.0 / (sl[:25].index(t_dig) + 1)) if t_dig in sl[:25] else 0.0
        base_rows[(p, m)] = (mrr, int(mrr == 1.0), int(mrr >= 0.2), int(mrr > 0.0), scaf)

    keys = sorted(rows)
    def agg(sub):
        n = len(sub)
        return {
            "n": n,
            "mrr25": round(float(np.mean([rows[k][0] for k in sub])), 6),
            "base_mrr25": round(float(np.mean([base_rows[k][0] for k in sub])), 6),
            "delta": round(float(np.mean([rows[k][0] - base_rows[k][0] for k in sub])), 6),
            "top1": int(sum(rows[k][1] for k in sub)),
            "top5": int(sum(rows[k][2] for k in sub)),
            "top25": int(sum(rows[k][3] for k in sub)),
        }
    out = {"all_471": agg(keys)}
    for p in PANEL_ORDER:
        out[p] = agg([k for k in keys if k[0] == p])
    # Exact scaffold bootstrap (FIXED axis=1 denominator!)
    by_sc = collections.defaultdict(list)
    for k in keys:
        by_sc[rows[k][4]].append(rows[k][0] - base_rows[k][0])
    sc_keys = sorted(by_sc)
    sums = np.array([sum(by_sc[k]) for k in sc_keys], dtype=np.float64)
    cnts = np.array([len(by_sc[k]) for k in sc_keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sc_keys), size=(4000, len(sc_keys)))
    draws = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    out["all_471"]["ci95_scaffold"] = [round(float(np.quantile(draws, 0.025)), 6), round(float(np.quantile(draws, 0.975)), 6)]
    out["all_471"]["unique_scaffolds"] = len(sc_keys)
    return out


# Build exact baseline slates: stock, 00_bedrock (vtchk_exp355), and v90_bench Top-25 postpipe (07j / 07i style)
slates_stock = {(p, m): blind_panels[p][m]["slates"]["stock"][:25] for p in PANEL_ORDER for m in blind_panels[p]}
slates_bedrock = {(p, m): blind_panels[p][m]["slates"]["vtchk_exp355"][:25] for p in PANEL_ORDER for m in blind_panels[p]}

# Compute exact 07j-style & 07i-style v90_benchmark Top-25 postpipe slates (with protect_k=1 / protect_k=0)
def make_v90_top25_slates(protect_k: int, lam: float = 1.0, rho: float = 0.45):
    arm = pbr.ArmConfig(
        name=f"v90_pk{protect_k}", family="xfm", tau_lib=0.80, protect_rank1=(protect_k >= 1),
        protect_top5=(protect_k >= 5), bound="tanh2", use_outsiders=False,
    )
    out = {}
    for p in PANEL_ORDER:
        for m, c in blind_panels[p].items():
            new_sl, _ = pbr.rerank_case(c, arm, rho, lam, score_key="v90", slate_key="vtchk_exp355", outsider_key="outsiders_e1", rr_key="e1_r")
            out[(p, m)] = new_sl[:25]
    return out


slates_v90_pk1 = make_v90_top25_slates(protect_k=1, lam=0.85, rho=0.45)
slates_v90_pk0 = make_v90_top25_slates(protect_k=0, lam=1.20, rho=0.45)


def rerank_with_mist(base_slates: dict, use_wrong: bool, alpha: float, protect_k: int = 1, lib_guard: float = 0.80):
    key = "wrong" if use_wrong else "real"
    out = {}
    for (p, m), sl in base_slates.items():
        c = blind_panels[p][m]
        libmax = float(c["meta"].get("library_max") or 0.0)
        if libmax >= lib_guard or bool(c["meta"].get("apex_hit")):
            out[(p, m)] = list(sl)
            continue
        md = mist_by_dig[p][m]
        sc_map = md[key]
        # Formula from blind cands or fallback to RDKit mist form
        def get_fm(dg):
            f = str((c["cands"].get(dg) or {}).get("fm") or "")
            return f or (md["form"].get(dg) or f"_UNK_{dg}")
        fms = [get_fm(d) for d in sl]
        first_idx = {}
        for i, f in enumerate(fms):
            if f not in first_idx:
                first_idx[f] = i
        by_f = collections.defaultdict(list)
        for i, d in enumerate(sl):
            if d in sc_map:
                by_f[fms[i]].append(i)
        z_map = {}
        for f, idxs in by_f.items():
            vals = np.array([sc_map[sl[i]] for i in idxs], dtype=np.float64)
            if len(vals) >= 2 and np.std(vals) > 1e-8:
                zs = (vals - np.mean(vals)) / np.std(vals)
                for i, z in zip(idxs, zs):
                    z_map[i] = float(z)
        f_rank = {}
        cnt = collections.Counter()
        for i, f in enumerate(fms):
            f_rank[i] = cnt[f]
            cnt[f] += 1
        perm = sorted(
            range(len(sl)),
            key=lambda i: (
                0 if i < protect_k else 1,
                first_idx[fms[i]],
                -(-math.log(f_rank[i] + 1.0) + alpha * z_map.get(i, 0.0)),
                i,
            ),
        )
        out[(p, m)] = [sl[i] for i in perm]
    return out


# 1) Fix exact scaffold CIs for stock + a2_mist_5panel arms vs stock
mist_vs_stock_fixed = {}
for alpha in (0.25, 0.50, 1.0):
    mist_vs_stock_fixed[f"within_blend_a{alpha}_real"] = eval_slates(rerank_with_mist(slates_stock, False, alpha, protect_k=1, lib_guard=1.01), slates_stock)
    mist_vs_stock_fixed[f"within_blend_a{alpha}_wrong"] = eval_slates(rerank_with_mist(slates_stock, True, alpha, protect_k=1, lib_guard=1.01), slates_stock)

# 2) MIST on top of 00_bedrock (vtchk_exp355) & v90_pk1 & v90_pk0 + LOPO CV
baselines = {
    "stock": eval_slates(slates_stock, slates_stock)["all_471"],
    "bedrock_vtchk_exp355": eval_slates(slates_bedrock, slates_stock)["all_471"],
    "v90_pk1_vs_bedrock": eval_slates(slates_v90_pk1, slates_bedrock),
    "v90_pk0_vs_bedrock": eval_slates(slates_v90_pk0, slates_bedrock),
}

joint_results = {}
for bname, bslates in (("bedrock", slates_bedrock), ("v90_pk1", slates_v90_pk1), ("v90_pk0", slates_v90_pk0)):
    cfgs = {}
    for pk in (0, 1):
        for alpha in (0.05, 0.10, 0.20, 0.35, 0.50, 1.0):
            cfgs[(pk, alpha)] = rerank_with_mist(bslates, False, alpha, protect_k=pk, lib_guard=0.80)
    # LOPO CV across 5 panels
    lopo_real, lopo_wrong, lopo_chosen = {}, {}, {}
    scores_by_cfg = {cfg: eval_slates(sl, bslates) for cfg, sl in cfgs.items()}
    for p_hold in PANEL_ORDER:
        best_cfg = max(cfgs, key=lambda c: float(np.mean([scores_by_cfg[c][p]["mrr25"] * scores_by_cfg[c][p]["n"] for p in PANEL_ORDER if p != p_hold])))
        lopo_chosen[p_hold] = list(best_cfg)
        pk, alpha = best_cfg
        for (p, m), sl in cfgs[best_cfg].items():
            if p == p_hold:
                lopo_real[(p, m)] = sl
        w_sl = rerank_with_mist(bslates, True, alpha, protect_k=pk, lib_guard=0.80)
        for (p, m), sl in w_sl.items():
            if p == p_hold:
                lopo_wrong[(p, m)] = sl

    joint_results[bname] = {
        "lopo_chosen": lopo_chosen,
        "lopo_real_vs_base": eval_slates(lopo_real, bslates),
        "lopo_wrong_vs_base": eval_slates(lopo_wrong, bslates),
        "fixed_a0.10_pk1_real": eval_slates(cfgs[(1, 0.10)], bslates)["all_471"],
        "fixed_a0.10_pk1_wrong": eval_slates(rerank_with_mist(bslates, True, 0.10, protect_k=1, lib_guard=0.80), bslates)["all_471"],
        "fixed_a0.20_pk1_real": eval_slates(cfgs[(1, 0.20)], bslates)["all_471"],
        "fixed_a0.20_pk1_wrong": eval_slates(rerank_with_mist(bslates, True, 0.20, protect_k=1, lib_guard=0.80), bslates)["all_471"],
    }
    log(f"Joint MIST on {bname}: LOPO_real={joint_results[bname]['lopo_real_vs_base']['all_471']} | LOPO_wrong={joint_results[bname]['lopo_wrong_vs_base']['all_471']}")

report = {
    "status": "COMPLETE_JOINT_MIST_POSTPIPE",
    "baselines": baselines,
    "mist_vs_stock_fixed_ci": mist_vs_stock_fixed,
    "joint_mist_on_baselines": joint_results,
    "elapsed_s": round(time.time() - T0, 2),
}
(OUT / "joint_mist_postpipe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
log("DONE joint_mist_postpipe")
'''


def build(out_dir: Path, owner: str = "ccjjllt", slug: str = "enveda-075-phase6-joint-mist-postpipe") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mist_doc = json.loads(MIST_JSON.read_text())["per_query_scores"]
    mist_b64 = base64.b64encode(zlib.compress(json.dumps(mist_doc, separators=(",", ":")).encode("utf-8"), level=9)).decode("ascii")
    pbr_b64 = base64.b64encode(zlib.compress(PBR_PATH.read_bytes(), level=9)).decode("ascii")
    entry = f"EMBEDDED_MIST_B64 = {mist_b64!r}\nEMBEDDED_PBR_B64 = {pbr_b64!r}\n\n" + RUNNER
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
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel/1",
            "aryanawasthiteykik/casmi26-e180-not-in-train/2",
        ],
        "kernel_sources": [
            "ccjjllt/enveda-075-5panel-postpipe-blind/1",
            "zhuating/enveda-075-e180121-v80-source-held/1",
            "ccjjllt/enveda-075-e18096-v80-source-held/1",
            "qingyu1232/enveda-075-pluskal-v80-source-held/1",
            "jiyujia/enveda-075-riken-pc-guard-v80-archive/1",
            "ccjjllt/enveda-075-0511-mb110-native-top5/1",
            "jiyujia/enveda-075-native-head-training-roster-labels/1",
            "jiyujia/enveda-075-riken-pc-guard-blind-score/1",
            "jiyujia/enveda-075b-external-massbank-202611/1",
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
