"""Build and package Wave-189 Phase 3C Offline Proof-of-Concept on Kaggle T4 GPU:
Run Cosmorin pc_runner (CORE + V17_PATCH, exact FPNet A+B+Fold0 + PubChem priors) on all 391
eval molecules (838 spectra) with widened depth (top-150 non-pool sc union top-75 non-pool raw_fz),
then score the widened candidate union across ALL 3 orthogonal model families:
  1. IsoRankXNet (iso_c2_set on c2_top25, iso_bi on all union, iso_union_set on c2+top35 shortlist)
  2. SpecGraphX-AllAdduct (sgx_total on all union with real peaks & real CE)
  3. Dual FIORA 70/30 ZS+FT3 (fiora_zs, fiora_ft, fiora_7030 on c2+top35 shortlist for [M+H]+/[M-H]-)

Outputs under /kaggle/working/:
  - w189_recall_audit.json
  - w189_eval391_wide_scores.parquet
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
from hashlib import sha256
from pathlib import Path

SLUG = "enveda-075-w189-eval391-pcwide150"
GPU_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"

CORE_V17_RUNNER = r'''"""Subprocess runner executing exact Cosmorin CORE + V17_PATCH with widened collection."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PC_N1 = 5000
PPM = 10.0
K_SC_NONPOOL = 150
K_SC_MAX_ALL = 175
K_SC_HARD_CAP = 260
K_RAWFZ_NONPOOL = 75
K_RAWFZ_MAX_ALL = 100
K_RAWFZ_HARD_CAP = 160

_POP_DIR = os.environ.get("CASMI_POP_DIR")
_POP_LAM = float(os.environ.get("CASMI_POP_LAM", "0.15"))
_POP_UNION = int(os.environ.get("CASMI_POP_UNION", "200"))
_SRC_BONUS = float(os.environ.get("CASMI_SRC_BONUS", "0.5"))
_SRC_BITS = int(os.environ.get("CASMI_SRC_BITS", "1"))
_NP_BONUS = float(os.environ.get("CASMI_NP_BONUS", "1.0"))
_LOTUS_W = float(os.environ.get("CASMI_LOTUS_W", "0.5"))
_SYN_W = 0.5

_W = {}


def molecule_logits(bank, spectra):
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra

    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
        ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
        items_s.append(dict(
            mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
            ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
            n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
        ))
    items_m = []
    for md in (1, -1):
        grp = [s for s in spectra if s["mode"] == md]
        if not grp:
            continue
        mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
        prec = float(np.median([s["prec"] for s in grp]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
        adducts = [s["adduct"] for s in grp]
        ad = max(adducts, key=adducts.count)
        items_m.append(dict(
            mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
            n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md),
        ))
    if not items_s:
        return None
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return (1.5 * 0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)


def init_worker(pc_dir, bits_path, pool_meta_path, code_dir=None):
    if code_dir and code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from casmi import chem
    _W["chem"] = chem
    _W["mass"] = np.load(os.path.join(pc_dir, "pc_mass.npy"), mmap_mode="r")
    _W["off"] = np.load(os.path.join(pc_dir, "pc_off.npy"), mmap_mode="r")
    _W["buf"] = np.load(os.path.join(pc_dir, "pc_smiles.npy"), mmap_mode="r")
    bits = np.load(bits_path)
    _W["bits"] = bits
    _W["sel_e"] = np.where(bits < 4096)[0]
    _W["raw_e"] = bits[_W["sel_e"]]
    _W["pool_keys"] = set(pd.read_parquet(pool_meta_path, columns=["key"]).key.values.tolist())
    r = chem._rdkit()
    _W["ecfp4"] = r["gen"].GetMorganGenerator(radius=2, fpSize=4096)
    _W["Chem"] = r["Chem"]
    from rdkit.Chem import rdMolDescriptors
    _W["rdmd"] = rdMolDescriptors

    assert _POP_DIR, "CASMI_POP_DIR required"
    _n = len(_W["mass"])
    _W["syn"] = np.load(os.path.join(_POP_DIR, "pc_lsynonyms.npy"), mmap_mode="r")
    assert _W["syn"].shape == (_n,)
    _W["ls"] = np.load(os.path.join(_POP_DIR, "pc_lsid.npy"), mmap_mode="r")
    _W["lp"] = np.load(os.path.join(_POP_DIR, "pc_lpmid.npy"), mmap_mode="r")
    if _SRC_BONUS > 0 and _SRC_BITS:
        _W["sm"] = np.load(os.path.join(_POP_DIR, "pc_src_mask.npy"), mmap_mode="r")
    if _NP_BONUS > 0:
        _W["np"] = np.load(os.path.join(_POP_DIR, "pc_np.npy"), mmap_mode="r")
    if _LOTUS_W > 0:
        sys.path.insert(0, _POP_DIR)
        from aligned_public_priors import load_lotus_refs, lotus_log_prior
        _W["lotus"] = load_lotus_refs(_POP_DIR, tier_rows=_n)
        _W["lotus_log"] = lotus_log_prior

    base = dict(name="tier", mass=_W["mass"], off=_W["off"], buf=_W["buf"])
    for key in ("ls", "lp", "sm", "np", "lotus", "syn"):
        if key in _W:
            assert _W[key].shape == (len(base["mass"]),), (key, "tier alignment")
            base[key] = _W[key]
    _W["pc_stores"] = [base]
    for prefix in ("delta_pc", "growth_pc"):
        mass_path = os.path.join(_POP_DIR, prefix + "_mass.npy")
        if not os.path.isfile(mass_path):
            continue
        store = dict(name=prefix)
        for key, suffix in [
            ("mass", "mass"), ("off", "off"), ("buf", "smiles"), ("ls", "lsid"), ("lp", "lpmid"),
            ("sm", "src_mask"), ("np", "np"), ("lotus", "lotus_refs"), ("syn", "lsynonyms"),
            ("src_observed", "src_observed"),
        ]:
            path = os.path.join(_POP_DIR, prefix + "_" + suffix + ".npy")
            assert os.path.isfile(path), path
            store[key] = np.load(path, mmap_mode="r")
        _W["pc_stores"].append(store)


def _window_bundle(target: float):
    tol = target * PPM * 1e-6
    smis = []
    parts = {key: [] for key in ("ls", "lp", "sm", "np", "lotus", "syn", "src_observed")}
    counts = {}
    for store in _W["pc_stores"]:
        a = int(np.searchsorted(store["mass"], target - tol, "left"))
        b = int(np.searchsorted(store["mass"], target + tol, "right"))
        counts[store["name"]] = b - a
        if b <= a:
            continue
        off = np.asarray(store["off"][a:b + 1], np.int64)
        raw = bytes(store["buf"][off[0]:off[-1]])
        first = int(off[0])
        smis.extend(raw[int(off[i]) - first:int(off[i + 1]) - first].decode("ascii") for i in range(b - a))
        for key in parts:
            if key in store:
                vals = np.asarray(store[key][a:b])
            else:
                vals = np.full(b - a, 1 if key == "src_observed" else 0, np.float32)
            parts[key].append(vals)
    priors = {key: np.concatenate(vals) if vals else np.zeros(0, np.float32) for key, vals in parts.items()}
    return smis, priors, counts


def probe_one_wide(task):
    mid, target, z, truth_key14, truth_formula = task
    t0 = time.time()
    chem = _W["chem"]
    Chem = _W["Chem"]
    rdmd = _W["rdmd"]
    gen = _W["ecfp4"]
    smis, wp, wcounts = _window_bundle(float(target))
    n = len(smis)
    diag = dict(
        molecule_id=mid, n_window=n, n_pass1=0, n_pass2=0, n_keyed=0,
        truth_in_top1=False, truth_sc_rank_all=None, truth_sc_rank_nonpool=None,
        truth_fz_rank_all=None, truth_fz_rank_nonpool=None,
        truth_top1_sc_pos=None, truth_top1_fz_pos=None,
        window_counts=wcounts, secs=0.0,
    )
    if n == 0:
        diag["secs"] = time.time() - t0
        return mid, [], [], diag

    raw_e = _W["raw_e"]
    z_e = z[_W["sel_e"]].astype(np.float32)
    E = np.zeros((n, len(raw_e)), np.float32)
    ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]
        ok[i] = True
    sc1 = E @ z_e
    sc1[~ok] = -np.inf
    n1 = min(PC_N1, int(ok.sum()))
    diag["n_pass1"] = n1
    if n1 == 0:
        diag["secs"] = time.time() - t0
        return mid, [], [], diag

    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    pop = np.asarray(wp["ls"], np.float32) + np.asarray(wp["lp"], np.float32)
    if "sm" in _W:
        pop = pop + _SRC_BONUS * ((np.asarray(wp["sm"]) & _SRC_BITS) != 0).astype(np.float32)
    if "np" in _W:
        pop = pop + _NP_BONUS * (np.asarray(wp["np"]) != 0).astype(np.float32)
    if "lotus" in _W:
        pop = pop + _LOTUS_W * _W["lotus_log"](wp["lotus"])
    if "syn" in _W:
        pop = pop + _SYN_W * np.asarray(wp["syn"], np.float32)
    if _POP_UNION > 0:
        pp = np.where(ok, pop, -np.inf)
        ku = min(_POP_UNION, int(ok.sum()))
        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])

    bits = _W["bits"]
    fz, idx = [], []
    for i in top1:
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fz.append(float(fp[bits].astype(np.float32) @ z))
        idx.append(int(i))
    diag["n_pass2"] = len(idx)
    if not idx:
        diag["secs"] = time.time() - t0
        return mid, [], [], diag

    fz = np.asarray(fz, np.float64)
    idx = np.asarray(idx, np.int64)
    pop_idx = np.asarray(pop[idx], np.float64)
    zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    sc = zf + _POP_LAM * pop_idx

    keyc = {}
    def get_key(j: int):
        if j not in keyc:
            keyc[j] = chem.score_key(smis[idx[j]])
            diag["n_keyed"] += 1
        return keyc[j]

    # 1. Exact Cosmorin sc ordering (collecting widened top-150 non-pool / top-175 all)
    order_sc = np.argsort(-sc, kind="stable")
    seen_sc = set()
    by_key = {}
    sc_orig_nonpool_25 = []
    rk_all = 0
    rk_np = 0
    for j in order_sc:
        k = get_key(int(j))
        if k is None or k in seen_sc:
            continue
        seen_sc.add(k)
        rk_all += 1
        in_pool = k in _W["pool_keys"]
        if not in_pool:
            rk_np += 1
            if len(sc_orig_nonpool_25) < 25:
                sc_orig_nonpool_25.append(k)
        by_key[k] = {
            "smiles": smis[idx[j]],
            "canon_key14": k,
            "in_pool": bool(in_pool),
            "raw_fz": float(fz[j]),
            "zf": float(zf[j]),
            "pop": float(pop_idx[j]),
            "S": float(sc[j]),
            "pc_sc_rank": rk_all,
            "pc_nonpool_sc_rank": (None if in_pool else rk_np),
            "pc_rawfz_rank": None,
            "pc_nonpool_rawfz_rank": None,
        }
        if (rk_np >= K_SC_NONPOOL and rk_all >= K_SC_MAX_ALL) or rk_all >= K_SC_HARD_CAP:
            break

    # 2. Pure raw_fz ordering (collecting top-75 non-pool without popularity prior bias)
    order_fz = np.argsort(-fz, kind="stable")
    seen_fz = set()
    rk_fz_all = 0
    rk_fz_np = 0
    for j in order_fz:
        k = get_key(int(j))
        if k is None or k in seen_fz:
            continue
        seen_fz.add(k)
        rk_fz_all += 1
        in_pool = k in _W["pool_keys"]
        if not in_pool:
            rk_fz_np += 1
        if k in by_key:
            by_key[k]["pc_rawfz_rank"] = rk_fz_all
            by_key[k]["pc_nonpool_rawfz_rank"] = (None if in_pool else rk_fz_np)
        else:
            by_key[k] = {
                "smiles": smis[idx[j]],
                "canon_key14": k,
                "in_pool": bool(in_pool),
                "raw_fz": float(fz[j]),
                "zf": float(zf[j]),
                "pop": float(pop_idx[j]),
                "S": float(sc[j]),
                "pc_sc_rank": None,
                "pc_nonpool_sc_rank": None,
                "pc_rawfz_rank": rk_fz_all,
                "pc_nonpool_rawfz_rank": (None if in_pool else rk_fz_np),
            }
        if (rk_fz_np >= K_RAWFZ_NONPOOL and rk_fz_all >= K_RAWFZ_MAX_ALL) or rk_fz_all >= K_RAWFZ_HARD_CAP:
            break

    # 3. Diagnostic-only truth position telemetry inside top1 (runs AFTER candidate union is frozen)
    if truth_key14 in by_key:
        rec = by_key[truth_key14]
        diag["truth_in_top1"] = True
        diag["truth_sc_rank_all"] = rec["pc_sc_rank"]
        diag["truth_sc_rank_nonpool"] = rec["pc_nonpool_sc_rank"]
        diag["truth_fz_rank_all"] = rec["pc_rawfz_rank"]
        diag["truth_fz_rank_nonpool"] = rec["pc_nonpool_rawfz_rank"]
    elif truth_formula:
        sc_pos_map = np.empty(len(idx), dtype=np.int32)
        sc_pos_map[order_sc] = np.arange(1, len(idx) + 1)
        fz_pos_map = np.empty(len(idx), dtype=np.int32)
        fz_pos_map[order_fz] = np.arange(1, len(idx) + 1)
        for j in order_sc:
            jj = int(j)
            if jj in keyc:
                if keyc[jj] == truth_key14:
                    diag["truth_in_top1"] = True
                    diag["truth_top1_sc_pos"] = int(sc_pos_map[jj])
                    diag["truth_top1_fz_pos"] = int(fz_pos_map[jj])
                    break
                continue
            m = Chem.MolFromSmiles(smis[idx[jj]])
            if m is None:
                continue
            if rdmd.CalcMolFormula(m) != truth_formula:
                continue
            k = get_key(jj)
            if k == truth_key14:
                diag["truth_in_top1"] = True
                diag["truth_top1_sc_pos"] = int(sc_pos_map[jj])
                diag["truth_top1_fz_pos"] = int(fz_pos_map[jj])
                break

    cands = sorted(
        by_key.values(),
        key=lambda c: (
            c["pc_sc_rank"] if c["pc_sc_rank"] is not None else 10**6,
            c["pc_rawfz_rank"] if c["pc_rawfz_rank"] is not None else 10**6,
        ),
    )
    diag["secs"] = time.time() - t0
    return mid, sc_orig_nonpool_25, cands, diag


def main():
    v3code, v3mod, pool_dir, pc_dir, test_pq, truth_json, out_json, nw = sys.argv[1:9]
    nw = int(nw)
    sys.path.insert(0, v3code)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import glob
    import torch
    from casmi import fpnet, chem

    t0 = time.time()
    models = sorted(glob.glob(os.path.join(v3mod, "fpnet_*.pt")))
    assert len(models) == 2, models
    fold0 = os.environ["CASMI_FPNET_FOLD0"]
    assert os.path.isfile(fold0), fold0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = fpnet.ModelBank(models + [fold0], device=dev)
    bits = np.load(os.path.join(pool_dir, "fp_bits.npy"))
    nbits = len(bits)
    assert bank.nbits == nbits, (bank.nbits, nbits)
    assert np.array_equal(bits, np.load(os.path.join(os.path.dirname(fold0), "fp_bits.npy")))

    truth_meta = json.loads(Path(truth_json).read_text())
    te = pd.read_parquet(test_pq)
    te["nm"] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tasks = []
    for mid, sub in te.groupby("molecule_id", sort=False):
        mid = str(mid)
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        assert len(nms) > 0, f"No finite neutral mass for {mid}"
        target = float(np.median(nms))
        spectra = []
        for r in sub.itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            spectra.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if str(r.ionization_mode) == "positive" else -1,
                adduct=str(r.adduct),
                prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        spectra = spectra[:16]
        z = molecule_logits(bank, spectra)
        assert z is not None, f"molecule_logits returned None for {mid}"
        tm = truth_meta[mid]
        tasks.append((mid, target, z, tm["canon_key14"], tm["molecular_formula"]))

    del bank
    torch.cuda.empty_cache()
    print(f"[pc_runner_wide] Computed FPNet A+B+Fold0 logits for {len(tasks)} mols in {time.time() - t0:.1f}s", flush=True)

    res = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(
        nw,
        initializer=init_worker,
        initargs=(pc_dir, os.path.join(pool_dir, "fp_bits.npy"), os.path.join(pool_dir, "pool_meta.parquet"), v3code),
    ) as pool:
        for k, (mid, orig25, cands, diag) in enumerate(pool.imap_unordered(probe_one_wide, tasks, chunksize=1)):
            res[mid] = {"orig25_keys": orig25, "candidates": cands, "diag": diag}
            if (k + 1) % 40 == 0 or (k + 1) == len(tasks):
                print(f"  [pc_runner_wide] {k + 1}/{len(tasks)} mols in {time.time() - t0:.1f}s", flush=True)

    Path(out_json).write_text(json.dumps(res))
    print(f"[pc_runner_wide] Saved {len(res)} mols in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
'''

MAIN_WORKER = r'''"""Wave-189 Main Worker: build eval_391_test.parquet -> pc_runner_wide -> score all 3 families."""
from __future__ import annotations

import glob
import importlib.util
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
W189_CODE = WORK / "w189_code"


def find_one(pattern: str, must_contain: str | None = None) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=lambda p: (len(Path(p).parts), p))
    if must_contain is not None:
        hits = [h for h in hits if must_contain in h]
    assert hits, f"Missing {pattern} (filter={must_contain}) under /kaggle/input"
    return Path(hits[0])


def load_mod(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def _as_list(v):
    return v.tolist() if hasattr(v, "tolist") else list(v)


def _iso_featurize_pool(smi: str):
    return _ISO_MOD.featurize_molecule(smi)


def _init_iso_pool(mod_path: str):
    global _ISO_MOD
    _ISO_MOD = load_mod("w189_iso_pool", Path(mod_path))


def _sgx_featurize_pool(smi: str):
    try:
        return _SGX_MOD.featurize_molecule(smi)
    except Exception:
        return None


def _init_sgx_pool(mod_path: str):
    global _SGX_MOD
    _SGX_MOD = load_mod("w189_sgx_pool", Path(mod_path))


def main():
    t0 = time.time()
    from rdkit import rdBase, RDLogger
    assert rdBase.rdkitVersion == "2026.03.3", rdBase.rdkitVersion
    RDLogger.DisableLog("rdApp.*")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    print(f"[w189] RDKit={rdBase.rdkitVersion} device={device} amp_dtype={amp_dtype}", flush=True)

    # 1. Discover exact mounted paths
    pop_dir = find_one("pc_lsid.npy", "casmi26-pubchem-popularity-prior").parent
    pc_dir = find_one("pc_smiles.npy", "casmi26-pubchem-popularity-prior").parent
    pool_dir = find_one("pool_meta.parquet", "casmi26-v2-pool").parent
    v3code = find_one("casmi/engine.py", "casmi26-v3-models").parent.parent
    v3mod = find_one("ranker_0.pkl", "casmi26-v3-models").parent
    fold0 = find_one("fpnet_fold0.pt", "casmi26-fold-safe-fpnet")
    assert (pop_dir / "aligned_public_priors.py").is_file()
    assert len(np.load(pc_dir / "pc_mass.npy", mmap_mode="r")) == 105875489

    bundle_p = find_one("eval_391_bundle.parquet", "wave170")
    eff_e121 = find_one("effective_query_spectra.parquet", "e180121")
    eff_e96 = find_one("effective_query_spectra.parquet", "e18096")
    _w157_hits = glob.glob("/kaggle/input/**/w157_effective_query_spectra.parquet", recursive=True)
    eff_w157 = Path(sorted(_w157_hits, key=len)[0]) if _w157_hits else find_one("effective_query_spectra.parquet", "wave157")

    iso_ckpt_p = find_one("best_isorankx.pt")
    iso_mod_p = find_one("isorankx_model.py")
    sgx_ckpt_p = find_one("best_sgx_w174.pt")
    sgx_mod_p = find_one("specgraphx_model.py")
    fiora_zs_state = find_one("fiora_OS_v1.0.0_state.pt")
    fiora_ft_ckpt = find_one("best_fiora_casmi26.pt")

    print(f"[w189 paths] POP={pop_dir} PC={pc_dir} POOL={pool_dir} V3={v3code}", flush=True)

    # 2. Assemble synthetic test.parquet for all 391 eval molecules (838 spectra)
    bundle = pq.read_table(bundle_p).to_pandas()
    eff_map = {}
    for ep in (eff_e121, eff_e96, eff_w157):
        edf = pq.read_table(ep).to_pandas()
        for r in edf.itertuples(index=False):
            eff_map[(str(r.molecule_id), str(r.spectrum_id))] = r

    test_rows = []
    mol_info = {}
    matched = 0
    for r in bundle.itertuples(index=False):
        hit = eff_map.get((str(r.molecule_id_raw), str(r.spectrum_id_raw))) or eff_map.get((str(r.molecule_id), str(r.spectrum_id)))
        assert hit is not None, f"Missing effective query spectrum for {r.panel} {r.molecule_id} {r.spectrum_id}"
        matched += 1
        mid = str(r.molecule_id)
        test_rows.append({
            "molecule_id": mid,
            "spectrum_id": str(r.spectrum_id),
            "adduct": str(hit.adduct),
            "ionization_mode": str(hit.ionization_mode),
            "instrument_type": str(hit.instrument_type),
            "precursor_mz": float(hit.precursor_mz),
            "collision_energy_ev": hit.collision_energy_ev,
            "ms2_mzs": hit.ms2_mzs,
            "ms2_normalized_intensities": hit.ms2_normalized_intensities,
        })
        if mid not in mol_info:
            mol_info[mid] = {
                "panel": str(r.panel),
                "canon_key14": str(r.canon_key14),
                "molecular_formula": str(r.molecular_formula),
                "truth_rank_final": int(r.truth_rank_final),
                "c2a_eligible": bool(r.c2a_eligible),
                "c2_smiles": [str(x).strip() for x in _as_list(r.candidate_smiles_final_top25)][:25],
                "c2_keys": [str(x).strip() for x in _as_list(r.candidate_key14s_final_top25)][:25],
            }
    assert matched == len(bundle) == 838 and len(mol_info) == 391, (matched, len(mol_info))

    test_pq = WORK / "eval_391_test.parquet"
    pd.DataFrame(test_rows).to_parquet(test_pq, index=False)
    truth_json = WORK / "truth_meta.json"
    truth_json.write_text(json.dumps({
        m: {"canon_key14": d["canon_key14"], "molecular_formula": d["molecular_formula"]}
        for m, d in mol_info.items()
    }))
    print(f"[w189] Assembled {test_pq}: {len(test_rows)} spectra, {len(mol_info)} molecules (matched 838/838)", flush=True)

    # 3. Stage A: Exact Cosmorin pc_runner_wide subprocess
    wide_json = WORK / "pc_wide150_raw.json"
    env_pc = {
        **os.environ,
        "CASMI_FPNET_FOLD0": str(fold0),
        "CASMI_POP_DIR": str(pop_dir),
        "CASMI_POP_LAM": "0.15",
        "CASMI_POP_UNION": "200",
        "CASMI_SRC_BONUS": "0.5",
        "CASMI_SRC_BITS": "1",
        "CASMI_NP_BONUS": "1.0",
        "CASMI_LOTUS_W": "0.5",
        "PYTHONHASHSEED": "0",
    }
    rr = subprocess.run(
        [
            sys.executable, str(W189_CODE / "pc_runner_wide.py"),
            str(v3code), str(v3mod), str(pool_dir), str(pc_dir),
            str(test_pq), str(truth_json), str(wide_json), "4",
        ],
        capture_output=True, text=True, check=False, env=env_pc,
    )
    print(rr.stdout[-4000:])
    if rr.stderr:
        print("[pc_runner_wide STDERR]", rr.stderr[-2000:])
    rr.check_returncode()

    pc_raw = json.loads(wide_json.read_text())
    assert len(pc_raw) == 391, len(pc_raw)

    # Recall audit summary across all panels
    recall_audit = {"overall": {}, "by_panel": {}, "miss_recovery": {}}
    panels = sorted({d["panel"] for d in mol_info.values()})
    for cname, pmols in [("all_391", list(mol_info))] + [(p, [m for m, d in mol_info.items() if d["panel"] == p]) for p in panels]:
        n = len(pmols)
        misses = [m for m in pmols if mol_info[m]["truth_rank_final"] == 0]
        rec = {
            "n_mols": n,
            "c2_top25_hits": n - len(misses),
            "c2_top25_recall": round((n - len(misses)) / n, 5),
            "c2_misses": len(misses),
        }
        for tag, pred_fn in [
            ("sc_nonpool_25", lambda m, c, tk: any(c["canon_key14"] == tk and c["pc_nonpool_sc_rank"] is not None and c["pc_nonpool_sc_rank"] <= 25 for c in pc_raw[m]["candidates"])),
            ("sc_nonpool_50", lambda m, c, tk: any(c["canon_key14"] == tk and c["pc_nonpool_sc_rank"] is not None and c["pc_nonpool_sc_rank"] <= 50 for c in pc_raw[m]["candidates"])),
            ("sc_nonpool_100", lambda m, c, tk: any(c["canon_key14"] == tk and c["pc_nonpool_sc_rank"] is not None and c["pc_nonpool_sc_rank"] <= 100 for c in pc_raw[m]["candidates"])),
            ("sc_nonpool_150", lambda m, c, tk: any(c["canon_key14"] == tk and c["pc_nonpool_sc_rank"] is not None and c["pc_nonpool_sc_rank"] <= 150 for c in pc_raw[m]["candidates"])),
            ("rawfz_nonpool_75", lambda m, c, tk: any(c["canon_key14"] == tk and c["pc_nonpool_rawfz_rank"] is not None and c["pc_nonpool_rawfz_rank"] <= 75 for c in pc_raw[m]["candidates"])),
            ("wide_union", lambda m, c, tk: any(c["canon_key14"] == tk for c in pc_raw[m]["candidates"])),
            ("c2_plus_wide_union", lambda m, c, tk: (tk in mol_info[m]["c2_keys"]) or any(c["canon_key14"] == tk for c in pc_raw[m]["candidates"])),
            ("c2_plus_top1_5200", lambda m, c, tk: (tk in mol_info[m]["c2_keys"]) or bool(pc_raw[m]["diag"]["truth_in_top1"])),
        ]:
            hits = sum(1 for m in pmols if pred_fn(m, None, mol_info[m]["canon_key14"]))
            miss_rec = sum(1 for m in misses if pred_fn(m, None, mol_info[m]["canon_key14"]))
            rec[tag] = {"hits": hits, "recall": round(hits / n, 5), "misses_recovered": miss_rec}
        if cname == "all_391":
            recall_audit["overall"] = rec
        else:
            recall_audit["by_panel"][cname] = rec

    miss_ranks = []
    for m, d in mol_info.items():
        if d["truth_rank_final"] == 0:
            dg = pc_raw[m]["diag"]
            miss_ranks.append({
                "panel": d["panel"], "molecule_id": m, "formula": d["molecular_formula"],
                "n_window": dg["n_window"], "truth_in_top1": dg["truth_in_top1"],
                "sc_rank_all": dg["truth_sc_rank_all"], "sc_rank_np": dg["truth_sc_rank_nonpool"],
                "fz_rank_all": dg["truth_fz_rank_all"], "fz_rank_np": dg["truth_fz_rank_nonpool"],
                "top1_sc_pos": dg["truth_top1_sc_pos"], "top1_fz_pos": dg["truth_top1_fz_pos"],
            })
    recall_audit["miss_details"] = miss_ranks
    (WORK / "w189_recall_audit.json").write_text(json.dumps(recall_audit, indent=2))
    print("=== W189 ORACLE RECALL AUDIT ===", json.dumps({k: v for k, v in recall_audit.items() if k != "miss_details"}, indent=2), flush=True)

    # 4. Build unified per-molecule candidate table: c2_top25 + widened pc candidates (deduped by canon_key14)
    mol_cands = {}
    for m, d in mol_info.items():
        rows_m = []
        seen_k = {}
        pc_by_k = {c["canon_key14"]: c for c in pc_raw[m]["candidates"]}
        for pos, (s, k) in enumerate(zip(d["c2_smiles"], d["c2_keys"])):
            if not s or k in seen_k:
                continue
            seen_k[k] = len(rows_m)
            pc_match = pc_by_k.get(k)
            rows_m.append({
                "molecule_id": m, "panel": d["panel"], "c2a_eligible": d["c2a_eligible"],
                "orig_pos": pos, "in_c2": True,
                "pc_sc_rank": pc_match["pc_sc_rank"] if pc_match else None,
                "pc_nonpool_sc_rank": pc_match["pc_nonpool_sc_rank"] if pc_match else None,
                "pc_rawfz_rank": pc_match["pc_rawfz_rank"] if pc_match else None,
                "pc_nonpool_rawfz_rank": pc_match["pc_nonpool_rawfz_rank"] if pc_match else None,
                "in_pool": pc_match["in_pool"] if pc_match else None,
                "smiles": s, "canon_key14": k, "is_truth": (k == d["canon_key14"]),
                "pc_raw_fz": pc_match["raw_fz"] if pc_match else np.nan,
                "pc_zf": pc_match["zf"] if pc_match else np.nan,
                "pc_pop": pc_match["pop"] if pc_match else np.nan,
                "pc_sc": pc_match["S"] if pc_match else np.nan,
            })
        for c in pc_raw[m]["candidates"]:
            k = c["canon_key14"]
            if k in seen_k or not c["smiles"]:
                continue
            seen_k[k] = len(rows_m)
            rows_m.append({
                "molecule_id": m, "panel": d["panel"], "c2a_eligible": d["c2a_eligible"],
                "orig_pos": -1, "in_c2": False,
                "pc_sc_rank": c["pc_sc_rank"],
                "pc_nonpool_sc_rank": c["pc_nonpool_sc_rank"],
                "pc_rawfz_rank": c["pc_rawfz_rank"],
                "pc_nonpool_rawfz_rank": c["pc_nonpool_rawfz_rank"],
                "in_pool": c["in_pool"],
                "smiles": c["smiles"], "canon_key14": k, "is_truth": (k == d["canon_key14"]),
                "pc_raw_fz": c["raw_fz"],
                "pc_zf": c["zf"],
                "pc_pop": c["pop"],
                "pc_sc": c["S"],
            })
        mol_cands[m] = rows_m

    uniq_smiles = sorted({c["smiles"] for cl in mol_cands.values() for c in cl})
    smi_to_uidx = {s: i for i, s in enumerate(uniq_smiles)}
    n_pairs = sum(len(cl) for cl in mol_cands.values())
    print(f"[w189] Union table: {n_pairs} (mol, cand) pairs, {len(uniq_smiles)} unique SMILES (max/mol={max(len(v) for v in mol_cands.values())})", flush=True)

    # Read test spectra in clean order
    te_df = pd.read_parquet(test_pq)
    iso_mod = load_mod("w189_isorankx_model", iso_mod_p)
    sgx_mod = load_mod("w189_specgraphx_model", sgx_mod_p)

    def _parse_ce_iso(ce_ev) -> float:
        try:
            vals = np.atleast_1d(np.asarray(ce_ev, dtype=float))
            vals = vals[np.isfinite(vals) & (vals > 0.0)]
            return float(vals.mean()) if len(vals) > 0 else float("nan")
        except Exception:
            return float("nan")

    def _clean_spec_iso(mz, it):
        mz = np.asarray(mz, dtype=np.float32).ravel()
        it = np.asarray(it, dtype=np.float32).ravel()
        if len(mz) != len(it) or len(mz) == 0:
            return None
        kp = np.isfinite(mz) & (mz > 0.0) & np.isfinite(it) & (it > 0.0)
        mz, it = mz[kp], it[kp]
        n_orig = int(len(mz))
        if n_orig == 0:
            return None
        o = np.argsort(-it, kind="stable")[:64]
        k = len(o)
        pmz = np.zeros(64, dtype=np.float32)
        pit = np.zeros(64, dtype=np.float32)
        pmk = np.zeros(64, dtype=bool)
        pmz[:k] = mz[o]
        it_k = np.maximum(it[o], 0.0)
        mx = float(it_k.max())
        if mx > 0.0:
            it_k = it_k / mx
        pit[:k] = it_k
        pmk[:k] = pmz[:k] > 0.0
        return pmz, pit, pmk, n_orig

    def _energy_ev_fiora(ce_ev) -> float:
        try:
            vals = np.atleast_1d(np.asarray(ce_ev, dtype=float))
            if len(vals) == 0 or not np.isfinite(vals).all():
                return 40.0
            ev = float(vals.mean())
            return ev if (np.isfinite(ev) and 1.0 < ev <= 100.0) else 40.0
        except Exception:
            return 40.0

    def _clean_spec_fiora(mz, it, prec, floor=0.01, topk=150):
        mz = np.asarray(mz, dtype=np.float64).ravel()
        it = np.asarray(it, dtype=np.float64).ravel()
        if len(mz) != len(it) or not np.isfinite(prec):
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        kp = np.isfinite(mz) & (mz > 0.0) & (mz <= prec + 1.0) & np.isfinite(it) & (it > 0.0)
        mz, it = mz[kp], it[kp]
        if len(it) == 0:
            return mz, it
        kp2 = it >= floor * float(it.max())
        mz, it = mz[kp2], it[kp2]
        if len(it) > topk:
            o = np.argsort(-it)[:topk]
            mz, it = mz[o], it[o]
        o = np.argsort(mz)
        return mz[o], it[o]

    iso_specs, sgx_specs, fiora_specs = {}, {}, {}
    for r in te_df.itertuples(index=False):
        mid = str(r.molecule_id)
        add = str(r.adduct)
        prec = float(r.precursor_mz)
        ipk = _clean_spec_iso(r.ms2_mzs, r.ms2_normalized_intensities)
        if ipk is not None:
            aid = iso_mod.parse_adduct(add)
            ion_m = iso_mod.parse_ion_mode(r.ionization_mode, aid)
            inst_i = iso_mod.parse_instrument(r.instrument_type)
            ce_v = iso_mod.ce_bspline_6(_parse_ce_iso(r.collision_energy_ev))
            iso_specs.setdefault(mid, []).append((*ipk, np.float32(prec), aid, ion_m, inst_i, ce_v))
        pk_s, ln_s, mt_s, aid_s, iid_s, ft_s = sgx_mod.extract_spectrum_features(
            r.ms2_mzs, r.ms2_normalized_intensities, prec, add,
            r.ionization_mode, r.collision_energy_ev, None, r.instrument_type,
        )
        if ln_s > 0:
            sgx_specs.setdefault(mid, []).append((pk_s, ln_s, mt_s, aid_s, iid_s, ft_s))
        if add in ("[M+H]+", "[M-H]-"):
            mzf, itf = _clean_spec_fiora(r.ms2_mzs, r.ms2_normalized_intensities, prec)
            if len(mzf) > 0:
                fiora_specs.setdefault(mid, []).append((add, _energy_ev_fiora(r.collision_energy_ev), mzf, itf))

    # ---------------- Stage B1: IsoRankXNet (iso_c2_set + full union iso_bi) ----------------
    t_iso0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(4, initializer=_init_iso_pool, initargs=(str(iso_mod_p),)) as pool:
        iso_feats = pool.map(_iso_featurize_pool, uniq_smiles, chunksize=256)
    print(f"[w189 IsoRankX] Featurized {len(uniq_smiles)} unique SMILES in {time.time() - t_iso0:.1f}s", flush=True)

    iso_ck = torch.load(iso_ckpt_p, map_location="cpu", weights_only=False)
    iso_model = iso_mod.IsoRankXNet(**iso_ck["config"])
    iso_model.load_state_dict({k: v.float() for k, v in iso_ck["model"].items()}, strict=True)
    iso_model.eval().to(device)

    # Precompute zm_bi for ALL unique SMILES
    n_u = len(uniq_smiles)
    d_m = iso_ck["config"]["d_model"]
    zm_bi_all = np.zeros((n_u, d_m), dtype=np.float32)
    iso_valid = np.array([f is not None for f in iso_feats], dtype=bool)
    dtype_enc = amp_dtype if amp_dtype is not None else torch.float32
    with torch.no_grad():
        for start in range(0, n_u, 512):
            sub_idx = [i for i in range(start, min(n_u, start + 512)) if iso_feats[i] is not None]
            if not sub_idx:
                continue
            fp_b = torch.from_numpy(np.stack([iso_feats[i][0] for i in sub_idx])).to(device)
            dc_b = torch.from_numpy(np.stack([iso_feats[i][1] for i in sub_idx])).to(device)
            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                fp_bits = iso_mod.unpack_fp_gpu(fp_b, iso_model.bit_masks, dtype_enc)
                z_mol = iso_model.mol_enc(fp_bits, dc_b.to(dtype_enc))
                zm = F.normalize(iso_model.mol_bi(z_mol.float()), dim=-1)
            zm_bi_all[sub_idx] = zm.cpu().numpy()
    zm_bi_dev = torch.from_numpy(zm_bi_all).to(device)
    iso_scale = float(iso_model.logit_scale.clamp(max=math.log(50.0)).exp().item())

    # Score c2_top25 exact set_logits + all-union bi_logits
    iso_bi_scores = {m: np.full(len(mol_cands[m]), np.nan, dtype=np.float64) for m in mol_cands}
    iso_c2_set_scores = {m: np.full(len(mol_cands[m]), np.nan, dtype=np.float64) for m in mol_cands}

    spec_list_iso = [(m, sp) for m in mol_cands for sp in iso_specs.get(m, [])]
    max_c2_k = max(sum(1 for c in cl if c["in_c2"]) for cl in mol_cands.values())
    bi_acc = {m: np.zeros(len(mol_cands[m]), dtype=np.float64) for m in mol_cands}
    bi_cnt = {m: np.zeros(len(mol_cands[m]), dtype=np.int32) for m in mol_cands}
    c2_acc = {m: np.zeros(len(mol_cands[m]), dtype=np.float64) for m in mol_cands}
    c2_cnt = {m: np.zeros(len(mol_cands[m]), dtype=np.int32) for m in mol_cands}

    with torch.no_grad():
        for start in range(0, len(spec_list_iso), 64):
            chunk = spec_list_iso[start : start + 64]
            bs = len(chunk)
            pmz = np.stack([it[1][0] for it in chunk])
            pit = np.stack([it[1][1] for it in chunk])
            pmk = np.stack([it[1][2] for it in chunk])
            np_o = np.asarray([it[1][3] for it in chunk], dtype=np.int64)
            prec = np.asarray([it[1][4] for it in chunk], dtype=np.float32)
            aid = np.asarray([it[1][5] for it in chunk], dtype=np.int64)
            im = np.asarray([it[1][6] for it in chunk], dtype=np.int64)
            ii = np.asarray([it[1][7] for it in chunk], dtype=np.int64)
            cev = np.stack([it[1][8] for it in chunk]).astype(np.float32)

            t_pmz = torch.from_numpy(pmz).to(device)
            t_pit = torch.from_numpy(pit).to(device)
            t_pmk = torch.from_numpy(pmk).to(device)
            t_prec = torch.from_numpy(prec).to(device)

            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                z_spec, H_peaks, _ = iso_model.encode_spectra(
                    t_pmz, t_pit, t_pmk, t_prec,
                    torch.from_numpy(aid).to(device), torch.from_numpy(im).to(device),
                    torch.from_numpy(ii).to(device), torch.from_numpy(cev).to(device),
                    torch.from_numpy(np_o).to(device), torch.zeros(bs, device=device),
                )
            zs_bi = F.normalize(iso_model.spec_bi(z_spec.float()), dim=-1)

            # Fast bi_logits across ALL union candidates per molecule
            for j, (m, _) in enumerate(chunk):
                uidxs = np.array([smi_to_uidx[c["smiles"]] for c in mol_cands[m]], dtype=np.int64)
                ok_u = iso_valid[uidxs]
                if ok_u.any():
                    sc_bi = ((zs_bi[j : j + 1] @ zm_bi_dev[torch.from_numpy(uidxs[ok_u]).to(device)].T).squeeze(0) * iso_scale).cpu().numpy()
                    bi_acc[m][ok_u] += sc_bi
                    bi_cnt[m][ok_u] += 1

            # Exact set_logits on c2_top25
            c_fp = np.zeros((bs, max_c2_k, 512), dtype=np.uint8)
            c_dc = np.zeros((bs, max_c2_k, 32), dtype=np.float32)
            c_fg = np.zeros((bs, max_c2_k, 48), dtype=np.float32)
            c_ms = np.zeros((bs, max_c2_k), dtype=np.float32)
            c_mk = np.zeros((bs, max_c2_k), dtype=bool)
            batch_vpos = []
            for j, (m, _) in enumerate(chunk):
                vpos = []
                for pos, c in enumerate(mol_cands[m]):
                    if not c["in_c2"]:
                        break
                    f = iso_feats[smi_to_uidx[c["smiles"]]]
                    if f is not None:
                        ci = len(vpos)
                        c_fp[j, ci], c_dc[j, ci], c_fg[j, ci], c_ms[j, ci], c_mk[j, ci] = f[0], f[1], f[2], np.float32(f[3]), True
                        vpos.append(pos)
                batch_vpos.append(vpos)
            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                sl_t, bl_t, _, _ = iso_model.score_candidates(
                    z_spec, H_peaks, t_pmz, t_pit, t_pmk, t_prec,
                    torch.from_numpy(c_fp).to(device), torch.from_numpy(c_dc).to(device),
                    torch.from_numpy(c_fg).to(device), torch.from_numpy(c_ms).to(device),
                    torch.from_numpy(c_mk).to(device),
                )
            sl_np = sl_t.float().cpu().numpy()
            bl_np = bl_t.float().cpu().numpy()
            for j, (m, _) in enumerate(chunk):
                for ci, pos in enumerate(batch_vpos[j]):
                    c2_acc[m][pos] += float(sl_np[j, ci])
                    c2_cnt[m][pos] += 1
                    if start == 0 and j < 4:
                        expected_b = float((zs_bi[j] @ zm_bi_dev[smi_to_uidx[mol_cands[m][pos]["smiles"]]]).item() * iso_scale)
                        assert abs(expected_b - float(bl_np[j, ci])) < 5e-2, (expected_b, bl_np[j, ci])

    for m in mol_cands:
        okb = bi_cnt[m] > 0
        iso_bi_scores[m][okb] = bi_acc[m][okb] / bi_cnt[m][okb]
        okc = c2_cnt[m] > 0
        iso_c2_set_scores[m][okc] = c2_acc[m][okc] / c2_cnt[m][okc]
    print(f"[w189 IsoRankX] Stage B1 (bi all + c2 set) done in {time.time() - t_iso0:.1f}s", flush=True)

    # Note: keep iso_model/iso_feats briefly until SpecGraphX shortlists top-35, or move iso_model to CPU to save VRAM
    iso_model.cpu()
    torch.cuda.empty_cache()

    # ---------------- Stage B2: SpecGraphX-AllAdduct across ALL union candidates ----------------
    t_sgx0 = time.time()
    with ctx.Pool(4, initializer=_init_sgx_pool, initargs=(str(sgx_mod_p),)) as pool:
        sgx_feats = pool.map(_sgx_featurize_pool, uniq_smiles, chunksize=256)
    sgx_valid = np.array([f is not None for f in sgx_feats], dtype=bool)
    print(f"[w189 SpecGraphX] Featurized {int(sgx_valid.sum())}/{len(uniq_smiles)} in {time.time() - t_sgx0:.1f}s", flush=True)

    sgx_ck = torch.load(sgx_ckpt_p, map_location="cpu", weights_only=False)
    sgx_model = sgx_mod.SpecGraphXAllAdduct().to(device)
    sgx_model.load_state_dict(sgx_ck["model_state"], strict=True)
    sgx_model.eval()
    bit_shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)

    def _collate_sgx(feat_lists):
        bs = len(feat_lists)
        mk = max(len(fl) for fl in feat_lists)
        nc = np.zeros((bs, mk, sgx_mod.MAX_ATOMS, 5), dtype=np.uint8)
        no = np.zeros((bs, mk, sgx_mod.MAX_ATOMS, sgx_mod.NODE_CONT_DIM), dtype=np.float16)
        nm = np.zeros((bs, mk, sgx_mod.MAX_ATOMS), dtype=np.bool_)
        eu = np.zeros((bs, mk, sgx_mod.MAX_EDGES, 2), dtype=np.uint8)
        ef = np.zeros((bs, mk, sgx_mod.MAX_EDGES, sgx_mod.EDGE_FEAT_DIM), dtype=np.uint8)
        em = np.zeros((bs, mk, sgx_mod.MAX_EDGES), dtype=np.bool_)
        cv = np.zeros((bs, mk, sgx_mod.COMP_DIM), dtype=np.float32)
        fp = np.zeros((bs, mk, (sgx_mod.FP_BITS + 7) // 8), dtype=np.uint8)
        cm = np.zeros((bs, mk), dtype=np.bool_)
        for j, fl in enumerate(feat_lists):
            for ci, g in enumerate(fl):
                nc[j, ci], no[j, ci], nm[j, ci] = g["node_cats"], g["node_cont"], g["node_mask"]
                eu[j, ci], ef[j, ci], em[j, ci] = g["edge_uv"], g["edge_feats"], g["edge_mask"]
                cv[j, ci], fp[j, ci], cm[j, ci] = g["comp"], g["fp_packed"], True
        pk = torch.from_numpy(fp).to(device, non_blocking=True)
        fb = ((pk.unsqueeze(-1) >> bit_shifts) & 1).reshape(bs * mk, -1)[:, :sgx_mod.FP_BITS].to(torch.float32).view(bs, mk, sgx_mod.FP_BITS)
        return {
            "node_cats": torch.from_numpy(nc).to(device, non_blocking=True),
            "node_cont": torch.from_numpy(no).to(device, non_blocking=True),
            "node_mask": torch.from_numpy(nm).to(device, non_blocking=True),
            "edge_uv": torch.from_numpy(eu).to(device, non_blocking=True),
            "edge_feats": torch.from_numpy(ef).to(device, non_blocking=True),
            "edge_mask": torch.from_numpy(em).to(device, non_blocking=True),
            "fp_bits": fb,
            "comp_vec": torch.from_numpy(cv).to(device, non_blocking=True),
            "cand_mask": torch.from_numpy(cm).to(device, non_blocking=True),
        }

    # Verify chunk-independence on 1st spectrum before scoring all 838
    m0 = next(m for m in mol_cands if len(sgx_specs.get(m, [])) > 0)
    sp0 = sgx_specs[m0][0]
    fl0 = [sgx_feats[smi_to_uidx[c["smiles"]]] for c in mol_cands[m0][:20] if sgx_feats[smi_to_uidx[c["smiles"]]] is not None]
    with torch.no_grad():
        mb_full = _collate_sgx([fl0])
        mb_h1 = _collate_sgx([fl0[:10]])
        mb_h2 = _collate_sgx([fl0[10:]])
        p_t = torch.from_numpy(sp0[0][None]).to(device)
        l_t = torch.tensor([sp0[1]], dtype=torch.long, device=device)
        mt_t = torch.from_numpy(sp0[2][None]).to(device)
        a_t = torch.tensor([sp0[3]], dtype=torch.long, device=device)
        i_t = torch.tensor([sp0[4]], dtype=torch.long, device=device)
        f_t = torch.from_numpy(sp0[5][None]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            o_full = sgx_model(p_t, l_t, mt_t, a_t, i_t, mb_full["node_cats"], mb_full["node_cont"], mb_full["node_mask"], mb_full["edge_uv"], mb_full["edge_feats"], mb_full["edge_mask"], mb_full["fp_bits"], mb_full["comp_vec"], cand_mask=mb_full["cand_mask"], fwd_target=f_t, augment=False)["total"].float().cpu().numpy()[0]
            o_h1 = sgx_model(p_t, l_t, mt_t, a_t, i_t, mb_h1["node_cats"], mb_h1["node_cont"], mb_h1["node_mask"], mb_h1["edge_uv"], mb_h1["edge_feats"], mb_h1["edge_mask"], mb_h1["fp_bits"], mb_h1["comp_vec"], cand_mask=mb_h1["cand_mask"], fwd_target=f_t, augment=False)["total"].float().cpu().numpy()[0]
            o_h2 = sgx_model(p_t, l_t, mt_t, a_t, i_t, mb_h2["node_cats"], mb_h2["node_cont"], mb_h2["node_mask"], mb_h2["edge_uv"], mb_h2["edge_feats"], mb_h2["edge_mask"], mb_h2["fp_bits"], mb_h2["comp_vec"], cand_mask=mb_h2["cand_mask"], fwd_target=f_t, augment=False)["total"].float().cpu().numpy()[0]
        chunk_diff = float(np.max(np.abs(o_full - np.concatenate([o_h1, o_h2]))))
        assert chunk_diff < 5e-3, f"SpecGraphX chunk diff too large: {chunk_diff}"
    print(f"[VERIFIED] SpecGraphX chunk independence max_diff={chunk_diff:.3e}", flush=True)

    # Pre-encode all 838 spectra and all unique valid molecules ONCE, then run lightweight scoring heads!
    # Wait: verify encode_spectrum + encode_molecules matches sgx_model.forward cleanly, or call forward in chunks of 45
    sgx_acc = {m: np.zeros(len(mol_cands[m]), dtype=np.float64) for m in mol_cands}
    sgx_cnt = {m: np.zeros(len(mol_cands[m]), dtype=np.int32) for m in mol_cands}
    chunk_tasks = []
    SGX_CHUNK = 45
    for m, cl in mol_cands.items():
        sps = sgx_specs.get(m, [])
        if not sps:
            continue
        vpos = [pos for pos, c in enumerate(cl) if sgx_feats[smi_to_uidx[c["smiles"]]] is not None]
        vfeats = [sgx_feats[smi_to_uidx[cl[pos]["smiles"]]] for pos in vpos]
        for c0 in range(0, len(vpos), SGX_CHUNK):
            sub_pos = vpos[c0 : c0 + SGX_CHUNK]
            sub_fl = vfeats[c0 : c0 + SGX_CHUNK]
            for sp in sps:
                chunk_tasks.append((m, sp, sub_pos, sub_fl))

    with torch.no_grad():
        for start in range(0, len(chunk_tasks), 16):
            ch = chunk_tasks[start : start + 16]
            pks = torch.from_numpy(np.stack([it[1][0] for it in ch])).to(device, non_blocking=True)
            lns = torch.from_numpy(np.asarray([it[1][1] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            mts = torch.from_numpy(np.stack([it[1][2] for it in ch])).to(device, non_blocking=True)
            aids = torch.from_numpy(np.asarray([it[1][3] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            iids = torch.from_numpy(np.asarray([it[1][4] for it in ch], dtype=np.int64)).to(device, non_blocking=True)
            fts = torch.from_numpy(np.stack([it[1][5] for it in ch])).to(device, non_blocking=True)
            mb = _collate_sgx([it[3] for it in ch])
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                sc_np = sgx_model(
                    pks, lns, mts, aids, iids,
                    mb["node_cats"], mb["node_cont"], mb["node_mask"],
                    mb["edge_uv"], mb["edge_feats"], mb["edge_mask"],
                    mb["fp_bits"], mb["comp_vec"],
                    cand_mask=mb["cand_mask"], fwd_target=fts, augment=False,
                )["total"].float().cpu().numpy()
            for j, (m, _, sub_pos, _) in enumerate(ch):
                for ci, pos in enumerate(sub_pos):
                    sgx_acc[m][pos] += float(sc_np[j, ci])
                    sgx_cnt[m][pos] += 1

    sgx_scores = {}
    for m in mol_cands:
        arr = np.full(len(mol_cands[m]), np.nan, dtype=np.float64)
        oks = sgx_cnt[m] > 0
        arr[oks] = sgx_acc[m][oks] / sgx_cnt[m][oks]
        sgx_scores[m] = arr

    del sgx_model, sgx_ck, sgx_feats
    torch.cuda.empty_cache()
    print(f"[w189 SpecGraphX] Scored {len(chunk_tasks)} (spec, cand_chunk) in {time.time() - t_sgx0:.1f}s", flush=True)

    # ---------------- Shortlist Top-35 Widened + IsoRankX union SetTransformer ----------------
    def _zscore_arr(arr):
        ok = np.isfinite(arr)
        if int(ok.sum()) < 2 or float(arr[ok].std()) <= 1e-6:
            return np.zeros(len(arr), dtype=np.float64)
        return np.where(ok, (arr - float(arr[ok].mean())) / float(arr[ok].std()), 0.0)

    shortlist_pos = {}
    in_shortlist35 = {}
    for m, cl in mol_cands.items():
        zi = _zscore_arr(iso_bi_scores[m])
        zs = _zscore_arr(sgx_scores[m])
        scr = 0.5 * zi + 0.5 * zs
        c2_pos = [pos for pos, c in enumerate(cl) if c["in_c2"]]
        non_c2 = [pos for pos, c in enumerate(cl) if not c["in_c2"]]
        non_c2_top = sorted(non_c2, key=lambda pos: (-float(scr[pos]), pos))[:35]
        sl = c2_pos + non_c2_top
        shortlist_pos[m] = sl
        in_shortlist35[m] = set(non_c2_top)

    t_iset = time.time()
    iso_model.to(device)
    max_u_k = max(len(v) for v in shortlist_pos.values())
    u_acc = {m: np.zeros(len(mol_cands[m]), dtype=np.float64) for m in mol_cands}
    u_cnt = {m: np.zeros(len(mol_cands[m]), dtype=np.int32) for m in mol_cands}
    with torch.no_grad():
        for start in range(0, len(spec_list_iso), 32):
            chunk = spec_list_iso[start : start + 32]
            bs = len(chunk)
            pmz = torch.from_numpy(np.stack([it[1][0] for it in chunk])).to(device)
            pit = torch.from_numpy(np.stack([it[1][1] for it in chunk])).to(device)
            pmk = torch.from_numpy(np.stack([it[1][2] for it in chunk])).to(device)
            np_o = torch.from_numpy(np.asarray([it[1][3] for it in chunk], dtype=np.int64)).to(device)
            prec = torch.from_numpy(np.asarray([it[1][4] for it in chunk], dtype=np.float32)).to(device)
            aid = torch.from_numpy(np.asarray([it[1][5] for it in chunk], dtype=np.int64)).to(device)
            im = torch.from_numpy(np.asarray([it[1][6] for it in chunk], dtype=np.int64)).to(device)
            ii = torch.from_numpy(np.asarray([it[1][7] for it in chunk], dtype=np.int64)).to(device)
            cev = torch.from_numpy(np.stack([it[1][8] for it in chunk]).astype(np.float32)).to(device)
            c_fp = np.zeros((bs, max_u_k, 512), dtype=np.uint8)
            c_dc = np.zeros((bs, max_u_k, 32), dtype=np.float32)
            c_fg = np.zeros((bs, max_u_k, 48), dtype=np.float32)
            c_ms = np.zeros((bs, max_u_k), dtype=np.float32)
            c_mk = np.zeros((bs, max_u_k), dtype=bool)
            batch_vpos = []
            for j, (m, _) in enumerate(chunk):
                vpos = []
                for pos in shortlist_pos[m]:
                    f = iso_feats[smi_to_uidx[mol_cands[m][pos]["smiles"]]]
                    if f is not None:
                        ci = len(vpos)
                        c_fp[j, ci], c_dc[j, ci], c_fg[j, ci], c_ms[j, ci], c_mk[j, ci] = f[0], f[1], f[2], np.float32(f[3]), True
                        vpos.append(pos)
                batch_vpos.append(vpos)
            with torch.amp.autocast("cuda", enabled=(amp_dtype is not None), dtype=amp_dtype):
                sl_t = iso_model(
                    pmz, pit, pmk, prec, aid, im, ii, cev, np_o, torch.zeros(bs, device=device),
                    torch.from_numpy(c_fp).to(device), torch.from_numpy(c_dc).to(device),
                    torch.from_numpy(c_fg).to(device), torch.from_numpy(c_ms).to(device),
                    torch.from_numpy(c_mk).to(device),
                )["set_logits"].float().cpu().numpy()
            for j, (m, _) in enumerate(chunk):
                for ci, pos in enumerate(batch_vpos[j]):
                    u_acc[m][pos] += float(sl_t[j, ci])
                    u_cnt[m][pos] += 1

    iso_union_set_scores = {}
    for m in mol_cands:
        arr = np.full(len(mol_cands[m]), np.nan, dtype=np.float64)
        oku = u_cnt[m] > 0
        arr[oku] = u_acc[m][oku] / u_cnt[m][oku]
        iso_union_set_scores[m] = arr

    del iso_model, iso_ck, iso_feats, zm_bi_dev
    torch.cuda.empty_cache()
    print(f"[w189 IsoRankX] Stage B1b (union60 set_logits) done in {time.time() - t_iset:.1f}s", flush=True)

    # ---------------- Stage B3: Dual FIORA 70/30 on shortlist (c2 + top35 widened) ----------------
    t_f0 = time.time()
    fiora_root = fiora_zs_state.resolve().parent.parent
    site_dir = Path("/tmp/fiora_site")
    site_dir.mkdir(parents=True, exist_ok=True)
    pure_whls = [str(w) for w in sorted(fiora_root.rglob("*.whl")) if "py3-none-any" in w.name]
    if pure_whls and not (site_dir / ".w189_ok").is_file():
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), *pure_whls],
            check=True,
        )
        (site_dir / ".w189_ok").write_text("ok\n")
    if str(site_dir) not in sys.path:
        sys.path.insert(0, str(site_dir))
    fiora_src_dir = str(sorted(fiora_root.rglob("FioraModel.py"), key=lambda p: (len(p.parts), str(p)))[0].resolve().parent.parent.parent)
    if fiora_src_dir not in sys.path:
        sys.path.insert(0, fiora_src_dir)

    from torch_geometric.data import Batch, Data
    from fiora.GNN.FioraModel import FioraModel
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.MOL.Metabolite import Metabolite
    from fiora.MOL.constants import DEFAULT_MODE_MAP

    def patch_edge_module(m_net):
        ep = m_net.edge_module
        def fixed_concat_node_pairs(self, X, batch):
            src, dst = batch["edge_index"]
            node_pairs = torch.cat([X[src], X[dst]], dim=1)
            if self.subgraph_features:
                num_edges = batch.edge_index.size(1)
                edge_batch_map = batch.batch[src]
                ptr_off = batch.ptr[edge_batch_map].unsqueeze(1)
                raw_l, raw_r = batch.subgraph_idx_left, batch.subgraph_idx_right
                left_flat, right_flat = (raw_l + ptr_off).flatten(), (raw_r + ptr_off).flatten()
                left_mask, right_mask = (raw_l >= 0).flatten(), (raw_r >= 0).flatten()
                left_b = torch.arange(num_edges, device=X.device).repeat_interleave(raw_l.size(1))
                right_b = torch.arange(num_edges, device=X.device).repeat_interleave(raw_r.size(1))
                pooled_left = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
                pooled_right = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
                if left_mask.any():
                    pooled_left = self.pooling_func(X[left_flat[left_mask]], left_b[left_mask], size=num_edges)
                if right_mask.any():
                    pooled_right = self.pooling_func(X[right_flat[right_mask]], right_b[right_mask], size=num_edges)
                node_pairs = torch.cat([node_pairs, torch.cat([pooled_left, pooled_right], dim=1), batch["edge_elem_comp"]], dim=1)
            return node_pairs
        ep.concat_node_pairs = types.MethodType(fixed_concat_node_pairs, ep)

    base_pt = str(fiora_zs_state).replace("_state.pt", ".pt")
    model_zs = FioraModel.load_from_state_dict(base_pt).eval().to(device)
    patch_edge_module(model_zs)
    model_ft = FioraModel.load_from_state_dict(base_pt)
    patch_edge_module(model_ft)
    model_ft.load_state_dict(torch.load(fiora_ft_ckpt, map_location="cpu", weights_only=False)["model_state"], strict=True)
    model_ft.eval().to(device)

    sets = model_zs.model_params["setup_features_categorical_set"]
    node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    setup_enc = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = CovariateFeatureEncoder(feature_list=["molecular_weight", "precursor_mode", "instrument"], sets_overwrite=sets)
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    m_stride = len(DEFAULT_MODE_MAP) * 2

    def _weight_entropy(p):
        p = p / p.sum()
        s = float(-np.sum(p * np.log(p)))
        if s < 3.0:
            p = p ** (0.25 + 0.25 * s)
            p = p / p.sum()
        return p

    def entropy_sim(mz1, i1, mz2, i2, tol=0.02):
        if len(mz1) == 0 or len(mz2) == 0:
            return 0.0
        a, b = _weight_entropy(np.asarray(i1, dtype=np.float64)), _weight_entropy(np.asarray(i2, dtype=np.float64))
        used, ua, merged = np.zeros(len(mz2), dtype=bool), np.zeros(len(mz1), dtype=bool), []
        for i in np.argsort(-a):
            j0, j1 = int(np.searchsorted(mz2, mz1[i] - tol)), int(np.searchsorted(mz2, mz1[i] + tol, "right"))
            best, bj = -1.0, -1
            for j in range(j0, j1):
                if not used[j] and b[j] > best:
                    best, bj = float(b[j]), j
            if bj >= 0:
                used[bj], ua[i] = True, True
                merged.append(float(a[i] + b[bj]))
        rest = np.concatenate([a[~ua], b[~used], np.asarray(merged, dtype=np.float64)])
        ab = rest / 2.0
        ab = ab[ab > 0.0]
        sa = float(-np.sum(a[a > 0.0] * np.log(a[a > 0.0])))
        sb = float(-np.sum(b[b > 0.0] * np.log(b[b > 0.0])))
        sab = float(-np.sum(ab * np.log(ab)))
        return float(max(0.0, 1.0 - (2.0 * sab - sa - sb) / math.log(4.0)))

    def _featurize_fiora_smi(smi):
        try:
            m = Metabolite(smi)
            if not m.is_single_connected_structure():
                return None
            m.create_molecular_structure_graph()
            m.compute_graph_attributes(node_enc, bond_enc)
            if len(m.edges_as_tuples) == 0:
                return None
            m.fragment_MOL(depth=1)
            m.add_metadata({"name": "q", "collision_energy": 40.0, "instrument": "HCD", "precursor_mode": "[M+H]+"}, setup_enc, rt_enc)
            emap = m.fragmentation_tree.edge_map
            root = emap[None]
            slots = {}
            for pm in ("[M+H]+", "[M-H]-"):
                items = [(-1, float(root.mz[pm]), f"{root.smiles}//{pm}")]
                for ei, edge in enumerate(m.edges_as_tuples):
                    if edge[0] > edge[1]:
                        continue
                    fr = emap.get(edge)
                    if not fr:
                        continue
                    for side, off in (("left", 0), ("right", len(DEFAULT_MODE_MAP))):
                        f = fr.get(side)
                        if f:
                            for mode, midx in DEFAULT_MODE_MAP.items():
                                mstr = mode if pm == "[M+H]+" else mode.replace("]+", "]-")
                                items.append((ei * m_stride + ((midx + off) % m_stride), float(f.mz[mode]), f"{f.smiles}//{mstr}"))
                slots[pm] = items
            lv = int((m.subgraph_idx_left >= 0).sum(dim=1).max().item())
            rv = int((m.subgraph_idx_right >= 0).sum(dim=1).max().item())
            sw = max(1, lv, rv)
            return {
                "mol": m, "sub_w": sw, "x": m.node_features.to(torch.long),
                "edge_index": m.edges.t().contiguous().to(torch.long),
                "edge_type": m.edge_bond_types.to(torch.long),
                "edge_attr": m.bond_features.to(torch.long),
                "edge_elem_comp": m.subgraph_elem_comp.to(torch.float32),
                "sub_left": m.subgraph_idx_left[:, :sw].to(torch.long),
                "sub_right": m.subgraph_idx_right[:, :sw].to(torch.long),
                "slots": slots,
            }
        except Exception:
            return None

    def _probs_to_spec(probs, slots_add):
        mz_acc = {}
        for fidx, mz_val, annot in slots_add:
            inten = float(probs[-1] if fidx < 0 else probs[fidx])
            if inten > 0.001 or fidx < 0:
                k = (mz_val, annot)
                mz_acc[k] = mz_acc.get(k, 0.0) + inten
        if mz_acc:
            mzs = np.asarray([k[0] for k in mz_acc], dtype=np.float64)
            its = np.asarray(list(mz_acc.values()), dtype=np.float64)
            o = np.argsort(mzs)
            return mzs[o], its[o]
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    fiora_zs_scores = {m: np.full(len(mol_cands[m]), np.nan, dtype=np.float64) for m in mol_cands}
    fiora_ft_scores = {m: np.full(len(mol_cands[m]), np.nan, dtype=np.float64) for m in mol_cands}
    fiora_7030_scores = {m: np.full(len(mol_cands[m]), np.nan, dtype=np.float64) for m in mol_cands}

    f_mols = [m for m in mol_cands if m in fiora_specs]
    for cs in range(0, len(f_mols), 25):
        cmids = f_mols[cs : cs + 25]
        c_smis = sorted({mol_cands[m][pos]["smiles"] for m in cmids for pos in shortlist_pos[m]})
        ccache = {s: _featurize_fiora_smi(s) for s in c_smis}
        ccache = {s: v for s, v in ccache.items() if v is not None}
        queries = sorted({
            (mol_cands[m][pos]["smiles"], add, ce)
            for m in cmids for pos in shortlist_pos[m]
            if mol_cands[m][pos]["smiles"] in ccache
            for add, ce, _, _ in fiora_specs[m]
        })
        sim_zs, sim_ft = {}, {}
        with torch.no_grad():
            for s in range(0, len(queries), 64):
                ch = queries[s : s + 64]
                mw = max(ccache[smi]["sub_w"] for smi, _, _ in ch)
                dlist = []
                for smi, add, ce in ch:
                    c = ccache[smi]
                    m_obj = c["mol"]
                    m_obj.add_metadata({"name": "q", "collision_energy": float(ce), "instrument": "HCD", "precursor_mode": add}, setup_enc, rt_enc)
                    e = c["edge_index"].shape[1]
                    sw = c["sub_w"]
                    sl = torch.full((e, mw), -1, dtype=torch.long)
                    sr = torch.full((e, mw), -1, dtype=torch.long)
                    sl[:, :sw] = c["sub_left"]
                    sr[:, :sw] = c["sub_right"]
                    sg = m_obj.setup_features.to(torch.float32)
                    dlist.append(Data(
                        x=c["x"], edge_index=c["edge_index"], edge_type=c["edge_type"],
                        edge_attr=c["edge_attr"], edge_elem_comp=c["edge_elem_comp"],
                        subgraph_idx_left=sl, subgraph_idx_right=sr,
                        static_graph_features=sg, static_edge_features=sg.expand(e, -1).contiguous(),
                        static_rt_features=m_obj.rt_setup_features.to(torch.float32),
                    ))
                bdev = Batch.from_data_list(dlist).to(device)
                bz, bf = model_zs(bdev), model_ft(bdev)
                fpz, spz = bz["fragment_probs"].detach().cpu().numpy(), bz["segment_ptr"].detach().cpu().numpy()
                fpf, spf = bf["fragment_probs"].detach().cpu().numpy(), bf["segment_ptr"].detach().cpu().numpy()
                for i, (smi, add, ce) in enumerate(ch):
                    sa = ccache[smi]["slots"][add]
                    sim_zs[(smi, add, ce)] = _probs_to_spec(fpz[spz[i] : spz[i + 1]], sa)
                    sim_ft[(smi, add, ce)] = _probs_to_spec(fpf[spf[i] : spf[i + 1]], sa)
        for m in cmids:
            sps = fiora_specs[m]
            for pos in shortlist_pos[m]:
                smi = mol_cands[m][pos]["smiles"]
                if smi not in ccache:
                    continue
                zvals, fvals = [], []
                for add, ce, mz_q, it_q in sps:
                    pm0, pi0 = sim_zs.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                    pm1, pi1 = sim_ft.get((smi, add, ce), (np.zeros(0), np.zeros(0)))
                    zvals.append(entropy_sim(mz_q, it_q, pm0, pi0, tol=0.02))
                    fvals.append(entropy_sim(mz_q, it_q, pm1, pi1, tol=0.02))
                s0 = float(np.mean(zvals))
                s1 = float(np.mean(fvals))
                fiora_zs_scores[m][pos] = s0
                fiora_ft_scores[m][pos] = s1
                fiora_7030_scores[m][pos] = 0.70 * s0 + 0.30 * s1
        ccache.clear()

    print(f"[w189 FIORA] Stage B3 done in {time.time() - t_f0:.1f}s", flush=True)

    # 5. Flatten and save compact wide scores parquet
    flat_rows = []
    for m, cl in mol_cands.items():
        ibi, ic2, iun = iso_bi_scores[m], iso_c2_set_scores[m], iso_union_set_scores[m]
        sgx = sgx_scores[m]
        fzs, fft, f73 = fiora_zs_scores[m], fiora_ft_scores[m], fiora_7030_scores[m]
        sl_set = in_shortlist35[m]
        for pos, row in enumerate(cl):
            out_r = dict(row)
            out_r["in_shortlist35"] = bool(pos in sl_set)
            out_r["iso_bi"] = float(ibi[pos]) if np.isfinite(ibi[pos]) else np.nan
            out_r["iso_c2_set"] = float(ic2[pos]) if np.isfinite(ic2[pos]) else np.nan
            out_r["iso_union_set"] = float(iun[pos]) if np.isfinite(iun[pos]) else np.nan
            out_r["sgx_total"] = float(sgx[pos]) if np.isfinite(sgx[pos]) else np.nan
            out_r["fiora_zs"] = float(fzs[pos]) if np.isfinite(fzs[pos]) else np.nan
            out_r["fiora_ft"] = float(fft[pos]) if np.isfinite(fft[pos]) else np.nan
            out_r["fiora_7030"] = float(f73[pos]) if np.isfinite(f73[pos]) else np.nan
            flat_rows.append(out_r)

    out_pq = WORK / "w189_eval391_wide_scores.parquet"
    pd.DataFrame(flat_rows).to_parquet(out_pq, index=False)
    print(f"[w189 DONE] Saved {out_pq} ({len(flat_rows)} rows, {out_pq.stat().st_size / 1e6:.2f} MB) total={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''

ENTRY_TEMPLATE = '''import base64, lzma, os, subprocess, sys
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working/w189_code")
WORK.mkdir(parents=True, exist_ok=True)

try:
    from rdkit import rdBase
    rk_ver = rdBase.rdkitVersion
except ImportError:
    rk_ver = None
if rk_ver != "2026.03.3":
    if os.environ.get("W189_RDKIT_RESTARTED"):
        raise RuntimeError(f"Expected RDKit 2026.03.3, got {rk_ver}")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl = next(INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whl)], check=True)
    os.environ["W189_RDKIT_RESTARTED"] = "1"
    os.execv(sys.executable, [sys.executable, __file__])

(WORK / "pc_runner_wide.py").write_bytes(lzma.decompress(base64.b85decode(__PC_PAYLOAD__)))
(WORK / "main_worker.py").write_bytes(lzma.decompress(base64.b85decode(__MAIN_PAYLOAD__)))
sys.path.insert(0, str(WORK))
if __name__ == "__main__":
    import main_worker
    main_worker.main()
'''


def build(out_dir: Path, owner: str = "qingyu1232") -> None:
    pc_payload = base64.b85encode(lzma.compress(CORE_V17_RUNNER.encode("utf-8"))).decode("ascii")
    main_payload = base64.b85encode(lzma.compress(MAIN_WORKER.encode("utf-8"))).decode("ascii")
    code = (
        ENTRY_TEMPLATE
        .replace("__PC_PAYLOAD__", repr(pc_payload))
        .replace("__MAIN_PAYLOAD__", repr(main_payload))
    )
    compile(CORE_V17_RUNNER, "pc_runner_wide.py", "exec")
    compile(MAIN_WORKER, "main_worker.py", "exec")
    compile(code, SLUG, "exec")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.py").write_text(code)
    if owner == "zhuating":
        owner_datasets = ["zhuating/enveda-075-phase3-weights-v2"]
        kernel_sources = [
            "zhuating/enveda-075-wave170-leakfree-shards",
            "zhuating/enveda-075-e180121-v80-source-held",
            "ccjjllt/enveda-075-e18096-v80-source-held",
            "zhuating/enveda-075-wave157-0531-external-replay",
        ]
    elif owner == "ccjjllt":
        owner_datasets = ["ccjjllt/enveda-075-phase3-weights-v1", "ccjjllt/enveda-075-w189-assets"]
        kernel_sources = [
            "zhuating/enveda-075-wave170-leakfree-shards",
            "zhuating/enveda-075-e180121-v80-source-held",
            "ccjjllt/enveda-075-e18096-v80-source-held",
        ]
    else:
        owner_datasets = [f"{owner}/enveda-075-w189-assets"]
        kernel_sources = [
            "zhuating/enveda-075-wave170-leakfree-shards",
            "zhuating/enveda-075-e180121-v80-source-held",
            "ccjjllt/enveda-075-e18096-v80-source-held",
        ]
    meta = {
        "id": f"{owner}/{SLUG}",
        "title": SLUG,
        "language": "python",
        "kernel_type": "script",
        "code_file": "run.py",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "docker_image": GPU_IMAGE,
        "dataset_sources": [
            "metric/rdkit-2026-3-3-wheel",
            "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
            "dmitriigluzdov/casmi26-pubchem-popularity-prior",
            "dmitriigluzdov/casmi26-fold-safe-fpnet",
            "ahmedberatozer/casmi26-fiora-os-v1",
            *owner_datasets,
        ],
        "kernel_sources": kernel_sources,
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Built:", meta["id"], sha256(code.encode()).hexdigest(), "bytes=", len(code))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("/private/tmp/work_m2/w189_eval391"))
    p.add_argument("--owner", type=str, default="ccjjllt")
    args = p.parse_args()
    build(args.out, owner=args.owner)


if __name__ == "__main__":
    main()
