#!/usr/bin/env python3
"""D1 Blind (ZERO-LABEL) MIST-4M Zero-Exposure Full-Slot Reranking on E18057 & MB110."""

import csv
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")

SUPPORTED = ("[M+K]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+H]+")
SHIFT_DA = 0.073
MODEL_WEIGHT_PIN = "9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177"


def bootstrap_metric_rdkit():
    proc = subprocess.run(
        [sys.executable, "-c", "from rdkit import rdBase; print(rdBase.rdkitVersion)"],
        text=True, capture_output=True,
    )
    if proc.returncode == 0 and proc.stdout.strip() == "2026.03.3":
        return
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    pref = {t: i for i, t in enumerate(sys_tags())}
    cands = {}
    for p in INPUT.rglob(f"rdkit-2026.3.3-{tag}-*.whl"):
        if "rdkit-2026-3-3-wheel" not in p.parts:
            continue
        supported = [pref[x] for x in parse_wheel_filename(p.name)[3] if x in pref]
        if supported:
            cands[p] = min(supported)
    wheel = min(cands, key=cands.get)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", str(wheel)], check=True)


def load_mist4m(scratch):
    import torch
    diffms_tar = next(p for p in INPUT.rglob("DiffMS-*.tar.gz") if "diffms-v3-public-asset-audit" in str(p))
    with tarfile.open(diffms_tar) as arc:
        arc.extractall(scratch, filter="data")
    diffms_dir = next(p for p in scratch.iterdir() if p.name.startswith("DiffMS-") and p.is_dir())
    sys.path.insert(0, str(diffms_dir))
    from src.mist import utils

    author_zip = next(p for p in INPUT.rglob("mist_author_source.zip") if "mist-msg-paired-assets" in str(p))
    with zipfile.ZipFile(author_zip) as zf:
        zf.extractall(scratch)
    author_dir = next(p for p in scratch.iterdir() if (p / "src/mist/models/scaled_mist.py").is_file())
    sys.path.insert(0, str(author_dir / "src"))
    from mist.models.scaled_mist import ScaledMIST

    ckpt_path = next(p for p in INPUT.rglob("mist_msg_aug.ckpt") if "mist-msg-paired-assets" in str(p))
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    if sha != MODEL_WEIGHT_PIN:
        raise ValueError(f"MIST-4M checkpoint SHA mismatch: {sha}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder = ScaledMIST(**ckpt["config"]["model"])
    encoder.load_state_dict(ckpt["ema_model"], strict=True)
    encoder.eval().requires_grad_(False)
    del ckpt
    return utils, encoder


def encode_one_scan(scan, precursor, formula, ion, instrument, utils, encoder, shift_da=0.0):
    import numpy as np
    import torch
    data = None
    if scan is not None:
        mzs = np.asarray(scan["ms2_mzs"], dtype=np.float64) + shift_da
        its = np.asarray(scan["ms2_normalized_intensities"], dtype=np.float64)
        peaks = np.column_stack((mzs, its))
        valid = np.isfinite(peaks).all(axis=1) & (peaks[:, 0] > 0) & (peaks[:, 0] <= precursor + 1.0) & (peaks[:, 1] > 0)
        if valid.any():
            data = utils.process_spec_file({"parentmass": precursor}, [("ms2", peaks[valid])], max_peaks=60)
    assignment = utils.get_output_dict("q", data, formula, "ppm", 20.0, ion)
    table = assignment["output_tbl"] or {"ms2_inten": [], "formula": [], "ions": []}
    slots = np.argsort(table["ms2_inten"])[::-1][:10]
    formulas = [table["formula"][i] for i in slots] + [assignment["cand_form"]]
    ions = [table["ions"][i] for i in slots] + [assignment["cand_ion"]]
    intensities = [table["ms2_inten"][i] for i in slots] + [1.0]
    pack = dict(
        form_vec=torch.as_tensor(np.stack([utils.formula_to_dense(f) for f in formulas]), dtype=torch.float32).unsqueeze(0),
        ion_vec=torch.tensor([[utils.get_ion_idx(i) for i in ions]]),
        intens=torch.tensor([intensities], dtype=torch.float32),
        types=torch.tensor([[0] * len(slots) + [3]]),
        num_peaks=torch.tensor([len(formulas)]),
        instruments=torch.tensor([utils.get_instr_idx(str(instrument))]),
    )
    fp, _ = encoder(pack)
    return fp[0].float().cpu().numpy(), int(len(slots))


def score_fp_matrix(fp_mat, prob_vec, parent_vec):
    """Compute 5 retrieval similarity metrics between binary (N, 4096) Morgan fp_mat and MIST-4M 4096-bit prob_vec."""
    import numpy as np
    p = np.clip(prob_vec.astype(np.float64), 1e-5, 1.0 - 1e-5)
    p0 = np.clip(parent_vec.astype(np.float64), 1e-5, 1.0 - 1e-5)
    card = fp_mat.sum(axis=1).astype(np.float64)
    dot = fp_mat @ p
    # 1. Probabilistic Tanimoto (continuous Jaccard)
    tanimoto = dot / np.maximum(card + p.sum() - dot, 1e-9)
    # 2. Full 4096-bit Bernoulli Log-Likelihood: sum_i [b_i log(p_i) + (1-b_i) log(1-p_i)]
    # = const + b @ log(p / (1-p))
    logit_p = np.log(p) - np.log1p(-p)
    const_ll = float(np.log1p(-p).sum())
    bernoulli_ll = const_ll + (fp_mat @ logit_p)
    # 3. Full 4096-bit Cosine
    p_norm = max(float(np.linalg.norm(p)), 1e-9)
    cosine_full = dot / np.maximum(np.sqrt(card) * p_norm, 1e-9)
    # 4. Fragment-only Log-Odds Residual: mean over active bits of (logit(p) - logit(p_parent))
    logit_p0 = np.log(p0) - np.log1p(-p0)
    delta_logit = logit_p - logit_p0
    residual_ll = (fp_mat @ delta_logit) / np.maximum(card, 1.0)
    # 5. Bernoulli LL Residual (exact LLR comparing real spectrum vs parent-only formula!)
    const_ll0 = float(np.log1p(-p0).sum())
    llr_full = (const_ll - const_ll0) + (fp_mat @ delta_logit)
    return dict(
        tanimoto=tanimoto,
        bernoulli_ll=bernoulli_ll,
        cosine_full=cosine_full,
        residual_ll=residual_ll,
        llr_full=llr_full,
    )


def z_norm_np(arr):
    import numpy as np
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) < 2:
        return np.zeros_like(arr)
    sd = float(np.std(arr, ddof=1))
    return (arr - float(np.mean(arr))) / sd if sd > 1e-12 else np.zeros_like(arr)


def make_identity_fn():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    cache = {}

    def identify(smi):
        if smi in cache:
            return cache[smi]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            cache[smi] = None
            return None
        Chem.RemoveStereochemistry(mol)
        can = taut.Canonicalize(mol)
        k = Chem.MolToInchiKey(can)[:14]
        if len(k) != 14:
            cache[smi] = None
            return None
        heavy = tuple(sorted(Counter(a.GetSymbol() for a in can.GetAtoms() if a.GetSymbol() != "H").items()))
        cache[smi] = (k, heavy)
        return cache[smi]

    return identify


def pick_primary_scan(scans):
    ions = Counter(r["adduct"] for r in scans)
    def key_fn(r):
        ce = r["collision_energy_ev"] or ()
        return (-ions[r["adduct"]], not bool(ce), abs(float(ce[0]) - 40.0) if ce else 0.0, -len(r["ms2_mzs"]), r["spectrum_id"])
    return min(scans, key=key_fn)


def run_e18057(eligible_mids, utils, encoder, identify):
    import numpy as np
    import pyarrow.parquet as pq
    import torch

    print(f"=== Running E18057 MIST-4M Zero-Exposure ({len(eligible_mids)} molecules) ===", flush=True)
    query_pq = next(p for p in INPUT.rglob("test.parquet") if "e180-nonprotonated-blind" in str(p))
    scans_raw = pq.read_table(query_pq).to_pylist()
    scans_by_mid = defaultdict(list)
    for r in scans_raw:
        if r["adduct"] in SUPPORTED:
            scans_by_mid[r["molecule_id"]].append(r)

    prop_path = next(p for p in INPUT.rglob("los_blind_heavy_proposals.json"))
    proposals_all = json.loads(prop_path.read_bytes())["per_query"]
    formula_arms = ("c34_mass_top5", "catalog_top5", "fiddle_top5")
    formulas_by_mid = {}
    for mid in eligible_mids:
        by_arm = proposals_all[mid]
        formulas_by_mid[mid] = list(dict.fromkeys(
            f for rk in range(5) for arm in formula_arms for f in by_arm[arm][rk:rk + 1]
        ))[:5]

    stock_path = next(p for p in INPUT.rglob("koushik_stock.csv") if "0511-e18057-confirmation" in str(p))
    stock = {}
    with stock_path.open() as f:
        for row in csv.DictReader(f):
            stock[row["molecule_id"]] = [s for s in row["smiles"].split(";") if s]

    cache_npz = next(p for p in INPUT.rglob("*.npz") if "e18057-c34-query-cache" in str(p))
    with np.load(cache_npz, allow_pickle=False) as arrs:
        c34_ids = arrs["molecule_id"].tolist()
        c34_logits = arrs["logits"]
        c34_targets = arrs["target_mass"]
        c34_bits = arrs["selected_raw_bits"]
    q_idx = {mid: i for i, mid in enumerate(c34_ids)}

    chem_path = next(p for p in INPUT.rglob("chem.py") if p.parent.name == "casmi" and "casmi26-v3-models" in str(p))
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    # Load public NP knowledge table & PubChem popularity index for prior-fusion arms!
    np_iks = set()
    for p in INPUT.rglob("*.parquet"):
        if "natural-product-knowledge-table" in str(p):
            try:
                pf = pq.ParquetFile(p)
                ik_cols = [c for c in pf.schema_arrow.names if ("inchikey" in c.lower() or c in ("key", "ik14", "scorer_key"))]
                for ik_col in ik_cols:
                    for v in pq.read_table(p, columns=[ik_col]).column(0).to_pylist():
                        if v and len(str(v)) >= 14:
                            np_iks.add(str(v)[:14])
            except Exception:
                pass
    print(f"Loaded {len(np_iks)} NP IK14 keys from natural-product-knowledge-table", flush=True)

    # Compute MIST-4M posteriors: real_multi (all primary-adduct scans avg), real_single, shift, wrong, parent_only
    posteriors = {}  # (mid, formula) -> dict of arm -> 4096 prob vector
    diag = []
    primary_by_mid = {mid: pick_primary_scan(scans_by_mid[mid]) for mid in eligible_mids if mid in scans_by_mid}
    with torch.inference_mode():
        for mid in sorted(primary_by_mid.keys()):
            obs = primary_by_mid[mid]
            adduct = obs["adduct"]
            ion = utils.ion_remap[adduct]
            precursor = float(obs["precursor_mz"])
            inst = obs["instrument_type"]
            same_ad_scans = [s for s in scans_by_mid[mid] if s["adduct"] == adduct]

            # Wrong donor: nearest precursor_mz within 10 Da, same adduct/instrument/CE (fallback to same adduct/instrument)
            donors_strict = [
                (abs(float(r["precursor_mz"]) - precursor), om, r["spectrum_id"], r)
                for om in primary_by_mid if om != mid for r in scans_by_mid[om]
                if r["adduct"] == adduct and r["instrument_type"] == inst
                and r["collision_energy_ev"] and r["collision_energy_ev"] == obs["collision_energy_ev"]
                and r["ms2_mzs"] != obs["ms2_mzs"] and abs(float(r["precursor_mz"]) - precursor) <= 10.0
            ]
            donors_anyce = [
                (abs(float(r["precursor_mz"]) - precursor), om, r["spectrum_id"], r)
                for om in primary_by_mid if om != mid for r in scans_by_mid[om]
                if r["adduct"] == adduct and r["instrument_type"] == inst
                and r["ms2_mzs"] != obs["ms2_mzs"] and abs(float(r["precursor_mz"]) - precursor) <= 15.0
            ]
            wrong_row = min(donors_strict, key=lambda x: x[:3]) if donors_strict else (min(donors_anyce, key=lambda x: x[:3]) if donors_anyce else None)
            wrong_scan = wrong_row[3] if wrong_row else None
            wrong_gap = float(wrong_row[0]) if wrong_row else None
            wrong_exact_ce = bool(donors_strict)

            for formula in formulas_by_mid[mid]:
                if not utils.has_valid_els(formula):
                    continue
                if abs(utils.formula_mass(formula) + utils.ion_to_mass[ion] - precursor) > max(0.005, precursor * 10e-6):
                    continue
                p_single, n_single = encode_one_scan(obs, precursor, formula, ion, inst, utils, encoder, shift_da=0.0)
                p_shift, n_shift = encode_one_scan(obs, precursor, formula, ion, inst, utils, encoder, shift_da=SHIFT_DA)
                p_parent, n_parent = encode_one_scan(None, precursor, formula, ion, inst, utils, encoder, shift_da=0.0)
                p_wrong, n_wrong = (encode_one_scan(wrong_scan, precursor, formula, ion, inst, utils, encoder, shift_da=0.0)
                                    if wrong_scan is not None else (None, 0))
                # Multi-scan averaging across all same-adduct scans (20/40/60 eV)
                scan_fps = []
                n_multi_frags = 0
                for s_row in same_ad_scans:
                    fp_s, nf_s = encode_one_scan(s_row, float(s_row["precursor_mz"]), formula, ion, inst, utils, encoder, shift_da=0.0)
                    if nf_s > 0:
                        scan_fps.append(fp_s)
                        n_multi_frags += nf_s
                p_multi = np.mean(scan_fps, axis=0) if scan_fps else p_single
                # Multi-scan shift control (same multi-scan averaging with +0.073 Da shift!)
                shift_fps = []
                for s_row in same_ad_scans:
                    fp_sh, nf_sh = encode_one_scan(s_row, float(s_row["precursor_mz"]), formula, ion, inst, utils, encoder, shift_da=SHIFT_DA)
                    if nf_sh > 0:
                        shift_fps.append(fp_sh)
                p_shift_multi = np.mean(shift_fps, axis=0) if shift_fps else p_shift

                posteriors[(mid, formula)] = dict(
                    real_multi=p_multi.astype(np.float32),
                    real_single=p_single.astype(np.float32),
                    shift_multi=p_shift_multi.astype(np.float32),
                    shift_single=p_shift.astype(np.float32),
                    wrong=p_wrong.astype(np.float32) if p_wrong is not None else None,
                    parent_only=p_parent.astype(np.float32),
                )
                diag.append(dict(
                    mid=mid, formula=formula, primary_adduct=adduct, n_scans=len(same_ad_scans),
                    frags_single=n_single, frags_multi=n_multi_frags, frags_shift=n_shift, frags_wrong=n_wrong,
                    wrong_gap_da=wrong_gap, wrong_exact_ce=wrong_exact_ce,
                ))

    print(f"Encoded {len(posteriors)} (mid, formula) pairs across {len({m for m, _ in posteriors})} zero-exposure E18057 queries", flush=True)

    # Read full strict PubChem direct-resolve pool for ONLY needed formulas
    needed_forms = {f for _, f in posteriors}
    resolve_gz = next(p for p in INPUT.rglob("*.gz") if "pubchem-e18057-direct-resolve" in str(p))
    by_formula = defaultdict(list)
    with gzip.open(resolve_gz, "rt", encoding="ascii") as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3 and parts[1] in needed_forms:
                by_formula[parts[1]].append((int(parts[0]), parts[2]))

    # Score full 10 ppm PubChem pool per formula & store top-100 unique identities per (mid, formula, arm)
    f_to_mids = defaultdict(list)
    for mid, form in posteriors:
        f_to_mids[form].append(mid)

    from rdkit import Chem
    per_mid_formula_top = defaultdict(lambda: defaultdict(dict))  # mid -> formula -> arm -> list of top-60 smiles
    per_mid_all_scored = defaultdict(list)  # for direct cross-formula Top-1..25 full-slot reranking!
    # We keep top-60 per (mid, formula, method) so cross-formula round-robin & score-merge are exact!
    total_scored_lits = 0

    for idx_f, (form, rows) in enumerate(sorted(by_formula.items()), 1):
        mids = f_to_mids[form]
        if not rows or not mids:
            continue
        # Extract raw fingerprints once per formula!
        cids, smis, fp4096_list, c34_mat_list, np_flags, cid_priors = [], [], [], [], [], []
        f_mass = None
        for cid, smi in rows:
            props = chem.mol_props(smi)
            if props is None or props[0] != form:
                continue
            if f_mass is None:
                f_mass = float(props[1])
            raw = chem.raw_fingerprint(smi)
            if raw is None or raw[:4096].sum() == 0:
                continue
            cids.append(cid)
            smis.append(smi)
            fp4096_list.append(raw[:4096])
            c34_mat_list.append(raw[c34_bits])
            mol = Chem.MolFromSmiles(smi)
            ik = Chem.MolToInchiKey(mol)[:14] if mol is not None else ""
            np_flags.append(1.0 if ik in np_iks else 0.0)
            cid_priors.append(-math.log1p(cid))
        if not smis:
            continue
        fp_mat = np.asarray(fp4096_list, dtype=np.float32)
        c34_mat = np.asarray(c34_mat_list, dtype=np.float32)
        np_arr = np.asarray(np_flags, dtype=np.float64)
        cid_arr = np.asarray(cid_priors, dtype=np.float64)
        # Pure blind prior combining NP membership + CID popularity (IDENTICAL across real, wrong, shift, parent!)
        z_pop = z_norm_np(2.5 * np_arr + z_norm_np(cid_arr))

        for mid in mids:
            target = float(c34_targets[q_idx[mid]])
            if abs(f_mass - target) > max(0.005, target * 10e-6):
                continue
            total_scored_lits += len(smis)
            c34_sc = c34_mat @ c34_logits[q_idx[mid]]
            z_c34 = z_norm_np(c34_sc)
            # Blind baseline prior (C34 + NP + CID, identical for every arm!)
            z_base_prior = 0.5 * z_c34 + 0.5 * z_pop

            post = posteriors[(mid, form)]
            p_par = post["parent_only"]

            arm_scores = {
                "c34_only": c34_sc,
                "pop_only": z_pop,
                "prior_c34_pop": z_base_prior,
            }
            for view in ("real_multi", "real_single", "shift_multi", "wrong", "parent_only"):
                vec = post[view]
                if vec is None:
                    continue
                ms = score_fp_matrix(fp_mat, vec, p_par)
                for mname in ("tanimoto", "bernoulli_ll", "cosine_full", "residual_ll", "llr_full"):
                    arm_scores[f"{view}__{mname}"] = ms[mname]
                # Prior-fused versions (IDENTICAL prior weight across real/shift/wrong/parent_only!)
                z_tan = z_norm_np(ms["tanimoto"])
                z_bll = z_norm_np(ms["bernoulli_ll"])
                z_llr = z_norm_np(ms["llr_full"])
                arm_scores[f"{view}__pop_plus_tanimoto"] = z_pop + 1.0 * z_tan
                arm_scores[f"{view}__pop_plus_bll"] = z_pop + 1.0 * z_bll
                arm_scores[f"{view}__prior_plus_tanimoto"] = z_base_prior + 1.0 * z_tan
                arm_scores[f"{view}__prior_plus_bll"] = z_base_prior + 1.0 * z_bll
                arm_scores[f"{view}__prior_plus_llr"] = z_base_prior + 1.0 * z_llr

            # Extract top-120 unique metric identities per arm for NH4 (top-50 otherwise)
            is_nh4_mid = primary_by_mid[mid]["adduct"] == "[M+NH4]+"
            for arm_name, sc_arr in arm_scores.items():
                lim = 120 if (is_nh4_mid and arm_name in ("real_multi__tanimoto", "real_multi__bernoulli_ll", "shift_multi__bernoulli_ll", "wrong__bernoulli_ll", "parent_only__bernoulli_ll")) else 50
                k_pre = min(len(sc_arr), max(180, lim * 3))
                top_idx = np.argpartition(-sc_arr, k_pre - 1)[:k_pre]
                top_idx = top_idx[np.lexsort((np.asarray(cids)[top_idx], -sc_arr[top_idx]))]
                uniq_smis = []
                seen_id = set()
                for idx_r in top_idx:
                    smi = smis[int(idx_r)]
                    tid = identify(smi)
                    if tid is None or tid in seen_id:
                        continue
                    seen_id.add(tid)
                    uniq_smis.append((smi, round(float(sc_arr[int(idx_r)]), 5)))
                    if len(uniq_smis) >= lim:
                        break
                per_mid_formula_top[mid][form][arm_name] = uniq_smis

        if idx_f % 20 == 0:
            print(f"E18057 scored {idx_f}/{len(by_formula)} formulas, total_lits={total_scored_lits}", flush=True)

    # Assemble FULL-SLOT Top-1..25 rankings across predicted Top-5 formulas (NOT locked to last 5 slots!)
    # Interleave across feasible formulas in frozen formula order (round-robin deduplicated by metric identity)
    full_slot_orders = {}
    last5_orders = {}
    all_arms = sorted({arm for fdict in per_mid_formula_top.values() for adict in fdict.values() for arm in adict})
    for mid in sorted(per_mid_formula_top.keys()):
        f_seq = [f for f in formulas_by_mid[mid] if f in per_mid_formula_top[mid]]
        full_slot_orders[mid] = {}
        last5_orders[mid] = {}
        st = stock[mid]
        st_head20 = st[:20]
        st_head20_ids = {identify(s) for s in st_head20}
        for arm in all_arms:
            if not any(arm in per_mid_formula_top[mid][f] for f in f_seq):
                continue
            # Full-slot Top-1..25: round-robin across top-5 formulas (all 25 slots open!)
            rr_list = []
            seen_rr = set()
            for depth in range(50):
                if len(rr_list) >= 25:
                    break
                for f in f_seq:
                    lst = per_mid_formula_top[mid][f].get(arm, ())
                    if depth < len(lst):
                        smi = lst[depth][0]
                        tid = identify(smi)
                        if tid is not None and tid not in seen_rr:
                            seen_rr.add(tid)
                            rr_list.append(smi)
                            if len(rr_list) >= 25:
                                break
            full_slot_orders[mid][arm] = rr_list
            # Last-5-slot control (preserve stock[:20], replace only slots 21..25)
            tail5 = []
            seen_t = set(st_head20_ids)
            for smi in rr_list:
                tid = identify(smi)
                if tid is not None and tid not in seen_t:
                    seen_t.add(tid)
                    tail5.append(smi)
                    if len(tail5) >= 5:
                        break
            last5_orders[mid][arm] = (st_head20 + tail5 + [s for s in st[20:] if identify(s) not in seen_t])[:25]

    return dict(
        eligible_count=len(eligible_mids),
        computed_cases=len(full_slot_orders),
        total_scored_literals=total_scored_lits,
        diagnostics=diag,
        per_formula_top={m: {f: {a: [x[0] for x in lst[:25]] for a, lst in ad.items()} for f, ad in fd.items()}
                         for m, fd in per_mid_formula_top.items()},
        per_formula_scores_nh4={m: {f: {a: lst[:120] for a, lst in ad.items() if a in ("real_multi__tanimoto", "real_multi__bernoulli_ll", "real_multi__prior_plus_bll", "shift_multi__bernoulli_ll", "wrong__bernoulli_ll", "parent_only__bernoulli_ll", "pop_only", "c34_only")}
                                    for f, ad in fd.items()}
                                for m, fd in per_mid_formula_top.items() if primary_by_mid[m]["adduct"] == "[M+NH4]+"},
        full_slot_top25=full_slot_orders,
        last5_top25=last5_orders,
        stock={m: stock[m] for m in full_slot_orders},
    )


def run_mb110(eligible_mids, utils, encoder, identify):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from rdkit import Chem
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    print(f"=== Running MB110 MIST-4M Zero-Exposure ({len(eligible_mids)} molecules) ===", flush=True)
    plan_path = next(p for p in INPUT.rglob("mb110_mist_aug_plan.json"))
    plan = json.loads(plan_path.read_bytes())
    query_pq = next(p for p in INPUT.rglob("test.parquet") if "mb110-native-ce-query" in str(p))
    rows = pq.read_table(query_pq).to_pylist()
    by_sid = {r["spectrum_id"]: r for r in rows}

    stock_path = next(p for p in INPUT.rglob("koushik_stock.csv") if "0511-mb110-native-top5" in str(p))
    stock = {}
    with stock_path.open() as f:
        for row in csv.DictReader(f):
            stock[row["molecule_id"]] = [s for s in row["smiles"].split(";") if s]

    res_pq = next(p for p in INPUT.rglob("*.parquet") if "mb110-c34-normalized-reservoir" in str(p))
    res_tbl = pq.read_table(res_pq, columns=["molecule_id", "rank", "smiles", "c34_score"])
    res_by_mid = defaultdict(list)
    for m, rk, smi, sc in zip(
        res_tbl.column("molecule_id").to_pylist(),
        res_tbl.column("rank").to_pylist(),
        res_tbl.column("smiles").to_pylist(),
        res_tbl.column("c34_score").to_pylist(),
    ):
        if m in eligible_mids:
            res_by_mid[m].append((int(rk), smi, float(sc)))

    morgan = GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    elig_set = sorted(set(eligible_mids) & set(plan.keys()))

    # Encode MIST-4M posteriors for all feasible top-5 formulas per zero-exposure MB110 molecule
    posteriors = {}
    diag = []
    with torch.inference_mode():
        for mid in elig_set:
            pinfo = plan[mid]
            obs = by_sid[pinfo["spectrum_id"]]
            precursor = float(obs["precursor_mz"])
            inst = obs["instrument_type"]
            ion = utils.ion_remap[obs["adduct"]]
            wsid = pinfo.get("wrong_spectrum_id")
            wrong_scan = by_sid.get(wsid) if wsid else None
            if wrong_scan is None:
                # Fallback: nearest precursor within 10 Da among other eligible MB110 molecules
                cands_w = [
                    (abs(float(by_sid[plan[om]["spectrum_id"]]["precursor_mz"]) - precursor), om, by_sid[plan[om]["spectrum_id"]])
                    for om in elig_set if om != mid
                    and abs(float(by_sid[plan[om]["spectrum_id"]]["precursor_mz"]) - precursor) <= 10.0
                ]
                if cands_w:
                    wrong_scan = min(cands_w, key=lambda x: x[:2])[2]
            shift_da = float(pinfo.get("fixed_shift") or SHIFT_DA)
            for formula in pinfo["formulas"]:
                if not utils.has_valid_els(formula):
                    continue
                if abs(utils.formula_mass(formula) + utils.ion_to_mass[ion] - precursor) > max(0.005, precursor * 10e-6):
                    continue
                p_real, n_real = encode_one_scan(obs, precursor, formula, ion, inst, utils, encoder, shift_da=0.0)
                p_shift, n_shift = encode_one_scan(obs, precursor, formula, ion, inst, utils, encoder, shift_da=shift_da)
                p_parent, _ = encode_one_scan(None, precursor, formula, ion, inst, utils, encoder, shift_da=0.0)
                p_wrong, n_wrong = (encode_one_scan(wrong_scan, precursor, formula, ion, inst, utils, encoder, shift_da=0.0)
                                    if wrong_scan is not None else (None, 0))
                posteriors[(mid, formula)] = dict(
                    real=p_real.astype(np.float32), shift=p_shift.astype(np.float32),
                    wrong=p_wrong.astype(np.float32) if p_wrong is not None else None,
                    parent_only=p_parent.astype(np.float32),
                )
                diag.append(dict(mid=mid, formula=formula, frags_real=n_real, frags_shift=n_shift, frags_wrong=n_wrong))

    print(f"MB110 encoded {len(posteriors)} (mid, formula) pairs across {len(elig_set)} zero-exposure queries", flush=True)

    full_slot_top25 = {}
    last5_top25 = {}
    for mid in elig_set:
        items = sorted(res_by_mid.get(mid, []), key=lambda x: x[0])
        if not items:
            continue
        f_seq = [f for f in plan[mid]["formulas"] if (mid, f) in posteriors]
        if not f_seq:
            continue
        # Group reservoir candidates by formula & compute 4096-bit Morgan FP
        by_f = defaultdict(list)
        for rk, smi, c34_sc in items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            f = CalcMolFormula(mol)
            if f in f_seq:
                fp = morgan.GetFingerprintAsNumPy(mol).astype(np.float32)
                if fp.sum() > 0:
                    by_f[f].append((rk, smi, c34_sc, fp))

        per_f_orders = defaultdict(dict)
        for f in f_seq:
            rows_f = by_f.get(f, [])
            if not rows_f:
                continue
            rks = np.array([x[0] for x in rows_f], dtype=np.int32)
            smis = [x[1] for x in rows_f]
            c34_sc = np.array([x[2] for x in rows_f], dtype=np.float64)
            fp_mat = np.stack([x[3] for x in rows_f])
            z_c34 = z_norm_np(c34_sc)
            rrf_c34 = 1.0 / (60.0 + np.arange(1, len(rks) + 1))

            post = posteriors[(mid, f)]
            p_par = post["parent_only"]
            arm_sc = {"c34_deep": c34_sc}
            for view in ("real", "shift", "wrong", "parent_only"):
                vec = post[view]
                if vec is None:
                    continue
                ms = score_fp_matrix(fp_mat, vec, p_par)
                for mname in ("tanimoto", "bernoulli_ll", "cosine_full", "llr_full"):
                    arm_sc[f"{view}__{mname}"] = ms[mname]
                # Fused C34 + MIST-4M (RRF & z-fusion, identical C34 weight across all views!)
                for mname in ("tanimoto", "bernoulli_ll"):
                    ord_m = np.lexsort((rks, -ms[mname]))
                    rank_m = np.empty(len(rks), dtype=np.float64)
                    rank_m[ord_m] = np.arange(1, len(rks) + 1)
                    arm_sc[f"{view}__rrf_c34_{mname}"] = rrf_c34 + 1.0 / (60.0 + rank_m)
                    arm_sc[f"{view}__zfuse_c34_{mname}"] = z_c34 + 0.7 * z_norm_np(ms[mname])

            for aname, sc_v in arm_sc.items():
                ord_i = np.lexsort((rks, -sc_v))
                per_f_orders[f][aname] = [smis[int(i)] for i in ord_i[:35]]

        # Interleave across top-5 formulas for full-slot Top-1..25 (AND stock-preserved last5)
        st = stock[mid]
        st_head20 = st[:20]
        st_head20_ids = {identify(s) for s in st_head20}
        arms_here = sorted({a for d in per_f_orders.values() for a in d})
        full_slot_top25[mid] = {}
        last5_top25[mid] = {}
        for arm in arms_here:
            rr_list, seen = [], set()
            for depth in range(35):
                if len(rr_list) >= 25:
                    break
                for f in f_seq:
                    lst = per_f_orders.get(f, {}).get(arm, ())
                    if depth < len(lst):
                        smi = lst[depth]
                        tid = identify(smi)
                        if tid is not None and tid not in seen:
                            seen.add(tid)
                            rr_list.append(smi)
                            if len(rr_list) >= 25:
                                break
            full_slot_top25[mid][arm] = rr_list
            tail5, seen_t = [], set(st_head20_ids)
            for smi in rr_list:
                tid = identify(smi)
                if tid is not None and tid not in seen_t:
                    seen_t.add(tid)
                    tail5.append(smi)
                    if len(tail5) >= 5:
                        break
            last5_top25[mid][arm] = (st_head20 + tail5 + [s for s in st[20:] if identify(s) not in seen_t])[:25]

    return dict(
        eligible_count=len(elig_set),
        computed_cases=len(full_slot_top25),
        diagnostics=diag,
        full_slot_top25=full_slot_top25,
        last5_top25=last5_top25,
        stock={m: stock[m] for m in full_slot_top25},
    )


def main():
    t0 = time.time()
    if any(INPUT.rglob("labels.parquet")):
        raise RuntimeError("SECURITY VIOLATION: labels.parquet must NEVER be mounted in D1 blind inference!")
    bootstrap_metric_rdkit()
    import torch
    from rdkit import rdBase
    torch.set_num_threads(4)
    print("Metric RDKit:", rdBase.rdkitVersion, flush=True)

    # Read STRICT zero-exposure eligibility list from jiyujia/enveda-075-mist-aug-catalog-overlap/2!
    ov_path = next(p for p in INPUT.rglob("mist_aug_4m_overlap.json"))
    ov = json.loads(ov_path.read_bytes())
    if ov["status"] != "scored" or not ov.get("strict_eligibility_exported") or ov.get("held_labels_exported"):
        raise ValueError(f"Invalid catalog overlap audit: {ov}")
    elig_path = ov_path.with_name("mist_aug_4m_eligible.json")
    if hashlib.sha256(elig_path.read_bytes()).hexdigest() != ov["eligible_sha256"]:
        raise ValueError("Eligible JSON SHA256 mismatch!")
    eligible = json.loads(elig_path.read_bytes())
    print("Strict zero-exposure counts:", {k: len(v) for k, v in eligible.items()}, flush=True)

    identify = make_identity_fn()
    with tempfile.TemporaryDirectory() as scratch:
        utils, encoder = load_mist4m(Path(scratch))
        e18057_res = run_e18057(eligible["e18057"], utils, encoder, identify) if eligible.get("e18057") else {"eligible_count": 0}
        mb110_res = run_mb110(eligible["mb110"], utils, encoder, identify) if eligible.get("mb110") else {"eligible_count": 0}

    payload = dict(
        status="COMPLETE_BLIND",
        labels_mounted=False,
        overlap_sha256=hashlib.sha256(ov_path.read_bytes()).hexdigest(),
        eligible_sha256=ov["eligible_sha256"],
        catalog_panels=ov["panels"],
        model_sha256=MODEL_WEIGHT_PIN,
        e18057=e18057_res,
        mb110=mb110_res,
    )
    out_gz = OUTPUT / "d1_mist4m_blind_orders.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"), allow_nan=False)

    seal = dict(
        status="COMPLETE",
        labels_mounted=False,
        elapsed_seconds=round(time.time() - t0, 1),
        overlap_sha256=payload["overlap_sha256"],
        eligible_sha256=payload["eligible_sha256"],
        catalog_panels=ov["panels"],
        e18057_zero_exposure=e18057_res.get("eligible_count", 0),
        e18057_computed=e18057_res.get("computed_cases", 0),
        mb110_zero_exposure=mb110_res.get("eligible_count", 0),
        mb110_computed=mb110_res.get("computed_cases", 0),
        orders_bytes=out_gz.stat().st_size,
        orders_sha256=hashlib.sha256(out_gz.read_bytes()).hexdigest(),
    )
    (OUTPUT / "d1_mist4m_blind_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    print("D1 Blind Seal:", json.dumps(seal, indent=2), flush=True)


if __name__ == "__main__":
    main()
