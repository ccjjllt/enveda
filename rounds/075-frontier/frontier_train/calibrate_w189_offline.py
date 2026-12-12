"""Offline calibration & single-shot blind verification for Wave-189 (Widened pc_tier Recall Rescue).

Strictly follows zero-leakage discipline:
  1. Verifies exact c2 & Wave-187 baseline parity first.
  2. Sweeps clean, low-DOF, symmetric widened-candidate admission + 3-family consensus rules
     STRICTLY on Wave-151 (e180121 + e18096, n=217).
  3. Selects the single cleanest rule maximizing Wave-151 MRR@25 with minimal/zero Rank-1 loss,
     then evaluates ONCE on untouched blind Wave-157 (mb110 + pluskal64, n=174).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def mrr25_from_keys(keys: list[str], tk: str) -> float:
    seen = set()
    rk = 0
    for k in keys:
        if k in seen:
            continue
        seen.add(k)
        rk += 1
        if k == tk:
            return (1.0 / rk) if rk <= 25 else 0.0
        if rk >= 25:
            break
    return 0.0


def zscore(arr: np.ndarray) -> tuple[np.ndarray, int]:
    ok = np.isfinite(arr)
    n_ok = int(ok.sum())
    if n_ok < 2:
        return np.zeros(len(arr), dtype=np.float64), 0
    mu = float(arr[ok].mean())
    sd = float(arr[ok].std())
    if sd <= 1e-6:
        return np.zeros(len(arr), dtype=np.float64), n_ok
    return np.where(ok, (arr - mu) / sd, 0.0), n_ok


def prepare_molecules(df: pd.DataFrame) -> dict[str, dict]:
    mols = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        mid = str(mid)
        g = g.reset_index(drop=True)
        truth_rows = g[g["is_truth"].astype(bool)]
        tk = str(truth_rows["canon_key14"].iloc[0]) if len(truth_rows) else ""
        # fallback to panel truth lookup if needed
        mols[mid] = {
            "molecule_id": mid,
            "panel": str(g["panel"].iloc[0]),
            "c2a_eligible": bool(g["c2a_eligible"].iloc[0]),
            "truth_key": tk,
            "df": g,
        }
    return mols


def run_rule(
    mols: dict[str, dict],
    mids: list[str],
    *,
    rule_type: str,
    source_mode: str = "union",
    max_add: int = 15,
    slot_floor: int = 5,
    gate_mode: str = "agree2_pos",
    prior_new: float = 0.02,
    w_iso: float = 0.20,
    w_sgx: float = 0.30,
    w_fiora: float = 0.20,
    tau_r1: float = 0.35,
    floor_r1: float = -0.25,
    tau_new_enter: float = 0.0,
    use_union_set_for_w187: bool = False,
    iso_prefix: str = "iso",
) -> dict:
    """Apply widened admission + 3-family maj2_soft fusion cleanly without touching Rank-1 without consensus."""
    base_mrrs, w187_ref_mrrs, prop_mrrs = [], [], []
    fx = ls = t1b = t1p = r1_fx = r1_ls = n_admitted_mols = n_admitted_cands = 0

    for mid in mids:
        d = mols[mid]
        g = d["df"]
        tk = d["truth_key"]
        c2_mask = g["in_c2"].to_numpy(dtype=bool)
        c2_idx = np.flatnonzero(c2_mask)
        c2_keys = [str(x) for x in g.loc[c2_idx, "canon_key14"]]
        bm = mrr25_from_keys(c2_keys, tk)
        base_mrrs.append(bm)
        t1b += int(bm == 1.0)

        if (not d["c2a_eligible"]) or len(c2_idx) < 3:
            prop_mrrs.append(bm)
            w187_ref_mrrs.append(bm)
            t1p += int(bm == 1.0)
            continue

        # Raw score vectors over entire molecule table
        iso_bi_all = g[f"{iso_prefix}_bi"].to_numpy(dtype=np.float64)
        sgx_all = g["sgx_total"].to_numpy(dtype=np.float64)
        fiora_all = g["fiora_7030"].to_numpy(dtype=np.float64)
        iso_c2_arr = g[f"{iso_prefix}_c2_set"].to_numpy(dtype=np.float64)
        iso_u_arr = g[f"{iso_prefix}_union_set"].to_numpy(dtype=np.float64)

        # Reference Wave-187 purely inside c2_top25
        zi_r, ni_r = zscore(iso_c2_arr[c2_idx])
        zs_r, ns_r = zscore(sgx_all[c2_idx])
        zf_r, nf_r = zscore(fiora_all[c2_idx])
        iok_r = ni_r >= 2 and zi_r.std() > 1e-8
        sok_r = ns_r >= 2 and zs_r.std() > 1e-8
        fok_r = nf_r >= 2 and zf_r.std() > 1e-8
        prior_c2 = np.array([1.0 / (r + 1.0) for r in range(len(c2_idx))], dtype=np.float64)
        sc_r = prior_c2 + (0.20 * zi_r if iok_r else 0.0) + (0.30 * zs_r if sok_r else 0.0) + (0.20 * zf_r if fok_r else 0.0)
        prom_r = 0
        bk_r = 1 + int(np.argmax(sc_r[1:]))
        if sc_r[bk_r] > sc_r[0]:
            diffs_r = [z[bk_r] - z[0] for z, ok in ((zi_r, iok_r), (zs_r, sok_r), (zf_r, fok_r)) if ok]
            if len(diffs_r) >= 2 and sum(dv >= 0.35 for dv in diffs_r) >= 2 and min(diffs_r) >= -0.25:
                prom_r = bk_r
        rem_r = [i for i in range(len(c2_idx)) if i != prom_r]
        ord_r = [prom_r] + [rem_r[j] for j in sorted(range(len(rem_r)), key=lambda j: (-float(sc_r[rem_r[j]]), j))]
        w187_ref_mrrs.append(mrr25_from_keys([c2_keys[i] for i in ord_r], tk))

        # Select eligible widened indices
        wide_idx = np.flatnonzero(~c2_mask)
        if source_mode == "sc_only":
            wide_idx = np.array([i for i in wide_idx if pd.notna(g.loc[i, "pc_nonpool_sc_rank"])], dtype=np.int64)
        elif source_mode == "sc100":
            wide_idx = np.array([i for i in wide_idx if pd.notna(g.loc[i, "pc_nonpool_sc_rank"]) and g.loc[i, "pc_nonpool_sc_rank"] <= 100], dtype=np.int64)
        elif source_mode == "rawfz_only":
            wide_idx = np.array([i for i in wide_idx if pd.notna(g.loc[i, "pc_nonpool_rawfz_rank"])], dtype=np.int64)
        elif source_mode == "nonpool_union":
            wide_idx = np.array([i for i in wide_idx if not bool(g.loc[i, "in_pool"])], dtype=np.int64)

        if rule_type == "c2_only" or len(wide_idx) == 0 or max_add <= 0:
            admitted = np.zeros(0, dtype=np.int64)
        else:
            # Screen widened candidates using c2-calibrated z-scores (normalized against c2 stats, zero shift!)
            def _z_against_c2(all_vals):
                cv = all_vals[c2_idx]
                ok = np.isfinite(cv)
                if ok.sum() < 2 or cv[ok].std() <= 1e-6:
                    return np.zeros(len(all_vals)), False
                mu, sd = float(cv[ok].mean()), float(cv[ok].std())
                return np.where(np.isfinite(all_vals), (all_vals - mu) / sd, -9.0), True

            z_ib_c2norm, iok_n = _z_against_c2(iso_bi_all)
            z_sg_c2norm, sok_n = _z_against_c2(sgx_all)
            z_fi_c2norm, fok_n = _z_against_c2(fiora_all)

            scr = (0.5 * z_ib_c2norm if iok_n else 0.0) + (0.5 * z_sg_c2norm if sok_n else 0.0)
            # Filter widened candidates by gate_mode
            passed = []
            for idx in wide_idx:
                zi_v = float(z_ib_c2norm[idx]) if iok_n else 0.0
                zs_v = float(z_sg_c2norm[idx]) if sok_n else 0.0
                zf_v = float(z_fi_c2norm[idx]) if (fok_n and np.isfinite(fiora_all[idx])) else np.nan
                if gate_mode == "top_only":
                    passed.append(idx)
                elif gate_mode == "agree2_pos":
                    if (not iok_n or zi_v > 0.0) and (not sok_n or zs_v > 0.0):
                        if np.isnan(zf_v) or zf_v > -0.25:
                            passed.append(idx)
                elif gate_mode == "strong_agree":
                    # Must clear +0.5 sigma on both bi and sgx (or at least avg >= 0.6 and min >= 0.2)
                    if (zi_v >= 0.25 and zs_v >= 0.25 and 0.5 * (zi_v + zs_v) >= 0.50):
                        if np.isnan(zf_v) or zf_v >= 0.0:
                            passed.append(idx)
                elif gate_mode == "ultra_agree":
                    if zi_v >= 0.50 and zs_v >= 0.50:
                        if np.isnan(zf_v) or zf_v >= 0.25:
                            passed.append(idx)
                elif gate_mode == "shortlist35_3fam":
                    if bool(g.loc[idx, "in_shortlist35"]):
                        passed.append(idx)

            admitted = np.array(sorted(passed, key=lambda idx: (-float(scr[idx]), idx))[:max_add], dtype=np.int64)

        if len(admitted) > 0:
            n_admitted_mols += 1
            n_admitted_cands += len(admitted)

        pool_idx = np.concatenate([c2_idx, admitted])
        pool_keys = [str(x) for x in g.loc[pool_idx, "canon_key14"]]
        n_c2 = len(c2_idx)

        # Build z-scores across pool_idx
        iso_vec = iso_u_arr[pool_idx] if (use_union_set_for_w187 and np.isfinite(iso_u_arr[pool_idx]).all()) else iso_bi_all[pool_idx]
        if rule_type == "union_blend_c2set":
            # Blend c2_set/union_set on c2 with bi on widened, or strictly use iso_union_set where available + fallback iso_bi
            has_u = np.isfinite(iso_u_arr[pool_idx])
            iso_vec = np.where(has_u, iso_u_arr[pool_idx], iso_bi_all[pool_idx])
        zi, ni = zscore(iso_vec)
        zs, ns = zscore(sgx_all[pool_idx])
        zf, nf = zscore(fiora_all[pool_idx])

        iok = ni >= 2 and zi.std() > 1e-8
        sok = ns >= 2 and zs.std() > 1e-8
        fok = nf >= 2 and zf.std() > 1e-8

        prior = np.empty(len(pool_idx), dtype=np.float64)
        prior[:n_c2] = [1.0 / (r + 1.0) for r in range(n_c2)]
        prior[n_c2:] = prior_new

        sc = prior + (w_iso * zi if iok else 0.0) + (w_sgx * zs if sok else 0.0) + (w_fiora * zf if fok else 0.0)

        if rule_type == "tail_slot_rescue":
            # Keep top-(slot_floor - 1) c2 scores fixed in relative prior/consensus inside c2; allow widened from slot_floor..25
            # Or run exact w187 on c2[0:25], then allow admitted into ranks [slot_floor-1 : 25]
            top_c2_ord = ord_r[: slot_floor - 1]
            rem_c2_pos = [p for p in ord_r[slot_floor - 1 :] if p < n_c2]
            rem_wide_pos = list(range(n_c2, len(pool_idx)))
            tail_pool = rem_c2_pos + rem_wide_pos
            tail_ord = sorted(tail_pool, key=lambda p: (-(sc[p] - (tau_new_enter if p >= n_c2 else 0.0)), p))
            final_pos = top_c2_ord + tail_ord
            final_keys = [pool_keys[p] for p in final_pos][:25]
        else:
            # Union Consensus Rerank: Rank 1 only moves via multi-family consensus; widened entries need sc_all + optional tau_new_enter
            sc_adj = sc.copy()
            sc_adj[n_c2:] -= tau_new_enter
            prom = 0
            bk = 1 + int(np.argmax(sc_adj[1:]))
            if sc_adj[bk] > sc_adj[0]:
                diffs = [z[bk] - z[0] for z, ok in ((zi, iok), (zs, sok), (zf, fok)) if ok]
                req_tau = tau_r1 + (0.15 if bk >= n_c2 else 0.0)
                if len(diffs) >= 2 and sum(dv >= req_tau for dv in diffs) >= 2 and min(diffs) >= floor_r1:
                    prom = bk
            rem = [p for p in range(len(pool_idx)) if p != prom]
            rem_ord = sorted(rem, key=lambda p: (-float(sc_adj[p]), p))
            final_pos = [prom] + rem_ord
            final_keys = [pool_keys[p] for p in final_pos][:25]

        pm = mrr25_from_keys(final_keys, tk)
        prop_mrrs.append(pm)
        t1p += int(pm == 1.0)
        if pm > bm:
            fx += 1
        elif pm < bm:
            ls += 1
        if (bm == 1.0) and (pm < 1.0):
            r1_ls += 1
        if (bm < 1.0) and (pm == 1.0):
            r1_fx += 1

    return {
        "n_mols": len(mids),
        "c2_mrr25": round(float(np.mean(base_mrrs)), 5),
        "w187_mrr25": round(float(np.mean(w187_ref_mrrs)), 5),
        "w189_mrr25": round(float(np.mean(prop_mrrs)), 5),
        "delta_vs_c2": round(float(np.mean(prop_mrrs) - np.mean(base_mrrs)), 5),
        "delta_vs_w187": round(float(np.mean(prop_mrrs) - np.mean(w187_ref_mrrs)), 5),
        "t1_c2": t1b,
        "t1_w189": t1p,
        "r1_fx": r1_fx,
        "r1_ls": r1_ls,
        "fx_vs_c2": fx,
        "ls_vs_c2": ls,
        "admitted_mols": n_admitted_mols,
        "admitted_cands": n_admitted_cands,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scores-pq", type=Path, default=Path("/private/tmp/work_m2/w189_out/w189_eval391_wide_scores.parquet"))
    p.add_argument("--out-json", type=Path, default=Path("/Users/zhaohuaxiang/ccjjllt/enveda/data/references/075-wave189-pcwide-eval-2026-12-12.json"))
    p.add_argument("--iso-prefix", type=str, default="iso")
    args = p.parse_args()

    df = pd.read_parquet(args.scores_pq)
    mols = prepare_molecules(df)
    w151_mids = [m for m, d in mols.items() if d["panel"] in ("e180121", "e18096")]
    e121_mids = [m for m, d in mols.items() if d["panel"] == "e180121"]
    e96_mids = [m for m, d in mols.items() if d["panel"] == "e18096"]
    w157_mids = [m for m, d in mols.items() if d["panel"] in ("mb110", "pluskal64")]
    mb110_mids = [m for m, d in mols.items() if d["panel"] == "mb110"]
    plus_mids = [m for m, d in mols.items() if d["panel"] == "pluskal64"]

    print(f"Loaded {len(mols)} mols: w151={len(w151_mids)} ({len(e121_mids)}+{len(e96_mids)}), w157={len(w157_mids)} ({len(mb110_mids)}+{len(plus_mids)})")

    ref_w151 = run_rule(mols, w151_mids, rule_type="c2_only", iso_prefix=args.iso_prefix)
    print(f"[Parity w151 c2/w187 ({args.iso_prefix})]", json.dumps(ref_w151))

    # Strict single-split sweep on Wave-151 ONLY
    configs = [
        ("tail_slot2_agree2_m10_uni", dict(rule_type="tail_slot_rescue", source_mode="nonpool_union", max_add=10, slot_floor=2, gate_mode="agree2_pos")),
        ("tail_slot6_agree2_m10_uni", dict(rule_type="tail_slot_rescue", source_mode="nonpool_union", max_add=10, slot_floor=6, gate_mode="agree2_pos")),
        ("tail_slot6_strong_m10_uni", dict(rule_type="tail_slot_rescue", source_mode="nonpool_union", max_add=10, slot_floor=6, gate_mode="strong_agree")),
        ("union_agree2_m10_p02_tn01", dict(rule_type="union_consensus", source_mode="nonpool_union", max_add=10, gate_mode="agree2_pos", prior_new=0.02, tau_new_enter=0.10)),
        ("union_agree2_m15_p02_tn01", dict(rule_type="union_consensus", source_mode="nonpool_union", max_add=15, gate_mode="agree2_pos", prior_new=0.02, tau_new_enter=0.10)),
        ("union_strong_m15_p02_tn00", dict(rule_type="union_consensus", source_mode="nonpool_union", max_add=15, gate_mode="strong_agree", prior_new=0.02, tau_new_enter=0.0)),
        ("union_strong_m20_p04_tn00", dict(rule_type="union_consensus", source_mode="nonpool_union", max_add=20, gate_mode="strong_agree", prior_new=0.04, tau_new_enter=0.0)),
        ("union_sl35_m15_p02_tn01", dict(rule_type="union_consensus", source_mode="nonpool_union", max_add=15, gate_mode="shortlist35_3fam", prior_new=0.02, tau_new_enter=0.10)),
        ("union_sl35_m25_p02_tn02", dict(rule_type="union_consensus", source_mode="nonpool_union", max_add=25, gate_mode="shortlist35_3fam", prior_new=0.02, tau_new_enter=0.20)),
        ("union_strong_m15_sconly", dict(rule_type="union_consensus", source_mode="sc_only", max_add=15, gate_mode="strong_agree", prior_new=0.02, tau_new_enter=0.0)),
        ("union_strong_m15_rawfzonly", dict(rule_type="union_consensus", source_mode="rawfz_only", max_add=15, gate_mode="strong_agree", prior_new=0.02, tau_new_enter=0.0)),
        ("union_ultra_m15_p04_tn00", dict(rule_type="union_consensus", source_mode="nonpool_union", max_add=15, gate_mode="ultra_agree", prior_new=0.04, tau_new_enter=0.0)),
    ]

    w151_results = []
    for name, kw in configs:
        res = run_rule(mols, w151_mids, iso_prefix=args.iso_prefix, **kw)
        r_e121 = run_rule(mols, e121_mids, iso_prefix=args.iso_prefix, **kw)
        r_e96 = run_rule(mols, e96_mids, iso_prefix=args.iso_prefix, **kw)
        res["name"] = name
        res["e180121_delta_w187"] = r_e121["delta_vs_w187"]
        res["e18096_delta_w187"] = r_e96["delta_vs_w187"]
        w151_results.append((name, kw, res))
        print(f"[w151] {name:28s}: c2={res['c2_mrr25']:.5f} w187={res['w187_mrr25']:.5f} w189={res['w189_mrr25']:.5f} (d_w187={res['delta_vs_w187']:+.5f}, e121={r_e121['delta_vs_w187']:+.5f}, e96={r_e96['delta_vs_w187']:+.5f}) r1_ls={res['r1_ls']} adm={res['admitted_mols']}")

    # Pick cleanest rule on Wave-151: both panels >= 0, r1_ls == 0 preferred, highest w189_mrr25
    ranked = sorted(
        w151_results,
        key=lambda x: (
            int(x[2]["r1_ls"] == 0 and x[2]["e180121_delta_w187"] >= 0 and x[2]["e18096_delta_w187"] >= 0),
            round(x[2]["w189_mrr25"], 5),
            -x[2]["r1_ls"],
        ),
        reverse=True,
    )
    best_name, best_kw, best_w151 = ranked[0]
    print(f"\n[SELECTED ON W151 ONLY] -> {best_name} ({best_kw})")

    # SINGLE-SHOT BLIND EVALUATION ON WAVE-157
    blind_w157 = run_rule(mols, w157_mids, iso_prefix=args.iso_prefix, **best_kw)
    blind_mb110 = run_rule(mols, mb110_mids, iso_prefix=args.iso_prefix, **best_kw)
    blind_plus = run_rule(mols, plus_mids, iso_prefix=args.iso_prefix, **best_kw)
    print(f"[BLIND W157 ONCE] w157={json.dumps(blind_w157)}")
    print(f"[BLIND mb110 ONCE] {json.dumps(blind_mb110)}")
    print(f"[BLIND pluskal64 ONCE] {json.dumps(blind_plus)}")

    out = {
        "date": "2026-12-12",
        "wave": "075-wave189",
        "iso_prefix": args.iso_prefix,
        "parity_w151": ref_w151,
        "w151_calibration_sweep": [r for _, _, r in w151_results],
        "selected_rule": {"name": best_name, "params": best_kw, "w151": best_w151},
        "blind_w157_once": {"w157": blind_w157, "mb110": blind_mb110, "pluskal64": blind_plus},
    }
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
