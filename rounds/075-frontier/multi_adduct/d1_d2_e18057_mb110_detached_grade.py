#!/usr/bin/env python3
"""Detached independent grader on jiyujia CPU for:
1) E18057 D2b (15 [M+NH4]+ pseudo-[M+H]+ multi-CE + RR8) & D2a (3 [M+Na]+)
2) E18057 D2c (57 queries zero-shot physicochemical ionization compatibility + IVW neutral mass)
3) E18057 & MB110 D1 (Zero-Exposure MIST-4M full-slot Top-1..25 reranking + MIST-4M x D2b joint rescue!)
"""

import base64
import gzip
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")

# Optional base85 payloads injected at package time (produced by blind GPU/CPU runs, ZERO labels inside!)
E18057_D2AB_SCORES_B85 = "__OPTIONAL_D2AB_SCORES_B85__"
D2C_MODEL_B85 = "__OPTIONAL_D2C_MODEL_B85__"
RUN_D1 = "__RUN_D1__" == "YES"
RUN_D2 = "__RUN_D2__" == "YES"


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


def rr25(rk):
    return 1.0 / rk if 0 < rk <= 25 else 0.0


def z_norm(vals):
    ok = [v is not None and isinstance(v, (int, float)) and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    if len(xs) < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
    if sd <= 1e-12:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]


def eval_ranks(rows, col):
    n = len(rows)
    if not n:
        return {"n": 0}
    rks = [r[col] for r in rows]
    return dict(
        n=n, mrr25=float(sum(rr25(r) for r in rks) / n),
        top1=int(sum(r == 1 for r in rks)),
        top5=int(sum(0 < r <= 5 for r in rks)),
        top25=int(sum(0 < r <= 25 for r in rks)),
        top100=int(sum(0 < r <= 100 for r in rks)),
    )


def paired_scaffold_ci(rows, col_a, col_b, seed=20261201, n_boot=4000):
    import numpy as np
    if not rows:
        return {"n": 0}
    by_scaf = defaultdict(list)
    for r in rows:
        by_scaf[r["scaffold"]].append(rr25(r[col_a]) - rr25(r[col_b]))
    scafs = sorted(by_scaf.keys())
    deltas = [rr25(r[col_a]) - rr25(r[col_b]) for r in rows]
    sums = np.array([sum(by_scaf[s]) for s in scafs], dtype=np.float64)
    cnts = np.array([len(by_scaf[s]) for s in scafs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scafs), size=(n_boot, len(scafs)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    return dict(
        n=len(rows), unique_scaffolds=len(scafs),
        delta_mrr25=float(sum(deltas) / len(rows)),
        ci95_scaffold=[float(lo), float(hi)],
        improved=int(sum(d > 1e-12 for d in deltas)),
        worsened=int(sum(d < -1e-12 for d in deltas)),
        top1_delta=int(sum(r[col_a] == 1 for r in rows) - sum(r[col_b] == 1 for r in rows)),
        top5_delta=int(sum(0 < r[col_a] <= 5 for r in rows) - sum(0 < r[col_b] <= 5 for r in rows)),
        top25_delta=int(sum(0 < r[col_a] <= 25 for r in rows) - sum(0 < r[col_b] <= 25 for r in rows)),
    )


def rank_of_smis(smis, truth_id, identify):
    for i, s in enumerate(smis, 1):
        if identify(s) == truth_id:
            return i
    return 0


def hard_physics_penalty(feats, adduct):
    n_o, n_n, hbd, dehyd = feats[20], feats[21], feats[24], feats[28]
    has_acidic, has_basic_n, ox_coord = feats[31], feats[32], feats[33]
    if adduct == "[M-H2O+H]+":
        if n_o < 1: return -5.0
        if dehyd < 1: return -1.5
        return 0.3 * min(dehyd, 4)
    if adduct == "[M-2H2O+H]+":
        if n_o < 2: return -5.0
        if dehyd < 2: return -2.0
        return 0.35 * min(dehyd, 5)
    if adduct == "[M-H]-":
        if hbd < 1: return -4.0
        if has_acidic: return 1.0 + 0.3 * (feats[0] + feats[1] + 0.5 * feats[2])
        if has_basic_n and not has_acidic: return -1.2
        return -0.3
    if adduct == "[M-H2O-H]-":
        if n_o < 1 or hbd < 1: return -4.0
        return (0.6 if has_acidic else -0.3) + (0.4 if dehyd >= 1 else -1.5)
    if adduct in ("[M+CH2O2-H]-", "[M+FA-H]-"):
        if n_o < 1: return -3.0
        return 0.25 * min(n_o, 8) + 0.3 * min(hbd, 4) - (0.8 if has_basic_n else 0.0)
    if adduct == "[M+NH4]+":
        if n_o < 1: return -3.0
        return 0.2 * min(ox_coord, 8) - (1.2 if has_basic_n else 0.0)
    if adduct == "[M+Na]+":
        if n_o < 1 and n_n < 1: return -2.5
        return 0.15 * min(n_o, 10)
    return 0.0


def grade_e18057_d2(e180_labels, identify):
    import numpy as np
    pack_gz = next((p for p in INPUT.rglob("e18057_d2ab_blind_pack.json.gz")), None)
    d2c_gz = next((p for p in INPUT.rglob("e18057_d2c_blind_pack.json.gz")), None)
    out = {}

    # 1. Grade D2a (3 Na) & D2b (15 NH4) forward scores (mounted file OR base85)
    scores_gz = next((p for p in INPUT.rglob("e18057_d2ab_gpu_scores.json.gz")), None)
    if pack_gz is not None and (scores_gz is not None or not E18057_D2AB_SCORES_B85.startswith("__OPTIONAL")):
        pack = json.loads(gzip.decompress(pack_gz.read_bytes()).decode("utf-8"))
        raw_sc = scores_gz.read_bytes() if scores_gz is not None else base64.b85decode(E18057_D2AB_SCORES_B85.encode())
        scores_obj = json.loads(gzip.decompress(raw_sc).decode("utf-8"))
        ice = scores_obj["ice"]
        gl = scores_obj["gl"]
        rr8 = scores_obj["rr8"]

        def agg_ce(sc_dict, mid, arm, cands, mode="mean"):
            res = {}
            for s in cands:
                vs = [sc_dict.get(f"{mid}:{arm}_ce{ce}", {}).get(s) for ce in (20, 40, 60)]
                vs = [float(v) for v in vs if v is not None and math.isfinite(v)]
                res[s] = (sum(vs) / len(vs) if mode == "mean" else max(vs)) if vs else None
            return res

        nh4_rows, na_rows = [], []
        per_cand_nh4_fusion = {}  # saved for D1 x D2b joint fusion!
        for mid, q in sorted(pack["queries"].items()):
            lbl = e180_labels[mid]
            tid = identify(lbl["truth_smiles"])
            scaf = lbl["generic_murcko"] or mid
            ad = q["primary_adduct"]
            cands_meta = q["candidates"]
            smis = [c["smiles"] for c in cands_meta]
            in_pool = int(any(identify(s) == tid for s in smis))
            stock_rk = rank_of_smis(q["stock25"], tid, identify)

            # Blind prior score (IDENTICAL across real/shift/wrong): NP + LOTUS + Pop + CID + C34
            pop_v = [2.5 * c["is_np"] + 1.5 * math.log1p(max(c["lotus"], 0.0)) + c["pop"]
                     + (-0.15 * math.log1p(c["cid"]) if c["cid"] > 0 else 0.0) for c in cands_meta]
            c34_v = [c["c34"] for c in cands_meta]
            z_pop = z_norm(pop_v)
            z_c34 = z_norm(c34_v)
            z_prior = [0.6 * p + 0.4 * c for p, c in zip(z_pop, z_c34)]
            # Also formula-rank preference (mild tie/prior from frozen top-5 formulas)
            z_fprior = [-0.25 * c.get("formula_rank", 2) for c in cands_meta]
            z_base = [p + f for p, f in zip(z_prior, z_fprior)]

            def rk_from_scores(sc_list):
                order = sorted(range(len(smis)), key=lambda i: (-sc_list[i], i))
                return rank_of_smis([smis[i] for i in order], tid, identify)

            row = dict(mid=mid, scaffold=scaf, adduct=ad, in_pool=in_pool, stock=stock_rk,
                       prior_only=rk_from_scores(z_base), pop_only=rk_from_scores(z_pop), c34_only=rk_from_scores(z_c34))
            if ad == "[M+NH4]+":
                for arm in ("real", "shift", "wrong"):
                    ic_m = agg_ce(ice, mid, arm, smis, "mean")
                    gl_m = agg_ce(gl, mid, arm, smis, "mean")
                    ic_x = agg_ce(ice, mid, arm, smis, "max")
                    gl_x = agg_ce(gl, mid, arm, smis, "max")
                    rr_d = rr8.get(mid, {}).get(arm, {})
                    zi_m, zg_m = z_norm([ic_m[s] for s in smis]), z_norm([gl_m[s] for s in smis])
                    zi_x, zg_x = z_norm([ic_x[s] for s in smis]), z_norm([gl_x[s] for s in smis])
                    zr = z_norm([rr_d.get(s, 0.0) for s in smis])
                    row[f"{arm}_pure_ice"] = rk_from_scores(zi_m)
                    row[f"{arm}_pure_gl"] = rk_from_scores(zg_m)
                    row[f"{arm}_pure_rr8"] = rk_from_scores(zr)
                    row[f"{arm}_pure_dual"] = rk_from_scores([0.5 * a + 0.5 * b for a, b in zip(zi_m, zg_m)])
                    row[f"{arm}_pure_dual_rr8"] = rk_from_scores([0.45 * a + 0.45 * b + 0.25 * r for a, b, r in zip(zi_m, zg_m, zr)])
                    row[f"{arm}_prior_dual"] = rk_from_scores([b + 0.7 * i + 0.7 * g for b, i, g in zip(z_base, zi_m, zg_m)])
                    row[f"{arm}_prior_dual_rr8"] = rk_from_scores([b + 0.7 * i + 0.7 * g + 0.35 * r for b, i, g, r in zip(z_base, zi_m, zg_m, zr)])
                    row[f"{arm}_maxce_prior_dual_rr8"] = rk_from_scores([b + 0.7 * i + 0.7 * g + 0.35 * r for b, i, g, r in zip(z_base, zi_x, zg_x, zr)])
                    if arm == "real":
                        per_cand_nh4_fusion[mid] = {
                            identify(smis[i]): dict(
                                smi=smis[i], z_base=z_base[i], z_ice=zi_m[i], z_gl=zg_m[i], z_rr8=zr[i],
                                z_phys=0.45 * zi_m[i] + 0.45 * zg_m[i] + 0.25 * zr[i],
                            )
                            for i in range(len(smis)) if identify(smis[i]) is not None
                        }
                # Native CE / Minus10 / Sum / Uncropped ablations
                for tag in ("real_ce20", "real_ce40", "real_ce60", "real_native", "real_minus10", "real_sum", "uncropped_sum"):
                    zi = z_norm([ice.get(f"{mid}:{tag}", {}).get(s) for s in smis])
                    zg = z_norm([gl.get(f"{mid}:{tag}", {}).get(s) for s in smis])
                    row[f"{tag}_pure_dual"] = rk_from_scores([0.5 * a + 0.5 * b for a, b in zip(zi, zg)])
                    row[f"{tag}_prior_dual"] = rk_from_scores([b + 0.7 * i + 0.7 * g for b, i, g in zip(z_base, zi, zg)])
                nh4_rows.append(row)
            elif ad == "[M+Na]+":
                for arm in ("real", "shift", "wrong"):
                    zi = z_norm([ice.get(f"{mid}:{arm}", {}).get(s) for s in smis])
                    zg = z_norm([gl.get(f"{mid}:{arm}", {}).get(s) for s in smis])
                    zr = z_norm([rr8.get(mid, {}).get(arm, {}).get(s, 0.0) for s in smis])
                    row[f"{arm}_pure_dual"] = rk_from_scores([0.5 * a + 0.5 * b for a, b in zip(zi, zg)])
                    row[f"{arm}_prior_dual"] = rk_from_scores([b + 0.7 * i + 0.7 * g for b, i, g in zip(z_base, zi, zg)])
                    row[f"{arm}_prior_dual_rr8"] = rk_from_scores([b + 0.7 * i + 0.7 * g + 0.35 * r for b, i, g, r in zip(z_base, zi, zg, zr)])
                na_rows.append(row)

        out["e18057_d2b_nh4"] = dict(
            n=len(nh4_rows),
            truth_in_blind_150_pool=int(sum(r["in_pool"] for r in nh4_rows)),
            stock=eval_ranks(nh4_rows, "stock"),
            prior_only=eval_ranks(nh4_rows, "prior_only"),
            pop_only=eval_ranks(nh4_rows, "pop_only"),
            c34_only=eval_ranks(nh4_rows, "c34_only"),
            arms={
                k: eval_ranks(nh4_rows, k)
                for k in (
                    "real_pure_ice", "real_pure_gl", "real_pure_rr8", "real_pure_dual", "real_pure_dual_rr8",
                    "real_prior_dual", "real_prior_dual_rr8", "real_maxce_prior_dual_rr8",
                    "shift_pure_dual", "shift_prior_dual_rr8",
                    "wrong_pure_dual", "wrong_prior_dual_rr8",
                    "real_ce20_pure_dual", "real_ce40_pure_dual", "real_ce60_pure_dual",
                    "real_native_pure_dual", "real_minus10_pure_dual", "real_sum_pure_dual", "uncropped_sum_pure_dual",
                )
            },
            contrasts=dict(
                prior_dual_rr8_vs_stock=paired_scaffold_ci(nh4_rows, "real_prior_dual_rr8", "stock"),
                prior_dual_rr8_vs_prior=paired_scaffold_ci(nh4_rows, "real_prior_dual_rr8", "prior_only"),
                prior_dual_rr8_vs_shift=paired_scaffold_ci(nh4_rows, "real_prior_dual_rr8", "shift_prior_dual_rr8"),
                prior_dual_rr8_vs_wrong=paired_scaffold_ci(nh4_rows, "real_prior_dual_rr8", "wrong_prior_dual_rr8"),
                pure_dual_rr8_vs_shift=paired_scaffold_ci(nh4_rows, "real_pure_dual_rr8", "shift_pure_dual"),
                pure_dual_rr8_vs_wrong=paired_scaffold_ci(nh4_rows, "real_pure_dual_rr8", "wrong_pure_dual"),
                cropped_vs_uncropped=paired_scaffold_ci(nh4_rows, "real_sum_pure_dual", "uncropped_sum_pure_dual"),
            ),
        )
        out["e18057_d2a_na"] = dict(
            n=len(na_rows),
            truth_in_blind_150_pool=int(sum(r["in_pool"] for r in na_rows)),
            stock=eval_ranks(na_rows, "stock"),
            prior_only=eval_ranks(na_rows, "prior_only"),
            real_pure_dual=eval_ranks(na_rows, "real_pure_dual"),
            real_prior_dual=eval_ranks(na_rows, "real_prior_dual"),
            shift_prior_dual=eval_ranks(na_rows, "shift_prior_dual"),
            wrong_prior_dual=eval_ranks(na_rows, "wrong_prior_dual"),
        )
        out["_per_cand_nh4_fusion"] = per_cand_nh4_fusion

    # 2. Grade D2c zero-shot transfer on ALL 57 E18057 queries (using source-disjoint no-Enveda weights!)
    if d2c_gz is not None and not D2C_MODEL_B85.startswith("__OPTIONAL"):
        d2c_pack = json.loads(gzip.decompress(d2c_gz.read_bytes()).decode("utf-8"))
        model_pack = json.loads(gzip.decompress(base64.b85decode(D2C_MODEL_B85.encode())).decode("utf-8"))
        weights = model_pack["weights"]
        rows_57 = []
        for mid, q in sorted(d2c_pack["queries"].items()):
            lbl = e180_labels[mid]
            tid = identify(lbl["truth_smiles"])
            scaf = lbl["generic_murcko"] or mid
            cands = q["candidates"]
            smis = [c["smiles"] for c in cands]
            in_pool = int(any(identify(s) == tid for s in smis))
            obs_ads = q["observed_adducts"]
            prim_ad = q["primary_adduct"]
            pop_v = [2.5 * c["is_np"] + 1.5 * math.log1p(max(c["lotus"], 0.0)) + c["pop"]
                     + (-0.15 * math.log1p(c["cid"]) if c["cid"] > 0 else 0.0) for c in cands]
            z_base = [0.6 * p + 0.4 * c for p, c in zip(z_norm(pop_v), z_norm([c["c34"] for c in cands]))]

            def score_ion(ad_list, use_disjoint=True):
                ll = [0.0] * len(cands)
                rule = [0.0] * len(cands)
                cnt = 0
                for ad in ad_list:
                    rule = [a + hard_physics_penalty(c["physchem"], ad) for a, c in zip(rule, cands)]
                    w_ad = weights.get(ad)
                    if w_ad:
                        blk = w_ad.get("source_disjoint_no_enveda") if use_disjoint else w_ad.get("all_non_nist")
                        if blk is None:
                            blk = w_ad.get("all_non_nist")
                        if blk:
                            mean, scale, coef, inter = blk["mean"], blk["scale"], blk["coef"], blk["intercept"]
                            for i, c in enumerate(cands):
                                x = c["physchem"]
                                z = inter + sum(((x[j] - mean[j]) / max(scale[j], 1e-9)) * coef[j] for j in range(len(coef)))
                                ll[i] += z
                            cnt += 1
                if cnt > 0:
                    ll = [v / cnt for v in ll]
                return ll, [v / max(1, len(ad_list)) for v in rule]

            ll_real, rule_real = score_ion(obs_ads, use_disjoint=True)
            wrong_ad = "[M-H]-" if prim_ad.endswith("+") else "[M+NH4]+"
            ll_wrong, rule_wrong = score_ion([wrong_ad], use_disjoint=True)
            ivw_sc = [-(c["ivw_chi2"] or 0.0) for c in cands]

            zl_r, zr_r, zl_w, z_ivw = z_norm(ll_real), z_norm(rule_real), z_norm(ll_wrong), z_norm(ivw_sc)
            def rk(sc):
                order = sorted(range(len(smis)), key=lambda i: (-sc[i], i))
                return rank_of_smis([smis[i] for i in order], tid, identify)

            rows_57.append(dict(
                mid=mid, scaffold=scaf, primary_adduct=prim_ad, n_adducts=len(obs_ads), in_pool=in_pool,
                stock=rank_of_smis(q["stock25"], tid, identify),
                base=rk(z_base),
                base_plus_physchem=rk([b + 0.35 * l for b, l in zip(z_base, zl_r)]),
                base_plus_rule=rk([b + 0.35 * r for b, r in zip(z_base, zr_r)]),
                base_plus_ivw=rk([b + 0.35 * m for b, m in zip(z_base, z_ivw)]),
                base_plus_all=rk([b + 0.30 * l + 0.25 * r + 0.30 * m for b, l, r, m in zip(z_base, zl_r, zr_r, z_ivw)]),
                base_plus_wrong=rk([b + 0.35 * l for b, l in zip(z_base, zl_w)]),
            ))
        out["e18057_d2c_zero_shot"] = dict(
            n=len(rows_57),
            truth_in_blind_80_pool=int(sum(r["in_pool"] for r in rows_57)),
            stock=eval_ranks(rows_57, "stock"),
            base=eval_ranks(rows_57, "base"),
            base_plus_physchem=eval_ranks(rows_57, "base_plus_physchem"),
            base_plus_rule=eval_ranks(rows_57, "base_plus_rule"),
            base_plus_ivw=eval_ranks(rows_57, "base_plus_ivw"),
            base_plus_all=eval_ranks(rows_57, "base_plus_all"),
            base_plus_wrong=eval_ranks(rows_57, "base_plus_wrong"),
            contrasts=dict(
                physchem_vs_base=paired_scaffold_ci(rows_57, "base_plus_physchem", "base"),
                rule_vs_base=paired_scaffold_ci(rows_57, "base_plus_rule", "base"),
                ivw_vs_base=paired_scaffold_ci(rows_57, "base_plus_ivw", "base"),
                all_vs_base=paired_scaffold_ci(rows_57, "base_plus_all", "base"),
                physchem_vs_wrong=paired_scaffold_ci(rows_57, "base_plus_physchem", "base_plus_wrong"),
            ),
        )
    return out


def grade_d1(e180_labels, mb110_labels, identify, nh4_d2b_fusion=None):
    orders_gz = next(p for p in INPUT.rglob("d1_mist4m_blind_orders.json.gz"))
    payload = json.loads(gzip.decompress(orders_gz.read_bytes()).decode("utf-8"))
    res = dict(
        overlap_sha256=payload["overlap_sha256"],
        eligible_sha256=payload["eligible_sha256"],
        catalog_panels=payload["catalog_panels"],
        model_sha256=payload["model_sha256"],
    )

    # 1. E18057 Zero-Exposure Full-Slot Top-1..25 Grading
    e180 = payload["e18057"]
    if e180.get("computed_cases", 0) > 0:
        fs = e180["full_slot_top25"]
        l5 = e180["last5_top25"]
        st = e180["stock"]
        all_arms = sorted({a for d in fs.values() for a in d})
        rows = []
        for mid in sorted(fs.keys()):
            lbl = e180_labels[mid]
            tid = identify(lbl["truth_smiles"])
            scaf = lbl["generic_murcko"] or mid
            row = dict(mid=mid, scaffold=scaf, adduct=lbl["primary_adduct"],
                       stock=rank_of_smis(st[mid], tid, identify),
                       has_wrong=any(a.startswith("wrong__") for a in fs[mid]))
            for arm in all_arms:
                row[f"full__{arm}"] = rank_of_smis(fs[mid].get(arm, ()), tid, identify)
                row[f"last5__{arm}"] = rank_of_smis(l5[mid].get(arm, ()), tid, identify)
            rows.append(row)

        wrong_sub = [r for r in rows if r["has_wrong"]]
        e180_summary = dict(
            zero_exposure_cases=len(rows),
            with_wrong_control=len(wrong_sub),
            by_adduct_counts=dict(Counter(r["adduct"] for r in rows)),
            stock=eval_ranks(rows, "stock"),
            full_slot_top25={arm: eval_ranks(rows, f"full__{arm}") for arm in all_arms},
            last5_top25={arm: eval_ranks(rows, f"last5__{arm}") for arm in (
                "real_multi__tanimoto", "real_multi__bernoulli_ll", "real_multi__prior_plus_bll", "c34_only", "pop_only"
            ) if arm in all_arms},
            contrasts=dict(
                real_bll_vs_stock=paired_scaffold_ci(rows, "full__real_multi__bernoulli_ll", "stock"),
                real_tan_vs_stock=paired_scaffold_ci(rows, "full__real_multi__tanimoto", "stock"),
                real_prior_bll_vs_prior=paired_scaffold_ci(rows, "full__real_multi__prior_plus_bll", "full__prior_c34_pop"),
                real_prior_bll_vs_stock=paired_scaffold_ci(rows, "full__real_multi__prior_plus_bll", "stock"),
                real_prior_bll_vs_shift=paired_scaffold_ci(rows, "full__real_multi__prior_plus_bll", "full__shift_multi__prior_plus_bll"),
                real_prior_bll_vs_parent=paired_scaffold_ci(rows, "full__real_multi__prior_plus_bll", "full__parent_only__prior_plus_bll"),
                real_prior_bll_vs_wrong=paired_scaffold_ci(wrong_sub, "full__real_multi__prior_plus_bll", "full__wrong__prior_plus_bll"),
                real_bll_vs_shift=paired_scaffold_ci(rows, "full__real_multi__bernoulli_ll", "full__shift_multi__bernoulli_ll"),
                real_bll_vs_wrong=paired_scaffold_ci(wrong_sub, "full__real_multi__bernoulli_ll", "full__wrong__bernoulli_ll"),
                real_bll_vs_parent=paired_scaffold_ci(rows, "full__real_multi__bernoulli_ll", "full__parent_only__bernoulli_ll"),
                multi_vs_single_bll=paired_scaffold_ci(rows, "full__real_multi__bernoulli_ll", "full__real_single__bernoulli_ll"),
                full_vs_last5_prior_bll=paired_scaffold_ci(rows, "full__real_multi__prior_plus_bll", "last5__real_multi__prior_plus_bll"),
            ),
            by_adduct={
                ad: dict(
                    n=len(sub),
                    stock=eval_ranks(sub, "stock"),
                    prior_c34_pop=eval_ranks(sub, "full__prior_c34_pop"),
                    real_bll=eval_ranks(sub, "full__real_multi__bernoulli_ll"),
                    real_prior_bll=eval_ranks(sub, "full__real_multi__prior_plus_bll"),
                    shift_prior_bll=eval_ranks(sub, "full__shift_multi__prior_plus_bll"),
                    parent_prior_bll=eval_ranks(sub, "full__parent_only__prior_plus_bll"),
                )
                for ad, sub in sorted(defaultdict(list, {
                    ad: [r for r in rows if r["adduct"] == ad] for ad in {r["adduct"] for r in rows}
                }).items())
            },
        )
        res["e18057_zero_exposure"] = e180_summary

        # 1b. Joint Fusion of MIST-4M + D2b Pseudo-[M+H]+ Physics on Zero-Exposure [M+NH4]+!
        if nh4_d2b_fusion:
            nh4_scores_mist = e180.get("per_formula_scores_nh4", {})
            joint_rows = []
            for mid in sorted(set(nh4_d2b_fusion.keys()) & set(fs.keys())):
                lbl = e180_labels[mid]
                tid = identify(lbl["truth_smiles"])
                scaf = lbl["generic_murcko"] or mid
                d2b_map = nh4_d2b_fusion[mid]
                # Collect MIST-4M BLL score per metric identity across formulas
                mist_real, mist_shift, mist_wrong, mist_par = {}, {}, {}, {}
                for f_d in nh4_scores_mist.get(mid, {}).values():
                    for key_m, dst in (
                        ("real_multi__bernoulli_ll", mist_real),
                        ("shift_multi__bernoulli_ll", mist_shift),
                        ("wrong__bernoulli_ll", mist_wrong),
                        ("parent_only__bernoulli_ll", mist_par),
                    ):
                        for smi, sc in f_d.get(key_m, ()):
                            cid_id = identify(smi)
                            if cid_id is not None and (cid_id not in dst or sc > dst[cid_id]):
                                dst[cid_id] = sc
                cids_all = list(d2b_map.keys())
                z_base = [d2b_map[k]["z_base"] for k in cids_all]
                z_phys = [d2b_map[k]["z_phys"] for k in cids_all]
                z_mr = z_norm([mist_real.get(k) for k in cids_all])
                z_ms = z_norm([mist_shift.get(k) for k in cids_all])
                z_mp = z_norm([mist_par.get(k) for k in cids_all])

                def rk_k(sc_v):
                    order = sorted(range(len(cids_all)), key=lambda i: (-sc_v[i], i))
                    for pos, i in enumerate(order, 1):
                        if cids_all[i] == tid:
                            return pos
                    return 0

                joint_rows.append(dict(
                    mid=mid, scaffold=scaf,
                    stock=rank_of_smis(st[mid], tid, identify),
                    prior_only=rk_k(z_base),
                    d2b_only=rk_k([b + 1.0 * p for b, p in zip(z_base, z_phys)]),
                    mist4m_only=rk_k([b + 1.0 * m for b, m in zip(z_base, z_mr)]),
                    joint_mist_d2b=rk_k([b + 0.8 * p + 0.8 * m for b, p, m in zip(z_base, z_phys, z_mr)]),
                    joint_shift_mist_d2b=rk_k([b + 0.8 * p + 0.8 * m for b, p, m in zip(z_base, z_phys, z_ms)]),
                    joint_parent_mist_d2b=rk_k([b + 0.8 * p + 0.8 * m for b, p, m in zip(z_base, z_phys, z_mp)]),
                ))
            res["e18057_nh4_zero_exposure_joint_mist4m_d2b"] = dict(
                n=len(joint_rows),
                stock=eval_ranks(joint_rows, "stock"),
                prior_only=eval_ranks(joint_rows, "prior_only"),
                d2b_only=eval_ranks(joint_rows, "d2b_only"),
                mist4m_only=eval_ranks(joint_rows, "mist4m_only"),
                joint_mist_d2b=eval_ranks(joint_rows, "joint_mist_d2b"),
                joint_shift_mist_d2b=eval_ranks(joint_rows, "joint_shift_mist_d2b"),
                joint_parent_mist_d2b=eval_ranks(joint_rows, "joint_parent_mist_d2b"),
                contrasts=dict(
                    joint_vs_stock=paired_scaffold_ci(joint_rows, "joint_mist_d2b", "stock"),
                    joint_vs_d2b=paired_scaffold_ci(joint_rows, "joint_mist_d2b", "d2b_only"),
                    joint_vs_mist=paired_scaffold_ci(joint_rows, "joint_mist_d2b", "mist4m_only"),
                    joint_vs_shift=paired_scaffold_ci(joint_rows, "joint_mist_d2b", "joint_shift_mist_d2b"),
                ),
            )

    # 2. MB110 Zero-Exposure Full-Slot Top-1..25 Grading
    mb = payload["mb110"]
    if mb.get("computed_cases", 0) > 0:
        fs = mb["full_slot_top25"]
        l5 = mb["last5_top25"]
        st = mb["stock"]
        all_arms = sorted({a for d in fs.values() for a in d})
        def rrf_merge(base_list, aux_list, w_aux=0.35, k=10.0):
            scores = {}
            rep = {}
            order_idx = {}
            for r_i, s in enumerate(base_list, 1):
                cid = identify(s)
                if cid is not None and cid not in scores:
                    scores[cid] = 1.0 / (k + r_i)
                    rep[cid] = s
                    order_idx[cid] = r_i
            for r_i, s in enumerate(aux_list, 1):
                cid = identify(s)
                if cid is not None:
                    scores[cid] = scores.get(cid, 0.0) + w_aux / (k + r_i)
                    if cid not in rep:
                        rep[cid] = s
                        order_idx[cid] = 1000 + r_i
            ranked = sorted(scores.keys(), key=lambda c: (-scores[c], order_idx[c]))
            return [rep[c] for c in ranked[:25]]

        rows = []
        for mid in sorted(fs.keys()):
            lbl = mb110_labels[mid]
            tid = identify(lbl["truth_smiles"])
            scaf = lbl.get("scaffold") or lbl.get("generic_murcko") or mid
            row = dict(mid=mid, scaffold=scaf,
                       stock=rank_of_smis(st[mid], tid, identify),
                       has_wrong=any(a.startswith("wrong__") for a in fs[mid]))
            for arm in all_arms:
                row[f"full__{arm}"] = rank_of_smis(fs[mid].get(arm, ()), tid, identify)
                row[f"last5__{arm}"] = rank_of_smis(l5[mid].get(arm, ()), tid, identify)
            for tag, arm_nm in (
                ("stock_rrf_real_bll", "real__bernoulli_ll"),
                ("stock_rrf_shift_bll", "shift__bernoulli_ll"),
                ("stock_rrf_parent_bll", "parent_only__bernoulli_ll"),
                ("stock_rrf_wrong_bll", "wrong__bernoulli_ll"),
                ("stock_rrf_real_tan", "real__tanimoto"),
                ("stock_rrf_shift_tan", "shift__tanimoto"),
                ("stock_rrf_parent_tan", "parent_only__tanimoto"),
                ("stock_rrf_wrong_tan", "wrong__tanimoto"),
            ):
                merged = rrf_merge(st[mid], fs[mid].get(arm_nm, ()))
                row[tag] = rank_of_smis(merged, tid, identify)
            rows.append(row)
        wrong_sub = [r for r in rows if r["has_wrong"]]
        res["mb110_zero_exposure"] = dict(
            zero_exposure_cases=len(rows),
            with_wrong_control=len(wrong_sub),
            stock=eval_ranks(rows, "stock"),
            full_slot_top25={arm: eval_ranks(rows, f"full__{arm}") for arm in all_arms},
            last5_top25={arm: eval_ranks(rows, f"last5__{arm}") for arm in (
                "real__tanimoto", "real__bernoulli_ll", "real__rrf_c34_tanimoto", "real__zfuse_c34_bernoulli_ll", "c34_deep"
            ) if arm in all_arms},
            stock_rrf_fusion={
                tag: eval_ranks(rows, tag)
                for tag in (
                    "stock_rrf_real_bll", "stock_rrf_shift_bll", "stock_rrf_parent_bll", "stock_rrf_wrong_bll",
                    "stock_rrf_real_tan", "stock_rrf_shift_tan", "stock_rrf_parent_tan", "stock_rrf_wrong_tan",
                )
            },
            contrasts=dict(
                real_rrf_tan_vs_c34=paired_scaffold_ci(rows, "full__real__rrf_c34_tanimoto", "full__c34_deep"),
                real_zfuse_bll_vs_c34=paired_scaffold_ci(rows, "full__real__zfuse_c34_bernoulli_ll", "full__c34_deep"),
                real_zfuse_bll_vs_stock=paired_scaffold_ci(rows, "full__real__zfuse_c34_bernoulli_ll", "stock"),
                real_zfuse_bll_vs_shift=paired_scaffold_ci(rows, "full__real__zfuse_c34_bernoulli_ll", "full__shift__zfuse_c34_bernoulli_ll"),
                real_zfuse_bll_vs_parent=paired_scaffold_ci(rows, "full__real__zfuse_c34_bernoulli_ll", "full__parent_only__zfuse_c34_bernoulli_ll"),
                real_zfuse_bll_vs_wrong=paired_scaffold_ci(wrong_sub, "full__real__zfuse_c34_bernoulli_ll", "full__wrong__zfuse_c34_bernoulli_ll"),
                real_bll_vs_shift=paired_scaffold_ci(rows, "full__real__bernoulli_ll", "full__shift__bernoulli_ll"),
                real_bll_vs_wrong=paired_scaffold_ci(wrong_sub, "full__real__bernoulli_ll", "full__wrong__bernoulli_ll"),
                last5_rrf_tan_vs_stock=paired_scaffold_ci(rows, "last5__real__rrf_c34_tanimoto", "stock"),
                stock_rrf_real_bll_vs_stock=paired_scaffold_ci(rows, "stock_rrf_real_bll", "stock"),
                stock_rrf_real_bll_vs_shift=paired_scaffold_ci(rows, "stock_rrf_real_bll", "stock_rrf_shift_bll"),
                stock_rrf_real_bll_vs_parent=paired_scaffold_ci(rows, "stock_rrf_real_bll", "stock_rrf_parent_bll"),
                stock_rrf_real_bll_vs_wrong=paired_scaffold_ci(wrong_sub, "stock_rrf_real_bll", "stock_rrf_wrong_bll"),
                stock_rrf_real_tan_vs_stock=paired_scaffold_ci(rows, "stock_rrf_real_tan", "stock"),
                stock_rrf_real_tan_vs_shift=paired_scaffold_ci(rows, "stock_rrf_real_tan", "stock_rrf_shift_tan"),
                stock_rrf_real_tan_vs_wrong=paired_scaffold_ci(wrong_sub, "stock_rrf_real_tan", "stock_rrf_wrong_tan"),
            ),
        )
    return res


def main():
    t0 = time.time()
    bootstrap_metric_rdkit()
    import pyarrow.parquet as pq
    from rdkit import rdBase
    identify = make_identity_fn()
    print("Metric RDKit:", rdBase.rdkitVersion, flush=True)

    e180_lbl_pq = next((p for p in INPUT.rglob("labels.parquet") if "e180-nonprotonated-select" in str(p)), None)
    e180_labels = {r["molecule_id"]: r for r in pq.read_table(e180_lbl_pq).to_pylist()} if e180_lbl_pq else {}

    mb110_lbl_pq = next((p for p in INPUT.rglob("labels.parquet") if "external-massbank-202611" in str(p)), None)
    mb110_labels = {r["molecule_id"]: r for r in pq.read_table(mb110_lbl_pq).to_pylist()} if mb110_lbl_pq else {}

    report = dict(status="COMPLETE", rdkit_metric=rdBase.rdkitVersion, individual_labels_exported=False)
    nh4_fusion = None
    if RUN_D2:
        d2_res = grade_e18057_d2(e180_labels, identify)
        nh4_fusion = d2_res.pop("_per_cand_nh4_fusion", None)
        report["d2_e18057"] = d2_res
    if RUN_D1:
        report["d1_mist4m"] = grade_d1(e180_labels, mb110_labels, identify, nh4_d2b_fusion=nh4_fusion)
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    out_path = OUTPUT / "detached_grade_result.json"
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved detached_grade_result.json", flush=True)
    print(json.dumps(report, indent=2)[:4000], flush=True)


if __name__ == "__main__":
    main()
