"""Forward MS/MS Isomer Fusion v2 (Guarded ICEBERG 2.1 + GLACIER) with H1N1 proxy policy.

Strictly preserves 0.50 * ICE + 0.50 * GL same-formula reranking (no neural
dilution), upgrades GLACIER input via the H1N1 proxy policy ([M+H]+ preferred
over [M+Na]+; [M+NH4]+ and [M-H2O+H]+ relabelled as [M+H]+ proxies when no real
[M+H]+ spectrum exists), enforces the 8.75h session time guard (`_fw_budget`),
pre-seeds `/kaggle/working/ice_site` with a Python-compatible RDKit 2025.3.6
wheel, validates atomic CSV writes, and supports optional strictly-all-negative
D2c ionization-physics fallback for molecules uncovered by ICE+GL.
"""
from __future__ import annotations

import glob
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import pandas as pd

FW_SITE = "/kaggle/working/ice_site"
FW_PROTON = 1.007276
FW_NH4 = 18.033823
FW_H2O = 18.010565
FW_CUT = 1.5


def simulator_rdkit_wheel(pkg: str) -> str:
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename

    compatible = set(sys_tags())
    bundled = sorted(glob.glob(os.path.join(pkg, "wheels", "rdkit-2025.3.6-*.whl*")))
    external = sorted(glob.glob("/kaggle/input/**/rdkit-2025.3.6-*.whl", recursive=True))
    for path in bundled + external:
        name = os.path.basename(path).removesuffix(".ice")
        _, version, _, tags = parse_wheel_filename(name)
        if str(version) == "2025.3.6" and compatible.intersection(tags):
            return path
    raise FileNotFoundError(
        f"RDKit 2025.3.6 wheel compatible with Python {sys.version_info.major}.{sys.version_info.minor} "
        f"required for ICEBERG/GLACIER; candidates: {bundled + external}"
    )


def preseed_ice_site(pkg: str, site: str = FW_SITE) -> str:
    srcs = sorted(
        glob.glob(os.path.join(pkg, "wheels", "*.whl.ice"))
        + glob.glob(os.path.join(pkg, "wheels", "*.whl"))
    )
    keep = [w for w in srcs if not os.path.basename(w).lower().startswith("rdkit")]
    dropped = [os.path.basename(w) for w in srcs if w not in keep]
    new = [simulator_rdkit_wheel(pkg)]
    keep = keep + new[:1]
    os.makedirs(site, exist_ok=True)
    wdir = os.path.join(site, ".wheels")
    os.makedirs(wdir, exist_ok=True)
    whl = []
    for w in keep:
        dst = os.path.join(wdir, os.path.basename(w)[:-4] if w.endswith(".ice") else os.path.basename(w))
        shutil.copyfile(w, dst)
        whl.append(dst)
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-index",
            "--no-deps",
            "--no-compile",
            "--disable-pip-version-check",
            "--upgrade",
            "--target",
            site,
        ]
        + whl,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print("[icegl2] site preseed rc", r.returncode, (r.stdout or "")[-400:], flush=True)
    if r.returncode != 0:
        raise RuntimeError("ice_site preseed pip failed: " + (r.stdout or "")[-600:])
    shutil.rmtree(wdir, ignore_errors=True)
    want = "\n".join(os.path.basename(w) for w in srcs)
    with open(os.path.join(site, ".ice_site_ok"), "w") as handle:
        handle.write(want)
    print("[icegl2] site ready; substituted", dropped, "->", [os.path.basename(w) for w in new[:1]], flush=True)
    return want


def _fw_left(nb_t0: float | None) -> float:
    if not isinstance(nb_t0, (int, float)):
        return float("inf")
    return 8.75 * 3600.0 - (time.time() - float(nb_t0)) - 300.0


def _fw_budget(nominal: float, nb_t0: float | None) -> tuple[float, float]:
    left = _fw_left(nb_t0)
    grace = 300.0 if left > nominal + 600.0 else 60.0
    return min(float(nominal), left - grace - 60.0), grace


def _fw_keep_below(sp: dict[str, Any], cut: float) -> tuple[list[float], list[float]] | None:
    keep = [(float(m), float(i)) for m, i in zip(sp.get("mz") or [], sp.get("it") or []) if float(m) < cut]
    if not keep or not any(i > 0 for _, i in keep):
        return None
    return [m for m, _ in keep], [i for _, i in keep]


def _fw_proxy(sp: dict[str, Any]) -> dict[str, Any] | None:
    """[M+NH4]+ / [M-H2O+H]+ positive spectrum -> relabelled [M+H]+ proxy (frozen n1_proxy), or None."""
    if not isinstance(sp, dict) or sp.get("mode") != "positive":
        return None
    try:
        prec = float(sp["prec"])
    except Exception:
        return None
    if not math.isfinite(prec):
        return None
    ad = sp.get("adduct")
    if ad == "[M+NH4]+":
        m_neutral = prec - FW_NH4
        cut = m_neutral + FW_PROTON - FW_CUT
    elif ad == "[M-H2O+H]+":
        m_neutral = prec + FW_H2O - FW_PROTON
        cut = prec - FW_CUT
    else:
        return None
    kept = _fw_keep_below(sp, cut)
    if kept is None:
        return None
    out = dict(sp)
    out.update(mz=kept[0], it=kept[1], prec=m_neutral + FW_PROTON, adduct="[M+H]+", mode="positive")
    return out


def _fw_gl_items(
    items_cov: list[dict[str, Any]],
    items_all: list[dict[str, Any]],
    policy: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out = []
    st = dict(h_only=0, na_dropped=0, proxy_mols=0, proxy_spectra=0)
    for ic, ia in zip(items_cov, items_all):
        assert ic["mid"] == ia["mid"], "item order mismatch"
        sp = list(ic["spectra"])
        if policy != "AS355":
            real_h = [s for s in ia["spectra"] if s.get("mode") == "positive" and s.get("adduct") == "[M+H]+"]
            prox = [p for p in (_fw_proxy(s) for s in ia["spectra"]) if p is not None]
            if policy == "H1N1":
                if real_h:
                    st["na_dropped"] += len(sp) - len(real_h)
                    st["h_only"] += int(len(sp) != len(real_h))
                    sp = real_h
                else:
                    sp = prox
            elif not sp:  # 'N1'
                sp = prox
            if prox and sp is prox:
                st["proxy_mols"] += 1
                st["proxy_spectra"] += len(prox)
        out.append(dict(ic, spectra=sp))
    return out, st


def _fw_selftest() -> str:
    nh4 = dict(
        mz=[100.0, 250.0, 281.0, 281.6, 300.0],
        it=[0.2, 1.0, 0.5, 0.4, 0.9],
        prec=300.0,
        adduct="[M+NH4]+",
        mode="positive",
    )
    p = _fw_proxy(nh4)
    assert p and p["adduct"] == "[M+H]+" and abs(p["prec"] - (300.0 - FW_NH4 + FW_PROTON)) < 1e-9
    assert p["mz"] == [100.0, 250.0, 281.0], p["mz"]
    wl = dict(mz=[90.0, 180.0, 199.0], it=[1.0, 0.5, 0.3], prec=200.0, adduct="[M-H2O+H]+", mode="positive")
    q = _fw_proxy(wl)
    assert q and abs(q["prec"] - (200.0 + FW_H2O)) < 1e-9 and q["mz"] == [90.0, 180.0]
    assert _fw_proxy(dict(nh4, mode="negative")) is None and _fw_proxy(dict(nh4, adduct="[M+Na]+")) is None
    assert _fw_proxy(dict(nh4, mz=[299.0], it=[1.0])) is None
    hi = dict(mid="a", cands=["x"], spectra=[dict(nh4, adduct="[M+H]+"), dict(nh4, adduct="[M+Na]+"), nh4])
    cov = dict(hi, spectra=hi["spectra"][:2])
    g, _ = _fw_gl_items([cov, dict(mid="b", cands=["y"], spectra=[])], [hi, dict(mid="b", cands=["y"], spectra=[nh4])], "H1N1")
    assert [s["adduct"] for s in g[0]["spectra"]] == ["[M+H]+"] and g[1]["spectra"][0]["prec"] < 300.0
    g, _ = _fw_gl_items([cov, dict(mid="b", cands=["y"], spectra=[])], [hi, dict(mid="b", cands=["y"], spectra=[nh4])], "N1")
    assert len(g[0]["spectra"]) == 2 and len(g[1]["spectra"]) == 1
    g, _ = _fw_gl_items([cov], [hi], "AS355")
    assert g[0]["spectra"] == cov["spectra"]
    return "ok"


def _fw_meta(workdir: str, name: str) -> dict[str, Any] | None:
    try:
        m = json.load(open(os.path.join(workdir, name + ".meta.json")))
        return {k: m.get(k) for k in ("status", "n_mols", "n_mols_covered", "n_mols_scored", "n_scored", "seconds")}
    except Exception:
        return None


def _load_d2c_module(path: str | Path | None):
    if not path or not Path(path).is_file():
        return None
    spec = importlib.util.spec_from_file_location("_d2c_multi_adduct", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_guarded_icegl_v2(
    root: Path | str,
    nb_t0: float | None = None,
    is_rerun: bool = False,
    commit_mode: str = "smoke",
    gl_policy: str = "H1N1",
    enable_d2c: bool = False,
    d2c_alpha_neg: float = 0.35,
    d2c_mod_path: Path | str | None = None,
    unified_meta: dict[str, Any] | None = None,
    unified_timing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as _rdmd

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    policy = str(gl_policy)
    assert policy in ("H1N1", "N1", "AS355"), policy
    fw: dict[str, Any] = dict(policy=policy, status="not run")
    meta = unified_meta if unified_meta is not None else {}
    timing = unified_timing if unified_timing is not None else {}
    root_p = Path(root)

    try:
        try:
            fw["selftest"] = _fw_selftest()
        except Exception as exc:
            fw["selftest"] = f"failed ({type(exc).__name__}): policy AS355"
            policy = fw["policy"] = "AS355"

        sub_path = root_p / "submission.csv"
        if not sub_path.with_name("submission_pre_29b.csv").is_file():
            shutil.copyfile(sub_path, sub_path.with_name("submission_pre_29b.csv"))
        sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        sub_orig = sub_df.copy()
        col = "smiles" if "smiles" in sub_df.columns else "predicted_smiles"

        test_hits = sorted(
            [p for p in Path("/kaggle/input").rglob("test.parquet") if "sample_submission" not in str(p)],
            key=lambda p: len(str(p)),
        )
        assert test_hits, "test.parquet not found under /kaggle/input"
        test_df = pd.read_parquet(test_hits[0])

        gl_hits = sorted(
            [p for p in Path("/kaggle/input").rglob("gl_runner.py") if "glacier" in str(p).lower()],
            key=lambda p: len(str(p)),
        )
        ice_hits = sorted(
            [p for p in Path("/kaggle/input").rglob("fuse.py") if "iceberg" in str(p).lower()],
            key=lambda p: len(str(p)),
        )

        # Optional D2c pure-negative-scan module
        d2c_mod = _load_d2c_module(d2c_mod_path) if enable_d2c else None
        meta["d2c_neg_physchem_enabled"] = bool(enable_d2c)
        if d2c_mod is not None:
            sc_chk = d2c_mod.rerank_same_formula_with_ionization_physics(
                ["CC(=O)O", "CCC"], [0.5, 1.0], ["[M-H]-"], alpha_neg_physchem=d2c_alpha_neg
            )
            f_acid = d2c_mod.extract_physchem_34("CC(=O)O")
            f_alk = d2c_mod.extract_physchem_34("CCC")
            s_acid = d2c_mod.score_negative_ionization_compatibility(f_acid, ["[M-H]-"])
            s_alk = d2c_mod.score_negative_ionization_compatibility(f_alk, ["[M-H]-"])
            meta["d2c_selfcheck_ok"] = bool(
                len(sc_chk) == 2 and all(math.isfinite(x) for x in sc_chk) and s_acid is not None and s_alk is not None
            )
            print(f"[d2c-neg] loaded & selfcheck={meta['d2c_selfcheck_ok']} (acid={s_acid:.3f}, alk={s_alk:.3f})", flush=True)

        obs_adducts_by_mid: dict[str, list[str]] = {}
        all_neg_by_mid: dict[str, bool] = {}
        if enable_d2c and "adduct" in test_df.columns:
            has_imode = "ionization_mode" in test_df.columns
            for m_id, g_ad in test_df.groupby(test_df["molecule_id"].astype(str), sort=False):
                ads_list = [str(a).strip() for a in g_ad["adduct"].tolist()]
                obs_adducts_by_mid[str(m_id)] = ads_list
                ads_all_neg = bool(ads_list) and all(a.endswith("-") for a in ads_list)
                if has_imode:
                    imodes = [str(m).strip().lower() for m in g_ad["ionization_mode"].tolist()]
                    modes_all_neg = bool(imodes) and all(m.startswith("neg") or m == "-1" for m in imodes)
                else:
                    modes_all_neg = True
                all_neg_by_mid[str(m_id)] = bool(ads_all_neg and modes_all_neg)

        if not (gl_hits and ice_hits and len(sub_df) > 0):
            fw["status"] = "simulator packages not attached: submission unchanged"
        else:
            gl_pkg = str(gl_hits[0].parent)
            ice_pkg = str(ice_hits[0].parent)
            if gl_pkg not in sys.path:
                sys.path.insert(0, gl_pkg)
            if ice_pkg not in sys.path:
                sys.path.insert(0, ice_pkg)
            import fuse as _ice_fuse
            import gl_fuse as _gl_fuse

            cands_by_mid: dict[str, list[str]] = {}
            formulas_by_mid: dict[str, list[str]] = {}
            all_cands_by_mid: dict[str, list[str]] = {}
            seps_by_mid: dict[str, str] = {}
            for row in sub_df.itertuples(index=False):
                mid = str(row.molecule_id)
                raw = str(getattr(row, col))
                sep = ";" if ";" in raw else " "
                seps_by_mid[mid] = sep
                cands = [s for s in raw.split(sep) if s]
                all_cands_by_mid[mid] = cands
                top25 = cands[:25]
                if len(top25) < 2:
                    continue
                fms = [
                    _rdmd.CalcMolFormula(m) if (m := Chem.MolFromSmiles(str(smi))) is not None else ""
                    for smi in top25
                ]
                formulas_by_mid[mid] = fms
                ice_cands = _ice_fuse.ice_candidates(top25, fms, top_n=25)
                if ice_cands:
                    cands_by_mid[mid] = ice_cands

            if (not is_rerun) and (commit_mode == "smoke") and (len(cands_by_mid) > 12):
                vt_path = root_p / "vt_lists.json"
                keep_mids: list[str] = []
                if vt_path.is_file():
                    try:
                        vt_keys = set(json.loads(vt_path.read_text()).keys())
                        keep_mids = [m for m in cands_by_mid if m in vt_keys][:12]
                    except Exception:
                        keep_mids = []
                if len(keep_mids) < 12:
                    seen_k = set(keep_mids)
                    for m in cands_by_mid:
                        if m not in seen_k:
                            keep_mids.append(m)
                            seen_k.add(m)
                            if len(keep_mids) >= 12:
                                break
                cands_by_mid = {m: cands_by_mid[m] for m in keep_mids}
                print(
                    f"[icegl2] smoke cap active: scoring {len(cands_by_mid)} molecules (aligned with VT smoke)",
                    flush=True,
                )

            if (not is_rerun) and (commit_mode == "fast"):
                fw["status"] = "skipped_fast_commit"
                fw["molecules"] = 0
            elif not cands_by_mid:
                fw["status"] = "no multi-isomer groups: submission unchanged"
            else:
                t_preseed = time.time()
                if not Path(FW_SITE, ".ice_site_ok").is_file():
                    print("[icegl2] pre-seeding /kaggle/working/ice_site with compatible RDKit 2025.3.6 wheel", flush=True)
                    preseed_ice_site(ice_pkg, FW_SITE)
                timing["ice_preseed_s"] = round(time.time() - t_preseed, 2)

                items = _ice_fuse.build_ice_input(test_df, cands_by_mid, covered_only=True)
                gl_items = items
                try:
                    if policy != "AS355":
                        items_all = _ice_fuse.build_ice_input(test_df, cands_by_mid, covered_only=False)
                        gl_items, fw["gl_input"] = _fw_gl_items(items, items_all, policy)
                except Exception as exc:
                    gl_items, fw["gl_input"] = items, f"failed ({type(exc).__name__}): exp355 GLACIER input kept"

                fw["molecules"] = len(items)
                fw["site"] = os.path.exists(os.path.join(FW_SITE, ".ice_site_ok"))
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                ice_out, gl_out = {}, {}

                ice_sig = inspect.signature(_ice_fuse.run_ice).parameters
                gl_sig = inspect.signature(_gl_fuse.run_gl).parameters

                b_ice, g_ice = _fw_budget(1500.0, nb_t0)
                if b_ice >= 120.0:
                    t_ice = time.time()
                    ice_kw = dict(workdir="/kaggle/working/ice_work", device=dev, budget_s=b_ice, site=FW_SITE)
                    if "grace_s" in ice_sig:
                        ice_kw["grace_s"] = g_ice
                    ice_out = _ice_fuse.run_ice(ice_pkg, items, **ice_kw)
                    timing["ice_s"] = round(time.time() - t_ice, 2)
                    fw["ice"] = dict(budget=round(b_ice), meta=_fw_meta("/kaggle/working/ice_work", "ice_out.json"))

                    b_gl, g_gl = _fw_budget(1500.0, nb_t0)
                    if b_gl >= 120.0:
                        t_gl = time.time()
                        gl_kw = dict(
                            workdir="/kaggle/working/gl_work",
                            device=dev,
                            budget_s=b_gl,
                            site=FW_SITE,
                            wheels=os.path.join(ice_pkg, "wheels"),
                        )
                        if "grace_s" in gl_sig:
                            gl_kw["grace_s"] = g_gl
                        gl_out = _gl_fuse.run_gl(gl_pkg, gl_items, **gl_kw)
                        timing["gl_s"] = round(time.time() - t_gl, 2)
                        fw["gl"] = dict(budget=round(b_gl), meta=_fw_meta("/kaggle/working/gl_work", "gl_out.json"))
                    else:
                        fw["gl"] = "skipped: session guard"
                else:
                    fw["ice"] = "skipped: session guard"

                if not isinstance(ice_out, dict):
                    ice_out = {}
                if not isinstance(gl_out, dict):
                    gl_out = {}
                print(
                    f"[icegl2] finished in {time.time() - t0:.1f}s (policy={policy}, ice={len(ice_out)}, gl={len(gl_out)})",
                    flush=True,
                )

                new_preds = []
                n_reranked = n_r1_moved = 0
                n_d2c_elig = n_d2c_reranked = n_d2c_r1 = 0

                for row in sub_df.itertuples(index=False):
                    mid = str(row.molecule_id)
                    cands = all_cands_by_mid.get(mid, [])
                    sep = seps_by_mid.get(mid, ";")
                    if len(cands) < 2:
                        new_preds.append(sep.join(cands))
                        continue
                    top25 = list(cands[:25])
                    fms = formulas_by_mid.get(mid, [""] * len(top25))
                    ice_m = ice_out.get(mid, {})
                    gl_m = gl_out.get(mid, {})
                    ice_m = ice_m if isinstance(ice_m, dict) else {}
                    gl_m = gl_m if isinstance(gl_m, dict) else {}

                    if ice_m or gl_m:
                        base_scores = [1.0 / (i + 1) for i in range(len(top25))]
                        order = _gl_fuse.rerank_multi(
                            top25, None, base_scores, fms, [ice_m, gl_m], [0.5, 0.5], top_n=25, min_covered=2
                        )
                        reordered = [top25[i] for i in order]
                        if reordered != top25:
                            n_reranked += 1
                            if reordered[0] != top25[0]:
                                n_r1_moved += 1
                        top25 = reordered
                    elif d2c_mod is not None and all_neg_by_mid.get(mid, False):
                        obs_ads = obs_adducts_by_mid.get(mid, [])
                        if any(d2c_mod.canon_adduct(a) in d2c_mod.VERIFIED_NEG_PHYSCHEM_WEIGHTS for a in obs_ads):
                            n_d2c_elig += 1
                            d2c_ord = list(top25)
                            fgrps: dict[str, list[int]] = {}
                            for gi, gfm in enumerate(fms):
                                if gfm:
                                    fgrps.setdefault(gfm, []).append(gi)
                            for gidxs in fgrps.values():
                                if len(gidxs) < 2:
                                    continue
                                g_smis = [top25[gi] for gi in gidxs]
                                g_base = [1.0 / (gi + 1) for gi in gidxs]
                                g_adj = d2c_mod.rerank_same_formula_with_ionization_physics(
                                    g_smis, g_base, obs_ads, alpha_neg_physchem=d2c_alpha_neg, alpha_hard_rule=0.0
                                )
                                g_new = [g_smis[k] for k in sorted(range(len(gidxs)), key=lambda k: (-float(g_adj[k]), k))]
                                for slot, chosen in zip(gidxs, g_new):
                                    d2c_ord[slot] = chosen
                            if d2c_ord != top25:
                                n_d2c_reranked += 1
                                if d2c_ord[0] != top25[0]:
                                    n_d2c_r1 += 1
                                top25 = d2c_ord

                    new_preds.append(sep.join(top25 + cands[25:]))

                new_df = sub_orig.copy()
                new_df[col] = new_preds
                assert new_df.molecule_id.tolist() == sub_orig.molecule_id.tolist(), "molecule order changed"
                for a, b2 in zip(sub_orig[col], new_df[col]):
                    sa = sorted(s for s in re.split("[; ]", a) if s)
                    sb = sorted(s for s in re.split("[; ]", b2) if s)
                    assert sa == sb, "candidate set changed"

                tmp = sub_path.with_name("submission.icegl2.tmp.csv")
                new_df.to_csv(tmp, index=False)
                assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(new_df), "round trip check failed"
                shutil.copyfile(sub_path, sub_path.with_name("submission_pre_icegl2.csv"))
                os.replace(tmp, sub_path)

                ice_scored = sum(1 for v in ice_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
                gl_scored = sum(1 for v in gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
                fw.update(
                    status="written",
                    reranked=int(n_reranked),
                    r1_isomer_swaps=int(n_r1_moved),
                    ice_mols=int(ice_scored),
                    gl_mols=int(gl_scored),
                    d2c_neg_eligible=int(n_d2c_elig),
                    d2c_neg_reranked=int(n_d2c_reranked),
                    d2c_neg_r1_swaps=int(n_d2c_r1),
                )
                meta["icegl_gate_mode"] = "all"
                meta["icegl_gl_policy"] = policy
                meta["terminal_parent_requests"] = int(len(items))
                meta["terminal_eligible_requests"] = int(len(items))
                meta["terminal_reranked"] = int(n_reranked)
                meta["terminal_r1_swaps"] = int(n_r1_moved)
                meta["terminal_ice_scored_mids"] = int(ice_scored)
                meta["terminal_gl_scored_mids"] = int(gl_scored)
                meta["terminal_weights"] = {"ice": 0.5, "gl": 0.5, "v90": 0.0, "prior_offset": 1.0}
                meta["d2c_neg_eligible_mols"] = int(n_d2c_elig)
                meta["d2c_neg_reranked_mols"] = int(n_d2c_reranked)
                meta["d2c_neg_r1_swaps"] = int(n_d2c_r1)
                print(
                    f"[icegl2] rerank_multi complete (0.50 ICE + 0.50 GL, policy={policy}): "
                    f"reranked={n_reranked}/{len(sub_df)}, R1_isomer_swaps={n_r1_moved}, "
                    f"ice_scored={ice_scored}, gl_scored={gl_scored}, d2c_neg={n_d2c_reranked}/{n_d2c_elig}",
                    flush=True,
                )

                if not is_rerun and commit_mode == "smoke":
                    assert fw.get("selftest") == "ok", fw
                    assert ice_scored >= 1, f"Smoke expected ice_scored >= 1, got {ice_scored}"
                    assert gl_scored >= 1, f"Smoke expected gl_scored >= 1, got {gl_scored}"
    except Exception as exc:
        traceback.print_exc()
        fw["status"] = f"fallback, submission unchanged: {type(exc).__name__}: {str(exc)[:200]}"
        if not is_rerun and commit_mode == "smoke":
            raise

    fw["seconds"] = round(time.time() - t0, 1)
    timing["terminal_cell_s"] = round(time.time() - t0, 2)
    meta["icegl_v2_report"] = fw
    (root_p / "icegl_v2_report.json").write_text(json.dumps(fw, indent=2, default=str) + "\n")
    print(
        f"[icegl2] {'scoring run' if is_rerun else 'commit smoke'} "
        f"{'ok' if fw.get('selftest') == 'ok' and not str(fw['status']).startswith('fallback') else 'CHECK'}: "
        f"{json.dumps(fw, default=str)}",
        flush=True,
    )
    return fw
