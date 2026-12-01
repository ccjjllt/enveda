#!/usr/bin/env python3
"""E18057 Blind GPU Forward Physics: D2b (15 [M+NH4]+ deammoniated pseudo-[M+H]+ multi-CE + RR8) & D2a (3 [M+Na]+)."""

import base64
import gzip
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")

PROTON = 1.007276466621
NA_ADDUCT = 22.989218
NH4_ADDUCT = 18.033823
SHIFT_DA = 0.073
ELEMENT_MASS = {
    "H": 1.00782503223, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957,
    "F": 18.99840316273, "P": 30.97376199842, "S": 31.9720711744,
    "Cl": 34.968852682, "Br": 78.9183376, "I": 126.9044719,
}

# Populated at packaging time with base85-encoded e18057_d2ab_blind_pack.json.gz (ZERO LABELS!)
BLIND_PACK_B85 = "__REPLACE_WITH_BLIND_PACK_B85__"
BLIND_PACK_SHA256 = "__REPLACE_WITH_BLIND_PACK_SHA256__"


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


def locate_model_packages():
    ice_matches = [p.parent for p in INPUT.rglob("fuse.py") if "casmi26-iceberg" in p.parts]
    gl_matches = [p.parent for p in INPUT.rglob("gl_fuse.py") if "casmi26-glacier" in p.parts]
    ice_pkg = next((p for p in ice_matches if "casmi26-attributed" not in str(p)), ice_matches[0])
    gl_pkg = next((p for p in gl_matches if "casmi26-attributed" not in str(p)), gl_matches[0])
    wheels_dir = None
    for candidate in [ice_pkg / "wheels", *(p.parent for p in INPUT.rglob("*.whl.ice"))]:
        if candidate.is_dir() and (list(candidate.glob("*.whl.ice")) or list(candidate.glob("*.whl"))):
            wheels_dir = candidate
            break
    return ice_pkg, gl_pkg, wheels_dir


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


def preseed_site(pkg_dir, site_dir):
    import shutil
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    pkg = Path(pkg_dir)
    site = Path(site_dir)
    site.mkdir(parents=True, exist_ok=True)
    mark = site / ".ice_site_ok"
    src = sorted(list((pkg / "wheels").glob("*.whl.ice")) + list((pkg / "wheels").glob("*.whl")))
    want = "\n".join(w.name for w in src)
    if mark.is_file() and mark.read_text() == want:
        return
    compatible = set(sys_tags())
    keep = [w for w in src if not w.name.lower().startswith("rdkit")]
    rdkit_cands = sorted(list((pkg / "wheels").glob("rdkit-2025.3.6-*.whl*")) + list(INPUT.rglob("rdkit-2025.3.6-*.whl*")))
    for path in rdkit_cands:
        nm = path.name[:-4] if path.name.endswith(".ice") else path.name
        try:
            _, ver, _, tags = parse_wheel_filename(nm)
        except Exception:
            continue
        if str(ver) == "2025.3.6" and compatible.intersection(tags):
            keep.append(path)
            print(f"Preseed matched cp-compatible simulator RDKit: {path.name}", flush=True)
            break
    wdir = site / ".wheels"
    wdir.mkdir(parents=True, exist_ok=True)
    whls = []
    for w in keep:
        dst = wdir / (w.name[:-4] if w.name.endswith(".ice") else w.name)
        shutil.copyfile(w, dst)
        whls.append(str(dst))
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--no-compile",
         "--disable-pip-version-check", "--upgrade", "--target", str(site), *whls],
        check=True,
    )
    shutil.rmtree(wdir, ignore_errors=True)
    mark.write_text(want)


def _disconnect(adj, blocked, origin):
    visited = {origin}
    stack = [origin]
    while stack:
        j = stack.pop()
        for nb, bidx in adj[j]:
            if bidx not in blocked and nb not in visited:
                visited.add(nb)
                stack.append(nb)
    return visited


def _closed_shell(form):
    dbe2 = 2 * form["C"] + 2 + form["N"] + form["P"] - form["H"] - form["F"] - form["Cl"] - form["Br"] - form["I"]
    return dbe2 >= 0 and dbe2 % 2 == 0


def rr8_fragments(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n > 100 or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetSymbol() not in ELEMENT_MASS or a.GetSymbol() == "H" for a in mol.GetAtoms()):
        return None
    neutral_mass = float(CalcExactMolWt(mol))
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    atoms = [Counter({s: 1, "H": a.GetTotalNumHs()}) for a, s in zip(mol.GetAtoms(), syms)]
    total = sum(atoms, Counter())
    adj = [[] for _ in range(n)]
    endpoints, bridges = [], []
    for b in mol.GetBonds():
        i, j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        endpoints.append((i, j))
        adj[i].append((j, k))
        adj[j].append((i, k))
        if not b.IsInRing():
            bridges.append((k,))
    ring_joints = {}
    for ring in mol.GetRingInfo().BondRings():
        for ij in combinations(sorted(ring), 2):
            ring_joints[ij] = min(len(ring), ring_joints.get(ij, len(ring)))
    rings = sorted(ring_joints, key=lambda ij: (ring_joints[ij], ij))[:160]
    universe = set(range(n))
    hyps = {}
    for cut in (*bridges[:64], *rings):
        i, j = endpoints[cut[0]]
        left = _disconnect(adj, cut, i)
        right = universe - left
        if j in left or not right or _disconnect(adj, cut, j) != right:
            continue
        shifts = (-1, 1) if len(cut) == 1 else (-2, 0, 2)
        for side in (left, right):
            frag = sum((atoms[idx] for idx in side), Counter())
            orig_h = frag["H"]
            for sh in shifts:
                frag["H"] = orig_h + sh
                if not (0 <= frag["H"] <= total["H"]) or not frag["C"] or not _closed_shell(frag):
                    continue
                loss = total - frag
                if not _closed_shell(loss):
                    continue
                nm = math.fsum(ELEMENT_MASS[el] * cnt for el, cnt in frag.items())
                if nm + PROTON < 35.0 or neutral_mass - nm < 15.0:
                    continue
                rnm = round(nm, 5)
                prio = (len(cut), abs(sh))
                if rnm not in hyps or prio < hyps[rnm]:
                    hyps[rnm] = prio
    selected = sorted(hyps, key=lambda m: (hyps[m], m))[:192]
    return neutral_mass, sorted(selected)


def rr8_score_candidates(cands, spectra_list, adduct_mass=PROTON):
    import numpy as np
    frag_data = [rr8_fragments(s) for s in cands]
    n_c = len(cands)
    cov_sum = np.zeros(n_c, dtype=np.float64)
    excl_sum = np.zeros(n_c, dtype=np.float64)
    frac_sum = np.zeros(n_c, dtype=np.float64)
    valid_scans = 0
    for sp in spectra_list:
        prec = float(sp["prec"])
        pairs = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"])
                 if math.isfinite(m) and math.isfinite(it) and 35.0 <= m <= prec - 15.0 and it > 0]
        if len(pairs) < 4:
            continue
        pairs.sort(key=lambda x: (-x[1], x[0]))
        pairs = pairs[:64]
        mz = np.array([p[0] for p in pairs], dtype=np.float64)
        it = np.array([p[1] for p in pairs], dtype=np.float64)
        w = np.sqrt(it)
        w = w / max(w.sum(), 1e-12)
        losses = prec - mz
        hits = np.zeros((n_c, len(mz)), dtype=bool)
        for ci, fd in enumerate(frag_data):
            if fd is None or not fd[1]:
                continue
            neutral, cuts = fd
            arr = np.asarray(cuts, dtype=np.float64)
            direct = arr + adduct_mass
            comp = neutral - arr
            tol_d = np.maximum(0.01, direct * 20e-6)
            tol_l = np.maximum(0.01, comp * 20e-6)
            d_ok = (np.abs(mz[:, None] - direct[None, :]) <= tol_d[None, :]).any(axis=1)
            l_ok = (np.abs(losses[:, None] - comp[None, :]) <= tol_l[None, :]).any(axis=1)
            hits[ci] = d_ok | l_ok
        support = hits.sum(axis=0)
        excl = hits & (support[None, :] <= max(1, n_c // 4))
        cov_sum += hits @ w
        excl_sum += excl @ w
        frac_sum += hits.mean(axis=1)
        valid_scans += 1
    if valid_scans == 0:
        return {s: 0.0 for s in cands}
    cov = cov_sum / valid_scans
    excl = excl_sum / valid_scans
    frac = frac_sum / valid_scans
    def _z(a):
        sd = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        return (a - float(np.mean(a))) / sd if sd > 1e-12 else np.zeros_like(a)
    comb = 0.5 * _z(cov) + 0.3 * _z(excl) + 0.2 * _z(frac)
    return {s: round(float(comb[i]), 5) for i, s in enumerate(cands)}


def shift_spectra(spectra, delta_da=SHIFT_DA):
    out = []
    for sp in spectra:
        prec = float(sp["prec"])
        kept = [(m + delta_da, it) for m, it in zip(sp["mz"], sp["it"]) if 0 < m + delta_da <= prec + 2.0]
        if not kept:
            kept = [(m + delta_da, it) for m, it in zip(sp["mz"], sp["it"]) if m + delta_da > 0]
        sp2 = dict(sp)
        sp2["mz"], sp2["it"] = [p[0] for p in kept], [p[1] for p in kept]
        out.append(sp2)
    return out


def deammoniate_spectra(spectra, crop=True, override_ce=None, donor_m_neutral=None):
    out = []
    for sp in spectra:
        prec_nh4 = float(sp["prec"])
        m_neut = donor_m_neutral if donor_m_neutral is not None else (prec_nh4 - NH4_ADDUCT)
        prec_h = (prec_nh4 - NH4_ADDUCT) + PROTON
        cutoff = m_neut + 1.02 if crop else prec_nh4 + 2.0
        kept = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"]) if 0 < m <= cutoff and it > 0]
        if not kept:
            kept = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"]) if m > 0 and it > 0][:4]
        sp2 = dict(sp)
        sp2["mz"], sp2["it"] = [p[0] for p in kept], [p[1] for p in kept]
        sp2["prec"] = prec_h
        sp2["adduct"] = "[M+H]+"
        sp2["mode"] = "positive"
        if override_ce == "sum":
            sp2["ce_ev"] = None; sp2["ce_orig"] = None; sp2["ce_units"] = None; sp2["ce"] = None
        elif override_ce == "minus10":
            ce_v = sp.get("ce_ev")
            if ce_v:
                sh = [max(10.0, float(c) - 10.0) for c in ce_v]
                sp2["ce_ev"] = sh; sp2["ce_orig"] = str(sh[0]); sp2["ce_units"] = "eV"
        elif isinstance(override_ce, (int, float)):
            sp2["ce_ev"] = [float(override_ce)]; sp2["ce_orig"] = str(float(override_ce)); sp2["ce_units"] = "eV"
        out.append(sp2)
    return out


def main():
    t0 = time.time()
    if any(INPUT.rglob("labels.parquet")):
        raise RuntimeError("Blind GPU forward job must NEVER see labels.parquet")
    bootstrap_metric_rdkit()
    from rdkit import RDLogger, rdBase
    import torch
    RDLogger.DisableLog("rdApp.*")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    budget_s = 4500.0 if dev == "cuda" else 18000.0
    print(f"Metric RDKit: {rdBase.rdkitVersion}, device={dev}, budget_s={budget_s}", flush=True)

    if not BLIND_PACK_B85.startswith("__"):
        raw_gz = base64.b85decode(BLIND_PACK_B85.encode("ascii"))
        pack_sha = hashlib.sha256(raw_gz).hexdigest()
        if pack_sha != BLIND_PACK_SHA256:
            raise ValueError("Blind pack SHA256 mismatch!")
    else:
        pack_path = next(p for p in INPUT.rglob("e18057_d2ab_blind_pack.json.gz"))
        raw_gz = pack_path.read_bytes()
        pack_sha = hashlib.sha256(raw_gz).hexdigest()
    pack = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
    queries = pack["queries"]
    print(f"Loaded blind pack: {len(queries)} queries (NO LABELS), sha={pack_sha[:12]}", flush=True)

    ice_pkg, gl_pkg, wheels_dir = locate_model_packages()
    ice_mod = load_module(ice_pkg / "fuse.py", "ice_fuse")
    gl_mod = load_module(gl_pkg / "gl_fuse.py", "gl_fuse")
    work = Path("/tmp/e18057_d2ab_work")
    work.mkdir(parents=True, exist_ok=True)
    site_dir = work / "ice_site"
    preseed_site(ice_pkg, site_dir)

    # Group queries by primary adduct to assign nearest-mass wrong donor within same primary adduct!
    by_ad = {}
    for mid, q in queries.items():
        by_ad.setdefault(q["primary_adduct"], []).append(mid)

    requests = []
    rr8_by_mid = {}
    wrong_meta = {}
    for mid, q in sorted(queries.items()):
        ad = q["primary_adduct"]
        cands = [c["smiles"] for c in q["candidates"]]
        # Keep only scans matching the primary adduct
        prim_scans = [s for s in q["spectra"] if s["adduct"] == ad]
        if not prim_scans:
            prim_scans = q["spectra"]
        prec0 = float(prim_scans[0]["prec"])

        # Nearest distinct query of same primary adduct as wrong-spectrum donor!
        others = [om for om in by_ad[ad] if om != mid]
        others.sort(key=lambda om: (abs(float(queries[om]["spectra"][0]["prec"]) - prec0), om))
        donor_mid = others[0] if others else None
        donor_scans = [s for s in queries[donor_mid]["spectra"] if s["adduct"] == ad] if donor_mid else []
        donor_prec0 = float(donor_scans[0]["prec"]) if donor_scans else prec0
        wrong_scans = []
        if donor_scans:
            for i_s, sp in enumerate(prim_scans):
                dsp = donor_scans[i_s % len(donor_scans)]
                wsp = dict(sp)
                wsp["mz"] = list(dsp["mz"])
                wsp["it"] = list(dsp["it"])
                wrong_scans.append(wsp)
        wrong_meta[mid] = dict(donor_mid=donor_mid, gap_da=round(abs(donor_prec0 - prec0), 4))

        if ad == "[M+Na]+":
            requests.append(dict(mid=f"{mid}:real", cands=cands, spectra=prim_scans))
            requests.append(dict(mid=f"{mid}:shift", cands=cands, spectra=shift_spectra(prim_scans)))
            if wrong_scans:
                requests.append(dict(mid=f"{mid}:wrong", cands=cands, spectra=wrong_scans))
            rr8_by_mid[mid] = dict(
                real=rr8_score_candidates(cands, prim_scans, adduct_mass=NA_ADDUCT),
                shift=rr8_score_candidates(cands, shift_spectra(prim_scans), adduct_mass=NA_ADDUCT),
                wrong=rr8_score_candidates(cands, wrong_scans, adduct_mass=NA_ADDUCT) if wrong_scans else {},
            )
        elif ad == "[M+NH4]+":
            for ce in (20.0, 40.0, 60.0):
                tag = f"ce{int(ce)}"
                requests.append(dict(mid=f"{mid}:real_{tag}", cands=cands,
                                     spectra=deammoniate_spectra(prim_scans, crop=True, override_ce=ce)))
                requests.append(dict(mid=f"{mid}:shift_{tag}", cands=cands,
                                     spectra=deammoniate_spectra(shift_spectra(prim_scans), crop=True, override_ce=ce)))
                if wrong_scans:
                    requests.append(dict(mid=f"{mid}:wrong_{tag}", cands=cands,
                                         spectra=deammoniate_spectra(wrong_scans, crop=True, override_ce=ce,
                                                                     donor_m_neutral=donor_prec0 - NH4_ADDUCT)))
            requests.append(dict(mid=f"{mid}:real_native", cands=cands,
                                 spectra=deammoniate_spectra(prim_scans, crop=True, override_ce=None)))
            requests.append(dict(mid=f"{mid}:real_minus10", cands=cands,
                                 spectra=deammoniate_spectra(prim_scans, crop=True, override_ce="minus10")))
            requests.append(dict(mid=f"{mid}:real_sum", cands=cands,
                                 spectra=deammoniate_spectra(prim_scans, crop=True, override_ce="sum")))
            requests.append(dict(mid=f"{mid}:uncropped_sum", cands=cands,
                                 spectra=deammoniate_spectra(prim_scans, crop=False, override_ce="sum")))
            rr8_by_mid[mid] = dict(
                real=rr8_score_candidates(cands, deammoniate_spectra(prim_scans, crop=True), adduct_mass=PROTON),
                shift=rr8_score_candidates(cands, deammoniate_spectra(shift_spectra(prim_scans), crop=True), adduct_mass=PROTON),
                wrong=rr8_score_candidates(cands, deammoniate_spectra(wrong_scans, crop=True, donor_m_neutral=donor_prec0 - NH4_ADDUCT), adduct_mass=PROTON) if wrong_scans else {},
            )

    print(f"Built {len(requests)} E18057 forward requests, running GLACIER & ICEBERG on {dev}...", flush=True)
    gl_scores = gl_mod.run_gl(
        str(gl_pkg), requests, workdir=str(work / "gl_work"),
        device=dev, budget_s=budget_s, site=str(site_dir), wheels=str(wheels_dir), extra_args=["--any-rdkit"],
    )
    print(f"GLACIER done ({time.time() - t0:.1f}s), keys={len(gl_scores)}", flush=True)
    ice_scores = ice_mod.run_ice(
        str(ice_pkg), requests, workdir=str(work / "ice_work"),
        device=dev, budget_s=budget_s, site=str(site_dir), extra_args=["--any-rdkit"],
    )
    print(f"ICEBERG done ({time.time() - t0:.1f}s), keys={len(ice_scores)}", flush=True)

    # Compactly round scores to 5 decimals for transfer back to detached jiyujia CPU grader
    def compact_dict(d):
        return {k: {s: (round(float(v), 5) if v is not None and math.isfinite(v) else None) for s, v in sub.items()} for k, sub in d.items()}

    out_obj = dict(
        status="COMPLETE_BLIND_SCORES",
        device=dev,
        labels_mounted=False,
        blind_pack_sha256=pack_sha,
        elapsed_seconds=round(time.time() - t0, 1),
        wrong_meta=wrong_meta,
        ice=compact_dict(ice_scores),
        gl=compact_dict(gl_scores),
        rr8=rr8_by_mid,
    )
    out_gz = OUTPUT / "e18057_d2ab_gpu_scores.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        json.dump(out_obj, fh, separators=(",", ":"), allow_nan=False)
    seal = dict(
        status="COMPLETE",
        labels_mounted=False,
        elapsed_seconds=round(time.time() - t0, 1),
        scores_bytes=out_gz.stat().st_size,
        scores_sha256=hashlib.sha256(out_gz.read_bytes()).hexdigest(),
        n_ice_keys=len(ice_scores),
        n_gl_keys=len(gl_scores),
    )
    (OUTPUT / "e18057_d2ab_gpu_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    print("Seal:", json.dumps(seal, indent=2), flush=True)


if __name__ == "__main__":
    main()
