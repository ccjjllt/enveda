#!/usr/bin/env python3
"""D2c-Dimer & Canonical-Alias Upgrade:
Full multi-adduct neutralization (incl. [M+CH2O2-H]-/[M+FA-H]-, [M-H2O+H]+, and dimers [2M+H]+/[2M+Na]+/[2M-H]-
where M = (m/z - m_ion)/2), strict generic-scaffold 5-fold CV ionization compatibility,
monomer+dimer cross-scan IVW neutral mass consensus, and dimer-to-monomer RR8 bond-cleavage test!
"""

import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")

PROTON = 1.007276466621
WATER = 18.010564684
NA = 22.989218
NH4 = 18.033823
K_ION = 38.963158
FA_MINUS_H = 46.005479304 - PROTON  # 44.998202837379
CL_ION = 34.968852682 + 0.000548580

# (multiplier n for n*M + shift, ion_mass_shift) -> neutral M = (mz - shift) / n
ADDUCT_SPEC = {
    "[M+H]+": (1.0, PROTON),
    "[M+Na]+": (1.0, NA),
    "[M+NH4]+": (1.0, NH4),
    "[M+K]+": (1.0, K_ION),
    "[M-H2O+H]+": (1.0, PROTON - WATER),
    "[M-2H2O+H]+": (1.0, PROTON - 2.0 * WATER),
    "[M-H]-": (1.0, -PROTON),
    "[M-H2O-H]-": (1.0, -PROTON - WATER),
    "[M+CH2O2-H]-": (1.0, FA_MINUS_H),
    "[M+Cl]-": (1.0, CL_ION),
    "[2M+H]+": (2.0, PROTON),
    "[2M+Na]+": (2.0, NA),
    "[2M+NH4]+": (2.0, NH4),
    "[2M-H]-": (2.0, -PROTON),
    "[2M+CH2O2-H]-": (2.0, FA_MINUS_H),
}

ADDUCT_ALIASES = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+H3N+H]+": "[M+NH4]+",
    "[2M+FA-H]-": "[2M+CH2O2-H]-",
    "[2M+HCOO]-": "[2M+CH2O2-H]-",
}

TARGET_ADDUCTS = [
    "[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M-H]-", "[M+CH2O2-H]-", "[M-H2O-H]-",
    "[2M+H]+", "[2M+Na]+", "[2M-H]-",
]

ELEMENT_MASS = {
    "H": 1.00782503223, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957,
    "F": 18.99840316273, "P": 30.97376199842, "S": 31.9720711744,
    "Cl": 34.968852682, "Br": 78.9183376, "I": 126.9044719,
}


def canon_adduct(raw):
    s = str(raw or "").strip()
    return ADDUCT_ALIASES.get(s, s)


def neutral_mass_from_adduct(prec_mz, adduct):
    ad = canon_adduct(adduct)
    if ad not in ADDUCT_SPEC:
        return None
    mult, shift = ADDUCT_SPEC[ad]
    m = (float(prec_mz) - shift) / mult
    return m if m > 10.0 else None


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


def make_tools():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()

    smarts_defs = [
        ("carboxylic_acid", "[CX3](=O)[OX2H1]"),
        ("sulfonic_phosphoric", "[SX4,PX4](=O)[OX2H1]"),
        ("phenol", "[OX2H][cX3]:[c]"),
        ("beta_dicarbonyl_enol", "[CX3](=O)[CH2,CH1][CX3](=O)"),
        ("imide_tetrazole", "[NX3H1]([CX3]=O)[CX3]=O"),
        ("aliphatic_oh", "[CX4][OX2H]"),
        ("tert_alcohol", "[CX4;H0]([#6])([#6])([#6])[OX2H]"),
        ("sec_alcohol", "[CX4;H1]([#6])([#6])[OX2H]"),
        ("allylic_benzylic_oh", "[$([CX4]([OX2H])[CX3]=[CX3]),$([CX4]([OX2H])c)]"),
        ("hemiacetal_acetal_glycoside", "[CX4]([OX2])([OX2])[#6]"),
        ("aliphatic_amine", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([N+](=O)[O-]);!a]"),
        ("pyridine_basic_n", "[nX2]"),
        ("guanidine_amidine", "[NX3][CX3](=[NX2])[NX3,#6]"),
        ("amide", "[NX3][CX3](=[OX1])"),
        ("ester", "[#6][CX3](=O)[OX2H0][#6]"),
        ("lactone", "[#6;R][CX3;R](=O)[OX2H0;R][#6;R]"),
        ("ether", "[OD2]([#6])[#6]"),
        ("ketone_aldehyde", "[#6][CX3](=O)[#6,#1]"),
        ("polyether_chain", "[OX2][CX4][CX4][OX2]"),
        ("sugar_ring", "[C;R]1([O;H1,H0])[C;R]([O;H1,H0])[C;R]([O;H1,H0])[C;R][O;R]1"),
    ]
    compiled = [(name, Chem.MolFromSmarts(pat)) for name, pat in smarts_defs]
    feat_names = [n for n, _ in smarts_defs] + [
        "n_O", "n_N", "n_S", "n_heavy", "hbd", "hba", "tpsa_100", "logp",
        "dehyd_sites", "can_lose_1_h2o", "can_lose_2_h2o", "has_acidic", "has_basic_n", "ox_coord_no_amine",
    ]
    form_idx = [20, 21, 22, 23]

    def parse_mol(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
            return None
        if any(a.GetSymbol() not in ELEMENT_MASS for a in mol.GetAtoms()):
            return None
        return mol

    def identity(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        can = taut.Canonicalize(mol)
        key = Chem.MolToInchiKey(can)[:14]
        if len(key) != 14:
            return None
        heavy = tuple(sorted(Counter(a.GetSymbol() for a in can.GetAtoms() if a.GetSymbol() != "H").items()))
        return (key, heavy)

    def generic_scaffold(mol):
        m2 = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m2)
        can = taut.Canonicalize(m2)
        sc = MurckoScaffold.GetScaffoldForMol(can)
        if not sc.GetNumAtoms():
            return f"ACYCLIC:{rdMolDescriptors.CalcMolFormula(can)}"
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc), isomericSmiles=False)

    def physchem(mol):
        feats, counts = [], {}
        for name, pat in compiled:
            c = len(mol.GetSubstructMatches(pat)) if pat is not None else 0
            counts[name] = c
            feats.append(float(min(c, 12)))
        n_o = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "O")
        n_n = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "N")
        n_s = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "S")
        n_ha = mol.GetNumHeavyAtoms()
        hbd = float(Lipinski.NumHDonors(mol))
        hba = float(Lipinski.NumHAcceptors(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        logp = float(Descriptors.MolLogP(mol))
        dehyd_sites = counts["aliphatic_oh"] + counts["hemiacetal_acetal_glycoside"] + counts["carboxylic_acid"]
        has_acidic = int((counts["carboxylic_acid"] + counts["sulfonic_phosphoric"] + counts["phenol"]
                          + counts["beta_dicarbonyl_enol"] + counts["imide_tetrazole"]) > 0)
        has_basic_n = int((counts["aliphatic_amine"] + counts["pyridine_basic_n"] + counts["guanidine_amidine"]) > 0)
        ox_coord_no_amine = float((counts["ester"] + counts["lactone"] + counts["ether"] + counts["ketone_aldehyde"])
                                  * (1.0 if not has_basic_n else 0.1))
        feats.extend([
            float(n_o), float(n_n), float(n_s), float(n_ha),
            hbd, hba, tpsa / 100.0, logp,
            float(dehyd_sites), float(dehyd_sites >= 1), float(dehyd_sites >= 2),
            float(has_acidic), float(has_basic_n), ox_coord_no_amine,
        ])
        return feats

    return parse_mol, identity, generic_scaffold, physchem, feat_names, form_idx


def rr25(rk):
    return 1.0 / rk if 0 < rk <= 25 else 0.0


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
    )


def main():
    t0 = time.time()
    bootstrap_metric_rdkit()
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    print("Metric RDKit:", rdBase.rdkitVersion, flush=True)
    parse_mol, identity_fn, scaf_fn, physchem_fn, feat_names, form_idx = make_tools()

    train_pq = next(p for p in INPUT.rglob("train.parquet") if "enveda-casmi26" in str(p).lower())
    pf = pq.ParquetFile(train_pq)
    cols = [c for c in (
        "inchikey14", "normalized_smiles", "adduct", "ionization_mode",
        "instrument_type", "precursor_mz", "ingest_lib", "data_source", "source"
    ) if c in pf.schema.names]

    mol_adducts = defaultdict(set)
    mol_scans = defaultdict(list)
    mol_smiles = {}
    raw_adduct_counts = Counter()

    for batch in pf.iter_batches(batch_size=65536, columns=cols):
        df = batch.to_pandas()
        for col in ("ingest_lib", "data_source", "source"):
            if col in df.columns:
                df = df[~df[col].astype(str).str.lower().str.contains("nist", na=False)]
        for r in df.itertuples(index=False):
            raw_ad = str(r.adduct or "")
            raw_adduct_counts[raw_ad] += 1
            ad = canon_adduct(raw_ad)
            if ad not in ADDUCT_SPEC:
                continue
            ik = str(getattr(r, "inchikey14", "") or "")
            if len(ik) != 14:
                continue
            prec = float(r.precursor_mz)
            if not math.isfinite(prec) or prec < 60.0 or prec > 2200.0:
                continue
            smi = str(r.normalized_smiles or "")
            if not smi or "." in smi:
                continue
            inst = str(getattr(r, "instrument_type", "") or "")
            mol_adducts[ik].add(ad)
            if ik not in mol_smiles:
                mol_smiles[ik] = smi
            if len(mol_scans[ik]) < 32:
                mol_scans[ik].append((ad, prec, inst))

    print("Top 15 non-NIST raw adducts in train.parquet:", raw_adduct_counts.most_common(15), flush=True)
    dimers = {"[2M+H]+", "[2M+Na]+", "[2M-H]-"}
    n_dimer_mols = sum(bool(v & dimers) for v in mol_adducts.values())
    n_dimer_plus_monomer = sum(bool(v & dimers) and bool(v - dimers) for v in mol_adducts.values())
    print(f"Non-NIST unique ik14={len(mol_adducts)}, with_dimer={n_dimer_mols}, dimer+monomer={n_dimer_plus_monomer}", flush=True)

    # 1. Strict unique-generic-scaffold 5-fold CV for ALL 11 target adducts (including dimers & [M+CH2O2-H]-!)
    all_iks = sorted(mol_adducts.keys(), key=lambda ik: hashlib.sha256(f"D2C-DIMER-{ik}".encode()).digest())
    selected, seen_scafs = [], set()
    n_h_only = 0
    for ik in all_iks:
        ads = mol_adducts[ik]
        is_special = bool(ads - {"[M+H]+"})
        if not is_special and n_h_only >= 3500:
            continue
        if len(selected) >= 16000 and not (ads & (dimers | {"[M+CH2O2-H]-", "[M+NH4]+", "[M-2H2O+H]+", "[M-H2O-H]-"})):
            continue
        mol = parse_mol(mol_smiles[ik])
        if mol is None or mol.GetNumHeavyAtoms() < 8 or mol.GetNumHeavyAtoms() > 65:
            continue
        scaf = scaf_fn(mol)
        if scaf in seen_scafs:
            continue
        seen_scafs.add(scaf)
        fv = physchem_fn(mol)
        form = CalcMolFormula(mol)
        mass = float(CalcExactMolWt(mol))
        if not is_special:
            n_h_only += 1
        fold = int.from_bytes(hashlib.sha256(scaf.encode()).digest()[:4], "big") % 5
        selected.append(dict(ik=ik, smiles=mol_smiles[ik], scaffold=scaf, fold=fold,
                             formula=form, mass=mass, adducts=sorted(ads), feats=fv))
        if len(selected) >= 20000:
            break

    print(f"Selected {len(selected)} unique generic scaffolds for dimer+monomer 5-fold CV", flush=True)
    X_full = np.array([m["feats"] for m in selected], dtype=np.float64)
    X_form = X_full[:, form_idx]
    folds = np.array([m["fold"] for m in selected], dtype=np.int32)
    rng = np.random.default_rng(20261201)

    cv_metrics = {}
    frozen_weights = {}
    for ad in TARGET_ADDUCTS:
        y = np.array([1 if ad in m["adducts"] else 0 for m in selected], dtype=np.int32)
        pos_n = int(y.sum())
        if pos_n < 40:
            continue
        y_shuf = y.copy()
        bins = defaultdict(list)
        for idx_m, m in enumerate(selected):
            bins[int(m["mass"] // 20.0)].append(idx_m)
        for idxs in bins.values():
            if len(idxs) > 1:
                y_shuf[idxs] = rng.permutation(y_shuf[idxs])
        p_full = np.zeros(len(y))
        p_form = np.zeros(len(y))
        p_shuf = np.zeros(len(y))
        for f in range(5):
            tr, va = folds != f, folds == f
            if y[tr].sum() < 10 or y[va].sum() < 5:
                continue
            for Xm, yt, out_p in ((X_full, y[tr], p_full), (X_form, y[tr], p_form), (X_full, y_shuf[tr], p_shuf)):
                sc = StandardScaler()
                clf = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced")
                clf.fit(sc.fit_transform(Xm[tr]), yt)
                out_p[va] = clf.predict_proba(sc.transform(Xm[va]))[:, 1]
        auc_full = float(roc_auc_score(y, p_full))
        auc_form = float(roc_auc_score(y, p_form))
        cv_metrics[ad] = dict(
            n=len(y), positives=pos_n, prevalence=round(pos_n / len(y), 4),
            auroc_physchem=round(auc_full, 4),
            ap_physchem=round(float(average_precision_score(y, p_full)), 4),
            auroc_formula_only=round(auc_form, 4),
            auroc_shuffled=round(float(roc_auc_score(y, p_shuf)), 4),
            delta_auroc_vs_formula=round(auc_full - auc_form, 4),
        )
        sc_a = StandardScaler()
        clf_a = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced")
        clf_a.fit(sc_a.fit_transform(X_full), y)
        frozen_weights[ad] = dict(mean=sc_a.mean_.tolist(), scale=sc_a.scale_.tolist(),
                                  coef=clf_a.coef_[0].tolist(), intercept=float(clf_a.intercept_[0]))

    print("Full 11-adduct (incl. dimers & [M+CH2O2-H]-) 5-fold scaffold CV:", json.dumps(cv_metrics, indent=2), flush=True)

    # 2. Dimer + Monomer Cross-Scan IVW Neutral Mass Consensus!
    # Verify exact dimer neutral mass formula M = (m/z - m_ion)/2 vs broken monomer formula!
    formula_mass_map = {m["formula"]: m["mass"] for m in selected}
    pool_meta_p = next((p for p in INPUT.rglob("pool_meta.parquet") if "casmi26-v2-pool" in str(p)), None)
    if pool_meta_p is not None:
        pm_tbl = pq.read_table(pool_meta_p, columns=["smiles", "mass"])
        pm_smis = pm_tbl.column("smiles").to_pylist()
        step = max(1, len(pm_smis) // 60000)
        for smi in pm_smis[::step]:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and len(Chem.GetMolFrags(mol)) == 1 and Chem.GetFormalCharge(mol) == 0:
                f = CalcMolFormula(mol)
                if f not in formula_mass_map:
                    formula_mass_map[f] = float(CalcExactMolWt(mol))
    sorted_f = sorted(formula_mass_map.items(), key=lambda kv: kv[1])
    f_names = [kv[0] for kv in sorted_f]
    f_masses = np.array([kv[1] for kv in sorted_f], dtype=np.float64)

    dimer_ivw_rows = []
    dimer_mass_errors = defaultdict(list)
    for m in selected:
        if not (set(m["adducts"]) & dimers):
            continue
        valid_mono, valid_dimer = [], []
        for ad, prec, inst in mol_scans[m["ik"]]:
            mn = neutral_mass_from_adduct(prec, ad)
            if mn is None:
                continue
            mult, _ = ADDUCT_SPEC[ad]
            err_ppm = abs(mn - m["mass"]) / m["mass"] * 1e6
            if err_ppm <= 20.0:
                inst_l = inst.lower()
                ppm_sig = 2.5 if ("orbitrap" in inst_l or "ft" in inst_l) else (4.5 if "timstof" in inst_l else 7.0)
                # For dimer M = (mz - shift)/2, relative ppm sigma of M is same ppm_sig (since da_sig = prec*ppm/2 ≈ M*ppm)!
                sig_da = max(0.0005, (prec * ppm_sig * 1e-6) / mult)
                rec = (ad, prec, mn, sig_da)
                if mult == 2.0:
                    valid_dimer.append(rec)
                    dimer_mass_errors[ad].append(err_ppm)
                else:
                    valid_mono.append(rec)
        if not (valid_dimer and valid_mono):
            continue
        tol = max(0.005, m["mass"] * 10e-6)
        lo = int(np.searchsorted(f_masses, m["mass"] - tol, "left"))
        hi = int(np.searchsorted(f_masses, m["mass"] + tol, "right"))
        comp = list(zip(f_names[lo:hi], f_masses[lo:hi]))
        if len(comp) < 3 or m["formula"] not in {c[0] for c in comp}:
            continue

        def ivw_est(recs):
            by_ad = defaultdict(list)
            for ad, _, mn, sig in recs:
                by_ad[ad].append((mn, sig))
            ests = []
            for ad, items in by_ad.items():
                ms = sorted(x[0] for x in items)
                med = ms[len(ms) // 2]
                sig_e = items[0][1] / math.sqrt(len(items))
                emp = sum((x - med) ** 2 for x in ms) / max(1, len(ms)) if len(ms) > 1 else 0.0
                ests.append((med, sig_e ** 2 + emp / max(1, len(ms))))
            ws = sum(1.0 / v for _, v in ests)
            return sum(mn / v for mn, v in ests) / ws

        m_mono = ivw_est(valid_mono)
        m_dim = ivw_est(valid_dimer)
        m_both = ivw_est(valid_mono + valid_dimer)
        m_shift = m_both + 0.005

        def frk(est):
            ordered = sorted(comp, key=lambda cf: (abs(cf[1] - est), cf[0]))
            return next(i + 1 for i, cf in enumerate(ordered) if cf[0] == m["formula"])

        dimer_ivw_rows.append(dict(
            ik=m["ik"], scaffold=m["scaffold"],
            err_mono_ppm=abs(m_mono - m["mass"]) / m["mass"] * 1e6,
            err_dimer_ppm=abs(m_dim - m["mass"]) / m["mass"] * 1e6,
            err_both_ppm=abs(m_both - m["mass"]) / m["mass"] * 1e6,
            mono_rank=frk(m_mono), dimer_rank=frk(m_dim), both_rank=frk(m_both), shift_rank=frk(m_shift),
        ))
        if len(dimer_ivw_rows) >= 800:
            break

    def eval_f(rows, col):
        n = len(rows)
        if not n:
            return {"n": 0}
        rks = [r[col] for r in rows]
        return dict(
            n=n,
            mrr5=float(sum((1.0 / r if 0 < r <= 5 else 0.0) for r in rks) / n),
            top1=int(sum(r == 1 for r in rks)),
            top1_rate=round(sum(r == 1 for r in rks) / n, 4),
            top5=int(sum(0 < r <= 5 for r in rks)),
            top5_rate=round(sum(0 < r <= 5 for r in rks) / n, 4),
        )

    dimer_ivw_summary = dict(
        n=len(dimer_ivw_rows),
        dimer_neutralization_median_ppm={ad: round(float(np.median(v)), 3) for ad, v in dimer_mass_errors.items() if v},
        dimer_neutralization_counts={ad: len(v) for ad, v in dimer_mass_errors.items()},
        median_abs_err_ppm=dict(
            monomer_only=round(float(np.median([r["err_mono_ppm"] for r in dimer_ivw_rows])), 3) if dimer_ivw_rows else 0,
            dimer_only=round(float(np.median([r["err_dimer_ppm"] for r in dimer_ivw_rows])), 3) if dimer_ivw_rows else 0,
            monomer_plus_dimer_ivw=round(float(np.median([r["err_both_ppm"] for r in dimer_ivw_rows])), 3) if dimer_ivw_rows else 0,
        ),
        formula_ranking=dict(
            monomer_only=eval_f(dimer_ivw_rows, "mono_rank"),
            dimer_only=eval_f(dimer_ivw_rows, "dimer_rank"),
            monomer_plus_dimer_ivw=eval_f(dimer_ivw_rows, "both_rank"),
            shifted_5mda=eval_f(dimer_ivw_rows, "shift_rank"),
        ),
        contrasts=dict(
            both_vs_monomer=paired_scaffold_ci(dimer_ivw_rows, "both_rank", "mono_rank"),
            both_vs_dimer=paired_scaffold_ci(dimer_ivw_rows, "both_rank", "dimer_rank"),
            both_vs_shift=paired_scaffold_ci(dimer_ivw_rows, "both_rank", "shift_rank"),
        ),
    )
    print("Dimer + Monomer IVW Consensus:", json.dumps(dimer_ivw_summary, indent=2), flush=True)

    result = dict(
        status="COMPLETE",
        elapsed_seconds=round(time.time() - t0, 1),
        rdkit_metric=rdBase.rdkitVersion,
        top_non_nist_adducts=dict(raw_adduct_counts.most_common(20)),
        unique_scaffolds_cv=len(selected),
        adduct_auroc_5fold_scaffold_cv=cv_metrics,
        dimer_monomer_ivw_consensus=dimer_ivw_summary,
    )
    (OUTPUT / "d2c_dimer_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (OUTPUT / "d2c_full_adduct_dimer_model.json").write_text(json.dumps(dict(
        feature_names=feat_names, formula_only_idx=form_idx, adduct_spec=ADDUCT_SPEC,
        adduct_aliases=ADDUCT_ALIASES, weights=frozen_weights,
    ), indent=2) + "\n")
    print("Saved d2c_dimer_result.json & d2c_full_adduct_dimer_model.json", flush=True)


if __name__ == "__main__":
    main()
