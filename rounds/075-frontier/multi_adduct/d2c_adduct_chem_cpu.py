#!/usr/bin/env python3
"""D2c: Multi-adduct physicochemical ionization compatibility + Cross-scan IVW neutral mass consensus (strict scaffold CV)."""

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

PROTON = 1.007276466621
WATER = 18.010564684
ADDUCT_MASS = {
    "[M+H]+": PROTON,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": PROTON - WATER,
    "[M-2H2O+H]+": PROTON - 2.0 * WATER,
    "[M+K]+": 38.963158,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -PROTON - WATER,
    "[M+CH2O2-H]-": 46.005479304 - PROTON,
    "[M+Cl]-": 34.968852682 + 0.000548580,
}
ADDUCT_ALIASES = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+H3N+H]+": "[M+NH4]+",
}
TARGET_ADDUCTS = [
    "[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M-H]-", "[M+CH2O2-H]-", "[M-H2O-H]-",
]
ELEMENT_MASS = {
    "H": 1.00782503223, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957,
    "F": 18.99840316273, "P": 30.97376199842, "S": 31.9720711744,
    "Cl": 34.968852682, "Br": 78.9183376, "I": 126.9044719,
}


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
    # Formula-only feature indices inside the 34-dim vector: n_O, n_N, n_S, n_heavy (indices 20..23)
    formula_only_idx = [20, 21, 22, 23]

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
        feats = []
        counts = {}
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

    def hard_physics_penalty(feats, adduct):
        """Zero-parameter physical chemistry feasibility penalty for impossible ionizations."""
        # Indices: 0=COOH, 1=SO3H/PO3H, 2=phenol, 3=enol, 4=imide, 5=aliph_OH, 9=glycoside/acetal,
        # 10=aliph_amine, 11=pyridine, 12=guanidine, 20=n_O, 21=n_N, 24=hbd, 28=dehyd_sites,
        # 29=can_lose_1, 30=can_lose_2, 31=has_acidic, 32=has_basic_n, 33=ox_coord_no_amine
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
        if adduct == "[M+CH2O2-H]-":
            # Formate adduct favors polar O-rich / glycoside / HBD neutral molecules without strong basic amines
            if n_o < 1: return -3.0
            return 0.25 * min(n_o, 8) + 0.3 * min(hbd, 4) - (0.8 if has_basic_n else 0.0)
        if adduct == "[M+NH4]+":
            if n_o < 1: return -3.0
            return 0.2 * min(ox_coord, 8) - (1.2 if has_basic_n else 0.0)
        if adduct == "[M+Na]+":
            if n_o < 1 and n_n < 1: return -2.5
            return 0.15 * min(n_o, 10)
        return 0.0

    return parse_mol, identity, generic_scaffold, physchem, hard_physics_penalty, feat_names, formula_only_idx


def rr25(rank):
    return 1.0 / rank if 0 < rank <= 25 else 0.0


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


def eval_ranks(rows, col):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    rks = [r[col] for r in rows]
    return dict(
        n=n, mrr25=float(sum(rr25(r) for r in rks) / n),
        top1=int(sum(r == 1 for r in rks)),
        top5=int(sum(0 < r <= 5 for r in rks)),
        top25=int(sum(0 < r <= 25 for r in rks)),
    )


def load_pubchem_stores():
    import numpy as np
    pop_root = next(p.parent for p in INPUT.rglob("aligned_public_priors.py") if "casmi26-pubchem-popularity-prior" in str(p))
    tier_dir = next(p.parent for p in pop_root.rglob("pc_mass.npy") if p.parent.name == "casmi26-pubchem-tier")
    stores = {}
    for name, d, pref in (("tier", tier_dir, "pc"), ("delta", pop_root, "delta_pc")):
        m_p, o_p, s_p = d / f"{pref}_mass.npy", d / f"{pref}_off.npy", d / f"{pref}_smiles.npy"
        if m_p.is_file() and o_p.is_file() and s_p.is_file():
            mass = np.load(m_p, mmap_mode="r", allow_pickle=False)
            off = np.load(o_p, mmap_mode="r", allow_pickle=False)
            buf = np.load(s_p, mmap_mode="r", allow_pickle=False)
            extras = {}
            for tag in ("lotus_refs", "lit", "pat", "pmids", "cids", "pubchem_refs"):
                fp = pop_root / f"{pref}_{tag}.npy"
                if fp.is_file():
                    arr = np.load(fp, mmap_mode="r", allow_pickle=False)
                    if len(arr) == len(mass):
                        extras[tag] = arr
            stores[name] = (mass, off, buf, extras)
    return stores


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
    parse_mol, identity_fn, scaf_fn, physchem_fn, hard_pen_fn, feat_names, form_idx = make_tools()

    # 1. Scan train.parquet (strictly ZERO NIST rows!) to collect multi-adduct molecule observations
    train_pq = next(p for p in INPUT.rglob("train.parquet") if "enveda-casmi26" in str(p).lower())
    pf = pq.ParquetFile(train_pq)
    cols = [c for c in (
        "inchikey14", "normalized_smiles", "adduct", "ionization_mode",
        "instrument_type", "precursor_mz", "ingest_lib", "data_source", "source"
    ) if c in pf.schema.names]

    mol_adducts = defaultdict(set)
    mol_scans = defaultdict(list)  # ik14 -> list of (adduct, prec, inst, lib)
    mol_smiles = {}
    mol_libs = defaultdict(set)

    for batch in pf.iter_batches(batch_size=65536, columns=cols):
        df = batch.to_pandas()
        for col in ("ingest_lib", "data_source", "source"):
            if col in df.columns:
                df = df[~df[col].astype(str).str.lower().str.contains("nist", na=False)]
        for r in df.itertuples(index=False):
            ik = str(getattr(r, "inchikey14", "") or "")
            if len(ik) != 14:
                continue
            ad = ADDUCT_ALIASES.get(str(r.adduct or ""), str(r.adduct or ""))
            if ad not in ADDUCT_MASS:
                continue
            prec = float(r.precursor_mz)
            if not math.isfinite(prec) or prec < 80.0 or prec > 1100.0:
                continue
            smi = str(r.normalized_smiles or "")
            if not smi or "." in smi:
                continue
            lib = str(getattr(r, "ingest_lib", "") or "").lower()
            inst = str(getattr(r, "instrument_type", "") or "")
            mol_adducts[ik].add(ad)
            mol_libs[ik].add(lib)
            if ik not in mol_smiles:
                mol_smiles[ik] = smi
            if len(mol_scans[ik]) < 24:
                mol_scans[ik].append((ad, prec, inst, lib))

    print(f"Non-NIST unique ik14: {len(mol_adducts)}, multi-adduct (>=2): {sum(len(v)>=2 for v in mol_adducts.values())}", flush=True)

    # 2. Build balanced, scaffold-deduplicated dataset for D2c Part 1 (Ionization Compatibility)
    # Include ALL molecules having any rare/non-H adduct + a deterministic sample of [M+H]+-only molecules
    all_iks = sorted(
        mol_adducts.keys(),
        key=lambda ik: hashlib.sha256(f"D2C-ION-{ik}".encode()).digest(),
    )
    rare_set = {"[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M-H2O-H]-"}
    selected_mols = []
    seen_scafs = set()
    n_h_only = 0
    for ik in all_iks:
        ads = mol_adducts[ik]
        is_rare = bool(ads & rare_set)
        if not is_rare and n_h_only >= 4000:
            continue
        if len(selected_mols) >= 16000 and not (ads & {"[M+NH4]+", "[M-2H2O+H]+", "[M+CH2O2-H]-", "[M-H2O-H]-"}):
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
        if not is_rare:
            n_h_only += 1
        fold = int.from_bytes(hashlib.sha256(scaf.encode()).digest()[:4], "big") % 5
        selected_mols.append(dict(
            ik=ik, smiles=mol_smiles[ik], scaffold=scaf, fold=fold,
            formula=form, mass=mass, adducts=sorted(ads), libs=sorted(mol_libs[ik]),
            feats=fv,
        ))
        if len(selected_mols) >= 18000:
            break

    print(f"Selected {len(selected_mols)} unique-generic-scaffold molecules for 5-fold CV", flush=True)
    X_full = np.array([m["feats"] for m in selected_mols], dtype=np.float64)
    X_form = X_full[:, form_idx]
    folds = np.array([m["fold"] for m in selected_mols], dtype=np.int32)

    # 3. 5-fold Generic-Scaffold GroupKFold AUROC/AP per adduct (Full Physchem vs Formula-Only vs Shuffled-Label)
    rng = np.random.default_rng(20261201)
    adduct_cv_metrics = {}
    oof_probs_full = {}
    oof_probs_form = {}
    oof_probs_shuf = {}
    frozen_weights = {}

    for ad in TARGET_ADDUCTS:
        y = np.array([1 if ad in m["adducts"] else 0 for m in selected_mols], dtype=np.int32)
        pos_n = int(y.sum())
        if pos_n < 40:
            continue
        # Shuffled control within 20 Da neutral mass bins!
        y_shuf = y.copy()
        bins = defaultdict(list)
        for idx_m, m in enumerate(selected_mols):
            bins[int(m["mass"] // 20.0)].append(idx_m)
        for idxs in bins.values():
            if len(idxs) > 1:
                y_shuf[idxs] = rng.permutation(y_shuf[idxs])

        p_full = np.zeros(len(y), dtype=np.float64)
        p_form = np.zeros(len(y), dtype=np.float64)
        p_shuf = np.zeros(len(y), dtype=np.float64)
        for f in range(5):
            tr = folds != f
            va = folds == f
            if y[tr].sum() < 10 or y[va].sum() < 5:
                continue
            for X_mat, y_tr, out_p in ((X_full, y[tr], p_full), (X_form, y[tr], p_form), (X_full, y_shuf[tr], p_shuf)):
                sc = StandardScaler()
                Xtr = sc.fit_transform(X_mat[tr])
                Xva = sc.transform(X_mat[va])
                clf = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced")
                clf.fit(Xtr, y_tr)
                out_p[va] = clf.predict_proba(Xva)[:, 1]
        oof_probs_full[ad] = p_full
        oof_probs_form[ad] = p_form
        oof_probs_shuf[ad] = p_shuf

        # Pure rule-based hard physics score (zero training parameters!)
        p_rule = np.array([hard_pen_fn(m["feats"], ad) for m in selected_mols], dtype=np.float64)
        adduct_cv_metrics[ad] = dict(
            n=len(y), positives=pos_n, prevalence=round(pos_n / len(y), 4),
            auroc_physchem=round(float(roc_auc_score(y, p_full)), 4),
            ap_physchem=round(float(average_precision_score(y, p_full)), 4),
            auroc_formula_only=round(float(roc_auc_score(y, p_form)), 4),
            ap_formula_only=round(float(average_precision_score(y, p_form)), 4),
            auroc_zero_param_rule=round(float(roc_auc_score(y, p_rule)), 4),
            auroc_shuffled_control=round(float(roc_auc_score(y, p_shuf)), 4),
            delta_auroc_vs_formula=round(float(roc_auc_score(y, p_full) - roc_auc_score(y, p_form)), 4),
        )
        # Fit frozen production weights on all selected_mols (for zero-shot export to external E18057!)
        sc_all = StandardScaler()
        X_all_s = sc_all.fit_transform(X_full)
        clf_all = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced")
        clf_all.fit(X_all_s, y)
        # Also fit on non-Enveda only (to be 100% source-disjoint when applied to Enveda E18057!)
        non_e180 = np.array([not any("enveda" in lb for lb in m["libs"]) for m in selected_mols], dtype=bool)
        if y[non_e180].sum() >= 25:
            sc_ne = StandardScaler()
            clf_ne = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced")
            clf_ne.fit(sc_ne.fit_transform(X_full[non_e180]), y[non_e180])
            ne_pack = dict(mean=sc_ne.mean_.tolist(), scale=sc_ne.scale_.tolist(),
                           coef=clf_ne.coef_[0].tolist(), intercept=float(clf_ne.intercept_[0]),
                           train_n=int(non_e180.sum()), train_pos=int(y[non_e180].sum()))
        else:
            ne_pack = None
        frozen_weights[ad] = dict(
            all_non_nist=dict(mean=sc_all.mean_.tolist(), scale=sc_all.scale_.tolist(),
                              coef=clf_all.coef_[0].tolist(), intercept=float(clf_all.intercept_[0]),
                              train_n=int(len(y)), train_pos=pos_n),
            source_disjoint_no_enveda=ne_pack,
        )

    print("D2c Part 1 AUROC summary:", json.dumps(adduct_cv_metrics, indent=2), flush=True)

    # 4. D2c Part 1b: Within-Formula 25-Candidate Isomer Reranking on Strict Held-Out Scaffolds!
    # Use fold-0 held-out models (strictly trained on folds 1..4!) to rerank 25-candidate same-formula PubChem pools
    # for rare/non-[M+H]+ and multi-adduct molecules in fold 0!
    fold0_models = {}
    tr0 = folds != 0
    for ad in TARGET_ADDUCTS:
        y = np.array([1 if ad in m["adducts"] else 0 for m in selected_mols], dtype=np.int32)
        if y[tr0].sum() < 20:
            continue
        sc = StandardScaler()
        clf = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced")
        clf.fit(sc.fit_transform(X_full[tr0]), y[tr0])
        fold0_models[ad] = (sc, clf)

    stores = load_pubchem_stores()

    def build_25_pool(m_rec):
        target_mass, target_form, truth_smi = m_rec["mass"], m_rec["formula"], m_rec["smiles"]
        truth_id = identity_fn(truth_smi)
        if truth_id is None:
            return None
        width = max(0.005, target_mass * 10e-6)
        best_by_id = {}
        for sname, (mass, off, buf, extras) in stores.items():
            lo = int(np.searchsorted(mass, target_mass - width, "left"))
            hi = int(np.searchsorted(mass, target_mass + width, "right"))
            if lo >= hi:
                continue
            step_idxs = range(lo, min(hi, lo + 3000))
            for idx in step_idxs:
                a, b = int(off[idx]), int(off[idx + 1])
                smi = bytes(buf[a:b]).decode("ascii", errors="ignore")
                if not smi or "." in smi:
                    continue
                mol = parse_mol(smi)
                if mol is None or CalcMolFormula(mol) != target_form or mol.GetNumHeavyAtoms() > 65:
                    continue
                cid_id = identity_fn(smi)
                if cid_id is None:
                    continue
                sc = 1.0 if sname == "tier" else 0.0
                for k, arr in extras.items():
                    v = float(arr[idx])
                    sc += (-0.15 * math.log1p(max(v, 0.0))) if k == "cids" else (1.2 * math.log1p(max(v, 0.0)))
                tie = int.from_bytes(hashlib.sha256(smi.encode()).digest()[:4], "big") / 2**32
                tot = sc + 1e-4 * tie
                if cid_id not in best_by_id or tot > best_by_id[cid_id][0]:
                    best_by_id[cid_id] = (tot, smi, mol)
                if len(best_by_id) >= 180:
                    break
        t_mol = parse_mol(truth_smi)
        if truth_id in best_by_id:
            best_by_id[truth_id] = (best_by_id[truth_id][0], truth_smi, t_mol)
        else:
            if len(best_by_id) < 4:
                return None
            others = sorted((v[0] for v in best_by_id.values()), reverse=True)
            best_by_id[truth_id] = (others[min(len(others) - 1, min(10, len(others) // 2))], truth_smi, t_mol)
        ranked = sorted(best_by_id.items(), key=lambda kv: -kv[1][0])
        if len(ranked) < 5:
            return None
        top25 = ranked[:25]
        if truth_id not in {k for k, _ in top25}:
            top25[-1] = (truth_id, best_by_id[truth_id])
            top25.sort(key=lambda kv: -kv[1][0])
        return top25, truth_id

    # Evaluate isomer reranking on fold-0 held-out molecules grouped by rare adduct / multi-adduct
    fold0_pool_candidates = [m for m in selected_mols if m["fold"] == 0 and (set(m["adducts"]) & rare_set)]
    # Cap at 600 unique-scaffold queries across diverse adducts for fast CPU execution (~2 min)
    rerank_rows = []
    per_ad_counts = Counter()
    for m_rec in fold0_pool_candidates:
        # Pick primary non-H adduct (or multi-adduct set)
        rare_obs = [a for a in m_rec["adducts"] if a in rare_set and a in fold0_models]
        if not rare_obs:
            continue
        prim_ad = rare_obs[0]
        if per_ad_counts[prim_ad] >= 120 and len(m_rec["adducts"]) < 2:
            continue
        if len(rerank_rows) >= 650:
            break
        pool_res = build_25_pool(m_rec)
        if pool_res is None:
            continue
        top25, truth_id = pool_res
        per_ad_counts[prim_ad] += 1

        c_feats = np.array([physchem_fn(mol) for _, (_, _, mol) in top25], dtype=np.float64)
        base_s = np.array([1.0 / (i + 1) for i in range(len(top25))], dtype=np.float64)

        def score_adduct_set(ad_list):
            """Log-likelihood ratio sum across all observed adducts for each candidate."""
            ll = np.zeros(len(top25), dtype=np.float64)
            rule = np.zeros(len(top25), dtype=np.float64)
            for ad in ad_list:
                if ad in fold0_models:
                    sc, clf = fold0_models[ad]
                    p = np.clip(clf.predict_proba(sc.transform(c_feats))[:, 1], 1e-4, 1.0 - 1e-4)
                    ll += np.log(p / (1.0 - p))
                rule += np.array([hard_pen_fn(fv.tolist(), ad) for fv in c_feats])
            return ll / max(1, len(ad_list)), rule / max(1, len(ad_list))

        obs_ads = [a for a in m_rec["adducts"] if a in fold0_models]
        # Wrong-adduct control: pick an opposite-polarity or non-observed adduct!
        opposite_map = {
            "[M-H]-": "[M+NH4]+", "[M+CH2O2-H]-": "[M+NH4]+", "[M-H2O-H]-": "[M+Na]+",
            "[M+NH4]+": "[M-H]-", "[M-H2O+H]+": "[M-H]-", "[M-2H2O+H]+": "[M-H]-", "[M+Na]+": "[M-H]-",
        }
        wrong_ads = [opposite_map.get(prim_ad, "[M-H]-")]

        ll_real, rule_real = score_adduct_set(obs_ads)
        ll_wrong, rule_wrong = score_adduct_set(wrong_ads)

        def _z(a):
            sd = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
            return (a - float(np.mean(a))) / sd if sd > 1e-12 else np.zeros_like(a)

        zb = _z(base_s)
        zl_r, zr_r = _z(ll_real), _z(rule_real)
        zl_w, zr_w = _z(ll_wrong), _z(rule_wrong)

        def rank_of(scores):
            order = sorted(range(len(top25)), key=lambda i: (-float(scores[i]), i))
            return next((pos + 1 for pos, i in enumerate(order) if top25[i][0] == truth_id), 0)

        rerank_rows.append(dict(
            ik=m_rec["ik"], scaffold=m_rec["scaffold"], primary_rare=prim_ad,
            n_adducts=len(obs_ads), is_multi=int(len(obs_ads) >= 2),
            prior=rank_of(base_s),
            pure_physchem=rank_of(ll_real),
            pure_rule=rank_of(rule_real),
            pure_wrong=rank_of(ll_wrong),
            prior_plus_physchem_03=rank_of(zb + 0.30 * zl_r),
            prior_plus_physchem_05=rank_of(zb + 0.50 * zl_r),
            prior_plus_rule_03=rank_of(zb + 0.30 * zr_r),
            prior_plus_wrong_03=rank_of(zb + 0.30 * zl_w),
            prior_plus_wrong_05=rank_of(zb + 0.50 * zl_w),
        ))

    def summarize_rerank(subset):
        return dict(
            n=len(subset),
            prior=eval_ranks(subset, "prior"),
            pure_physchem=eval_ranks(subset, "pure_physchem"),
            pure_rule=eval_ranks(subset, "pure_rule"),
            pure_wrong=eval_ranks(subset, "pure_wrong"),
            prior_plus_physchem_03=eval_ranks(subset, "prior_plus_physchem_03"),
            prior_plus_physchem_05=eval_ranks(subset, "prior_plus_physchem_05"),
            prior_plus_rule_03=eval_ranks(subset, "prior_plus_rule_03"),
            prior_plus_wrong_03=eval_ranks(subset, "prior_plus_wrong_03"),
            contrasts=dict(
                physchem03_vs_prior=paired_scaffold_ci(subset, "prior_plus_physchem_03", "prior"),
                physchem05_vs_prior=paired_scaffold_ci(subset, "prior_plus_physchem_05", "prior"),
                rule03_vs_prior=paired_scaffold_ci(subset, "prior_plus_rule_03", "prior"),
                physchem03_vs_wrong03=paired_scaffold_ci(subset, "prior_plus_physchem_03", "prior_plus_wrong_03"),
                pure_physchem_vs_wrong=paired_scaffold_ci(subset, "pure_physchem", "pure_wrong"),
            ),
        )

    isomer_rerank_summary = {
        "all_rare": summarize_rerank(rerank_rows),
        "multi_adduct_ge2": summarize_rerank([r for r in rerank_rows if r["is_multi"]]),
        "by_adduct": {
            ad: summarize_rerank([r for r in rerank_rows if r["primary_rare"] == ad])
            for ad in sorted({r["primary_rare"] for r in rerank_rows})
        },
    }
    print("D2c Part 1b Isomer Rerank ALL:", json.dumps(isomer_rerank_summary["all_rare"]["contrasts"], indent=2), flush=True)

    # 5. D2c Part 2: Cross-Scan Inverse-Variance Weighted (IVW) Neutral Mass Consensus for Formula Ranking!
    # Collect multi-adduct molecules (>=2 distinct adducts, unique generic scaffolds, N up to 800)
    # Build formula exact-mass table from all formulas present in PubChem tier + selected_mols
    formula_mass_map = {}
    for m in selected_mols:
        formula_mass_map[m["formula"]] = m["mass"]
    # Also load formulas from pool_meta.parquet if available to get realistic dense competing formulas within 10 ppm!
    pool_meta_p = next((p for p in INPUT.rglob("pool_meta.parquet") if "casmi26-v2-pool" in str(p)), None)
    if pool_meta_p is not None:
        pm_tbl = pq.read_table(pool_meta_p, columns=["smiles", "mass"])
        pm_smis = pm_tbl.column("smiles").to_pylist()
        pm_masses = pm_tbl.column("mass").to_pylist()
        # Sample unique formulas across mass range
        step = max(1, len(pm_smis) // 60000)
        for smi, ms in zip(pm_smis[::step], pm_masses[::step]):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and len(Chem.GetMolFrags(mol)) == 1 and Chem.GetFormalCharge(mol) == 0:
                f = CalcMolFormula(mol)
                if f not in formula_mass_map:
                    formula_mass_map[f] = float(CalcExactMolWt(mol))
    sorted_f_items = sorted(formula_mass_map.items(), key=lambda kv: kv[1])
    f_names = [kv[0] for kv in sorted_f_items]
    f_masses = np.array([kv[1] for kv in sorted_f_items], dtype=np.float64)
    print(f"Formula library for IVW mass consensus: {len(f_names)} distinct formulas", flush=True)

    multi_mols = [m for m in selected_mols if len(m["adducts"]) >= 2][:1000]
    ivw_rows = []
    for m in multi_mols:
        scans = mol_scans[m["ik"]]
        # Keep only valid scans within 15 ppm of true mass (filter out misannotated adduct labels in raw DB if >25 ppm,
        # or keep realistic measurement errors up to 20 ppm!)
        valid_scans = []
        for ad, prec, inst, lib in scans:
            if ad not in ADDUCT_MASS:
                continue
            m_neut = prec - ADDUCT_MASS[ad]
            if abs(m_neut - m["mass"]) <= max(0.015, prec * 20e-6):
                inst_l = inst.lower()
                ppm_sig = 2.5 if ("orbitrap" in inst_l or "ft" in inst_l) else (4.5 if "timstof" in inst_l else 7.0)
                if "2H2O" in ad or "K" in ad:
                    ppm_sig *= 1.25
                valid_scans.append((ad, prec, m_neut, max(0.0005, prec * ppm_sig * 1e-6), inst_l))
        distinct_ads = {x[0] for x in valid_scans}
        if len(distinct_ads) < 2:
            continue
        # Competing formulas within 10 ppm of neutral mass
        tol = max(0.005, m["mass"] * 10e-6)
        lo = int(np.searchsorted(f_masses, m["mass"] - tol, "left"))
        hi = int(np.searchsorted(f_masses, m["mass"] + tol, "right"))
        comp_forms = list(zip(f_names[lo:hi], f_masses[lo:hi]))
        if len(comp_forms) < 3 or m["formula"] not in {cf[0] for cf in comp_forms}:
            continue

        # 1) Single-scan estimate (first non-H scan, or first scan)
        non_h = [x for x in valid_scans if x[0] != "[M+H]+"]
        single = non_h[0] if non_h else valid_scans[0]
        m_single = single[2]

        # 2) Simple unweighted median across scans
        all_ms = sorted(x[2] for x in valid_scans)
        m_median = all_ms[len(all_ms) // 2]

        # 3) Cross-scan IVW consensus (grouped by adduct, weighted by 1/sigma^2)
        by_ad = defaultdict(list)
        for ad, prec, mn, sig, _ in valid_scans:
            by_ad[ad].append((mn, sig))
        ad_ests = []
        for ad, items in by_ad.items():
            ms = sorted(x[0] for x in items)
            med = ms[len(ms) // 2]
            sig_eff = items[0][1] / math.sqrt(len(items))
            emp_var = sum((x - med) ** 2 for x in ms) / max(1, len(ms)) if len(ms) > 1 else 0.0
            ad_ests.append((med, sig_eff ** 2 + emp_var / max(1, len(ms))))
        w_sum = sum(1.0 / v for _, v in ad_ests)
        m_ivw = sum(mn / v for mn, v in ad_ests) / w_sum

        # 4) Shifted-mass control (+0.005 Da systematic offset)
        m_shifted = m_ivw + 0.005

        def f_rank_err(est_mass):
            ordered = sorted(comp_forms, key=lambda cf: (abs(cf[1] - est_mass), cf[0]))
            return next(i + 1 for i, cf in enumerate(ordered) if cf[0] == m["formula"])

        def f_rank_chi2():
            ordered = sorted(comp_forms, key=lambda cf: (sum(((cf[1] - mn) ** 2) / v for mn, v in ad_ests), cf[0]))
            return next(i + 1 for i, cf in enumerate(ordered) if cf[0] == m["formula"])

        err_single_ppm = abs(m_single - m["mass"]) / m["mass"] * 1e6
        err_median_ppm = abs(m_median - m["mass"]) / m["mass"] * 1e6
        err_ivw_ppm = abs(m_ivw - m["mass"]) / m["mass"] * 1e6

        ivw_rows.append(dict(
            ik=m["ik"], scaffold=m["scaffold"], n_adducts=len(distinct_ads), n_scans=len(valid_scans),
            n_comp_formulas=len(comp_forms),
            err_single_ppm=err_single_ppm, err_median_ppm=err_median_ppm, err_ivw_ppm=err_ivw_ppm,
            single_rank=f_rank_err(m_single), median_rank=f_rank_err(m_median),
            ivw_rank=f_rank_err(m_ivw), chi2_rank=f_rank_chi2(), shift_rank=f_rank_err(m_shifted),
        ))

    def eval_form_ranks(rows, col):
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

    ivw_summary = dict(
        n=len(ivw_rows),
        mean_n_competing_formulas=round(float(np.mean([r["n_comp_formulas"] for r in ivw_rows])), 2) if ivw_rows else 0,
        median_abs_err_ppm=dict(
            single_scan=round(float(np.median([r["err_single_ppm"] for r in ivw_rows])), 3) if ivw_rows else 0,
            unweighted_median=round(float(np.median([r["err_median_ppm"] for r in ivw_rows])), 3) if ivw_rows else 0,
            ivw_consensus=round(float(np.median([r["err_ivw_ppm"] for r in ivw_rows])), 3) if ivw_rows else 0,
        ),
        mean_abs_err_ppm=dict(
            single_scan=round(float(np.mean([r["err_single_ppm"] for r in ivw_rows])), 3) if ivw_rows else 0,
            unweighted_median=round(float(np.mean([r["err_median_ppm"] for r in ivw_rows])), 3) if ivw_rows else 0,
            ivw_consensus=round(float(np.mean([r["err_ivw_ppm"] for r in ivw_rows])), 3) if ivw_rows else 0,
        ),
        formula_ranking=dict(
            single_scan=eval_form_ranks(ivw_rows, "single_rank"),
            unweighted_median=eval_form_ranks(ivw_rows, "median_rank"),
            ivw_consensus=eval_form_ranks(ivw_rows, "ivw_rank"),
            ivw_chi2=eval_form_ranks(ivw_rows, "chi2_rank"),
            shifted_5mda_control=eval_form_ranks(ivw_rows, "shift_rank"),
        ),
        contrasts=dict(
            ivw_vs_single=paired_scaffold_ci(ivw_rows, "ivw_rank", "single_rank"),
            ivw_vs_median=paired_scaffold_ci(ivw_rows, "ivw_rank", "median_rank"),
            ivw_vs_shift=paired_scaffold_ci(ivw_rows, "ivw_rank", "shift_rank"),
        ),
    )
    print("D2c Part 2 IVW Neutral Mass Consensus:", json.dumps(ivw_summary, indent=2), flush=True)

    # Save frozen model weights & full result
    model_pack = dict(
        status="FROZEN_ZERO_LEAKAGE",
        feature_names=feat_names,
        formula_only_idx=form_idx,
        weights=frozen_weights,
    )
    (OUTPUT / "d2c_physics_model.json").write_text(json.dumps(model_pack, indent=2) + "\n")

    result = dict(
        status="COMPLETE",
        elapsed_seconds=round(time.time() - t0, 1),
        rdkit_metric=rdBase.rdkitVersion,
        unique_scaffolds_cv=len(selected_mols),
        adduct_auroc_5fold_scaffold_cv=adduct_cv_metrics,
        isomer_rerank_fold0_held_scaffold=isomer_rerank_summary,
        ivw_neutral_mass_consensus=ivw_summary,
    )
    (OUTPUT / "d2c_adduct_chem_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved d2c_adduct_chem_result.json & d2c_physics_model.json", flush=True)


if __name__ == "__main__":
    main()
