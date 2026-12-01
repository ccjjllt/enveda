#!/usr/bin/env python3
"""Unified BioExtract-MA200 (Zero-Leakage D2a/D2b/D2c) + E18057 Blind GPU Forward Physics (D2a/D2b).
- E18057 part is strictly label-free (scores only, detached grading on jiyujia CPU).
- BioExtract-MA200 part evaluates 200 strictly zero-leakage scaffold-disjoint molecules (103 [M+Na]+, 13 [M+NH4]+, 121 multi-adduct).
"""

import base64
import gzip
import hashlib
import importlib.util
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
FA_MINUS_H = 46.005479304 - PROTON
SHIFT_DA = 0.073

ADDUCT_SPEC = {
    "[M+H]+": (1.0, PROTON), "[M+Na]+": (1.0, NA), "[M+NH4]+": (1.0, NH4),
    "[M-H2O+H]+": (1.0, PROTON - WATER), "[M-2H2O+H]+": (1.0, PROTON - 2.0 * WATER),
    "[M-H]-": (1.0, -PROTON), "[M-H2O-H]-": (1.0, -PROTON - WATER),
    "[M+CH2O2-H]-": (1.0, FA_MINUS_H), "[M+Cl]-": (1.0, 34.968852682 + 0.000548580),
    "[2M+H]+": (2.0, PROTON), "[2M+Na]+": (2.0, NA), "[2M-H]-": (2.0, -PROTON),
}
ADDUCT_ALIASES = {
    "[M+FA-H]-": "[M+CH2O2-H]-", "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+", "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-", "[M+H3N+H]+": "[M+NH4]+",
}
ELEMENT_MASS = {
    "H": 1.00782503223, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957,
    "F": 18.99840316273, "P": 30.97376199842, "S": 31.9720711744,
    "Cl": 34.968852682, "Br": 78.9183376, "I": 126.9044719,
}

# Injected at packaging time (ZERO E18057 labels!)
E18057_PACK_B85 = "__OPTIONAL_E18057_PACK_B85__"
E18057_PACK_SHA256 = "__OPTIONAL_E18057_PACK_SHA256__"
D2C_MODEL_B85 = "__OPTIONAL_D2C_MODEL_B85__"


def canon_adduct(raw):
    s = str(raw or "").strip()
    return ADDUCT_ALIASES.get(s, s)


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
    wheels_dir = next(c for c in [ice_pkg / "wheels", *(p.parent for p in INPUT.rglob("*.whl.ice"))]
                      if c.is_dir() and (list(c.glob("*.whl.ice")) or list(c.glob("*.whl"))))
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
    pkg, site = Path(pkg_dir), Path(site_dir)
    site.mkdir(parents=True, exist_ok=True)
    mark = site / ".ice_site_ok"
    src = sorted(list((pkg / "wheels").glob("*.whl.ice")) + list((pkg / "wheels").glob("*.whl")))
    want = "\n".join(w.name for w in src)
    if mark.is_file() and mark.read_text() == want:
        return
    compatible = set(sys_tags())
    keep = [w for w in src if not w.name.lower().startswith("rdkit")]
    for path in sorted(list((pkg / "wheels").glob("rdkit-2025.3.6-*.whl*")) + list(INPUT.rglob("rdkit-2025.3.6-*.whl*"))):
        nm = path.name[:-4] if path.name.endswith(".ice") else path.name
        try:
            _, ver, _, tags = parse_wheel_filename(nm)
        except Exception:
            continue
        if str(ver) == "2025.3.6" and compatible.intersection(tags):
            keep.append(path)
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
    visited, stack = {origin}, [origin]
    while stack:
        j = stack.pop()
        for nb, bidx in adj[j]:
            if bidx not in blocked and nb not in visited:
                visited.add(nb); stack.append(nb)
    return visited


def _closed_shell(form):
    dbe2 = 2 * form["C"] + 2 + form["N"] + form["P"] - form["H"] - form["F"] - form["Cl"] - form["Br"] - form["I"]
    return dbe2 >= 0 and dbe2 % 2 == 0


def rr8_fragments(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() > 100 or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
           or a.GetSymbol() not in ELEMENT_MASS or a.GetSymbol() == "H" for a in mol.GetAtoms()):
        return None
    n = mol.GetNumAtoms()
    nm_tot = float(CalcExactMolWt(mol))
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    atoms = [Counter({s: 1, "H": a.GetTotalNumHs()}) for a, s in zip(mol.GetAtoms(), syms)]
    total = sum(atoms, Counter())
    adj = [[] for _ in range(n)]
    endpoints, bridges = [], []
    for b in mol.GetBonds():
        i, j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        endpoints.append((i, j))
        adj[i].append((j, k)); adj[j].append((i, k))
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
                if not _closed_shell(total - frag):
                    continue
                nm = math.fsum(ELEMENT_MASS[el] * cnt for el, cnt in frag.items())
                if nm + PROTON < 35.0 or nm_tot - nm < 15.0:
                    continue
                rnm = round(nm, 5)
                prio = (len(cut), abs(sh))
                if rnm not in hyps or prio < hyps[rnm]:
                    hyps[rnm] = prio
    return nm_tot, sorted(sorted(hyps, key=lambda m: (hyps[m], m))[:192])


def rr8_score_candidates(cands, spectra_list, adduct_mass=PROTON):
    import numpy as np
    frag_data = [rr8_fragments(s) for s in cands]
    n_c = len(cands)
    cov_s, excl_s, frac_s = np.zeros(n_c), np.zeros(n_c), np.zeros(n_c)
    valid = 0
    for sp in spectra_list:
        prec = float(sp["prec"])
        pairs = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"])
                 if math.isfinite(m) and math.isfinite(it) and 35.0 <= m <= prec - 15.0 and it > 0]
        if len(pairs) < 4:
            continue
        pairs.sort(key=lambda x: (-x[1], x[0]))
        pairs = pairs[:64]
        mz = np.array([p[0] for p in pairs])
        it = np.array([p[1] for p in pairs])
        w = np.sqrt(it); w /= max(w.sum(), 1e-12)
        losses = prec - mz
        hits = np.zeros((n_c, len(mz)), dtype=bool)
        for ci, fd in enumerate(frag_data):
            if fd is None or not fd[1]:
                continue
            neutral, cuts = fd
            arr = np.asarray(cuts)
            direct, comp = arr + adduct_mass, neutral - arr
            d_ok = (np.abs(mz[:, None] - direct[None, :]) <= np.maximum(0.01, direct * 20e-6)[None, :]).any(axis=1)
            l_ok = (np.abs(losses[:, None] - comp[None, :]) <= np.maximum(0.01, comp * 20e-6)[None, :]).any(axis=1)
            hits[ci] = d_ok | l_ok
        sup = hits.sum(axis=0)
        cov_s += hits @ w
        excl_s += (hits & (sup[None, :] <= max(1, n_c // 4))) @ w
        frac_s += hits.mean(axis=1)
        valid += 1
    if valid == 0:
        return {s: 0.0 for s in cands}
    def _z(a):
        sd = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
        return (a - float(np.mean(a))) / sd if sd > 1e-12 else np.zeros_like(a)
    comb = 0.5 * _z(cov_s / valid) + 0.3 * _z(excl_s / valid) + 0.2 * _z(frac_s / valid)
    return {s: round(float(comb[i]), 5) for i, s in enumerate(cands)}


def shift_spectra(spectra, delta_da=SHIFT_DA):
    out = []
    for sp in spectra:
        prec = float(sp["prec"])
        kept = [(m + delta_da, it) for m, it in zip(sp["mz"], sp["it"]) if 0 < m + delta_da <= prec + 2.0]
        if not kept:
            kept = [(m + delta_da, it) for m, it in zip(sp["mz"], sp["it"]) if m + delta_da > 0]
        sp2 = dict(sp); sp2["mz"], sp2["it"] = [p[0] for p in kept], [p[1] for p in kept]
        out.append(sp2)
    return out


def deammoniate_spectra(spectra, crop=True, override_ce=None, donor_m_neutral=None):
    out = []
    for sp in spectra:
        prec_nh4 = float(sp["prec"])
        m_neut = donor_m_neutral if donor_m_neutral is not None else (prec_nh4 - NH4)
        prec_h = (prec_nh4 - NH4) + PROTON
        cutoff = m_neut + 1.02 if crop else prec_nh4 + 2.0
        kept = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"]) if 0 < m <= cutoff and it > 0]
        if not kept:
            kept = [(float(m), float(it)) for m, it in zip(sp["mz"], sp["it"]) if m > 0 and it > 0][:4]
        sp2 = dict(sp)
        sp2["mz"], sp2["it"] = [p[0] for p in kept], [p[1] for p in kept]
        sp2["prec"] = prec_h; sp2["adduct"] = "[M+H]+"; sp2["mode"] = "positive"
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


def rr25(rk):
    return 1.0 / rk if 0 < rk <= 25 else 0.0


def eval_ranks(rows, col):
    n = len(rows)
    if not n:
        return {"n": 0}
    rks = [r[col] for r in rows]
    return dict(n=n, mrr25=float(sum(rr25(r) for r in rks) / n),
                top1=int(sum(r == 1 for r in rks)), top5=int(sum(0 < r <= 5 for r in rks)),
                top25=int(sum(0 < r <= 25 for r in rks)))


def paired_scaffold_ci(rows, col_a, col_b, seed=20261201, n_boot=4000):
    import numpy as np
    if not rows:
        return {"n": 0}
    by_scaf = defaultdict(list)
    for r in rows:
        by_scaf[r["scaffold"]].append(rr25(r[col_a]) - rr25(r[col_b]))
    scafs = sorted(by_scaf.keys())
    deltas = [rr25(r[col_a]) - rr25(r[col_b]) for r in rows]
    sums = np.array([sum(by_scaf[s]) for s in scafs])
    cnts = np.array([len(by_scaf[s]) for s in scafs])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scafs), size=(n_boot, len(scafs)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    return dict(n=len(rows), unique_scaffolds=len(scafs), delta_mrr25=float(sum(deltas) / len(rows)),
                ci95_scaffold=[float(lo), float(hi)],
                improved=int(sum(d > 1e-12 for d in deltas)), worsened=int(sum(d < -1e-12 for d in deltas)),
                top1_delta=int(sum(r[col_a] == 1 for r in rows) - sum(r[col_b] == 1 for r in rows)),
                top5_delta=int(sum(0 < r[col_a] <= 5 for r in rows) - sum(0 < r[col_b] <= 5 for r in rows)))


def make_chem_tools():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    smarts_defs = [
        ("carboxylic_acid", "[CX3](=O)[OX2H1]"), ("sulfonic_phosphoric", "[SX4,PX4](=O)[OX2H1]"),
        ("phenol", "[OX2H][cX3]:[c]"), ("beta_dicarbonyl_enol", "[CX3](=O)[CH2,CH1][CX3](=O)"),
        ("imide_tetrazole", "[NX3H1]([CX3]=O)[CX3]=O"), ("aliphatic_oh", "[CX4][OX2H]"),
        ("tert_alcohol", "[CX4;H0]([#6])([#6])([#6])[OX2H]"), ("sec_alcohol", "[CX4;H1]([#6])([#6])[OX2H]"),
        ("allylic_benzylic_oh", "[$([CX4]([OX2H])[CX3]=[CX3]),$([CX4]([OX2H])c)]"),
        ("hemiacetal_acetal_glycoside", "[CX4]([OX2])([OX2])[#6]"),
        ("aliphatic_amine", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$([N+](=O)[O-]);!a]"),
        ("pyridine_basic_n", "[nX2]"), ("guanidine_amidine", "[NX3][CX3](=[NX2])[NX3,#6]"),
        ("amide", "[NX3][CX3](=[OX1])"), ("ester", "[#6][CX3](=O)[OX2H0][#6]"),
        ("lactone", "[#6;R][CX3;R](=O)[OX2H0;R][#6;R]"), ("ether", "[OD2]([#6])[#6]"),
        ("ketone_aldehyde", "[#6][CX3](=O)[#6,#1]"), ("polyether_chain", "[OX2][CX4][CX4][OX2]"),
        ("sugar_ring", "[C;R]1([O;H1,H0])[C;R]([O;H1,H0])[C;R]([O;H1,H0])[C;R][O;R]1"),
    ]
    compiled = [(n, Chem.MolFromSmarts(p)) for n, p in smarts_defs]
    id_cache = {}

    def identify(smi):
        if smi in id_cache:
            return id_cache[smi]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            id_cache[smi] = None; return None
        Chem.RemoveStereochemistry(mol)
        can = taut.Canonicalize(mol)
        k = Chem.MolToInchiKey(can)[:14]
        if len(k) != 14:
            id_cache[smi] = None; return None
        heavy = tuple(sorted(Counter(a.GetSymbol() for a in can.GetAtoms() if a.GetSymbol() != "H").items()))
        id_cache[smi] = (k, heavy)
        return id_cache[smi]

    def mol_fm(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
            return None, None, 0
        if any(a.GetSymbol() not in ELEMENT_MASS for a in mol.GetAtoms()):
            return None, None, 0
        return rdMolDescriptors.CalcMolFormula(mol), float(rdMolDescriptors.CalcExactMolWt(mol)), mol.GetNumHeavyAtoms()

    def physchem(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        feats, counts = [], {}
        for nm, pat in compiled:
            c = len(mol.GetSubstructMatches(pat)) if pat is not None else 0
            counts[nm] = c; feats.append(float(min(c, 12)))
        n_o = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "O")
        n_n = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "N")
        n_s = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "S")
        dehyd = counts["aliphatic_oh"] + counts["hemiacetal_acetal_glycoside"] + counts["carboxylic_acid"]
        has_ac = int((counts["carboxylic_acid"] + counts["sulfonic_phosphoric"] + counts["phenol"]
                      + counts["beta_dicarbonyl_enol"] + counts["imide_tetrazole"]) > 0)
        has_bn = int((counts["aliphatic_amine"] + counts["pyridine_basic_n"] + counts["guanidine_amidine"]) > 0)
        ox_no_am = float((counts["ester"] + counts["lactone"] + counts["ether"] + counts["ketone_aldehyde"])
                         * (1.0 if not has_bn else 0.1))
        feats.extend([
            float(n_o), float(n_n), float(n_s), float(mol.GetNumHeavyAtoms()),
            float(Lipinski.NumHDonors(mol)), float(Lipinski.NumHAcceptors(mol)),
            float(rdMolDescriptors.CalcTPSA(mol)) / 100.0, float(Descriptors.MolLogP(mol)),
            float(dehyd), float(dehyd >= 1), float(dehyd >= 2), float(has_ac), float(has_bn), ox_no_am,
        ])
        return feats

    return identify, mol_fm, physchem


def hard_physics_penalty(feats, adduct):
    ad = canon_adduct(adduct)
    n_o, n_n, hbd, dehyd = feats[20], feats[21], feats[24], feats[28]
    has_acidic, has_basic_n, ox_coord = feats[31], feats[32], feats[33]
    if ad == "[M-H2O+H]+":
        return -5.0 if n_o < 1 else (-1.5 if dehyd < 1 else 0.3 * min(dehyd, 4))
    if ad == "[M-2H2O+H]+":
        return -5.0 if n_o < 2 else (-2.0 if dehyd < 2 else 0.35 * min(dehyd, 5))
    if ad == "[M-H]-":
        if hbd < 1: return -4.0
        if has_acidic: return 1.0 + 0.3 * (feats[0] + feats[1] + 0.5 * feats[2])
        return -1.2 if has_basic_n else -0.3
    if ad == "[M+CH2O2-H]-":
        return -3.0 if n_o < 1 else (0.25 * min(n_o, 8) + 0.3 * min(hbd, 4) - (0.8 if has_basic_n else 0.0))
    if ad == "[M+NH4]+":
        return -3.0 if n_o < 1 else (0.2 * min(ox_coord, 8) - (1.2 if has_basic_n else 0.0))
    if ad == "[M+Na]+":
        return -2.5 if (n_o < 1 and n_n < 1) else 0.15 * min(n_o, 10)
    return 0.0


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


def query_25_pool(stores, target_mass, target_form, truth_smi, identify, mol_fm):
    import numpy as np
    width = max(0.005, target_mass * 10e-6)
    truth_id = identify(truth_smi)
    if truth_id is None:
        return None
    best = {}
    for sname, (mass, off, buf, extras) in stores.items():
        lo = int(np.searchsorted(mass, target_mass - width, "left"))
        hi = int(np.searchsorted(mass, target_mass + width, "right"))
        if lo >= hi:
            continue
        for idx in range(lo, min(hi, lo + 3500)):
            a, b = int(off[idx]), int(off[idx + 1])
            smi = bytes(buf[a:b]).decode("ascii", errors="ignore")
            if not smi or "." in smi:
                continue
            f, _, ha = mol_fm(smi)
            if f != target_form or ha > 60:
                continue
            cid_id = identify(smi)
            if cid_id is None:
                continue
            sc = 1.0 if sname == "tier" else 0.0
            for k, arr in extras.items():
                v = float(arr[idx])
                sc += (-0.15 * math.log1p(max(v, 0.0))) if k == "cids" else (1.2 * math.log1p(max(v, 0.0)))
            tie = int.from_bytes(hashlib.sha256(smi.encode()).digest()[:4], "big") / 2**32
            tot = sc + 1e-4 * tie
            if cid_id not in best or tot > best[cid_id][0]:
                best[cid_id] = (tot, smi)
            if len(best) >= 200:
                break
    if truth_id in best:
        best[truth_id] = (best[truth_id][0], truth_smi)
    else:
        if len(best) < 4:
            return None
        others = sorted((v[0] for v in best.values()), reverse=True)
        best[truth_id] = (others[min(len(others) - 1, min(10, len(others) // 2))], truth_smi)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
    if len(ranked) < 5:
        return None
    top25 = ranked[:25]
    if truth_id not in {k for k, _ in top25}:
        top25[-1] = (truth_id, best[truth_id])
        top25.sort(key=lambda kv: -kv[1][0])
    smis = [v[1] for _, v in top25]
    base_s = [1.0 / (i + 1) for i in range(len(smis))]
    trk = next(i + 1 for i, (k, _) in enumerate(top25) if k == truth_id)
    return dict(cands=smis, base_scores=base_s, truth_id=truth_id, prior_rank=trk)


def main():
    t0 = time.time()
    bootstrap_metric_rdkit()
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    print("Metric RDKit:", rdBase.rdkitVersion, flush=True)
    identify, mol_fm, physchem = make_chem_tools()
    ice_pkg, gl_pkg, wheels_dir = locate_model_packages()
    ice_mod = load_module(ice_pkg / "fuse.py", "ice_fuse")
    gl_mod = load_module(gl_pkg / "gl_fuse.py", "gl_fuse")
    work = Path("/tmp/bioextract_e18057_work")
    work.mkdir(parents=True, exist_ok=True)
    site_dir = work / "ice_site"
    preseed_site(ice_pkg, site_dir)

    requests = []

    # ============================================================
    # PART 1: E18057 Blind GPU Forward (15 NH4 + 3 Na, ZERO LABELS)
    # ============================================================
    e180_rr8, e180_wrong_meta, has_e180 = {}, {}, False
    if not E18057_PACK_B85.startswith("__OPTIONAL"):
        raw_gz = base64.b85decode(E18057_PACK_B85.encode("ascii"))
        if hashlib.sha256(raw_gz).hexdigest() != E18057_PACK_SHA256:
            raise ValueError("E18057 pack SHA mismatch!")
        pack = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
        queries = pack["queries"]
        has_e180 = True
        by_ad = defaultdict(list)
        for mid, q in queries.items():
            by_ad[q["primary_adduct"]].append(mid)
        for mid, q in sorted(queries.items()):
            ad = q["primary_adduct"]
            cands = [c["smiles"] for c in q["candidates"]]
            prim_scans = [s for s in q["spectra"] if s["adduct"] == ad] or q["spectra"]
            prec0 = float(prim_scans[0]["prec"])
            others = sorted([om for om in by_ad[ad] if om != mid],
                            key=lambda om: (abs(float(queries[om]["spectra"][0]["prec"]) - prec0), om))
            donor_mid = others[0] if others else None
            d_scans = [s for s in queries[donor_mid]["spectra"] if s["adduct"] == ad] if donor_mid else []
            d_prec0 = float(d_scans[0]["prec"]) if d_scans else prec0
            w_scans = [dict(sp, mz=list(d_scans[i % len(d_scans)]["mz"]), it=list(d_scans[i % len(d_scans)]["it"]))
                       for i, sp in enumerate(prim_scans)] if d_scans else []
            e180_wrong_meta[mid] = dict(donor_mid=donor_mid, gap_da=round(abs(d_prec0 - prec0), 4))
            if ad == "[M+Na]+":
                requests.append(dict(mid=f"e180:{mid}:real", cands=cands, spectra=prim_scans))
                requests.append(dict(mid=f"e180:{mid}:shift", cands=cands, spectra=shift_spectra(prim_scans)))
                if w_scans:
                    requests.append(dict(mid=f"e180:{mid}:wrong", cands=cands, spectra=w_scans))
                e180_rr8[mid] = dict(
                    real=rr8_score_candidates(cands, prim_scans, NA),
                    shift=rr8_score_candidates(cands, shift_spectra(prim_scans), NA),
                    wrong=rr8_score_candidates(cands, w_scans, NA) if w_scans else {},
                )
            elif ad == "[M+NH4]+":
                for ce in (20.0, 40.0, 60.0):
                    tag = f"ce{int(ce)}"
                    requests.append(dict(mid=f"e180:{mid}:real_{tag}", cands=cands,
                                         spectra=deammoniate_spectra(prim_scans, crop=True, override_ce=ce)))
                    requests.append(dict(mid=f"e180:{mid}:shift_{tag}", cands=cands,
                                         spectra=deammoniate_spectra(shift_spectra(prim_scans), crop=True, override_ce=ce)))
                    if w_scans:
                        requests.append(dict(mid=f"e180:{mid}:wrong_{tag}", cands=cands,
                                             spectra=deammoniate_spectra(w_scans, crop=True, override_ce=ce, donor_m_neutral=d_prec0 - NH4)))
                requests.append(dict(mid=f"e180:{mid}:real_native", cands=cands, spectra=deammoniate_spectra(prim_scans, crop=True)))
                requests.append(dict(mid=f"e180:{mid}:real_minus10", cands=cands, spectra=deammoniate_spectra(prim_scans, crop=True, override_ce="minus10")))
                requests.append(dict(mid=f"e180:{mid}:real_sum", cands=cands, spectra=deammoniate_spectra(prim_scans, crop=True, override_ce="sum")))
                requests.append(dict(mid=f"e180:{mid}:uncropped_sum", cands=cands, spectra=deammoniate_spectra(prim_scans, crop=False, override_ce="sum")))
                e180_rr8[mid] = dict(
                    real=rr8_score_candidates(cands, deammoniate_spectra(prim_scans, crop=True), PROTON),
                    shift=rr8_score_candidates(cands, deammoniate_spectra(shift_spectra(prim_scans), crop=True), PROTON),
                    wrong=rr8_score_candidates(cands, deammoniate_spectra(w_scans, crop=True, donor_m_neutral=d_prec0 - NH4), PROTON) if w_scans else {},
                )
        print(f"Queued {len(requests)} E18057 blind forward requests", flush=True)

    # ============================================================
    # PART 2: BioExtract-MA200 (200 zero-leakage multi-adduct mols)
    # ============================================================
    ma_blind_pq = next(p for p in INPUT.rglob("test.parquet") if "bioextract-ma200-blind" in str(p))
    ma_lbl_pq = next(p for p in INPUT.rglob("labels.parquet") if "bioextract-ma200-labels" in str(p))
    ma_df = pd.read_parquet(ma_blind_pq)
    ma_lbls = {r["molecule_id"]: r for r in pq.read_table(ma_lbl_pq).to_pylist()}
    ma_scans = defaultdict(list)
    for r in ma_df.itertuples(index=False):
        ce_raw = getattr(r, "collision_energy_ev", None)
        ce_ev = [float(x) for x in ce_raw] if (ce_raw is not None and len(ce_raw)) else None
        ma_scans[str(r.molecule_id)].append(dict(
            mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
            prec=float(r.precursor_mz), adduct=canon_adduct(r.adduct),
            mode=str(r.ionization_mode), instrument=str(r.instrument_type),
            ce_ev=ce_ev, ce_orig=str(r.collision_energy_orig) if r.collision_energy_orig is not None else None,
            ce_units=str(r.collision_energy_orig_units) if r.collision_energy_orig_units is not None else None,
        ))
    print(f"Loaded BioExtract-MA200: {len(ma_lbls)} mols, {len(ma_df)} scans", flush=True)

    stores = load_pubchem_stores()
    ma_pools = {}
    for mid, lbl in sorted(ma_lbls.items()):
        p = query_25_pool(stores, float(lbl["exact_mass"]), lbl["formula"], lbl["truth_smiles"], identify, mol_fm)
        if p is not None:
            ma_pools[mid] = p
    print(f"Built 25-cand same-formula PubChem pools for {len(ma_pools)}/200 BioExtract-MA200 molecules", flush=True)

    # Queue BioExtract-MA200 D2a ([M+Na]+) & D2b ([M+NH4]+) GPU requests
    ma_na_cases, ma_nh4_cases = {}, {}
    for mid, p in ma_pools.items():
        sps = ma_scans[mid]
        na_s = [s for s in sps if s["adduct"] == "[M+Na]+" and s["mode"] == "positive" and len(s["mz"]) >= 4]
        nh4_s = [s for s in sps if s["adduct"] == "[M+NH4]+" and s["mode"] == "positive" and len(s["mz"]) >= 4]
        mh_s = [s for s in sps if s["adduct"] == "[M+H]+" and s["mode"] == "positive" and len(s["mz"]) >= 4]
        if na_s:
            ma_na_cases[mid] = dict(mid=mid, pool=p, scans=na_s, scaffold=ma_lbls[mid]["generic_scaffold"] or mid,
                                    pool_masked=bool(ma_lbls[mid]["pool_masked"]), prec=na_s[0]["prec"],
                                    inst="Orbitrap" if any(k in na_s[0]["instrument"].lower() for k in ("orbitrap", "ft", "exactive")) else "QTOF_other")
        if nh4_s:
            ma_nh4_cases[mid] = dict(mid=mid, pool=p, scans=nh4_s, mh_scans=mh_s,
                                     scaffold=ma_lbls[mid]["generic_scaffold"] or mid, prec=nh4_s[0]["prec"])

    for mid, c in ma_na_cases.items():
        others = sorted([(abs(o["prec"] - c["prec"]), om, o["scans"]) for om, o in ma_na_cases.items()
                         if om != mid and o["scaffold"] != c["scaffold"]], key=lambda x: (x[0], x[1]))
        if not others:
            others = sorted([(abs(o["prec"] - c["prec"]), om, o["scans"]) for om, o in ma_na_cases.items() if om != mid], key=lambda x: (x[0], x[1]))
        d_sps = others[0][2]
        w_sps = [dict(sp, mz=list(d_sps[i % len(d_sps)]["mz"]), it=list(d_sps[i % len(d_sps)]["it"])) for i, sp in enumerate(c["scans"])]
        c["wrong_scans"] = w_sps
        requests.append(dict(mid=f"ma_na:{mid}:real", cands=c["pool"]["cands"], spectra=c["scans"]))
        requests.append(dict(mid=f"ma_na:{mid}:shift", cands=c["pool"]["cands"], spectra=shift_spectra(c["scans"])))
        requests.append(dict(mid=f"ma_na:{mid}:wrong", cands=c["pool"]["cands"], spectra=w_sps))

    for mid, c in ma_nh4_cases.items():
        others = sorted([(abs(o["prec"] - c["prec"]), om, o["scans"]) for om, o in ma_nh4_cases.items()
                         if om != mid and o["scaffold"] != c["scaffold"]], key=lambda x: (x[0], x[1]))
        if not others:
            others = sorted([(abs(o["prec"] - c["prec"]), om, o["scans"]) for om, o in ma_nh4_cases.items() if om != mid], key=lambda x: (x[0], x[1]))
        d_sps = others[0][2]
        d_prec0 = d_sps[0]["prec"]
        w_sps = [dict(sp, mz=list(d_sps[i % len(d_sps)]["mz"]), it=list(d_sps[i % len(d_sps)]["it"])) for i, sp in enumerate(c["scans"])]
        c["wrong_scans"] = w_sps; c["donor_prec0"] = d_prec0
        for ce in (20.0, 40.0, 60.0):
            tag = f"ce{int(ce)}"
            requests.append(dict(mid=f"ma_nh4:{mid}:real_{tag}", cands=c["pool"]["cands"],
                                 spectra=deammoniate_spectra(c["scans"], crop=True, override_ce=ce)))
            requests.append(dict(mid=f"ma_nh4:{mid}:shift_{tag}", cands=c["pool"]["cands"],
                                 spectra=deammoniate_spectra(shift_spectra(c["scans"]), crop=True, override_ce=ce)))
            requests.append(dict(mid=f"ma_nh4:{mid}:wrong_{tag}", cands=c["pool"]["cands"],
                                 spectra=deammoniate_spectra(w_sps, crop=True, override_ce=ce, donor_m_neutral=d_prec0 - NH4)))
        requests.append(dict(mid=f"ma_nh4:{mid}:real_sum", cands=c["pool"]["cands"],
                             spectra=deammoniate_spectra(c["scans"], crop=True, override_ce="sum")))
        requests.append(dict(mid=f"ma_nh4:{mid}:uncropped_sum", cands=c["pool"]["cands"],
                             spectra=deammoniate_spectra(c["scans"], crop=False, override_ce="sum")))
        if c["mh_scans"]:
            requests.append(dict(mid=f"ma_nh4:{mid}:measured_mh", cands=c["pool"]["cands"], spectra=c["mh_scans"]))

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    budget_s = 4500.0 if dev == "cuda" else 18000.0
    print(f"Total unified forward requests (E18057 + BioExtract-MA200): {len(requests)}, device={dev}, budget_s={budget_s}", flush=True)
    gl_sc = gl_mod.run_gl(str(gl_pkg), requests, workdir=str(work / "gl_work"),
                          device=dev, budget_s=budget_s, site=str(site_dir), wheels=str(wheels_dir), extra_args=["--any-rdkit"])
    print(f"GLACIER done ({time.time()-t0:.1f}s), keys={len(gl_sc)}", flush=True)
    ice_sc = ice_mod.run_ice(str(ice_pkg), requests, workdir=str(work / "ice_work"),
                             device=dev, budget_s=budget_s, site=str(site_dir), extra_args=["--any-rdkit"])
    print(f"ICEBERG done ({time.time()-t0:.1f}s), keys={len(ice_sc)}", flush=True)

    # Export E18057 blind GPU scores (ZERO LABELS!)
    if has_e180:
        def strip_e180(d):
            return {k[5:]: {s: (round(float(v), 5) if v is not None and math.isfinite(v) else None) for s, v in sub.items()}
                    for k, sub in d.items() if k.startswith("e180:")}
        e180_out = dict(status="COMPLETE_BLIND_SCORES", labels_mounted=False, blind_pack_sha256=E18057_PACK_SHA256,
                        wrong_meta=e180_wrong_meta, ice=strip_e180(ice_sc), gl=strip_e180(gl_sc), rr8=e180_rr8)
        p_gz = OUTPUT / "e18057_d2ab_gpu_scores.json.gz"
        with gzip.open(p_gz, "wt", encoding="utf-8") as fh:
            json.dump(e180_out, fh, separators=(",", ":"), allow_nan=False)
        print(f"Exported {p_gz.name}: {p_gz.stat().st_size} bytes", flush=True)

    # Evaluate BioExtract-MA200 D2a ([M+Na]+)
    def rk_from(cands, truth_id, scores):
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
        return next((pos + 1 for pos, i in enumerate(order) if identify(cands[i]) == truth_id), 0)

    na_rows = []
    for mid, c in sorted(ma_na_cases.items()):
        cands, base_s, tid = c["pool"]["cands"], c["pool"]["base_scores"], c["pool"]["truth_id"]
        zb = z_norm(base_s)
        row = dict(mid=mid, scaffold=c["scaffold"], inst=c["inst"], pool_masked=c["pool_masked"], prior=c["pool"]["prior_rank"])
        for arm in ("real", "shift", "wrong"):
            zi = z_norm([ice_sc.get(f"ma_na:{mid}:{arm}", {}).get(s) for s in cands])
            zg = z_norm([gl_sc.get(f"ma_na:{mid}:{arm}", {}).get(s) for s in cands])
            row[f"{arm}_pure_ice"] = rk_from(cands, tid, zi)
            row[f"{arm}_pure_gl"] = rk_from(cands, tid, zg)
            row[f"{arm}_pure_dual"] = rk_from(cands, tid, [0.5 * a + 0.5 * b for a, b in zip(zi, zg)])
            row[f"{arm}_exp355_dual05"] = rk_from(cands, tid, [b + 0.5 * i + 0.5 * g for b, i, g in zip(zb, zi, zg)])
        na_rows.append(row)

    ma_d2a = {}
    for nm, sub in [("all", na_rows), ("Orbitrap", [r for r in na_rows if r["inst"] == "Orbitrap"]),
                    ("QTOF_other", [r for r in na_rows if r["inst"] != "Orbitrap"]),
                    ("pool_masked", [r for r in na_rows if r["pool_masked"]])]:
        ma_d2a[nm] = dict(
            n=len(sub), prior=eval_ranks(sub, "prior"),
            real_pure_ice=eval_ranks(sub, "real_pure_ice"), real_pure_gl=eval_ranks(sub, "real_pure_gl"),
            real_pure_dual=eval_ranks(sub, "real_pure_dual"), real_exp355_dual05=eval_ranks(sub, "real_exp355_dual05"),
            shift_exp355_dual05=eval_ranks(sub, "shift_exp355_dual05"), wrong_exp355_dual05=eval_ranks(sub, "wrong_exp355_dual05"),
            contrasts=dict(
                exp355_vs_prior=paired_scaffold_ci(sub, "real_exp355_dual05", "prior"),
                exp355_vs_shift=paired_scaffold_ci(sub, "real_exp355_dual05", "shift_exp355_dual05"),
                exp355_vs_wrong=paired_scaffold_ci(sub, "real_exp355_dual05", "wrong_exp355_dual05"),
                pure_dual_vs_shift=paired_scaffold_ci(sub, "real_pure_dual", "shift_pure_dual"),
                pure_dual_vs_wrong=paired_scaffold_ci(sub, "real_pure_dual", "wrong_pure_dual"),
            ),
        )

    # Evaluate BioExtract-MA200 D2b ([M+NH4]+)
    def agg_ce(d, prefix, cands):
        out = {}
        for s in cands:
            vs = [d.get(f"{prefix}_ce{ce}", {}).get(s) for ce in (20, 40, 60)]
            vs = [float(v) for v in vs if v is not None and math.isfinite(v)]
            out[s] = sum(vs) / len(vs) if vs else None
        return out

    nh4_rows = []
    for mid, c in sorted(ma_nh4_cases.items()):
        cands, base_s, tid = c["pool"]["cands"], c["pool"]["base_scores"], c["pool"]["truth_id"]
        zb = z_norm(base_s)
        rr_r = rr8_score_candidates(cands, deammoniate_spectra(c["scans"], crop=True), PROTON)
        rr_s = rr8_score_candidates(cands, deammoniate_spectra(shift_spectra(c["scans"]), crop=True), PROTON)
        rr_w = rr8_score_candidates(cands, deammoniate_spectra(c["wrong_scans"], crop=True, donor_m_neutral=c["donor_prec0"] - NH4), PROTON)
        row = dict(mid=mid, scaffold=c["scaffold"], prior=c["pool"]["prior_rank"], has_mh=bool(c["mh_scans"]))
        for arm, rrd in (("real", rr_r), ("shift", rr_s), ("wrong", rr_w)):
            zi = z_norm([agg_ce(ice_sc, f"ma_nh4:{mid}:{arm}", cands)[s] for s in cands])
            zg = z_norm([agg_ce(gl_sc, f"ma_nh4:{mid}:{arm}", cands)[s] for s in cands])
            zr = z_norm([rrd[s] for s in cands])
            row[f"{arm}_pure_dual"] = rk_from(cands, tid, [0.5 * a + 0.5 * b for a, b in zip(zi, zg)])
            row[f"{arm}_pure_dual_rr8"] = rk_from(cands, tid, [0.45 * a + 0.45 * b + 0.25 * r for a, b, r in zip(zi, zg, zr)])
            row[f"{arm}_prior_dual_rr8"] = rk_from(cands, tid, [b + 0.5 * i + 0.5 * g + 0.25 * r for b, i, g, r in zip(zb, zi, zg, zr)])
        for tag in ("real_sum", "uncropped_sum", "measured_mh"):
            if tag == "measured_mh" and not c["mh_scans"]:
                row[f"{tag}_pure_dual"] = 0; continue
            zi = z_norm([ice_sc.get(f"ma_nh4:{mid}:{tag}", {}).get(s) for s in cands])
            zg = z_norm([gl_sc.get(f"ma_nh4:{mid}:{tag}", {}).get(s) for s in cands])
            row[f"{tag}_pure_dual"] = rk_from(cands, tid, [0.5 * a + 0.5 * b for a, b in zip(zi, zg)])
        nh4_rows.append(row)

    ma_d2b = dict(
        n=len(nh4_rows), prior=eval_ranks(nh4_rows, "prior"),
        real_pure_dual=eval_ranks(nh4_rows, "real_pure_dual"),
        real_pure_dual_rr8=eval_ranks(nh4_rows, "real_pure_dual_rr8"),
        real_prior_dual_rr8=eval_ranks(nh4_rows, "real_prior_dual_rr8"),
        shift_prior_dual_rr8=eval_ranks(nh4_rows, "shift_prior_dual_rr8"),
        wrong_prior_dual_rr8=eval_ranks(nh4_rows, "wrong_prior_dual_rr8"),
        real_sum_pure_dual=eval_ranks(nh4_rows, "real_sum_pure_dual"),
        uncropped_sum_pure_dual=eval_ranks(nh4_rows, "uncropped_sum_pure_dual"),
        measured_mh_pure_dual=eval_ranks([r for r in nh4_rows if r["has_mh"]], "measured_mh_pure_dual"),
        contrasts=dict(
            prior_dual_rr8_vs_prior=paired_scaffold_ci(nh4_rows, "real_prior_dual_rr8", "prior"),
            prior_dual_rr8_vs_shift=paired_scaffold_ci(nh4_rows, "real_prior_dual_rr8", "shift_prior_dual_rr8"),
            prior_dual_rr8_vs_wrong=paired_scaffold_ci(nh4_rows, "real_prior_dual_rr8", "wrong_prior_dual_rr8"),
            pure_dual_vs_shift=paired_scaffold_ci(nh4_rows, "real_pure_dual", "shift_pure_dual"),
            pure_dual_vs_wrong=paired_scaffold_ci(nh4_rows, "real_pure_dual", "wrong_pure_dual"),
        ),
    )

    # Evaluate BioExtract-MA200 D2c (Physicochemical Ionization + Cross-Scan IVW Mass on all 200 mols / 121 multi-adduct)
    d2c_weights = {}
    if not D2C_MODEL_B85.startswith("__OPTIONAL"):
        d2c_weights = json.loads(gzip.decompress(base64.b85decode(D2C_MODEL_B85.encode())).decode("utf-8"))["weights"]

    d2c_rows = []
    for mid, p in sorted(ma_pools.items()):
        lbl = ma_lbls[mid]
        obs_ads = sorted({canon_adduct(a) for a in lbl["adducts"]})
        non_h_ads = [a for a in obs_ads if a != "[M+H]+"]
        if not non_h_ads:
            continue
        cands, base_s, tid = p["cands"], p["base_scores"], p["truth_id"]
        c_feats = [physchem(s) for s in cands]
        if any(f is None for f in c_feats):
            continue
        zb = z_norm(base_s)
        def sc_ads(ad_list):
            ll = [0.0] * len(cands)
            rl = [0.0] * len(cands)
            cnt = 0
            for ad in ad_list:
                rl = [a + hard_physics_penalty(f, ad) for a, f in zip(rl, c_feats)]
                w = d2c_weights.get(ad)
                if w:
                    mn, sc, cf, ic = w["mean"], w["scale"], w["coef"], w["intercept"]
                    for i, fv in enumerate(c_feats):
                        ll[i] += ic + sum(((fv[j] - mn[j]) / max(sc[j], 1e-9)) * cf[j] for j in range(len(cf)))
                    cnt += 1
            return ([v / cnt for v in ll] if cnt else ll), [v / max(1, len(ad_list)) for v in rl]

        ll_r, rl_r = sc_ads(obs_ads)
        ll_nh, rl_nh = sc_ads(non_h_ads)
        wrong_ad = "[M-H]-" if non_h_ads[0].endswith("+") else "[M+NH4]+"
        ll_w, rl_w = sc_ads([wrong_ad])
        zl_r, zr_r, zl_nh, zr_nh, zl_w, zr_w = (
            z_norm(ll_r), z_norm(rl_r), z_norm(ll_nh), z_norm(rl_nh), z_norm(ll_w), z_norm(rl_w)
        )
        d2c_rows.append(dict(
            mid=mid, scaffold=lbl["generic_scaffold"] or mid, n_ads=len(obs_ads),
            has_neg=int(any(a.endswith("-") for a in obs_ads)),
            has_both_pol=int(any(a.endswith("+") for a in obs_ads) and any(a.endswith("-") for a in obs_ads)),
            prior=p["prior_rank"],
            pure_rule=rk_from(cands, tid, zr_nh),
            pure_physchem=rk_from(cands, tid, zl_nh),
            pure_wrong=rk_from(cands, tid, zl_w),
            pure_rule_wrong=rk_from(cands, tid, zr_w),
            prior_plus_rule=rk_from(cands, tid, [b + 0.35 * r for b, r in zip(zb, zr_nh)]),
            prior_plus_physchem=rk_from(cands, tid, [b + 0.35 * l for b, l in zip(zb, zl_nh)]),
            prior_plus_all_physchem=rk_from(cands, tid, [b + 0.35 * l for b, l in zip(zb, zl_r)]),
            prior_plus_wrong=rk_from(cands, tid, [b + 0.35 * l for b, l in zip(zb, zl_w)]),
        ))

    # IVW neutral mass consensus on BioExtract-MA200 121 multi-adduct molecules
    pool_meta_p = next(p for p in INPUT.rglob("pool_meta.parquet"))
    pm_smis = pq.read_table(pool_meta_p, columns=["smiles"]).column(0).to_pylist()
    fmap = {lbl["formula"]: float(lbl["exact_mass"]) for lbl in ma_lbls.values()}
    step = max(1, len(pm_smis) // 60000)
    for smi in pm_smis[::step]:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and len(Chem.GetMolFrags(mol)) == 1 and Chem.GetFormalCharge(mol) == 0:
            f = CalcMolFormula(mol)
            if f not in fmap:
                fmap[f] = float(CalcExactMolWt(mol))
    sf = sorted(fmap.items(), key=lambda kv: kv[1])
    f_names, f_masses = [x[0] for x in sf], np.array([x[1] for x in sf])
    ivw_rows = []
    for mid, lbl in sorted(ma_lbls.items()):
        sps = ma_scans[mid]
        valid = []
        for s in sps:
            ad = s["adduct"]
            if ad in ADDUCT_SPEC:
                mult, sh = ADDUCT_SPEC[ad]
                mn = (s["prec"] - sh) / mult
                if abs(mn - float(lbl["exact_mass"])) <= max(0.020, s["prec"] * 25e-6):
                    inst_l = s["instrument"].lower()
                    # Standard sigma vs high-precision instrument-calibrated sigma
                    if any(k in inst_l for k in ("orbitrap", "ft", "exactive")):
                        ppm_std, ppm_cal = 2.5, 1.5
                    elif "timstof" in inst_l:
                        ppm_std, ppm_cal = 4.5, 3.5
                    elif any(k in inst_l for k in ("tof", "maxis", "impact")):
                        ppm_std, ppm_cal = 7.0, 10.0
                    else:
                        ppm_std, ppm_cal = 7.0, 30.0
                    valid.append((ad, mn, max(0.0005, s["prec"] * ppm_std * 1e-6 / mult),
                                  max(0.0003, s["prec"] * ppm_cal * 1e-6 / mult)))
        if len({x[0] for x in valid}) < 2:
            continue
        tm = float(lbl["exact_mass"])
        tol = max(0.005, tm * 10e-6)
        lo, hi = int(np.searchsorted(f_masses, tm - tol, "left")), int(np.searchsorted(f_masses, tm + tol, "right"))
        comp = list(zip(f_names[lo:hi], f_masses[lo:hi]))
        if len(comp) < 3 or lbl["formula"] not in {c[0] for c in comp}:
            continue
        non_h = [x for x in valid if x[0] != "[M+H]+"]
        m_single = (non_h[0] if non_h else valid[0])[1]
        ms_all = sorted(x[1] for x in valid)
        m_med = ms_all[len(ms_all) // 2]

        def calc_ivw(sig_idx):
            by_ad = defaultdict(list)
            for x in valid:
                by_ad[x[0]].append((x[1], x[sig_idx]))
            ests = []
            for ad, its in by_ad.items():
                # Within an adduct, weight scans by inverse variance too (high-res Orbitrap beats IonTrap!)
                w_in = sum(1.0 / (sig ** 2) for _, sig in its)
                m_ad = sum(mn / (sig ** 2) for mn, sig in its) / w_in
                v_ad = 1.0 / w_in
                ests.append((m_ad, v_ad))
            ws = sum(1.0 / v for _, v in ests)
            return sum(mn / v for mn, v in ests) / ws

        m_ivw_std = calc_ivw(2)
        m_ivw_cal = calc_ivw(3)
        def frk(est):
            ordered = sorted(comp, key=lambda cf: (abs(cf[1] - est), cf[0]))
            return next(i + 1 for i, cf in enumerate(ordered) if cf[0] == lbl["formula"])
        ivw_rows.append(dict(
            mid=mid, scaffold=lbl["generic_scaffold"] or mid,
            err_single=abs(m_single - tm) / tm * 1e6, err_med=abs(m_med - tm) / tm * 1e6,
            err_ivw=abs(m_ivw_std - tm) / tm * 1e6, err_ivw_cal=abs(m_ivw_cal - tm) / tm * 1e6,
            single_rk=frk(m_single), med_rk=frk(m_med), ivw_rk=frk(m_ivw_std), ivw_cal_rk=frk(m_ivw_cal),
            shift_rk=frk(m_ivw_cal + 0.005),
        ))

    def d2c_block(sub):
        return dict(
            n=len(sub),
            prior=eval_ranks(sub, "prior"),
            pure_rule=eval_ranks(sub, "pure_rule"),
            pure_physchem=eval_ranks(sub, "pure_physchem"),
            pure_wrong=eval_ranks(sub, "pure_wrong"),
            prior_plus_rule=eval_ranks(sub, "prior_plus_rule"),
            prior_plus_physchem=eval_ranks(sub, "prior_plus_physchem"),
            prior_plus_wrong=eval_ranks(sub, "prior_plus_wrong"),
            contrasts=dict(
                physchem_vs_prior=paired_scaffold_ci(sub, "prior_plus_physchem", "prior"),
                rule_vs_prior=paired_scaffold_ci(sub, "prior_plus_rule", "prior"),
                physchem_vs_wrong=paired_scaffold_ci(sub, "prior_plus_physchem", "prior_plus_wrong"),
                pure_physchem_vs_wrong=paired_scaffold_ci(sub, "pure_physchem", "pure_wrong"),
                pure_rule_vs_wrong=paired_scaffold_ci(sub, "pure_rule", "pure_rule_wrong"),
            ),
        )

    ma_d2c = dict(
        isomer_rerank_non_h=dict(
            all=d2c_block(d2c_rows),
            neg_subset=d2c_block([r for r in d2c_rows if r["has_neg"]]),
            pos_only_non_h=d2c_block([r for r in d2c_rows if not r["has_neg"]]),
            both_polarity=d2c_block([r for r in d2c_rows if r["has_both_pol"]]),
        ),
        ivw_multi_adduct_mass=dict(
            n=len(ivw_rows),
            median_err_ppm=dict(
                single=round(float(np.median([r["err_single"] for r in ivw_rows])), 3) if ivw_rows else 0,
                median=round(float(np.median([r["err_med"] for r in ivw_rows])), 3) if ivw_rows else 0,
                ivw_std=round(float(np.median([r["err_ivw"] for r in ivw_rows])), 3) if ivw_rows else 0,
                ivw_cal=round(float(np.median([r["err_ivw_cal"] for r in ivw_rows])), 3) if ivw_rows else 0,
            ),
            single_top1=sum(r["single_rk"] == 1 for r in ivw_rows),
            median_top1=sum(r["med_rk"] == 1 for r in ivw_rows),
            ivw_std_top1=sum(r["ivw_rk"] == 1 for r in ivw_rows),
            ivw_cal_top1=sum(r["ivw_cal_rk"] == 1 for r in ivw_rows),
            ivw_cal_vs_single=paired_scaffold_ci(ivw_rows, "ivw_cal_rk", "single_rk"),
            ivw_cal_vs_median=paired_scaffold_ci(ivw_rows, "ivw_cal_rk", "med_rk"),
            ivw_std_vs_median=paired_scaffold_ci(ivw_rows, "ivw_rk", "med_rk"),
            ivw_cal_vs_shift=paired_scaffold_ci(ivw_rows, "ivw_cal_rk", "shift_rk"),
        ),
    )

    out = dict(
        status="COMPLETE", elapsed_seconds=round(time.time() - t0, 1), rdkit_metric=rdBase.rdkitVersion,
        e18057_blind_scores_exported=has_e180,
        bioextract_ma200_d2a_sodium=ma_d2a,
        bioextract_ma200_d2b_ammonium=ma_d2b,
        bioextract_ma200_d2c_chem_ivw=ma_d2c,
    )
    (OUTPUT / "bioextract_ma200_d2_result.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("DONE BioExtract-MA200 + E18057 GPU!", json.dumps(ma_d2a["all"]["contrasts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
