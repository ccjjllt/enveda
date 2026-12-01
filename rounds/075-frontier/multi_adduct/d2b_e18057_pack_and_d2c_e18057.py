#!/usr/bin/env python3
"""Blind (ZERO-LABEL) E18057 packer for D2a/D2b GPU forward physics (15 NH4 + 3 Na) and D2c (all 57 queries)."""

import csv
import gzip
import hashlib
import io
import json
import math
import os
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
    "[M+FA-H]-": 46.005479304 - PROTON,
    "[M+Cl]-": 34.968852682 + 0.000548580,
}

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


def make_chem_tools():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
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
    compiled_smarts = [(name, Chem.MolFromSmarts(pat)) for name, pat in smarts_defs]
    id_cache = {}

    def identity(smi):
        if smi in id_cache:
            return id_cache[smi]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            id_cache[smi] = None
            return None
        Chem.RemoveStereochemistry(mol)
        can = taut.Canonicalize(mol)
        key = Chem.MolToInchiKey(can)[:14]
        if len(key) != 14:
            id_cache[smi] = None
            return None
        heavy = tuple(sorted(Counter(a.GetSymbol() for a in can.GetAtoms() if a.GetSymbol() != "H").items()))
        val = (key, heavy)
        id_cache[smi] = val
        return val

    def fast_ik14(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(mol)[:14]

    def physchem_features(smi):
        """28-dim pure physicochemical ionization compatibility feature vector (no spectrum info)."""
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        feats = []
        counts = {}
        for name, pat in compiled_smarts:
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
        # Derived physics flags:
        # can_lose_1_h2o: aliphatic OH + hemiacetal/glycoside + carboxylic >= 1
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
        return [round(x, 4) for x in feats]

    return identity, fast_ik14, physchem_features


def build_np_and_pop_index():
    """Load public NP knowledge table & PubChem popularity index by InChIKey14 (ZERO labels!)."""
    import numpy as np
    import pyarrow.parquet as pq

    np_iks = set()
    for p in INPUT.rglob("*.parquet"):
        if "natural-product-knowledge-table" in str(p):
            try:
                pf = pq.ParquetFile(p)
                cols = pf.schema.names
                ik_col = next((c for c in cols if "inchikey" in c.lower() or c == "key"), None)
                if ik_col:
                    arr = pq.read_table(p, columns=[ik_col]).column(0).to_pylist()
                    for v in arr:
                        if v and len(str(v)) >= 14:
                            np_iks.add(str(v)[:14])
            except Exception as e:
                print(f"Note reading {p.name}: {e}", flush=True)
    print(f"Loaded NP knowledge table unique ik14: {len(np_iks)}", flush=True)

    # Load LOTUS / popularity index keyed by exact SMILES or mass window from casmi26-pubchem-popularity-prior
    pop_root = next(p.parent for p in INPUT.rglob("aligned_public_priors.py") if "casmi26-pubchem-popularity-prior" in str(p))
    tier_dir = next(p.parent for p in pop_root.rglob("pc_mass.npy") if p.parent.name == "casmi26-pubchem-tier")
    pop_stores = {}
    for name, d, pref in (("tier", tier_dir, "pc"), ("delta", pop_root, "delta_pc"), ("growth", pop_root, "growth_pc")):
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
            pop_stores[name] = (mass, off, buf, extras)
    return np_iks, pop_stores


def lookup_pop_for_masses(pop_stores, target_masses, fast_ik14):
    """Build ik14 -> (pop_score, lotus_refs) map only inside the narrow 15 ppm mass windows of the 57 queries."""
    import numpy as np
    ik_pop = {}
    seen_intervals = []
    for tm in sorted(target_masses):
        lo_m, hi_m = tm - max(0.01, tm * 15e-6), tm + max(0.01, tm * 15e-6)
        if seen_intervals and lo_m <= seen_intervals[-1][1]:
            seen_intervals[-1] = (seen_intervals[-1][0], max(seen_intervals[-1][1], hi_m))
        else:
            seen_intervals.append((lo_m, hi_m))
    print(f"Scanning {len(seen_intervals)} merged mass windows in popularity stores...", flush=True)
    for store_name, (mass, off, buf, extras) in pop_stores.items():
        for lo_m, hi_m in seen_intervals:
            lo = int(np.searchsorted(mass, lo_m, "left"))
            hi = int(np.searchsorted(mass, hi_m, "right"))
            if lo >= hi:
                continue
            for idx in range(lo, hi):
                a, b = int(off[idx]), int(off[idx + 1])
                smi = bytes(buf[a:b]).decode("ascii", errors="ignore")
                if not smi or "." in smi:
                    continue
                sc = 1.0 if store_name == "tier" else 0.0
                lotus = 0.0
                for k, arr in extras.items():
                    v = float(arr[idx])
                    if k == "lotus_refs":
                        lotus = max(lotus, v)
                        sc += 2.0 * math.log1p(max(v, 0.0))
                    elif k == "cids":
                        sc += -0.15 * math.log1p(max(v, 0.0))
                    else:
                        sc += 1.0 * math.log1p(max(v, 0.0))
                if sc <= 0.0 and lotus <= 0.0:
                    continue
                ik = fast_ik14(smi)
                if ik:
                    prev = ik_pop.get(ik)
                    if prev is None or sc > prev[0]:
                        ik_pop[ik] = (sc, lotus)
    print(f"Mapped popularity scores for {len(ik_pop)} ik14 keys in query mass windows", flush=True)
    return ik_pop


def compute_ivw_neutral_mass(scans):
    """Cross-scan inverse-variance weighted neutral mass consensus."""
    # Instrument ppm sigma priors: Orbitrap 2.5 ppm, timsTOF 4.5 ppm, QTOF 7.0 ppm
    obs = []
    for sp in scans:
        ad = sp["adduct"]
        if ad not in ADDUCT_MASS:
            continue
        prec = float(sp["precursor_mz"])
        if not math.isfinite(prec) or prec <= 0:
            continue
        inst = str(sp.get("instrument_type") or "").lower()
        ppm_sig = 2.5 if ("orbitrap" in inst or "ft" in inst) else (4.5 if "timstof" in inst else 7.0)
        # Slightly higher variance for water-loss or potassium/chloride rare ions
        if "2H2O" in ad or "K" in ad:
            ppm_sig *= 1.25
        sigma_da = max(0.001, prec * ppm_sig * 1e-6)
        m_neut = prec - ADDUCT_MASS[ad]
        obs.append((m_neut, sigma_da, ad))
    if not obs:
        return None, None, []
    # Group by adduct first to prevent repeated scans of one adduct dominating
    by_ad = defaultdict(list)
    for m, sig, ad in obs:
        by_ad[ad].append((m, sig))
    ad_ests = []
    for ad, items in by_ad.items():
        ms = [x[0] for x in items]
        med = sorted(ms)[len(ms) // 2]
        # Combine instrumental variance with empirical scatter / n
        sig_inst = items[0][1] / math.sqrt(len(items))
        emp_var = sum((x - med) ** 2 for x in ms) / max(1, len(ms)) if len(ms) > 1 else 0.0
        var_tot = sig_inst ** 2 + emp_var / max(1, len(ms))
        ad_ests.append((med, var_tot, ad, len(items)))
    w_sum = sum(1.0 / v for _, v, _, _ in ad_ests)
    m_ivw = sum(m / v for m, v, _, _ in ad_ests) / w_sum
    sig_ivw = math.sqrt(1.0 / w_sum)
    return m_ivw, sig_ivw, ad_ests


def main():
    t0 = time.time()
    # STRICT ZERO-LABEL ASSERTION!
    if any(INPUT.rglob("labels.parquet")):
        raise RuntimeError("SECURITY VIOLATION: labels.parquet must NEVER be mounted in blind pack job!")

    bootstrap_metric_rdkit()
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    print("Metric RDKit:", rdBase.rdkitVersion, flush=True)

    identity_fn, fast_ik14, physchem_fn = make_chem_tools()

    # 1. Load E18057 anonymous blind queries, formulas, C34 logits, stock, strict PubChem direct-resolve
    query_pq = next(p for p in INPUT.rglob("test.parquet") if "e180-nonprotonated-blind" in str(p))
    scans_raw = pq.read_table(query_pq).to_pylist()
    scans_by_mid = defaultdict(list)
    for r in scans_raw:
        scans_by_mid[r["molecule_id"]].append(r)
    print(f"Loaded E18057 blind queries: {len(scans_by_mid)} molecules, {len(scans_raw)} scans", flush=True)

    prop_path = next(p for p in INPUT.rglob("los_blind_heavy_proposals.json"))
    proposals_all = json.loads(prop_path.read_bytes())["per_query"]
    formula_arms = ("c34_mass_top5", "catalog_top5", "fiddle_top5")
    top5_formulas = {}
    for mid, by_arm in proposals_all.items():
        top5_formulas[mid] = list(dict.fromkeys(
            f for rk in range(5) for arm in formula_arms for f in by_arm[arm][rk:rk + 1]
        ))[:5]

    stock_path = next(p for p in INPUT.rglob("koushik_stock.csv") if "0511-e18057-confirmation" in str(p))
    stock = {}
    with stock_path.open() as f:
        for row in csv.DictReader(f):
            stock[row["molecule_id"]] = [s for s in row["smiles"].split(";") if s]

    # Load C34 cached logits and bits
    cache_npz = next(p for p in INPUT.rglob("*.npz") if "e18057-c34-query-cache" in str(p))
    with np.load(cache_npz, allow_pickle=False) as arrs:
        c34_ids = arrs["molecule_id"].tolist()
        c34_logits = arrs["logits"]
        c34_targets = arrs["target_mass"]
        c34_bits = arrs["selected_raw_bits"]
    q_idx = {mid: i for i, mid in enumerate(c34_ids)}
    print(f"Loaded C34 cache: {len(c34_ids)} queries, logits={c34_logits.shape}", flush=True)

    # Load casmi.chem for exact C34 raw_fingerprint scoring
    chem_path = next(p for p in INPUT.rglob("chem.py") if p.parent.name == "casmi" and "casmi26-v3-models" in str(p))
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    # Primary adduct per query (most frequent observed adduct, matching e18057 convention)
    primary_adduct = {}
    for mid, sps in scans_by_mid.items():
        cnt = Counter(s["adduct"] for s in sps)
        primary_adduct[mid] = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    print("E18057 primary adduct distribution:", dict(Counter(primary_adduct.values())), flush=True)

    # 2. Load NP table + popularity prior in query mass windows
    np_iks, pop_stores = build_np_and_pop_index()
    ik_pop = lookup_pop_for_masses(pop_stores, [float(t) for t in c34_targets], fast_ik14)

    # 3. Read strict PubChem direct-resolve TSV.GZ for all formulas needed across all 57 queries
    all_needed_formulas = {f for fs in top5_formulas.values() for f in fs}
    resolve_gz = next(p for p in INPUT.rglob("*.gz") if "pubchem-e18057-direct-resolve" in str(p))
    print(f"Reading strict PubChem pool {resolve_gz.name} for {len(all_needed_formulas)} unique formulas...", flush=True)
    by_formula = defaultdict(list)
    with gzip.open(resolve_gz, "rt", encoding="ascii") as fh:
        header = fh.readline().strip()
        print("PubChem header:", header, flush=True)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            cid, form, smi = int(parts[0]), parts[1], parts[2]
            if form in all_needed_formulas:
                by_formula[form].append((cid, smi))
    print(f"Loaded strict PubChem candidates: {sum(len(v) for v in by_formula.values())} literals across {len(by_formula)} formulas", flush=True)

    # 4. Score & shortlist candidates per query (BLIND!)
    # Priority queries for D2a/D2b GPU pack: primary adduct in ('[M+NH4]+', '[M+Na]+') OR has any [M+NH4]+/[M+Na]+ scan!
    d2ab_mids = sorted([mid for mid, ad in primary_adduct.items() if ad in ("[M+NH4]+", "[M+Na]+")])
    print(f"D2a/D2b target E18057 queries: {len(d2ab_mids)} (NH4={sum(primary_adduct[m]=='[M+NH4]+' for m in d2ab_mids)}, Na={sum(primary_adduct[m]=='[M+Na]+' for m in d2ab_mids)})", flush=True)

    # Map formula -> list of mids needing it
    f_to_mids = defaultdict(list)
    for mid, fs in top5_formulas.items():
        for f in fs:
            f_to_mids[f].append(mid)

    # Per-query scored candidates (c34, cid, pop, is_np, lotus)
    scored_by_mid = defaultdict(lambda: defaultdict(list))  # mid -> formula -> list of records
    for idx_f, (form, rows) in enumerate(by_formula.items(), 1):
        mids = f_to_mids[form]
        # Pre-check mass window once per formula (exact neutral mass is identical for same formula!)
        if not rows:
            continue
        p0 = chem.mol_props(rows[0][1])
        if p0 is None:
            continue
        f_mass = float(p0[1])
        active_mids = [m for m in mids if abs(f_mass - float(c34_targets[q_idx[m]])) <= max(0.005, float(c34_targets[q_idx[m]]) * 10e-6)]
        if not active_mids:
            continue
        for cid, smi in rows:
            raw = chem.raw_fingerprint(smi)
            if raw is None:
                continue
            c34_v = raw[c34_bits].astype(np.float32)
            ik = fast_ik14(smi)
            is_np = int(ik in np_iks) if ik else 0
            pop_sc, lotus = ik_pop.get(ik, (0.0, 0.0)) if ik else (0.0, 0.0)
            cid_prior = -math.log1p(cid)
            for m in active_mids:
                c34_sc = float(c34_v @ c34_logits[q_idx[m]])
                scored_by_mid[m][form].append((cid, smi, ik, c34_sc, pop_sc, lotus, is_np, cid_prior))
        if idx_f % 25 == 0:
            print(f"Processed {idx_f}/{len(by_formula)} formulas ({time.time() - t0:.1f}s)", flush=True)

    # 5. Build blind shortlist for D2a/D2b (up to 150 unique official identities per query) & D2c (top-80 per query across all 57)
    def build_blind_union(mid, cap=150):
        """Multi-route zero-label union across top-5 formulas: NP/LOTUS + Popularity/CID + C34 + Stock."""
        f_order = top5_formulas[mid]
        per_f_lists = {}
        total_raw = 0
        for f in f_order:
            items = scored_by_mid[mid].get(f, [])
            total_raw += len(items)
            if not items:
                continue
            # Rank by 3 complementary blind axes: (1) NP+LOTUS+Pop, (2) lowest CID, (3) C34 score
            by_np_pop = sorted(items, key=lambda x: (-x[6], -x[5], -x[4], x[0]))[:45]
            by_cid = sorted(items, key=lambda x: x[0])[:35]
            by_c34 = sorted(items, key=lambda x: (-x[3], x[0]))[:35]
            # Round-robin interleave the 3 routes within each formula
            merged = []
            seen_s = set()
            for k in range(45):
                for lst in (by_np_pop, by_cid, by_c34):
                    if k < len(lst) and lst[k][1] not in seen_s:
                        seen_s.add(lst[k][1])
                        merged.append(lst[k])
            per_f_lists[f] = merged

        # Interleave across top-5 formulas & deduplicate by official metric identity
        chosen = []
        seen_ids = set()
        # Include stock25 candidates first if valid formula/mass
        for smi in stock.get(mid, [])[:25]:
            tid = identity_fn(smi)
            if tid is None or tid in seen_ids:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
                continue
            f = CalcMolFormula(mol)
            m = float(CalcExactMolWt(mol))
            if abs(m - float(c34_targets[q_idx[mid]])) <= max(0.01, float(c34_targets[q_idx[mid]]) * 15e-6):
                seen_ids.add(tid)
                ik = tid[0]
                pop_sc, lotus = ik_pop.get(ik, (0.0, 0.0))
                chosen.append(dict(
                    smiles=smi, formula=f, exact_mass=m, cid=0, c34=0.0,
                    pop=pop_sc, lotus=lotus, is_np=int(ik in np_iks), in_stock=1,
                ))

        max_len = max((len(v) for v in per_f_lists.values()), default=0)
        for depth in range(max_len):
            if len(chosen) >= cap:
                break
            for f_rank, f in enumerate(f_order):
                lst = per_f_lists.get(f, [])
                if depth >= len(lst):
                    continue
                cid, smi, ik, c34_sc, pop_sc, lotus, is_np, _ = lst[depth]
                tid = identity_fn(smi)
                if tid is None or tid in seen_ids:
                    continue
                seen_ids.add(tid)
                mol = Chem.MolFromSmiles(smi)
                m = float(CalcExactMolWt(mol))
                chosen.append(dict(
                    smiles=smi, formula=f, exact_mass=m, formula_rank=f_rank,
                    cid=cid, c34=round(c34_sc, 4), pop=round(pop_sc, 4),
                    lotus=round(lotus, 2), is_np=is_np, in_stock=0,
                ))
                if len(chosen) >= cap:
                    break
        return chosen, total_raw

    # Package D2a/D2b blind pack (15 NH4 + 3 Na)
    d2ab_pack = dict(
        status="BLIND_ZERO_LABELS",
        labels_mounted=False,
        rdkit_metric=rdBase.rdkitVersion,
        queries={},
    )
    for mid in d2ab_mids:
        cands, total_raw = build_blind_union(mid, cap=150)
        sps = [
            dict(
                spectrum_id=s["spectrum_id"],
                adduct=s["adduct"],
                mode=s["ionization_mode"],
                instrument=s["instrument_type"],
                prec=float(s["precursor_mz"]),
                ce_ev=[float(x) for x in s["collision_energy_ev"]] if s["collision_energy_ev"] else None,
                ce_orig=s["collision_energy_orig"],
                ce_units=s["collision_energy_orig_units"],
                mz=[round(float(x), 5) for x in s["ms2_mzs"]],
                it=[round(float(x), 5) for x in s["ms2_normalized_intensities"]],
            )
            for s in scans_by_mid[mid]
        ]
        m_ivw, sig_ivw, ad_ests = compute_ivw_neutral_mass(scans_by_mid[mid])
        d2ab_pack["queries"][mid] = dict(
            primary_adduct=primary_adduct[mid],
            target_mass=float(c34_targets[q_idx[mid]]),
            ivw_mass=m_ivw,
            ivw_sigma=sig_ivw,
            top5_formulas=top5_formulas[mid],
            total_strict_pool=total_raw,
            stock25=stock[mid],
            spectra=sps,
            candidates=cands,
        )

    pack_path = OUTPUT / "e18057_d2ab_blind_pack.json.gz"
    with gzip.open(pack_path, "wt", encoding="utf-8") as gz:
        json.dump(d2ab_pack, gz, separators=(",", ":"), allow_nan=False)
    print(f"Wrote {pack_path.name}: {pack_path.stat().st_size} bytes, queries={len(d2ab_pack['queries'])}, "
          f"total_cands={sum(len(q['candidates']) for q in d2ab_pack['queries'].values())}", flush=True)

    # Package D2c blind features across ALL 57 E18057 queries (IVW mass + 28-dim physchem features on top-80 blind union!)
    d2c_pack = dict(
        status="BLIND_ZERO_LABELS",
        labels_mounted=False,
        rdkit_metric=rdBase.rdkitVersion,
        queries={},
    )
    for mid in sorted(scans_by_mid.keys()):
        cands, total_raw = build_blind_union(mid, cap=80)
        m_ivw, sig_ivw, ad_ests = compute_ivw_neutral_mass(scans_by_mid[mid])
        obs_adducts = sorted(set(s["adduct"] for s in scans_by_mid[mid]))
        cand_rows = []
        for c in cands:
            fv = physchem_fn(c["smiles"])
            if fv is None:
                continue
            # Compute IVW chi-square mass fit against all observed adduct scans
            chi2 = 0.0
            for med_m, var_m, _, _ in ad_ests:
                chi2 += ((c["exact_mass"] - med_m) ** 2) / max(var_m, 1e-10)
            cand_rows.append(dict(
                smiles=c["smiles"], formula=c["formula"], exact_mass=c["exact_mass"],
                cid=c["cid"], c34=c["c34"], pop=c["pop"], lotus=c["lotus"], is_np=c["is_np"],
                ivw_err_ppm=round(abs(c["exact_mass"] - m_ivw) / m_ivw * 1e6, 3) if m_ivw else None,
                ivw_chi2=round(chi2, 4),
                physchem=fv,
            ))
        d2c_pack["queries"][mid] = dict(
            primary_adduct=primary_adduct[mid],
            observed_adducts=obs_adducts,
            n_scans=len(scans_by_mid[mid]),
            target_mass=float(c34_targets[q_idx[mid]]),
            ivw_mass=m_ivw,
            ivw_sigma=sig_ivw,
            adduct_ests=[(round(m, 6), round(v, 10), ad, cnt) for m, v, ad, cnt in ad_ests],
            top5_formulas=top5_formulas[mid],
            total_strict_pool=total_raw,
            stock25=stock[mid],
            candidates=cand_rows,
        )

    d2c_path = OUTPUT / "e18057_d2c_blind_pack.json.gz"
    with gzip.open(d2c_path, "wt", encoding="utf-8") as gz:
        json.dump(d2c_pack, gz, separators=(",", ":"), allow_nan=False)

    seal = dict(
        status="COMPLETE",
        labels_mounted=False,
        elapsed_seconds=round(time.time() - t0, 1),
        d2ab_queries=len(d2ab_pack["queries"]),
        d2ab_total_candidates=sum(len(q["candidates"]) for q in d2ab_pack["queries"].values()),
        d2ab_pack_bytes=pack_path.stat().st_size,
        d2ab_pack_sha256=hashlib.sha256(pack_path.read_bytes()).hexdigest(),
        d2c_queries=len(d2c_pack["queries"]),
        d2c_total_candidates=sum(len(q["candidates"]) for q in d2c_pack["queries"].values()),
        d2c_pack_bytes=d2c_path.stat().st_size,
        d2c_pack_sha256=hashlib.sha256(d2c_path.read_bytes()).hexdigest(),
    )
    (OUTPUT / "e18057_pack_seal.json").write_text(json.dumps(seal, indent=2) + "\n")
    print("Seal:", json.dumps(seal, indent=2), flush=True)


if __name__ == "__main__":
    main()
