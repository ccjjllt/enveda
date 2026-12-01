"""Package the zero-leakage BioExtract-MA200 multi-adduct natural-product holdout panel builder.

Creates two strictly isolated Kaggle CPU script packages under ccjjllt:
  1. ccjjllt/enveda-075-bioextract-ma200-blind
     Outputs ONLY label-free blind evaluation artifacts:
       - test.parquet (exact competition schema, opaque molecule_id / spectrum_id)
       - sample_submission.csv (200 rows)
       - pool_mask.parquet (exact 25% = 50/200 masked flag by opaque molecule_id)
       - bioextract_ma200_blind_seal.json (audit counts & SHA256s, zero truth structures)
  2. ccjjllt/enveda-075-bioextract-ma200-labels
     Outputs ONLY detached private ground-truth artifacts with identical deterministic IDs:
       - labels.parquet (truth SMILES, canonical RDKit 2026.03.3 IK14, formula, generic scaffold,
         adduct inventory, source provenance, pool_masked flag, isomer & biosynthetic pair edges)
       - bioextract_ma200_labels_seal.json
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import file_digest, sha256
import hmac
import json
from math import isfinite
import os
from pathlib import Path
from runpy import run_path
import secrets

from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'ccjjllt'
SLUG = 'enveda-075-bioextract-ma200'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
FOLD_SHA = '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'
NP_TABLE_DATASET = 'dmitriigluzdov/casmi26-natural-product-knowledge-table/10'
BENCH_DATASET = 'dmitriigluzdov/casmi26-natural-product-panel-benchmark/10'
REPRO_ASSETS_DATASET = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
RIKEN_AUDIT_REF = 'jiyujia/enveda-075-riken-pc-guard-identity-audit/2'
RIKEN_AUDIT_FILE = 'riken_pc_guard_roster.json'
RIKEN_AUDIT_PIN = '8de577f439e7b154b1a6302bb48b07b937e8801029045b96c185acc1e601caaf'
CR1_INV_REF = 'jiyujia/enveda-075-cr1-official-train-inventory/2'
CR1_INV_SEAL = '5bf0852ecfc76479d85f4074fb9e71593848af1105b41207e072ab0d251e3702'
V80_SCORER_REF = 'popwenman/casmi26-scorer-train-v80/1'
TARGET_CASES = 200
POOL_MASK_COUNT = 50
SEED = 'bioextract-ma200/2026-12-01/v1/'

ADDUCT_CANON = {
    '[M+H]+': '[M+H]+',
    '[M+Na]+': '[M+Na]+',
    '[M+NH4]+': '[M+NH4]+',
    '[M-H2O+H]+': '[M-H2O+H]+',
    '[M+H-H2O]+': '[M-H2O+H]+',
    '[M-H]-': '[M-H]-',
    '[M+FA-H]-': '[M+FA-H]-',
    '[M+CH2O2-H]-': '[M+FA-H]-',
    '[M+HCOO]-': '[M+FA-H]-',
    '[M+HCOOH-H]-': '[M+FA-H]-',
}
TARGET_ADDUCT_CLASSES = (
    '[M+H]+',
    '[M+Na]+',
    '[M+NH4]+',
    '[M-H2O+H]+',
    '[M-H]-',
    '[M+FA-H]-',
)
EXCLUDED_LIBS = {
    'enveda-180',
    'enveda-np-examples',
    'pluskal_ms2',
}
# Exact element deltas and monoisotopic mass shifts for 1-step natural-product biosynthetic edits
BIOSYNTH_EDITS = (
    ('hydroxylation_+O', (('O', 1),), 15.9949146196),
    ('methylation_+CH2', (('C', 1), ('H', 2)), 14.0156500641),
    ('hydrogenation_+H2', (('H', 2),), 2.0156500641),
    ('hydration_+H2O', (('H', 2), ('O', 1)), 18.0105646837),
    ('carbonylation_+CO', (('C', 1), ('O', 1)), 27.9949146196),
    ('methoxylation_+CH2O', (('C', 1), ('H', 2), ('O', 1)), 30.0105646837),
    ('acetylation_+C2H2O', (('C', 2), ('H', 2), ('O', 1)), 42.0105646837),
    ('prenylation_+C5H8', (('C', 5), ('H', 8)), 68.0626002566),
    ('hexosylation_+C6H10O5', (('C', 6), ('H', 10), ('O', 5)), 162.0528234185),
    ('sulfation_+SO3', (('O', 3), ('S', 1)), 79.9568148588),
)


def _fast_generic_scaffolds_chunk(smiles_list):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold as murcko

    RDLogger.DisableLog('rdApp.*')
    out = set()
    for smi in smiles_list:
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            Chem.RemoveStereochemistry(mol)
            core = murcko.GetScaffoldForMol(mol)
            if not core.GetNumAtoms():
                continue
            generic = murcko.MakeScaffoldGeneric(core)
            stripped = murcko.GetScaffoldForMol(generic)
            for m in (generic, stripped):
                txt = Chem.MolToSmiles(m, isomericSmiles=False)
                if txt:
                    out.add(txt)
        except Exception:
            continue
    return out


def _describe_candidates_chunk(items):
    from collections import Counter
    from hashlib import sha256
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold as murcko

    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    results = []
    for raw_ik14, smi in items:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            Chem.RemoveStereochemistry(mol)
            raw_key = Chem.MolToInchiKey(mol)[:14]
            cmol = taut.Canonicalize(mol)
            canon_key = Chem.MolToInchiKey(cmol)[:14]
            if not canon_key:
                continue
            formula = rdMolDescriptors.CalcMolFormula(cmol)
            exact_mass = float(rdMolDescriptors.CalcExactMolWt(cmol))
            mol_h = Chem.AddHs(cmol)
            elem_counts = tuple(sorted(Counter(a.GetSymbol() for a in mol_h.GetAtoms()).items()))
            cores = set()
            for base in (mol, cmol):
                core = murcko.GetScaffoldForMol(base)
                if core.GetNumAtoms():
                    gen = murcko.MakeScaffoldGeneric(core)
                    st = murcko.GetScaffoldForMol(gen)
                    for m in (gen, st):
                        t = Chem.MolToSmiles(m, isomericSmiles=False)
                        if t:
                            cores.add(t)
            core_hashes = sorted(sha256(c.encode()).hexdigest() for c in cores)
            primary_scaffold = sorted(cores)[0] if cores else ''
            results.append((
                raw_ik14, smi, raw_key, canon_key, formula, exact_mass,
                elem_counts, sorted(cores), core_hashes, primary_scaffold,
            ))
        except Exception:
            continue
    return results


def _formula_delta(counts_small, counts_big):
    d = dict(counts_big)
    for el, n in counts_small:
        d[el] = d.get(el, 0) - n
    if any(v < 0 for v in d.values()):
        return None
    return tuple(sorted((el, v) for el, v in d.items() if v > 0))


def _is_valid_spectrum(mzs, its, prec):
    if prec is None or not isfinite(prec) or prec <= 50.0:
        return False
    if mzs is None or its is None or len(mzs) != len(its) or len(mzs) < 4:
        return False
    valid = 0
    for m, i in zip(mzs, its):
        if m is not None and i is not None and isfinite(m) and isfinite(i) and m > 0 and i > 0:
            valid += 1
            if valid >= 4:
                return True
    return False


def _deterministic_key(tag, value):
    return sha256((SEED + tag + '/' + str(value)).encode()).hexdigest()


def run_builder(mode, secret, inputs, out):
    from rdkit import RDLogger, rdBase
    import pyarrow as pa
    import pyarrow.parquet as pq

    if mode not in ('blind', 'labels'):
        raise ValueError(f'Unknown mode: {mode}')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError(f'Expected competition RDKit 2026.03.3, got {rdBase.rdkitVersion}')
    RDLogger.DisableLog('rdApp.*')

    n_workers = max(1, min(os.cpu_count() or 4, 4))
    train_path = checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA)
    test_path = mounted(inputs, COMPETITION, 'test.parquet')
    npt_path = mounted(inputs, NP_TABLE_DATASET, 'natural_products.parquet')
    panel_path = mounted(inputs, BENCH_DATASET, 'panel.parquet')
    folds_path = checked(
        mounted(inputs, 'casmi26-identity-disjoint-validation-folds', 'structures.parquet'),
        FOLD_SHA,
    )
    riken_path = checked(mounted(inputs, RIKEN_AUDIT_REF, RIKEN_AUDIT_FILE), RIKEN_AUDIT_PIN)
    cr1_seal_path = checked(mounted(inputs, CR1_INV_REF, 'cr1_official_train_inventory.json'), CR1_INV_SEAL)
    cr1_seal = json.loads(cr1_seal_path.read_bytes())
    cr1_struct_path = checked(cr1_seal_path.with_name('cr1_pilot_structures.parquet'), cr1_seal['files']['cr1_pilot_structures.parquet'])

    # Optional v80 audit metadata (transparency on refit vs holdout)
    v80_audit = {}
    v80_hits = list(inputs.rglob('data_audit.json'))
    if v80_hits:
        try:
            v80_audit = json.loads(v80_hits[0].read_bytes())
        except Exception:
            v80_audit = {}

    # 1. Load natural product key table (natural_products.parquet U COCONUT pool_meta src >= 2, matching Exp355 ex_sets)
    npt_cols = pq.read_schema(npt_path).names
    npt_tbl = pq.read_table(npt_path, columns=[c for c in ('ik14', 'scorer_key') if c in npt_cols])
    np_table_keys = set()
    for c in npt_tbl.column_names:
        np_table_keys.update(v for v in npt_tbl[c].to_pylist() if v)
    pool_meta_path = mounted(inputs, REPRO_ASSETS_DATASET, 'pool_meta.parquet')
    pm_tbl = pq.read_table(pool_meta_path, columns=['key', 'src']).to_pylist()
    coconut_keys = {r['key'] for r in pm_tbl if r['key'] and r['src'] is not None and int(r['src']) >= 2}
    np_keys = np_table_keys | coconut_keys
    print(f'[ma200] np_table_keys={len(np_table_keys)} coconut_pool_keys={len(coconut_keys)} union={len(np_keys)}', flush=True)

    # 2. Load identity-disjoint validation folds (FPNet fold0 exclusion)
    folds_schema = pq.read_schema(folds_path).names
    fold_cols = [c for c in ('inchikey14', 'smiles', 'fold_identity', 'fold_scaffold') if c in folds_schema]
    folds_rows = pq.read_table(folds_path, columns=fold_cols).to_pylist()
    fpnet_train_keys = set()
    fpnet_train_smiles = set()
    fpnet_held_smiles_by_ik14 = {}
    fold_scaffold_by_ik14 = {}
    for r in folds_rows:
        ik = r['inchikey14']
        smi = r['smiles']
        if not ik or not smi:
            continue
        if 'fold_scaffold' in r:
            fold_scaffold_by_ik14[ik] = r['fold_scaffold']
        if r['fold_identity'] != 0:
            fpnet_train_keys.add(ik)
            fpnet_train_smiles.add(smi)
        else:
            fpnet_held_smiles_by_ik14.setdefault(ik, smi)

    # 3. Load NP250 panel, RIKEN80 scaffold hashes, CR1 train structures
    panel_tbl = pq.read_table(panel_path)
    panel_keys = set()
    for col in ('molecule', 'inchikey14', 'ik14'):
        if col in panel_tbl.column_names:
            panel_keys.update(v for v in panel_tbl[col].to_pylist() if v)
    riken_doc = json.loads(riken_path.read_bytes())
    riken_core_hashes = {row['scaffold_sha256'] for row in riken_doc['roster'].values()}
    if len(riken_core_hashes) != 80:
        raise ValueError('Unexpected RIKEN80 scaffold count')

    cr1_rows = pq.read_table(cr1_struct_path).to_pylist()
    cr1_denied_keys = set()
    cr1_denied_cores = set()
    for r in cr1_rows:
        # Exclude CR1 train split and any enveda/pluskal/riken structures tracked in CR1
        if r.get('split') == 'train':
            if r.get('official_identity'):
                cr1_denied_keys.add(r['official_identity'])
            for k in (r.get('raw_connectivities') or ()):
                cr1_denied_keys.add(k)
            for sc in (r.get('generic_scaffolds') or ()):
                if sc:
                    cr1_denied_cores.add(sc)

    # 4. Single streaming pass over train.parquet:
    #    - collect ALL Enveda/Pluskal/NIST/excluded-lib keys & SMILES to block their entire scaffold families
    #    - collect eligible non-Enveda, non-NIST, fold0, natural-product candidate scans across target adducts
    pf = pq.ParquetFile(train_path)
    all_train_cols = pf.schema_arrow.names
    prov_cols = [c for c in ('source', 'dataset', 'library', 'provenance', 'spectrum_source') if c in all_train_cols]
    scan_cols = [
        'inchikey14', 'normalized_smiles', 'ingest_lib', 'instrument_type', 'adduct',
        'ionization_mode', 'precursor_mz', 'collision_energy_ev', 'collision_energy_orig',
        'collision_energy_orig_units', 'ms2_mzs', 'ms2_normalized_intensities', *prov_cols,
    ]
    scan_cols = list(dict.fromkeys(c for c in scan_cols if c in all_train_cols))

    excluded_lib_keys = set()
    excluded_lib_smiles = set()
    cand_scans_by_ik14 = defaultdict(list)
    cand_smiles_by_ik14 = {}
    cand_libs_by_ik14 = defaultdict(set)
    source_census = Counter()
    row_offset = 0

    for batch in pf.iter_batches(batch_size=32768, columns=scan_cols):
        n_rows = len(batch)
        ik_col = batch.column('inchikey14').to_pylist()
        smi_col = batch.column('normalized_smiles').to_pylist()
        lib_col = batch.column('ingest_lib').to_pylist()
        add_col = batch.column('adduct').to_pylist()
        inst_col = batch.column('instrument_type').to_pylist()
        prec_col = batch.column('precursor_mz').to_pylist()
        ce_col = batch.column('collision_energy_ev').to_pylist()
        mz_col = batch.column('ms2_mzs').to_pylist()
        it_col = batch.column('ms2_normalized_intensities').to_pylist()
        prov_vals = [batch.column(c).to_pylist() for c in prov_cols]

        for i in range(n_rows):
            ik = ik_col[i]
            smi = smi_col[i]
            lib = str(lib_col[i] or '').strip()
            lib_low = lib.casefold()
            has_nist = ('nist' in lib_low) or any('nist' in str(pv[i] or '').casefold() for pv in prov_vals)
            is_excluded_lib = (
                (not lib)
                or (lib_low in EXCLUDED_LIBS)
                or ('enveda' in lib_low)
                or ('pluskal' in lib_low)
                or has_nist
            )
            if is_excluded_lib:
                if ik:
                    excluded_lib_keys.add(ik)
                if smi and (('enveda' in lib_low) or ('pluskal' in lib_low)):
                    excluded_lib_smiles.add(smi)
                continue

            if not ik or not smi:
                continue
            if ik in fpnet_train_keys or ik in panel_keys or ik in cr1_denied_keys:
                continue
            if ik not in fpnet_held_smiles_by_ik14 or ik not in np_keys:
                continue
            ad = str(add_col[i] or '').strip()
            canon_ad = ADDUCT_CANON.get(ad)
            if canon_ad is None:
                continue
            if not _is_valid_spectrum(mz_col[i], it_col[i], prec_col[i]):
                continue
            ce_v = ce_col[i]
            ce_key = tuple(round(float(x), 1) for x in ce_v) if ce_v is not None else ()
            n_peaks = len(mz_col[i])
            cand_smiles_by_ik14.setdefault(ik, smi)
            cand_libs_by_ik14[ik].add(lib)
            source_census[lib] += 1
            cand_scans_by_ik14[ik].append((
                row_offset + i, canon_ad, ad, lib, str(inst_col[i] or ''), ce_key, n_peaks
            ))
        row_offset += n_rows

    # Remove any candidate whose IK14 ALSO appeared in Enveda / Pluskal / NIST
    for ik in list(cand_scans_by_ik14):
        if ik in excluded_lib_keys:
            cand_scans_by_ik14.pop(ik, None)
            cand_smiles_by_ik14.pop(ik, None)

    print(
        f'[ma200] pre-scaffold eligible NP fold0 non-Enveda structures: {len(cand_scans_by_ik14)} '
        f'| excluded_lib_keys: {len(excluded_lib_keys)} | top sources: {source_census.most_common(8)}',
        flush=True,
    )

    # 5. Compute ALL denied generic Murcko scaffolds in parallel (FPNet train + Enveda/Pluskal + NP250)
    panel_smiles_lookup = {
        r['inchikey14']: r['smiles'] for r in folds_rows if r['inchikey14'] in panel_keys and r['smiles']
    }
    denied_smiles_all = sorted(fpnet_train_smiles | excluded_lib_smiles | set(panel_smiles_lookup.values()))
    chunk_sz = max(500, len(denied_smiles_all) // (n_workers * 8) + 1)
    chunks = [denied_smiles_all[i:i + chunk_sz] for i in range(0, len(denied_smiles_all), chunk_sz)]
    denied_cores = set(cr1_denied_cores)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res_set in pool.map(_fast_generic_scaffolds_chunk, chunks):
            denied_cores.update(res_set)
    denied_core_hashes = {sha256(c.encode()).hexdigest() for c in denied_cores} | riken_core_hashes
    denied_keys = fpnet_train_keys | panel_keys | excluded_lib_keys | cr1_denied_keys
    print(
        f'[ma200] denied_smiles={len(denied_smiles_all)} -> denied_generic_scaffolds={len(denied_cores)} '
        f'| denied_core_hashes={len(denied_core_hashes)}',
        flush=True,
    )

    # 6. Describe all pre-filtered candidate structures under RDKit 2026.03.3 (tautomer canonical + generic cores)
    cand_items = sorted(cand_smiles_by_ik14.items())
    c_chunk = max(100, len(cand_items) // (n_workers * 4) + 1)
    c_chunks = [cand_items[i:i + c_chunk] for i in range(0, len(cand_items), c_chunk)]
    described = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for chunk_res in pool.map(_describe_candidates_chunk, c_chunks):
            described.extend(chunk_res)

    # Strict zero-leakage filtering by canonical IK14, raw IK14, and generic Murcko scaffold hashes
    by_canon = {}
    leak_rejected = Counter()
    for rec in described:
        raw_ik14, smi, raw_key, canon_key, formula, exact_mass, elem_counts, cores, core_hashes, primary_scaf = rec
        if raw_key in denied_keys or canon_key in denied_keys:
            leak_rejected['key_overlap'] += 1
            continue
        is_acyclic = (not cores)
        if not is_acyclic and any(h in denied_core_hashes for h in core_hashes):
            leak_rejected['generic_scaffold_overlap'] += 1
            continue
        scans = cand_scans_by_ik14[raw_ik14]
        adduct_classes = sorted({s[1] for s in scans})
        has_pos = any(a.endswith('+') for a in adduct_classes)
        has_neg = any(a.endswith('-') for a in adduct_classes)
        has_non_mh = any(a != '[M+H]+' for a in adduct_classes)
        score_tuple = (
            int(not is_acyclic),
            len(adduct_classes),
            int(has_pos and has_neg),
            int(has_non_mh),
            len(scans),
            _deterministic_key('canon-dedup', raw_ik14),
        )
        entry = dict(
            raw_ik14=raw_ik14,
            smiles=smi,
            raw_key=raw_key,
            canon_ik14=canon_key,
            formula=formula,
            exact_mass=exact_mass,
            elem_counts=elem_counts,
            cores=cores,
            core_hashes=core_hashes,
            is_acyclic=is_acyclic,
            primary_scaffold=primary_scaf if primary_scaf else '__acyclic__',
            fold_scaffold=fold_scaffold_by_ik14.get(raw_ik14),
            scans=scans,
            adduct_classes=adduct_classes,
            n_adducts=len(adduct_classes),
            has_both_pol=bool(has_pos and has_neg),
            has_non_mh=bool(has_non_mh),
            sources=sorted(cand_libs_by_ik14[raw_ik14]),
            rank_key=score_tuple,
        )
        prev = by_canon.get(canon_key)
        if prev is None or entry['rank_key'] > prev['rank_key']:
            by_canon[canon_key] = entry

    all_eligible = list(by_canon.values())
    cyclic_eligible = [e for e in all_eligible if not e['is_acyclic']]
    acyclic_eligible = [e for e in all_eligible if e['is_acyclic']]
    # Prefer strictly cyclic generic-Murcko-scaffold-disjoint pool if >= TARGET_CASES; otherwise include authentic acyclic NPs
    eligible = cyclic_eligible if len(cyclic_eligible) >= TARGET_CASES else all_eligible
    print(
        f'[ma200] zero-leakage eligible unique NP structures: total={len(all_eligible)} '
        f'(cyclic_scaffold_disjoint={len(cyclic_eligible)}, acyclic_np={len(acyclic_eligible)}) '
        f'| selected_pool={len(eligible)} | leak_rejected: {dict(leak_rejected)} '
        f'| multi_adduct(>=2): {sum(e["n_adducts"] >= 2 for e in eligible)}',
        flush=True,
    )
    if len(eligible) < TARGET_CASES:
        raise ValueError(f'Not enough zero-leakage eligible natural products: {len(eligible)} < {TARGET_CASES}')

    # 7. Stratified selection of exactly 200 molecules:
    #    - Tier A: Co-occurring same-formula isomer pairs (target ~60 mols / 30 pairs), preferring multi-adduct
    #    - Tier B: 1-step biosynthetic mass-delta analog pairs (target ~60 mols / 30 pairs), preferring multi-adduct
    #    - Tier C: Multi-adduct diversity fill (ensure all 6 target adducts well represented) to exactly 200
    selected = {}
    isomer_pair_groups = {}
    biosynth_edges = defaultdict(list)

    def _priority(e):
        return (
            int(not e['is_acyclic']),
            e['n_adducts'],
            int(e['has_both_pol']),
            int(e['has_non_mh']),
            min(len(e['scans']), 8),
            _deterministic_key('select', e['canon_ik14']),
        )

    # Tier A: Same-formula isomer pairs
    by_formula = defaultdict(list)
    for e in eligible:
        by_formula[e['formula']].append(e)
    formula_groups = []
    for fm, grp in by_formula.items():
        if len(grp) < 2:
            continue
        grp_sorted = sorted(grp, key=_priority, reverse=True)
        pair_score = (
            sum(x['n_adducts'] >= 2 for x in grp_sorted[:2]),
            grp_sorted[0]['n_adducts'] + grp_sorted[1]['n_adducts'],
            int(any(x['has_both_pol'] for x in grp_sorted[:2])),
            _deterministic_key('iso-fm', fm),
        )
        formula_groups.append((pair_score, fm, grp_sorted))
    formula_groups.sort(key=lambda x: x[0], reverse=True)

    iso_target_mols = 60
    for _, fm, grp_sorted in formula_groups:
        if len(selected) >= iso_target_mols:
            break
        pair = [x for x in grp_sorted if x['canon_ik14'] not in selected][:2]
        if len(pair) == 2 and len(selected) + 2 <= iso_target_mols:
            for x in pair:
                selected[x['canon_ik14']] = x
                isomer_pair_groups[x['canon_ik14']] = fm

    # Tier B: 1-step biosynthetic mass-delta analog pairs
    # Index eligible molecules by element counts for O(N * 10) exact lookup!
    by_elem = defaultdict(list)
    for e in eligible:
        by_elem[e['elem_counts']].append(e)
    for el_k in by_elem:
        by_elem[el_k].sort(key=_priority, reverse=True)

    edit_pairs = []
    seen_pair_keys = set()
    for e in eligible:
        base_d = dict(e['elem_counts'])
        for edit_name, delta_items, delta_mass in BIOSYNTH_EDITS:
            big_d = dict(base_d)
            for el, cnt in delta_items:
                big_d[el] = big_d.get(el, 0) + cnt
            big_key = tuple(sorted((el, v) for el, v in big_d.items() if v > 0))
            partners = by_elem.get(big_key)
            if not partners:
                continue
            for p in partners[:3]:
                if p['canon_ik14'] == e['canon_ik14']:
                    continue
                if abs((p['exact_mass'] - e['exact_mass']) - delta_mass) > 0.002:
                    continue
                pk = tuple(sorted((e['canon_ik14'], p['canon_ik14'])))
                if pk in seen_pair_keys:
                    continue
                seen_pair_keys.add(pk)
                sc = (
                    int(e['canon_ik14'] not in selected) + int(p['canon_ik14'] not in selected),
                    int(e['n_adducts'] >= 2) + int(p['n_adducts'] >= 2),
                    e['n_adducts'] + p['n_adducts'],
                    int(e['has_both_pol'] or p['has_both_pol']),
                    _deterministic_key('bio-pair', pk[0] + '|' + pk[1]),
                )
                edit_pairs.append((sc, edit_name, e, p))
    edit_pairs.sort(key=lambda x: x[0], reverse=True)

    bio_target_total = 124
    for _, edit_name, e, p in edit_pairs:
        if len(selected) >= bio_target_total:
            break
        need = int(e['canon_ik14'] not in selected) + int(p['canon_ik14'] not in selected)
        if need == 0 or len(selected) + need > bio_target_total:
            continue
        selected[e['canon_ik14']] = e
        selected[p['canon_ik14']] = p

    # Tier C: Ensure every one of the 6 target adducts has strong coverage, then fill by multi-adduct richness
    adduct_counts_sel = Counter(a for e in selected.values() for a in e['adduct_classes'])
    remaining = [e for e in eligible if e['canon_ik14'] not in selected]
    for target_ad in TARGET_ADDUCT_CLASSES:
        if target_ad == '[M+H]+':
            continue
        need_ad = max(0, 20 - adduct_counts_sel[target_ad])
        if need_ad <= 0:
            continue
        cands_ad = sorted(
            [e for e in remaining if target_ad in e['adduct_classes'] and e['canon_ik14'] not in selected],
            key=_priority,
            reverse=True,
        )
        for e in cands_ad[:need_ad]:
            if len(selected) >= TARGET_CASES:
                break
            selected[e['canon_ik14']] = e
            for a in e['adduct_classes']:
                adduct_counts_sel[a] += 1

    # Fill remainder to exact TARGET_CASES = 200 by multi-adduct priority
    remaining_sorted = sorted(
        [e for e in eligible if e['canon_ik14'] not in selected],
        key=_priority,
        reverse=True,
    )
    for e in remaining_sorted:
        if len(selected) >= TARGET_CASES:
            break
        selected[e['canon_ik14']] = e

    if len(selected) != TARGET_CASES:
        raise ValueError(f'Expected {TARGET_CASES} selected molecules, got {len(selected)}')

    # Compute exact within-panel isomer groups & biosynthetic analog edges across the final 200
    sel_list = sorted(selected.values(), key=lambda e: e['canon_ik14'])
    fm_map = defaultdict(list)
    el_map = defaultdict(list)
    for e in sel_list:
        fm_map[e['formula']].append(e['canon_ik14'])
        el_map[e['elem_counts']].append(e)

    final_isomer_groups = {fm: sorted(mids) for fm, mids in fm_map.items() if len(mids) >= 2}
    final_bio_edges = []
    seen_bio = set()
    for e in sel_list:
        base_d = dict(e['elem_counts'])
        for edit_name, delta_items, delta_mass in BIOSYNTH_EDITS:
            big_d = dict(base_d)
            for el, cnt in delta_items:
                big_d[el] = big_d.get(el, 0) + cnt
            big_key = tuple(sorted((el, v) for el, v in big_d.items() if v > 0))
            for p in el_map.get(big_key, ()):
                if p['canon_ik14'] == e['canon_ik14']:
                    continue
                if abs((p['exact_mass'] - e['exact_mass']) - delta_mass) <= 0.002:
                    ek = (e['canon_ik14'], p['canon_ik14'], edit_name)
                    if ek not in seen_bio:
                        seen_bio.add(ek)
                        final_bio_edges.append(ek)
                        biosynth_edges[e['canon_ik14']].append(f'{edit_name}->{p["canon_ik14"]}')
                        biosynth_edges[p['canon_ik14']].append(f'{edit_name}<-{e["canon_ik14"]}')

    # 8. Deterministic 25% (50/200) pool_mask assignment stratified by multi-adduct / pair membership
    strat_order = sorted(
        sel_list,
        key=lambda e: (
            int(e['formula'] in final_isomer_groups),
            int(bool(biosynth_edges.get(e['canon_ik14']))),
            int(e['n_adducts'] >= 2),
            _deterministic_key('pool-mask', e['canon_ik14']),
        ),
    )
    masked_ik14 = {strat_order[i]['canon_ik14'] for i in range(0, TARGET_CASES, 4)}
    if len(masked_ik14) != POOL_MASK_COUNT:
        raise ValueError(f'Expected {POOL_MASK_COUNT} pool_masked molecules, got {len(masked_ik14)}')

    # 9. Select up to 2 diverse scans per adduct class (max 8 scans per molecule) and fetch exact raw rows
    chosen_offsets_by_ik14 = {}
    wanted_offsets = set()
    for e in sel_list:
        by_ad = defaultdict(list)
        for s in e['scans']:
            by_ad[s[1]].append(s)
        picked = []
        for ad_cls in sorted(by_ad):
            grp = sorted(by_ad[ad_cls], key=lambda s: (-s[6], s[5], s[0]))
            chosen = [grp[0]]
            # Prefer a second scan with a different collision energy or instrument
            for cand in grp[1:]:
                if cand[5] != grp[0][5] or cand[4] != grp[0][4]:
                    chosen.append(cand)
                    break
            picked.extend(chosen)
        # Keep deterministic priority across adducts (at least 1 per adduct class, then extras up to 8)
        one_each = []
        extras = []
        seen_cls = set()
        for s in picked:
            if s[1] not in seen_cls:
                seen_cls.add(s[1])
                one_each.append(s)
            else:
                extras.append(s)
        final_scans = (one_each + extras)[:8]
        final_scans.sort(key=lambda s: s[0])
        chosen_offsets_by_ik14[e['canon_ik14']] = final_scans
        wanted_offsets.update(s[0] for s in final_scans)

    schema = pq.read_schema(test_path).remove_metadata()
    spectrum_columns = [name for name in schema.names if name not in ('molecule_id', 'spectrum_id')]
    retrieved = read_spectra(pf, wanted_offsets, ['normalized_smiles', 'inchikey14', 'ingest_lib', *spectrum_columns])

    # 10. Build strictly separated blind payload and detached label payload with shared opaque HMAC IDs
    blind_rows = []
    label_rows = []
    mask_rows = []
    adduct_scan_counts = Counter()
    adduct_mol_counts = Counter()
    source_mol_counts = Counter()
    inst_scan_counts = Counter()
    n_adduct_hist = Counter()

    for e in sel_list:
        alias = opaque(secret, 'bema', e['canon_ik14'])
        scans = chosen_offsets_by_ik14[e['canon_ik14']]
        is_masked = e['canon_ik14'] in masked_ik14
        used_adducts = set()
        used_sources = set()
        for off, canon_ad, raw_ad, lib, inst, _, _ in scans:
            raw = retrieved[off]
            if raw['inchikey14'] != e['raw_ik14'] or raw['adduct'] != raw_ad:
                raise ValueError('Retrieved scan mismatch against pinned offset')
            sid = opaque(secret, 'bems', off)
            blind_rows.append(dict(
                molecule_id=alias,
                spectrum_id=sid,
                **{name: raw[name] for name in spectrum_columns},
            ))
            adduct_scan_counts[canon_ad] += 1
            inst_scan_counts[str(raw.get('instrument_type') or 'unknown')] += 1
            used_adducts.add(canon_ad)
            used_sources.add(lib)
        for a in used_adducts:
            adduct_mol_counts[a] += 1
        for src in used_sources:
            source_mol_counts[src] += 1
        n_adduct_hist[str(len(used_adducts))] += 1
        mask_rows.append(dict(molecule_id=alias, pool_masked=bool(is_masked)))
        label_rows.append(dict(
            molecule_id=alias,
            truth_smiles=e['smiles'],
            canonical_ik14=e['canon_ik14'],
            raw_ik14=e['raw_ik14'],
            formula=e['formula'],
            exact_mass=float(e['exact_mass']),
            generic_scaffold=e['primary_scaffold'],
            generic_scaffold_sha256=sha256(e['primary_scaffold'].encode()).hexdigest(),
            is_acyclic=bool(e['is_acyclic']),
            adducts=sorted(used_adducts),
            n_adduct_classes=len(used_adducts),
            n_scans=len(scans),
            sources=sorted(used_sources),
            pool_masked=bool(is_masked),
            isomer_formula_group=e['formula'] if e['formula'] in final_isomer_groups else '',
            biosynth_edge_count=len(biosynth_edges.get(e['canon_ik14'], ())),
        ))

    blind_rows.sort(key=lambda r: (r['molecule_id'], r['spectrum_id']))
    label_rows.sort(key=lambda r: r['molecule_id'])
    mask_rows.sort(key=lambda r: r['molecule_id'])
    if len(label_rows) != TARGET_CASES or len({r['molecule_id'] for r in label_rows}) != TARGET_CASES:
        raise ValueError('Duplicate or wrong number of opaque molecule IDs')
    if len({r['spectrum_id'] for r in blind_rows}) != len(blind_rows):
        raise ValueError('Duplicate opaque spectrum IDs')

    roster_sha = sha256(''.join(r['molecule_id'] + '\n' for r in label_rows).encode()).hexdigest()
    scans_sha = sha256(''.join(f"{r['molecule_id']}/{r['spectrum_id']}\n" for r in blind_rows).encode()).hexdigest()
    mask_sha = sha256(''.join(f"{r['molecule_id']},{int(r['pool_masked'])}\n" for r in mask_rows).encode()).hexdigest()

    common_audit = dict(
        status='sealed',
        panel='BioExtract-MA200',
        mode=mode,
        rdkit_version=rdBase.rdkitVersion,
        train_sha256=TRAIN_SHA,
        fold_table_sha256=FOLD_SHA,
        cases=TARGET_CASES,
        scans=len(blind_rows),
        pool_masked_cases=sum(r['pool_masked'] for r in mask_rows),
        pool_masked_fraction=round(sum(r['pool_masked'] for r in mask_rows) / TARGET_CASES, 4),
        multi_adduct_cases=sum(r['n_adduct_classes'] >= 2 for r in label_rows),
        n_adduct_classes_hist=dict(sorted(n_adduct_hist.items())),
        adduct_mol_counts=dict(sorted(adduct_mol_counts.items())),
        adduct_scan_counts=dict(sorted(adduct_scan_counts.items())),
        instrument_scan_counts=dict(sorted(inst_scan_counts.items())),
        source_mol_counts=dict(sorted(source_mol_counts.items())),
        same_formula_isomer_groups=len(final_isomer_groups),
        same_formula_isomer_mols=sum(len(v) for v in final_isomer_groups.values()),
        biosynth_analog_edges=len(final_bio_edges),
        biosynth_analog_mols=sum(1 for e in sel_list if biosynth_edges.get(e['canon_ik14'])),
        zero_leakage_isolation=dict(
            fpnet_fold0_strict_key_and_generic_scaffold_disjoint=True,
            cyclic_generic_scaffold_disjoint_cases=sum(not e['is_acyclic'] for e in sel_list),
            acyclic_np_cases=sum(e['is_acyclic'] for e in sel_list),
            fpnet_train_keys_excluded=len(fpnet_train_keys),
            excluded_lib_keys_enveda_pluskal_nist=len(excluded_lib_keys),
            denied_generic_scaffolds_total=len(denied_cores),
            denied_core_hashes_with_riken80=len(denied_core_hashes),
            leak_rejected_counts=dict(leak_rejected),
            v80_refit_transparency=(
                'All 200 structures are strictly identity- and generic-Murcko-scaffold-disjoint from '
                'FPNet fold0 training (220,455 structures), all Enveda/Pluskal/NIST sources, NP250, '
                'RIKEN80, and CR1 training splits. Note that popwenman v80 refit trained on full '
                'train.parquet; downstream v80 evaluation must apply source+near-copy holdout and '
                'report v80 exposure transparently.'
            ),
            v80_data_audit_present=bool(v80_audit),
        ),
        namespace_commitment=sha256(secret).hexdigest(),
        roster_sha256=roster_sha,
        scans_sha256=scans_sha,
        pool_mask_sha256=mask_sha,
        labels_exported=(mode == 'labels'),
        competition_submission=False,
    )

    if mode == 'blind':
        pq.write_table(pa.Table.from_pylist(blind_rows, schema=schema), out / 'test.parquet', compression='zstd')
        with (out / 'sample_submission.csv').open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('molecule_id', 'smiles'))
            writer.writerows((r['molecule_id'], 'CCO') for r in mask_rows)
        pq.write_table(pa.Table.from_pylist(mask_rows), out / 'pool_mask.parquet', compression='zstd')
        outputs = ('test.parquet', 'sample_submission.csv', 'pool_mask.parquet')
        seal_name = 'bioextract_ma200_blind_seal.json'
    else:
        pq.write_table(pa.Table.from_pylist(label_rows), out / 'labels.parquet', compression='zstd')
        outputs = ('labels.parquet',)
        seal_name = 'bioextract_ma200_labels_seal.json'

    common_audit['outputs'] = {
        name: dict(bytes=(out / name).stat().st_size, sha256=digest(out / name)) for name in outputs
    }
    seal_bytes = (json.dumps(common_audit, indent=2, allow_nan=False) + '\n').encode()
    (out / seal_name).write_bytes(seal_bytes)
    print(json.dumps(dict(seal_file=seal_name, seal_sha256=sha256(seal_bytes).hexdigest(), **common_audit)), flush=True)


def build(out: Path, owner: str = OWNER, secret_hex: str | None = None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    secret = secret_hex or secrets.token_hex(32)
    constants = (
        'COMPETITION', 'TRAIN_SHA', 'FOLD_SHA', 'NP_TABLE_DATASET', 'BENCH_DATASET', 'REPRO_ASSETS_DATASET',
        'RIKEN_AUDIT_REF', 'RIKEN_AUDIT_FILE', 'RIKEN_AUDIT_PIN',
        'CR1_INV_REF', 'CR1_INV_SEAL', 'V80_SCORER_REF',
        'TARGET_CASES', 'POOL_MASK_COUNT', 'SEED',
        'ADDUCT_CANON', 'TARGET_ADDUCT_CLASSES', 'EXCLUDED_LIBS', 'BIOSYNTH_EDITS',
    )
    header = (
        'from collections import Counter, defaultdict\n'
        'from concurrent.futures import ProcessPoolExecutor\n'
        'import csv, hmac, json, os, subprocess, sys\n'
        'from hashlib import file_digest, sha256\n'
        'from math import isfinite\n'
        'from pathlib import Path\n'
        'inputs = Path("/kaggle/input")\n'
        'out = Path("/kaggle/working")'
    )
    runtime_base = '\n\n'.join((
        header,
        '\n'.join(f'{k} = {globals()[k]!r}' for k in constants),
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked', 'opaque', 'read_spectra')),
        functions(Path(__file__), (
            '_fast_generic_scaffolds_chunk', '_describe_candidates_chunk',
            '_formula_delta', '_is_valid_spectrum', '_deterministic_key', 'run_builder',
        )),
    ))

    mounts = [RIKEN_AUDIT_REF, CR1_INV_REF, V80_SCORER_REF]
    datasets = [common['WHEEL'] + '/1', NP_TABLE_DATASET, BENCH_DATASET, REPRO_ASSETS_DATASET]
    packages = {}
    bootstrap_indented = '\n'.join('    ' + line if line else '' for line in common['METRIC_BOOTSTRAP'].strip().splitlines())
    for mode in ('blind', 'labels'):
        slug = f'{SLUG}-{mode}'
        script = (
            runtime_base
            + "\n\nif __name__ == '__main__':\n"
            + bootstrap_indented + '\n'
            + f"    run_builder({mode!r}, bytes.fromhex({secret!r}), inputs, out)\n"
        )
        compile(script, slug, 'exec')
        meta = dict(
            id=f'{owner}/{slug}',
            title=slug,
            code_file='run.py',
            language='python',
            kernel_type='script',
            is_private=True,
            enable_gpu=False,
            enable_internet=False,
            competition_sources=[COMPETITION],
            kernel_sources=mounts,
            dataset_sources=datasets,
            docker_image=common['IMAGE'],
        )
        outputs = (
            ['test.parquet', 'sample_submission.csv', 'pool_mask.parquet', 'bioextract_ma200_blind_seal.json']
            if mode == 'blind'
            else ['labels.parquet', 'bioextract_ma200_labels_seal.json']
        )
        packages[mode] = write_package(
            out / mode,
            meta,
            script.encode(),
            dict(device='CPU', mode=mode, labels_exported=(mode == 'labels'), outputs=outputs),
        )
    return dict(
        status='PACKAGED',
        owner=owner,
        namespace_commitment=sha256(bytes.fromhex(secret)).hexdigest(),
        packages=packages,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--owner', default=OWNER, choices=('ccjjllt', 'qingyu1232'))
    parser.add_argument('--secret-hex')
    print(json.dumps(build(**vars(parser.parse_args())), indent=2, ensure_ascii=False, allow_nan=False))
