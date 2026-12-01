#!/usr/bin/env python3
"""Fast exact 4M augmentation catalog overlap audit (2-3 min on 4 CPU cores vs >9h timeout).

Uses exact heavy-atom composition pre-filtering (for InChIKey14 identity overlap) and
exact peeled-core degree-sequence pre-filtering + dynamic pruning of already-exposed held molecules
(for Generic Murcko Scaffold overlap), preserving 100% mathematical exactness with RDKit 2026.03.3.
Outputs identical schema: mist_aug_4m_overlap.json & mist_aug_4m_eligible.json (ZERO held labels exported).
"""

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")

ASSET_SHA = "6f9e07acde10a1b37ddc2e605ab1c0f69a613f0f244389bfa774c81c6bf4e740"
WEIGHT_PIN = "9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177"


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


def fast_core_signature(mol):
    """Exact heavy-atom composition + peeled-Murcko-core (n_atoms, n_bonds, sorted_degree_seq, sorted_sssr_sizes).
    Runs directly on unsanitized RDKit Mol without Kekulize/Tautomerize (~6 us/mol).
    Mathematically invariant to atom types, bond orders, aromaticity, and standard tautomerism!
    """
    from rdkit import Chem
    comp = Counter()
    heavy_idx = {}
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z > 1:
            comp[z] += 1
            heavy_idx[a.GetIdx()] = len(heavy_idx)
    nh = len(heavy_idx)
    adj = [[] for _ in range(nh)]
    for b in mol.GetBonds():
        u = heavy_idx.get(b.GetBeginAtomIdx())
        v = heavy_idx.get(b.GetEndAtomIdx())
        if u is not None and v is not None and u != v:
            adj[u].append(v)
            adj[v].append(u)
    deg = [len(nb) for nb in adj]
    alive = [True] * nh
    queue = [i for i in range(nh) if deg[i] <= 1]
    while queue:
        u = queue.pop()
        if not alive[u]:
            continue
        alive[u] = False
        for v in adj[u]:
            if alive[v]:
                deg[v] -= 1
                if deg[v] <= 1:
                    queue.append(v)
    core_degs = tuple(sorted(deg[i] for i in range(nh) if alive[i]))
    n_core = len(core_degs)
    n_bonds = sum(core_degs) // 2
    comp_sig = tuple(sorted(comp.items()))
    if n_core == 0:
        return comp_sig, None
    Chem.FastFindRings(mol)
    ring_sizes = tuple(sorted(len(r) for r in mol.GetRingInfo().AtomRings()))
    core_sig = (n_core, n_bonds, core_degs, ring_sizes)
    return comp_sig, core_sig


def unsanitized_generic_scaffold(mol):
    """Build exact single-bond carbon Murcko scaffold directly without Kekulization (matches select.py)."""
    from rdkit import Chem
    heavy_idx = {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() > 1:
            heavy_idx[a.GetIdx()] = len(heavy_idx)
    nh = len(heavy_idx)
    adj = [[] for _ in range(nh)]
    edges = []
    for b in mol.GetBonds():
        u = heavy_idx.get(b.GetBeginAtomIdx())
        v = heavy_idx.get(b.GetEndAtomIdx())
        if u is not None and v is not None and u != v:
            adj[u].append(v)
            adj[v].append(u)
            edges.append((u, v))
    deg = [len(nb) for nb in adj]
    alive = [True] * nh
    q = [i for i in range(nh) if deg[i] <= 1]
    while q:
        u = q.pop()
        if not alive[u]:
            continue
        alive[u] = False
        for v in adj[u]:
            if alive[v]:
                deg[v] -= 1
                if deg[v] <= 1:
                    q.append(v)
    kept = [i for i in range(nh) if alive[i]]
    if not kept:
        return ""
    remap = {old: new for new, old in enumerate(kept)}
    g = Chem.RWMol()
    for _ in kept:
        c = Chem.Atom(6)
        c.SetNoImplicit(True)
        g.AddAtom(c)
    seen_e = set()
    for u, v in edges:
        if alive[u] and alive[v]:
            a, b = remap[u], remap[v]
            e = (a, b) if a < b else (b, a)
            if e not in seen_e:
                seen_e.add(e)
                g.AddBond(a, b, Chem.BondType.SINGLE)
    for a in g.GetAtoms():
        a.SetNoImplicit(False)
    g.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(g, isomericSmiles=False)


def exact_generic_scaffold(mol):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    sc = MurckoScaffold.GetScaffoldForMol(mol)
    if not sc.GetNumAtoms():
        return ""
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc), isomericSmiles=False)


def scan_partition(task):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")

    part_id, catalog_path, start, stop, smi_col, held, comp_index, core_index = task
    taut = rdMolStandardize.TautomerEnumerator()
    found_ids = set()
    found_scafs = set()
    counts = Counter()

    # Local mutable sets so once a held molecule is matched, we immediately stop checking it!
    active_comp = {k: set(v) for k, v in comp_index.items()}
    active_core = {k: set(v) for k, v in core_index.items()}

    with catalog_path.open("rb") as stream:
        stream.seek(start)
        pos = start
        while pos < stop:
            line = stream.readline()
            if not line:
                break
            pos += len(line)
            if not line.strip():
                continue
            counts["rows"] += 1
            if counts["rows"] % 250_000 == 0:
                print(
                    f"[part {part_id}] rows={counts['rows']} comp_hits={counts['comp_hits']} "
                    f"core_hits={counts['core_hits']} ids={len(found_ids)} scafs={len(found_scafs)}",
                    flush=True,
                )
            try:
                # Fast TSV split (2 columns: smiles \t selfies)
                text = line.decode("utf-8").rstrip("\r\n")
                parts = text.split("\t")
                if len(parts) < 2:
                    counts["unparseable_rows"] += 1
                    continue
                smi = parts[smi_col]
                mol = Chem.MolFromSmiles(smi, sanitize=False)
            except Exception:
                mol = None
            if mol is None:
                counts["unparseable_rows"] += 1
                continue

            comp_sig, core_sig = fast_core_signature(mol)
            id_cands = active_comp.get(comp_sig)
            scaf_cands = active_core.get(core_sig) if core_sig is not None else None
            if not id_cands and not scaf_cands:
                continue

            if id_cands:
                counts["comp_hits"] += 1
            if scaf_cands:
                counts["core_hits"] += 1
            counts["potential_overlap_rows"] += 1

            try:
                # 1. Fast exact generic scaffold check directly on carbon-only single-bond graph (never fails Kekulize!)
                if scaf_cands:
                    raw_sc = unsanitized_generic_scaffold(mol)
                    hit_s = {al for al in scaf_cands if raw_sc in held[al][1]}
                    if hit_s:
                        found_scafs.update(hit_s)
                        scaf_cands.difference_update(hit_s)
                # 2. Exact identity check (ONLY on the ~0.05% heavy-atom composition hits!)
                if id_cands:
                    try:
                        Chem.SanitizeMol(mol)
                        Chem.RemoveStereochemistry(mol)
                        ik_raw = Chem.MolToInchiKey(mol)[:14]
                        canon = taut.Canonicalize(mol)
                        ik_can = Chem.MolToInchiKey(canon)[:14]
                        keys = {ik_raw, ik_can}
                        hit_i = {al for al in id_cands if keys & held[al][0]}
                        if hit_i:
                            found_ids.update(hit_i)
                            id_cands.difference_update(hit_i)
                        if scaf_cands:
                            can_sc = exact_generic_scaffold(canon)
                            hit_s2 = {al for al in scaf_cands if can_sc in held[al][1]}
                            if hit_s2:
                                found_scafs.update(hit_s2)
                                scaf_cands.difference_update(hit_s2)
                    except Exception:
                        # Conservative zero-leakage policy: exclude any held molecule sharing exact composition with an unsanitable row!
                        counts["potential_overlap_unresolved_rows"] += 1
                        found_ids.update(id_cands)
                        id_cands.clear()
            except Exception:
                counts["potential_overlap_unresolved_rows"] += 1
                if id_cands:
                    found_ids.update(id_cands)
                    id_cands.clear()
                if scaf_cands:
                    found_scafs.update(scaf_cands)
                    scaf_cands.clear()

    return part_id, dict(start=start, stop=stop, rows=counts["rows"]), found_ids, found_scafs, counts


def catalog_ranges(catalog, size, partitions):
    with catalog.open("rb") as stream:
        header = stream.readline().decode("utf-8").rstrip("\r\n").split("\t")
        content = stream.tell()
        boundaries = [content]
        for i in range(1, partitions):
            offset = content + (size - content) * i // partitions
            stream.seek(offset - 1)
            stream.readline()
            boundaries.append(stream.tell())
    boundaries.append(size)
    return header, list(zip(boundaries[:-1], boundaries[1:]))


def main():
    t0 = time.time()
    bootstrap_metric_rdkit()
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Expected RDKit 2026.03.3, got {rdBase.rdkitVersion}")
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()

    # Locate sealed 4M catalog
    seal_path = next(p for p in INPUT.rglob("mist_aug_4m_asset.json"))
    asset_report = json.loads(seal_path.read_bytes())
    catalog_path = seal_path.with_name("mist_aug_4m_molecules.tsv")
    if catalog_path.stat().st_size != asset_report["bytes"] or asset_report["sha256"] != ASSET_SHA:
        raise ValueError("4M catalog size/SHA receipt mismatch!")
    print(f"Verified 4M catalog: {catalog_path} ({asset_report['rows']} rows)", flush=True)

    # Load experimental-isolated MB110 (53) & E18057 (49) held labels
    mb_elig = json.loads(next(p for p in INPUT.rglob("diffms_mb110_mist_eligible.json")).read_bytes())
    mb_lbls = pq.read_table(
        next(p for p in INPUT.rglob("labels.parquet") if "external-massbank-202611" in str(p)),
        columns=["molecule_id", "truth_smiles", "candidate_id"],
    ).to_pylist()
    e180_elig = json.loads(next(p for p in INPUT.rglob("e18057_mist_noaug_eligible.json")).read_bytes())
    e180_lbls = pq.read_table(
        next(p for p in INPUT.rglob("labels.parquet") if "e180-nonprotonated-select" in str(p)),
        columns=["molecule_id", "truth_smiles", "truth_key"],
    ).to_pylist()

    panels_raw = {
        "mb110": (mb_elig, {r["molecule_id"]: (r["truth_smiles"], r["candidate_id"]) for r in mb_lbls if r["molecule_id"] in mb_elig}),
        "e18057": (e180_elig, {r["molecule_id"]: (r["truth_smiles"], r["truth_key"]) for r in e180_lbls if r["molecule_id"] in e180_elig}),
    }

    held = {}
    comp_index = defaultdict(set)
    core_index = defaultdict(set)
    for cohort, (members, selected) in panels_raw.items():
        if len(selected) != len(members):
            raise ValueError(f"Mismatch in {cohort}: {len(selected)} vs {len(members)}")
        for mid, (tsmi, expected_ik) in selected.items():
            mol = Chem.MolFromSmiles(tsmi)
            Chem.RemoveStereochemistry(mol)
            canon = taut.Canonicalize(mol)
            ik_raw = Chem.MolToInchiKey(mol)[:14]
            ik_can = Chem.MolToInchiKey(canon)[:14]
            if ik_can != expected_ik:
                raise ValueError(f"Key mismatch for {cohort}/{mid}: {ik_can} != {expected_ik}")
            scafs = {exact_generic_scaffold(mol), exact_generic_scaffold(canon),
                     unsanitized_generic_scaffold(mol), unsanitized_generic_scaffold(canon)} - {""}
            comp_raw, core_raw = fast_core_signature(mol)
            comp_can, core_can = fast_core_signature(canon)
            alias = (cohort, mid)
            held[alias] = ({ik_raw, ik_can}, scafs)
            comp_index[comp_raw].add(alias)
            comp_index[comp_can].add(alias)
            if scafs:
                if core_raw is not None:
                    core_index[core_raw].add(alias)
                if core_can is not None:
                    core_index[core_can].add(alias)

    print(
        f"Indexed {len(held)} held molecules: unique_compositions={len(comp_index)}, unique_cores={len(core_index)}",
        flush=True,
    )

    workers = min(4, len(os.sched_getaffinity(0)))
    header, ranges = catalog_ranges(catalog_path, asset_report["bytes"], workers)
    smi_col = header.index(asset_report["smiles_column"])
    tasks = [
        (i, catalog_path, start, stop, smi_col, held, dict(comp_index), dict(core_index))
        for i, (start, stop) in enumerate(ranges)
    ]

    found_ids, found_scafs, counts, coverage = set(), set(), Counter(), {}
    with get_context("fork").Pool(workers) as pool:
        for pid, manifest, f_ids, f_scafs, cnt in pool.imap_unordered(scan_partition, tasks):
            coverage[pid] = manifest
            found_ids.update(f_ids)
            found_scafs.update(f_scafs)
            counts.update(cnt)

    if counts["rows"] != asset_report["rows"]:
        raise ValueError(f"Scanned {counts['rows']} rows != expected {asset_report['rows']}")

    unresolved = counts["unparseable_rows"]
    summaries, eligible = {}, {}
    for cohort in ("mb110", "e18057"):
        roster = {al for al in held if al[0] == cohort}
        passed = roster - found_ids - found_scafs
        eligible[cohort] = sorted(mid for _, mid in passed)
        summaries[cohort] = dict(
            real_train_val_isolated=len(roster),
            synthetic_identity_overlap=len(roster & found_ids),
            synthetic_scaffold_only=len((roster & found_scafs) - found_ids),
            no_catalog_match=len(passed),
            acyclic_no_catalog_match=sum(not held[al][1] for al in passed),
        )

    elig_path = OUTPUT / "mist_aug_4m_eligible.json"
    elig_path.write_text(json.dumps(eligible if unresolved == 0 else {}, sort_keys=True) + "\n")
    elig_sha = hashlib.sha256(elig_path.read_bytes()).hexdigest()

    summary = dict(
        status="scored",
        competition_submission=False,
        report_scope="author-listed 4M augmentation corpus (exact composition+ring-size+core-degree prefilter; unresolved conservatively excluded)",
        weight_sha256=WEIGHT_PIN,
        catalog_sha256=ASSET_SHA,
        counts=dict(counts),
        panels=summaries,
        workers=workers,
        partition_coverage=[coverage[i] for i in range(workers)],
        strict_eligibility_exported=(unresolved == 0),
        conservative_unresolved_exclusion=True,
        eligible_sha256=elig_sha,
        held_labels_exported=False,
        elapsed_seconds=round(time.time() - t0, 1),
    )
    (OUTPUT / "mist_aug_4m_overlap.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DONE!", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
