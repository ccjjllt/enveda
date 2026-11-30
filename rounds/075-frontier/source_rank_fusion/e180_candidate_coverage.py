"""Diagnose candidate availability after the prospective E18057 rankings were sealed."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-e18057-candidate-coverage"
MODEL = "enveda-075-0511-e18057-confirmation"
QUERIES = "enveda-075-e180-nonprotonated-blind"
LABELS = "enveda-075-e180-nonprotonated-select"


def scan_intervals(store, target, intervals, identify):
    import numpy as np
    from rdkit import Chem

    masses, offsets, buffer = store
    slices = []
    for low, high in sorted(intervals):
        start = int(np.searchsorted(masses, low, "left"))
        stop = int(np.searchsorted(masses, high, "right"))
        if slices and start <= slices[-1][1]:
            slices[-1] = (slices[-1][0], max(slices[-1][1], stop))
        else:
            slices.append((start, stop))
    hits, invalid, scanned = [], 0, 0
    for start, stop in slices:
        scanned += stop - start
        for a in range(start, stop, 8192):
            b = min(a + 8192, stop)
            base = int(offsets[a])
            chunk = bytes(buffer[base:int(offsets[b])])
            local = offsets[a:b + 1].astype(np.int64) - base
            for i, (lo, hi) in enumerate(zip(local[:-1], local[1:], strict=True), a):
                try:
                    text = chunk[lo:hi].decode("ascii")
                    mol = Chem.MolFromSmiles(text, sanitize=False)
                    if mol is None:
                        invalid += 1
                        continue
                    counts = Counter(atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1)
                    if tuple(sorted(counts.items())) != target[1]:
                        continue
                    key = identify(text)
                    if key is None:
                        invalid += 1
                    elif key == target:
                        hits.append(dict(row=i, mass=float(masses[i])))
                except (UnicodeDecodeError, ValueError, RuntimeError):
                    invalid += 1
    return dict(scanned=scanned, matches=hits, unresolved=invalid)


def audit(out, model_pin, query_pin, label_pin):
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    from c39_request_cache import identity_function
    from frozen_indexes import MAIN, TIER, digest, find, store

    RDLogger.DisableLog("rdApp.*")
    infer = json.loads(payload(mounted(MODEL, "e180_confirm_seal.json"), model_pin))
    blind = json.loads(payload(mounted(QUERIES, "blind_manifest.json"), query_pin))
    if infer["status"] != "sealed" or infer["blind_manifest_sha256"] != query_pin or blind["status"] != "frozen":
        raise ValueError("Unbound original prediction and spectral manifests")
    label_file = mounted(LABELS, "labels.parquet")
    payload(label_file, label_pin)
    query_file = mounted(QUERIES, "test.parquet")
    payload(query_file, blind["files"]["test.parquet"])
    data = pq.read_table(query_file, columns=["molecule_id", "adduct", "precursor_mz"]).to_pylist()
    stock = rankings(payload(mounted(MODEL, "koushik_stock.csv"), infer["files"]["koushik_stock.csv"]))
    labels = pq.read_table(label_file, columns=["molecule_id", "truth_key", "truth_smiles", "primary_adduct"]).to_pylist()
    if len(labels) != 57 or len(data) != 201 or {r["molecule_id"] for r in data} != stock.keys() or stock.keys() != {r["molecule_id"] for r in labels}:
        raise ValueError("Unexpected label, acquisition or prediction population")

    v3 = find("casmi26-v3-models", "engine.py").parent.parent
    sys.path.insert(0, str(v3))
    from casmi import chem

    neutral = defaultdict(list)
    masses = chem.neutral_mass(np.array([r["precursor_mz"] for r in data], dtype=float), np.array([r["adduct"] for r in data]))
    for row, mass in zip(data, masses, strict=True):
        if np.isfinite(mass) and mass > 0:
            neutral[row["molecule_id"]].append(mass)
    pool = find("casmi26-v2-pool", "pool_meta.parquet")
    if digest(pool) != MAIN:
        raise ValueError("Unexpected main candidate index")
    main = pq.read_table(pool, columns=["key", "mass", "smiles"]).to_pandas()
    vt = store("casmi26-vt0", "vt")
    if len(vt[0]) != TIER:
        raise ValueError("Unexpected VT0 index size")
    pubchem = {name: store("casmi26-pubchem-popularity-prior", name) for name in ("pc", "delta_pc", "growth_pc")}
    print("Verified frozen model, query, labels and candidate stores", flush=True)
    identify = identity_function()
    rows = []
    searches = {}
    for number, label in enumerate(labels, 1):
        mid = label["molecule_id"]
        truth = identify(label["truth_smiles"])
        mol = Chem.MolFromSmiles(label["truth_smiles"])
        if mol is None or truth is None or truth[0] != label["truth_key"] or not neutral[mid]:
            raise ValueError("Unusable official identity or native precursor at " + mid)
        theory = CalcExactMolWt(mol)
        center = float(np.median(neutral[mid]))
        low, high = center / (1 + 4.6e-6), center / (1 - 3e-6)
        half = max(.001, theory * 10e-6)
        theoretical = (theory - half, theory + half)
        windows = ((low, high), theoretical)
        raw = Chem.MolToInchiKey(mol)[:14]
        main_near = main.loc[main["key"].isin((raw, truth[0])) | main["mass"].between(low, high)
                             | main["mass"].between(*theoretical)]
        main_matches = [float(row.mass) for row in main_near.itertuples(index=False) if identify(row.smiles) == truth]
        exact = {"vt0": scan_intervals(vt, truth, windows, identify)}
        exact.update({name: scan_intervals(index, truth, windows, identify) for name, index in pubchem.items()})
        searches[mid] = exact
        fields = dict(molecule_id=mid, primary_adduct=label["primary_adduct"], theory_mass=theory,
                      native_center=center, mass_error_ppm=(center-theory)/theory*1e6,
                      theory_within_native_vt=low <= theory <= high,
                      mass_windows_disjoint=high < theoretical[0] or low > theoretical[1],
                      stock=next((i for i, s in enumerate(stock[mid], 1) if identify(s) == truth), 0),
                      main_index=bool(main_matches), main_within_native_vt=any(low <= m <= high for m in main_matches))
        for name, value in exact.items():
            fields[name + "_found"] = bool(value["matches"])
            fields[name + "_within_native_vt"] = any(low <= h["mass"] <= high for h in value["matches"])
        fields["any_tested_index"] = fields["main_index"] or any(v["matches"] for v in exact.values())
        fields["unresolved_in_mass_ranges"] = sum(v["unresolved"] for v in exact.values())
        rows.append(fields)
        if number % 5 == 0:
            print(f"Scanned {number}/{len(labels)} exact identities", flush=True)
    file = out / "e180_candidate_coverage_rows.csv"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = {name: sum(r[name] for r in rows) for name, value in rows[0].items() if isinstance(value, bool)}
    counts["stock_top25"] = sum(bool(r["stock"]) for r in rows)
    counts["missed_but_in_tested_index"] = sum(not r["stock"] and r["any_tested_index"] for r in rows)
    report = dict(status="audited", cases=len(rows), spectra=len(data), counts=counts, model_sha256=model_pin,
                  query_manifest_sha256=query_pin, labels_sha256=label_pin, per_query_sha256=digest(file),
                  checked_rows={name: sum(r[name]["scanned"] for r in searches.values()) for name in next(iter(searches.values()))},
                  index_rows=dict(main=len(main), vt0=len(vt[0]), **{k:len(v[0]) for k, v in pubchem.items()}),
                  scope="Main key or measured/theoretical mass neighborhood, three PubChem tiers and VT0 in the union of the native VT window and theory ± max(1 mDa, 10 ppm). Native VT window indicators on other tiers are diagnostic only. Packed SMILES outside the truth heavy-element signature were skipped before full RDKit normalization. Unchecked parts of these indexes and upstream training remain outside this audit.")
    dump(out / "e180_candidate_coverage.json", report)
    print(counts, flush=True)


def build(out):
    from real_trace_build import functions

    c = run_path(str(HERE.parent / "virtual_np/build.py"))
    ref = json.loads((ROOT / "data/references/075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
    files = {"c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()}
    source = HERE.parent / "pure_isolates/coverage.py"
    frozen = functions(source, ["find", "digest", "store"])
    constants = "\n".join(s for s in source.read_text().splitlines() if s.startswith(("ROOT=", "MAIN=", "TIER=")))
    files["frozen_indexes.py"] = ("from hashlib import file_digest\nfrom pathlib import Path\nimport numpy as np\n"
                                  + constants + "\n" + frozen).encode()
    payloads = {name: c["pack"](raw) for name, raw in files.items()}
    pins = ref["gpu"]["seal_sha256"], ref["blind_manifest_sha256"], ref["labels_sha256"]
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "rankings"])
    runtime = functions(Path(__file__), ["scan_intervals", "audit"])
    code = f"""import base64,csv,json,sys,subprocess,tempfile,zlib
from collections import Counter,defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
inputs=Path('/kaggle/input')
{c['METRIC_BOOTSTRAP']}
MODEL={MODEL!r}
QUERIES={QUERIES!r}
LABELS={LABELS!r}
{helpers}
{runtime}
with tempfile.TemporaryDirectory(prefix='e18057-availability-') as d:
    for name,(encoded,pin) in {payloads!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded))
        if sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (Path(d)/name).write_bytes(raw)
    sys.path.insert(0,d)
    audit(Path('/kaggle/working'),*{pins!r})
"""
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=c["IMAGE"], competition_sources=[],
                dataset_sources=[c["WHEEL"], c["ASSETS"], "dmitriigluzdov/casmi26-pubchem-popularity-prior", "ishankarnick/casmi26-vt0/1"],
                kernel_sources=[ref["gpu"]["ref"], ref["frozen_queries"], ref["selection"]])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
