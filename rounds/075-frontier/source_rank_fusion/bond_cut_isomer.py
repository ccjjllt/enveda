"""Frozen MB110 same-formula isomer comparison with an acyclic single-bond spectrum."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-mb110-bond-cut-isomer"
CASCADE = "enveda-075-mb110-cascade-consensus"
BASELINE = "without_npx+expanded_consensus"
ELEMENT_MASS = dict(C=12., H=1.00782503223, N=14.00307400443, O=15.99491461957,
                    P=30.97376199842, S=31.9720711744, F=18.99840316273,
                    Cl=34.968852682, Br=78.9183376)
PROTON = 1.007276466621
SHIFTS = (-.070, -.035, 0., .035, .070)
ARMS = ("original", "bond_cut", "shift_minus", "shift_plus")
COLUMNS = ("molecule_id", "adduct", "ionization_mode", "precursor_mz",
           "ms2_mzs", "ms2_normalized_intensities")
POLICY = dict(
    cohort="Frozen MB110 replay, historical and reused for development",
    scope="Only neutral, connected CHNOPS/F/Cl/Br candidates in the first five with the head formula",
    model="Acyclic heavy-atom single-bond cuts, hydrogen-capped and hydrogen-loss neutral components, even nonnegative DBE for loss and remainder, charged remainder",
    scans="Unique reported positive protonated pairs consistent within 10 ppm or 5 mDa of formula mass, at least 6 measured peaks",
    scores="Square-root intensity weighted exclusive hits, subtract mean at neighboring 35 mDa shifted masses, equal scan weights",
    gate="Unique mean winner by at least 0.12, strictly preferred by all usable scans, at least two distinct exclusive hits in a scan",
    limitations="No charge-site probabilities, rearrangement, multipath fragmentation, collision-energy modeling, or independently verified precursor measurements",
)


def parse(text):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None, None
    return mol, CalcMolFormula(mol)


def neutral_dbe_valid(comp):
    twice = 2 * comp["C"] + 2 + comp["N"] + comp["P"] - comp["H"] - comp["F"] - comp["Cl"] - comp["Br"]
    return twice >= 0 and twice % 2 == 0 and comp["C"] >= 1


def fragment_masses(mol):
    from rdkit import Chem

    if len(Chem.GetMolFrags(mol)) != 1 or any(
        a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
        or a.GetSymbol() not in ELEMENT_MASS or a.GetSymbol() == "H"
        for a in mol.GetAtoms()
    ):
        return None, []
    per_atom = [Counter({a.GetSymbol(): 1, "H": a.GetTotalNumHs()}) for a in mol.GetAtoms()]
    total = sum(per_atom, Counter())
    parent = math.fsum(ELEMENT_MASS[e] * total[e] for e in ELEMENT_MASS) + PROTON
    neighbors = [tuple(n.GetIdx() for n in a.GetNeighbors()) for a in mol.GetAtoms()]
    universe = set(range(len(per_atom)))
    masses = set()
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        origin, blocked = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        visited, stack = {blocked}, [origin]
        while stack:
            idx = stack.pop()
            if idx not in visited:
                visited.add(idx)
                stack.extend(n for n in neighbors[idx] if n not in visited)
        group = visited - {blocked}
        for side in (group, universe - group):
            component = sum((per_atom[i] for i in side), Counter())
            for hydrogen in (-1, 1):
                loss = component.copy()
                loss["H"] += hydrogen
                if loss["H"] < 0 or loss["H"] > total["H"]:
                    continue
                remainder = total - loss
                if not (neutral_dbe_valid(loss) and neutral_dbe_valid(remainder)):
                    continue
                loss_mass = math.fsum(ELEMENT_MASS[e] * loss[e] for e in ELEMENT_MASS)
                fragment = parent - loss_mass
                if loss_mass >= 15 and fragment >= 35:
                    masses.add(fragment)
    return parent, sorted(masses)


def usable_scans(scans, precursor):
    from formula_blind import peaks_for_ranking

    seen = set()
    for scan in scans:
        if (str(scan["adduct"]).strip() not in {"[M+H]+", "[M+H]1+"}
            or not str(scan["ionization_mode"]).lower().startswith("pos")):
            continue
        mass = scan["precursor_mz"]
        if not math.isfinite(mass) or abs(mass - precursor) > max(.005, precursor * 10e-6):
            continue
        peaks = tuple(zip(scan["ms2_mzs"], scan["ms2_normalized_intensities"], strict=True))
        if peaks in seen:
            continue
        seen.add(peaks)
        used = peaks_for_ranking(dict(precursor_mz=mass, peaks=peaks))
        if len(used) >= 6:
            yield used


def evidence(masses, scans):
    from bisect import bisect_left

    import numpy as np

    scores = np.zeros((len(SHIFTS), len(scans), len(masses)))
    hits = np.zeros_like(scores, dtype=int)
    for scan_idx, scan in enumerate(scans):
        for mz, weight in scan:
            tolerance = min(.015, max(.003, mz * 20e-6))
            for shift_idx, shift in enumerate(SHIFTS):
                centered = mz + shift
                supported = []
                for j, positions in enumerate(masses):
                    left = bisect_left(positions, centered - tolerance)
                    if left < len(positions) and positions[left] <= centered + tolerance:
                        supported.append(j)
                if len(supported) == 1:
                    scores[shift_idx, scan_idx, supported[0]] += weight
                    hits[shift_idx, scan_idx, supported[0]] += 1
    return scores, hits


def promote(slate, scans):
    import numpy as np

    arms = {arm: slate for arm in ARMS}
    leading = [parse(s) for s in slate[:5]]
    places = [i for i, (mol, key) in enumerate(leading) if mol is not None and key == leading[0][1]]
    if len(places) < 2:
        return arms, dict(status="fewer_than_two_same_formula", candidates=len(places))
    chemistry = [fragment_masses(leading[i][0]) for i in places]
    parent = chemistry[0][0]
    if parent is None or any(m is None or abs(m - parent) > 1e-6 for m, _ in chemistry):
        return arms, dict(status="unsupported_chemistry", candidates=len(places))
    scans = list(usable_scans(scans, parent))
    if not scans:
        return arms, dict(status="no_eligible_scan", candidates=len(places))
    masses = [predicted for _, predicted in chemistry]
    raw, counts = evidence(masses, scans)
    details = {}
    for arm, shift_idx in (("bond_cut", 2), ("shift_minus", 1), ("shift_plus", 3)):
        corrected = raw[shift_idx] - .5 * (raw[shift_idx - 1] + raw[shift_idx + 1])
        averages = corrected.mean(axis=0)
        winner = int(np.argmax(averages))
        gap = corrected[:, winner] - np.max(np.delete(corrected, winner, axis=1), axis=1)
        most_hits = int(np.max(counts[shift_idx, :, winner]))
        position = places[winner]
        eligible = gap.mean() >= .12 and np.all(gap > 0) and most_hits >= 2
        if eligible:
            arms[arm] = [slate[position], *slate[:position], *slate[position + 1:]]
        details[arm] = dict(position=position + 1, average_gap=float(gap.mean()), min_gap=float(gap.min()),
                            most_exclusive_hits=most_hits, eligible=bool(eligible))
    return arms, dict(status="scored", scans=len(scans), candidates=len(places),
                      distinct_predicted_masses=[len(m) for m in masses], decisions=details)


def predict(tmp, out, archive_pin, query_pin):
    import pyarrow.parquet as pq
    from rdkit import RDLogger
    from frozen import mounted, payload, dump

    RDLogger.DisableLog("rdApp.*")
    path = mounted(CASCADE, "cascade_consensus_seal.json")
    seal = json.loads(payload(path, archive_pin))
    if seal["status"] != "sealed" or seal["cohort"] != "mb110" or seal["queries"] != 110:
        raise ValueError("Unexpected MassBank prediction archive")
    archive = json.loads(payload(path.parent / "cascade_consensus_predictions.json", seal["prediction_sha256"]))
    source = tmp / "query.parquet"
    payload(source, query_pin)
    groups = defaultdict(list)
    for row in pq.read_table(source, columns=list(COLUMNS)).to_pylist():
        groups[row["molecule_id"]].append(row)
    if groups.keys() != archive.keys() or len(groups) != seal["queries"]:
        raise ValueError("Anonymous query roster differs")
    predictions, audit = {}, {}
    for key, candidates in archive.items():
        slate = candidates[BASELINE]
        arms, audit[key] = promote(slate, groups[key])
        if any(Counter(order) != Counter(slate) for order in arms.values()):
            raise ValueError("Candidate slate membership changed")
        predictions[key] = arms
    pin = dump(out / "bond_cut_predictions.json", dict(rankings=predictions, audit=audit))
    dump(out / "bond_cut_seal.json", dict(status="sealed", cohort="mb110", queries=len(groups),
        prediction_sha256=pin, cascade_seal_sha256=archive_pin, query_sha256=query_pin, policy=POLICY))


def grade(tmp, out, seal_pin, label_pin):
    import pyarrow.parquet as pq
    from frozen import mounted, payload, dump, summary
    from c39_request_cache import identity_function

    path = mounted(SLUG, "bond_cut_seal.json")
    seal = json.loads(payload(path, seal_pin))
    data = json.loads(payload(path.parent / "bond_cut_predictions.json", seal["prediction_sha256"]))
    labels = tmp / "labels.parquet"
    payload(labels, label_pin)
    known = pq.read_table(labels, columns=["molecule_id", "truth_key", "truth_smiles", "scaffold"]).to_pylist()
    if {r["molecule_id"] for r in known} != data["rankings"].keys() or len(known) != seal["queries"]:
        raise ValueError("Unexpected scorer cohort")
    identify = identity_function()
    rows = []
    for label in known:
        truth = identify(label["truth_smiles"])
        if truth is None or truth[0] != label["truth_key"]:
            raise ValueError("Invalid competition metric identity")
        key = label["molecule_id"]
        alternatives = data["rankings"][key]
        row = dict(molecule_id=key, scaffold=label["scaffold"])
        for arm in ARMS:
            order = alternatives[arm]
            row[arm] = next((i for i, text in enumerate(order, 1) if identify(text) == truth), 0)
            row["changed_" + arm] = order != alternatives["original"]
        rows.append(row)
    csv_path = out / "bond_cut_rows.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out / "bond_cut_result.json", dict(
        status="scored", cohort="mb110", seal_sha256=seal_pin, label_sha256=label_pin, policy=seal["policy"],
        metrics={arm: summary(rows, arm, "original") for arm in ARMS},
        actions={arm: sum(r["changed_" + arm] for r in rows) for arm in ARMS},
        applicability=dict(Counter(row["status"] for row in data["audit"].values())),
        gates={arm: sum(r.get("decisions", {}).get(arm, {}).get("eligible", False) for r in data["audit"].values())
               for arm in ARMS[1:]},
        per_query_sha256=sha256(csv_path.read_bytes()).hexdigest()))


def build(args):
    from real_trace_build import functions

    frontier = HERE.parent
    common = run_path(str(frontier / "virtual_np/build.py"))
    config = run_path(str(frontier / "vt_fill/build.py"))["CONFIG"]["mb110"]
    owner, _, folder, query_sha, label_sha = config
    names = ["parse", "neutral_dbe_valid", "fragment_masses", "usable_scans", "evidence", "promote", "predict"] \
        if args.stage == "predict" else ["grade"]
    bundled = ("from collections import Counter, defaultdict\nimport csv, json, math\nfrom hashlib import sha256\n"
               + "".join(f"{n}={globals()[n]!r}\n" for n in
                         ("SLUG", "CASCADE", "BASELINE", "ELEMENT_MASS", "PROTON", "SHIFTS", "ARMS", "COLUMNS", "POLICY"))
               + functions(Path(__file__), names))
    helpers = functions(HERE / "npx_head_protection.py", ["payload", "mounted", "dump", "summary"])
    files = {
        "bond_cut.py": bundled.encode(),
        "frozen.py": ("import json\nfrom collections import defaultdict\nfrom hashlib import sha256\nfrom pathlib import Path\n"
                      + helpers).encode(),
    }
    if args.stage == "predict":
        job, upstream = SLUG, CASCADE
        query = (Path(folder) / "blind/test.parquet").read_bytes()
        if sha256(query).hexdigest() != query_sha:
            raise ValueError("Anonymous spectrum archive differs")
        files["query.parquet"] = query
        files["formula_blind.py"] = (frontier / "pure_isolates/formula_blind.py").read_bytes()
        call = f"predict(tmp,out,{args.seal!r},{query_sha!r})"
    else:
        job, upstream = SLUG + "-score", SLUG
        labels = (Path(folder) / "private/score_labels.parquet").read_bytes()
        if sha256(labels).hexdigest() != label_sha:
            raise ValueError("Scoring labels differ")
        files["labels.parquet"] = labels
        files["c39_request_cache.py"] = (frontier / "virtual_np/c39_request_cache.py").read_bytes()
        call = f"grade(tmp,out,{args.seal!r},{label_sha!r})"
    for filename, content in files.items():
        if filename.endswith(".py"):
            compile(content, filename, "exec")
    packed = {name: common["pack"](content) for name, content in files.items()}
    runner = f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='bond-cut-') as directory:
    tmp=Path(directory)
    for filename,(sealed,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(sealed))
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(filename)
        (tmp/filename).write_bytes(raw)
    sys.path.insert(0,directory)
    from bond_cut import {args.stage}
    {call}
"""
    compile(runner, job, "exec")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run.py").write_text(runner)
    meta = dict(id=f"{owner}/{job}", title=job, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common["WHEEL"]],
                kernel_sources=[f"{owner}/{upstream}/{args.version}"], competition_sources=[], docker_image=common["IMAGE"])
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--seal", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--version", type=int, default=1)
    build(parser.parse_args())
