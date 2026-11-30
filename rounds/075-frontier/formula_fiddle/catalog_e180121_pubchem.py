"""Replay measured spectral ranking on the frozen E180121 PubChem slots."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from catalog_e180121_pool import BASE, BLIND, CASES, ENERGY_COUNTS, MANIFEST, QUERY, SCANS, blind_query
from catalog_glacier_rank import ARMS as GL_ARMS, INSTRUMENT, ION, RUNNER, SHIFT, WEIGHTS, clean_peaks, cosine, load_model, rankings
from catalog_mist_rank import install_mist_runtime, load_encoder
from catalog_mist_soft_rank import rank_bits, variant_bits
from catalog_np234_glacier import prediction_jobs
from catalog_prior import checked, digest, emit, hill, mounted
from catalog_prior_whuf import OWNER, ROOT


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e180121-pubchem-v2"
STEM = "e180121_pubchem"
C34 = "f9404c9276c1208e82c4dda93329f3fffd8096c8cedf98338feb76776765422f"
C41 = "7fc3f74d2f88c9952e11b931ef6624e3fd51c374203d1828b691bed94e1a39c7"
BUDGET = 25
MIST_ARMS = ("c34", "c41", "mist", "shifted_mist", "c41_mist", "c41_shifted_mist")
FORWARD_ARMS = ("glacier", "shifted_glacier", "mist_glacier", "mist_shifted_glacier",
                "shifted_mist_glacier", "shifted_mist_shifted_glacier")
CONTROL = {"c34": (0.6514937614219911, 64, 108), "c41": (0.7615172706081796, 85, 108)}
PROTOCOL = (
    "Freeze the 25 archived C34 and C41 PubChem slots per query and verify identical official identity inventories. "
    "Only permute literal C41 candidates inside the slots occupied by the first neutral Hill formula from C34. "
    "Keep original C34 and the full native multi-scan ICEBERG/GLACIER C41 order as separate baselines. "
    "Use one protonated timsTOF scan closest to measured 40 eV, tied by opaque spectrum ID. Compare "
    "binary MIST (.187, Morgan radius 2, 4096 bits, unknown instrument), measured-energy QTOF GLACIER, "
    "equal reciprocal-rank fusion (offset 10), and MIST fusion with the native C41 order. "
    "Shift the experimental fragment masses by +.035 Da separately for each learned model. "
    "Use fixed candidate membership and keep all C41 positions outside the first formula unchanged."
)


def read_scans():
    from collections import Counter, defaultdict
    from math import isfinite

    import pyarrow.parquet as pq

    columns = ("molecule_id", "spectrum_id", "adduct", "precursor_mz", "instrument_type",
               "collision_energy_orig", "collision_energy_orig_units", "collision_energy_ev", "ms2_mzs",
               "ms2_normalized_intensities")
    rows = pq.read_table(blind_query(), columns=list(columns)).to_pylist()
    groups, energies = defaultdict(list), Counter()
    for row in rows:
        ce = row["collision_energy_ev"]
        if (row["adduct"] != ION or row["instrument_type"] != "timsTOF" or not 1.007276466621 < row["precursor_mz"]
                or not isfinite(row["precursor_mz"]) or row["collision_energy_orig_units"] != "eV" or len(ce) != 1
                or ce[0] not in ENERGY_COUNTS or float(row["collision_energy_orig"]) != ce[0]
                or len(row["ms2_mzs"]) < 4 or len(row["ms2_mzs"]) != len(row["ms2_normalized_intensities"])):
            raise ValueError("Unexpected anonymous acquisition conditions")
        groups[row["molecule_id"]].append(row)
        energies[ce[0]] += 1
    if (len(rows) != SCANS or len({r["spectrum_id"] for r in rows}) != SCANS or len(groups) != CASES
            or energies != ENERGY_COUNTS):
        raise ValueError("The E180121 anonymous roster differs")
    return {q: min(group, key=lambda r: (abs(r["collision_energy_ev"][0] - 40), r["spectrum_id"]))
            for q, group in groups.items()}


def first_formula_slots(scans):
    from collections import Counter
    from functools import lru_cache

    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    parent = BASE.split("/")[1]
    original = checked(mounted(parent, "pc_lists.json"), C34)
    native = checked(mounted(parent, "e004_candidate_inputs.json"), C41)["pubchem"]
    if original.keys() != native.keys() or original.keys() != scans.keys():
        raise ValueError("The two archived PubChem stages and measured spectra have different keys")
    identity = identity_function()

    @lru_cache(maxsize=8192)
    def formula(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError("An archived PubChem candidate is invalid")
        return hill(CalcMolFormula(molecule)) if Chem.GetFormalCharge(molecule) == 0 else None

    cases = {}
    for q in sorted(scans):
        raw = original[q]["pc"]
        fixed = native[q]["pc"]
        before, after = Counter(map(identity, raw)), Counter(map(identity, fixed))
        if len(raw) != BUDGET or len(fixed) != BUDGET or before != after or None in before:
            raise ValueError("Historical C41 did not preserve the official C34 candidate inventory")
        first = next((f for s in raw if (f := formula(s)) is not None), None)
        if first is None:
            raise ValueError("Historical C34 has no valid neutral Hill formula")
        positions = [i for i, s in enumerate(fixed) if formula(s) == first]
        scan = scans[q]
        cases[q] = dict(c34=raw, c41=fixed, positions=positions, formula=first, ranks={},
                        spectrum_id=scan["spectrum_id"], recorded_single_ev=scan["collision_energy_ev"][0])
    return cases


def reorder_slots(positions, order):
    if sorted(order) != list(range(len(positions))):
        raise ValueError("The first-formula candidate membership changed")
    result = list(range(BUDGET))
    for slot, source in zip(positions, order, strict=True):
        result[slot] = positions[source]
    return result


def join_c41(order):
    by_mist = {i: rank for rank, i in enumerate(order, 1)}
    return sorted(range(len(order)), key=lambda i: (-(1 / (10 + i + 1) + 1 / (10 + by_mist[i])), i))


def spectrum(row):
    return dict(precursor_mz=row["precursor_mz"],
                peaks=list(zip(row["ms2_mzs"], row["ms2_normalized_intensities"], strict=True)))


def predict_mist(tmp, out, sha_model, sha_runtime):
    import numpy as np
    from mist_features import fingerprint

    scans = read_scans()
    cases = first_formula_slots(scans)
    staged, model, encoder = load_encoder(tmp)
    from mist import utils

    if model != sha_model or digest(staged) != sha_runtime:
        raise ValueError("Binary MIST weights or packaged runtime changed")
    scratch = tmp / "subformulas"
    scratch.mkdir()
    for q, case in cases.items():
        positions = case["positions"]
        variants = variant_bits([{"variants": [{"smiles": case["c41"][i]}]} for i in positions])
        valid_elements = set(re.findall(r"[A-Z][a-z]?", case["formula"])) <= set(utils.VALID_ELEMENTS)
        scan = dict(spectrum(scans[q]), query_id=case["spectrum_id"], instrument="unknown", ion_type=ION)
        case["mist_audit"] = {}
        for arm, shift in (("mist", 0.), ("shifted_mist", SHIFT)):
            order = list(range(len(positions)))
            status = dict(status="no_slots_or_unsupported_elements")
            if variants and valid_elements:
                query = dict(scan, query_id=scan["query_id"] + ("_shifted" if shift else ""),
                             peaks=[(m + shift, i) for m, i in scan["peaks"]])
                p, status = fingerprint(query, case["formula"], encoder, scratch)
                if p is not None:
                    if p.shape != (4096,) or not np.isfinite(p).all() or not 0 <= p.min() <= p.max() <= 1:
                        raise ValueError("Invalid restored MIST probability vector")
                    order = rank_bits(variants, (p >= .187).astype(np.int32))
            case["mist_audit"][arm] = status
            case["ranks"][arm] = reorder_slots(positions, order)
            case["ranks"]["c41_" + arm] = reorder_slots(positions, join_c41(order))
    pin = emit(out / (STEM + "_mist_predictions.json"), cases)
    emit(out / (STEM + "_mist_seal.json"), dict(status="sealed", stage="mist", cases=CASES, scans=SCANS,
         query_sha256=QUERY, c34_sha256=C34, c41_sha256=C41, budget=BUDGET, prediction_sha256=pin,
         first_formula_slots=sum(len(r["positions"]) for r in cases.values()), model_sha256=model,
         model_runtime_sha256=sha_runtime, protocol=PROTOCOL))


def open_prediction(stage, pin):
    suffix = "" if stage == "mist" else "-gl"
    path = mounted(SLUG + suffix, STEM + f"_{stage}_seal.json")
    sealed = checked(path, pin)
    if (sealed["status"], sealed["stage"], sealed["cases"], sealed["scans"], sealed["query_sha256"],
            sealed["c34_sha256"], sealed["c41_sha256"], sealed["budget"], sealed["protocol"]) != (
            "sealed", stage, CASES, SCANS, QUERY, C34, C41, BUDGET, PROTOCOL):
        raise ValueError("The E180121 candidate and acquisition lineage differs")
    cases = checked(path.with_name(STEM + f"_{stage}_predictions.json"), sealed["prediction_sha256"])
    if len(cases) != CASES or sum(len(r["positions"]) for r in cases.values()) != sealed["first_formula_slots"]:
        raise ValueError("Missing E180121 prediction cases or first-formula positions")
    return sealed, cases


def predict_gl(tmp, out, mist_pin):
    mist, cases = open_prediction("mist", mist_pin)
    scans = read_scans()
    if cases.keys() != scans.keys():
        raise ValueError("Anonymous spectra and MIST roster differ")
    jobs = set()
    for q, case in cases.items():
        scan = scans[q]
        ce = case["recorded_single_ev"]
        if (scan["spectrum_id"], scan["collision_energy_ev"]) != (case["spectrum_id"], [ce]):
            raise ValueError("MIST and GLACIER must use the same measured spectrum and collision energy")
        jobs.update((case["c41"][i], ION, INSTRUMENT, ce) for i in case["positions"])
    gl, model, rdkit, torch = load_model(tmp)
    if gl.instr_token({"instrument": "timsTOF"}) != INSTRUMENT:
        raise ValueError("The archived instrument mapping changed")
    estimated = prediction_jobs(gl, model, jobs)
    for q, case in cases.items():
        positions = case["positions"]
        smiles = [case["c41"][i] for i in positions]
        records = [{"variants": [{"smiles": s}]} for s in smiles]
        lookup = {i: j for j, i in enumerate(positions)}
        ce = case["recorded_single_ev"]
        predicted = {s: estimated.get((s, ION, INSTRUMENT, ce)) for s in smiles}
        query = spectrum(scans[q])
        reported = {}
        for arm in ("mist", "shifted_mist"):
            original = [lookup[case["ranks"][arm][i]] for i in positions]
            result, audit = rankings(records, query, predicted, dict(catalog=list(range(len(positions))), mist=original))
            for method in ("glacier", "shifted_glacier"):
                reported[arm + "_" + method] = result["mist_" + method]
                if arm == "mist":
                    reported[method] = result[method]
            if arm == "mist":
                case["glacier_scored"] = len(audit["usable_candidates"])
        case["ranks"].update({arm: reorder_slots(positions, order) for arm, order in reported.items()})
    pin = emit(out / (STEM + "_gl_predictions.json"), cases)
    emit(out / (STEM + "_gl_seal.json"), dict(mist, stage="gl", prediction_sha256=pin, mist_seal_sha256=mist_pin,
         requested_conditions=len(jobs), scored_conditions=sum(v is not None for v in estimated.values()),
         gl_runner_sha256=RUNNER, gl_weights_sha256=WEIGHTS, gl_rdkit=rdkit, gl_torch=torch))


def grade(out, rank_pin, source, label_pin):
    import csv
    from collections import Counter
    from math import isclose

    from rdkit import RDLogger
    from c39_request_cache import identity_function

    seal, cases = open_prediction(source, rank_pin)
    path = mounted(LABELS, "e180121_score_only_labels_seal.json")
    provenance = checked(path, label_pin)
    labels = checked(path.with_name("e180121_score_only_labels.json"), provenance["label_sha256"])
    if (provenance["status"], provenance["query_sha256"], provenance["cases"],
            provenance["label_sha256"]) != ("sealed", QUERY, CASES, LABEL_DATA) or cases.keys() != labels.keys():
        raise ValueError("Independent E180 labels and candidate roster do not bind")
    RDLogger.DisableLog("rdApp.*")
    identify = identity_function()
    arms = MIST_ARMS + (FORWARD_ARMS if source == "gl" else ())
    rows = []
    for q, case in cases.items():
        label = labels[q]
        truth = identify(label["smiles"])
        raw_key, heavy = label["official_identity"]
        if truth != (raw_key, tuple(tuple(item) for item in heavy)):
            raise ValueError("Stored label differs from the official metric identity")
        c34, c41 = [identify(s) for s in case["c34"]], [identify(s) for s in case["c41"]]
        if len(c34) != BUDGET or len(c41) != BUDGET or Counter(c34) != Counter(c41) or None in c41:
            raise ValueError("Original inventory does not match the C41 baseline")
        positions = case["positions"]
        other = set(range(BUDGET)) - set(positions)
        if set(case["ranks"]) != set(arms[2:]):
            raise ValueError("Ranking protocol has missing or unrecognized arms")
        row = dict(molecule_id=q, scaffold=label["generic_scaffold"] or "acyclic:" + raw_key,
                   scaffold_disjoint=label["scaffold_disjoint"], measured_eV=case["recorded_single_ev"],
                   first_formula_slots=len(positions), truth_in_first_formula=truth in [c41[i] for i in positions],
                   glacier_scored=case.get("glacier_scored"))
        ranks = {"c34": c34, "c41": c41}
        for arm, order in case["ranks"].items():
            if sorted(order) != list(range(BUDGET)) or any(order[i] != i for i in other):
                raise ValueError("Ranking altered membership or updated a slot outside the first formula")
            ranks[arm] = [c41[i] for i in order]
        row.update({arm: next((i for i, key in enumerate(slate, 1) if key == truth), 0) for arm, slate in ranks.items()})
        rows.append(row)

    disjoint = [r for r in rows if r["scaffold_disjoint"]]
    if len(disjoint) != 115 or not all(r["identity_disjoint"] for r in labels.values()):
        raise ValueError("The independently sealed identity and scaffold subsets changed")
    reports = {}
    for name, subset in (("all", rows), ("identity_and_scaffold_disjoint", disjoint)):
        comparison = {arm: summary(subset, arm, "c41") for arm in arms}
        pairs = (("mist", "shifted_mist"), ("c41_mist", "c41_shifted_mist"))
        if source == "gl":
            pairs += (("glacier", "shifted_glacier"), ("mist_glacier", "mist_shifted_glacier"),
                      ("mist_glacier", "shifted_mist_glacier"), ("mist_glacier", "mist"), ("mist_glacier", "c41_mist"))
        reports[name] = dict(cases=len(subset), truth_in_first_formula=sum(r["truth_in_first_formula"] for r in subset),
                             metrics=comparison, paired={f"{a}_vs_{b}": summary(subset, a, b) for a, b in pairs})
    for arm, (mrr, first, hits) in CONTROL.items():
        current = reports["all"]["metrics"][arm]
        if not isclose(current["mrr25"], mrr, abs_tol=1e-12) or (current["cutoffs"][1]["count"], current["cutoffs"][25]["count"]) != (first, hits):
            raise ValueError("The independent scorer failed to reproduce original C34/C41 results")
    table = out / (STEM + f"_{source}_rows.csv")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit(out / (STEM + f"_{source}_result.json"), dict(status="scored", cases=CASES, rank_seal_sha256=rank_pin,
         label_seal_sha256=label_pin, prediction_sha256=seal["prediction_sha256"], per_query_sha256=digest(table),
         panels=reports, scope="Fixed historical PubChem nomination with independent E180 labels. The 115-case subset holds out identity and nonempty generic scaffold from WHUF and NP234, while checkpoint exposure remains unresolved."))


def build(args):
    import sys

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    marlin = run_path(str(HERE.parent / "marlin/build.py"))
    image, wheels = marlin["IMAGE"], []
    target = SLUG
    files = {}
    constants = ("SLUG", "STEM", "BLIND", "BASE", "MANIFEST", "QUERY", "CASES", "SCANS", "ENERGY_COUNTS", "C34", "C41",
                 "BUDGET", "MIST_ARMS", "FORWARD_ARMS", "PROTOCOL", "INSTRUMENT", "ION", "RUNNER", "SHIFT", "WEIGHTS")
    defs = "\n".join(f"{k}={globals()[k]!r}" for k in constants)
    defs += f"\nARMS={GL_ARMS!r}\n"
    shared = ("import json,re\nfrom hashlib import sha256\nfrom pathlib import Path\nfrom functools import lru_cache\n" + defs
              + "\n" + "\n".join(map(getsource, (checked, digest, emit, hill, mounted, blind_query, open_prediction))))
    if args.stage == "mist":
        deps = [BLIND, BASE, marlin["STAGE"], marlin["PREP"] + "/3"]
        wheels = ["kvswim/frigidckpts-casmi26/1"]
        hard = json.loads((ROOT / "data/references/075-whuf-catalog-mist-rank-2026-11-28.json").read_bytes())["seal"]
        model, runtime = hard["model_sha256"], hard["runtime_sha256"]
        subset = run_path(str(HERE.parent / "pure_isolates/build_positive.py"))["code_subset"]
        files["marlin_runtime.py"] = subset(HERE.parent / "marlin/pilot.py",
                {"STAGE", "VERSION", "MIST_SHA", "locate", "verify", "digest", "runtime"})
        fingerprint = functions(HERE.parent / "whuf_pilot/run_t4.py", ["fingerprint"])
        for old, new in (("if scan['instrument']!='qTof' or utils.instrument_to_type['Q-ToF (LCMS)']!='qtof':",
                          "if scan['instrument']!='unknown':"), ("instrument='Q-ToF (LCMS)'", "instrument='unknown'"),
                         ("return fp,dict(", "return probability.reshape(-1),dict(")):
            if fingerprint.count(old) != 1:
                raise ValueError("The verified MIST feature entrypoint changed")
            fingerprint = fingerprint.replace(old, new)
        files["mist_features.py"] = ("from math import prod\nimport json,re\nimport numpy as np\n" + fingerprint).encode()
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        methods = (read_scans, first_formula_slots, reorder_slots, join_c41, spectrum, load_encoder, variant_bits, rank_bits, predict_mist)
        files["predict.py"] = (shared + "\n" + "\n".join(map(getsource, methods)) +
                               f"\npredict_mist(Path(__file__).parent,Path('/kaggle/working'),{model!r},{runtime!r})\n").encode()
        run = getsource(install_mist_runtime) + "\ninstall_mist_runtime(inputs,tmp,'predict.py')\n"
    elif args.stage == "gl":
        target += "-gl"
        deps = [BLIND, f"{OWNER}/{SLUG}/{args.version}"]
        wheels = ["ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg"]
        methods = (read_scans, reorder_slots, spectrum, load_model, clean_peaks, cosine, rankings, prediction_jobs, predict_gl)
        run = ("import numpy as np\n" + shared + "\n" + "\n".join(map(getsource, methods)) +
               f"\npredict_gl(tmp,out,{args.seal!r})\n")
    else:
        labels = json.loads((ROOT / "data/references/075-e180121-catalog-pool-2026-11-28.json").read_bytes())
        if (labels["status"] != "SCORED" or labels["scorer_status"] != "COMPLETE" or labels["label_seal"]["query_sha256"] != QUERY
                or labels["result"]["metrics"]["identity_and_scaffold_disjoint"]["cases"] != 115):
            raise ValueError("Require the independent label and overlap receipt")
        label_data = labels["label_seal"]["label_sha256"]
        label_seal = labels["result"]["score_only_label_seal_sha256"]
        label_ref = labels["scorer"]
        score_defs = f"LABELS={label_ref.split('/')[1]!r}\nLABEL_DATA={label_data!r}\nCONTROL={CONTROL!r}\n"
        source = args.stage.removeprefix("score-")
        target += "-" + args.stage
        parent = SLUG + ("-gl" if source == "gl" else "")
        deps = [f"{OWNER}/{parent}/{args.version}", label_ref]
        image, wheels = common["IMAGE"], [common["WHEEL"]]
        files["c39_request_cache.py"] = (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes()
        score_fn = functions(HERE.parent / "source_rank_fusion/npx_head_protection.py", ["summary"])
        run = (common["METRIC_BOOTSTRAP"] + "\nfrom collections import defaultdict\n" + shared + "\n" + score_defs + score_fn + "\n"
               + getsource(grade) + f"\ngrade(out,{args.seal!r},{source!r},{label_seal!r})\n")
    packs = {k: common["pack"](data) for k, data in files.items()}
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
with tempfile.TemporaryDirectory(prefix='e180121-pubchem-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packs!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(data)
    sys.path.insert(0,directory)
{indent(run, '    ')}"""
    compile(source, target, "exec")
    for name, data in files.items():
        compile(data, name, "exec")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "run.py").write_text(source)
    metadata = dict(id=f"{OWNER}/{target}", title=target, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=image, competition_sources=[],
                    kernel_sources=deps, dataset_sources=wheels)
    (args.out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(sha256(source.encode()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("mist", "gl", "score-mist", "score-gl"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seal")
    cli.add_argument("--version", type=int, default=1)
    args = cli.parse_args()
    if args.stage != "mist" and (not args.seal or len(args.seal) != 64 or any(c not in "0123456789abcdef" for c in args.seal)):
        cli.error("Use a completed SHA-256 seal for the preceding blind stage")
    build(args)
