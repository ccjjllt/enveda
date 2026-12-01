"""Freeze rare-ion holdout exposure before running the released real-only MIST."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

import diffms_fp2mol_pilot as model
import diffms_mb110_conditional as mist
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = "jiyujia"
SLUG = "enveda-075-e18057-mist-noaug"
OVERLAP = "e18057_mist_noaug_overlap.json"
ELIGIBLE = "e18057_mist_noaug_eligible.json"
LABEL_SLUG = "enveda-075-e180-nonprotonated-select"
ROSTER_SLUG = "enveda-075-diffms-mist-training-roster"
ROSTER_PIN = "4e9b65cbdd6be420bf1e4461797fe3acce64501f150d8390eddf1ea16a73e29c"
ROSTER_SEAL = "5d2198befad6f96416d02686e1a73a1b401ce2d73d81d04ac8f5a57520475be7"
LABEL_PIN = "d6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552"
ROWS = 57
SUPPORTED = ("[M+K]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+")
QUERY_SLUG = "enveda-075-e180-nonprotonated-blind"
QUERY_PIN = "1bf6570d2684bd6f6c831daa08598503d892d75b3bc8dd6be4347e9c63370235"
FORMULA_SLUG = "enveda-075-los-blind-formula-proposals"
FORMULA_PIN = "d9a1ae193d27b194844eb917d2fb1a3f36e316d62b89f77684abbb6d830a63e0"
POSTERIOR_SEAL = "e18057_mist_noaug_posteriors.json"
POSTERIOR_ARRAY = "e18057_mist_noaug_posteriors.npz"
FORMULA_ARMS = ("c34_mass_top5", "catalog_top5", "fiddle_top5")
VIEW_NAMES = ("real", "wrong", "parent_only")


def audit():
    import pyarrow.parquet as pq
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    tags = set(sys_tags())
    wheel, = {p.resolve() for p in INPUT.rglob("rdkit-2026.3.3-*.whl") if tags & parse_wheel_filename(p.name)[3]}
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", str(wheel)], check=True)
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the original competition identity normalizer")
    RDLogger.DisableLog("rdApp.*")
    tautomer = rdMolStandardize.TautomerEnumerator()

    def scaffold(mol):
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else ""

    def identity(mol):
        Chem.RemoveStereochemistry(mol)
        normalized = tautomer.Canonicalize(mol)
        raw, key = Chem.MolToInchiKey(mol)[:14], Chem.MolToInchiKey(normalized)[:14]
        if len(raw) != 14 or len(key) != 14:
            raise ValueError("Unresolved training or held identity")
        return raw, key, {scaffold(mol), scaffold(normalized)}

    asset = json.loads(check(mounted(ROSTER_SLUG, "mist_msg_training_roster.json"), ROSTER_SEAL).read_bytes())
    if asset["roster_sha256"] != ROSTER_PIN or asset["feature_rows"] != {"train": 194119, "val": 19429}:
        raise ValueError("Wrong independent MIST training provenance asset")
    path = check(mounted(ROSTER_SLUG, "mist_msg_training_roster.tsv.gz"), ROSTER_PIN)
    with gzip.open(path, "rt") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    labels = pq.read_table(check(mounted(LABEL_SLUG, "labels.parquet"), LABEL_PIN),
                           columns=["molecule_id", "truth_smiles", "truth_key", "primary_adduct"]).to_pylist()
    if len(labels) != ROWS or len({r["molecule_id"] for r in labels}) != ROWS or len(rows) != 213548:
        raise ValueError("A published training or held roster changed")

    held, elements, cores = {}, set(), set()
    for row in labels:
        mol = Chem.MolFromSmiles(row["truth_smiles"])
        composition, core = topology_signature(mol)
        raw, canonical, scaffolds = identity(mol)
        if canonical != row["truth_key"]:
            raise ValueError("Holdout identity differs from its original metric key")
        held[row["molecule_id"]] = (raw, canonical, scaffolds, row["primary_adduct"])
        elements.add(composition)
        cores.add(core)
    exposed_ids = {row["inchikey14"] for row in rows}
    exposed_scaffolds, normalized = set(), 0
    for smiles in sorted({row["smiles"] for row in rows}):
        mol = Chem.MolFromSmiles(smiles)
        composition, core = topology_signature(mol)
        if composition not in elements and core not in cores:
            continue
        raw, canonical, scopes = identity(mol)
        exposed_ids.update((raw, canonical))
        exposed_scaffolds.update(scopes)
        normalized += 1

    groups, eligible = defaultdict(Counter), []
    for mid, (raw, canonical, scopes, ion) in held.items():
        counts = groups[ion]
        counts["cases"] += 1
        if raw in exposed_ids or canonical in exposed_ids:
            counts["structure_overlap"] += 1
        elif scopes & exposed_scaffolds:
            counts["scaffold_overlap_only"] += 1
        else:
            counts["eligible"] += 1
            if ion in SUPPORTED:
                eligible.append(mid)
                counts["eligible_supported_primary_ion"] += 1

    eligibility = OUTPUT / ELIGIBLE
    eligibility.write_text(json.dumps(sorted(eligible)) + "\n")
    result = dict(status="sealed", cases=ROWS, training_roster_sha256=ROSTER_PIN, training_rows=len(rows),
                  normalized_training_structures=normalized, label_sha256=LABEL_PIN,
                  eligible_supported=len(eligible), eligible_sha256=file_pin(eligibility), by_primary_ion=groups,
                  accessions_directly_comparable=bool(asset["source_id_uses_massbank_format"]),
                  scope="Training and selected validation. Exclude raw and metric connectivity or raw and metric generic scaffold.",
                  labels_exported=False, competition_submission=False)
    (OUTPUT / OVERLAP).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


def build_overlap(out):
    constants = dict(OUTPUT=Path("/kaggle/working"), INPUT=Path("/kaggle/input"), ROSTER_SLUG=ROSTER_SLUG,
                     LABEL_SLUG=LABEL_SLUG, ROSTER_PIN=ROSTER_PIN, ROSTER_SEAL=ROSTER_SEAL, LABEL_PIN=LABEL_PIN,
                     ROWS=ROWS, SUPPORTED=SUPPORTED, OVERLAP=OVERLAP, ELIGIBLE=ELIGIBLE)
    source = "\n\n".join((
        "import csv,gzip,hashlib,json,subprocess,sys\nfrom collections import Counter,defaultdict,deque\nfrom pathlib import Path",
        "\n".join(f"{key}={value!r}" if not isinstance(value, Path) else f"{key}=Path({str(value)!r})"
                  for key, value in constants.items()),
        *(getsource(fn) for fn in (model.mounted, model.file_pin, model.check)),
        functions(HERE / "diffms_mist_provenance.py", ("topology_signature",)), getsource(audit),
        "audit()\n",
    ))
    return package(out, "overlap", source, (f"{OWNER}/{ROSTER_SLUG}/1", f"{OWNER}/{LABEL_SLUG}/2"), False)


def read_anonymous():
    import pyarrow.parquet as pq

    overlap_path = check(mounted(OVERLAP_SLUG, OVERLAP), OVERLAP_PIN)
    overlap = json.loads(overlap_path.read_bytes())
    eligible = json.loads(check(overlap_path.with_name(ELIGIBLE), overlap["eligible_sha256"]).read_bytes())
    if (overlap["status"] != "sealed" or overlap["training_roster_sha256"] != ROSTER_PIN or overlap["labels_exported"]
            or len(set(eligible)) != overlap["eligible_supported"] or not eligible or any(INPUT.rglob("labels.parquet"))):
        raise ValueError("Only the eligible anonymous roster may enter inference")
    query = check(mounted(QUERY_SLUG, "test.parquet"), QUERY_PIN)
    scans = pq.read_table(query, columns=["molecule_id", "spectrum_id", "adduct", "instrument_type",
                                         "precursor_mz", "collision_energy_ev", "ms2_mzs",
                                         "ms2_normalized_intensities"]).to_pylist()
    queries = defaultdict(list)
    for scan in scans:
        if scan["adduct"] in SUPPORTED:
            queries[scan["molecule_id"]].append(scan)
    if len(scans) != 201 or len({row["molecule_id"] for row in scans}) != ROWS or not set(eligible) <= queries.keys():
        raise ValueError("The original measured native spectrum roster changed")
    seal_path = check(mounted(FORMULA_SLUG, "los_blind_heavy_proposals_seal.json"), FORMULA_PIN)
    seal = json.loads(seal_path.read_bytes())
    proposals = json.loads(check(seal_path.with_name("los_blind_heavy_proposals.json"), seal["proposal_sha256"])
                           .read_bytes())["per_query"]
    if seal["status"] != "sealed" or len(proposals) != ROWS or not set(eligible) <= proposals.keys():
        raise ValueError("Unbound anonymous native formula predictions")
    formulas = {}
    for mid in eligible:
        by_arm = proposals[mid]
        formulas[mid] = list(dict.fromkeys(f for rank in range(5) for arm in FORMULA_ARMS
                                           for f in by_arm[arm][rank:rank + 1]))[:5]
    return queries, formulas, overlap["eligible_sha256"]


def posterior():
    dependencies()
    import numpy as np
    import torch
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(4)
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the original metric wheel")
    queries, formulas, eligibility_pin = read_anonymous()
    indices, features, detail, counts, pending = [], defaultdict(list), [], Counter(), []
    with tempfile.TemporaryDirectory() as staging:
        scratch = Path(staging)
        source_path = check(mounted(ASSET_SLUG, f"DiffMS-{SOURCE}.tar.gz"), SOURCE_PIN)
        with tarfile.open(source_path) as source:
            source.extractall(scratch, filter="data")
        repo = scratch / f"DiffMS-{SOURCE}"
        sys.path[:0] = [str(repo), str(repo / "src")]
        from src.mist import utils
        from src.mist.data.data import Spectra
        from src.mist.data.featurizers import PeakFormula
        from src.mist.models.checkpoint import load_mist_checkpoint

        if any(utils.ion_remap.get(ion) not in utils.ION_LST for ion in SUPPORTED):
            raise ValueError("Expected original single/double water-loss, ammonium, potassium and sodium aliases")
        encoder = load_mist_checkpoint(check(mounted(ASSET_SLUG, "mist_msg_noaug.ckpt"), MIST_PIN))
        folder = scratch / "subformulae"
        folder.mkdir()
        semantic_controls = verify_morgan_semantics()
        with torch.inference_mode():
            for mid, candidates in formulas.items():
                def scan_order(scan):
                    energy = scan["collision_energy_ev"] or ()
                    return (not bool(energy), abs(float(energy[0]) - 40) if energy else 0,
                            -len(scan["ms2_mzs"]), scan["spectrum_id"])

                same = queries[mid]
                ion_counts = Counter(row["adduct"] for row in same)
                original = min(same, key=lambda row: (-ion_counts[row["adduct"]], scan_order(row)))
                ion = utils.ion_remap[original["adduct"]]
                precursor = float(original["precursor_mz"])
                donor_options = [(abs(row["precursor_mz"] - precursor), mid2, row["spectrum_id"], row)
                                 for mid2, other_scans in queries.items() if mid2 != mid
                                 for row in other_scans
                                 if row["adduct"] == original["adduct"]
                                 and row["instrument_type"] == original["instrument_type"]
                                 and row["collision_energy_ev"] == original["collision_energy_ev"]
                                 and row["collision_energy_ev"]
                                 and row["ms2_mzs"] != original["ms2_mzs"]
                                 and abs(row["precursor_mz"] - precursor) <= 10.0]
                donor = min(donor_options, key=lambda option: option[:3]) if donor_options else None
                counts["queries_with_wrong_within_10da"] += donor is not None
                counts["queries_with_wrong_within_10ppm"] += donor is not None and donor[0] <= precursor * 1.e-5
                for formula in candidates:
                    if not utils.has_valid_els(formula):
                        counts["unsupported_formula_elements"] += 1
                        continue
                    mass_error = abs(utils.formula_mass(formula) + utils.ion_to_mass[ion] - precursor)
                    if mass_error > precursor * 1.e-5:
                        counts["outside_native_10ppm"] += 1
                        continue
                    indices.append((mid, formula))
                    fragments = {}
                    for arm, observation in (("real", original), ("wrong", donor[-1] if donor else None),
                                             ("parent_only", None)):
                        if arm == "wrong" and observation is None:
                            pending.append((arm, None))
                            fragments[arm] = None
                            continue
                        name = f"{mid}_{len(indices)}_{arm}"
                        data = None
                        if observation is not None:
                            peaks = np.column_stack((observation["ms2_mzs"], observation["ms2_normalized_intensities"]))
                            good = np.isfinite(peaks).all(axis=1) & (peaks[:, 0] > 0)
                            good &= (peaks[:, 0] <= precursor + 1) & (peaks[:, 1] > 0)
                            data = utils.process_spec_file({"parentmass": precursor}, [("ms2", peaks[good])], max_peaks=60)
                        assignments = utils.get_output_dict(name, data, formula, "ppm", 20., ion)
                        n = len((assignments["output_tbl"] or {}).get("formula", []))
                        (folder / f"{name}.json").write_text(json.dumps(assignments))
                        spec = Spectra(spectra_name=name, spectra_formula=formula, instrument=str(original["instrument_type"]))
                        pending.append((arm, spec))
                        fragments[arm] = n
                    detail.append(dict(molecule_id=mid, formula=formula, primary_ion=original["adduct"],
                                       wrong_gap_da=donor[0] if donor else None, original_precursor=precursor,
                                       fragments=fragments))
            featurizer = PeakFormula(subform_folder=str(folder), max_peaks=10, cls_type="ms1", inten_transform="float")
            for arm, spec in pending:
                vector = (fingerprint(encoder, featurizer, spec, "cpu").numpy()
                          if spec else np.full(4096, np.nan, dtype=np.float32))
                features[arm].append(vector)
    if not indices:
        raise ValueError("No source-isolated native formulas survived the frozen mass window")
    path = OUTPUT / POSTERIOR_ARRAY
    np.savez_compressed(path, molecule_ids=np.asarray([row[0] for row in indices]),
                        formulas=np.asarray([row[1] for row in indices]),
                        **{arm: np.stack(features[arm]) for arm in VIEW_NAMES})
    counts["hypotheses_with_real_fragments"] = sum(row["fragments"]["real"] > 0 for row in detail)
    counts["hypotheses_with_paired_real_and_wrong_fragments"] = sum(
        row["fragments"]["real"] > 0 and (row["fragments"]["wrong"] or 0) > 0 for row in detail)
    summary = dict(status="sealed", eligible_cases=len(formulas), computed_cases=len({row[0] for row in indices}),
                   hypotheses=len(indices), view_names=VIEW_NAMES, eligibility_sha256=eligibility_pin,
                   model_sha256=MIST_PIN, query_sha256=QUERY_PIN, proposal_seal_sha256=FORMULA_PIN,
                   posterior_sha256=file_pin(path), counts=counts, morgan_semantics=semantic_controls,
                   instruments_encoded_as_unknown=["timsTOF"], individual_truth_exported=False,
                   labels_mounted=False, competition_submission=False, observations=detail)
    (OUTPUT / POSTERIOR_SEAL).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "observations"}), flush=True)


def build_posterior(out, overlap_pin, version=1):
    if len(overlap_pin or "") != 64:
        raise ValueError("A confirmed overlap digest is required")
    constants = dict(INPUT="/kaggle/input", OUTPUT="/kaggle/working", ROWS=ROWS, SUPPORTED=SUPPORTED,
                     QUERY_SLUG=QUERY_SLUG, QUERY_PIN=QUERY_PIN, FORMULA_SLUG=FORMULA_SLUG, FORMULA_PIN=FORMULA_PIN,
                     FORMULA_ARMS=FORMULA_ARMS, VIEW_NAMES=VIEW_NAMES, POSTERIOR_SEAL=POSTERIOR_SEAL,
                     POSTERIOR_ARRAY=POSTERIOR_ARRAY, ASSET_SLUG=model.ASSET_SLUG, SOURCE=model.SOURCE,
                     SOURCE_PIN=model.SOURCE_PIN, MIST_PIN=mist.MIST_PIN, OVERLAP_SLUG=SLUG + "-overlap",
                     OVERLAP_PIN=overlap_pin, OVERLAP=OVERLAP, ELIGIBLE=ELIGIBLE, ROSTER_PIN=ROSTER_PIN)
    source = "\n\n".join((
        "import hashlib,importlib.util,json,sys,subprocess,tarfile,tempfile\n"
        "from collections import Counter,defaultdict\nfrom pathlib import Path",
        "\n".join(f"{k}=Path({v!r})" if k in ("INPUT", "OUTPUT") else f"{k}={v!r}" for k, v in constants.items()),
        *(getsource(fn) for fn in (model.mounted, model.file_pin, model.check, model.dependencies,
                                   mist.verify_morgan_semantics, mist.fingerprint, read_anonymous, posterior)),
        "posterior()\n",
    ))
    mounts = (f"{OWNER}/{model.ASSET_SLUG}/1", f"{OWNER}/{SLUG}-overlap/1", f"{OWNER}/{QUERY_SLUG}/2",
              f"{OWNER}/{FORMULA_SLUG}/2")
    return package(out, "posteriors", source, mounts, True, version=version)


def package(out, stage, source, mounts, internet, datasets=("metric/rdkit-2026-3-3-wheel/1",), image=None, version=1,
            workflow=SLUG):
    slug = f"{workflow}-{stage}"
    compile(source, slug, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(source)
    metadata = dict(id=f"{OWNER}/{slug}", title=slug, language="python", kernel_type="script", code_file="run.py",
                    is_private=True, enable_gpu=False, enable_internet=internet,
                    dataset_sources=list(datasets), competition_sources=[], kernel_sources=list(mounts))
    if image:
        metadata["docker_image"] = image
    raw = json.dumps(metadata, indent=2) + "\n"
    (out / "kernel-metadata.json").write_text(raw)
    return dict(ref=f"{OWNER}/{slug}/{version}", runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), mounts=mounts, private=True,
                internet=internet, competition_submission=False, device="CPU")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--overlap-pin")
    cli.add_argument("--version", type=int, default=1)
    args = cli.parse_args()
    receipt = build_posterior(args.out, args.overlap_pin, args.version) if args.overlap_pin else build_overlap(args.out)
    print(json.dumps(receipt, allow_nan=False))
