"""Census the published V2 fit domain for adducts measured in E18057."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from los_e18057_fpnet_cache import BLIND, QUERY_MANIFEST, QUERY_PIN
from real_trace_build import functions
from timstof_np_e180121 import FOLDS, NP_PANEL, TRAIN_SHA
from timstof_np_v2_e180121 import ASSET, ASSET_PINS


HERE = Path(__file__).resolve().parent
OWNER = "jiyujia"
SLUG = "enveda-075-timstof-v2-e18057-adduct-fit-support"
CENSUS_OWNERS = ("qingyu1232", "zhuating")
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
SUPPORT = "timstof_v2_e18057_adduct_support.json"
FOLD_SHA = "7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8"
PRIMARY_ADDUCT = "[M+NH4]+"
ION_SCREEN = ("[M-H2O+H]+", "[M+K]+", "[M-H2O-H]-", PRIMARY_ADDUCT, "[M+Na]+", "[M-2H2O+H]+")
PAIR_DA, FIT_SAMPLE_LIMIT = 10.0, 96
FIELDS = ("molecule_id", "spectrum_id", "adduct", "instrument_type", "ionization_mode", "precursor_mz",
          "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities")


def author_features():
    import importlib.util

    path = mounted(ASSET.split("/")[1], "features.py")
    if digest(path) != ASSET_PINS["features.py"]:
        raise ValueError("The published V2 inference features changed")
    module_spec = importlib.util.spec_from_file_location("timstof_v2_features", path)
    features = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(features)
    return features


def spectral_quality(mzs, intensities):
    import numpy as np

    mz, it = np.asarray(mzs, dtype=np.float32), np.asarray(intensities, dtype=np.float32)
    return mz.ndim == 1 and mz.shape == it.shape and np.count_nonzero(
        np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)) >= 3


def energy(row):
    values = tuple(float(v) for v in (row["collision_energy_ev"] or ()) if v is not None)
    if values and all(isfinite(v) and v > 0 for v in values):
        return values
    return ()


def native_scans(features):
    import pyarrow.parquet as pq
    import numpy as np

    path = mounted(BLIND.split("/")[1], "blind_manifest.json")
    manifest = checked(path, QUERY_MANIFEST)
    query = path.with_name("test.parquet")
    if (manifest["status"], manifest["molecules"], manifest["spectra"],
            manifest["files"]["test.parquet"], digest(query)) != ("frozen", 57, 201, QUERY_PIN, QUERY_PIN):
        raise ValueError("The anonymous E18057 acquisition changed")
    scans = pq.read_table(query, columns=list(FIELDS)).to_pylist()
    views = defaultdict(list)
    for r in scans:
        adduct = r["adduct"]
        mode = "positive" if adduct.endswith("+") else "negative"
        if (adduct not in ION_SCREEN or r["instrument_type"] != "timsTOF" or r["ionization_mode"] != mode
                or not isfinite(r["precursor_mz"]) or r["precursor_mz"] <= 0
                or not spectral_quality(r["ms2_mzs"], r["ms2_normalized_intensities"])):
            raise ValueError("A query no longer satisfies the recorded measured-acquisition contract")
        mz = np.asarray(r["ms2_mzs"], dtype="<f8")
        it = np.asarray(r["ms2_normalized_intensities"], dtype="<f8")
        r["peak_digest"] = sha256(mz.tobytes() + it.tobytes()).hexdigest()
        feat = features.spectrum_features(mz, it, np.float32(r["precursor_mz"]), adduct, mode,
                                             r["collision_energy_ev"], 96, 1.)
        if feat is None or feat[-1] != features.ADID_V2.get(adduct, 16):
            raise ValueError("A query failed the author feature or exact adduct token convention")
        views[r["molecule_id"]].append(r)
    if len(scans) != 201 or len({r["spectrum_id"] for r in scans}) != 201 or len(views) != 57:
        raise ValueError("Query or measured scan IDs changed")
    dominant = {q: min(Counter(r["adduct"] for r in rows).items(), key=lambda pair: (-pair[1], pair[0]))[0]
                for q, rows in views.items()}
    return scans, views, dominant


def wrong_pairs(scans):
    groups = defaultdict(list)
    for row in scans:
        collision = energy(row)
        if collision:
            groups[row["adduct"], collision].append(row)
    pairs = {}
    for members in groups.values():
        for row in members:
            center = row["precursor_mz"]
            options = [(abs(r["precursor_mz"] - center), r["spectrum_id"], r) for r in members
                       if r["molecule_id"] != row["molecule_id"] and r["peak_digest"] != row["peak_digest"]
                       and abs(r["precursor_mz"] - center) <= PAIR_DA]
            if options:
                pairs[row["spectrum_id"]] = min(options, key=lambda item: item[:2])[-1]
    return pairs


def support_audit(out):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from rdkit import rdBase

    if (rdBase.rdkitVersion != "2026.03.3" or any(inputs.rglob("labels.parquet"))
            or any(inputs.rglob("blind_manifest.json"))):
        raise ValueError("The training-only census requires the author metric wheel and no held acquisition assets")
    features = author_features()
    panel = mounted(NP_PANEL.split("/")[1], "panel.parquet")
    folds = panel.with_name(FOLDS.split("/")[1]) / "structures.parquet"
    if digest(folds) != FOLD_SHA or json.loads(folds.with_name("SUMMARY.json").read_text())["train_sha256"] != TRAIN_SHA:
        raise ValueError("The author's fold table changed")
    panel_keys = set(pq.read_table(panel, columns=["molecule"])["molecule"].to_pylist())
    fit = {}
    seen = set()
    for row in pq.read_table(folds, columns=["inchikey14", "smiles", "fold_identity"]).to_pylist():
        key = row["inchikey14"]
        if key not in seen and key not in panel_keys and row["fold_identity"] != 0:
            fit[key] = row["smiles"]
        seen.add(key)
    if (len(fit), len(panel_keys)) != (220455, 250):
        raise ValueError("The pre-cache fit cohort did not reproduce")
    train = mounted(COMP, "train.parquet")
    if digest(train) != TRAIN_SHA:
        raise ValueError("Author train bytes changed")
    selected = pa.array(ION_SCREEN)
    spectra = defaultdict(Counter)
    parquet = pq.ParquetFile(train)
    fields = ["inchikey14", "adduct", "instrument_type", "ingest_lib", "ms2_mzs", "ms2_normalized_intensities"]
    for batch in parquet.iter_batches(columns=fields, batch_size=32768):
        subset = batch.filter(pc.is_in(batch.column("adduct"), value_set=selected))
        for row in subset.to_pylist():
            key = row["inchikey14"]
            if key not in fit or not spectral_quality(row["ms2_mzs"], row["ms2_normalized_intensities"]):
                continue
            spectrum = row["adduct"]
            spectra[spectrum, "all_instruments"][key] += 1
            if "timstof" in str(row["instrument_type"]).lower():
                spectra[spectrum, "timstof"][key] += 1
                if row["ingest_lib"] == "enveda-180":
                    spectra[spectrum, "enveda_180_timstof"][key] += 1

    def sample(key_counts):
        selected = sorted(key_counts, key=lambda s: sha256(("v2-native-exposure/" + s).encode()).digest())[:FIT_SAMPLE_LIMIT]
        _, ok = features.multifp_batch([fit[key] for key in selected])
        return dict(eligible_prefingerprint_scans=sum(key_counts.values()),
                    eligible_prefingerprint_structures=len(key_counts), sampled_unique_structures=len(selected),
                    confirmed_unique_structures=int(ok.sum()),
                    confirmed_scans_lower_bound=sum(key_counts[key] for key, valid in zip(selected, ok, strict=True) if valid))

    outcomes = {}
    for ion in ION_SCREEN:
        outcomes[ion] = dict(embedding_id=features.ADID_V2.get(ion, 16), is_literal_author_token=ion in features.ADID_V2,
                             train={name: sample(spectra[ion, name]) for name in
                                    ("all_instruments", "timstof", "enveda_180_timstof")})
    result = dict(status="qualified", scope="training_only", competition_submission=False,
                  held_label_mounted=False, held_acquisitions_checked=False,
                  author_ref=ASSET, features_sha256=ASSET_PINS["features.py"], author_actual_fit_structures=220159,
                  train_sha256=TRAIN_SHA, fold_sha256=FOLD_SHA, panel_sha256=digest(panel),
                  prefingerprint_fit_roster=len(fit), panel_excluded=len(panel_keys),
                  confirmation_method="Author-valid peaks and published multi-fingerprint checked on up to 96 deterministic fit keys per cell. Counts are eligible inventory, not sampled training exposure frequencies.",
                  ion_support=outcomes)
    emit(out / SUPPORT, result)
    print(json.dumps(result, sort_keys=True), flush=True)


def build(out, owner):
    if owner not in CENSUS_OWNERS:
        raise ValueError("Supply an authorized census owner")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    helpers = functions(HERE.parent / "formula_fiddle/catalog_prior.py", ("mounted", "digest", "emit"))
    names = ("ASSET", "ASSET_PINS", "FOLDS", "NP_PANEL", "TRAIN_SHA", "COMP", "SUPPORT", "FOLD_SHA", "ION_SCREEN",
             "FIT_SAMPLE_LIMIT")
    header = ("import json,subprocess,sys\nfrom hashlib import sha256\n"
              "from pathlib import Path\nfrom collections import Counter,defaultdict\n"
              "inputs=Path('/kaggle/input'); out=Path('/kaggle/working')")
    runtime = "\n\n".join((header, common["METRIC_BOOTSTRAP"], "\n".join(f"{k}={globals()[k]!r}" for k in names),
                             helpers, *(getsource(fn) for fn in
                                        (author_features, spectral_quality, support_audit)),
                             "support_audit(out)")) + "\n"
    compile(runtime, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(runtime)
    metadata = dict(id=f"{owner}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[COMP],
                    dataset_sources=[common["WHEEL"] + "/1", NP_PANEL], kernel_sources=[ASSET],
                    docker_image=common["IMAGE"])
    raw = json.dumps(metadata, indent=2) + "\n"
    (out / "kernel-metadata.json").write_text(raw)
    return dict(ref=f"{metadata['id']}/1", outputs=[SUPPORT], runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), inputs={key: metadata[key] for key in
                ("competition_sources", "dataset_sources", "kernel_sources")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owner", choices=CENSUS_OWNERS, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
