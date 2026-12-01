"""使用发布的 4M-aug 权重对原生加合物做固定候选盲排。"""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import diffms_fp2mol_pilot as bridge
import diffms_mb110_conditional as model
import e18057_mist_noaug_rank as rank
import e18057_mist_noaug_transfer as native


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e18057-mist-aug"
MODEL_REF = "jiyujia/enveda-075-mist-msg-paired-assets/3"
WEIGHT_PIN = "9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177"
AUTHOR_PIN = "ef9c7c46d3a782d53dc66809867c28c55ffbd7dbcc46b82e9ecf5c7c117e24b4"
CATALOG_REF = "jiyujia/enveda-075-mist-aug-catalog-overlap/2"
CATALOG_PIN = "6f9e07acde10a1b37ddc2e605ab1c0f69a613f0f244389bfa774c81c6bf4e740"
ORIGINAL_OVERLAP_PIN = "9c31ded69f07026ee09bebe2c8607d4fdad6ceb0f845559f52b4b65cbd6a8bd2"
POSTERIOR_FILES = ("e18057_mist_aug_posteriors.json", "e18057_mist_aug_posteriors.npz")
RANK_FILES = ("e18057_mist_aug_candidate_orders.json", "e18057_mist_aug_candidate_seal.json",
              "e18057_mist_aug_grade.json")
SMOKE_IONS = ("[M-H2O+H]+", "[M-2H2O+H]+", "[M+NH4]+")


def catalog_eligibility(formulas):
    catalog = check(mounted(CATALOG_REF.split("/")[1], "mist_aug_4m_overlap.json"), AUG_OVERLAP_PIN)
    result = json.loads(catalog.read_bytes())
    eligibility_pin = result["eligible_sha256"]
    panel = result["panels"]["e18057"]
    if (result["status"] != "scored" or result["catalog_sha256"] != CATALOG_PIN
            or result["weight_sha256"] != WEIGHT_PIN or not result["strict_eligibility_exported"]
            or result["held_labels_exported"] or panel["real_train_val_isolated"] != len(formulas)):
        raise ValueError("Expected the released checkpoint and both training exclusion audits")
    eligible = json.loads(check(catalog.with_name("mist_aug_4m_eligible.json"), eligibility_pin).read_bytes())["e18057"]
    if (not eligible or len(eligible) != len(set(eligible)) or len(eligible) != panel["no_catalog_match"]
            or not set(eligible) <= formulas.keys()):
        raise ValueError("No uniquely bound E18057 cases pass both exclusion audits")
    return sorted(eligible), eligibility_pin


def pick_native_scan(scans):
    ions = Counter(row["adduct"] for row in scans)

    def by_native(row):
        energy = row["collision_energy_ev"] or ()
        return (-ions[row["adduct"]], not bool(energy), abs(float(energy[0]) - 40) if energy else 0,
                -len(row["ms2_mzs"]), row["spectrum_id"])

    return min(scans, key=by_native)


def encode_spectrum(assignment, instrument, utils, encoder):
    import numpy as np
    import torch

    table = assignment["output_tbl"] or {"ms2_inten": [], "formula": [], "ions": []}
    slots = np.argsort(table["ms2_inten"])[::-1][:10]
    formulas = [table["formula"][i] for i in slots] + [assignment["cand_form"]]
    ions = [table["ions"][i] for i in slots] + [assignment["cand_ion"]]
    intensities = [table["ms2_inten"][i] for i in slots] + [1.0]
    pack = dict(form_vec=torch.as_tensor(np.stack([utils.formula_to_dense(f) for f in formulas]),
                                         dtype=torch.float32).unsqueeze(0),
                ion_vec=torch.tensor([[utils.get_ion_idx(ion) for ion in ions]]),
                intens=torch.tensor([intensities], dtype=torch.float32),
                types=torch.tensor([[0] * len(slots) + [3]]),
                num_peaks=torch.tensor([len(formulas)]),
                instruments=torch.tensor([utils.get_instr_idx(str(instrument))]))
    fp, _ = encoder(pack)
    if tuple(fp.shape) != (1, 4096) or not (torch.isfinite(fp).all() and (fp >= 0).all() and (fp <= 1).all()):
        raise ValueError("The original EMA model did not return valid 4096 bit probabilities")
    return fp[0].float().cpu().numpy(), len(slots)


def native_posterior():
    import numpy as np
    import torch
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(4)
    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Expected the original metric identity normalizer")
    scans, formulas, original_scope = read_anonymous()
    original = {mid: pick_native_scan(scans[mid]) for mid in formulas}
    if AUG_OVERLAP_PIN:
        eligible, eligibility_pin = catalog_eligibility(formulas)
    else:
        eligible = [mid for ion in SMOKE_IONS
                    for mid in [mid for mid in sorted(original) if original[mid]["adduct"] == ion][:3]]
        eligibility_pin = None
    indices, vectors, observations = [], defaultdict(list), []
    counts = defaultdict(Counter)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        source = check(mounted(ASSET_SLUG, f"DiffMS-{SOURCE}.tar.gz"), SOURCE_PIN)
        with tarfile.open(source) as archive:
            archive.extractall(scratch, filter="data")
        sys.path.insert(0, str(scratch / f"DiffMS-{SOURCE}"))
        from src.mist import utils

        model_slug = MODEL_REF.split("/")[1]
        with zipfile.ZipFile(check(mounted(model_slug, "mist_author_source.zip"), AUTHOR_PIN)) as archive:
            archive.extractall(scratch)
        author, = (p for p in scratch.iterdir() if (p / "src/mist/models/scaled_mist.py").is_file())
        sys.path.insert(0, str(author / "src"))
        from mist.models.scaled_mist import ScaledMIST

        checkpoint = torch.load(check(mounted(model_slug, "mist_msg_aug.ckpt"), WEIGHT_PIN),
                                map_location="cpu", weights_only=False)
        encoder = ScaledMIST(**checkpoint["config"]["model"])
        encoder.load_state_dict(checkpoint["ema_model"], strict=True)
        encoder.eval().requires_grad_(False)
        del checkpoint
        if any(utils.ion_remap.get(ion) not in utils.ION_LST for ion in SUPPORTED):
            raise ValueError("The original five native ion mappings differ")
        with torch.inference_mode():
            for mid in eligible:
                obs = original[mid]
                adduct, precursor, instrument = obs["adduct"], float(obs["precursor_mz"]), obs["instrument_type"]
                ion = utils.ion_remap[adduct]
                tally = counts[adduct]
                tally["queries"] += 1
                donors = [(abs(row["precursor_mz"] - precursor), other, row["spectrum_id"], row)
                          for other in eligible if other != mid for row in scans[other]
                          if row["adduct"] == adduct and row["instrument_type"] == instrument
                          and row["collision_energy_ev"] and row["collision_energy_ev"] == obs["collision_energy_ev"]
                          and row["ms2_mzs"] != obs["ms2_mzs"]
                          and abs(row["precursor_mz"] - precursor) <= precursor * 1.e-5]
                wrong = min(donors, key=lambda row: row[:3]) if donors else None
                tally["strict_wrong_queries"] += wrong is not None
                for formula in formulas[mid]:
                    if (not utils.has_valid_els(formula)
                            or abs(utils.formula_mass(formula) + utils.ion_to_mass[ion] - precursor) > precursor * 1.e-5):
                        tally["formula_outside_native_window"] += 1
                        continue
                    probabilities, fragments = {}, {}
                    for arm, scan in (("real", obs), ("wrong", wrong[-1] if wrong else None), ("parent_only", None)):
                        if arm == "wrong" and scan is None:
                            probabilities[arm], fragments[arm] = np.full(4096, np.nan, np.float32), None
                            continue
                        data = None
                        if scan is not None:
                            peaks = np.column_stack((scan["ms2_mzs"], scan["ms2_normalized_intensities"]))
                            valid = np.isfinite(peaks).all(axis=1) & (peaks[:, 0] > 0) & (peaks[:, 0] <= precursor + 1)
                            data = utils.process_spec_file({"parentmass": precursor},
                                                           [("ms2", peaks[valid & (peaks[:, 1] > 0)])], max_peaks=60)
                        assignment = utils.get_output_dict(f"{mid}_{arm}", data, formula, "ppm", 20., ion)
                        probabilities[arm], fragments[arm] = encode_spectrum(assignment, instrument, utils, encoder)
                    if fragments["parent_only"] != 0:
                        raise ValueError("Matched instrument/formula/ion control contains fragments")
                    delta = float(np.max(np.abs(probabilities["real"] - probabilities["parent_only"])))
                    top_real = set(np.argsort(-probabilities["real"], kind="stable")[:32])
                    top_parent = set(np.argsort(-probabilities["parent_only"], kind="stable")[:32])
                    tally["hypotheses"] += 1
                    tally["with_matched_real_fragments"] += fragments["real"] > 0
                    tally["changed_posterior_gt_1e4"] += delta > 1.e-4
                    tally["changed_top32"] += top_real != top_parent
                    tally["with_real_and_strict_wrong_fragments"] += fragments["real"] > 0 and bool(fragments["wrong"])
                    indices.append((mid, formula))
                    for arm, value in probabilities.items():
                        vectors[arm].append(value)
                    observations.append(dict(molecule_id=mid, formula=formula, primary_ion=adduct,
                                             wrong_gap_da=wrong[0] if wrong else None, original_precursor=precursor,
                                             fragments=fragments, real_minus_cls_max_abs=delta,
                                             real_minus_cls_top32_changes=len(top_real - top_parent)))
    summary = dict(status="sealed" if AUG_OVERLAP_PIN else "technical_smoke", labels_mounted=False,
                   competition_submission=False, scope="real_and_synthetic_isolated" if AUG_OVERLAP_PIN else "anonymous_compatibility",
                   model_sha256=WEIGHT_PIN, author_source_sha256=AUTHOR_PIN, query_sha256=QUERY_PIN,
                   proposal_seal_sha256=FORMULA_PIN, eligibility_sha256=eligibility_pin,
                   real_only_eligibility_sha256=original_scope, overlap_sha256=AUG_OVERLAP_PIN,
                   eligible_cases=len(eligible), computed_cases=len({mid for mid, _ in indices}), hypotheses=len(indices),
                   by_native_adduct=counts, max_real_minus_cls=max((row["real_minus_cls_max_abs"] for row in observations), default=0.0))
    if AUG_OVERLAP_PIN:
        if not indices:
            raise ValueError("The strictly isolated cases contain no formula within the frozen native mass window")
        path = OUTPUT / POSTERIOR_ARRAY
        np.savez_compressed(path, molecule_ids=np.asarray([mid for mid, _ in indices]),
                            formulas=np.asarray([formula for _, formula in indices]),
                            **{arm: np.stack(items) for arm, items in vectors.items()})
        summary.update(posterior_sha256=file_pin(path), strict_eligible_ids=eligible, observations=observations,
                       morgan_semantics=verify_morgan_semantics())
    (OUTPUT / POSTERIOR_SEAL).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("observations", "strict_eligible_ids")}), flush=True)


def build(stage, out, overlap_pin=None, eligibility_pin=None, posterior_pin=None, ranking_pin=None):
    if stage in ("rank", "grade"):
        if not all(len(pin or "") == 64 for pin in (overlap_pin, eligibility_pin, posterior_pin)):
            raise ValueError("Verified strict qualification and posterior digests are required")
        if stage == "grade" and len(ranking_pin or "") != 64:
            raise ValueError("A verified detached candidate seal is required")
        return rank.build(out, posterior_pin, ranking_pin, workflow=SLUG, posterior_ref=f"{native.OWNER}/{SLUG}-posteriors/1",
                          rank_ref=f"{native.OWNER}/{SLUG}-rank/1", posterior_files=POSTERIOR_FILES,
                          ranking_files=RANK_FILES, source_pins=dict(model=WEIGHT_PIN, overlap=overlap_pin,
                                                                   eligibility=eligibility_pin))
    if stage == "posteriors" and len(overlap_pin or "") != 64:
        raise ValueError("A verified catalog overlap report digest is required")
    shared = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("SUPPORTED", "ROWS", "QUERY_SLUG", "QUERY_PIN", "FORMULA_SLUG", "FORMULA_PIN", "FORMULA_ARMS",
             "ROSTER_PIN", "OVERLAP", "ELIGIBLE")
    constants = {key: getattr(native, key) for key in names}
    constants.update(ASSET_SLUG=bridge.ASSET_SLUG, SOURCE=bridge.SOURCE, SOURCE_PIN=bridge.SOURCE_PIN,
                     OVERLAP_SLUG=native.SLUG + "-overlap", OVERLAP_PIN=ORIGINAL_OVERLAP_PIN, MODEL_REF=MODEL_REF,
                     WEIGHT_PIN=WEIGHT_PIN, AUTHOR_PIN=AUTHOR_PIN, CATALOG_REF=CATALOG_REF, CATALOG_PIN=CATALOG_PIN,
                     AUG_OVERLAP_PIN=overlap_pin if stage == "posteriors" else None, SMOKE_IONS=SMOKE_IONS,
                     POSTERIOR_SEAL=POSTERIOR_FILES[0] if stage == "posteriors" else "e18057_mist_aug_native_smoke.json",
                     POSTERIOR_ARRAY=POSTERIOR_FILES[1])
    source = "\n\n".join((
        "import hashlib,json,subprocess,sys,tarfile,tempfile,zipfile\nfrom collections import Counter,defaultdict\n"
        "from pathlib import Path\nINPUT=inputs=Path('/kaggle/input')\nOUTPUT=Path('/kaggle/working')",
        shared["METRIC_BOOTSTRAP"], "\n".join(f"{key}={value!r}" for key, value in constants.items()),
        *(getsource(fn) for fn in (bridge.mounted, bridge.file_pin, bridge.check, native.read_anonymous,
                                   model.verify_morgan_semantics, catalog_eligibility, pick_native_scan,
                                   encode_spectrum, native_posterior)),
        "native_posterior()\n",
    ))
    mounts = (f"{native.OWNER}/{bridge.ASSET_SLUG}/1", f"{native.OWNER}/{native.SLUG}-overlap/1",
              f"{native.OWNER}/{native.QUERY_SLUG}/2", f"{native.OWNER}/{native.FORMULA_SLUG}/2", MODEL_REF)
    if stage == "posteriors":
        mounts += (CATALOG_REF,)
    return native.package(out, stage, source, mounts, False, datasets=(shared["WHEEL"],), image=shared["IMAGE"],
                          workflow=SLUG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "posteriors", "rank", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overlap-pin")
    parser.add_argument("--eligibility-pin")
    parser.add_argument("--posterior-pin")
    parser.add_argument("--ranking-pin")
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
