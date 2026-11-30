"""Blinded replicate FIDDLE confidence audit on the frozen E18057 formula roster."""

import argparse
from pathlib import Path
from runpy import run_path
import json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OWNER = "jiyujia"
SLUG = "enveda-075-e18057-catalog-fiddle-confidence"
BASE = "enveda-075-e18057-catalog-formula"
MODES = ("observed", "shifted")
SHIFT_DA = .137
STAGE_PIN = "95aa42bbfa7537579ea46365848c6601390f5ea37b5f9b5ee4e68efa72aad32a"


def shifted(scan):
    masses = scan["mz_array"]
    precursor = scan["precursor_mz"]
    changed = masses.copy()
    for i, source in enumerate(sorted(range(len(masses)), key=masses.__getitem__)):
        step = SHIFT_DA if i % 2 == 0 else -SHIFT_DA
        original = masses[source]
        candidate = original + step
        if candidate <= 0 or (candidate < precursor) != (original < precursor):
            candidate = original - step
        if candidate > 0 and (candidate < precursor) == (original < precursor):
            changed[source] = candidate
    ordered = sorted(zip(changed, scan["intensity_array"], strict=True))
    return dict(scan, mz_array=[m for m, _ in ordered], intensity_array=[v for _, v in ordered])


def evaluate_mode(predictor, scratch, source, candidates, aliases, mode):
    from blind_pilot import write_mgf

    scans = [shifted(scan) for scan in source] if mode == "shifted" else source
    path = scratch / f"{mode}.mgf"
    write_mgf(path, scans)
    validation = predictor.validate_mgf(path).to_dict(orient="records")
    if [row["id"] for row in validation] != [s["id"] for s in scans]:
        raise ValueError("FIDDLE validation altered anonymous scan order")
    valid = [scan for row, scan in zip(validation, scans, strict=True) if row["status"] in {"ok", "warning"}]
    predicted = predictor.predict_batch(valid, top_k=5) if valid else []
    if [row["id"] for row in predicted] != [scan["id"] for scan in valid]:
        raise ValueError("FIDDLE prediction altered anonymous scan order")
    audits = {row["id"]: {"validation": row["status"], "reason": str(row["reason"])} for row in validation}
    native = defaultdict(list)
    for row, scan in zip(predicted, valid, strict=True):
        alias = row["id"]
        meta = row["metadata"]
        if (meta["instrument_type"], meta["adduct"]) != ("timstof", scan["adduct"]):
            raise ValueError("FIDDLE changed observed instrument or adduct")
        distinct = {}
        values = []
        for item in row["candidates"]:
            formula = hill(item["formula"])
            score = float(item["metadata"]["raw_rescore"])
            if not formula or not math.isfinite(score):
                raise ValueError("Malformed FIDDLE formula candidate or raw score")
            distinct.setdefault(formula, score)
            values.append(score)
        if len(values) > 5 or values != sorted(values, reverse=True):
            raise ValueError("FIDDLE output order is inconsistent with raw scores")
        top = list(distinct.items())
        audit = audits[alias]
        audit["formula_count"] = len(top)
        audit["top_formula"] = top[0][0] if top else None
        audit["margin"] = top[0][1] - top[1][1] if len(top) > 1 else None
        if audit["margin"] is not None and audit["margin"] > 0:
            nominal = aliases[alias]
            native[nominal["molecule_id"]].append(
                (audit["top_formula"], nominal["adduct"], tuple(nominal["energy_ev"]), nominal["peak_sha256"]))
    cases = {}
    for q, formula in candidates.items():
        mass = formula["ranking"]["mass"]
        catalog = formula["ranking"]["catalog"]
        if len(mass) != len(set(mass)) or set(mass) != set(catalog):
            raise ValueError("Formula candidate roster changed")
        signals = native[q]
        distinct_winners = {signal[0] for signal in signals}
        leader = next(iter(distinct_winners)) if len(distinct_winners) == 1 else None
        corroborated = any(a[3] != b[3] and (a[1] != b[1] or a[2] != b[2])
                           for a, b in itertools.combinations(signals, 2))
        cross_adduct = any(a[3] != b[3] and a[1] != b[1] for a, b in itertools.combinations(signals, 2))
        confidence = "cross_adduct" if corroborated and cross_adduct else "cross_energy" if corroborated else None
        supported = leader if confidence and leader in mass else None
        cases[q] = dict(catalog=catalog[0] if catalog else None, spectral=supported,
                        spectral_or_catalog=supported or (catalog[0] if catalog else None),
                        agreement=bool(supported and catalog and supported == catalog[0]),
                        support_class=confidence if supported else None, informative_scans=len(signals),
                        unique_winner=leader, in_formula_roster=bool(leader in mass), mass_roster=mass)
    return cases, audits


def predict(out, base_pin):
    import torch
    from blind_pilot import prepare, SOURCES, STAGE
    from stage import COMMIT, RECEIPT, TAG, load_bundle, make_predictor

    torch.set_num_threads(2)
    base = mounted(BASE, "e180_catalog_formula_seal.json")
    sealed = checked(base, base_pin)
    candidates = checked(base.with_name("e180_catalog_formula_predictions.json"), sealed["predictions_sha256"])
    if sealed["status"] != "sealed" or sealed["query_manifest_sha256"] != QUERY_PIN or len(candidates) != 57:
        raise ValueError("Unexpected E18057 formula roster seal")
    SOURCES["e18057"] = (QUERY_SOURCE, "test.parquet", SPECTRUM_PIN, 57, 201)
    source = mounted(QUERY_SOURCE.split("/")[1], "blind_manifest.json")
    blind = checked(source, QUERY_PIN)
    if blind["files"]["test.parquet"] != SPECTRUM_PIN:
        raise ValueError("Unexpected acquisition seal")
    aliases, scans, _ = prepare(Path("/kaggle/input"), ("e18057",))
    if set(candidates) != {r["molecule_id"] for r in aliases.values()} or len(aliases) != 201:
        raise ValueError("Anonymous spectral and formula identifiers differ")
    for scan in scans:
        pairs = sorted(zip(scan["mz_array"], scan["intensity_array"], strict=True))
        aliases[scan["id"]]["peak_sha256"] = sha256(json.dumps(pairs).encode()).hexdigest()
    stage = mounted(STAGE.split("/")[1], RECEIPT)
    pin = checked(stage, STAGE_PIN)
    if any(pin.get(key) != value for key, value in dict(status="sealed", release_tag=TAG, upstream_commit=COMMIT,
                                                      instrument="timstof", device="cpu").items()):
        raise ValueError("Expected the author v2.4.0 timsTOF CPU bundle")
    result = {}
    with tempfile.TemporaryDirectory(prefix="fiddle-e18057-native-") as temp:
        scratch = Path(temp)
        _, config, checkpoints = load_bundle(stage.parent, scratch)
        predictor = make_predictor(config, checkpoints)
        for mode in MODES:
            print(f"Evaluating {len(scans)} {mode} timsTOF spectra", flush=True)
            cases, audits = evaluate_mode(predictor, scratch, scans, candidates, aliases, mode)
            result[mode] = dict(cases=cases, audits=audits)
    data_sha = emit(out / "e180_fiddle_confidence_predictions.json", dict(modes=result, scans=aliases))
    emit(out / "e180_fiddle_confidence_seal.json", dict(status="sealed", cases=57, scans=201, data_sha256=data_sha,
         query_manifest_sha256=QUERY_PIN, formula_seal_sha256=base_pin, author_stage_sha256=STAGE_PIN,
         shift_da=SHIFT_DA, rule="Unique positive-margin native winner shared by all informative scans, backed by two distinct peak lists with different adduct or collision energy. Winner must appear in the shared frozen mass formula roster."))


def grade(out, prediction_pin, base_pin):
    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    path = mounted(SLUG, "e180_fiddle_confidence_seal.json")
    seal = checked(path, prediction_pin)
    result = checked(path.with_name("e180_fiddle_confidence_predictions.json"), seal["data_sha256"])
    labels = mounted(LABEL_SOURCE.split("/")[1], "labels.parquet")
    if (digest(labels) != LABEL_PIN or seal["status"] != "sealed" or seal["query_manifest_sha256"] != QUERY_PIN
        or seal["formula_seal_sha256"] != base_pin or seal["author_stage_sha256"] != STAGE_PIN or seal["cases"] != 57):
        raise ValueError("Scoring sources differ from the frozen E18057 experiment")
    rows = pq.read_table(labels, columns=["molecule_id", "primary_adduct", "truth_smiles", "truth_key"]).to_pylist()
    if len(rows) != 57 or any(set(result["modes"][arm]["cases"]) != {r["molecule_id"] for r in rows} for arm in MODES):
        raise ValueError("Expected all 57 scored E18057 identities in both arms")
    identity = identity_function()
    scored = []
    for row in rows:
        q = row["molecule_id"]
        m = Chem.MolFromSmiles(row["truth_smiles"])
        if m is None or (key := identity(row["truth_smiles"])) is None or key[0] != row["truth_key"]:
            raise ValueError("Incorrect label identity")
        truth = hill(CalcMolFormula(m))
        case = dict(molecule_id=q, adduct=row["primary_adduct"], truth=truth)
        for mode in MODES:
            info = result["modes"][mode]["cases"][q]
            case.update({f"{mode}_{k}": v for k, v in info.items() if k != "mass_roster"})
            case[f"{mode}_truth_mass_eligible"] = truth in info["mass_roster"]
        scored.append(case)

    def metric(cases, mode):
        actions = [r for r in cases if r[f"{mode}_spectral_or_catalog"] != r[f"{mode}_catalog"]]
        gains = sum(r[f"{mode}_spectral"] == r["truth"] for r in actions)
        losses = sum(r[f"{mode}_catalog"] == r["truth"] for r in actions)
        return dict(cases=len(cases), formula_covered=sum(r[f"{mode}_truth_mass_eligible"] for r in cases),
                    catalog_top1=sum(r[f"{mode}_catalog"] == r["truth"] for r in cases),
                    spectral_top1=sum(r[f"{mode}_spectral"] == r["truth"] for r in cases),
                    combined_top1=sum(r[f"{mode}_spectral_or_catalog"] == r["truth"] for r in cases),
                    agreements=sum(r[f"{mode}_agreement"] for r in cases), disagreements=len(actions), gains=gains,
                    losses=losses, override_precision=gains / len(actions) if actions else None,
                    support=dict(Counter(r[f"{mode}_support_class"] or "none" for r in cases)))

    validation = {}
    for mode in MODES:
        by_adduct = defaultdict(Counter)
        arm = result["modes"][mode]
        for alias, scan in result["scans"].items():
            audit = arm["audits"].get(alias)
            status = scan["status"] if audit is None else audit["validation"]
            by_adduct[scan["adduct"]][status] += 1
            if audit and status != "ok":
                by_adduct[scan["adduct"]][f"{status}: {audit['reason']}"] += 1
        validation[mode] = {adduct: dict(counts) for adduct, counts in by_adduct.items()}
    groups = {adduct: [r for r in scored if r["adduct"] == adduct] for adduct in {r["adduct"] for r in scored}}
    groups["all"] = scored
    emit(out / "e180_fiddle_confidence_result.json", dict(status="scored", cases=57, seal_sha256=prediction_pin,
         labels_sha256=LABEL_PIN, validation=validation,
         metrics={mode: {name: metric(group, mode) for name, group in sorted(groups.items())} for mode in MODES},
         support_metrics={mode: {name: metric([r for r in scored if (r[f"{mode}_support_class"] or "none") == name], mode)
                                 for name in ("cross_adduct", "cross_energy", "none")} for mode in MODES},
         rows=scored))


def build(stage, out, base_pin, base_version, seal, version):
    import sys

    from blind_pilot import STAGE

    sys.path.insert(0, str(HERE.parent / "source_rank_fusion"))
    from real_trace_build import functions

    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    freeze = json.loads((ROOT / "data/references/075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
    if len(base_pin) != 64 or (stage == "grade" and (not seal or len(seal) != 64)):
        raise ValueError("Use verified prediction seals")
    constants = dict(SLUG=SLUG, BASE=BASE, MODES=MODES, SHIFT_DA=SHIFT_DA, STAGE_PIN=STAGE_PIN,
                     QUERY_SOURCE=freeze["frozen_queries"], QUERY_PIN=freeze["blind_manifest_sha256"],
                     SPECTRUM_PIN=freeze["source_files"]["test.parquet"], LABEL_SOURCE=freeze["selection"],
                     LABEL_PIN=freeze["labels_sha256"])
    if stage == "predict":
        slug = SLUG
        deps = [freeze["frozen_queries"], STAGE, f"{OWNER}/{BASE}/{base_version}"]
        files = {name: HERE / name for name in ("blind_pilot.py", "stage.py")}
        body = functions(Path(__file__), ["shifted", "evaluate_mode", "predict"])
        entry = f"predict(out,{base_pin!r})"
    else:
        slug = SLUG + "-score"
        deps = [freeze["selection"], f"{OWNER}/{SLUG}/{version}"]
        files = {"c39_request_cache.py": HERE.parent / "virtual_np/c39_request_cache.py"}
        body = functions(Path(__file__), ["grade"])
        entry = f"grade(out,{seal!r},{base_pin!r})"
    literals = "\n".join(f"{name}={value!r}" for name, value in constants.items())
    definitions = functions(HERE / "catalog_prior.py", ["checked", "mounted", "digest", "emit", "hill"])
    packed = {name: common["pack"](path.read_bytes()) for name, path in files.items()}
    code = f"""import base64,itertools,json,math,re,subprocess,sys,tempfile,zlib
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{literals}
{definitions}
{body}
with tempfile.TemporaryDirectory(prefix='e180-fiddle-confidence-') as temp:
    for name,(blob,pin) in {packed!r}.items():
        data=zlib.decompress(base64.b64decode(blob))
        if sha256(data).hexdigest()!=pin:raise ValueError(name)
        Path(temp,name).write_bytes(data)
    sys.path.insert(0,temp)
    {entry}
"""
    compile(code, slug, "exec")
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                dataset_sources=[common["WHEEL"]], competition_sources=[], kernel_sources=deps)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-pin", required=True)
    parser.add_argument("--base-version", type=int, default=1)
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(**vars(parser.parse_args()))
