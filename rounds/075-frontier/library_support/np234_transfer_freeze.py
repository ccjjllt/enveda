"""Rebind the historical NP234 scans to their measured metadata and blind the transfer cohort."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = "jiyujia"
SLUG = "enveda-075-np234-transfer-blind"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
TRAIN_SHA = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
CONTROL = "enveda-075-np-cross-source-library"
CONTROL_SHA = "d3318bc388da21cf01da6683cffaf0bd7d483a65a14c83498c900ccc720bece8"
WHUF_SHA = "0b89d470feba6d760e49cc037cb9bc12ea0efae60f89b5d26605a509f5891451"
PROTONATED = "[M+H]+"
OLD_ROSTER = (1184, 234, 831)
OPTIONAL_COLUMNS = ("ionization_mode", "base_peak_intensity", "collision_energy_orig",
                    "collision_energy_orig_units", "collision_energy_ev")
RESULT_COLS = ("molecule_id", "spectrum_id", "adduct", "ionization_mode", "instrument_type",
               "precursor_mz", "base_peak_intensity", "collision_energy_orig", "collision_energy_orig_units",
               "collision_energy_ev", "has_recorded_single_ev", "ms2_mzs", "ms2_normalized_intensities")


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def mounted(scope, filename):
    path, = (p for p in Path("/kaggle/input").rglob(filename) if scope.lower() in (s.lower() for s in p.parts))
    return path


def pinned(path, digest):
    if file_sha(path) != digest:
        raise ValueError(f"Archived input changed: {path.name}")
    return path


def emit(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def structures(identity, smiles):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    molecule = Chem.MolFromSmiles(smiles)
    key = identity(smiles)
    if molecule is None or key is None:
        raise ValueError("No official identity for a frozen source structure")
    raw = Chem.MolToInchiKey(molecule)[:14]
    core = MurckoScaffold.GetScaffoldForMol(molecule)
    generic = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else None
    return key, raw, generic


def as_tag(value):
    return str(value) if value is not None and str(value).strip() else "unknown"


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def spectrum_metadata(raw):
    mz = float(raw["precursor_mz"])
    fragments = [(m, i) for m, i in zip(raw["ms2_mzs"], raw["ms2_normalized_intensities"], strict=True)
                 if m is not None and i is not None and math.isfinite(m) and math.isfinite(i) and 0 < m <= mz + .5 and i > 0]
    fragments.sort(key=lambda point: point[0])
    mass, intensities = map(list, zip(*fragments, strict=True))
    original = as_tag(raw.get("collision_energy_orig"))
    units = as_tag(raw.get("collision_energy_orig_units"))
    archival_ev = [number for v in (raw.get("collision_energy_ev") or []) if (number := finite(v)) is not None]
    measured = finite(original)
    single_ev = (units.casefold() == "ev" and measured is not None and len(archival_ev) == 1
                 and math.isclose(abs(measured), abs(archival_ev[0]), rel_tol=0, abs_tol=1e-5))
    return dict(adduct=PROTONATED, ionization_mode=as_tag(raw.get("ionization_mode")),
                instrument_type=as_tag(raw.get("instrument_type")), precursor_mz=mz,
                base_peak_intensity=finite(raw.get("base_peak_intensity")), collision_energy_orig=original,
                collision_energy_orig_units=units, collision_energy_ev=archival_ev, has_recorded_single_ev=single_ev,
                ms2_mzs=mass, ms2_normalized_intensities=intensities)


def reconstruct(tmp):
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase
    from c39_request_cache import identity_function
    import legacy_np as legacy

    RDLogger.DisableLog("rdApp.*")
    identity = identity_function()
    train = pinned(mounted(COMPETITION, "train.parquet"), TRAIN_SHA)
    old = pinned(mounted(CONTROL, "cross_source_library_blind.json"), CONTROL_SHA)
    grouped, answers, historical = legacy.queries(train)
    observed = (historical["source_rows"], historical["usable_identities"], historical["distinct_scans"])
    if observed != OLD_ROSTER or grouped.keys() != json.loads(old.read_bytes()).keys():
        raise ValueError(f"Historical NP234 scan lineage changed: {observed}")
    whuf = json.loads(pinned(tmp / "whuf_labels.json", WHUF_SHA).read_bytes())
    whuf_keys, whuf_raw, whuf_cores = map(set, zip(*(structures(identity, r["smiles"]) for r in whuf.values()), strict=True))
    whuf_cores.discard(None)
    if len(whuf) != 42 or len(whuf_keys) != 41:
        raise ValueError("WHUF identities changed")

    wanted = {(old_id, mz, scan[4]) for old_id, scans in grouped.items() for adduct, mz, scan in scans
              if adduct == PROTONATED}
    available = set(pq.ParquetFile(train).schema_arrow.names)
    extras = [name for name in OPTIONAL_COLUMNS if name in available]
    table = pq.read_table(train, columns=[*legacy.COL, *extras], filters=[("ingest_lib", "=", legacy.QUERY_LIBRARY)])
    retained, anchor_structures = {}, defaultdict(set)
    for row in table.to_pylist():
        if row["adduct"] not in legacy.NEUTRAL_SHIFT or legacy.norm(row["instrument_type"]) != legacy.QUERY_INSTRUMENT:
            continue
        precursor = finite(row["precursor_mz"])
        info = legacy.describe(row["normalized_smiles"])
        if precursor is None or precursor <= 0 or info is None:
            continue
        old_id = sha256(("library-source-support/" + info[0]).encode()).hexdigest()[:20]
        if old_id not in grouped:
            continue
        anchor_structures[old_id].add(row["normalized_smiles"])
        if row["adduct"] == PROTONATED:
            scan = legacy.peaks(row, True)
            if scan is not None and (ref := (old_id, precursor, scan[4])) in wanted:
                retained.setdefault(ref, row)
    if retained.keys() != wanted:
        raise ValueError("Historical acquisition could not be bound to its archived raw scan")

    by_identity = defaultdict(list)
    for old_id, mz, mark in sorted(wanted):
        by_identity[old_id].append(retained[old_id, mz, mark])
    spectra, labels = [], {}
    removed = Counter()
    for old_id, acquisitions in sorted(by_identity.items()):
        anchors = sorted(anchor_structures[old_id])
        keys, raw_keys, cores = map(set, zip(*(structures(identity, s) for s in anchors), strict=True))
        if len(keys) != 1 or next(iter(keys))[0] != answers[old_id][0].split("|", 1)[0]:
            raise ValueError("Official identity differs from historical grouping")
        if keys & whuf_keys or raw_keys & whuf_raw:
            removed["official_or_raw_identity"] += 1
            continue
        if cores & whuf_cores:
            removed["nonempty_generic_scaffold"] += 1
            continue
        alias = f"NPT{len(labels)+1:04d}"
        for i, row in enumerate(acquisitions, 1):
            spectra.append(dict(molecule_id=alias, spectrum_id=f"{alias}-{i:02d}", **spectrum_metadata(row)))
        labels[alias] = dict(smiles=anchors[0], equivalent_source_smiles=anchors, official_identity=next(iter(keys)),
                             raw_connectivity=sorted(raw_keys), generic_scaffolds=sorted(s for s in cores if s),
                             formula=answers[old_id][1], historic_query=old_id)
    if set(labels) != {s["molecule_id"] for s in spectra} or not spectra:
        raise ValueError("Unexpected empty or incomplete anonymous NP transfer cohort")
    report = dict(legacy=historical, pre_exclusion_protonated_identities=len(by_identity),
                  pre_exclusion_protonated_spectra=len(wanted), retained_identities=len(labels), retained_spectra=len(spectra),
                  removed_whuf=dict(removed), whuf_reference_identities=len(whuf_keys), rdkit=rdBase.rdkitVersion,
                  instrument_counts=dict(Counter(s["instrument_type"] for s in spectra)),
                  original_ce_units=dict(Counter(s["collision_energy_orig_units"] for s in spectra)),
                  scans_with_recorded_single_ev=sum(s["has_recorded_single_ev"] for s in spectra),
                  identities_with_recorded_single_ev=len({s["molecule_id"] for s in spectra if s["has_recorded_single_ev"]}),
                  optional_input_columns_present=extras)
    return spectra, labels, report


def write_queries(path, spectra):
    import pyarrow as pa
    import pyarrow.parquet as pq

    numeric = {"precursor_mz", "base_peak_intensity"}
    vectors = {"collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"}
    schema = [(name, pa.float64() if name in numeric else pa.list_(pa.float64()) if name in vectors
               else pa.bool_() if name == "has_recorded_single_ev" else pa.string()) for name in RESULT_COLS]
    pq.write_table(pa.Table.from_pylist(spectra, schema=pa.schema(schema)), path)


def run(stage, tmp, out, query_pin):
    spectra, labels, report = reconstruct(tmp)
    if stage == "blind":
        path = out / "np234_transfer_queries.parquet"
        write_queries(path, spectra)
        emit(out / "np234_transfer_seal.json", dict(status="sealed", queries_sha256=file_sha(path), report=report,
             train_sha256=TRAIN_SHA, old_roster_sha256=CONTROL_SHA, whuf_labels_sha256=WHUF_SHA,
             legacy_source_sha256=file_sha(tmp / "legacy_np.py"), fields=RESULT_COLS,
             scope="Protonated, near-copy-deduplicated historical NP234 training-derived development spectra. Exclude WHUF identity and nonempty generic skeleton overlap. No structural truth, formula, accession or old query ID in anonymous output."))
    else:
        seal = json.loads(pinned(mounted(SLUG, "np234_transfer_seal.json"), query_pin).read_bytes())
        rebuilt = tmp / "np234_transfer_queries.parquet"
        write_queries(rebuilt, spectra)
        if seal["status"] != "sealed" or report != seal["report"] or file_sha(rebuilt) != seal["queries_sha256"]:
            raise ValueError("Independent curator did not reproduce the frozen anonymous output")
        path = out / "np234_transfer_labels.json"
        emit(path, labels)
        emit(out / "np234_transfer_label_seal.json", dict(status="sealed", labels_sha256=file_sha(path),
             blind_seal_sha256=query_pin, queries_sha256=seal["queries_sha256"], identities=len(labels),
             spectra=len(spectra), scope="Scoring input only. The author CANOPUS release exposure can be matched here after its training archive is verified."))
    print(json.dumps(report, sort_keys=True), flush=True)


def build(stage, out, whuf, seal, version):
    from inspect import getsource
    from textwrap import indent

    if stage == "labels" and (seal is None or len(seal) != 64):
        raise ValueError("Pin the actual completed NP234 anonymous seal")
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    slug = SLUG if stage == "blind" else SLUG.removesuffix("-blind") + "-labels"
    assets = {"legacy_np.py": (HERE / "run.py").read_bytes(),
              "c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes(),
              "whuf_labels.json": pinned(whuf, WHUF_SHA).read_bytes()}
    payload = {name: common["pack"](raw) for name, raw in assets.items()}
    constants = {name: globals()[name] for name in ("SLUG", "COMPETITION", "TRAIN_SHA", "CONTROL", "CONTROL_SHA",
                                                    "WHUF_SHA", "PROTONATED", "OLD_ROSTER", "OPTIONAL_COLUMNS", "RESULT_COLS")}
    header = "\n".join(f"{name}={value!r}" for name, value in constants.items())
    functions = "\n".join(getsource(f) for f in (file_sha, mounted, pinned, emit, structures, as_tag, finite,
                                                  spectrum_metadata, reconstruct, write_queries, run))
    body = f"""for filename,(blob,expected) in {payload!r}.items():
    raw=zlib.decompress(base64.b64decode(blob))
    if sha256(raw).hexdigest()!=expected:
        raise ValueError('Unverified staged source '+filename)
    (tmp/filename).write_bytes(raw)
sys.path.insert(0,str(tmp))
run({stage!r},tmp,out,{seal!r})
"""
    source = f"""import base64,json,math,subprocess,sys,tempfile,zlib
from collections import Counter,defaultdict
from hashlib import file_digest,sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{common['METRIC_BOOTSTRAP']}
{header}
{functions}
with tempfile.TemporaryDirectory(prefix='np234-measured-freeze-') as scratch:
    tmp=Path(scratch)
{indent(body, '    ')}"""
    compile(source, slug, "exec")
    dependencies = [f"{OWNER}/{CONTROL}/1"]
    if stage == "labels":
        dependencies.append(f"{OWNER}/{SLUG}/{version}")
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                dataset_sources=[common["WHEEL"]], competition_sources=[COMPETITION], kernel_sources=dependencies)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(source)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("blind", "labels"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--whuf", type=Path, default=Path("/private/tmp/enveda-whuf-dimer/whuf_labels.json"))
    parser.add_argument("--seal")
    parser.add_argument("--version", type=int, default=1)
    build(**vars(parser.parse_args()))
