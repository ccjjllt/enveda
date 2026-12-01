"""Calibrate a formula-free C34 to MARLIN bridge on the isolated fit partition."""

import argparse
import base64
from collections import defaultdict
from hashlib import file_digest, sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
import sys
from time import monotonic
import zlib


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = "enveda-075-c34-marlin-formula-free"
OUTPUT = "c34_marlin_formula_free.json"
ARRAY = "native_head_c34_logits.npz"
SEED = "c34-marlin-fit-2026-12-01/v1/"
HOLDOUT, SMOKE, DRAWS = 24, 3, 8
BITS, MIN_BIT_COUNT = 4096, 4


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source(ref, name, checksum):
    path, = (p for p in Path("/kaggle/input").rglob(name) if ref.split("/")[1] in p.parts)
    if digest(path) != checksum:
        raise ValueError(f"Input {name} differs from the published run seal")
    return path


def labels_and_masses(pins, identify):
    import numpy as np
    import pyarrow.parquet as pq

    role = pins["fit"]
    path = source(role["ref"], "native_head_partition_seal.json", role["seal_sha256"])
    seal = json.loads(path.read_bytes())
    if seal != role["seal"] or seal["scope"] != "fit" or seal["cases"] != 256:
        raise ValueError("Expected the exact fit-only role")
    label_name = "native_head_fit_labels.json"
    label_path = source(role["ref"], label_name, seal["outputs"][label_name]["sha256"])
    labels = json.loads(label_path.read_bytes())
    members = [r["molecule_id"] for r in labels]
    if (len(members) != 256 or members != sorted(set(members))
            or sha256("".join(m + "\n" for m in members).encode()).hexdigest() != seal["query_ids_sha256"]):
        raise ValueError("Unexpected fit query partition")
    for row in labels:
        identity = identify(row["truth_smiles"])
        if (row["split"] != "fit" or not row["scaffold_component"] or identity is None
                or json.loads(json.dumps(identity)) != row["official_identity"]):
            raise ValueError("A fit identity or scaffold fails the original precision contract")
    blind = pins["capture_seal"]["source"]["blind"]
    blind_path = source(blind["ref"], "native_head_training_blind_seal.json", blind["seal_sha256"])
    manifest = json.loads(blind_path.read_bytes())
    if (manifest["roster_sha256"] != seal["source_roster_sha256"] or manifest["labels_exported"]
            or manifest["outputs"]["test.parquet"]["sha256"] != blind["query_sha256"]):
        raise ValueError("Measured precursors do not share the isolated fit roster")
    parquet = source(blind["ref"], "test.parquet", blind["query_sha256"])
    masses = defaultdict(list)
    for row in pq.read_table(parquet, columns=["molecule_id", "adduct", "precursor_mz"]).to_pylist():
        mid, mz = row["molecule_id"], row["precursor_mz"]
        if mid in members:
            if row["adduct"] != "[M+H]+" or not isfinite(mz) or mz <= PROTON_MASS:
                raise ValueError("The archived fit role must retain observed positive precursors")
            masses[mid].append(mz - PROTON_MASS)
    if set(masses) != set(members):
        raise ValueError("Missing measured precursor evidence")
    return labels, {mid: float(np.median(values)) for mid, values in masses.items()}


def load_geometry(pins, labels):
    import numpy as np
    from marlin.data import MSBD3Collator
    from rdkit import rdBase

    cap_path = source(pins["capture"], "native_head_c34_logits_seal.json", pins["capture_pin"])
    cap = json.loads(cap_path.read_bytes())
    origin = cap["model_source"]
    if (cap != pins["capture_seal"] or cap["labels_exported"] or cap["label_mounts"]
            or origin["ordered_bits_sha256"] != BIT_PIN or cap["vector_shape"] != [512, 10226]
            or rdBase.rdkitVersion != "2026.03.3"):
        raise ValueError("Unexpected C34 coordinates or fit calibration inputs")
    path = source(pins["capture"], ARRAY, cap["artifacts"][ARRAY])
    with np.load(path, allow_pickle=False) as bundle:
        ids = bundle["molecule_id"].tolist()
        bits = bundle["selected_raw_bits"]
        pos, blank = bundle["real_logits"], bundle["zero_logits"]
    if (len(ids) != 512 or len(set(ids)) != 512 or bits.shape != (10226,) or len(np.unique(bits)) != 10226
            or bits.min() < 0 or pos.shape != (512, 10226) or blank.shape != pos.shape
            or not np.isfinite(pos).all() or not np.isfinite(blank).all()):
        raise ValueError("Incomplete C34 recipient/blank spectra or coordinates")
    bitfile, = (q for q in Path("/kaggle/input").rglob("fp_bits.npy")
                if pins["assets"].split("/")[1] in q.parts and "casmi26-v2-pool" in q.parts)
    if digest(bitfile) != BIT_PIN or not np.array_equal(bits, np.load(bitfile, allow_pickle=False)):
        raise ValueError("The independently archived C34 coordinate order differs")
    source_name, = (q for q in Path("/kaggle/input").rglob("chem.py")
                    if pins["assets"].split("/")[1] in q.parts and "casmi26-v3-models" in q.parts
                    and q.parent.name == "casmi")
    if digest(source_name) != origin["runtime_source_sha256"]["chem.py"]:
        raise ValueError("The author C34 chem.py differs")
    sys.path.insert(0, str(source_name.parent.parent))
    from casmi import chem
    if Path(chem.__file__).resolve() != source_name.resolve() or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError("The imported C34 raw fingerprint definition differs")
    columns = np.flatnonzero(bits < BITS)
    selected_bits = bits[columns]
    author_collator = object.__new__(MSBD3Collator)
    author_collator.fingerprint_bits, author_collator.fingerprint_radius = BITS, 2
    fps = []
    for row in labels:
        smiles = row["truth_smiles"]
        author, valid = author_collator._fingerprint(smiles)
        raw = chem.raw_fingerprint(smiles)
        truth = author.numpy()
        if not valid or raw is None or truth.shape != (BITS,) or not np.array_equal(raw[:BITS], truth):
            raise ValueError("C34 raw prefix and original MARLIN training fingerprint disagree")
        fps.append(truth.astype(np.uint8))
    offset = {mid: i for i, mid in enumerate(ids)}
    take = [offset[row["molecule_id"]] for row in labels]
    return selected_bits, np.stack(fps), pos[take][:, columns], blank[take][:, columns]


def anchor_fit(rows, masses):
    import numpy as np

    order = sorted(range(len(rows)), key=lambda i: (
        sha256((SEED + rows[i]["scaffold_component"]).encode()).digest(), rows[i]["molecule_id"]))
    groups = list(dict.fromkeys(rows[i]["scaffold_component"] for i in order))[:HOLDOUT]
    hold = [i for i in order if rows[i]["scaffold_component"] in groups]
    train = [i for i in order if rows[i]["scaffold_component"] not in groups]
    medium = [i for i in hold if 175 <= masses[rows[i]["molecule_id"]] <= 450]
    smoke = medium[:SMOKE]
    if len(groups) != HOLDOUT or len(smoke) != SMOKE or len(train) < 200:
        raise ValueError("The frozen scaffold split lacks enough independent fit-role controls")
    return np.asarray(train), np.asarray(hold), smoke


def project(logits, raw_bits, fit):
    import numpy as np

    ranking = fit["intercept"] + fit["slope"] * (logits - fit["center"]).clip(-15., 15.)
    output = np.zeros((len(logits), BITS), dtype=np.float32)
    for i, row in enumerate(ranking):
        columns = np.lexsort((raw_bits, -row))[:fit["width"]]
        output[i, raw_bits[columns]] = 1.
    return output


def tanimoto(left, right):
    import numpy as np

    overlap = float(np.dot(left.astype(np.float32), right.astype(np.float32)))
    return overlap / (float(left.sum() + right.sum()) - overlap)


def generate(sampler, fp, measured_mass, seed, identify, target):
    import torch
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    torch.manual_seed(seed)
    begin = monotonic()
    result = sampler.generate(target_mass=measured_mass, isotope=None, fingerprint=fp, num_candidates=DRAWS,
                              ppm_tol=10., softmax_temp=1., enable_mass_shell_prune=True, h_slack=4.,
                              use_kv_cache=True, fp_diversity=1., fp_drop_rate=.3)
    ranked = sampler.rank(result["candidates"], fp, fp_bits=BITS, fp_radius=2)
    keyed = {}
    for ranked_row in ranked:
        literal = ranked_row["smiles"]
        mol = Chem.MolFromSmiles(literal)
        key = identify(literal)
        if (mol is None or key is None
                or abs(CalcExactMolWt(mol) - measured_mass) / measured_mass > 10.000001e-6):
            raise ValueError("Author accepted a candidate outside the measured 10 ppm shell")
        keyed.setdefault(key, float(ranked_row["tanimoto_to_f"]))
    rank = next((i for i, key in enumerate(keyed, 1) if key == target), None)
    return dict(accepted_draws=len(result["candidates"]), metric_unique=len(keyed), withheld_fit_rank=rank,
                seconds=round(monotonic() - begin, 3))


def run(pins, work):
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    from marlin_runtime import runtime, strict_decoder

    inputs = Path("/kaggle/input")
    forbidden = ("native_head_validation_labels.json", "native_head_training_labels.json", "labels.parquet")
    if any(any(inputs.rglob(name)) for name in forbidden):
        raise ValueError("This calibration must mount only the dedicated fit labels")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    identify = identity_function()
    with TemporaryDirectory(prefix="c34-marlin-runtime-") as tmp:
        stage, _ = runtime(Path(tmp))
        if digest(stage) != pins["decoder_pin"]:
            raise ValueError("The official MARLIN-only stage receipt differs")
        labels, masses = labels_and_masses(pins, identify)
        selected_bits, truth, real, empty = load_geometry(pins, labels)
        fit_rows, held_rows, smoke_slots = anchor_fit(labels, masses)
        if len(selected_bits) < 1000:
            raise ValueError("Insufficient exact Morgan coordinates for the author decoder")
        width = int(np.rint(np.median(truth[fit_rows].sum(axis=1))))
        fitted = fit_evidence(real[fit_rows], truth[fit_rows][:, selected_bits])
        fitted["width"] = width
        profiles = {name: project(logits, selected_bits, fitted) for name, logits in
                    (("real", real), ("empty_matched", empty))}
        held = {name: [tanimoto(rows[i], truth[i]) for i in held_rows] for name, rows in profiles.items()}
        gaps = np.asarray(held["real"]) - np.asarray(held["empty_matched"])
        resamples = np.random.default_rng(1201).choice(gaps, size=(4000, len(gaps)), replace=True).mean(1)
        report = dict(status="geometry_and_calibration_verified", fit_cases=len(fit_rows), held_cases=len(held_rows),
                      held_scaffolds=HOLDOUT, matched_morgan_coordinates=len(selected_bits),
                      morgan_width=width, exact_author_c34_bit_witnesses=len(truth),
                      fit_shared_slope=fitted["slope"], held_mean_tanimoto={a: float(np.mean(v)) for a, v in held.items()},
                      held_real_minus_empty=float(gaps.mean()), held_real_minus_empty_cases=int((gaps > 0).sum()),
                      scope="Scaffold-disjoint calibration-role technical smoke; production C34 and MARLIN training exposure unaudited.",
                      formula_conditioning=False, target_mass_source="Measured [M+H]+ median precursor minus proton mass",
                      controls="Same C34 recipient and all metadata; only MS2 peaks are empty in the matched control",
                      bootstrap_ci95=np.quantile(resamples, (.025, .975)).tolist(),
                      competition_submission=False, runtime_sha256=digest(Path(__file__)), device="CPU")
        (work / OUTPUT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report), flush=True)
        sampler = strict_decoder(stage, "cpu")
        trials = []
        scoped = np.asarray(selected_bits, dtype=np.int64)
        for i in smoke_slots:
            row = labels[i]
            mid = row["molecule_id"]
            mass = masses[mid]
            seed = int.from_bytes(sha256((SEED + mid).encode()).digest()[:4], "big")
            error = 1.e6 * (CalcExactMolWt(Chem.MolFromSmiles(row["truth_smiles"])) - mass) / mass
            case = {"mass_eligible_truth": abs(error) <= 10., "draws_per_arm": DRAWS, "arms": {}}
            target = identify(row["truth_smiles"])
            for name, values in profiles.items():
                if int(values[i].sum()) != width or int(values[i, scoped].sum()) != width:
                    raise ValueError("The two matched controls have different density or raw bit coordinates")
                case["arms"][name] = generate(sampler, values[i], mass, seed, identify, target)
            trials.append(case)
            print(json.dumps(dict(finished=len(trials), cases=SMOKE, arms=case["arms"])), flush=True)
    report.update(status="sealed", decoder_sha256=DECODER_SHA, calibration_source=pins["fit"]["ref"],
                  measured_logits_source=pins["capture"], trials=trials,
                  accepted_by_arm={name: sum(t["arms"][name]["metric_unique"] for t in trials) for name in profiles},
                  hits_by_arm={name: sum(t["arms"][name]["withheld_fit_rank"] is not None for t in trials)
                               for name in profiles}, drafts_per_arm=len(trials) * DRAWS)
    (work / OUTPUT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def build(out):
    marlin = run_path(str(HERE / "build.py"))
    pilot = run_path(str(HERE / "pilot.py"))
    package = ROOT / "rounds/075-frontier/source_rank_fusion/native_head_fpdep.py"
    # Reuse the already tested shared slope calibration without importing the entire research tree.
    import ast
    def select_function(path, name):
        raw = path.read_text()
        node, = (n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == name)
        return ast.get_source_segment(raw, node)

    refs = ROOT / "data/references"
    capture = json.loads((refs / "075-native-head-c34-logits-2026-11-29.json").read_text())
    role = json.loads((refs / "075-native-head-training-label-split-2026-11-29.json").read_text())
    decoder = json.loads((refs / "075-marlin-readiness-2026-11-28.json").read_text())
    if not capture["status"] == role["status"] == "VERIFIED" or decoder["kaggle_asset_stage"]["status"] != "COMPLETE":
        raise ValueError("Exact C34 calibration and MARLIN source receipts are required")
    archives = dict(capture=capture["ref"], capture_pin=capture["seal_sha256"], capture_seal=capture["seal"],
                    assets=capture["package"]["inputs"]["assets"], fit=role["partitions"]["fit"],
                    decoder_pin=decoder["kaggle_asset_stage"]["receipt_sha256"])
    constants = {k: globals()[k] for k in ("OUTPUT", "ARRAY", "SEED", "HOLDOUT", "SMOKE", "DRAWS", "BITS", "MIN_BIT_COUNT")}
    constants.update(BIT_PIN=capture["seal"]["model_source"]["ordered_bits_sha256"], PROTON_MASS=1.0072764665789,
                     DECODER_SHA=pilot["DECODER_SHA"])
    helper = "\n\n".join(("from collections import Counter\nfrom functools import lru_cache",
                           select_function(ROOT / "rounds/075-frontier/virtual_np/c39_request_cache.py", "identity_function"),
                           select_function(package, "fit_evidence")))
    activation = (
        "import argparse,json,sys\nfrom collections import defaultdict\nfrom hashlib import file_digest,sha256\n"
        "from math import isfinite\nfrom pathlib import Path\nfrom time import monotonic"
    )
    pipeline = "\n\n".join((activation, "\n".join(f"{k} = {v!r}" for k, v in constants.items()), helper,
                            *(getsource(f) for f in (digest, source, labels_and_masses, load_geometry, anchor_fit,
                                                     project, tanimoto, generate, run)), f"run({archives!r}, Path('/kaggle/working'))"))
    runtime = "\n\n".join(("import json,os,sys\nfrom pathlib import Path\nfrom zipfile import ZipFile\nfrom hashlib import file_digest",
                            *(f"{k} = {pilot[k]!r}" for k in ("STAGE", "VERSION", "DECODER_SHA")),
                            *(getsource(pilot[k]) for k in ("locate", "digest", "verify", "runtime", "strict_decoder"))))
    blobs = {n: (base64.b64encode(zlib.compress(s.encode(), 9)).decode(), sha256(s.encode()).hexdigest())
             for n, s in (("pipeline.py", pipeline), ("marlin_runtime.py", runtime))}
    program = f'''import base64,json,os,subprocess,sys,tempfile,zlib
from pathlib import Path
from hashlib import sha256
inputs=Path('/kaggle/input')
if sys.version_info[:2]!=(3,12):
    raise ValueError('Expected the verified CPython 3.12 MARLIN wheelhouse')
with tempfile.TemporaryDirectory(prefix='c34-marlin-code-') as directory:
    tmp=Path(directory)
    for name,(encoded,expected) in {blobs!r}.items():
        payload=zlib.decompress(base64.b64decode(encoded))
        if sha256(payload).hexdigest()!=expected:
            raise ValueError('Changed packaged source')
        (tmp/name).write_bytes(payload)
    record,=(p for p in inputs.rglob('marlin_wheels.json') if 'enveda-075-marlin-mist-prepare' in p.parts)
    wheels=sorted((record.parent/'marlin_wheels').glob('*.whl'))
    if not wheels or {{p.name:sha256(p.read_bytes()).hexdigest() for p in wheels}}!=json.loads(record.read_bytes()):
        raise ValueError('Changed wheelhouse manifest')
    site=tmp/'site'
    subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',str(site),
                    *(str(p) for p in wheels)],check=True)
    env={{**os.environ,'PYTHONPATH':str(site),'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1','PIP_NO_INDEX':'1',
         'HF_HUB_OFFLINE':'1','WANDB_DISABLED':'true'}}
    subprocess.run([sys.executable,str(tmp/'pipeline.py')],env=env,check=True)
'''
    compile(program, SLUG, "exec")
    compile(pipeline, "pipeline.py", "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(program)
    kernels = [marlin["STAGE"], marlin["PREP"] + "/3", capture["ref"], archives["fit"]["ref"],
               capture["seal"]["source"]["blind"]["ref"]]
    metadata = dict(id="jiyujia/" + SLUG, title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=marlin["IMAGE"],
                    kernel_sources=kernels, dataset_sources=[archives["assets"]], competition_sources=[])
    meta = json.dumps(metadata, indent=2) + "\n"
    (out / "kernel-metadata.json").write_text(meta)
    return dict(ref=metadata["id"] + "/1", runtime_sha256=sha256(program.encode()).hexdigest(),
                subprogram_sha256=blobs["pipeline.py"][1], metadata_sha256=sha256(meta.encode()).hexdigest(),
                mounts=kernels, datasets=metadata["dataset_sources"], output=OUTPUT, competition_submission=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    print(json.dumps(build(cli.parse_args().out)))
