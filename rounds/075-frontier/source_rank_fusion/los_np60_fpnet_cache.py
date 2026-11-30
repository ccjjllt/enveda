"""Package a label-free NP60 replay of the three native C34 query models."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import los_e18057_fpnet_cache as native


SLUG = "enveda-075-np60-c34-query-cache"
C34 = "jiyujia/enveda-075-0511-np60-native-top5/1"
C34_SEAL = "8f08c9f303cac913ddb946dc95bc8bd09ad306e9b5898afb058b902f89dd4de7"
C34_LISTS = "ee1b424851860bc77d293fdb16fd0c80d288337a9c1428caf9c205cad9f63f7f"
DONOR_PIN = "0ed9f23c03e5721dd914628b00e8c6ba588e523f4b92701494d346a249e7183c"
QUERY_PIN = "2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4"
QUERY_ARTIFACT = "cell 1 _four_blobs/test.parquet"
CASES = 60
SCANS = 98
ARRAY = "np60_c34_query_logits.npz"
SEAL = "np60_c34_query_logits_seal.json"


def notebook_inputs(donor):
    book = json.loads(native.checked(donor, DONOR_PIN).read_bytes())
    bootstrap = "".join(book["cells"][1]["source"])
    blobs, = (node.value for node in ast.parse(bootstrap).body
              if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_four_blobs")
    query, = (ast.literal_eval(value) for key, value in zip(blobs.keys, blobs.values, strict=True)
              if isinstance(key, ast.Constant) and key.value == "test.parquet")
    encoded, pin = query
    if pin != QUERY_PIN or sha256(zlib.decompress(base64.b85decode(encoded))).hexdigest() != QUERY_PIN:
        raise ValueError("The original GPU notebook does not contain the frozen anonymous NP60 input")
    wrapper = native.literals("".join(book["cells"][4]["source"]), "FROZEN_B64", "FROZEN_SHA256")
    inner = zlib.decompress(base64.b64decode(wrapper["FROZEN_B64"]))
    if sha256(inner).hexdigest() != wrapper["FROZEN_SHA256"]:
        raise ValueError("Could not reconstruct the original C34 notebook")
    cell = "".join(json.loads(inner)["cells"][34]["source"])
    helper = native.function(native.literals(cell, "CORE")["CORE"], "molecule_logits")
    if sha256(cell.encode()).hexdigest() != native.CELL_PIN or sha256(helper.encode()).hexdigest() != native.HELPER_PIN:
        raise ValueError("The NP60 notebook does not contain the same frozen C34 inference code as E18057")
    return encoded, helper


def verify_receipts():
    refs = native.ROOT / "data/references"
    archive = json.loads((refs / "075-0511-np60-native-top5-2026-11-28.json").read_bytes())
    stages = json.loads((refs / "075-np60-real-stage-replay-2026-11-28.json").read_bytes())
    cascade = json.loads((refs / "075-np60-uniq-cascade-2026-11-28.json").read_bytes())
    if (archive["gpu_status"], archive["gpu_notebook"], archive["gpu_notebook_sha256"],
        archive["gpu_seal_sha256"], archive["input_sha256"]) != ("COMPLETE", C34, DONOR_PIN, C34_SEAL, QUERY_PIN):
        raise ValueError("The passed archive differs from the completed NP60 GPU receipt")
    if stages["status"] != "SCORED" or cascade["prediction_status"] != "COMPLETE":
        raise ValueError("The mounted C34 candidate lists do not have completed readback evidence")
    blind = stages["result"]["blind"]
    predictions = cascade["prediction_seal"]
    if (blind["status"], blind["gpu_sha256"], blind["source_files"]["pc_lists.json"]) != (
            "sealed", C34_SEAL, C34_LISTS):
        raise ValueError("NP60 stage replay did not verify the archived C34 lists")
    if (predictions["status"], predictions["source"]["upstream_gpu"],
        predictions["source"]["upstream_gpu_code_sha256"], predictions["source"]["query_sha256"],
        predictions["pins"]["np60_koushik_seal.json"], predictions["pins"]["pc_lists.json"]) != (
            "sealed", C34, DONOR_PIN, QUERY_PIN, C34_SEAL, C34_LISTS):
        raise ValueError("NP60 cascade readback does not bind the same archived C34 lists")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("The frozen C34 cache function changed at a panel-specific field")
    return source.replace(old, new, 1)


def np60_capture_source():
    source = getsource(native.capture)
    event = source.index("    blind = mounted(")
    model = source.index("    model_dir = mounted(")
    source = source[:event] + """    source = mounted(inputs, 'np60_koushik_seal.json', C34.split('/')[1])
    seal = json.loads(checked(source, C34_SEAL).read_bytes())
    if (seal['status'], seal['queries'], seal['queries_sha256']) != ('sealed', CASES, QUERY_PIN):
        raise ValueError('The archived NP60 C34 run does not bind the same anonymous spectra')
    archive = json.loads(checked(source.with_name('pc_lists.json'), C34_LISTS).read_bytes())
""" + source[model:]
    event = source.index("    all_scans = pd.read_parquet(")
    model = source.index("    torch.set_num_threads(4)")
    source = source[:event] + """    with TemporaryDirectory(prefix='np60-c34-') as name:
        queries = Path(name) / 'test.parquet'
        queries.write_bytes(zlib.decompress(base64.b85decode(QUERY_B85)))
        groups = observations(checked(queries, QUERY_PIN), archive, chem)
    if (len(groups), sum(map(len, groups.values()))) != (CASES, SCANS):
        raise ValueError('Unexpected NP60 query roster or native sixteen-spectrum cap')
""" + source[model:]
    source = replace_once(source, "logits.shape != (57, N_BITS)", "logits.shape != (CASES, N_BITS)")
    source = replace_once(source, "cases=57, scans=201", "cases=CASES, scans=SCANS")
    source = replace_once(source, "source=dict(blind=BLIND, query_manifest_sha256=QUERY_MANIFEST, query_sha256=QUERY_PIN,",
                          "source=dict(query_container=C34, query_member=QUERY_ARTIFACT, query_sha256=QUERY_PIN,")
    source = replace_once(source, "Native C34 measured adducts and collision energies in original row order, ",
                          "Native C34 adducts and archived CE values/missingness in original row order, ")
    return source


def build(donor, out):
    verify_receipts()
    query_b85, helper = notebook_inputs(donor)
    original = (native.HERE.parent / "virtual_np/score.py").read_text()
    common = run_path(str(native.HERE.parent / "virtual_np/build.py"))
    shared_names = ("ASSETS", "FOLD", "CELL_PIN", "HELPER_PIN", "BIT_PIN", "N_BITS", "CHECKPOINTS")
    panel_names = ("C34", "C34_SEAL", "C34_LISTS", "DONOR_PIN", "QUERY_PIN", "QUERY_ARTIFACT", "CASES", "SCANS",
                   "ARRAY", "SEAL")
    constants = ({key: getattr(native, key) for key in shared_names} |
                 {key: globals()[key] for key in panel_names} |
                 native.literals(original, "SPECTRUM_FIELDS", "V3_HASHES") |
                 {"QUERY_B85": query_b85})
    program = "\n\n".join((
        "import base64,json,subprocess,sys,zlib\nfrom hashlib import file_digest\nfrom pathlib import Path\n"
        "from tempfile import TemporaryDirectory\n"
        "inputs=Path('/kaggle/input')\nwork=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"],
        "import numpy as np\nimport pandas as pd",
        "\n".join(f"{key}={value!r}" for key, value in constants.items()),
        *(getsource(func) for func in (native.digest, native.mounted, native.checked, native.raw_fz_audit)),
        native.function(original, "observations"), helper, np60_capture_source(), "capture(inputs,work)",
    )) + "\n"
    compile(program, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(program)
    metadata = dict(id=f"{native.OWNER}/{SLUG}", title=SLUG, code_file="run.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=False, enable_internet=False,
                    dataset_sources=[native.ASSETS, native.FOLD, common["WHEEL"]], kernel_sources=[C34],
                    competition_sources=[], docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return sha256(program.encode()).hexdigest()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--donor", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    print(build(**vars(cli.parse_args())))
