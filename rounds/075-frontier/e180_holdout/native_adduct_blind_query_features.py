"""Freeze E18057 measured-adduct query vectors for an external residual ranking assay."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

from native_adduct_fpnet_features import MAX_SCANS, N_BITS, acquire_models, as_view, checked, digest, locate, vectors
from native_adduct_listwise_probe import IONS


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / "data/references"
OWNER = "jiyujia"
SLUG = "enveda-075-e18057-native-query-features"
ARRAY = "e18057_native_adduct_query_features.npz"
MANIFEST = "e18057_native_adduct_query_seal.json"


def encode(inputs, out, pins, provenance):
    import numpy as np
    import pyarrow.parquet as pq
    import torch

    started = monotonic()
    blind = locate(inputs, "blind_manifest.json", pins["blind"].split("/")[1])
    manifest = json.loads(checked(blind, provenance["query_manifest_sha256"]).read_bytes())
    query = checked(blind.with_name("test.parquet"), provenance["query_sha256"])
    cache_path = locate(inputs, "e18057_c34_query_logits_seal.json", pins["cache"].split("/")[1])
    cache = json.loads(checked(cache_path, pins["cache_sha256"]).read_bytes())
    if (manifest["molecules"], manifest["spectra"], manifest["with_collision_energy"]) != (57, 201, 201):
        raise ValueError("Expected the fixed measured-energy E18057 cohort")
    if cache["source"] != provenance or cache["vector_shape"] != [57, N_BITS] or cache["status"] != "sealed":
        raise ValueError("Archived C34 source or ordered basis differs")
    reference = checked(cache_path.with_name("e18057_c34_query_logits.npz"), cache["logits_sha256"])
    with np.load(reference, allow_pickle=False) as raw:
        ids = tuple(raw["molecule_id"].tolist())
        target = raw["logits"]
        original_bits = raw["selected_raw_bits"]
    columns = ("molecule_id", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev", "ms2_mzs",
               "ms2_normalized_intensities")
    table = pq.read_table(query, columns=list(columns))
    pooled, by_ion = defaultdict(list), defaultdict(list)
    for row in table.to_pylist():
        q = row["molecule_id"]
        view = as_view(row)
        pooled[q].append(view)
        by_ion[q, row["adduct"]].append(view)
    if len(ids) != 57 or set(ids) != pooled.keys() or table.num_rows != 201:
        raise ValueError("The anonymous group and original all-adduct query rosters differ")

    torch.set_num_threads(4)
    bank, bits, _, fpnet = acquire_models(inputs, provenance, pins["assets"], pins["fold"])
    if not np.array_equal(bits, original_bits):
        raise ValueError("The measured groups and frozen original logits require identical bit coordinates")
    full, _, full_views = vectors([pooled[q] for q in ids], bank, fpnet)
    error = np.abs(full - target)
    if not np.isfinite(error).all() or error.max() > .05 or error.mean() > .002:
        raise ValueError("Whole-query controls no longer reproduce the archived C34 float32 vectors")

    keys = sorted(by_ion)
    ion_logits, embedding, ion_views = vectors([by_ion[key] for key in keys], bank, fpnet)
    if ion_logits.shape != (len(keys), N_BITS) or embedding.shape != (len(keys), 1024):
        raise ValueError("Unexpected measured-adduct query features")
    incidence = Counter(a for _, a in keys)
    supported = {q for q, a in keys if a in IONS}
    dominant = {q: min((a for candidate, a in keys if candidate == q), key=lambda a: (-len(by_ion[q, a]), a))
                for q in ids}
    np.savez_compressed(out / ARRAY, molecule_id=np.asarray([q for q, _ in keys]),
                        adduct=np.asarray([a for _, a in keys]), observed_count=np.asarray([len(by_ion[k]) for k in keys]),
                        used_count=np.asarray([min(len(by_ion[k]), MAX_SCANS) for k in keys]),
                        group_logits=ion_logits, embedding=embedding)
    result = dict(status="sealed", inputs=pins, source=provenance, queries=len(ids), spectra=table.num_rows,
                  measured_ion_groups=len(keys), groups_by_adduct=dict(incidence), supported_queries=len(supported),
                  supported_dominant_queries=sum(a in IONS for a in dominant.values()), ions=list(IONS), embedding_dim=1024,
                  all_adduct_views=full_views, measured_adduct_views=ion_views, feature_array_sha256=digest(out / ARRAY),
                  all_query_control=dict(max_abs_logit_error=float(error.max()), mean_abs_logit_error=float(error.mean())),
                  seconds=monotonic() - started,
                  scope="Only frozen external E18057 spectra and original models. Dominance is measured scan count "
                        "with lexicographic adduct ties. Training, labels, candidate enumeration and ranking are absent.")
    (out / MANIFEST).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def spectrum_views_source(donor, provenance, upstream):
    book = json.loads(checked(donor, provenance["donor_notebook_sha256"]).read_bytes())
    wrapper = upstream["literals"]("".join(book["cells"][4]["source"]), "FROZEN_B64", "FROZEN_SHA256")
    inner = zlib.decompress(base64.b64decode(wrapper["FROZEN_B64"]))
    if sha256(inner).hexdigest() != wrapper["FROZEN_SHA256"]:
        raise ValueError("The original C34 notebook is not intact")
    cell = "".join(json.loads(inner)["cells"][34]["source"])
    helper = upstream["function"](upstream["literals"](cell, "CORE")["CORE"], "molecule_logits")
    if (sha256(cell.encode()).hexdigest(), sha256(helper.encode()).hexdigest()) != (
            provenance["native_cell_sha256"], provenance["helper_sha256"]):
        raise ValueError("Use the measured native feature bootstrap on the identical C34 preprocessing")
    method = ast.parse(helper).body[0]
    method.name = "spectrum_views"
    method.args.args = method.args.args[1:]
    stop = next(i for i, node in enumerate(method.body) if isinstance(node, ast.If) and ast.unparse(node.test) == "not items_s")
    method.body = [*ast.parse("import numpy as np").body, *method.body[1:stop], ast.parse("return items_s, items_m").body[0]]
    return ast.unparse(method)


def build(out, donor):
    upstream = run_path(str(HERE.parent / "source_rank_fusion/los_e18057_fpnet_cache.py"))
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    base = json.loads((REFS / "075-e18057-c34-query-cache-2026-11-28.json").read_bytes())
    prior = json.loads((REFS / "075-e180-native-fpnet-features-pilot-2026-11-28.json").read_bytes())
    cache, features = base["seal"], prior["result"]
    provenance = cache["source"]
    if (base["status"] != "SEALED" or prior["status"] != "SEALED" or features["stage"] != "pilot"
            or features["model_source"] != provenance or features["base_bits_sha256"] != provenance["ordered_bits_sha256"]
            or features["feature_refs"]["anchor"] != base["cache"]):
        raise ValueError("Require matching, independently archived C34 and native FPNet feature controls")
    pins = dict(blind=provenance["blind"], cache=base["cache"], cache_sha256=base["seal_sha256"],
                assets=features["feature_refs"]["assets"], fold=features["feature_refs"]["fold"])
    names = ("ARRAY", "MANIFEST", "N_BITS", "MAX_SCANS", "IONS")
    methods = (digest, checked, locate, as_view, acquire_models, vectors, encode)
    code = "\n\n".join((
        "import json,subprocess,sys\nfrom collections import Counter,defaultdict\n"
        "from hashlib import file_digest\nfrom pathlib import Path\nfrom time import monotonic\n"
        "inputs=Path('/kaggle/input');out=Path('/kaggle/working')",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{key}={globals()[key]!r}" for key in names),
        *(getsource(f) for f in methods), spectrum_views_source(donor, provenance, upstream),
        f"encode(inputs,out,{pins!r},{provenance!r})"))
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code)
    meta = dict(id=f"{OWNER}/{SLUG}", title=SLUG, language="python", kernel_type="script", code_file="run.py",
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common["IMAGE"],
                kernel_sources=[pins["blind"], pins["cache"]], dataset_sources=[common["WHEEL"], pins["assets"], pins["fold"]],
                competition_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), inputs=pins)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--donor", required=True, type=Path)
    print(json.dumps(build(**vars(cli.parse_args()))))
