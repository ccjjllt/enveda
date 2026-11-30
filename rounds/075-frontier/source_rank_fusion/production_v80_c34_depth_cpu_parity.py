"""Compare the v4 C34 exporter with its original K25 and K100 selectors on blind CPU inputs."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from production_v80_c34_depth import ARCHIVE_CELL, C34_CELL, V4_META_SHA, V4_SOURCE_SHA, archived_literal, patch_selection
from production_npx import replace_once


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "artifacts/075-frontier/production-v80-guarded-npx-v4"
OWNER = "jiyujia"
SLUG = "enveda-075-v80-c34-depth-parity"
RESULT = "c34_depth_cpu_parity.json"
CASES = 6
N_BITS = 10226
ASSET = "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9"
POPULARITY = "dmitriigluzdov/casmi26-pubchem-popularity-prior/13"
WHEEL = "metric/rdkit-2026-3-3-wheel/1"
POOL_SHA = "82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0"
PRIOR_HELPER_SHA = "89873c7312c16be2180d44bb9eb3c4e9ce19c821e74ab92bb41666ea0c0f9248"
CACHE = "jiyujia/enveda-075-e18057-c34-query-cache/1"
CACHE_SEAL = "e18057_c34_query_logits_seal.json"
CACHE_ARRAY = "e18057_c34_query_logits.npz"
ORDER_SEED = "v4-c34-depth-cpu-parity-2026-11-29:"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def unique_input(name, ref, folder=None):
    slug = ref.split("/")[1]
    matches = [p for p in inputs.rglob(name) if slug in p.parts and (folder is None or folder in p.parts)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} in {ref} / {folder}")
    return matches[0]


def bind(path, expected):
    if digest(path) != expected:
        raise ValueError(f"The frozen digest differs for {path.name}")
    return path


def load_cases(cache):
    import numpy as np

    seal_path = bind(unique_input(CACHE_SEAL, CACHE), cache["seal_sha256"])
    seal = json.loads(seal_path.read_bytes())
    if seal != cache["seal"] or seal["status"] != "sealed" or seal["vector_dtype"] != "float32":
        raise ValueError("Unexpected frozen E18057 cache metadata")
    with np.load(bind(seal_path.with_name(CACHE_ARRAY), seal["logits_sha256"]), allow_pickle=False) as arrays:
        ids, logits, targets, bits = (arrays[k] for k in ("molecule_id", "logits", "target_mass", "selected_raw_bits"))
    ids = ids.tolist()
    if (len(ids) != 57 or len(set(ids)) != 57 or not all(isinstance(q, str) and q for q in ids)
            or logits.shape != (57, N_BITS) or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or targets.shape != (57,) or not np.isfinite(targets).all() or not (targets > 0).all()
            or bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer)
            or len(np.unique(bits)) != N_BITS or (bits < 0).any()):
        raise ValueError("The cached queries or native ordered bits changed")
    indices = sorted(range(len(ids)), key=lambda i: (sha256((ORDER_SEED + ids[i]).encode()).digest(), ids[i]))[:CASES]
    return [(ids[i], float(targets[i]), logits[i]) for i in indices], bits


def inputs_for_worker(cache, cached_bits):
    import numpy as np

    assets = cache["seal"]["source"]
    pool = bind(unique_input("pool_meta.parquet", ASSET, "casmi26-v2-pool"), POOL_SHA)
    bits = bind(pool.with_name("fp_bits.npy"), assets["ordered_bits_sha256"])
    if not np.array_equal(np.load(bits, allow_pickle=False), cached_bits):
        raise ValueError("The current pool fingerprint bit order differs from the cached query")
    chem = bind(unique_input("chem.py", ASSET, "casmi26-v3-models"), assets["runtime_source_sha256"]["chem.py"])
    prior = bind(unique_input("aligned_public_priors.py", POPULARITY), PRIOR_HELPER_SHA).parent
    tier = unique_input("pc_smiles.npy", POPULARITY, "casmi26-pubchem-tier").parent
    if tier.parent != prior:
        raise ValueError("The tier and row-aligned priors do not share their original dataset root")
    stores = (tier / "pc_mass.npy", prior / "delta_pc_mass.npy", prior / "growth_pc_mass.npy")
    row_counts = {p.name: int(np.load(p, mmap_mode="r", allow_pickle=False).shape[0]) for p in stores}
    if any(n <= 0 for n in row_counts.values()) or not (prior / "pc_lotus_refs.npy").is_file():
        raise ValueError("Incomplete pinned PubChem candidate stores")
    return (str(tier), str(bits), str(pool), str(chem.parent.parent)), prior, row_counts


def candidate_record(row):
    mid, smiles, scores, keys, diag = row
    if not len(smiles) == len(scores) == len(keys) == len(set(keys)):
        raise ValueError(f"Misaligned C34 candidate fields at {mid}")
    return dict(pc=smiles, pc_fz=scores, pc_keys=keys, fz_top=diag.get("fz_top"), S=diag.get("S"),
                top_pop=diag.get("top_pop", 0.0), promotion_evidence=diag.get("promotion_evidence", {}))


def same_json(left, right):
    return json.dumps(left, separators=(",", ":"), allow_nan=False) == json.dumps(right, separators=(",", ":"), allow_nan=False)


def compare(cached, raw):
    mid, mass, _ = cached
    stock, sidecar, full = (raw[k] for k in ("k25", "sidecar", "k100"))
    a, b, c = map(candidate_record, (stock, sidecar, full))
    stock_diag = {k: v for k, v in stock[4].items() if k != "secs"}
    patched_diag = {k: v for k, v in sidecar[4].items() if k not in ("secs", "depth_tail")}
    if (any(record[0] != mid for record in (stock, sidecar, full)) or not same_json(a, b)
            or sidecar[4].get("depth_tail_failed") or not same_json(stock_diag, patched_diag)
            or not 0 < len(a["pc"]) <= 25 or not 0 < len(c["pc"]) <= 100):
        raise ValueError(f"Stock scores, keys, popularity evidence or selector counters changed at {mid}")
    tail = sidecar[4].get("depth_tail", ())
    extended = {k: b[k] + [row[j] for row in tail] for j, k in enumerate(("pc", "pc_fz", "pc_keys"))}
    if len(tail) > 75 or not same_json(extended, {k: c[k] for k in extended}):
        raise ValueError(f"The independent plain K100 selector disagrees with the sidecar at {mid}")
    def signature(values):
        return sha256(json.dumps(values, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return dict(molecule_id=mid, target_mass=mass, k25_count=len(a["pc"]), k100_count=len(c["pc"]),
                tail_count=len(tail), k25_exact=True, k100_exact=True, k25_sha256=signature(a),
                k100_sha256=signature(extended), full_pass2=int(stock_diag["n_pass2"]))


def audit(out, cache, snippets, env, provenance):
    import itertools
    import os
    from statistics import median
    from time import perf_counter
    from types import ModuleType

    from rdkit import rdBase

    if rdBase.rdkitVersion != "2026.03.3":
        raise ValueError("Official RDKit 2026.03.3 is required")
    start = perf_counter()
    samples, cached_bits = load_cases(cache)
    worker_args, priors, row_counts = inputs_for_worker(cache, cached_bits)
    os.environ.update(env, CASMI_POP_DIR=str(priors))
    methods = {}
    for name, payload in snippets.items():
        method = ModuleType(name)
        exec(payload, method.__dict__)
        methods[name] = method
    methods["k25"].init_worker(*worker_args)
    shared = methods["k25"]._W
    for method in methods.values():
        method._W = shared
    initialized = perf_counter() - start
    orders = list(itertools.permutations(methods))
    rows = []
    for query, order in zip(samples, orders, strict=True):
        values, times = {}, {}
        for key in order:
            began = perf_counter()
            values[key] = methods[key].probe_one((query[0], query[1], query[2].copy()))
            times[key] = perf_counter() - began
        row = compare(query, values)
        rows.append(dict(**row, wall_s=times, execution_order=list(order)))
        print(json.dumps(rows[-1], allow_nan=False), flush=True)
    if sum(r["tail_count"] for r in rows) == 0:
        raise ValueError("The six frozen queries contain no depth candidates to compare")
    timings = {key: [row["wall_s"][key] for row in rows] for key in methods}
    report = dict(status="verified", cases=len(rows), candidate_limit=100, k25_exact_cases=len(rows),
                  k100_exact_cases=len(rows), depth_candidates=sum(r["tail_count"] for r in rows),
                  full_k100_cases=sum(r["k100_count"] == 100 for r in rows), per_query=rows,
                  timing=dict(setup_s=initialized, sum_s={k: sum(x) for k, x in timings.items()},
                              median_s={k: median(x) for k, x in timings.items()},
                              elapsed_seconds=perf_counter()-start,
                              design="One CPU worker, six fixed queries, each selector order once and shared read-only inputs."),
                  inputs=dict(**provenance, cache_ref=CACHE, cache_seal_sha256=cache["seal_sha256"],
                              cache_array_sha256=cache["seal"]["logits_sha256"], pubchem_rows=row_counts,
                              software=dict(rdkit=rdBase.rdkitVersion)),
                  scope="Blind native candidate selection on identical frozen CPU logits. No labels or new FPNet inference.")
    (out / RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def original_environment(source):
    names = ("POP_LAM", "POP_UNION", "SRC_BONUS", "SRC_BITS", "NP_BONUS", "LOTUS_W")
    values = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        assigned = target.elts if isinstance(target, ast.Tuple) else (target,)
        if any(isinstance(item, ast.Name) and item.id in names for item in assigned):
            members = ast.literal_eval(node.value)
            members = members if isinstance(target, ast.Tuple) else (members,)
            values.update((item.id, value) for item, value in zip(assigned, members, strict=True))
    if set(values) != set(names):
        raise ValueError("Missing the original v4 C34 popularity environment")
    return {"CASMI_" + key: str(values[key]) for key in names}


def build(out, owner):
    receipts = ROOT / "data/references"
    cache = json.loads((receipts / "075-e18057-c34-query-cache-2026-11-28.json").read_bytes())
    custody = json.loads((receipts / "075-v80-official-input-custody-2026-11-28.json").read_bytes())
    if cache["status"] != "SEALED" or cache["cache_status"] != "COMPLETE" or cache["cache"] != CACHE:
        raise ValueError("A complete and sealed native E18057 query cache is required")
    versions = custody["catalog_observation"]["dataset_versions"]
    datasets = (ASSET, POPULARITY, WHEEL)
    for ref in datasets:
        name, version = ref.rsplit("/", 1)
        if versions[name]["version"] != int(version):
            raise ValueError(f"The authored v4 input custody differs for {name}")
    src, meta = ((BASE / k).read_bytes() for k in ("experiment.ipynb", "kernel-metadata.json"))
    if sha256(src).hexdigest() != V4_SOURCE_SHA or sha256(meta).hexdigest() != V4_META_SHA:
        raise ValueError("The frozen v4 notebook or metadata changed")
    outer = json.loads(src)["cells"][ARCHIVE_CELL]
    source = "".join(outer["source"])
    inner = base64.b64decode(archived_literal(source, "FROZEN_B64")[1], validate=True)
    inner_pin = archived_literal(source, "FROZEN_SHA256")[1]
    if sha256(inner).hexdigest() != inner_pin:
        raise ValueError("The original authored inner notebook hash changed")
    cells = json.loads(inner)["cells"]
    block = "".join(cells[C34_CELL]["source"])
    core = archived_literal(block, "CORE")[1]
    scoring = archived_literal(block, "V17_PATCH")[1]
    snippets = dict(k25=core+scoring, sidecar=core+patch_selection(scoring),
                    k100=replace_once(core, "K = 25\n", "K = 100\n")+scoring)
    for variant, code in snippets.items():
        compile(code, variant, "exec")
    env = original_environment("".join(cells[26]["source"]))
    common = run_path(str(HERE.parent / "virtual_np/build.py"))
    names = ("RESULT", "CASES", "N_BITS", "ASSET", "POPULARITY", "POOL_SHA", "PRIOR_HELPER_SHA", "CACHE",
             "CACHE_SEAL", "CACHE_ARRAY", "ORDER_SEED")
    provenance = dict(v4_notebook_sha256=V4_SOURCE_SHA, v4_inner_sha256=inner_pin, datasets=list(datasets),
                      pool_meta_sha256=POOL_SHA, prior_helper_sha256=PRIOR_HELPER_SHA, popularity_env=env,
                      selector_sha256={key: sha256(code.encode()).hexdigest() for key, code in snippets.items()})
    code = "\n\n".join((
        "from hashlib import file_digest,sha256\nimport json,os,subprocess,sys\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input')\n"
        "for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'",
        common["METRIC_BOOTSTRAP"], "\n".join(f"{key}={globals()[key]!r}" for key in names),
        *(getsource(f) for f in (digest, unique_input, bind, load_cases, inputs_for_worker, candidate_record, same_json, compare, audit)),
        f"audit(Path('/kaggle/working'),{ {k: cache[k] for k in ('seal','seal_sha256')}!r},{snippets!r},{env!r},{provenance!r})",
    ))
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.py").write_text(code)
    metadata = dict(id=f"{owner}/{SLUG}", title=SLUG, code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=[CACHE], dataset_sources=list(datasets), docker_image=common["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return dict(runtime_sha256=sha256(code.encode()).hexdigest(), mounts=metadata["kernel_sources"],
                datasets=list(datasets), artifacts=[RESULT], cases=CASES)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--owner", default=OWNER)
    args = cli.parse_args()
    print(json.dumps(build(args.out, args.owner)))
