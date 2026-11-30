"""Package CPU-only Kaggle stages for the ZenoTOF library transfer."""

import argparse
import ast
import json
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from textwrap import dedent


HERE = Path(__file__).resolve().parent
COMMON = run_path(str(HERE.parent / "virtual_np/build.py"))
APEX_CELL = "858927ae71dc42fe642097ac0a1709ad9340e4fcb19c1d557932fb8532ebee78"
SLUG = "enveda-075-zenotof-riken"
OWNER = "jiyujia"


def author_refs(path):
    source = "".join(json.loads(path.read_bytes())["cells"][15]["source"])
    if sha256(source.encode()).hexdigest() != APEX_CELL:
        raise ValueError("Expected exact published Koushik v1 APEX cell")
    refs = source[source.index("    # Find external library sources"):source.index("    if not refs:")]
    replacements = {
        "    refs = []": "    removed = Counter()\n    refs = []",
        "            for idx, row in meta_df.iterrows():": """            for idx, row in meta_df.iterrows():
                provenance = ' '.join(str(row.get(k, '')) for k in
                                      ('source_library', 'source_id', 'source_institution', 'authors'))
                if excluded(provenance):
                    removed['A'] += 1
                    continue""",
        "mass_df['exact_mass'].values": "mass_df['exact_mass'].to_numpy()[meta_df.index]",
        "refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm))":
            "refs.append((mode, prec, mz_p[o], it_p[o], smi, 'A', str(row.get('source_id', idx))))",
        "'intensities', 'is_casmi_subset'])": "'intensities', 'is_casmi_subset', 'source', 'source_institution', 'authors'])",
        "            for row in mb_df.itertuples(index=False):": """            for row in mb_df.itertuples(index=True):
                if excluded(' '.join(str(x) for x in (row.source, row.source_institution, row.authors))):
                    removed['B'] += 1
                    continue""",
        "refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))":
            "refs.append((mode, prec, mz_p[o], it_p[o], smi, 'B', str(row.Index)))",
        "print(f'[apex-extlib] Source A loading error: {e}')": "raise ValueError('APEX reference A failed') from e",
        "print(f'[apex-extlib] Source B loading error: {e}')": "raise ValueError('APEX reference B failed') from e",
    }
    for original, patched in replacements.items():
        if refs.count(original) != 1:
            raise ValueError("Expected original APEX fragment: " + original)
        refs = refs.replace(original, patched)
    cosine = dedent(source[source.index("    def calc_cosine"):source.index("    TAU =")])
    charges = next(ast.get_source_segment(source, n.value) for n in ast.walk(ast.parse(source))
                   if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "_ADD" for t in n.targets))
    return ("import glob\nfrom collections import Counter\nimport pandas as pd\nimport numpy as np\n"
            "\ndef excluded(provenance):\n    normalized = provenance.lower()\n"
            "    return any(s in normalized for s in ('riken', 'nist', 'enveda', 'zenotof-steroid-library', 'msv000100658'))\n"
            "\n\ndef references(inp='/kaggle/input'):\n" + refs
            + "\n    if {r[5] for r in refs} != {'A', 'B'}:\n        raise ValueError('Incomplete original references')\n"
            + "    return refs, removed\n\n" + cosine + "\n_ADD=" + charges)


def build(out, stage, original, curation_sha, prediction_sha, curate_version, predict_version):
    riken = (HERE.parent / "library_support/run.py").read_text()
    replica = (HERE.parent / "library_support/replicate.py").read_text()
    curator = (HERE.parent / "e180_holdout/curate.py").read_text()
    defs = [ast.get_source_segment(curator, n) for n in ast.parse(curator).body
            if isinstance(n, ast.FunctionDef) and n.name in {"normalize", "near_peaks", "near_duplicate"}]
    if len(defs) != 3:
        raise ValueError("Incomplete measured-spectrum helpers")
    parts = {
        "worker.py": (HERE / "zenotof_apex.py").read_bytes(),
        "riken.py": (riken[:riken.index("def source_family")] + "\n" +
                     replica[:replica.index("def replication_main():")]).encode(),
        "audit_origin.py": b"import json\n" + (HERE / "audit.py").read_bytes(),
        "cosine.py": ("import numpy as np\n" + "\n\n".join(defs) + "\n").encode(),
        "c39_request_cache.py": (HERE.parent / "virtual_np/c39_request_cache.py").read_bytes(),
    }
    name = SLUG + "-" + stage
    datasets = [COMMON["WHEEL"]]
    parents, competitions = [], []
    if stage == "curate":
        competitions = ["enveda-CASMI26-molecule-id-mass-spectra"]
        invoke = "curate()"
    else:
        parents = [f"{OWNER}/{SLUG}-curate/{curate_version}"]
        if stage == "predict":
            parts["apex_original.py"] = author_refs(original).encode()
            datasets.extend(["taeyangg4/casmi26-extlib-gnps-full/1",
                             "samartalwar/casmi-2026-spectral-library-massbankharmonized/1"])
            if not curation_sha or len(curation_sha) != 64:
                raise ValueError("Bind the actual curation seal")
            invoke = f"predict({curation_sha!r})"
        else:
            parents.append(f"{OWNER}/{SLUG}-predict/{predict_version}")
            if not prediction_sha or len(prediction_sha) != 64:
                raise ValueError("Bind the actual prediction seal")
            invoke = f"grade({prediction_sha!r})"
    for n, content in parts.items():
        compile(content, n, "exec")
    packed = {n: COMMON["pack"](b) for n, b in parts.items()}
    runner = f"""import base64, hashlib, subprocess, sys, tempfile, zlib
from pathlib import Path
inputs = Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='zenotof-apex-') as d:
    modules = Path(d)
    for name, (encoded, expected) in {packed!r}.items():
        raw = zlib.decompress(base64.b64decode(encoded))
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(name)
        (modules/name).write_bytes(raw)
    sys.path.insert(0, d)
    from worker import curate, predict, grade
    {invoke}
"""
    compile(runner, name, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(runner)
    meta = dict(id=f"{OWNER}/{name}", title=name, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_internet=stage=="curate",
                dataset_sources=datasets, kernel_sources=parents,
                competition_sources=competitions, docker_image=COMMON["IMAGE"])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("curate", "predict", "grade"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--original", type=Path, default=Path(
        "/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb"))
    cli.add_argument("--curation-sha")
    cli.add_argument("--prediction-sha")
    cli.add_argument("--curate-version", type=int, default=1)
    cli.add_argument("--predict-version", type=int, default=1)
    build(**vars(cli.parse_args()))
