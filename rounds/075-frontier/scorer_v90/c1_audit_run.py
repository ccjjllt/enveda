"""Task C1: Kaggle CPU interface, training kit, and data distribution audit for Scorer v90."""
import hashlib
import json
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_mount_root(needle: str) -> Path:
    hits = sorted(
        {p.resolve() for p in INPUT.rglob("*") if p.is_dir() and needle.lower() in p.name.lower()},
        key=lambda p: len(p.parts),
    )
    assert hits, f"Mount not found for {needle}; input dirs={list(INPUT.iterdir())}"
    return hits[0]


def inventory(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            rel = p.relative_to(root).as_posix()
            out[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    return out


def read_text_safe(path: Path, max_chars: int = 200_000):
    if not path.is_file():
        return None
    txt = path.read_text(encoding="utf-8", errors="replace")
    return txt if len(txt) <= max_chars else txt[:max_chars] + f"\n...<truncated {len(txt)} chars>"


def summarize_history(path: Path):
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return {
            "length": len(data),
            "first": data[:3],
            "last": data[-3:],
        }
    if isinstance(data, dict):
        return {k: (v[:3] if isinstance(v, list) and len(v) > 6 else v) for k, v in data.items()}
    return data


def inspect_checkpoint(path: Path):
    import torch
    if not path.is_file():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict):
        return {"type": type(ck).__name__}
    info = {"top_keys": sorted(ck.keys())}
    for k, v in ck.items():
        if k == "state_dict" and isinstance(v, dict):
            sd = {}
            total_params = 0
            for tk, tv in v.items():
                sd[tk] = {"shape": list(tv.shape), "dtype": str(tv.dtype)}
                total_params += tv.numel()
            info["state_dict"] = sd
            info["total_params"] = int(total_params)
        elif isinstance(v, (int, float, str, bool)) or v is None:
            info[k] = v
        elif isinstance(v, dict) and len(str(v)) < 4000:
            info[k] = v
        else:
            info[k] = f"<{type(v).__name__}>"
    return info


def main():
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch

    report = {
        "status": "ok",
        "env": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "input_roots": [str(p) for p in sorted(INPUT.iterdir())],
    }

    v80_root = find_mount_root("casmi26-scorer-train-v80")
    x1_root = find_mount_root("casmi-scorer-x1full")
    v1_root = find_mount_root("casmi-spectrum-model-v1")
    print("Roots:", v80_root, x1_root, v1_root, flush=True)

    report["inventories"] = {
        "v80": inventory(v80_root),
        "x1full": inventory(x1_root),
        "v1": inventory(v1_root),
    }

    # Read exact source & config files
    kit_dir = v80_root / "kit_staged"
    ours_dir = v80_root / "casmi_spectrum_model_ours_v80"
    v1_dir = v1_root / "casmi_spectrum_model_v1"

    report["v80_files"] = {
        "ours_config_used": json.loads((ours_dir / "config_used.json").read_text()) if (ours_dir / "config_used.json").is_file() else None,
        "ours_training_result": json.loads((ours_dir / "training_result.json").read_text()) if (ours_dir / "training_result.json").is_file() else None,
        "ours_data_audit": json.loads((ours_dir / "data_audit.json").read_text()) if (ours_dir / "data_audit.json").is_file() else None,
        "ours_training_history": summarize_history(ours_dir / "training_history.json"),
        "ours_refit_history": summarize_history(ours_dir / "refit_history.json"),
        "kit_config": json.loads((kit_dir / "config.json").read_text()) if (kit_dir / "config.json").is_file() else None,
        "kit_training_result": json.loads((kit_dir / "training_result.json").read_text()) if (kit_dir / "training_result.json").is_file() else None,
        "kit_environment": json.loads((kit_dir / "environment.json").read_text()) if (kit_dir / "environment.json").is_file() else None,
        "features_py": read_text_safe(ours_dir / "features.py"),
        "model_py": read_text_safe(ours_dir / "model.py"),
        "prepare_py": read_text_safe(kit_dir / "prepare.py"),
        "train_py": read_text_safe(kit_dir / "train.py"),
        "inference_py": read_text_safe(kit_dir / "inference.py"),
        "readme_txt": read_text_safe(kit_dir / "README.txt"),
    }

    report["x1full_files"] = {
        "config_used": json.loads((x1_root / "config_used.json").read_text()) if (x1_root / "config_used.json").is_file() else None,
        "training_result": json.loads((x1_root / "training_result.json").read_text()) if (x1_root / "training_result.json").is_file() else None,
        "refit_history": summarize_history(x1_root / "refit_history.json"),
    }

    report["v1_files"] = {
        "config": json.loads((v1_dir / "config.json").read_text()) if (v1_dir / "config.json").is_file() else None,
        "data_audit": json.loads((v1_dir / "data_audit.json").read_text()) if (v1_dir / "data_audit.json").is_file() else None,
        "training_result": json.loads((v1_dir / "training_result.json").read_text()) if (v1_dir / "training_result.json").is_file() else None,
        "same_as_v80_kit": {
            name: (
                sha256_file(v1_dir / name) == sha256_file(kit_dir / name)
                if (v1_dir / name).is_file() and (kit_dir / name).is_file()
                else None
            )
            for name in ("features.py", "model.py", "prepare.py", "train.py", "inference.py", "config.json")
        },
    }

    report["checkpoints"] = {
        "v80_final": inspect_checkpoint(ours_dir / "final_model.pt"),
        "v80_best_val": inspect_checkpoint(ours_dir / "best_validation_model.pt"),
        "x1full_final": inspect_checkpoint(x1_root / "final_model.pt"),
        "v1_final": inspect_checkpoint(v1_dir / "final_model.pt"),
    }

    # Aggregate-only stats of kit staged parquet/npz (no raw rows exported)
    mol_pq = kit_dir / "molecules.parquet"
    man_pq = kit_dir / "spectrum_split_manifest.parquet"
    val_npz = ours_dir / "validation_candidates.npz"
    staged_stats = {}
    if mol_pq.is_file():
        dfm = pd.read_parquet(mol_pq)
        staged_stats["molecules_parquet"] = {
            "rows": int(len(dfm)),
            "columns": {c: str(t) for c, t in dfm.dtypes.items()},
            "split_counts": dfm["split"].value_counts(dropna=False).to_dict() if "split" in dfm.columns else None,
        }
    if man_pq.is_file():
        dfp = pd.read_parquet(man_pq)
        staged_stats["manifest_parquet"] = {
            "rows": int(len(dfp)),
            "columns": {c: str(t) for c, t in dfp.dtypes.items()},
            "split_counts": dfp["split"].value_counts(dropna=False).to_dict() if "split" in dfp.columns else None,
            "source_counts": dfp["source"].value_counts(dropna=False).head(30).to_dict() if "source" in dfp.columns else None,
        }
    if val_npz.is_file():
        z = np.load(val_npz)
        staged_stats["validation_candidates_npz"] = {
            k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype)} for k in z.files
        }
    report["staged_aggregates"] = staged_stats

    # Aggregate-only metadata stats of competition train.parquet (no peak arrays read, no raw rows exported)
    train_hits = sorted(INPUT.rglob("train.parquet"))
    if train_hits:
        tp = train_hits[0]
        pf = pq.ParquetFile(tp)
        schema = {f.name: str(f.type) for f in pf.schema_arrow}
        meta_cols = [c for c in ("ingest_lib", "adduct", "ionization_mode", "instrument_type", "inchikey14", "molecular_formula", "precursor_mz", "collision_energy_ev") if c in schema]
        print("Reading train.parquet metadata columns:", meta_cols, flush=True)
        tdf = pd.read_parquet(tp, columns=meta_cols)
        ce_nonnull = int(tdf["collision_energy_ev"].notna().sum()) if "collision_energy_ev" in tdf.columns else None
        mol_counts = tdf["inchikey14"].value_counts() if "inchikey14" in tdf.columns else None
        report["competition_train_summary"] = {
            "num_rows": int(pf.metadata.num_rows),
            "num_row_groups": int(pf.metadata.num_row_groups),
            "schema": schema,
            "unique_inchikey14": int(tdf["inchikey14"].nunique()) if "inchikey14" in tdf.columns else None,
            "unique_molecular_formula": int(tdf["molecular_formula"].nunique()) if "molecular_formula" in tdf.columns else None,
            "ingest_lib_counts": {str(k): int(v) for k, v in tdf["ingest_lib"].value_counts(dropna=False).items()} if "ingest_lib" in tdf.columns else None,
            "ingest_lib_unique_ik14": {str(k): int(v) for k, v in tdf.groupby("ingest_lib", dropna=False)["inchikey14"].nunique().items()} if "ingest_lib" in tdf.columns and "inchikey14" in tdf.columns else None,
            "adduct_counts": {str(k): int(v) for k, v in tdf["adduct"].value_counts(dropna=False).head(30).items()} if "adduct" in tdf.columns else None,
            "ionization_mode_counts": {str(k): int(v) for k, v in tdf["ionization_mode"].value_counts(dropna=False).items()} if "ionization_mode" in tdf.columns else None,
            "instrument_type_counts": {str(k): int(v) for k, v in tdf["instrument_type"].value_counts(dropna=False).head(30).items()} if "instrument_type" in tdf.columns else None,
            "precursor_mz_quantiles": {str(q): float(v) for q, v in tdf["precursor_mz"].quantile([0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0]).items()} if "precursor_mz" in tdf.columns else None,
            "ce_nonnull_rows": ce_nonnull,
            "spectra_per_ik14_quantiles": {str(q): float(v) for q, v in mol_counts.quantile([0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]).items()} if mol_counts is not None else None,
        }

    report["elapsed_s"] = round(time.time() - T0, 2)
    out_path = OUT / "c1_audit_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str))
    print("C1_AUDIT_DONE", out_path.stat().st_size, "bytes in", report["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
