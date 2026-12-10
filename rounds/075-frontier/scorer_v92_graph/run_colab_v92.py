"""Colab T4 Runner for Scorer v92-GraphSpec (2D Graph GNN + Peak-to-Atom Cross-Attention).

Modes:
  --mode gate1 : 3-source strict zero-leak prep + 1-epoch pilot + latency & wrapper check.
  --mode train : Multi-epoch cosine + EMA training with --resume safety, exporting drop-in
                 ScorerV90 bundle + sha256.json + optional private dataset upload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import prepare_v92  # noqa: E402


def _auto_upload_kaggle_dataset(out_dir: Path, dataset_slug: str, note: str):
    tok = os.environ.get("KAGGLE_UPLOAD_TOKEN", "").strip()
    if not tok or not dataset_slug:
        return
    owner, slug = dataset_slug.split("/", 1)
    stage = out_dir.parent / f"_upload_stage_{slug}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and not p.name.endswith(".tmp") and p.name != "resume_state.pt":
            shutil.copy2(p, stage / p.name)
    if not (stage / "final_model.pt").is_file() and (stage / "best_validation_model.pt").is_file():
        shutil.copy2(stage / "best_validation_model.pt", stage / "final_model.pt")
    meta = {"title": slug, "id": f"{owner}/{slug}", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    env = dict(os.environ, KAGGLE_API_TOKEN=tok)
    env.pop("KAGGLE_UPLOAD_TOKEN", None)
    chk = subprocess.run(["kaggle", "datasets", "status", f"{owner}/{slug}"], env=env, capture_output=True, text=True)
    if chk.returncode == 0 and "ready" in chk.stdout.lower():
        cmd = ["kaggle", "datasets", "version", "-p", str(stage), "-m", note, "--dir-mode", "zip"]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "zip"]
    print(f"[upload] Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(f"[upload] rc={res.returncode} out={res.stdout[-400:].strip()} err={res.stderr[-300:].strip()}", flush=True)
    shutil.rmtree(stage, ignore_errors=True)


def _sha256_manifest(root: Path) -> dict[str, dict]:
    manifest = {}
    for p in sorted(root.iterdir()):
        if p.is_file() and p.name != "resume_state.pt" and not p.name.endswith(".tmp"):
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            manifest[p.name] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    return manifest


def _base_cfg(args) -> dict:
    train_hits = sorted(args.data_root.rglob("train.parquet")) if args.data_root.exists() else []
    if not args.skip_prep_if_exists:
        assert len(train_hits) >= 1, f"train.parquet not found under {args.data_root}"
    return {
        "model_version": "v90",
        "arch_version": "v92_graphspec",
        "variant_name": args.variant_name,
        "zero_leak_exclude": True,
        "require_all_panel_exclusions": bool(args.require_all_panel_exclusions),
        "include_massbank": True,
        "include_gnps": True,
        "seed": int(args.seed),
        "train_path": str(train_hits[0]) if train_hits else "",
        "input_root": str(args.data_root),
        "work": str(args.work_dir),
        "output": str(args.out_dir),
        "mol_cache_dir": None if args.no_mol_cache else str(args.mol_cache_dir),
        "prep_workers": min(12, os.cpu_count() or 4),
        "max_atoms": 96,
        "max_peaks": 128,
        "min_peaks": 3,
        "width": 256,
        "nl_width": 192,
        "heads": 8,
        "nl_heads": 8,
        "layers": 3,
        "nl_layers": 2,
        "gnn_dim": 256,
        "gnn_layers": 4,
        "embedding": 256,
        "cross_dim": 128,
        "cross_heads": 4,
        "p_cross": 48,
        "fp_res_dim": 96,
        "n_freq": 16,
        "dropout": 0.10,
        "mol_dropout": 0.12,
        "batch_size": int(args.batch_size),
        "hard_negatives": int(args.hard_negatives),
        "inbatch_random_negatives": int(args.inbatch_random_negatives),
        "same_formula_neg_cap": int(args.same_formula_neg_cap),
        "np_sample_weight": 2.0,
        "gnps_mpx_weight": 0.65,
        "qtof_orbi_np_boost": 1.35,
        "epochs": int(args.epochs),
        "steps_per_epoch": int(args.steps_per_epoch),
        "warmup_epochs": int(args.warmup_epochs),
        "lr": float(args.lr),
        "min_lr": 1e-5,
        "weight_decay": 0.02,
        "ema_decay": 0.996,
        "val_fraction": 0.08,
        "val_cross_select_weight": 0.40,
        "val_candidates": 256,
        "max_validation_molecules": int(args.max_validation_molecules),
        "val_every": int(args.val_every),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("gate1", "train"), required=True)
    p.add_argument("--data-root", type=Path, default=Path("/content/v92_data"))
    p.add_argument("--mol-cache-dir", type=Path, default=Path("/content/v92_mol_cache"))
    p.add_argument("--no-mol-cache", action="store_true", default=False)
    p.add_argument("--work-dir", type=Path, default=Path("/content/work_v92g"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/out_v92g"))
    p.add_argument("--variant-name", default="v92-graphspec")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hard-negatives", type=int, default=20)
    p.add_argument("--inbatch-random-negatives", type=int, default=20)
    p.add_argument("--same-formula-neg-cap", type=int, default=12)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=400)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--val-every", type=int, default=2)
    p.add_argument("--max-validation-molecules", type=int, default=1500)
    p.add_argument("--skip-prep-if-exists", action="store_true", default=False)
    p.add_argument("--require-all-panel-exclusions", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--init-checkpoint", type=Path)
    p.add_argument("--max-hours", type=float, default=1.4)
    p.add_argument("--auto-upload-dataset", default="")
    args = p.parse_args()
    if args.resume and args.init_checkpoint is not None:
        p.error("--init-checkpoint starts a new optimizer and cannot be used with --resume")

    t0 = time.time()
    t0_mono = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _base_cfg(args)

    for fn in ("features_v90.py", "model_v90.py", "inference_v90.py"):
        shutil.copy2(HERE / fn, args.out_dir / fn)
    (args.out_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    audit_path = args.work_dir / "data_audit.json"
    if args.skip_prep_if_exists and audit_path.is_file() and (args.work_dir / "peaks_raw.bin").is_file():
        audit = json.loads(audit_path.read_text())
        print("[run] Reusing prepared dataset in", args.work_dir, flush=True)
    else:
        audit = prepare_v92.prepare_v92(cfg)
    shutil.copy2(args.work_dir / "data_audit.json", args.out_dir / "data_audit.json")

    import torch
    import train_v92
    from inference_v90 import ScorerV90

    device = torch.device(args.device)
    if device.type == "cuda":
        assert torch.cuda.is_available(), "CUDA GPU required"
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    data = train_v92.PreparedDatasetV92(args.work_dir, max_peaks=cfg["max_peaks"])
    train_panel, cross_panel = train_v92.build_val_panels_v92(data, cfg)
    print(f"[run] Val panels: train_panel={len(train_panel)}, cross_panel={len(cross_panel)}", flush=True)

    _m = train_v92.ScorerV92GraphSpec(cfg)
    n_params = sum(p.numel() for p in _m.parameters())
    del _m
    epochs_run = 1 if args.mode == "gate1" else args.epochs
    deadline = t0_mono + float(args.max_hours) * 3600.0
    print(f"[run] Starting mode={args.mode} params={n_params:,} epochs={epochs_run} steps/ep={args.steps_per_epoch}", flush=True)

    res, _, _ = train_v92.train_stage(
        data, cfg, args.out_dir, device,
        val_train_panel=train_panel, val_cross_panel=cross_panel,
        epochs=epochs_run, deadline=deadline, resume=args.resume, init_checkpoint=args.init_checkpoint,
    )
    assert (args.out_dir / "best_validation_model.pt").is_file()
    latency = train_v92.benchmark_inference_latency(cfg, args.out_dir / "best_validation_model.pt", data)
    for reload_device in ("cuda", "cpu") if device.type == "cuda" else ("cpu",):
        wrapper = ScorerV90(args.out_dir, checkpoint="best_validation_model.pt", device=reload_device)
        del wrapper
    print("WRAPPER_RELOAD_OK", flush=True)

    out_doc = {
        "status": "GATE1_COMPLETE" if args.mode == "gate1" else "TRAIN_COMPLETE",
        "arch_version": "v92_graphspec",
        "device": device.type,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "n_params": int(n_params),
        "elapsed_total_s": round(time.time() - t0, 2),
        "data_audit": audit,
        "training": res,
        "inference_latency": latency,
    }
    if args.init_checkpoint is not None:
        out_doc["init_checkpoint"] = str(args.init_checkpoint)
    (args.out_dir / "training_result.json").write_text(json.dumps(out_doc, indent=2) + "\n")
    sha_manifest = _sha256_manifest(args.out_dir)
    (args.out_dir / "sha256.json").write_text(json.dumps(sha_manifest, indent=2) + "\n")
    if args.auto_upload_dataset and args.mode == "train":
        _auto_upload_kaggle_dataset(
            args.out_dir,
            args.auto_upload_dataset,
            f"Scorer v92-GraphSpec (ep={res['best_epoch']}, tr={res['best_val_train_mrr25']:.4f})",
        )
    print("V92_GRAPHSPEC_RUN_DONE", json.dumps({"best_epoch": res["best_epoch"], "tr": res["best_val_train_mrr25"], "cr": res["best_val_cross_mrr25"], "latency": latency}), flush=True)


if __name__ == "__main__":
    main()
