"""Colab / Local-GPU Runner for Scorer v91:
  --mode benchmark : Strict zero-leak head-to-head comparison (v90 train-only control vs v91 3-source NL dual-stream
                     + v90/v91 ensemble) on BOTH train_panel (2,000 mols) and cross_instr_panel (MassBank/QTOF/Orbitrap).
  --mode full      : 100% 3-source permitted open-corpus production training (Stage-1 holdout + Stage-2 full EMA refit)
                     producing drop-in casmi_spectrum_model_v90/ bundle + sha256.json + WRAPPER_RELOAD_OK.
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

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import prepare_v91  # noqa: E402


def _auto_upload_kaggle_dataset(out_dir: Path, dataset_slug: str, note: str):
    """Push verified private bundle directly to Kaggle dataset using in-memory KAGGLE_UPLOAD_TOKEN."""
    tok = os.environ.get("KAGGLE_UPLOAD_TOKEN", "").strip()
    if not tok or not dataset_slug:
        return
    owner, slug = dataset_slug.split("/", 1)
    stage = out_dir.parent / f"_upload_stage_{slug}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and not p.name.endswith(".tmp"):
            shutil.copy2(p, stage / p.name)
    # Ensure final_model.pt always exists even on Stage-1 interim backup
    if not (stage / "final_model.pt").is_file() and (stage / "best_validation_model.pt").is_file():
        shutil.copy2(stage / "best_validation_model.pt", stage / "final_model.pt")
    meta = {
        "title": slug,
        "id": f"{owner}/{slug}",
        "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    env = dict(os.environ, KAGGLE_API_TOKEN=tok)
    env.pop("KAGGLE_UPLOAD_TOKEN", None)
    # Check if dataset already exists -> version, else create
    chk = subprocess.run(["kaggle", "datasets", "status", f"{owner}/{slug}"], env=env, capture_output=True, text=True)
    if chk.returncode == 0 and "ready" in chk.stdout.lower():
        cmd = ["kaggle", "datasets", "version", "-p", str(stage), "-m", note, "--dir-mode", "zip"]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "zip"]
    print(f"[upload] Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(f"[upload] rc={res.returncode} out={res.stdout[-400:].strip()} err={res.stderr[-300:].strip()}", flush=True)
    shutil.rmtree(stage, ignore_errors=True)


def _z(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean()) / (x.std() or 1.0)


def _sha256_manifest(root: Path) -> dict[str, dict]:
    manifest = {}
    for p in sorted(root.iterdir()):
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            manifest[p.name] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    return manifest


def _base_v91_cfg(args) -> dict:
    train_hits = sorted(args.data_root.rglob("train.parquet"))
    assert len(train_hits) >= 1, f"train.parquet not found under {args.data_root}"
    return {
        "model_version": "v90",
        "arch_version": "v91",
        "variant_name": args.variant_name,
        "zero_leak_exclude": bool(args.mode == "benchmark"),
        "include_massbank": True,
        "include_gnps": True,
        "seed": int(args.seed),
        "train_path": str(train_hits[0]),
        "input_root": str(args.data_root),
        "work": str(args.work_dir),
        "output": str(args.out_dir),
        "mol_cache_dir": None if args.no_mol_cache else (str(args.mol_cache_dir) if args.mol_cache_dir else None),
        "prep_workers": min(12, os.cpu_count() or 4),
        "max_peaks": 128,
        "min_peaks": 3,
        "width": 384,
        "nl_width": 256,
        "heads": 8,
        "nl_heads": 8,
        "layers": 4,
        "nl_layers": 2,
        "embedding": 384,
        "mol_width": 512,
        "cross_dim": 256,
        "n_freq": 16,
        "dropout": 0.10,
        "mol_dropout": 0.15,
        "batch_size": int(args.batch_size),
        "hard_negatives": int(args.hard_negatives),
        "same_formula_neg_cap": int(args.same_formula_neg_cap),
        "np_sample_weight": 2.0,
        "gnps_mpx_weight": 0.65,
        "qtof_orbi_np_boost": 1.35,
        "epochs": int(args.epochs),
        "refit_epochs": int(args.refit_epochs),
        "steps_per_epoch": int(args.steps_per_epoch),
        "warmup_epochs": 4,
        "lr": float(args.lr),
        "min_lr": 1e-5,
        "weight_decay": 0.02,
        "ema_decay": 0.996,
        "val_fraction": float(args.val_fraction),
        "val_cross_select_weight": float(args.val_cross_select_weight),
        "val_candidates": 256,
        "max_validation_molecules": 2000,
        "val_every": int(args.val_every),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("benchmark", "full"), required=True)
    p.add_argument("--data-root", type=Path, default=Path("/content/v91_data"))
    p.add_argument("--mol-cache-dir", type=Path, default=Path("/content/v91_mol_cache"))
    p.add_argument("--no-mol-cache", action="store_true", default=False)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--variant-name", default="v91-nl-open")
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hard-negatives", type=int, default=36)
    p.add_argument("--same-formula-neg-cap", type=int, default=22)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--refit-epochs", type=int, default=0)
    p.add_argument("--stage2-mode", choices=("none", "warm_polish", "full_refit"), default="none")
    p.add_argument("--polish-lr", type=float, default=8e-5)
    p.add_argument("--steps-per-epoch", type=int, default=500)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--val-every", type=int, default=4)
    p.add_argument("--val-fraction", type=float, default=0.08)
    p.add_argument("--val-cross-select-weight", type=float, default=0.40)
    p.add_argument("--skip-prep-if-exists", action="store_true", default=False)
    p.add_argument("--max-hours", type=float, default=3.5)
    p.add_argument("--holdout-frac", type=float, default=1.0)
    p.add_argument("--auto-upload-dataset", default="")
    args = p.parse_args()

    t0 = time.time()
    t0_mono = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _base_v91_cfg(args)

    # Copy drop-in runtime modules to output directory BEFORE CUDA init
    for src_name, dst_names in [
        ("features_v90.py", ("features_v90.py", "features.py")),
        ("model_v90.py", ("model_v90.py", "model.py")),
        ("inference_v90.py", ("inference_v90.py", "inference.py")),
    ]:
        for dn in dst_names:
            shutil.copy2(HERE / src_name, args.out_dir / dn)
    (args.out_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # Fork-safe RDKit data preparation BEFORE importing torch/CUDA!
    audit_path = args.work_dir / "data_audit.json"
    if args.skip_prep_if_exists and audit_path.is_file() and (args.work_dir / "peaks_raw.bin").is_file():
        audit = json.loads(audit_path.read_text())
        print("[run] Reusing existing prepared data in", args.work_dir, flush=True)
    else:
        audit = prepare_v91.prepare_v91(cfg)
    shutil.copy2(args.work_dir / "data_audit.json", args.out_dir / "data_audit.json")

    import torch
    import train_v91
    from inference_v90 import ScorerV90

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    use_amp, amp_dtype, use_scaler = train_v91.get_amp_config(device)
    print(
        f"[run] GPU={torch.cuda.get_device_name(0)} | torch={torch.__version__} | "
        f"amp={use_amp} dtype={amp_dtype} scaler={use_scaler}",
        flush=True,
    )

    data = train_v91.PreparedDatasetV91(args.work_dir, max_peaks=cfg["max_peaks"])
    train_panel, cross_panel = train_v91.build_val_panels_v91(data, cfg)
    print(
        f"[run] Val panels: train_panel={len(train_panel)} (NP={sum(v['is_np'] for v in train_panel.values())}), "
        f"cross_panel={len(cross_panel)} (MB={sum(v['is_massbank'] for v in cross_panel.values())}, "
        f"QTOF={sum(v['has_qtof'] for v in cross_panel.values())}, "
        f"Orbi={sum(v['has_orbitrap'] for v in cross_panel.values())})",
        flush=True,
    )

    if args.mode == "benchmark":
        # Arm A: Exact v90 control trained ONLY on train.parquet of identical zero-leak split
        cfg_v90 = dict(cfg)
        cfg_v90.update(arch_version="v90", variant_name="v90-control-trainonly", layers=5, seed=20261201)
        m_a = train_v91.SpectrumCandidateModelV90(cfg_v90)
        p_a = sum(p.numel() for p in m_a.parameters())
        del m_a
        print(f"=== BENCHMARK ARM A: v90 control (train.parquet only, params={p_a:,}, {args.epochs} ep x {args.steps_per_epoch} steps) ===", flush=True)
        t_a = time.time()
        v90_res, v90_tr_sc, v90_cr_sc = train_v91.train_stage(
            data, cfg_v90, args.out_dir, device,
            refit=False, train_only_source=True,
            val_train_panel=train_panel, val_cross_panel=cross_panel,
            epochs=args.epochs, ckpt_prefix="v90ctrl",
        )
        t_a_s = round(time.time() - t_a, 2)
        print(f"ARM A DONE in {t_a_s}s | train_mrr={v90_res['best_val_train_mrr25']} | cross_mrr={v90_res['best_val_cross_mrr25']}", flush=True)

        # Arm B: Scorer v91 (Dual-Stream Neutral-Loss + 3-source open corpus)
        m_b = train_v91.SpectrumCandidateModelV90(cfg)
        p_b = sum(p.numel() for p in m_b.parameters())
        del m_b
        print(f"=== BENCHMARK ARM B: Scorer v91 (3-source open corpus, params={p_b:,}, {args.epochs} ep x {args.steps_per_epoch} steps) ===", flush=True)
        t_b = time.time()
        v91_res, v91_tr_sc, v91_cr_sc = train_v91.train_stage(
            data, cfg, args.out_dir, device,
            refit=False, train_only_source=False,
            val_train_panel=train_panel, val_cross_panel=cross_panel,
            epochs=args.epochs, ckpt_prefix="",
        )
        t_b_s = round(time.time() - t_b, 2)
        print(f"ARM B DONE in {t_b_s}s | train_mrr={v91_res['best_val_train_mrr25']} | cross_mrr={v91_res['best_val_cross_mrr25']}", flush=True)

        # Ensemble evaluation on BOTH panels!
        ens_train, ens_cross = {}, {}
        for w91 in (0.35, 0.50, 0.65):
            tr_map = {i: (1.0 - w91) * _z(v90_tr_sc[i]) + w91 * _z(v91_tr_sc[i]) for i in train_panel}
            cr_map = {i: (1.0 - w91) * _z(v90_cr_sc[i]) + w91 * _z(v91_cr_sc[i]) for i in cross_panel}
            ens_train[f"w91_{w91:.2f}"] = train_v91.summarize_panel_scores(train_panel, tr_map, cross_mode=False)
            ens_cross[f"w91_{w91:.2f}"] = train_v91.summarize_panel_scores(cross_panel, cr_map, cross_mode=True)

        latency = train_v91.benchmark_inference_latency(cfg, args.out_dir / "best_validation_model.pt", data)
        # Verify wrapper reload!
        _s = ScorerV90(args.out_dir, checkpoint="best_validation_model.pt", device="cuda")
        del _s

        summary = {
            "status": "BENCHMARK_COMPLETE",
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_total_s": round(time.time() - t0, 2),
            "data_audit": audit,
            "v90_control": {"n_params": p_a, "elapsed_s": t_a_s, **v90_res},
            "v91_open_nl": {"n_params": p_b, "elapsed_s": t_b_s, **v91_res},
            "delta_v91_minus_v90_train_panel": {
                k: round(v91_res["best_train_metrics"][k]["mrr25"] - v90_res["best_train_metrics"][k]["mrr25"], 6)
                for k in v90_res["best_train_metrics"]
                if v90_res["best_train_metrics"][k]["mrr25"] is not None
            },
            "delta_v91_minus_v90_cross_panel": {
                k: round(v91_res["best_cross_metrics"][k]["mrr25"] - v90_res["best_cross_metrics"][k]["mrr25"], 6)
                for k in v90_res["best_cross_metrics"]
                if v90_res["best_cross_metrics"][k]["mrr25"] is not None
            },
            "ensemble_v90_v91_train_panel": ens_train,
            "ensemble_v90_v91_cross_panel": ens_cross,
            "inference_latency": latency,
        }
        (args.out_dir / "benchmark_result.json").write_text(json.dumps(summary, indent=2) + "\n")
        if args.auto_upload_dataset:
            _auto_upload_kaggle_dataset(args.out_dir, args.auto_upload_dataset, "Scorer v91 zero-leak benchmark result")
        print("BENCHMARK_SUMMARY_JSON:", json.dumps({
            "v90_train_overall": v90_res["best_train_metrics"]["overall"]["mrr25"],
            "v91_train_overall": v91_res["best_train_metrics"]["overall"]["mrr25"],
            "ens50_train_overall": ens_train["w91_0.50"]["overall"]["mrr25"],
            "v90_train_np": v90_res["best_train_metrics"]["natural_product"]["mrr25"],
            "v91_train_np": v91_res["best_train_metrics"]["natural_product"]["mrr25"],
            "ens50_train_np": ens_train["w91_0.50"]["natural_product"]["mrr25"],
            "v90_cross_overall": v90_res["best_cross_metrics"]["overall"]["mrr25"],
            "v91_cross_overall": v91_res["best_cross_metrics"]["overall"]["mrr25"],
            "ens50_cross_overall": ens_cross["w91_0.50"]["overall"]["mrr25"],
            "v90_mb": v90_res["best_cross_metrics"]["massbank_ms2"]["mrr25"],
            "v91_mb": v91_res["best_cross_metrics"]["massbank_ms2"]["mrr25"],
            "v90_qtof": v90_res["best_cross_metrics"]["qtof"]["mrr25"],
            "v91_qtof": v91_res["best_cross_metrics"]["qtof"]["mrr25"],
            "v90_orbi": v90_res["best_cross_metrics"]["orbitrap"]["mrr25"],
            "v91_orbi": v91_res["best_cross_metrics"]["orbitrap"]["mrr25"],
        }, indent=2), flush=True)
        print("BENCHMARK_ALL_DONE", flush=True)

    else:
        # FULL 3-SOURCE OPEN-CORPUS PRODUCTION TRAINING
        # Anti-overfit policy (Wave-1 postmortem): NO blind from-scratch 65-75 ep Stage-2 refit!
        # Select early-stopped EMA best_validation_model.pt jointly on val_train_panel + val_cross_panel (MassBank/QTOF/Orbitrap).
        _m = train_v91.SpectrumCandidateModelV90(cfg)
        n_params = sum(p.numel() for p in _m.parameters())
        del _m
        print(
            f"=== FULL PROD STAGE 1 (Joint Early-Stop EMA): {args.epochs} ep x {args.steps_per_epoch} steps "
            f"(params={n_params:,}, val_frac={cfg['val_fraction']}, cross_w={cfg['val_cross_select_weight']}) ===",
            flush=True,
        )
        global_deadline = t0_mono + float(args.max_hours) * 3600.0
        holdout_deadline = (
            global_deadline
            if args.stage2_mode == "none"
            else t0_mono + float(args.max_hours) * float(args.holdout_frac) * 3600.0
        )

        holdout_res, _, _ = train_v91.train_stage(
            data, cfg, args.out_dir, device,
            refit=False, train_only_source=False,
            val_train_panel=train_panel, val_cross_panel=cross_panel,
            epochs=args.epochs, deadline=holdout_deadline,
        )
        assert (args.out_dir / "best_validation_model.pt").is_file()
        print("STAGE 1 DONE:", json.dumps({
            "best_epoch": holdout_res["best_epoch"],
            "best_val_train_mrr25": holdout_res["best_val_train_mrr25"],
            "best_val_cross_mrr25": holdout_res["best_val_cross_mrr25"],
        }), flush=True)

        if args.stage2_mode == "none" or int(args.refit_epochs) <= 0:
            shutil.copy2(args.out_dir / "best_validation_model.pt", args.out_dir / "final_model.pt")
            refit_res = {
                "stage2_mode": "none_direct_joint_early_stop_ema",
                "note": "Directly exported joint val_train+val_cross early-stopped EMA best_validation_model.pt as final_model.pt (zero blind Stage-2 refit).",
                "source_epoch": holdout_res["best_epoch"],
                "completed_epochs": 0,
            }
            final_scope = (
                f"3source_permitted_open_corpus_joint_early_stop_ema "
                f"(train_frac={1.0 - float(cfg['val_fraction']):.2f}, joint_cross_w={cfg['val_cross_select_weight']}; "
                f"train.parquet + MassBank-harmonized clean MS2 + GNPS-full zero-NIST; zero NIST, 100% reproducible)"
            )
        else:
            print(f"=== FULL PROD STAGE 2 ({args.stage2_mode}): {args.refit_epochs} ep x {args.steps_per_epoch} steps ===", flush=True)
            cfg_s2 = dict(cfg)
            if args.stage2_mode == "warm_polish":
                cfg_s2["lr"] = float(args.polish_lr)
                cfg_s2["warmup_epochs"] = 1
                cfg_s2["init_from_ckpt"] = str(args.out_dir / "best_validation_model.pt")
            refit_res, _, _ = train_v91.train_stage(
                data, cfg_s2, args.out_dir, device,
                refit=True, train_only_source=False,
                val_train_panel=None, val_cross_panel=None,
                epochs=args.refit_epochs, deadline=global_deadline,
            )
            refit_res["stage2_mode"] = args.stage2_mode
            final_scope = (
                f"full_3source_permitted_open_corpus_{args.stage2_mode} "
                f"(train.parquet + MassBank-harmonized clean MS2 + GNPS-full zero-NIST; zero NIST, 100% reproducible)"
            )
        assert (args.out_dir / "final_model.pt").is_file()

        latency = train_v91.benchmark_inference_latency(cfg, args.out_dir / "final_model.pt", data)
        # Strict weights_only=True reload check on CUDA + CPU via drop-in ScorerV90!
        _s_cuda = ScorerV90(args.out_dir, checkpoint="final_model.pt", device="cuda")
        _s_cpu = ScorerV90(args.out_dir, checkpoint="best_validation_model.pt", device="cpu")
        del _s_cuda, _s_cpu
        print("WRAPPER_RELOAD_OK: final_model.pt (cuda) + best_validation_model.pt (cpu)", flush=True)

        result = {
            "status": "COMPLETE",
            "model_version": "v90",
            "arch_version": "v91",
            "variant_name": cfg["variant_name"],
            "gpu": torch.cuda.get_device_name(0),
            "n_params": int(n_params),
            "zero_leak_exclude": False,
            "stage2_mode": args.stage2_mode,
            "elapsed_total_s": round(time.time() - t0, 2),
            "final_model_scope": final_scope,
            "data_audit": audit,
            "holdout": holdout_res,
            "refit": refit_res,
            "inference_latency": latency,
        }
        (args.out_dir / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")
        sha_manifest = _sha256_manifest(args.out_dir)
        (args.out_dir / "sha256.json").write_text(json.dumps(sha_manifest, indent=2) + "\n")
        print("SHA256_MANIFEST:", json.dumps(sha_manifest, indent=2), flush=True)
        if args.auto_upload_dataset:
            _auto_upload_kaggle_dataset(
                args.out_dir,
                args.auto_upload_dataset,
                f"Scorer v91 open-corpus joint early-stop EMA (ep={holdout_res['best_epoch']}, tr={holdout_res['best_val_train_mrr25']:.4f}, cr={holdout_res['best_val_cross_mrr25']:.4f})",
            )
        print("SCORER_V91_FULL_DONE", flush=True)


if __name__ == "__main__":
    main()
