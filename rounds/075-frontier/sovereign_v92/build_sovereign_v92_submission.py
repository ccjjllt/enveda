"""Build the <560 KB lossless-compressed Sovereign v92 production Kaggle notebook.

Cleanly unifies the three orthogonal compliant branches onto the verified 0.514
bedrock (`enveda-075-unified-ps-vtchk-exp355-smoke.ipynb`) without overwriting
Cell 10 `neural_candidate_features.parquet` / `outsider_neural_features.parquet`,
without modifying Cell 27 `VT_RULE` (`kmax=1, fill=[3,8], strat='notrestpos'`) or
`VT_CFG['NEURAL']` (`[producer_v80 0.125, x1full 0.375, ours_v80 0.15]`), and
without diluting Cell 29 `0.50 * ICE + 0.50 * GL`:

  - Branch Alpha (`V66AG` + `E180X 1.1` + `dennis6886`):
      * `--enable-e180x11` (Cell 26): E180X 1.1 common-compound exemption + solo-lib Tier A.
      * `--enable-analog` (Cell 26b): Biotransformation analog dump (`analog_cands.json`,
        smoke-capped to 12 active molecules + skips enveda-np-examples check).
      * `--enable-vt-agree` (Cell 27 tail): VT x Analog agreement replay (`AGREE_W=0.5`).
      * `--enable-tail-restore` (Cell 27 tail): `dennis6886` `vt_tail_restore(cutoff=4)`.
  - Branch Beta (`Exp375/378/382`):
      * `--enable-nlc` (Cell 26b): Exact-structure labile-bond neutral-loss consistency (R2-25).
      * `--enable-h1n1` (Cell 29a): H1N1 bounded shortlist evidence reranker (`formula_consensus`).
      * Cell 29b: Forward MS/MS Isomer Fusion v2 (`ICEGL_GL_POLICY='H1N1'|'N1'|'AS355'`,
        strict 0.50*ICE + 0.50*GL, 8.75h `_fw_budget` session guard, RDKit 2025.3.6 preseed,
        optional `--enable-d2c` all-negative uncovered fallback).
      * `--enable-sdr` (Cell 29c): SDR scorer disagreement reranker (Rank 1 locked, R2-25).
  - Branch Gamma (Our 100% compliant 4-core PS + VTchk + v80 + F1 Bayes):
      * Locked 4-core online PS + VTchk + `popwenman/casmi26-scorer-train-v80/1`.
      * `--enable-xfm-bayes` (Cell 29c): F1 `arm2c_xfm_tanh2_r1m2` cross-formula Bayesian
        reranker (`library_max < 0.80` & non-`apex_hit`, reusing `v1+v80` or incremental GPU
        scoring with `--xfm-scorer-ref` / `--xfm-scorer-ckpt`).

Strict build-time gates:
  - ZERO occurrences of `bgunshui`, `scorer-v2-model`, `vtpid`, `nakhun`, `prvsiyan`
    in ANY cell (code or markdown) or metadata source.
  - All code cells pass `compile()`.
  - Output `.ipynb` strictly `< 560,000` bytes.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import lzma
import math
import zlib
from hashlib import sha256
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
V90_DIR = FRONTIER / "scorer_v90"
MULTI_ADDUCT = FRONTIER / "multi_adduct"

FROZEN_RAW_SHA256 = "d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88"
PRODUCER_V80_SHA256 = "c08d2101154d057890de088be63834eb622468892a3b842512fdc5a65e02ff46"
DEFAULT_BASE_NB = Path("/private/tmp/subC2_unified_ref/enveda-075-unified-ps-vtchk-exp355-smoke.ipynb")
DEFAULT_BASE_META = Path("/private/tmp/subC2_unified_ref/kernel-metadata.json")
MAX_NOTEBOOK_BYTES = 560_000

BANNED_TOKENS = ("bgunshui", "scorer-v2-model", "vtpid", "nakhun", "prvsiyan")


def _replace_once(text: str, old: str, new: str, label: str = "") -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise ValueError(f"Expected 1 occurrence for {label or old[:60]!r}, found {cnt}")
    return text.replace(old, new, 1)


def _z_b64(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def _pack_module_file(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    compile(raw, path.name, "exec")
    return _z_b64(raw), sha256(raw).hexdigest()


def _make_code_cell(src: str, cell_id: str) -> dict[str, Any]:
    compile(src, cell_id, "exec")
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": src,
    }


def _make_md_cell(src: str, cell_id: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": src,
    }


def _compress_cell7(src: str) -> tuple[str, dict[str, Any]]:
    tree = ast.parse(src)
    modules = {}
    frozen_b64 = module_sha256 = model_pins = frozen_sha256 = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            tgt = ast.get_source_segment(src, stmt.targets[0])
            if tgt and tgt.startswith("MODULES["):
                key = ast.literal_eval(stmt.targets[0].slice)
                modules[key] = ast.literal_eval(stmt.value)
            elif tgt == "FROZEN_B64":
                frozen_b64 = ast.literal_eval(stmt.value)
            elif tgt == "MODULE_SHA256":
                module_sha256 = ast.literal_eval(stmt.value)
            elif tgt == "MODEL_PINS":
                model_pins = ast.literal_eval(stmt.value)
            elif tgt == "FROZEN_SHA256":
                frozen_sha256 = ast.literal_eval(stmt.value)
    if not modules or frozen_b64 is None or module_sha256 is None or model_pins is None or frozen_sha256 is None:
        raise ValueError("Cell 7 missing required assignments")

    frozen_raw = base64.b64decode(frozen_b64, validate=True)
    actual_sha = sha256(frozen_raw).hexdigest()
    if actual_sha != FROZEN_RAW_SHA256 or frozen_sha256 != FROZEN_RAW_SHA256:
        raise ValueError(f"FROZEN_B64 SHA256 mismatch: {actual_sha} vs {FROZEN_RAW_SHA256}")

    frozen_lzma_b64 = base64.b64encode(lzma.compress(frozen_raw, preset=9)).decode("ascii")
    rt_raw = lzma.decompress(base64.b64decode(frozen_lzma_b64))
    assert rt_raw == frozen_raw and sha256(rt_raw).hexdigest() == FROZEN_RAW_SHA256

    mods_json = json.dumps(modules, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    mods_sha = sha256(mods_json).hexdigest()
    mods_lzma_b64 = base64.b64encode(lzma.compress(mods_json, preset=9)).decode("ascii")
    assert json.loads(lzma.decompress(base64.b64decode(mods_lzma_b64)).decode("utf-8")) == modules

    new_src = (
        "# -- Pinned sources (Sovereign v92 lossless lzma-compressed, byte-exact SHA256 verified) --\n"
        "import base64 as _c7_b64, hashlib as _c7_hl, json as _c7_json, lzma as _c7_lz\n"
        f"MODULE_SHA256 = {module_sha256!r}\n"
        f"MODEL_PINS = {model_pins!r}\n"
        f"FROZEN_SHA256 = {frozen_sha256!r}\n"
        f"MODULES_LZMA_B64 = {mods_lzma_b64!r}\n"
        f"FROZEN_LZMA_B64 = {frozen_lzma_b64!r}\n"
        "_c7_mods_raw = _c7_lz.decompress(_c7_b64.b64decode(MODULES_LZMA_B64))\n"
        f"assert _c7_hl.sha256(_c7_mods_raw).hexdigest() == {mods_sha!r}, 'MODULES SHA256 mismatch'\n"
        "MODULES = _c7_json.loads(_c7_mods_raw.decode('utf-8'))\n"
        "_c7_frozen_raw = _c7_lz.decompress(_c7_b64.b64decode(FROZEN_LZMA_B64))\n"
        "_c7_frozen_sha = _c7_hl.sha256(_c7_frozen_raw).hexdigest()\n"
        f"assert _c7_frozen_sha == {FROZEN_RAW_SHA256!r}, f'FROZEN_B64 SHA256 mismatch: {{_c7_frozen_sha}}'\n"
        "FROZEN_B64 = _c7_b64.b64encode(_c7_frozen_raw).decode('ascii')\n"
        "globals().setdefault('_UNIFIED_META', {})['frozen_b64_sha256'] = _c7_frozen_sha\n"
        "globals()['_UNIFIED_META']['frozen_b64_bytes'] = len(_c7_frozen_raw)\n"
        "print(f'{len(MODULES)} modules and pinned pipeline restored & SHA256-verified ({len(_c7_frozen_raw)/1e6:.2f} MB, sha={_c7_frozen_sha[:12]})', flush=True)\n"
    )
    compile(new_src, "compressed_cell7", "exec")
    return new_src, {
        "orig_chars": len(src),
        "new_chars": len(new_src),
        "saved_chars": len(src) - len(new_src),
        "frozen_raw_sha256": actual_sha,
        "modules_count": len(modules),
    }


def _compress_string_assigns(src: str, var_names: tuple[str, ...], cell_label: str) -> tuple[str, int]:
    tree = ast.parse(src)
    out = src
    saved = 0
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in var_names and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                seg = ast.get_source_segment(src, stmt)
                val = stmt.value.value
                zb = _z_b64(val.encode("utf-8"))
                repl = f"import base64 as _z_b64, zlib as _z_zl; {name} = _z_zl.decompress(_z_b64.b64decode({zb!r})).decode('utf-8')"
                if len(repl) < len(seg):
                    assert zlib.decompress(base64.b64decode(zb)).decode("utf-8") == val
                    out = _replace_once(out, seg, repl, f"{cell_label}:{name}")
                    saved += len(seg) - len(repl)
    compile(out, cell_label, "exec")
    return out, saved


def _compress_cell16(src: str) -> tuple[str, int]:
    out, saved = _compress_string_assigns(src, ("_RR8_FEATURES", "_RR8_OVERLAY"), "cell16")
    tree = ast.parse(out)
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id == "_RR8_MODEL_Z" and isinstance(stmt.value, ast.Constant):
                seg = ast.get_source_segment(out, stmt)
                raw_txt = zlib.decompress(base64.b64decode(stmt.value.value))
                lz_b64 = base64.b64encode(lzma.compress(raw_txt, preset=9)).decode("ascii")
                assert lzma.decompress(base64.b64decode(lz_b64)) == raw_txt
                repl = f"_RR8_MODEL_LZMA = {lz_b64!r}"
                out = _replace_once(out, seg, repl, "cell16:_RR8_MODEL_Z")
                old_dec = "_rr8_txt = zlib.decompress(base64.b64decode(_RR8_MODEL_Z)).decode()"
                new_dec = "import lzma as _rr8_lz; _rr8_txt = _rr8_lz.decompress(base64.b64decode(_RR8_MODEL_LZMA)).decode()"
                out = _replace_once(out, old_dec, new_dec, "cell16:_rr8_txt decode")
                saved += len(seg) - len(repl) - (len(new_dec) - len(old_dec))
                break
    compile(out, "compressed_cell16", "exec")
    return out, saved


def _wrap_pure_code_cell_zlib(src: str, cell_label: str) -> tuple[str, int]:
    compile(src, f"{cell_label}_raw", "exec")
    raw = src.encode("utf-8")
    digest = sha256(raw).hexdigest()
    zb = _z_b64(raw)
    wrapped = (
        f"# {cell_label} (lossless zlib-packed, SHA256={digest[:12]})\n"
        f"import base64 as _wb64, hashlib as _whl, zlib as _wzl\n"
        f"_wraw = _wzl.decompress(_wb64.b64decode({zb!r}))\n"
        f"assert _whl.sha256(_wraw).hexdigest() == {digest!r}\n"
        f"exec(compile(_wraw.decode('utf-8'), {cell_label!r}, 'exec'), globals())\n"
    )
    compile(wrapped, f"{cell_label}_wrapped", "exec")
    return wrapped, len(src) - len(wrapped)


def _patch_cell3(src: str, commit_mode: str, cfg: dict[str, Any]) -> str:
    out = src
    if "COMMIT_MODE = 'fast'" in out:
        out = out.replace("COMMIT_MODE = 'fast'", f"COMMIT_MODE = {commit_mode!r}", 1)
    elif "COMMIT_MODE = 'smoke'" in out:
        out = out.replace("COMMIT_MODE = 'smoke'", f"COMMIT_MODE = {commit_mode!r}", 1)
    else:
        raise ValueError("Cell 3 missing COMMIT_MODE")
    out += (
        "\n# -- Sovereign v92 Production Switches --\n"
        f"SOVEREIGN_V92_CFG = {cfg!r}\n"
        "globals().setdefault('_UNIFIED_META', {})['sovereign_v92_cfg'] = SOVEREIGN_V92_CFG\n"
    )
    compile(out, "patched_cell3", "exec")
    return out


def _patch_cell10_clean_only(src: str) -> str:
    """Keep Cell 10 neural_candidate_features & outsider_neural_features 100% untouched (0.50*v1 + 0.50*v80);
    only clean forbidden literal filter strings and pin OURS_BUNDLE strictly to scorer-train-v80."""
    old_guard = "        if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):"
    new_guard = (
        "        if any(k in str(_p) for k in ("
        "'casmi-spectrum-model-v1', 'kit_staged', 'scorer-v90', 'v90_benchmark', 'scorer-v91')):"
    )
    out = _replace_once(src, old_guard, new_guard, "Cell 10 _swap_to_ours guard")

    old_hit = "        if (_par / 'config_used.json').is_file() or 'casmi_spectrum_model_ours' in str(_p) or 'scorer-v2-model' in str(_p):"
    new_hit = "        if (_par / 'config_used.json').is_file() or 'casmi_spectrum_model_ours' in str(_p):"
    out = _replace_once(out, old_hit, new_hit, "Cell 10 clean forbidden filter 1")

    old_flt = "    _hits = _own or [h for h in _hits if 'casmi-scorer-x1full' not in str(h) and 'casmi26-scorer-v2-model' not in str(h)]"
    new_flt = "    _hits = _own or [h for h in _hits if 'casmi-scorer-x1full' not in str(h)]"
    out = _replace_once(out, old_flt, new_flt, "Cell 10 clean forbidden filter 2")

    compile(out, "patched_cell10_clean", "exec")
    return out


def _build_cell26_e180x11() -> str:
    mod_z, mod_sha = _pack_module_file(HERE / "e180x_v11.py")
    src = (
        "# ===== E180X 1.1 (synthetic-library demotion + common-compound exemption) =====\n"
        "import base64 as _e11_b64, hashlib as _e11_hl, importlib.util as _e11_iu, json as _e11_json, time as _e11_t, zlib as _e11_zl\n"
        "from pathlib import Path as _e11_P\n"
        f"_E11_Z = {mod_z!r}\n"
        "_e11_raw = _e11_zl.decompress(_e11_b64.b64decode(_E11_Z))\n"
        f"assert _e11_hl.sha256(_e11_raw).hexdigest() == {mod_sha!r}, 'e180x_v11 SHA256 mismatch'\n"
        "_e11_dir = _e11_P('/kaggle/working/sovereign_v92_mods'); _e11_dir.mkdir(parents=True, exist_ok=True)\n"
        "_e11_path = _e11_dir / 'e180x_v11.py'; _e11_path.write_bytes(_e11_raw)\n"
        "_e11_sp = _e11_iu.spec_from_file_location('_sov_e180x_v11', _e11_path)\n"
        "_e11_mod = _e11_iu.module_from_spec(_e11_sp); _e11_sp.loader.exec_module(_e11_mod)\n"
        "if 'ROOT' in globals():\n"
        "    _ex_left = 8.7 * 3600 - (_e11_t.time() - float(globals().get('NB_T0', _e11_t.time())))\n"
        "    if bool(globals().get('PIPELINE_DONE')):\n"
        "        if _ex_left < 240:\n"
        "            print(f'[e180x11] skipped: session time guard, {_ex_left:.0f}s left', flush=True)\n"
        "        else:\n"
        "            _ex_audit = _e11_mod.ex_run(str(ROOT), str(INPUT), True, enabled=True, use_v11=True, cap_s=min(900.0, _ex_left - 120))\n"
        "            globals().setdefault('_UNIFIED_META', {})['e180x_audit'] = _ex_audit\n"
        "            print('[e180x11]', _e11_json.dumps(_ex_audit), flush=True)\n"
    )
    compile(src, "cell26_e180x11", "exec")
    return src


def _build_cell26b_pre_vt(
    enable_nlc: bool,
    nlc_w: float,
    nlc_rank1: bool,
    enable_analog: bool,
    analog_model: str,
    analog_smoke_n: int,
    commit_mode: str,
) -> str:
    lines = [
        "# ===== Cell 26b: Pre-VT Orthogonal Overlays (NLC Neutral-Loss + Biotransformation Analog Dump) =====",
        "import base64 as _c26b_b64, hashlib as _c26b_hl, importlib.util as _c26b_iu, os as _c26b_os, time as _c26b_t, traceback as _c26b_tb, zlib as _c26b_zl",
        "from pathlib import Path as _c26b_P",
        "_c26b_dir = _c26b_P('/kaggle/working/sovereign_v92_mods'); _c26b_dir.mkdir(parents=True, exist_ok=True)",
        "_c26b_rerun = bool(_c26b_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))",
        "_c26b_meta = globals().setdefault('_UNIFIED_META', {})",
        "_c26b_timing = globals().setdefault('_UNIFIED_TIMING', {})",
    ]
    if enable_nlc:
        nlc_z, nlc_sha = _pack_module_file(HERE / "nlc_consistency.py")
        lines.extend([
            f"_NLC_MOD_Z = {nlc_z!r}",
            "_nlc_raw = _c26b_zl.decompress(_c26b_b64.b64decode(_NLC_MOD_Z))",
            f"assert _c26b_hl.sha256(_nlc_raw).hexdigest() == {nlc_sha!r}, 'nlc_consistency SHA256 mismatch'",
            "_nlc_path = _c26b_dir / 'nlc_consistency.py'; _nlc_path.write_bytes(_nlc_raw)",
            "_nlc_sp = _c26b_iu.spec_from_file_location('_sov_nlc', _nlc_path)",
            "_nlc_mod = _c26b_iu.module_from_spec(_nlc_sp); _nlc_sp.loader.exec_module(_nlc_mod)",
            "_t_nlc = _c26b_t.time()",
            "try:",
            f"    _c26b_meta['nlc_report'] = _nlc_mod.apply_nlc(ROOT, COMP, _c26b_rerun, enabled=True, w={float(nlc_w)!r}, rank1={bool(nlc_rank1)!r})",
            "except Exception:",
            "    _c26b_tb.print_exc()",
            "    if not _c26b_rerun:",
            "        raise",
            "    print('[nlc] failed in scoring rerun: submission.csv kept as-is', flush=True)",
            "_c26b_timing['nlc_s'] = round(_c26b_t.time() - _t_nlc, 2)",
        ])
    if enable_analog:
        va_z, va_sha = _pack_module_file(HERE / "vt_analog_agree.py")
        lines.extend([
            f"_VA_MOD_Z = {va_z!r}",
            "_va_raw = _c26b_zl.decompress(_c26b_b64.b64decode(_VA_MOD_Z))",
            f"assert _c26b_hl.sha256(_va_raw).hexdigest() == {va_sha!r}, 'vt_analog_agree SHA256 mismatch'",
            "_va_path = _c26b_dir / 'vt_analog_agree.py'; _va_path.write_bytes(_va_raw)",
            "_va_sp = _c26b_iu.spec_from_file_location('_sov_vt_analog', _va_path)",
            "_va_mod = _c26b_iu.module_from_spec(_va_sp); _va_sp.loader.exec_module(_va_mod)",
            "_t_an = _c26b_t.time()",
            "try:",
            f"    _c26b_meta['analog_dump_audit'] = _va_mod.run_analog_dump(ROOT, COMP, nb_t0=globals().get('NB_T0'), is_rerun=_c26b_rerun, commit_mode={commit_mode!r}, model_name={analog_model!r}, smoke_n={int(analog_smoke_n)!r})",
            "except Exception:",
            "    _c26b_tb.print_exc()",
            "    if not _c26b_rerun:",
            "        raise",
            "    print('[analog] dump failed in scoring rerun: continuing without analog_cands.json', flush=True)",
            "_c26b_timing['analog_dump_s'] = round(_c26b_t.time() - _t_an, 2)",
        ])
    src = "\n".join(lines) + "\n"
    compile(src, "cell26b_pre_vt", "exec")
    return src


def _patch_cell27_post_vt(
    src: str,
    enable_analog: bool,
    enable_vt_agree: bool,
    agree_w: float,
    agree_direct_tau: float,
    enable_tail_restore: bool,
    tail_restore_cutoff: int,
    commit_mode: str = "smoke",
) -> str:
    """Preserve Cell 27 4-core PS + VTchk + popwenman/v80 VT_RULE/VT_CFG 100% verbatim;
    only append optional VT x Analog Agree and/or dennis6886 vt_tail_restore after `_vt_overlay`."""
    # Verify Cell 27 invariants before touching
    assert "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}" in src
    assert PRODUCER_V80_SHA256 in src
    assert "['casmi-scorer-x1full/**/final_model.pt', 0.375]" in src

    if not (enable_vt_agree or enable_tail_restore):
        compile(src, "cell27_untouched", "exec")
        return src

    extra = [
        "\n# ===== Post-VT Branch Alpha Overlays (VT x Analog Agreement / VT Tail Restore) =====",
        "import importlib.util as _pvt_iu",
        "from pathlib import Path as _pvt_P",
        "_pvt_dir = _pvt_P('/kaggle/working/sovereign_v92_mods'); _pvt_dir.mkdir(parents=True, exist_ok=True)",
        "_pvt_path = _pvt_dir / 'vt_analog_agree.py'",
    ]
    if not enable_analog:
        va_z, va_sha = _pack_module_file(HERE / "vt_analog_agree.py")
        extra.extend([
            "import base64 as _pvt_b64, hashlib as _pvt_hl, zlib as _pvt_zl",
            "if not _pvt_path.is_file():",
            f"    _pvt_raw = _pvt_zl.decompress(_pvt_b64.b64decode({va_z!r}))",
            f"    assert _pvt_hl.sha256(_pvt_raw).hexdigest() == {va_sha!r}, 'vt_analog_agree SHA256 mismatch'",
            "    _pvt_path.write_bytes(_pvt_raw)",
        ])
    else:
        extra.append("assert _pvt_path.is_file(), 'Expected vt_analog_agree.py materialized by Cell 26b'")
    extra.extend([
        "_pvt_sp = _pvt_iu.spec_from_file_location('_sov_vt_analog_post', _pvt_path)",
        "_pvt_mod = _pvt_iu.module_from_spec(_pvt_sp); _pvt_sp.loader.exec_module(_pvt_mod)",
    ])
    if enable_vt_agree:
        extra.extend([
            "_t_ag = time.time()",
            "try:",
            f"    _UNIFIED_META['vt_agree_audit'] = _pvt_mod.run_vt_agree(ROOT, VT_RULE, is_rerun=_vt_rerun, agree_w={float(agree_w)!r}, agree_direct_tau={float(agree_direct_tau)!r}, commit_mode={commit_mode!r})",
            "except Exception:",
            "    traceback.print_exc()",
            "    if not _vt_rerun:",
            "        raise",
            "    print('[agree] failed in scoring rerun: existing submission preserved', flush=True)",
            "_UNIFIED_TIMING['vt_agree_s'] = round(time.time() - _t_ag, 2)",
        ])
    if enable_tail_restore:
        extra.extend([
            "_t_tr = time.time()",
            "try:",
            f"    _UNIFIED_META['vt_tail_restore_audit'] = _pvt_mod.run_vt_tail_restore(ROOT, cutoff={int(tail_restore_cutoff)!r}, is_rerun=_vt_rerun)",
            "except Exception:",
            "    traceback.print_exc()",
            "    if not _vt_rerun:",
            "        raise",
            "    print('[tail-restore] failed in scoring rerun: existing submission preserved', flush=True)",
            "_UNIFIED_TIMING['vt_tail_restore_s'] = round(time.time() - _t_tr, 2)",
        ])
    out = src + "\n".join(extra) + "\n"
    compile(out, "patched_cell27", "exec")
    return out


def _build_cell29a_h1n1(mode: str, scale: float, guarded: bool = False, tau_lib: float = 0.80) -> str:
    h_z, h_sha = _pack_module_file(HERE / "h1n1_shortlist.py")
    src = (
        "# ===== Cell 29a: H1N1 Bounded Shortlist Evidence Reranker (runs BEFORE ICE+GL v2) =====\n"
        "import base64 as _h1_b64, hashlib as _h1_hl, importlib.util as _h1_iu, os as _h1_os, time as _h1_t, traceback as _h1_tb, zlib as _h1_zl\n"
        "from pathlib import Path as _h1_P\n"
        "_h1_rerun = bool(_h1_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))\n"
        "_h1_dir = _h1_P('/kaggle/working/sovereign_v92_mods'); _h1_dir.mkdir(parents=True, exist_ok=True)\n"
        f"_h1_raw = _h1_zl.decompress(_h1_b64.b64decode({h_z!r}))\n"
        f"assert _h1_hl.sha256(_h1_raw).hexdigest() == {h_sha!r}, 'h1n1_shortlist SHA256 mismatch'\n"
        "_h1_path = _h1_dir / 'h1n1_shortlist.py'; _h1_path.write_bytes(_h1_raw)\n"
        "_h1_sp = _h1_iu.spec_from_file_location('_sov_h1n1', _h1_path)\n"
        "_h1_mod = _h1_iu.module_from_spec(_h1_sp); _h1_sp.loader.exec_module(_h1_mod)\n"
        "_t_h1 = _h1_t.time()\n"
        "try:\n"
        f"    globals().setdefault('_UNIFIED_META', {{}})['h1n1_diag'] = _h1_mod.apply_overlay({mode!r}, ROOT / 'submission.csv', COMP, INPUT, scale={float(scale)!r}, guarded={bool(guarded)!r}, tau_lib={float(tau_lib)!r})\n"
        "except Exception:\n"
        "    _h1_tb.print_exc()\n"
        "    if not _h1_rerun:\n"
        "        raise\n"
        "    print('[h1n1] failed in scoring rerun: existing submission preserved', flush=True)\n"
        "globals().setdefault('_UNIFIED_TIMING', {})['h1n1_s'] = round(_h1_t.time() - _t_h1, 2)\n"
    )
    compile(src, "cell29a_h1n1", "exec")
    return src


def _build_cell29b_guarded_icegl_v2(
    commit_mode: str,
    gl_policy: str,
    enable_d2c: bool,
    d2c_alpha_neg: float,
) -> str:
    ig_z, ig_sha = _pack_module_file(HERE / "guarded_icegl_v2.py")
    lines = [
        "# ===== Cell 29b: Forward MS/MS Isomer Fusion v2 (Guarded 0.50*ICE + 0.50*GL, H1N1 Proxy Policy) =====",
        "import base64 as _ig_b64, hashlib as _ig_hl, importlib.util as _ig_iu, os as _ig_os, zlib as _ig_zl",
        "from pathlib import Path as _ig_P",
        "_ig_rerun = bool(_ig_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))",
        "_ig_dir = _ig_P('/kaggle/working/sovereign_v92_mods'); _ig_dir.mkdir(parents=True, exist_ok=True)",
        f"_ig_raw = _ig_zl.decompress(_ig_b64.b64decode({ig_z!r}))",
        f"assert _ig_hl.sha256(_ig_raw).hexdigest() == {ig_sha!r}, 'guarded_icegl_v2 SHA256 mismatch'",
        "_ig_path = _ig_dir / 'guarded_icegl_v2.py'; _ig_path.write_bytes(_ig_raw)",
        "_ig_sp = _ig_iu.spec_from_file_location('_sov_icegl2', _ig_path)",
        "_ig_mod = _ig_iu.module_from_spec(_ig_sp); _ig_sp.loader.exec_module(_ig_mod)",
        "_d2c_mod_path = None",
    ]
    if enable_d2c:
        d2c_z, d2c_sha = _pack_module_file(MULTI_ADDUCT / "production_multi_adduct_interface.py")
        lines.extend([
            f"_d2c_raw = _ig_zl.decompress(_ig_b64.b64decode({d2c_z!r}))",
            f"assert _ig_hl.sha256(_d2c_raw).hexdigest() == {d2c_sha!r}, 'd2c SHA256 mismatch'",
            "_d2c_mod_path = _ig_dir / 'production_multi_adduct_interface.py'",
            "_d2c_mod_path.write_bytes(_d2c_raw)",
        ])
    lines.append(
        f"_FW_REPORT = _ig_mod.run_guarded_icegl_v2("
        f"ROOT, nb_t0=globals().get('NB_T0'), is_rerun=_ig_rerun, commit_mode={commit_mode!r}, "
        f"gl_policy={gl_policy!r}, enable_d2c={bool(enable_d2c)!r}, d2c_alpha_neg={float(d2c_alpha_neg)!r}, "
        f"d2c_mod_path=_d2c_mod_path, unified_meta=globals().setdefault('_UNIFIED_META', {{}}), "
        f"unified_timing=globals().setdefault('_UNIFIED_TIMING', {{}}))"
    )
    src = "\n".join(lines) + "\n"
    compile(src, "cell29b_guarded_icegl_v2", "exec")
    return src


def _build_cell29c_terminal(
    enable_sdr: bool,
    sdr_lam: float,
    sdr_blend: float,
    sdr_max_shift: int,
    enable_xfm_bayes: bool,
    xfm_scorer_ref: str | None,
    xfm_scorer_ckpt: str,
    xfm_r1_margin: float,
    xfm_tau_lib: float,
    xfm_scorer2_ref: str | None = None,
    xfm_scorer2_ckpt: str = "best_validation_model.pt",
    xfm_eta: float = 0.0,
    xfm_rho: float = 0.0,
    xfm_beta_iso: float = 0.0,
    xfm_rho_iso: float = 0.0,
    xfm_alpha_glob: float = 1.0,
    xfm_w_gl_iso: float = 0.50,
    xfm_r1_margin_iso: float | None = None,
    xfm_iso_prior: str = "hp",
    xfm_rho_frag: float = 0.0,
    xfm_gamma_frag: float = 0.0,
    xfm_frag_kind: str = "stein",
    xfm_frag_uncov_only: bool = False,
    xfm_enable_cond_dp: bool = False,
    xfm_dp_eta_same: float = 1.0,
    xfm_dp_tau_new: float = 1.5,
    xfm_iso_r1_lock: bool = False,
) -> str:
    lines = [
        "# ===== Cell 29c: Terminal Post-ICE+GL Overlays (SDR Rank 2-25 + F1 Cross-Formula Bayes) =====",
        "import base64 as _c29c_b64, hashlib as _c29c_hl, importlib.util as _c29c_iu, math as _c29c_m, os as _c29c_os, time as _c29c_t, traceback as _c29c_tb, zlib as _c29c_zl",
        "from pathlib import Path as _c29c_P",
        "_c29c_rerun = bool(_c29c_os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))",
        "_c29c_dir = _c29c_P('/kaggle/working/sovereign_v92_mods'); _c29c_dir.mkdir(parents=True, exist_ok=True)",
        "_c29c_meta = globals().setdefault('_UNIFIED_META', {})",
        "_c29c_timing = globals().setdefault('_UNIFIED_TIMING', {})",
    ]
    if enable_sdr:
        sdr_z, sdr_sha = _pack_module_file(HERE / "sdr_disagreement.py")
        lines.extend([
            f"_sdr_raw = _c29c_zl.decompress(_c29c_b64.b64decode({sdr_z!r}))",
            f"assert _c29c_hl.sha256(_sdr_raw).hexdigest() == {sdr_sha!r}, 'sdr_disagreement SHA256 mismatch'",
            "_sdr_path = _c29c_dir / 'sdr_disagreement.py'; _sdr_path.write_bytes(_sdr_raw)",
            "_sdr_sp = _c29c_iu.spec_from_file_location('_sov_sdr', _sdr_path)",
            "_sdr_mod = _c29c_iu.module_from_spec(_sdr_sp); _sdr_sp.loader.exec_module(_sdr_mod)",
            "_t_sdr = _c29c_t.time()",
            "try:",
            f"    _c29c_meta['sdr_audit'] = _sdr_mod.run_sdr(ROOT, str(PUB_BUNDLE), str(OURS_BUNDLE), run_pipeline=bool(globals().get('RUN_PIPELINE', False)), pipeline_done=bool(globals().get('PIPELINE_DONE', False)), enabled=True, lam={float(sdr_lam)!r}, blend={float(sdr_blend)!r}, max_shift={int(sdr_max_shift)!r}, is_rerun=_c29c_rerun)",
            "except Exception:",
            "    _c29c_tb.print_exc()",
            "    if not _c29c_rerun:",
            "        raise",
            "    print('[SDR] failed in scoring rerun: original submission preserved', flush=True)",
            "_c29c_timing['sdr_s'] = round(_c29c_t.time() - _t_sdr, 2)",
        ])
    if enable_xfm_bayes:
        if float(xfm_rho_frag) != 0.0 or float(xfm_gamma_frag) != 0.0:
            frag_z, frag_sha = _pack_module_file(HERE / "frag_phys_magma.py")
            lines.extend([
                f"_frag_raw = _c29c_zl.decompress(_c29c_b64.b64decode({frag_z!r}))",
                f"assert _c29c_hl.sha256(_frag_raw).hexdigest() == {frag_sha!r}, 'frag_phys_magma SHA256 mismatch'",
                "_frag_path = _c29c_dir / 'frag_phys_magma.py'; _frag_path.write_bytes(_frag_raw)",
            ])
        xfm_z, xfm_sha = _pack_module_file(HERE / "xfm_bayes_post.py")
        # Materialize v90_runtime fallback if any external v90/v91 scorer ref is configured
        if (xfm_scorer_ref and xfm_scorer_ref != "v1_v80") or (xfm_scorer2_ref and xfm_scorer2_ref != "v1_v80"):
            rt_z = {}
            for fn in ("features_v90.py", "model_v90.py", "inference_v90.py"):
                rt_path = V90_DIR / fn
                if rt_path.is_file():
                    rt_z[fn] = _pack_module_file(rt_path)[0]
            lines.extend([
                f"_V90_RT_Z = {rt_z!r}",
                "_v90_rt_dir = _c29c_P('/kaggle/working/v90_runtime'); _v90_rt_dir.mkdir(parents=True, exist_ok=True)",
                "for _fn, _zb in _V90_RT_Z.items():",
                "    (_v90_rt_dir / _fn).write_bytes(_c29c_zl.decompress(_c29c_b64.b64decode(_zb)))",
            ])
        r1m_expr = "float('inf')" if math.isinf(xfm_r1_margin) else repr(float(xfm_r1_margin))
        if xfm_r1_margin_iso is None:
            r1m_iso_expr = "None"
        elif math.isinf(float(xfm_r1_margin_iso)):
            r1m_iso_expr = "float('inf')"
        else:
            r1m_iso_expr = repr(float(xfm_r1_margin_iso))
        lines.extend([
            f"_xfm_raw = _c29c_zl.decompress(_c29c_b64.b64decode({xfm_z!r}))",
            f"assert _c29c_hl.sha256(_xfm_raw).hexdigest() == {xfm_sha!r}, 'xfm_bayes_post SHA256 mismatch'",
            "_xfm_path = _c29c_dir / 'xfm_bayes_post.py'; _xfm_path.write_bytes(_xfm_raw)",
            "_xfm_sp = _c29c_iu.spec_from_file_location('_sov_xfm', _xfm_path)",
            "_xfm_mod = _c29c_iu.module_from_spec(_xfm_sp); _xfm_sp.loader.exec_module(_xfm_mod)",
            "_t_xfm = _c29c_t.time()",
            "try:",
            (
                f"    _c29c_meta['xfm_bayes_audit'] = _xfm_mod.run_xfm_bayes_post("
                f"ROOT, COMP, pub_bundle=str(globals().get('PUB_BUNDLE', '')), ours_bundle=str(globals().get('OURS_BUNDLE', '')), "
                f"scorer_ref={xfm_scorer_ref!r}, scorer_ckpt={xfm_scorer_ckpt!r}, "
                f"scorer2_ref={xfm_scorer2_ref!r}, scorer2_ckpt={xfm_scorer2_ckpt!r}, "
                f"tau_lib={float(xfm_tau_lib)!r}, lam=1.0, eta={float(xfm_eta)!r}, rho={float(xfm_rho)!r}, "
                f"beta_iso={float(xfm_beta_iso)!r}, rho_iso={float(xfm_rho_iso)!r}, "
                f"alpha_glob={float(xfm_alpha_glob)!r}, w_gl_iso={float(xfm_w_gl_iso)!r}, "
                f"r1_margin_iso={r1m_iso_expr}, iso_prior={xfm_iso_prior!r}, "
                f"rho_frag={float(xfm_rho_frag)!r}, gamma_frag={float(xfm_gamma_frag)!r}, "
                f"frag_kind={xfm_frag_kind!r}, frag_uncov_only={bool(xfm_frag_uncov_only)!r}, "
                f"enable_cond_dp={bool(xfm_enable_cond_dp)!r}, dp_eta_same={float(xfm_dp_eta_same)!r}, "
                f"dp_tau_new={float(xfm_dp_tau_new)!r}, "
                f"iso_r1_lock={bool(xfm_iso_r1_lock)!r}, "
                f"r1_margin={r1m_expr}, is_rerun=_c29c_rerun)"
            ),
            "except Exception:",
            "    _c29c_tb.print_exc()",
            "    if not _c29c_rerun:",
            "        raise",
            "    print('[xfm-bayes] failed in scoring rerun: original submission preserved', flush=True)",
            "_c29c_timing['xfm_bayes_s'] = round(_c29c_t.time() - _t_xfm, 2)",
        ])
    src = "\n".join(lines) + "\n"
    compile(src, "cell29c_terminal", "exec")
    return src


def _patch_cell30(
    src: str,
    commit_mode: str,
    cfg: dict[str, Any],
) -> str:
    extra_checks = [
        f"    assert _meta.get('frozen_b64_sha256') == {FROZEN_RAW_SHA256!r}, _meta.get('frozen_b64_sha256')",
        f"    assert _meta.get('producer_checkpoint_sha256') == {PRODUCER_V80_SHA256!r}, _meta.get('producer_checkpoint_sha256')",
        "    assert _meta.get('vt_checkpoint_source') and _meta.get('vt_checkpoint_source') != 'terminal_pre_vt', _meta.get('vt_checkpoint_source')",
        "    assert _meta.get('icegl_v2_report', {}).get('selftest') == 'ok', _meta.get('icegl_v2_report')",
    ]
    if cfg["enable_nlc"]:
        extra_checks.append("    assert (_meta.get('nlc_report') or {}).get('status') == 'applied', _meta.get('nlc_report')")
    if cfg["enable_analog"]:
        extra_checks.append("    assert (_meta.get('analog_dump_audit') or {}).get('dumped_mols', 0) >= 1, _meta.get('analog_dump_audit')")
    if cfg["enable_vt_agree"]:
        extra_checks.append("    assert (_meta.get('vt_agree_audit') or {}).get('status') == 'applied' and (_meta.get('vt_agree_audit') or {}).get('analog_mols', 0) >= 1, _meta.get('vt_agree_audit')")
    if cfg["enable_tail_restore"]:
        extra_checks.append("    assert (_meta.get('vt_tail_restore_audit') or {}).get('status') == 'applied', _meta.get('vt_tail_restore_audit')")
    if cfg["enable_h1n1"]:
        extra_checks.append("    assert (_meta.get('h1n1_diag') or {}).get('status') == 'applied' and (_meta.get('h1n1_diag') or {}).get('matched_structures', 0) > 0, _meta.get('h1n1_diag')")
    if cfg["enable_sdr"]:
        extra_checks.append("    assert (_meta.get('sdr_audit') or {}).get('status') == 'success' and (_meta.get('sdr_audit') or {}).get('rank1_changes') == 0, _meta.get('sdr_audit')")
    if cfg["enable_xfm_bayes"]:
        extra_checks.append(
            "    assert (_meta.get('xfm_bayes_audit') or {}).get('status') == 'applied' and "
            "((_meta.get('xfm_bayes_audit') or {}).get('scored_unlocked_mols', 0) >= 1 or "
            "((_meta.get('xfm_bayes_audit') or {}).get('smoke_selfcheck') or {}).get('status') == 'ok'), "
            "_meta.get('xfm_bayes_audit')"
        )
    if cfg["enable_d2c"]:
        extra_checks.append("    assert _meta.get('d2c_selfcheck_ok') is True, 'Expected D2c negative-mode selfcheck OK'")

    anchor = "    assert _meta.get('vt_ps_positive_queries', 0) >= 1, 'Expected non-zero PS evidence in smoke'\n"
    out = _replace_once(src, anchor, anchor + "\n".join(extra_checks) + "\n", "Cell 30 Sovereign v92 smoke checks")

    old_write = "(_root / 'unified_execution_report.json').write_text(_json.dumps(_report, indent=2, allow_nan=False) + '\\n')\n"
    new_write = (
        "(_root / 'unified_execution_report.json').write_text(_json.dumps(_report, indent=2, allow_nan=False) + '\\n')\n"
        "(_root / 'sovereign_v92_execution_report.json').write_text(_json.dumps(_report, indent=2, allow_nan=False) + '\\n')\n"
    )
    out = _replace_once(out, old_write, new_write, "Cell 30 sovereign_v92 report write")

    if "if not _is_rerun and 'smoke' == 'smoke':" in out and commit_mode != "smoke":
        out = out.replace("'smoke' == 'smoke'", f"{commit_mode!r} == 'smoke'", 1)
    if "'commit_mode_configured': 'smoke'" in out and commit_mode != "smoke":
        out = out.replace("'commit_mode_configured': 'smoke'", f"'commit_mode_configured': {commit_mode!r}", 1)
    out = _replace_once(out, "'status': 'verified_unified'", "'status': 'verified_sovereign_v92'", "Cell 30 status tag")

    compile(out, "patched_cell30", "exec")
    return out


def _parse_r1_margin(raw: str) -> float:
    s = str(raw).strip().lower()
    if s in ("inf", "+inf", "infinity", "lock"):
        return math.inf
    if s in ("log2", "ln2"):
        return math.log(2.0)
    if s in ("log3", "ln3"):
        return math.log(3.0)
    return float(s)


def _parse_r1_margin_iso(raw: str) -> float | None:
    s = str(raw).strip().lower()
    if s in ("same", "none", "auto"):
        return None
    return _parse_r1_margin(s)


def build_sovereign_v92(
    base_nb: Path = DEFAULT_BASE_NB,
    base_meta: Path = DEFAULT_BASE_META,
    out_dir: Path = Path("/tmp/sovereign_v92_out"),
    owner: str = "qingyu1232",
    slug: str = "enveda-075-sovereign-v92-smoke",
    commit_mode: str = "smoke",
    machine_shape: str | None = None,
    # Branch Alpha switches
    enable_e180x11: bool = False,
    enable_analog: bool = False,
    analog_bundle_ref: str = "zhuating/enveda-075-analog-bundle-v1",
    analog_bundle_source_type: str = "dataset",
    analog_model: str = "analog_ranker_ours.txt",
    analog_smoke_n: int = 40,
    enable_vt_agree: bool = False,
    agree_w: float = 0.5,
    agree_direct_tau: float = 0.80,
    enable_tail_restore: bool = False,
    tail_restore_cutoff: int = 4,
    # Branch Beta switches
    enable_nlc: bool = False,
    nlc_w: float = 1.0,
    nlc_rank1: bool = False,
    enable_h1n1: bool = False,
    h1n1_mode: str = "formula_consensus",
    h1n1_scale: float = 1.35,
    h1n1_guarded: bool = False,
    icegl_gl_policy: str = "H1N1",
    enable_d2c: bool = False,
    d2c_alpha_neg: float = 0.35,
    enable_sdr: bool = False,
    sdr_lam: float = 0.10,
    sdr_blend: float = 0.25,
    sdr_max_shift: int = 3,
    # Branch Gamma switches (F1 cross-formula Bayes / Codex #1)
    enable_xfm_bayes: bool = False,
    xfm_scorer_ref: str | None = "v1_v80",
    xfm_scorer_ckpt: str = "best_validation_model.pt",
    xfm_scorer_source_type: str = "kernel",
    xfm_scorer2_ref: str | None = None,
    xfm_scorer2_ckpt: str = "best_validation_model.pt",
    xfm_scorer2_source_type: str = "kernel",
    xfm_eta: float = 0.0,
    xfm_rho: float = 0.0,
    xfm_beta_iso: float = 0.0,
    xfm_rho_iso: float = 0.0,
    xfm_alpha_glob: float = 1.0,
    xfm_w_gl_iso: float = 0.50,
    xfm_r1_margin_iso: float | None = None,
    xfm_iso_prior: str = "hp",
    xfm_rho_frag: float = 0.0,
    xfm_gamma_frag: float = 0.0,
    xfm_frag_kind: str = "stein",
    xfm_frag_uncov_only: bool = False,
    xfm_enable_cond_dp: bool = False,
    xfm_dp_eta_same: float = 1.0,
    xfm_dp_tau_new: float = 1.5,
    xfm_iso_r1_lock: bool = False,
    xfm_r1_margin: float = math.log(2.0),
    xfm_tau_lib: float = 0.80,
) -> dict[str, Any]:
    if enable_vt_agree and not enable_analog:
        raise ValueError("--enable-vt-agree requires --enable-analog (to produce analog_cands.json)")
    xfm_scorer2_ref = None if (not xfm_scorer2_ref or str(xfm_scorer2_ref).lower() == "none") else str(xfm_scorer2_ref)

    book = json.loads(base_nb.read_bytes())
    meta = json.loads(base_meta.read_bytes())
    base_cells = book["cells"]
    assert len(base_cells) == 31, f"Expected 31 cells in base notebook, got {len(base_cells)}"
    orig_nb_bytes = base_nb.stat().st_size

    cfg = {
        "commit_mode": commit_mode,
        "ps_mode": "rebuilt",
        "vt_rule_locked": {"kmax": 1, "c": 1.0, "c1": 1.5, "fill": [3, 8], "strat": "notrestpos", "cmp1": True},
        "cell10_untouched": True,
        "enable_e180x11": bool(enable_e180x11),
        "enable_nlc": bool(enable_nlc),
        "nlc_w": float(nlc_w),
        "nlc_rank1": bool(nlc_rank1),
        "enable_analog": bool(enable_analog),
        "analog_bundle_ref": analog_bundle_ref if enable_analog else None,
        "analog_model": analog_model if enable_analog else None,
        "analog_smoke_n": int(analog_smoke_n),
        "enable_vt_agree": bool(enable_vt_agree),
        "agree_w": float(agree_w),
        "agree_direct_tau": float(agree_direct_tau),
        "enable_tail_restore": bool(enable_tail_restore),
        "tail_restore_cutoff": int(tail_restore_cutoff),
        "enable_h1n1": bool(enable_h1n1),
        "h1n1_mode": h1n1_mode,
        "h1n1_scale": float(h1n1_scale),
        "h1n1_guarded": bool(h1n1_guarded),
        "icegl_gl_policy": icegl_gl_policy,
        "icegl_weights": [0.5, 0.5],
        "enable_d2c": bool(enable_d2c),
        "d2c_alpha_neg": float(d2c_alpha_neg),
        "enable_sdr": bool(enable_sdr),
        "sdr_lam": float(sdr_lam),
        "sdr_blend": float(sdr_blend),
        "sdr_max_shift": int(sdr_max_shift),
        "enable_xfm_bayes": bool(enable_xfm_bayes),
        "xfm_scorer_ref": xfm_scorer_ref if enable_xfm_bayes else None,
        "xfm_scorer_ckpt": xfm_scorer_ckpt if enable_xfm_bayes else None,
        "xfm_scorer2_ref": xfm_scorer2_ref if enable_xfm_bayes else None,
        "xfm_scorer2_ckpt": xfm_scorer2_ckpt if (enable_xfm_bayes and xfm_scorer2_ref) else None,
        "xfm_eta": float(xfm_eta),
        "xfm_rho": float(xfm_rho),
        "xfm_beta_iso": float(xfm_beta_iso),
        "xfm_rho_iso": float(xfm_rho_iso),
        "xfm_alpha_glob": float(xfm_alpha_glob),
        "xfm_w_gl_iso": float(xfm_w_gl_iso),
        "xfm_r1_margin_iso": (
            "same"
            if xfm_r1_margin_iso is None
            else ("inf" if math.isinf(float(xfm_r1_margin_iso)) else round(float(xfm_r1_margin_iso), 6))
        ),
        "xfm_iso_prior": str(xfm_iso_prior),
        "xfm_rho_frag": float(xfm_rho_frag),
        "xfm_gamma_frag": float(xfm_gamma_frag),
        "xfm_frag_kind": str(xfm_frag_kind),
        "xfm_frag_uncov_only": bool(xfm_frag_uncov_only),
        "xfm_enable_cond_dp": bool(xfm_enable_cond_dp),
        "xfm_dp_eta_same": float(xfm_dp_eta_same),
        "xfm_dp_tau_new": float(xfm_dp_tau_new),
        "xfm_iso_r1_lock": bool(xfm_iso_r1_lock),
        "xfm_r1_margin": "inf" if math.isinf(xfm_r1_margin) else round(float(xfm_r1_margin), 6),
        "xfm_tau_lib": float(xfm_tau_lib),
    }

    # --- Metadata sources (100% attributable, zero forbidden refs) ---
    dataset_sources = list(meta.get("dataset_sources") or [])
    kernel_sources = [
        "popwenman/casmi26-scorer-train-v80/1" if k == "popwenman/casmi26-scorer-train-v80" else k
        for k in (meta.get("kernel_sources") or [])
    ]
    if "popwenman/casmi26-scorer-train-v80/1" not in kernel_sources:
        kernel_sources.insert(0, "popwenman/casmi26-scorer-train-v80/1")

    if enable_analog:
        tgt = dataset_sources if analog_bundle_source_type == "dataset" else kernel_sources
        if analog_bundle_ref not in tgt:
            tgt.append(analog_bundle_ref)
    if enable_xfm_bayes and xfm_scorer_ref and xfm_scorer_ref != "v1_v80":
        tgt = dataset_sources if xfm_scorer_source_type == "dataset" else kernel_sources
        if xfm_scorer_ref not in tgt:
            tgt.append(xfm_scorer_ref)
    if enable_xfm_bayes and xfm_scorer2_ref and xfm_scorer2_ref != "v1_v80":
        tgt2 = dataset_sources if xfm_scorer2_source_type == "dataset" else kernel_sources
        if xfm_scorer2_ref not in tgt2:
            tgt2.append(xfm_scorer2_ref)

    # --- Clean markdown headers (remove any legacy references) ---
    base_cells[0] = _make_md_cell(
        f"# CASMI 2026 Sovereign v92 Unified Production Pipeline ({slug})\n\n"
        "100% compliant offline pipeline unifying 4-core online Parent-Spectrum (`PS`) + `VTchk` + "
        "attributable `popwenman/casmi26-scorer-train-v80/1`, Forward MS/MS Isomer Fusion v2 "
        "(`0.50*ICE + 0.50*GL`, `H1N1` proxy policy), and orthogonal modular overlays.",
        "sov_md_0",
    )
    base_cells[1] = _make_md_cell(
        "## Execution Contract\n- GPU (T4), internet off, RDKit `2026.03.3` main / `2025.3.6` isolated simulator site.\n"
        "- Cell 10 `neural_candidate_features.parquet` (`0.50*v1 + 0.50*v80`) and Cell 27 `VT_RULE` (`kmax=1, fill=[3,8]`) preserved verbatim.",
        "sov_md_1",
    )
    base_cells[2] = _make_md_cell(
        "## Configured Switches\n" + f"```json\n{json.dumps(cfg, indent=2)}\n```",
        "sov_md_2",
    )
    base_cells[28] = _make_md_cell(
        "## Post-VT Shortlist, Forward MS/MS Isomer Fusion v2, and Terminal Overlays",
        "sov_md_28",
    )

    # --- Lossless Compression of Cells 7, 9, 12, 16, 20, 23 and untouched pure-code cells ---
    comp_stats: dict[str, Any] = {}
    base_cells[7]["source"], comp_stats["cell7"] = _compress_cell7("".join(base_cells[7]["source"]))
    base_cells[9]["source"], comp_stats["cell9_saved"] = _compress_string_assigns(
        "".join(base_cells[9]["source"]), ("_physical", "_post"), "cell9"
    )
    base_cells[12]["source"], comp_stats["cell12_saved"] = _compress_string_assigns(
        "".join(base_cells[12]["source"]), ("_PUBLIC_RERANKER",), "cell12"
    )
    base_cells[16]["source"], comp_stats["cell16_saved"] = _compress_cell16("".join(base_cells[16]["source"]))
    base_cells[20]["source"], comp_stats["cell20_saved"] = _compress_string_assigns(
        "".join(base_cells[20]["source"]), ("_P5_RUNNER",), "cell20"
    )
    base_cells[23]["source"], comp_stats["cell23_saved"] = _compress_string_assigns(
        "".join(base_cells[23]["source"]), ("_UNIQ_FP_RUNNER",), "cell23"
    )

    wrap_targets = [
        (8, "cell08_stage"),
        (15, "cell15_final_layer"),
        (17, "cell17_nnet"),
        (18, "cell18_apex"),
        (21, "cell21_fr3to25"),
        (22, "cell22_aprior"),
        (24, "cell24_npx"),
        (25, "cell25_npf"),
    ]
    if not enable_e180x11:
        wrap_targets.append((26, "cell26_e180x10"))
    for ci, lbl in wrap_targets:
        wrapped, sv = _wrap_pure_code_cell_zlib("".join(base_cells[ci]["source"]), lbl)
        base_cells[ci]["source"] = wrapped
        comp_stats[f"{lbl}_saved"] = sv

    # --- Functional Sovereign v92 Patches ---
    base_cells[3]["source"] = _patch_cell3("".join(base_cells[3]["source"]), commit_mode, cfg)
    base_cells[10]["source"] = _patch_cell10_clean_only("".join(base_cells[10]["source"]))
    if enable_e180x11:
        base_cells[26]["source"] = _build_cell26_e180x11()
    base_cells[27]["source"] = _patch_cell27_post_vt(
        "".join(base_cells[27]["source"]),
        enable_analog=enable_analog,
        enable_vt_agree=enable_vt_agree,
        agree_w=agree_w,
        agree_direct_tau=agree_direct_tau,
        enable_tail_restore=enable_tail_restore,
        tail_restore_cutoff=tail_restore_cutoff,
        commit_mode=commit_mode,
    )
    cell29b_src = _build_cell29b_guarded_icegl_v2(
        commit_mode=commit_mode,
        gl_policy=icegl_gl_policy,
        enable_d2c=enable_d2c,
        d2c_alpha_neg=d2c_alpha_neg,
    )
    base_cells[29]["source"] = cell29b_src
    base_cells[30]["source"] = _patch_cell30("".join(base_cells[30]["source"]), commit_mode, cfg)

    # --- Assemble exact execution order ---
    final_cells: list[dict[str, Any]] = []
    for idx, cell in enumerate(base_cells):
        if idx == 29 and enable_h1n1:
            final_cells.append(
                _make_code_cell(
                    _build_cell29a_h1n1(h1n1_mode, h1n1_scale, guarded=h1n1_guarded, tau_lib=xfm_tau_lib),
                    "sov_cell29a_h1n1",
                )
            )
        final_cells.append(cell)
        if idx == 26 and (enable_nlc or enable_analog):
            final_cells.append(
                _make_code_cell(
                    _build_cell26b_pre_vt(
                        enable_nlc=enable_nlc,
                        nlc_w=nlc_w,
                        nlc_rank1=nlc_rank1,
                        enable_analog=enable_analog,
                        analog_model=analog_model,
                        analog_smoke_n=analog_smoke_n,
                        commit_mode=commit_mode,
                    ),
                    "sov_cell26b_pre_vt",
                )
            )
        if idx == 29 and (enable_sdr or enable_xfm_bayes):
            final_cells.append(
                _make_code_cell(
                    _build_cell29c_terminal(
                        enable_sdr=enable_sdr,
                        sdr_lam=sdr_lam,
                        sdr_blend=sdr_blend,
                        sdr_max_shift=sdr_max_shift,
                        enable_xfm_bayes=enable_xfm_bayes,
                        xfm_scorer_ref=xfm_scorer_ref,
                        xfm_scorer_ckpt=xfm_scorer_ckpt,
                        xfm_r1_margin=xfm_r1_margin,
                        xfm_tau_lib=xfm_tau_lib,
                        xfm_scorer2_ref=xfm_scorer2_ref,
                        xfm_scorer2_ckpt=xfm_scorer2_ckpt,
                        xfm_eta=xfm_eta,
                        xfm_rho=xfm_rho,
                        xfm_beta_iso=xfm_beta_iso,
                        xfm_rho_iso=xfm_rho_iso,
                        xfm_alpha_glob=xfm_alpha_glob,
                        xfm_w_gl_iso=xfm_w_gl_iso,
                        xfm_r1_margin_iso=xfm_r1_margin_iso,
                        xfm_iso_prior=xfm_iso_prior,
                        xfm_rho_frag=xfm_rho_frag,
                        xfm_gamma_frag=xfm_gamma_frag,
                        xfm_frag_kind=xfm_frag_kind,
                        xfm_frag_uncov_only=xfm_frag_uncov_only,
                        xfm_enable_cond_dp=xfm_enable_cond_dp,
                        xfm_dp_eta_same=xfm_dp_eta_same,
                        xfm_dp_tau_new=xfm_dp_tau_new,
                        xfm_iso_r1_lock=xfm_iso_r1_lock,
                    ),
                    "sov_cell29c_terminal",
                )
            )

    book["cells"] = final_cells

    # --- Normalize & Compile-Verify ALL cells ---
    for idx, cell in enumerate(final_cells):
        src_str = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        cell["source"] = src_str
        if cell["cell_type"] == "code":
            compile(src_str, f"{slug}:cell_{idx}", "exec")
            cell.update(execution_count=None, outputs=[])

    # --- Strict Build-Time Compliance & Size Gates ---
    for idx, cell in enumerate(final_cells):
        low = cell["source"].lower()
        for tok in BANNED_TOKENS:
            if tok in low:
                raise ValueError(f"FORBIDDEN token {tok!r} found in cell {idx} ({cell['cell_type']})!")
    for s in dataset_sources + kernel_sources:
        low = s.lower()
        for tok in BANNED_TOKENS:
            if tok in low:
                raise ValueError(f"FORBIDDEN token {tok!r} found in metadata source {s!r}!")

    payload = (json.dumps(book, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    if len(payload) >= MAX_NOTEBOOK_BYTES:
        raise ValueError(f"Notebook size {len(payload)} bytes exceeds strict {MAX_NOTEBOOK_BYTES} byte cap!")

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "experiment.ipynb"
    nb_path.write_bytes(payload)

    new_meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "experiment.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": list(meta.get("competition_sources") or ["enveda-CASMI26-molecule-id-mass-spectra"]),
        "dataset_sources": dataset_sources,
        "kernel_sources": kernel_sources,
        "docker_image": meta["docker_image"],
        "machine_shape": machine_shape or meta.get("machine_shape", "NvidiaTeslaT4"),
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(new_meta, indent=2) + "\n")

    manifest = {
        "status": "packaged_sovereign_v92",
        "id": new_meta["id"],
        "owner": owner,
        "cell_count": len(final_cells),
        "orig_notebook_bytes": orig_nb_bytes,
        "notebook_bytes": len(payload),
        "bytes_saved": orig_nb_bytes - len(payload),
        "under_560kb": len(payload) < MAX_NOTEBOOK_BYTES,
        "headroom_to_1mb_bytes": 1_000_000 - len(payload),
        "notebook_sha256": sha256(payload).hexdigest(),
        "frozen_b64_sha256": FROZEN_RAW_SHA256,
        "producer_v80_sha256": PRODUCER_V80_SHA256,
        "banned_tokens_checked": list(BANNED_TOKENS),
        "banned_tokens_found": 0,
        "compression_stats": comp_stats,
        "sovereign_v92_cfg": cfg,
        "kernel_sources": kernel_sources,
        "dataset_sources": dataset_sources,
    }
    (out_dir / "sovereign_v92_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-nb", type=Path, default=DEFAULT_BASE_NB)
    p.add_argument("--base-meta", type=Path, default=DEFAULT_BASE_META)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--owner", default="qingyu1232")
    p.add_argument("--slug", default="enveda-075-sovereign-v92-smoke")
    p.add_argument("--commit-mode", default="smoke", choices=("smoke", "fast"))
    p.add_argument("--machine-shape", default=None)

    # Branch Alpha
    p.add_argument("--enable-e180x11", action="store_true", default=False)
    p.add_argument("--enable-analog", action="store_true", default=False)
    p.add_argument("--analog-bundle-ref", default="zhuating/enveda-075-analog-bundle-v1")
    p.add_argument("--analog-bundle-source-type", default="dataset", choices=("dataset", "kernel"))
    p.add_argument("--analog-model", default="analog_ranker_ours.txt")
    p.add_argument("--analog-smoke-n", type=int, default=40)
    p.add_argument("--enable-vt-agree", action="store_true", default=False)
    p.add_argument("--agree-w", type=float, default=0.5)
    p.add_argument("--agree-direct-tau", type=float, default=0.80)
    p.add_argument("--enable-tail-restore", action="store_true", default=False)
    p.add_argument("--tail-restore-cutoff", type=int, default=4)

    # Branch Beta
    p.add_argument("--enable-nlc", action="store_true", default=False)
    p.add_argument("--nlc-w", type=float, default=1.0)
    p.add_argument("--nlc-rank1", action="store_true", default=False)
    p.add_argument("--enable-h1n1", action="store_true", default=False)
    p.add_argument("--h1n1-mode", default="formula_consensus", choices=("documentation", "formula_consensus", "source_agreement", "corroborated_challenger"))
    p.add_argument("--h1n1-scale", type=float, default=1.35)
    p.add_argument("--h1n1-guarded", action="store_true", default=False)
    p.add_argument("--icegl-gl-policy", default="H1N1", choices=("H1N1", "N1", "AS355"))
    p.add_argument("--enable-d2c", action="store_true", default=False)
    p.add_argument("--d2c-alpha-neg", type=float, default=0.35)
    p.add_argument("--enable-sdr", action="store_true", default=False)
    p.add_argument("--sdr-lam", type=float, default=0.10)
    p.add_argument("--sdr-blend", type=float, default=0.25)
    p.add_argument("--sdr-max-shift", type=int, default=3)

    # Branch Gamma (F1 / Codex #1 Unified Cross-Formula Bayes)
    p.add_argument("--enable-xfm-bayes", action="store_true", default=False)
    p.add_argument("--xfm-scorer-ref", default="v1_v80")
    p.add_argument("--xfm-scorer-ckpt", default="best_validation_model.pt")
    p.add_argument("--xfm-scorer-source-type", default="kernel", choices=("kernel", "dataset"))
    p.add_argument("--xfm-scorer2-ref", default=None)
    p.add_argument("--xfm-scorer2-ckpt", default="best_validation_model.pt")
    p.add_argument("--xfm-scorer2-source-type", default="kernel", choices=("kernel", "dataset"))
    p.add_argument("--xfm-eta", type=float, default=0.0)
    p.add_argument("--xfm-rho", type=float, default=0.0)
    p.add_argument("--xfm-beta-iso", type=float, default=0.0)
    p.add_argument("--xfm-rho-iso", type=float, default=0.0)
    p.add_argument("--xfm-alpha-glob", type=float, default=1.0)
    p.add_argument("--xfm-w-gl-iso", type=float, default=0.50)
    p.add_argument("--xfm-r1-margin-iso", default="same")
    p.add_argument("--xfm-iso-prior", default="hp", choices=("hp", "hm", "mid"))
    p.add_argument("--xfm-rho-frag", type=float, default=0.0)
    p.add_argument("--xfm-gamma-frag", type=float, default=0.0)
    p.add_argument("--xfm-frag-kind", default="stein", choices=("stein", "int", "1b", "mix50"))
    p.add_argument("--xfm-frag-uncov-only", action="store_true", default=False)
    p.add_argument("--xfm-enable-cond-dp", action="store_true", default=False)
    p.add_argument("--xfm-dp-eta-same", type=float, default=1.0)
    p.add_argument("--xfm-dp-tau-new", type=float, default=1.5)
    p.add_argument("--xfm-iso-r1-lock", action="store_true", default=False)
    p.add_argument("--xfm-r1-margin", default="log2")
    p.add_argument("--xfm-tau-lib", type=float, default=0.80)

    a = p.parse_args()
    m = build_sovereign_v92(
        base_nb=a.base_nb,
        base_meta=a.base_meta,
        out_dir=a.out,
        owner=a.owner,
        slug=a.slug,
        commit_mode=a.commit_mode,
        machine_shape=a.machine_shape,
        enable_e180x11=a.enable_e180x11,
        enable_analog=a.enable_analog,
        analog_bundle_ref=a.analog_bundle_ref,
        analog_bundle_source_type=a.analog_bundle_source_type,
        analog_model=a.analog_model,
        analog_smoke_n=a.analog_smoke_n,
        enable_vt_agree=a.enable_vt_agree,
        agree_w=a.agree_w,
        agree_direct_tau=a.agree_direct_tau,
        enable_tail_restore=a.enable_tail_restore,
        tail_restore_cutoff=a.tail_restore_cutoff,
        enable_nlc=a.enable_nlc,
        nlc_w=a.nlc_w,
        nlc_rank1=a.nlc_rank1,
        enable_h1n1=a.enable_h1n1,
        h1n1_mode=a.h1n1_mode,
        h1n1_scale=a.h1n1_scale,
        h1n1_guarded=a.h1n1_guarded,
        icegl_gl_policy=a.icegl_gl_policy,
        enable_d2c=a.enable_d2c,
        d2c_alpha_neg=a.d2c_alpha_neg,
        enable_sdr=a.enable_sdr,
        sdr_lam=a.sdr_lam,
        sdr_blend=a.sdr_blend,
        sdr_max_shift=a.sdr_max_shift,
        enable_xfm_bayes=a.enable_xfm_bayes,
        xfm_scorer_ref=a.xfm_scorer_ref,
        xfm_scorer_ckpt=a.xfm_scorer_ckpt,
        xfm_scorer_source_type=a.xfm_scorer_source_type,
        xfm_scorer2_ref=a.xfm_scorer2_ref,
        xfm_scorer2_ckpt=a.xfm_scorer2_ckpt,
        xfm_scorer2_source_type=a.xfm_scorer2_source_type,
        xfm_eta=a.xfm_eta,
        xfm_rho=a.xfm_rho,
        xfm_beta_iso=a.xfm_beta_iso,
        xfm_rho_iso=a.xfm_rho_iso,
        xfm_alpha_glob=a.xfm_alpha_glob,
        xfm_w_gl_iso=a.xfm_w_gl_iso,
        xfm_r1_margin_iso=_parse_r1_margin_iso(a.xfm_r1_margin_iso),
        xfm_iso_prior=a.xfm_iso_prior,
        xfm_rho_frag=a.xfm_rho_frag,
        xfm_gamma_frag=a.xfm_gamma_frag,
        xfm_frag_kind=a.xfm_frag_kind,
        xfm_frag_uncov_only=a.xfm_frag_uncov_only,
        xfm_enable_cond_dp=a.xfm_enable_cond_dp,
        xfm_dp_eta_same=a.xfm_dp_eta_same,
        xfm_dp_tau_new=a.xfm_dp_tau_new,
        xfm_iso_r1_lock=a.xfm_iso_r1_lock,
        xfm_r1_margin=_parse_r1_margin(a.xfm_r1_margin),
        xfm_tau_lib=a.xfm_tau_lib,
    )
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
