"""Clean, self-contained drop-in inference wrapper for Scorer v91 (and legacy v90 bundles)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _load_sibling(name: str):
    if name in sys.modules:
        return sys.modules[name]
    here = Path(__file__).resolve().parent
    fp = here / f"{name}.py"
    if fp.is_file():
        spec = importlib.util.spec_from_file_location(name, fp)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    return __import__(name)


fv = _load_sibling("features_v90")
mv = _load_sibling("model_v90")
SpectrumCandidateModelV90 = mv.SpectrumCandidateModelV90


class ScorerV90:
    """Drop-in neural candidate scorer for Scorer v91 / v90 bundles (GPU or CPU)."""

    def __init__(
        self,
        bundle: str | Path,
        checkpoint: str = "final_model.pt",
        device: str | None = None,
    ):
        root = Path(bundle)
        cfg_path = root / "config_used.json"
        if not cfg_path.is_file():
            cfg_path = root / "config.json"
        self.cfg = json.loads(cfg_path.read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = SpectrumCandidateModelV90(self.cfg).to(self.device)
        ckpt_path = Path(checkpoint) if Path(checkpoint).is_absolute() else (root / checkpoint)
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()
        self.max_peaks = int(self.cfg.get("max_peaks", 128))
        self.min_peaks = int(self.cfg.get("min_peaks", 3))
        self._mol_cache: dict[str, dict[str, Any] | None] = {}

    def _get_mol(self, smi: str) -> dict[str, Any] | None:
        if smi not in self._mol_cache:
            try:
                self._mol_cache[smi] = fv.structure_v90(smi, need_scaffolds=False)
            except Exception:
                self._mol_cache[smi] = None
        return self._mol_cache[smi]

    def _featurize_spectra(self, spectra: list[dict[str, Any]]) -> list[tuple[np.ndarray, int, np.ndarray, int, int]]:
        recs = []
        for s in spectra:
            mzs = s.get("ms2_mzs") if "ms2_mzs" in s else s.get("mzs")
            its = s.get("ms2_normalized_intensities") if "ms2_normalized_intensities" in s else s.get("intensities")
            prec = s.get("precursor_mz")
            adduct = s.get("adduct", "")
            mode = s.get("ionization_mode", s.get("ion_mode", s.get("mode", "")))
            ce = s.get("collision_energy_ev") if "collision_energy_ev" in s else s.get("collision_energy")
            instr = s.get("instrument_type", s.get("instrument", ""))
            try:
                raw_pk, length, pstats = fv.extract_peaks_raw(mzs, its, float(prec), max_peaks=self.max_peaks)
                if length < self.min_peaks:
                    continue
                meta_v, aid, iid = fv.extract_metadata(float(prec), adduct, mode, ce, instr, pstats=pstats)
                recs.append((raw_pk, length, meta_v, aid, iid))
            except Exception:
                continue
        return recs[:64]

    @torch.inference_mode()
    def score_candidates(
        self,
        spectra: list[dict[str, Any]],
        candidates: list[str],
        return_components: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Return candidate-aligned float64 scores (invalid candidates get np.nan)."""
        n = len(candidates)
        nan_arr = np.full(n, np.nan, dtype=np.float64)
        if not spectra or n == 0:
            return {"total": nan_arr} if return_components else nan_arr

        recs = self._featurize_spectra(spectra)
        if not recs:
            return {"total": nan_arr} if return_components else nan_arr

        use_amp = self.device.type == "cuda"
        raw_pk = torch.from_numpy(np.stack([r[0] for r in recs])).to(self.device)
        lengths = torch.tensor([r[1] for r in recs], device=self.device, dtype=torch.long)
        meta_v = torch.from_numpy(np.stack([r[2] for r in recs])).to(self.device)
        aid = torch.tensor([r[3] for r in recs], device=self.device, dtype=torch.long)
        iid = torch.tensor([r[4] for r in recs], device=self.device, dtype=torch.long)

        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            h_spec = self.model.encode_single_spectra(raw_pk, lengths, meta_v, aid, iid, augment=False)
            seg = torch.zeros(len(recs), device=self.device, dtype=torch.long)
            h_q = self.model.pool_molecule_spectra(h_spec, seg, 1)
            spec_out = self.model.project_spectrum_heads(h_q)

        valid_idx = []
        valid_mols = []
        for i, smi in enumerate(candidates):
            m = self._get_mol(str(smi))
            if m is not None:
                valid_idx.append(i)
                valid_mols.append(m)

        out = {k: np.full(n, np.nan, dtype=np.float64) for k in ("total", "bi", "cross", "fp", "desc")}
        if not valid_idx:
            return out if return_components else out["total"]

        for st in range(0, len(valid_idx), 256):
            sl_idx = valid_idx[st : st + 256]
            sl_m = valid_mols[st : st + 256]
            m1 = torch.from_numpy(np.stack([m["m1"] for m in sl_m])).to(self.device)
            m2 = torch.from_numpy(np.stack([m["m2"] for m in sl_m])).to(self.device)
            m3 = torch.from_numpy(np.stack([m["m3"] for m in sl_m])).to(self.device)
            ap = torch.from_numpy(np.stack([m["ap"] for m in sl_m])).to(self.device)
            rm_packed = np.stack([m["rd_maccs"] for m in sl_m])
            rm = torch.from_numpy(np.unpackbits(rm_packed, axis=1)[:, : fv.RD_MACCS_BITS]).to(self.device)
            desc = torch.from_numpy(np.stack([m["desc"] for m in sl_m])).to(self.device)

            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                mol_out = self.model.encode_molecules(m1, m2, m3, ap, rm, desc)
                sc = self.model.score_list(spec_out, mol_out, cand_indices=None)
            for k in out:
                out[k][sl_idx] = sc[k][0].float().cpu().numpy().astype(np.float64)

        return out if return_components else out["total"]
