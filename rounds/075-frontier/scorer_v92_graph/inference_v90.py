"""Clean, self-contained drop-in inference wrapper for Scorer v92-GraphSpec (GPU or CPU).

Implements class ScorerV90 with:
  - __init__(self, bundle_dir, checkpoint="best_validation_model.pt", device=None)
  - score_candidates(self, query_records, candidate_smiles, return_components=False) -> np.ndarray
Caches RDKit 2D molecular graphs cleanly by SMILES string.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _load_sibling(name: str):
    here = Path(__file__).resolve().parent
    fp = here / f"{name}.py"
    if fp.is_file():
        mod_key = f"_v92g_{abs(hash(str(fp)))}_{name}"
        if mod_key in sys.modules:
            return sys.modules[mod_key]
        spec = importlib.util.spec_from_file_location(mod_key, fp)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_key] = mod
        spec.loader.exec_module(mod)
        return mod
    return __import__(name)


fv = _load_sibling("features_v90")
mv = _load_sibling("model_v90")
ScorerV92GraphSpec = mv.ScorerV92GraphSpec


def _pack_mol_batch(mols: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, ...]:
    node_cats_l = []
    node_cont_l = []
    node_mol_l = []
    node_loc_l = []
    edge_uv_l = []
    edge_ft_l = []
    counts = []
    offset = 0
    for i, m in enumerate(mols):
        n_i = int(m["n_atoms"])
        counts.append(n_i)
        node_cats_l.append(m["node_cats"])
        node_cont_l.append(m["node_cont"])
        node_mol_l.append(np.full(n_i, i, dtype=np.int64))
        node_loc_l.append(np.arange(n_i, dtype=np.int64))
        eu = m["edge_uv"]
        if len(eu) > 0:
            edge_uv_l.append(eu.astype(np.int64) + offset)
            edge_ft_l.append(m["edge_feats"])
        offset += n_i

    node_cats = torch.from_numpy(np.concatenate(node_cats_l, axis=0)).to(device)
    node_cont = torch.from_numpy(np.concatenate(node_cont_l, axis=0)).to(device)
    node_mol_idx = torch.from_numpy(np.concatenate(node_mol_l, axis=0)).to(device)
    node_local_idx = torch.from_numpy(np.concatenate(node_loc_l, axis=0)).to(device)
    mol_atom_counts = torch.tensor(counts, device=device, dtype=torch.long)

    if edge_uv_l:
        edge_uv = torch.from_numpy(np.concatenate(edge_uv_l, axis=0)).to(device)
        edge_feats = torch.from_numpy(np.concatenate(edge_ft_l, axis=0)).to(device)
    else:
        edge_uv = torch.zeros((0, 2), device=device, dtype=torch.long)
        edge_feats = torch.zeros((0, fv.EDGE_FEAT_DIM), device=device, dtype=torch.uint8)

    fp_packed = np.stack([m["fp_packed"] for m in mols])
    fp_bits = torch.from_numpy(np.unpackbits(fp_packed, axis=1)[:, : fv.FP_BITS]).to(device)
    comp_vec = torch.from_numpy(np.stack([m["comp"] for m in mols])).to(device)
    return node_cats, node_cont, edge_uv, edge_feats, node_mol_idx, node_local_idx, mol_atom_counts, fp_bits, comp_vec


class ScorerV90:
    """Drop-in neural candidate scorer for Scorer v92-GraphSpec (GPU or CPU)."""

    def __init__(
        self,
        bundle_dir: str | Path,
        checkpoint: str = "best_validation_model.pt",
        device: str | None = None,
    ):
        root = Path(bundle_dir)
        cfg_path = root / "config_used.json"
        if not cfg_path.is_file():
            cfg_path = root / "config.json"
        self.cfg = json.loads(cfg_path.read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = ScorerV92GraphSpec(self.cfg).to(self.device)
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
                self._mol_cache[smi] = fv.structure_v92(
                    smi, need_scaffolds=False, max_heavy_atoms=128, truncate_graph_at=fv.MAX_ATOMS
                )
            except Exception:
                self._mol_cache[smi] = None
        return self._mol_cache[smi]

    def _featurize_spectra(self, query_records: list[dict[str, Any]]) -> list[tuple[np.ndarray, int, np.ndarray, int, int]]:
        recs = []
        for s in query_records:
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
        query_records: list[dict[str, Any]],
        candidate_smiles: list[str],
        return_components: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Return candidate-aligned float64 scores (invalid candidates get np.nan)."""
        n = len(candidate_smiles)
        nan_arr = np.full(n, np.nan, dtype=np.float64)
        if not query_records or n == 0:
            return {"total": nan_arr} if return_components else nan_arr

        recs = self._featurize_spectra(query_records)
        if not recs:
            return {"total": nan_arr} if return_components else nan_arr

        use_amp = self.device.type == "cuda"
        raw_pk = torch.from_numpy(np.stack([r[0] for r in recs])).to(self.device)
        lengths = torch.tensor([r[1] for r in recs], device=self.device, dtype=torch.long)
        meta_v = torch.from_numpy(np.stack([r[2] for r in recs])).to(self.device)
        aid = torch.tensor([r[3] for r in recs], device=self.device, dtype=torch.long)
        iid = torch.tensor([r[4] for r in recs], device=self.device, dtype=torch.long)

        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            seg = torch.zeros(len(recs), device=self.device, dtype=torch.long)
            spec_out = self.model.encode_spectra_grouped(
                raw_pk, lengths, meta_v, aid, iid, mol_seg_ids=seg, num_mols=1, augment=False
            )

        valid_idx = []
        valid_mols = []
        for i, smi in enumerate(candidate_smiles):
            m = self._get_mol(str(smi))
            if m is not None:
                valid_idx.append(i)
                valid_mols.append(m)

        out = {k: np.full(n, np.nan, dtype=np.float64) for k in ("total", "bi", "bilin", "cross", "fp", "comp")}
        if not valid_idx:
            return out if return_components else out["total"]

        for st in range(0, len(valid_idx), 256):
            sl_idx = valid_idx[st : st + 256]
            sl_m = valid_mols[st : st + 256]
            mol_tensors = _pack_mol_batch(sl_m, self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                mol_out = self.model.encode_molecules(*mol_tensors)
                sc = self.model.score_list(spec_out, mol_out, cand_indices=None)
            for k in out:
                out[k][sl_idx] = sc[k][0].float().cpu().numpy().astype(np.float64)

        return out if return_components else out["total"]
