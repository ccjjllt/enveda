"""Offline inference for the published UltraMS single-spectrum MSnLib head.

The preprocessing and projection follow Dsadd4/UltraMS at commit
b96fa822bf3eb76b1a1fba2d8968f3e77b224b77 (Apache-2.0). Callers supply
measured spectra and frozen candidate literals in their desired order.
"""

from importlib import import_module
from itertools import islice
from hashlib import sha256
from pathlib import Path
import sys


MAX_PEAKS = 150
SPECTRUM_DIM = 1024
MOLECULE_DIM = 768
BACKBONE_SHA = "33fee6cde5e9847b011cb0ff1ca7c3c621db95990c0b2730597f6f434e795d36"
PROJECTION_SHA = "619cc886b6dc6b11c22f97d203a2788eb4ff2eb32cfb475e110500c39dbfd786"
CHEMBERTA_SHA = "cb04edf30124fbd44817ba7715b174aa80b1981b423f721bc8a6007a0c798a99"


def verified_file(path, expected):
    path = Path(path).resolve(strict=True)
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected author asset SHA-256 for {path.name}")
    return path


def _batches(items, size):
    if type(size) is not int or size < 1:
        raise ValueError("batch_size must be a positive integer")
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def _prepare_fragments(mz, intensity, np):
    mz = np.asarray(mz, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.float32)
    if mz.ndim != 1 or mz.shape != intensity.shape or not (np.isfinite(mz).all() and np.isfinite(intensity).all()):
        raise ValueError("Fragment m/z and intensity must be aligned finite arrays")
    valid = mz > 0
    mz, intensity = mz[valid], intensity[valid]
    # The benchmark masks all fragments when fewer than three remain.
    if len(mz) < 3:
        return np.empty((0, 2), dtype=np.float32)
    maximum = intensity.max()
    if maximum > 0:
        intensity /= maximum
    intensity = intensity.clip(0, 1)
    if len(mz) > MAX_PEAKS:
        selected = np.sort(np.argsort(intensity)[-MAX_PEAKS:])
        mz, intensity = mz[selected], intensity[selected]
    order = np.argsort(mz)
    return np.column_stack((mz[order], intensity[order]))


def _projection(torch, checkpoint):
    nn = torch.nn

    class ResidualProjection(nn.Module):
        def __init__(self):
            super().__init__()
            self.main = nn.Sequential(
                nn.Linear(SPECTRUM_DIM, SPECTRUM_DIM), nn.GELU(),
                nn.LayerNorm(SPECTRUM_DIM), nn.Dropout(0.1), nn.Linear(SPECTRUM_DIM, MOLECULE_DIM),
            )
            self.skip = nn.Linear(SPECTRUM_DIM, MOLECULE_DIM, bias=False)

        def forward(self, features):
            return self.main(features) + self.skip(features)

    head = ResidualProjection()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    head.load_state_dict(state, strict=True)
    return head


class AuthorScorer:
    """Load the sealed author assets and score only supplied candidate literals.

    ``source_dir`` directly contains ``ultrams/`` from the pinned checkout.
    Each encoder returns float32 rows in input order, L2-normalized to 768
    dimensions. Coordinates are suitable for averaging scan cosine scores
    within a query while keeping the candidate embeddings fixed.
    """

    def __init__(self, source_dir, backbone_checkpoint, projection_checkpoint, chemberta_dir, *, device="cuda:0"):
        import numpy as np
        import torch
        from transformers import AutoTokenizer, RobertaModel

        source_dir = Path(source_dir).resolve(strict=True)
        module_path = (source_dir / "ultrams/__init__.py").resolve(strict=True)
        sys.path.insert(0, str(source_dir))
        try:
            author = import_module("ultrams")
        finally:
            sys.path.pop(0)
        if author.__file__ is None or Path(author.__file__).resolve() != module_path:
            raise ValueError("UltraMS must be imported from the sealed author checkout")

        backbone_checkpoint = verified_file(backbone_checkpoint, BACKBONE_SHA)
        projection_checkpoint = verified_file(projection_checkpoint, PROJECTION_SHA)
        chemberta_dir = Path(chemberta_dir).resolve(strict=True)
        verified_file(chemberta_dir / "model.safetensors", CHEMBERTA_SHA)
        self._np, self._torch = np, torch
        self._device = torch.device(device)

        # The pinned author loader uses pickle for its base checkpoint.
        self._backbone = author.UltraMS.from_checkpoint(backbone_checkpoint, device=self._device).eval()
        if (self._backbone.model_family != "base" or self._backbone.projection is not None
                or self._backbone.input_max_peaks != MAX_PEAKS or self._backbone.embedding_dim != SPECTRUM_DIM):
            raise ValueError("Expected the released 150-peak UltraMS base encoder")
        self._head = _projection(torch, projection_checkpoint).to(self._device).eval()

        self._molecule = RobertaModel.from_pretrained(
            chemberta_dir, local_files_only=True, use_safetensors=True, add_pooling_layer=False,
        ).to(self._device).eval()
        if self._molecule.config.hidden_size != MOLECULE_DIM:
            raise ValueError("Expected the released 768-dimensional ChemBERTa encoder")
        self._tokenizer = AutoTokenizer.from_pretrained(chemberta_dir, local_files_only=True, trust_remote_code=False)

    def encode_spectra(self, rows, *, batch_size=64):
        """Encode measured ``mz``, ``intensity`` and ``precursor_mz`` rows."""
        np, torch = self._np, self._torch
        encoded = []
        with torch.inference_mode():
            for batch in _batches(rows, batch_size):
                precursor = np.asarray([row["precursor_mz"] for row in batch], dtype=np.float32)
                if precursor.shape != (len(batch),) or not np.isfinite(precursor).all() or (precursor <= 0).any():
                    raise ValueError("Each measured precursor m/z must be positive and finite")
                peaks = np.zeros((len(batch), MAX_PEAKS, 2), dtype=np.float32)
                mask = np.zeros((len(batch), MAX_PEAKS), dtype=np.int64)
                for i, row in enumerate(batch):
                    fragment = _prepare_fragments(row["mz"], row["intensity"], np)
                    peaks[i, :len(fragment)] = fragment
                    mask[i, :len(fragment)] = 1

                # The backbone adds the measured precursor token and returns the raw CLS.
                _, raw_cls = self._backbone.model.encode(
                    torch.as_tensor(peaks, device=self._device),
                    torch.as_tensor(mask, device=self._device),
                    torch.as_tensor(precursor, device=self._device),
                )
                projected = torch.nn.functional.normalize(self._head(raw_cls.float()), dim=-1)
                encoded.append(projected.cpu().numpy())
        return np.concatenate(encoded) if encoded else np.empty((0, MOLECULE_DIM), dtype=np.float32)

    def encode_smiles(self, smiles, *, batch_size=128):
        """Encode literal candidate SMILES with the author's 128-token cap."""
        np, torch = self._np, self._torch
        encoded = []
        with torch.inference_mode():
            for batch in _batches(smiles, batch_size):
                if not all(isinstance(literal, str) and literal.strip() for literal in batch):
                    raise ValueError("Every candidate must be a nonempty literal SMILES string")
                tokens = self._tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
                output = self._molecule(**tokens.to(self._device), return_dict=True)
                cls_rows = torch.nn.functional.normalize(output.last_hidden_state[:, 0, :].float(), dim=-1)
                encoded.append(cls_rows.cpu().numpy())
        return np.concatenate(encoded) if encoded else np.empty((0, MOLECULE_DIM), dtype=np.float32)

    def cosine_scores(self, spectrum_embeddings, candidate_embeddings):
        """Return a float32 matrix with one row per scan and column per candidate."""
        torch = self._torch
        arrays = (spectrum_embeddings, candidate_embeddings)
        if any(array.ndim != 2 or array.shape[1] != MOLECULE_DIM for array in arrays):
            raise ValueError("Expected two matrices of normalized 768-dimensional rows")
        with torch.inference_mode():
            queries, candidates = (torch.as_tensor(array, dtype=torch.float32, device=self._device) for array in arrays)
            return (queries @ candidates.T).cpu().numpy()
