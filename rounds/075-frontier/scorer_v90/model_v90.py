"""Scorer v90 neural architecture: Multi-Resolution Peak+NL Transformer + Binned Stream +
Multi-Spectrum Attention Pooling + Multi-Radius Count/Descriptor Molecule ResMLP +
Cross-Gated Hadamard + Calibrated Bayes LLR Scoring.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

M1_BITS = 1024
M2_BITS = 2048
M3_BITS = 1024
AP_BITS = 1024
RD_BITS = 1024
MACCS_BITS = 167
RD_MACCS_BITS = RD_BITS + MACCS_BITS  # 1191
AUX_FP_BITS = M2_BITS + M1_BITS + MACCS_BITS  # 3239
DESC_DIM = 48
META_DIM = 12
NUM_ADDUCTS = 25
NUM_INSTRUMENTS = 8


class ResBlock(nn.Module):
    """Pre-LN Residual MLP block with GELU and dropout."""

    def __init__(self, dim: int, hidden: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MultiResBinnedStream(nn.Module):
    """On-device multi-resolution binned peak + neutral-loss encoder (1.0 Da / 0.2 Da / 0.1 Da).

    Constructed directly from exact float32 (mz, nl_prec, sqrt_it, valid_mask) on GPU/CPU
    with zero extra disk I/O.
    """

    def __init__(self, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.coarse_proj = nn.Sequential(
            nn.Linear(1500, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.low_mz_proj = nn.Sequential(
            nn.Linear(1500, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Fine 0.1 Da diagnostic neutral losses [0..200 Da) -> 2000 bins
        self.nl_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        # 2000 -> 1000 -> 500 -> 250; adaptive pool to 16 -> 64*16 = 1024
        self.nl_pool_avg = nn.AdaptiveAvgPool1d(16)
        self.nl_pool_max = nn.AdaptiveMaxPool1d(16)
        self.nl_proj = nn.Sequential(
            nn.Linear(64 * 32, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(256 + 192 + 192, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(
        self,
        mz: torch.Tensor,
        nl_prec: torch.Tensor,
        sqrt_it: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        # Compute bin histograms in float32 for clean scatter_add precision
        B = mz.shape[0]
        device = mz.device
        w = (sqrt_it * valid.float()).float()
        mz_f = mz.float()
        nl_f = nl_prec.float()

        # 1) Coarse 1.0 Da: mz [0..1000) + nl_prec [0..500) -> 1500 bins
        coarse = torch.zeros((B, 1500), device=device, dtype=torch.float32)
        mz_bin = mz_f.long()
        m_ok = valid & (mz_bin >= 0) & (mz_bin < 1000)
        coarse.scatter_add_(1, mz_bin.clamp(0, 999), w * m_ok.float())

        nl_bin = nl_f.long()
        n_ok = valid & (nl_bin >= 0) & (nl_bin < 500)
        coarse.scatter_add_(1, 1000 + nl_bin.clamp(0, 499), w * n_ok.float())
        coarse = torch.log1p(coarse)

        # 2) Medium 0.2 Da diagnostic low-mass peaks [40..340 Da) -> 1500 bins
        low_mz = torch.zeros((B, 1500), device=device, dtype=torch.float32)
        lm_bin = ((mz_f - 40.0) * 5.0).long()
        lm_ok = valid & (lm_bin >= 0) & (lm_bin < 1500)
        low_mz.scatter_add_(1, lm_bin.clamp(0, 1499), w * lm_ok.float())
        low_mz = torch.log1p(low_mz)

        # 3) Fine 0.1 Da diagnostic neutral losses [0..200 Da) -> 2000 bins
        fine_nl = torch.zeros((B, 2000), device=device, dtype=torch.float32)
        fn_bin = (nl_f * 10.0).long()
        fn_ok = valid & (fn_bin >= 0) & (fn_bin < 2000)
        fine_nl.scatter_add_(1, fn_bin.clamp(0, 1999), w * fn_ok.float())
        fine_nl = torch.log1p(fine_nl)

        h_c = self.coarse_proj(coarse)
        h_l = self.low_mz_proj(low_mz)
        cn = self.nl_conv(fine_nl.unsqueeze(1))
        cn_cat = torch.cat([self.nl_pool_avg(cn), self.nl_pool_max(cn)], dim=1).flatten(1)
        h_n = self.nl_proj(cn_cat)
        return self.fuse(torch.cat([h_c, h_l, h_n], dim=-1))


class SpectrumCandidateModelV90(nn.Module):
    """Scorer v90 dual-stream spectrum encoder + rich molecule ResMLP + triple-signal head."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg.get("width", 384))
        emb = int(cfg.get("embedding", 384))
        mol_w = int(cfg.get("mol_width", 512))
        cross_d = int(cfg.get("cross_dim", 256))
        drop = float(cfg.get("dropout", 0.10))
        mol_drop = float(cfg.get("mol_dropout", 0.15))
        n_freq = int(cfg.get("n_freq", 16))
        self.d = d
        self.emb = emb
        self.aux_fp_bits = AUX_FP_BITS
        self.desc_dim = DESC_DIM

        # 16 log-spaced wavelengths from 2000 Da down to 0.02 Da (exact mass defects!)
        wavelengths = torch.logspace(math.log10(2000.0), math.log10(0.02), n_freq, dtype=torch.float32)
        self.register_buffer("omega", (2.0 * math.pi) / wavelengths)
        # Learnable smooth frequency gates (coarse-to-fine friendly initialization)
        init_gate = torch.linspace(1.0, 0.35, n_freq, dtype=torch.float32)
        self.mz_freq_gate = nn.Parameter(init_gate.clone())
        self.nl_freq_gate = nn.Parameter(init_gate.clone())

        # Peak input: 10 continuous + 4*n_freq sinusoidal (sin/cos for mz and nl_prec)
        peak_in = 10 + 4 * n_freq
        self.peak_in = nn.Sequential(
            nn.Linear(peak_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.meta_enc = nn.Sequential(
            nn.Linear(META_DIM, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.instr_emb = nn.Embedding(NUM_INSTRUMENTS, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))

        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=int(cfg.get("heads", 8)),
            dim_feedforward=d * 4,
            dropout=drop,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=int(cfg.get("layers", 5)),
            enable_nested_tensor=False,
        )
        self.spec_norm = nn.LayerNorm(d)
        self.peak_pool_attn = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.binned_stream = MultiResBinnedStream(d, dropout=drop)

        self.spec_fuse = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        # Learned multi-spectrum attention pooling across 1..K scans of the same molecule
        self.multi_spec_attn = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.Tanh(),
            nn.Linear(d // 2, 1),
        )

        # Spectrum output heads
        self.spec_proj = nn.Linear(d, emb)
        self.fp_head = nn.Linear(d, AUX_FP_BITS)
        self.desc_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, DESC_DIM))
        self.cross_q_proj = nn.Sequential(nn.Linear(d, cross_d), nn.LayerNorm(cross_d))

        # Molecule encoder: multi-radius binary+count Morgan (r=1,2,3) + AtomPair + RDKit+MACCS + 48 desc
        self.proj_m1 = nn.Sequential(nn.Linear(M1_BITS * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(mol_drop))
        self.proj_m2 = nn.Sequential(nn.Linear(M2_BITS * 2, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(mol_drop))
        self.proj_m3 = nn.Sequential(nn.Linear(M3_BITS * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(mol_drop))
        self.proj_ap = nn.Sequential(nn.Linear(AP_BITS, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(mol_drop))
        self.proj_rm = nn.Sequential(nn.Linear(RD_MACCS_BITS, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(mol_drop))
        self.proj_desc = nn.Sequential(
            nn.Linear(DESC_DIM, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU()
        )
        self.mol_in = nn.Linear(256 + 384 + 256 + 256 + 256 + 128, mol_w)
        self.mol_blocks = nn.Sequential(
            ResBlock(mol_w, mol_w * 2, mol_drop),
            ResBlock(mol_w, mol_w * 2, mol_drop),
            ResBlock(mol_w, mol_w * 2, mol_drop),
        )
        self.mol_norm = nn.LayerNorm(mol_w)
        self.mol_proj = nn.Linear(mol_w, emb)
        self.cross_m_proj = nn.Sequential(nn.Linear(mol_w, cross_d), nn.LayerNorm(cross_d))

        # Lightweight Cross-Gated Hadamard + Difference Interaction Head
        self.cross_mlp = nn.Sequential(
            nn.Linear(cross_d * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(128, 1),
        )
        nn.init.normal_(self.cross_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cross_mlp[-1].bias)

        # Calibrated scoring scale parameters & fixed training priors
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))
        self.fp_scale_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.desc_scale_raw = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.register_buffer("fp_prior_logit", torch.zeros(AUX_FP_BITS, dtype=torch.float32))
        self.register_buffer("desc_mean", torch.zeros(DESC_DIM, dtype=torch.float32))
        self.register_buffer("desc_std", torch.ones(DESC_DIM, dtype=torch.float32))

    def set_priors(self, fp_prior_logit: torch.Tensor, desc_mean: torch.Tensor, desc_std: torch.Tensor):
        self.fp_prior_logit.copy_(fp_prior_logit.to(self.fp_prior_logit.device, dtype=torch.float32))
        self.desc_mean.copy_(desc_mean.to(self.desc_mean.device, dtype=torch.float32))
        self.desc_std.copy_(desc_std.clamp_min(1e-4).to(self.desc_std.device, dtype=torch.float32))

    def standardize_desc(self, desc: torch.Tensor) -> torch.Tensor:
        return ((desc.float() - self.desc_mean) / self.desc_std).clamp(-8.0, 8.0)

    def build_peak_tensors(
        self,
        raw_peaks: torch.Tensor,
        lengths: torch.Tensor,
        meta: torch.Tensor,
        augment: bool = False,
    ):
        """Construct exact float32 peak features + multi-scale sinusoidal encodings on device.

        raw_peaks: [B, L, 2] float32 -> (mz, norm_it)
        lengths: [B] long
        meta: [B, 12] float32 -> meta[:,0]=prec/1000, meta[:,1]=neut/1000
        """
        B, L, _ = raw_peaks.shape
        device = raw_peaks.device
        pos = torch.arange(L, device=device)[None, :]
        valid = pos < lengths[:, None]

        mz = raw_peaks[:, :, 0].float()
        it = raw_peaks[:, :, 1].float().clamp_min(0.0)

        if augment and self.training:
            # 1) Realistic 10 ppm m/z jitter (std = 4 ppm)
            mz = mz * (1.0 + 4e-6 * torch.randn_like(mz))
            # 2) Lognormal intensity jitter (std = 0.12)
            it = it * torch.exp(0.12 * torch.randn_like(it))
            # 3) Random peak dropout (~10% of non-base peaks, preserving at least 3 peaks)
            keep_prob = torch.rand_like(it) > 0.10
            is_top = (it >= 0.99 * it.max(dim=1, keepdim=True).values) | (lengths[:, None] <= 4)
            drop_mask = valid & (keep_prob | is_top)
            # Ensure valid never empties
            valid = torch.where(drop_mask.sum(dim=1, keepdim=True) >= 3, drop_mask, valid)
            it = it * valid.float()
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)

        prec = (meta[:, 0:1].float() * 1000.0).clamp_min(1.0)
        neut = (meta[:, 1:2].float() * 1000.0).clamp_min(1.0)
        nl_prec = prec - mz
        nl_neut = neut - mz

        sqrt_it = it.sqrt()
        log_it = torch.log1p(100.0 * it) / math.log(101.0)
        tic = (it * valid.float()).sum(dim=1, keepdim=True).clamp_min(1e-8)
        tic_it = it / tic
        # Intensity rank normalized in [0, 1]
        order = torch.argsort(-it.masked_fill(~valid, -1.0), dim=1)
        ranks = torch.empty(order.shape, device=device, dtype=torch.float32)
        ranks.scatter_(1, order, torch.arange(L, device=device, dtype=torch.float32)[None, :].expand(B, L))
        rank_norm = ranks / lengths.float().clamp_min(1.0)[:, None]
        is_prec = (mz - prec).abs().lt(0.05).float()
        # Kendrick CH2 mass defect in [-0.5, 0.5]
        km = mz * (14.0 / 14.01565)
        kmd = (km - torch.round(km))

        cont = torch.stack(
            [
                mz / 1000.0,
                nl_prec / 1000.0,
                nl_neut / 1000.0,
                (mz / prec).clamp(0.0, 2.0),
                sqrt_it,
                log_it,
                tic_it,
                rank_norm,
                is_prec,
                kmd,
            ],
            dim=-1,
        )

        # Multi-scale sinusoidal encodings in float32 (exact mass-defect resolution down to 0.02 Da!)
        mz_ang = mz.unsqueeze(-1) * self.omega  # [B, L, n_freq]
        nl_ang = nl_prec.unsqueeze(-1) * self.omega
        mg = self.mz_freq_gate.float()[None, None, :]
        ng = self.nl_freq_gate.float()[None, None, :]
        sin_feats = torch.cat(
            [
                torch.sin(mz_ang) * mg,
                torch.cos(mz_ang) * mg,
                torch.sin(nl_ang) * ng,
                torch.cos(nl_ang) * ng,
            ],
            dim=-1,
        )
        peak_x = torch.cat([cont, sin_feats], dim=-1) * valid.unsqueeze(-1).float()
        return peak_x, mz, nl_prec, sqrt_it, valid

    def encode_single_spectra(
        self,
        raw_peaks: torch.Tensor,
        lengths: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
        instrument: torch.Tensor,
        augment: bool = False,
    ) -> torch.Tensor:
        """Encode individual spectra into hidden vectors h_spec [S, d]."""
        peak_x, mz, nl_prec, sqrt_it, valid = self.build_peak_tensors(raw_peaks, lengths, meta, augment=augment)
        tokens = self.peak_in(peak_x)
        cond = self.meta_enc(meta) + self.adduct_emb(adduct.clamp(0, NUM_ADDUCTS - 1)) + self.instr_emb(
            instrument.clamp(0, NUM_INSTRUMENTS - 1)
        )
        cls_tok = self.cls.expand(len(raw_peaks), -1, -1) + cond[:, None, :]
        seq = torch.cat([cls_tok, tokens], dim=1)
        pad_mask = torch.cat([torch.zeros((len(raw_peaks), 1), device=raw_peaks.device, dtype=torch.bool), ~valid], dim=1)
        out = self.spec_norm(self.transformer(seq, src_key_padding_mask=pad_mask))
        h_cls = out[:, 0]
        h_peaks = out[:, 1:]
        attn_logits = self.peak_pool_attn(h_peaks).squeeze(-1).masked_fill(~valid, -1e4)
        attn_w = torch.softmax(attn_logits, dim=1)
        h_attn = torch.einsum("bl,bld->bd", attn_w, h_peaks)
        h_bin = self.binned_stream(mz, nl_prec, sqrt_it, valid)
        h_spec = self.spec_fuse(torch.cat([h_cls, h_attn, h_bin], dim=-1)) + cond
        return h_spec

    def pool_molecule_spectra(
        self,
        h_spec: torch.Tensor,
        mol_seg_ids: torch.Tensor,
        num_mols: int,
    ) -> torch.Tensor:
        """Attention-pool K_i spectra per molecule cleanly using segment softmax."""
        scores = self.multi_spec_attn(h_spec).squeeze(-1).float()  # [S]
        with torch.no_grad():
            seg_max = torch.full((num_mols,), -1e9, device=h_spec.device, dtype=torch.float32)
            seg_max.scatter_reduce_(0, mol_seg_ids, scores.detach(), reduce="amax", include_self=True)
        exp_s = torch.exp((scores - seg_max[mol_seg_ids]).clamp(-20.0, 0.0))
        seg_sum = torch.zeros((num_mols,), device=h_spec.device, dtype=torch.float32)
        seg_sum.scatter_add_(0, mol_seg_ids, exp_s)
        w = (exp_s / seg_sum[mol_seg_ids].clamp_min(1e-8)).to(h_spec.dtype)
        h_mol = torch.zeros((num_mols, h_spec.shape[1]), device=h_spec.device, dtype=h_spec.dtype)
        h_mol.index_add_(0, mol_seg_ids, h_spec * w[:, None])
        return h_mol

    def project_spectrum_heads(self, h_q: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "h_q": h_q,
            "z_q": F.normalize(self.spec_proj(h_q), dim=-1),
            "p_fp": self.fp_head(h_q),
            "d_hat": self.desc_head(h_q),
            "u_q": self.cross_q_proj(h_q),
        }

    def encode_spectra_grouped(
        self,
        raw_peaks: torch.Tensor,
        lengths: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
        instrument: torch.Tensor,
        mol_seg_ids: torch.Tensor | None = None,
        num_mols: int | None = None,
        augment: bool = False,
    ) -> dict[str, torch.Tensor]:
        h_spec = self.encode_single_spectra(raw_peaks, lengths, meta, adduct, instrument, augment=augment)
        if mol_seg_ids is not None:
            n_m = int(num_mols) if num_mols is not None else int(mol_seg_ids.max().item()) + 1
            h_q = self.pool_molecule_spectra(h_spec, mol_seg_ids, n_m)
        else:
            h_q = h_spec
        return self.project_spectrum_heads(h_q)

    def encode_molecules(
        self,
        m1_cnt: torch.Tensor,
        m2_cnt: torch.Tensor,
        m3_cnt: torch.Tensor,
        ap_cnt: torch.Tensor,
        rd_maccs_bits: torch.Tensor,
        desc: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode candidate molecules from compact uint8 counts + binary bits + descriptors."""
        m1_f = m1_cnt.float()
        m2_f = m2_cnt.float()
        m3_f = m3_cnt.float()
        ap_f = torch.log1p(ap_cnt.float()) / 3.0

        m1_in = torch.cat([(m1_f > 0).float(), torch.log1p(m1_f) / 3.0], dim=-1)
        m2_in = torch.cat([(m2_f > 0).float(), torch.log1p(m2_f) / 3.0], dim=-1)
        m3_in = torch.cat([(m3_f > 0).float(), torch.log1p(m3_f) / 3.0], dim=-1)
        rm_f = rd_maccs_bits.float()
        d_std = self.standardize_desc(desc)

        h = torch.cat(
            [
                self.proj_m1(m1_in),
                self.proj_m2(m2_in),
                self.proj_m3(m3_in),
                self.proj_ap(ap_f),
                self.proj_rm(rm_f),
                self.proj_desc(d_std),
            ],
            dim=-1,
        )
        h = self.mol_norm(self.mol_blocks(self.mol_in(h)))
        aux_fp = torch.cat([(m2_f > 0).float(), (m1_f > 0).float(), rm_f[:, RD_BITS:]], dim=-1)
        return {
            "h_m": h,
            "z_m": F.normalize(self.mol_proj(h), dim=-1),
            "u_m": self.cross_m_proj(h),
            "aux_fp": aux_fp,
            "d_std": d_std,
        }

    def score_list(
        self,
        spec_out: dict[str, torch.Tensor],
        mol_out: dict[str, torch.Tensor],
        cand_indices: torch.Tensor | None = None,
        fp_grad_scale: float = 0.25,
    ) -> dict[str, torch.Tensor]:
        """Score B queries against K candidates each.

        If cand_indices is [B, K] (indexing into unique mol_out [U, ...]), gathers per query.
        If cand_indices is None and B == 1 (inference convenience), broadcasts query 0 across all U candidates!
        """
        z_q = spec_out["z_q"]
        u_q = spec_out["u_q"]
        p_fp = spec_out["p_fp"]
        d_hat = spec_out["d_hat"]

        inv_temp = torch.exp(self.logit_scale.clamp(math.log(5.0), math.log(30.0)))
        fp_w = F.softplus(self.fp_scale_raw)
        desc_w = F.softplus(self.desc_scale_raw)

        # Keep p_fp and d_hat strictly probability/MSE calibrated while allowing gentle ranking gradient
        if self.training and fp_grad_scale < 1.0:
            p_rank = fp_grad_scale * p_fp + (1.0 - fp_grad_scale) * p_fp.detach()
            d_rank = fp_grad_scale * d_hat + (1.0 - fp_grad_scale) * d_hat.detach()
        else:
            p_rank = p_fp
            d_rank = d_hat
        llr_vec = (p_rank.float() - self.fp_prior_logit[None, :]) / math.sqrt(AUX_FP_BITS)

        if cand_indices is None:
            # Broadcast [B, ...] against all [N, ...] molecules (used at inference for B=1, N=25..256)
            z_m = mol_out["z_m"]
            u_m = mol_out["u_m"]
            aux_fp = mol_out["aux_fp"]
            d_std = mol_out["d_std"]

            s_bi = inv_temp * (z_q.float() @ z_m.float().T)  # [B, N]
            s_fp = fp_w * (llr_vec @ aux_fp.float().T)  # [B, N]
            uq_e = u_q[:, None, :].expand(-1, len(z_m), -1)
            um_e = u_m[None, :, :].expand(len(z_q), -1, -1)
            cross_in = torch.cat([uq_e * um_e, (uq_e - um_e).abs()], dim=-1)
            s_cross = self.cross_mlp(cross_in).squeeze(-1).float()  # [B, N]
            s_desc = -desc_w * ((d_rank.float()[:, None, :] - d_std.float()[None, :, :]).square().mean(dim=-1))
        else:
            # Gathered list [B, K] for training with 1 positive + K_neg hard negatives
            z_m = mol_out["z_m"][cand_indices]       # [B, K, emb]
            u_m = mol_out["u_m"][cand_indices]       # [B, K, cross_d]
            aux_fp = mol_out["aux_fp"][cand_indices]  # [B, K, AUX_FP_BITS]
            d_std = mol_out["d_std"][cand_indices]    # [B, K, DESC_DIM]

            s_bi = inv_temp * torch.einsum("bd,bkd->bk", z_q.float(), z_m.float())
            s_fp = fp_w * torch.einsum("bf,bkf->bk", llr_vec, aux_fp.float())
            uq_e = u_q[:, None, :].expand_as(u_m)
            cross_in = torch.cat([uq_e * u_m, (uq_e - u_m).abs()], dim=-1)
            s_cross = self.cross_mlp(cross_in).squeeze(-1).float()
            s_desc = -desc_w * ((d_rank.float()[:, None, :] - d_std.float()).square().mean(dim=-1))

        s_total = s_bi + s_cross + s_fp + s_desc
        return {
            "total": s_total,
            "bi": s_bi,
            "cross": s_cross,
            "fp": s_fp,
            "desc": s_desc,
        }


# Alias for interface compatibility
SpectrumCandidateModel = SpectrumCandidateModelV90


# ---------------------------------------------------------------------------
# Exact Legacy v80 Architecture (verbatim from popwenman/casmi26-scorer-train-v80)
# Included ONLY for strict apples-to-apples benchmark comparison on identical splits.
# ---------------------------------------------------------------------------
class LegacyV80Model(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = cfg["width"]
        self.cfg = cfg
        self.register_buffer("freq", 2.0 ** torch.arange(10).float())
        self.peak = nn.Linear(44, d)
        self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(11, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, cfg["heads"], d * 4, cfg["dropout"], batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, cfg["embedding"])
        self.fp_head = nn.Linear(d, cfg["fp_bits"])
        self.molecule = nn.Sequential(
            nn.Linear(cfg["fp_bits"], 512),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(512, cfg["embedding"]),
        )

    def encode_spectra(self, x, lengths, meta, adduct):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], -1)
        tokens = self.peak(p)
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], 1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
        h = self.norm(self.transformer(tokens, src_key_padding_mask=mask)[:, 0])
        return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp):
        return F.normalize(self.molecule(fp), dim=-1)
