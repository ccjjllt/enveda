"""Scorer v91 neural architecture: Heterogeneous Dual-Stream Peak + Explicit Neutral-Loss
Fourier Transformer with Pairwise Delta-m/z Relative Attention Bias, 32-Diagnostic NP
Neutral-Loss RBF Bank, Dual-NL Binned Conv1D, View-Gated SwiGLU Molecule Tower, and
Asymmetric Bilinear+Hadamard Calibrated Bayes LLR Scoring.

Also preserves SpectrumCandidateModelV90Base & LegacyV80Model so loading v91's model_v90.py
in a shared Site-2 inference process remains 100% backward-compatible with v90 checkpoints!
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

# 32 canonical organic & natural-product diagnostic neutral losses (exact monoisotopic Da)
DIAG_NL_MASSES = (
    15.023475,   # CH3 radical
    16.031300,   # CH4
    17.026549,   # NH3
    18.010565,   # H2O
    26.015650,   # C2H2
    27.994915,   # CO
    28.031300,   # C2H4
    30.010565,   # CH2O
    32.026215,   # CH3OH
    36.021129,   # 2*H2O
    42.010565,   # C2H2O (ketene / acetyl)
    42.046950,   # C3H6
    43.989829,   # CO2
    46.005479,   # HCOOH
    54.031694,   # 3*H2O
    56.062600,   # C4H8
    60.021129,   # CH3COOH
    68.062600,   # C5H8 (isoprene / prenyl)
    79.956815,   # SO3
    79.966331,   # HPO3
    86.000394,   # malonyl (C3H2O3)
    97.976895,   # H3PO4
    132.042259,  # pentose (C5H8O4)
    146.036779,  # coumaroyl (C9H6O2)
    146.057909,  # deoxyhexose / rhamnose (C6H10O4)
    152.010959,  # galloyl (C7H4O4)
    162.031694,  # caffeoyl (C9H6O3)
    162.052823,  # hexose (C6H10O5)
    176.032088,  # glucuronyl (C6H8O6)
    176.047344,  # feruloyl (C10H8O3)
    203.079373,  # HexNAc (C8H13NO5)
    308.110732,  # rutinose / hexose+deoxyhexose (C12H20O9)
)

# 14 canonical pairwise peak-to-peak sequential fragmentation steps (exact Da)
STEP_DMZ_MASSES = (
    14.015650,   # CH2 homologation
    15.023475,   # CH3
    17.026549,   # NH3
    18.010565,   # H2O
    26.015650,   # C2H2
    27.994915,   # CO
    28.031300,   # C2H4
    30.010565,   # CH2O
    42.010565,   # C2H2O
    43.989829,   # CO2
    68.062600,   # C5H8 (prenyl)
    132.042259,  # pentose
    146.057909,  # deoxyhexose
    162.052823,  # hexose
)


# ---------------------------------------------------------------------------
# Scorer v91 Building Blocks
# ---------------------------------------------------------------------------
class SwiGLUResBlock(nn.Module):
    """Pre-LN SwiGLU Residual MLP block."""

    def __init__(self, dim: int, hidden: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w_gate_val = nn.Linear(dim, hidden * 2)
        self.drop1 = nn.Dropout(dropout)
        self.w_out = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.w_gate_val(h).chunk(2, dim=-1)
        h = self.drop1(F.silu(a) * b)
        return x + self.drop2(self.w_out(h))


class RelBiasTransformerLayer(nn.Module):
    """Pre-LN Transformer Encoder Layer supporting additive pairwise attention bias via fast SDPA."""

    def __init__(self, d_model: int, nhead: int, ffn_mult: float = 3.0, dropout: float = 0.10):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.drop_p = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop_attn = nn.Dropout(dropout)

        ffn_hidden = int(round(d_model * ffn_mult))
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_in = nn.Linear(d_model, ffn_hidden * 2)
        self.drop_ffn1 = nn.Dropout(dropout)
        self.ffn_out = nn.Linear(ffn_hidden, d_model)
        self.drop_ffn2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, hd]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        mask_use = attn_mask.to(q.dtype) if attn_mask is not None else None
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask_use,
            dropout_p=self.drop_p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop_attn(self.out_proj(attn_out))

        h2 = self.norm2(x)
        a, b = self.ffn_in(h2).chunk(2, dim=-1)
        h2 = self.drop_ffn1(F.silu(a) * b)
        x = x + self.drop_ffn2(self.ffn_out(h2))
        return x


class DualNLBinnedStream(nn.Module):
    """Multi-resolution binned peak + dual neutral-loss (loss_da & nl_from_M) encoder."""

    def __init__(self, out_dim: int, dropout: float = 0.10):
        super().__init__()
        # Coarse 1.0 Da: mz[0..1000) + loss_da[0..500) + nl_from_M[0..500) = 2000 bins
        self.coarse_proj = nn.Sequential(
            nn.Linear(2000, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # Medium 0.2 Da low-mass diagnostic ions [40..340 Da) = 1500 bins
        self.low_mz_proj = nn.Sequential(
            nn.Linear(1500, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # Fine 0.1 Da 2-channel Conv1d over BOTH loss_da[0..220 Da) & nl_from_M[0..220 Da)
        self.nl_conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.nl_pool_avg = nn.AdaptiveAvgPool1d(16)
        self.nl_pool_max = nn.AdaptiveMaxPool1d(16)
        self.nl_proj = nn.Sequential(
            nn.Linear(64 * 32, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(256 + 192 + 256, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        mz: torch.Tensor,
        loss_da: torch.Tensor,
        nl_from_M: torch.Tensor,
        sqrt_it: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        B = mz.shape[0]
        device = mz.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            w = (sqrt_it * valid.float()).float()
            mz_f = mz.float()
            ld_f = loss_da.float()
            nm_f = nl_from_M.float()

            coarse = torch.zeros((B, 2000), device=device, dtype=torch.float32)
            mz_bin = mz_f.long()
            m_ok = valid & (mz_bin >= 0) & (mz_bin < 1000)
            coarse.scatter_add_(1, mz_bin.clamp(0, 999), w * m_ok.float())

            ld_bin = ld_f.long()
            ld_ok = valid & (ld_bin >= 0) & (ld_bin < 500)
            coarse.scatter_add_(1, 1000 + ld_bin.clamp(0, 499), w * ld_ok.float())

            nm_bin = nm_f.long()
            nm_ok = valid & (nm_bin >= 0) & (nm_bin < 500)
            coarse.scatter_add_(1, 1500 + nm_bin.clamp(0, 499), w * nm_ok.float())
            coarse = torch.log1p(coarse)

            low_mz = torch.zeros((B, 1500), device=device, dtype=torch.float32)
            lm_bin = ((mz_f - 40.0) * 5.0).long()
            lm_ok = valid & (lm_bin >= 0) & (lm_bin < 1500)
            low_mz.scatter_add_(1, lm_bin.clamp(0, 1499), w * lm_ok.float())
            low_mz = torch.log1p(low_mz)

            fine_nl = torch.zeros((B, 2, 2200), device=device, dtype=torch.float32)
            f0 = (ld_f * 10.0).long()
            f0_ok = valid & (f0 >= 0) & (f0 < 2200)
            fine_nl[:, 0].scatter_add_(1, f0.clamp(0, 2199), w * f0_ok.float())
            f1 = (nm_f * 10.0).long()
            f1_ok = valid & (f1 >= 0) & (f1 < 2200)
            fine_nl[:, 1].scatter_add_(1, f1.clamp(0, 2199), w * f1_ok.float())
            fine_nl = torch.log1p(fine_nl)

        h_c = self.coarse_proj(coarse)
        h_l = self.low_mz_proj(low_mz)
        cn = self.nl_conv(fine_nl)
        cn_cat = torch.cat([self.nl_pool_avg(cn), self.nl_pool_max(cn)], dim=1).flatten(1)
        h_n = self.nl_proj(cn_cat)
        return self.fuse(torch.cat([h_c, h_l, h_n], dim=-1))


class SpectrumCandidateModelV91(nn.Module):
    """Scorer v91: Explicit Dual-Stream Peak + Neutral-Loss Fourier Transformer."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg.get("width", 384))
        d_nl = int(cfg.get("nl_width", 256))
        heads = int(cfg.get("heads", 8))
        nl_heads = int(cfg.get("nl_heads", 8))
        n_layers = int(cfg.get("layers", 4))
        n_nl_layers = int(cfg.get("nl_layers", 2))
        emb = int(cfg.get("embedding", 384))
        mol_w = int(cfg.get("mol_width", 512))
        cross_d = int(cfg.get("cross_dim", 256))
        drop = float(cfg.get("dropout", 0.10))
        mol_drop = float(cfg.get("mol_dropout", 0.15))
        n_freq = int(cfg.get("n_freq", 16))
        self.d = d
        self.d_nl = d_nl
        self.heads = heads
        self.emb = emb
        self.aux_fp_bits = AUX_FP_BITS
        self.desc_dim = DESC_DIM

        # 16 log-spaced wavelengths from 2000 Da down to 0.015 Da (sub-mDa exact mass defect!)
        wavelengths = torch.logspace(math.log10(2000.0), math.log10(0.015), n_freq, dtype=torch.float32)
        self.register_buffer("omega", (2.0 * math.pi) / wavelengths)
        self.register_buffer("diag_nl_masses", torch.tensor(DIAG_NL_MASSES, dtype=torch.float32))
        self.register_buffer("step_dmz_masses", torch.tensor(STEP_DMZ_MASSES, dtype=torch.float32))

        init_gate = torch.linspace(1.0, 0.35, n_freq, dtype=torch.float32)
        self.mz_freq_gate = nn.Parameter(init_gate.clone())
        self.loss_freq_gate = nn.Parameter(init_gate.clone())
        self.nlM_freq_gate = nn.Parameter(init_gate.clone())

        n_diag_rbf = len(DIAG_NL_MASSES) * 2  # 64 (fine 0.015 Da + med 0.08 Da)
        # Stream A (Peak): 12 cont + 6*n_freq Fourier (mz, loss_da, nl_from_M) + 64 diag NL RBF
        peak_in_dim = 12 + 6 * n_freq + n_diag_rbf
        self.peak_in = nn.Sequential(
            nn.Linear(peak_in_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Stream B (Pure Neutral-Loss): 9 cont + 4*n_freq Fourier (loss_da, nl_from_M) + 64 diag NL RBF
        nl_in_dim = 9 + 4 * n_freq + n_diag_rbf
        self.nl_in = nn.Sequential(
            nn.Linear(nl_in_dim, d_nl),
            nn.LayerNorm(d_nl),
            nn.SiLU(),
            nn.Linear(d_nl, d_nl),
        )

        # Pairwise delta-m/z attention bias projection (14 step RBFs + log_dmz + d_kmd = 16 -> heads)
        self.pair_bias_proj = nn.Linear(len(STEP_DMZ_MASSES) + 2, heads, bias=False)
        nn.init.normal_(self.pair_bias_proj.weight, mean=0.0, std=0.05)

        self.meta_enc = nn.Sequential(
            nn.Linear(META_DIM, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.instr_emb = nn.Embedding(NUM_INSTRUMENTS, d)
        self.cls_peak = nn.Parameter(torch.zeros(1, 1, d))
        self.cls_nl = nn.Parameter(torch.zeros(1, 1, d_nl))
        self.cond_to_nl = nn.Linear(d, d_nl)

        self.peak_layers = nn.ModuleList(
            [RelBiasTransformerLayer(d, heads, ffn_mult=3.0, dropout=drop) for _ in range(n_layers)]
        )
        self.peak_norm = nn.LayerNorm(d)
        self.peak_pool_attn = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

        self.nl_layers = nn.ModuleList(
            [RelBiasTransformerLayer(d_nl, nl_heads, ffn_mult=3.0, dropout=drop) for _ in range(n_nl_layers)]
        )
        self.nl_norm = nn.LayerNorm(d_nl)
        self.nl_pool_attn = nn.Sequential(nn.Linear(d_nl, d_nl // 2), nn.Tanh(), nn.Linear(d_nl // 2, 1))

        self.binned_stream = DualNLBinnedStream(d, dropout=drop)

        # Gated SwiGLU cross-stream fusion: [h_p_cls(d), h_p_attn(d), h_nl_cls(d_nl), h_nl_attn(d_nl), h_bin(d)]
        fuse_in = d * 3 + d_nl * 2
        self.spec_fuse_in = nn.Linear(fuse_in, d * 2)
        self.spec_fuse_out = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.multi_spec_attn = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.Tanh(),
            nn.Linear(d // 2, 1),
        )

        # Spectrum output heads
        self.spec_proj = nn.Linear(d, emb)
        self.fp_head = nn.Linear(d, AUX_FP_BITS)
        self.desc_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, DESC_DIM))
        self.cross_q_proj = nn.Sequential(nn.Linear(d, cross_d), nn.LayerNorm(cross_d))

        # Molecule tower: 6 chemical views + learned View-Gate + SwiGLU ResBlocks
        self.proj_m1 = nn.Sequential(nn.Linear(M1_BITS * 2, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(mol_drop))
        self.proj_m2 = nn.Sequential(nn.Linear(M2_BITS * 2, 384), nn.LayerNorm(384), nn.SiLU(), nn.Dropout(mol_drop))
        self.proj_m3 = nn.Sequential(nn.Linear(M3_BITS * 2, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(mol_drop))
        self.proj_ap = nn.Sequential(nn.Linear(AP_BITS, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(mol_drop))
        self.proj_rm = nn.Sequential(nn.Linear(RD_MACCS_BITS, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(mol_drop))
        self.proj_desc = nn.Sequential(
            nn.Linear(DESC_DIM, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU()
        )
        view_total = 256 + 384 + 256 + 256 + 256 + 128
        self.view_gate = nn.Sequential(nn.Linear(view_total, 64), nn.SiLU(), nn.Linear(64, 6))
        self.mol_in = nn.Linear(view_total, mol_w)
        self.mol_blocks = nn.Sequential(
            SwiGLUResBlock(mol_w, mol_w * 2, mol_drop),
            SwiGLUResBlock(mol_w, mol_w * 2, mol_drop),
            SwiGLUResBlock(mol_w, mol_w * 2, mol_drop),
        )
        self.mol_norm = nn.LayerNorm(mol_w)
        self.mol_proj = nn.Linear(mol_w, emb)
        self.cross_m_proj = nn.Sequential(nn.Linear(mol_w, cross_d), nn.LayerNorm(cross_d))

        # Asymmetric Bilinear + Hadamard + AbsDiff Cross Interaction Head
        self.bil_q = nn.Linear(cross_d, cross_d, bias=False)
        self.bil_m = nn.Linear(cross_d, cross_d, bias=False)
        self.cross_mlp = nn.Sequential(
            nn.Linear(cross_d * 3, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(160, 1),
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
        """Construct exact float32 tri-coordinate peak & NL features + diagnostic RBF + pairwise features."""
        B, L, _ = raw_peaks.shape
        device = raw_peaks.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            pos = torch.arange(L, device=device)[None, :]
            valid = pos < lengths[:, None]

            mz = raw_peaks[:, :, 0].float()
            it = raw_peaks[:, :, 1].float().clamp_min(0.0)

            if augment and self.training:
                mz = mz * (1.0 + 4e-6 * torch.randn_like(mz))
                it = it * torch.exp(0.12 * torch.randn_like(it))
                keep_prob = torch.rand_like(it) > 0.10
                is_top = (it >= 0.99 * it.max(dim=1, keepdim=True).values) | (lengths[:, None] <= 4)
                drop_mask = valid & (keep_prob | is_top)
                valid = torch.where(drop_mask.sum(dim=1, keepdim=True) >= 3, drop_mask, valid)
                it = it * valid.float()
                it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)

            prec = (meta[:, 0:1].float() * 1000.0).clamp_min(1.0)
            neut = (meta[:, 1:2].float() * 1000.0).clamp_min(1.0)
            pol = meta[:, 7:8].float()
            proton_shift = pol * 1.007276

            signed_loss = prec - mz
            loss_da = signed_loss.clamp_min(0.0)
            nl_from_M = (neut - (mz - proton_shift)).clamp_min(0.0)

            sqrt_it = it.sqrt()
            log_it = torch.log1p(100.0 * it) / math.log(101.0)
            tic = (it * valid.float()).sum(dim=1, keepdim=True).clamp_min(1e-8)
            tic_it = it / tic
            order = torch.argsort(-it.masked_fill(~valid, -1.0), dim=1)
            ranks = torch.empty(order.shape, device=device, dtype=torch.float32)
            ranks.scatter_(1, order, torch.arange(L, device=device, dtype=torch.float32)[None, :].expand(B, L))
            rank_norm = ranks / lengths.float().clamp_min(1.0)[:, None]
            is_prec = (mz - prec).abs().lt(0.05).float()

            km_mz = mz * (14.0 / 14.01565)
            kmd_mz = km_mz - torch.round(km_mz)
            km_nl = nl_from_M * (14.0 / 14.01565)
            kmd_nl = km_nl - torch.round(km_nl)

            # Diagnostic 32-loss Gaussian RBF bank at fine (0.015 Da) & med (0.08 Da) scales
            with torch.no_grad():
                d_ld = (loss_da.unsqueeze(-1) - self.diag_nl_masses[None, None, :]).square()
                d_nm = (nl_from_M.unsqueeze(-1) - self.diag_nl_masses[None, None, :]).square()
                d_min = torch.minimum(d_ld, d_nm)
                rbf_fine = torch.exp(-d_min / (2.0 * (0.015 ** 2)))
                rbf_med = torch.exp(-d_min / (2.0 * (0.080 ** 2)))
                diag_rbf = torch.cat([rbf_fine, rbf_med], dim=-1)  # [B, L, 64]

                # Pairwise delta-m/z diagnostic features [B, L, L, 16] (non-grad static inputs -> low VRAM!)
                dmz = (mz[:, :, None] - mz[:, None, :]).abs()  # [B, L, L]
                dkmd = (kmd_mz[:, :, None] - kmd_mz[:, None, :]).abs().unsqueeze(-1)
                log_dmz = (torch.log1p(dmz) / 7.0).unsqueeze(-1)
                step_d2 = (dmz.unsqueeze(-1) - self.step_dmz_masses[None, None, None, :]).square()
                step_rbf = torch.exp(-step_d2 / (2.0 * (0.025 ** 2)))
                pair_feat = torch.cat([step_rbf, log_dmz, dkmd], dim=-1)  # [B, L, L, 16]

            # Exact float32 tri-coordinate sinusoidal Fourier encodings
            mz_ang = mz.unsqueeze(-1) * self.omega
            ld_ang = loss_da.unsqueeze(-1) * self.omega
            nm_ang = nl_from_M.unsqueeze(-1) * self.omega
            mg = self.mz_freq_gate.float()[None, None, :]
            lg = self.loss_freq_gate.float()[None, None, :]
            ng = self.nlM_freq_gate.float()[None, None, :]

            mz_sin = torch.cat([torch.sin(mz_ang) * mg, torch.cos(mz_ang) * mg], dim=-1)
            nl_sin = torch.cat(
                [
                    torch.sin(ld_ang) * lg,
                    torch.cos(ld_ang) * lg,
                    torch.sin(nm_ang) * ng,
                    torch.cos(nm_ang) * ng,
                ],
                dim=-1,
            )

            peak_cont = torch.stack(
                [
                    mz / 1000.0,
                    loss_da / 1000.0,
                    nl_from_M / 1000.0,
                    signed_loss / 1000.0,
                    (mz / prec).clamp(0.0, 2.0),
                    sqrt_it,
                    log_it,
                    tic_it,
                    rank_norm,
                    is_prec,
                    kmd_mz,
                    kmd_nl,
                ],
                dim=-1,
            )
            nl_cont = torch.stack(
                [
                    loss_da / 1000.0,
                    nl_from_M / 1000.0,
                    (loss_da / prec).clamp(0.0, 2.0),
                    (nl_from_M / neut).clamp(0.0, 2.0),
                    sqrt_it,
                    log_it,
                    tic_it,
                    rank_norm,
                    kmd_nl,
                ],
                dim=-1,
            )

            v_f = valid.unsqueeze(-1).float()
            peak_x = torch.cat([peak_cont, mz_sin, nl_sin, diag_rbf], dim=-1) * v_f
            nl_x = torch.cat([nl_cont, nl_sin, diag_rbf], dim=-1) * v_f
        return peak_x, nl_x, pair_feat, mz, loss_da, nl_from_M, sqrt_it, valid

    def encode_single_spectra(
        self,
        raw_peaks: torch.Tensor,
        lengths: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
        instrument: torch.Tensor,
        augment: bool = False,
    ) -> torch.Tensor:
        B, L, _ = raw_peaks.shape
        device = raw_peaks.device

        meta_in = meta
        instr_in = instrument.clamp(0, NUM_INSTRUMENTS - 1)
        if augment and self.training:
            # 15% random instrument_id dropout -> cross-instrument invariance (timsTOF <-> QTOF/Orbitrap)
            drop_ins = torch.rand(B, device=device) < 0.15
            instr_in = torch.where(drop_ins, torch.zeros_like(instr_in), instr_in)
            # 5% random CE dropout -> robustness when CE is missing
            drop_ce = (torch.rand(B, device=device) < 0.05).unsqueeze(-1)
            if drop_ce.any():
                meta_in = meta.clone()
                meta_in[:, 3:7] = torch.where(drop_ce, torch.zeros_like(meta_in[:, 3:7]), meta_in[:, 3:7])

        peak_x, nl_x, pair_feat, mz, loss_da, nl_from_M, sqrt_it, valid = self.build_peak_tensors(
            raw_peaks, lengths, meta_in, augment=augment
        )
        cond = self.meta_enc(meta_in) + self.adduct_emb(adduct.clamp(0, NUM_ADDUCTS - 1)) + self.instr_emb(instr_in)

        # Build additive SDPA attention mask [B, H, L+1, L+1] for Stream A (Pairwise Delta-m/z bias + padding)
        pair_bias = self.pair_bias_proj(pair_feat).permute(0, 3, 1, 2)  # [B, H, L, L]
        full_bias = torch.zeros((B, self.heads, L + 1, L + 1), device=device, dtype=pair_bias.dtype)
        full_bias[:, :, 1:, 1:] = pair_bias
        # Mask padded key columns with -1e4 (CLS col 0 is ALWAYS unmasked -> zero NaNs!)
        key_pad = torch.cat([torch.zeros((B, 1), device=device, dtype=torch.bool), ~valid], dim=1)  # [B, L+1]
        full_bias = full_bias.masked_fill(key_pad[:, None, None, :], -1e4)

        # Stream A: Fragment Ion Peak Transformer with Pairwise Delta-m/z Attention
        p_tok = self.peak_in(peak_x)
        p_cls = self.cls_peak.expand(B, -1, -1) + cond[:, None, :]
        p_seq = torch.cat([p_cls, p_tok], dim=1)
        for layer in self.peak_layers:
            p_seq = layer(p_seq, attn_mask=full_bias)
        p_seq = self.peak_norm(p_seq)
        h_p_cls = p_seq[:, 0]
        h_p_tok = p_seq[:, 1:]
        p_w = torch.softmax(self.peak_pool_attn(h_p_tok).squeeze(-1).masked_fill(~valid, -1e4), dim=1)
        h_p_attn = torch.einsum("bl,bld->bd", p_w, h_p_tok)

        # Stream B: Dedicated Neutral-Loss Fourier Transformer (strictly NO raw m/z)
        nl_mask = torch.zeros((B, 1, 1, L + 1), device=device, dtype=p_seq.dtype).masked_fill(
            key_pad[:, None, None, :], -1e4
        )
        n_tok = self.nl_in(nl_x)
        n_cls = self.cls_nl.expand(B, -1, -1) + self.cond_to_nl(cond)[:, None, :]
        n_seq = torch.cat([n_cls, n_tok], dim=1)
        for layer in self.nl_layers:
            n_seq = layer(n_seq, attn_mask=nl_mask)
        n_seq = self.nl_norm(n_seq)
        h_n_cls = n_seq[:, 0]
        h_n_tok = n_seq[:, 1:]
        n_w = torch.softmax(self.nl_pool_attn(h_n_tok).squeeze(-1).masked_fill(~valid, -1e4), dim=1)
        h_n_attn = torch.einsum("bl,bld->bd", n_w, h_n_tok)

        # Stream C: Dual Neutral-Loss + Peak Binned Conv1D Stream
        h_bin = self.binned_stream(mz, loss_da, nl_from_M, sqrt_it, valid)

        # Gated SwiGLU cross-stream fusion
        fa, fb = self.spec_fuse_in(torch.cat([h_p_cls, h_p_attn, h_n_cls, h_n_attn, h_bin], dim=-1)).chunk(2, dim=-1)
        h_spec = self.spec_fuse_out(F.silu(fa) * fb) + cond
        return h_spec

    def pool_molecule_spectra(
        self,
        h_spec: torch.Tensor,
        mol_seg_ids: torch.Tensor,
        num_mols: int,
    ) -> torch.Tensor:
        scores = self.multi_spec_attn(h_spec).squeeze(-1).float()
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
        m1_f = m1_cnt.float()
        m2_f = m2_cnt.float()
        m3_f = m3_cnt.float()
        ap_f = torch.log1p(ap_cnt.float()) / 3.0

        m1_in = torch.cat([(m1_f > 0).float(), torch.log1p(m1_f) / 3.0], dim=-1)
        m2_in = torch.cat([(m2_f > 0).float(), torch.log1p(m2_f) / 3.0], dim=-1)
        m3_in = torch.cat([(m3_f > 0).float(), torch.log1p(m3_f) / 3.0], dim=-1)
        rm_f = rd_maccs_bits.float()
        d_std = self.standardize_desc(desc)

        v0 = self.proj_m1(m1_in)
        v1 = self.proj_m2(m2_in)
        v2 = self.proj_m3(m3_in)
        v3 = self.proj_ap(ap_f)
        v4 = self.proj_rm(rm_f)
        v5 = self.proj_desc(d_std)
        vcat = torch.cat([v0, v1, v2, v3, v4, v5], dim=-1)
        vg = 2.0 * torch.sigmoid(self.view_gate(vcat))  # centered near 1.0
        h = torch.cat(
            [
                v0 * vg[:, 0:1],
                v1 * vg[:, 1:2],
                v2 * vg[:, 2:3],
                v3 * vg[:, 3:4],
                v4 * vg[:, 4:5],
                v5 * vg[:, 5:6],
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
        z_q = spec_out["z_q"]
        u_q = spec_out["u_q"]
        p_fp = spec_out["p_fp"]
        d_hat = spec_out["d_hat"]

        inv_temp = torch.exp(self.logit_scale.clamp(math.log(5.0), math.log(30.0)))
        fp_w = F.softplus(self.fp_scale_raw)
        desc_w = F.softplus(self.desc_scale_raw)

        if self.training and fp_grad_scale < 1.0:
            p_rank = fp_grad_scale * p_fp + (1.0 - fp_grad_scale) * p_fp.detach()
            d_rank = fp_grad_scale * d_hat + (1.0 - fp_grad_scale) * d_hat.detach()
        else:
            p_rank = p_fp
            d_rank = d_hat
        llr_vec = (p_rank.float() - self.fp_prior_logit[None, :]) / math.sqrt(AUX_FP_BITS)

        bq = self.bil_q(u_q)
        bm_all = self.bil_m(mol_out["u_m"])

        if cand_indices is None:
            z_m = mol_out["z_m"]
            u_m = mol_out["u_m"]
            aux_fp = mol_out["aux_fp"]
            d_std = mol_out["d_std"]

            s_bi = inv_temp * (z_q.float() @ z_m.float().T)
            s_fp = fp_w * (llr_vec @ aux_fp.float().T)
            uq_e = u_q[:, None, :].expand(-1, len(z_m), -1)
            um_e = u_m[None, :, :].expand(len(z_q), -1, -1)
            bq_e = bq[:, None, :].expand(-1, len(z_m), -1)
            bm_e = bm_all[None, :, :].expand(len(z_q), -1, -1)
            cross_in = torch.cat([uq_e * um_e, (uq_e - um_e).abs(), bq_e * bm_e], dim=-1)
            s_cross = self.cross_mlp(cross_in).squeeze(-1).float()
            s_desc = -desc_w * ((d_rank.float()[:, None, :] - d_std.float()[None, :, :]).square().mean(dim=-1))
        else:
            z_m = mol_out["z_m"][cand_indices]
            u_m = mol_out["u_m"][cand_indices]
            bm = bm_all[cand_indices]
            aux_fp = mol_out["aux_fp"][cand_indices]
            d_std = mol_out["d_std"][cand_indices]

            s_bi = inv_temp * torch.einsum("bd,bkd->bk", z_q.float(), z_m.float())
            s_fp = fp_w * torch.einsum("bf,bkf->bk", llr_vec, aux_fp.float())
            uq_e = u_q[:, None, :].expand_as(u_m)
            bq_e = bq[:, None, :].expand_as(bm)
            cross_in = torch.cat([uq_e * u_m, (uq_e - u_m).abs(), bq_e * bm], dim=-1)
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


# ---------------------------------------------------------------------------
# Backward-Compatible Scorer v90 Architecture (for shared Site-2 process safety)
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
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
    def __init__(self, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.coarse_proj = nn.Sequential(nn.Linear(1500, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout))
        self.low_mz_proj = nn.Sequential(nn.Linear(1500, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))
        self.nl_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.nl_pool_avg = nn.AdaptiveAvgPool1d(16)
        self.nl_pool_max = nn.AdaptiveMaxPool1d(16)
        self.nl_proj = nn.Sequential(nn.Linear(64 * 32, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout))
        self.fuse = nn.Sequential(nn.Linear(256 + 192 + 192, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, mz: torch.Tensor, nl_prec: torch.Tensor, sqrt_it: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B = mz.shape[0]
        device = mz.device
        w = (sqrt_it * valid.float()).float()
        mz_f = mz.float()
        nl_f = nl_prec.float()
        coarse = torch.zeros((B, 1500), device=device, dtype=torch.float32)
        mz_bin = mz_f.long()
        m_ok = valid & (mz_bin >= 0) & (mz_bin < 1000)
        coarse.scatter_add_(1, mz_bin.clamp(0, 999), w * m_ok.float())
        nl_bin = nl_f.long()
        n_ok = valid & (nl_bin >= 0) & (nl_bin < 500)
        coarse.scatter_add_(1, 1000 + nl_bin.clamp(0, 499), w * n_ok.float())
        coarse = torch.log1p(coarse)
        low_mz = torch.zeros((B, 1500), device=device, dtype=torch.float32)
        lm_bin = ((mz_f - 40.0) * 5.0).long()
        lm_ok = valid & (lm_bin >= 0) & (lm_bin < 1500)
        low_mz.scatter_add_(1, lm_bin.clamp(0, 1499), w * lm_ok.float())
        low_mz = torch.log1p(low_mz)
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


class SpectrumCandidateModelV90Base(nn.Module):
    """Exact legacy Scorer v90 architecture (kept for shared-process v90+v91 compatibility)."""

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

        wavelengths = torch.logspace(math.log10(2000.0), math.log10(0.02), n_freq, dtype=torch.float32)
        self.register_buffer("omega", (2.0 * math.pi) / wavelengths)
        init_gate = torch.linspace(1.0, 0.35, n_freq, dtype=torch.float32)
        self.mz_freq_gate = nn.Parameter(init_gate.clone())
        self.nl_freq_gate = nn.Parameter(init_gate.clone())

        peak_in = 10 + 4 * n_freq
        self.peak_in = nn.Sequential(nn.Linear(peak_in, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.meta_enc = nn.Sequential(nn.Linear(META_DIM, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.instr_emb = nn.Embedding(NUM_INSTRUMENTS, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))

        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=int(cfg.get("heads", 8)), dim_feedforward=d * 4,
            dropout=drop, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=int(cfg.get("layers", 5)), enable_nested_tensor=False)
        self.spec_norm = nn.LayerNorm(d)
        self.peak_pool_attn = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.binned_stream = MultiResBinnedStream(d, dropout=drop)
        self.spec_fuse = nn.Sequential(
            nn.Linear(d * 3, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d), nn.LayerNorm(d)
        )
        self.multi_spec_attn = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
        self.spec_proj = nn.Linear(d, emb)
        self.fp_head = nn.Linear(d, AUX_FP_BITS)
        self.desc_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, DESC_DIM))
        self.cross_q_proj = nn.Sequential(nn.Linear(d, cross_d), nn.LayerNorm(cross_d))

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
            ResBlock(mol_w, mol_w * 2, mol_drop), ResBlock(mol_w, mol_w * 2, mol_drop), ResBlock(mol_w, mol_w * 2, mol_drop)
        )
        self.mol_norm = nn.LayerNorm(mol_w)
        self.mol_proj = nn.Linear(mol_w, emb)
        self.cross_m_proj = nn.Sequential(nn.Linear(mol_w, cross_d), nn.LayerNorm(cross_d))
        self.cross_mlp = nn.Sequential(
            nn.Linear(cross_d * 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, 1)
        )
        nn.init.normal_(self.cross_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cross_mlp[-1].bias)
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

    def build_peak_tensors(self, raw_peaks: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, augment: bool = False):
        B, L, _ = raw_peaks.shape
        device = raw_peaks.device
        pos = torch.arange(L, device=device)[None, :]
        valid = pos < lengths[:, None]
        mz = raw_peaks[:, :, 0].float()
        it = raw_peaks[:, :, 1].float().clamp_min(0.0)
        if augment and self.training:
            mz = mz * (1.0 + 4e-6 * torch.randn_like(mz))
            it = it * torch.exp(0.12 * torch.randn_like(it))
            keep_prob = torch.rand_like(it) > 0.10
            is_top = (it >= 0.99 * it.max(dim=1, keepdim=True).values) | (lengths[:, None] <= 4)
            drop_mask = valid & (keep_prob | is_top)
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
        order = torch.argsort(-it.masked_fill(~valid, -1.0), dim=1)
        ranks = torch.empty(order.shape, device=device, dtype=torch.float32)
        ranks.scatter_(1, order, torch.arange(L, device=device, dtype=torch.float32)[None, :].expand(B, L))
        rank_norm = ranks / lengths.float().clamp_min(1.0)[:, None]
        is_prec = (mz - prec).abs().lt(0.05).float()
        km = mz * (14.0 / 14.01565)
        kmd = km - torch.round(km)
        cont = torch.stack(
            [mz / 1000.0, nl_prec / 1000.0, nl_neut / 1000.0, (mz / prec).clamp(0.0, 2.0),
             sqrt_it, log_it, tic_it, rank_norm, is_prec, kmd],
            dim=-1,
        )
        mz_ang = mz.unsqueeze(-1) * self.omega
        nl_ang = nl_prec.unsqueeze(-1) * self.omega
        mg = self.mz_freq_gate.float()[None, None, :]
        ng = self.nl_freq_gate.float()[None, None, :]
        sin_feats = torch.cat(
            [torch.sin(mz_ang) * mg, torch.cos(mz_ang) * mg, torch.sin(nl_ang) * ng, torch.cos(nl_ang) * ng], dim=-1
        )
        peak_x = torch.cat([cont, sin_feats], dim=-1) * valid.unsqueeze(-1).float()
        return peak_x, mz, nl_prec, sqrt_it, valid

    def encode_single_spectra(self, raw_peaks, lengths, meta, adduct, instrument, augment: bool = False):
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
        attn_w = torch.softmax(self.peak_pool_attn(h_peaks).squeeze(-1).masked_fill(~valid, -1e4), dim=1)
        h_attn = torch.einsum("bl,bld->bd", attn_w, h_peaks)
        h_bin = self.binned_stream(mz, nl_prec, sqrt_it, valid)
        return self.spec_fuse(torch.cat([h_cls, h_attn, h_bin], dim=-1)) + cond

    def pool_molecule_spectra(self, h_spec, mol_seg_ids, num_mols: int):
        scores = self.multi_spec_attn(h_spec).squeeze(-1).float()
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

    def project_spectrum_heads(self, h_q):
        return {
            "h_q": h_q,
            "z_q": F.normalize(self.spec_proj(h_q), dim=-1),
            "p_fp": self.fp_head(h_q),
            "d_hat": self.desc_head(h_q),
            "u_q": self.cross_q_proj(h_q),
        }

    def encode_spectra_grouped(self, raw_peaks, lengths, meta, adduct, instrument, mol_seg_ids=None, num_mols=None, augment=False):
        h_spec = self.encode_single_spectra(raw_peaks, lengths, meta, adduct, instrument, augment=augment)
        if mol_seg_ids is not None:
            n_m = int(num_mols) if num_mols is not None else int(mol_seg_ids.max().item()) + 1
            h_q = self.pool_molecule_spectra(h_spec, mol_seg_ids, n_m)
        else:
            h_q = h_spec
        return self.project_spectrum_heads(h_q)

    def encode_molecules(self, m1_cnt, m2_cnt, m3_cnt, ap_cnt, rd_maccs_bits, desc):
        m1_f, m2_f, m3_f = m1_cnt.float(), m2_cnt.float(), m3_cnt.float()
        ap_f = torch.log1p(ap_cnt.float()) / 3.0
        m1_in = torch.cat([(m1_f > 0).float(), torch.log1p(m1_f) / 3.0], dim=-1)
        m2_in = torch.cat([(m2_f > 0).float(), torch.log1p(m2_f) / 3.0], dim=-1)
        m3_in = torch.cat([(m3_f > 0).float(), torch.log1p(m3_f) / 3.0], dim=-1)
        rm_f = rd_maccs_bits.float()
        d_std = self.standardize_desc(desc)
        h = torch.cat(
            [self.proj_m1(m1_in), self.proj_m2(m2_in), self.proj_m3(m3_in),
             self.proj_ap(ap_f), self.proj_rm(rm_f), self.proj_desc(d_std)],
            dim=-1,
        )
        h = self.mol_norm(self.mol_blocks(self.mol_in(h)))
        aux_fp = torch.cat([(m2_f > 0).float(), (m1_f > 0).float(), rm_f[:, RD_BITS:]], dim=-1)
        return {"h_m": h, "z_m": F.normalize(self.mol_proj(h), dim=-1), "u_m": self.cross_m_proj(h), "aux_fp": aux_fp, "d_std": d_std}

    def score_list(self, spec_out, mol_out, cand_indices=None, fp_grad_scale: float = 0.25):
        z_q, u_q, p_fp, d_hat = spec_out["z_q"], spec_out["u_q"], spec_out["p_fp"], spec_out["d_hat"]
        inv_temp = torch.exp(self.logit_scale.clamp(math.log(5.0), math.log(30.0)))
        fp_w = F.softplus(self.fp_scale_raw)
        desc_w = F.softplus(self.desc_scale_raw)
        if self.training and fp_grad_scale < 1.0:
            p_rank = fp_grad_scale * p_fp + (1.0 - fp_grad_scale) * p_fp.detach()
            d_rank = fp_grad_scale * d_hat + (1.0 - fp_grad_scale) * d_hat.detach()
        else:
            p_rank, d_rank = p_fp, d_hat
        llr_vec = (p_rank.float() - self.fp_prior_logit[None, :]) / math.sqrt(AUX_FP_BITS)
        if cand_indices is None:
            z_m, u_m, aux_fp, d_std = mol_out["z_m"], mol_out["u_m"], mol_out["aux_fp"], mol_out["d_std"]
            s_bi = inv_temp * (z_q.float() @ z_m.float().T)
            s_fp = fp_w * (llr_vec @ aux_fp.float().T)
            uq_e = u_q[:, None, :].expand(-1, len(z_m), -1)
            um_e = u_m[None, :, :].expand(len(z_q), -1, -1)
            s_cross = self.cross_mlp(torch.cat([uq_e * um_e, (uq_e - um_e).abs()], dim=-1)).squeeze(-1).float()
            s_desc = -desc_w * ((d_rank.float()[:, None, :] - d_std.float()[None, :, :]).square().mean(dim=-1))
        else:
            z_m, u_m = mol_out["z_m"][cand_indices], mol_out["u_m"][cand_indices]
            aux_fp, d_std = mol_out["aux_fp"][cand_indices], mol_out["d_std"][cand_indices]
            s_bi = inv_temp * torch.einsum("bd,bkd->bk", z_q.float(), z_m.float())
            s_fp = fp_w * torch.einsum("bf,bkf->bk", llr_vec, aux_fp.float())
            uq_e = u_q[:, None, :].expand_as(u_m)
            s_cross = self.cross_mlp(torch.cat([uq_e * u_m, (uq_e - u_m).abs()], dim=-1)).squeeze(-1).float()
            s_desc = -desc_w * ((d_rank.float()[:, None, :] - d_std.float()).square().mean(dim=-1))
        return {"total": s_bi + s_cross + s_fp + s_desc, "bi": s_bi, "cross": s_cross, "fp": s_fp, "desc": s_desc}


def SpectrumCandidateModelV90(cfg: dict) -> nn.Module:
    """Drop-in factory supporting BOTH Scorer v91 (arch_version=='v91') and legacy v90 checkpoints."""
    if str(cfg.get("arch_version", "")).lower() == "v91":
        return SpectrumCandidateModelV91(cfg)
    return SpectrumCandidateModelV90Base(cfg)


SpectrumCandidateModel = SpectrumCandidateModelV90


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
            nn.Linear(cfg["fp_bits"], 512), nn.GELU(), nn.Dropout(cfg["dropout"]), nn.Linear(512, cfg["embedding"])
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
