"""Scorer v92-GraphSpec: Pure-PyTorch 2D Molecular Graph GINEConv + Peak-to-Atom Cross-Attention MS/MS Scorer.

Zero torch_geometric dependency (pure PyTorch + RDKit 2026.03.3 compatible).
Architecture:
  1) 2-Stream Peak + Explicit Neutral-Loss Fourier Transformer + DualNL Binned Conv1D
     returning both global pooled spectrum embedding z_spec and top-P per-peak tokens H_spec.
  2) 4-layer Residual GINEConv + Virtual-Node 2D Molecular Graph Encoder returning
     atom embeddings H_atom [N_mols, V, D_c] and graph pooled embedding z_graph.
  3) Symmetric Bidirectional Peak-to-Atom Cross-Attention (normalized dot-product +
     mass compatibility bias |m_frag - precursor_mz| & local motif mass) + calibrated
     Bilinear + Hadamard Bayes LLR scoring head.
  4) Compact Morgan2+RDKit+MACCS fingerprint residual (~15-20% capacity, strictly secondary
     to 2D graph + cross-attention for maximum orthogonality to v90/v91 MLP/Transformer).
  5) Auxiliary heads: heavy-atom formula composition, cleavage/functional motif presence,
     and atom-level cleavage mask on positive pairs.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

try:
    import features_v90 as fv
except ImportError:  # pragma: no cover
    from . import features_v90 as fv

NODE_CAT_DIMS = fv.NODE_CAT_DIMS
NODE_CONT_DIM = fv.NODE_CONT_DIM
EDGE_FEAT_DIM = fv.EDGE_FEAT_DIM
COMP_DIM = fv.COMP_DIM
MOTIF_DIM = fv.MOTIF_DIM
META_DIM = fv.META_DIM
FP_BITS = fv.FP_BITS
NUM_ADDUCTS = fv.NUM_ADDUCTS
NUM_INSTRUMENTS = fv.NUM_INSTRUMENTS

# 32 canonical organic & natural-product diagnostic neutral losses (exact monoisotopic Da)
DIAG_NL_MASSES = (
    15.023475, 16.031300, 17.026549, 18.010565, 26.015650, 27.994915, 28.031300, 30.010565,
    32.026215, 36.021129, 42.010565, 42.046950, 43.989829, 46.005479, 54.031694, 56.062600,
    60.021129, 68.062600, 79.956815, 79.966331, 86.000394, 97.976895, 132.042259, 146.036779,
    146.057909, 152.010959, 162.031694, 162.052823, 176.032088, 176.047344, 203.079373, 308.110732,
)

# 14 canonical pairwise peak-to-peak sequential fragmentation steps (exact Da)
STEP_DMZ_MASSES = (
    14.015650, 15.023475, 17.026549, 18.010565, 26.015650, 27.994915, 28.031300,
    30.010565, 42.010565, 43.989829, 68.062600, 132.042259, 146.057909, 162.052823,
)


def _segment_softmax(scores: torch.Tensor, seg_ids: torch.Tensor, num_segs: int) -> torch.Tensor:
    """Numerically stable pure-PyTorch segment softmax in float32."""
    s_f = scores.float()
    with torch.no_grad():
        seg_max = torch.full((num_segs,), -1e9, device=s_f.device, dtype=torch.float32)
        seg_max.scatter_reduce_(0, seg_ids, s_f.detach(), reduce="amax", include_self=True)
    exp_s = torch.exp((s_f - seg_max[seg_ids]).clamp(-20.0, 0.0))
    seg_sum = torch.zeros((num_segs,), device=s_f.device, dtype=torch.float32)
    seg_sum.scatter_add_(0, seg_ids, exp_s)
    return exp_s / seg_sum[seg_ids].clamp_min(1e-8)


class SwiGLUResBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.12):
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
    def __init__(self, d_model: int, nhead: int, ffn_mult: float = 2.5, dropout: float = 0.10):
        super().__init__()
        assert d_model % nhead == 0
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
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        mask_use = attn_mask.to(q.dtype) if attn_mask is not None else None
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask_use, dropout_p=self.drop_p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop_attn(self.out_proj(attn_out))

        h2 = self.norm2(x)
        a, b = self.ffn_in(h2).chunk(2, dim=-1)
        x = x + self.drop_ffn2(self.ffn_out(self.drop_ffn1(F.silu(a) * b)))
        return x


class DualNLBinnedStream(nn.Module):
    def __init__(self, out_dim: int, dropout: float = 0.10):
        super().__init__()
        self.coarse_proj = nn.Sequential(nn.Linear(2000, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(dropout))
        self.low_mz_proj = nn.Sequential(nn.Linear(1500, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout))
        self.nl_conv = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(24, 48, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv1d(48, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.nl_pool_avg = nn.AdaptiveAvgPool1d(12)
        self.nl_pool_max = nn.AdaptiveMaxPool1d(12)
        self.nl_proj = nn.Sequential(nn.Linear(48 * 24, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(dropout))
        self.fuse = nn.Sequential(nn.Linear(192 + 128 + 192, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(
        self, mz: torch.Tensor, loss_da: torch.Tensor, nl_from_M: torch.Tensor, sqrt_it: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        B = mz.shape[0]
        device = mz.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            w = (sqrt_it * valid.float()).float()
            mz_f, ld_f, nm_f = mz.float(), loss_da.float(), nl_from_M.float()

            coarse = torch.zeros((B, 2000), device=device, dtype=torch.float32)
            mz_bin = mz_f.long()
            coarse.scatter_add_(1, mz_bin.clamp(0, 999), w * (valid & (mz_bin >= 0) & (mz_bin < 1000)).float())
            ld_bin = ld_f.long()
            coarse.scatter_add_(1, 1000 + ld_bin.clamp(0, 499), w * (valid & (ld_bin >= 0) & (ld_bin < 500)).float())
            nm_bin = nm_f.long()
            coarse.scatter_add_(1, 1500 + nm_bin.clamp(0, 499), w * (valid & (nm_bin >= 0) & (nm_bin < 500)).float())
            coarse = torch.log1p(coarse)

            low_mz = torch.zeros((B, 1500), device=device, dtype=torch.float32)
            lm_bin = ((mz_f - 40.0) * 5.0).long()
            low_mz.scatter_add_(1, lm_bin.clamp(0, 1499), w * (valid & (lm_bin >= 0) & (lm_bin < 1500)).float())
            low_mz = torch.log1p(low_mz)

            fine_nl = torch.zeros((B, 2, 2200), device=device, dtype=torch.float32)
            f0 = (ld_f * 10.0).long()
            fine_nl[:, 0].scatter_add_(1, f0.clamp(0, 2199), w * (valid & (f0 >= 0) & (f0 < 2200)).float())
            f1 = (nm_f * 10.0).long()
            fine_nl[:, 1].scatter_add_(1, f1.clamp(0, 2199), w * (valid & (f1 >= 0) & (f1 < 2200)).float())
            fine_nl = torch.log1p(fine_nl)

        h_c = self.coarse_proj(coarse)
        h_l = self.low_mz_proj(low_mz)
        cn = self.nl_conv(fine_nl)
        cn_cat = torch.cat([self.nl_pool_avg(cn), self.nl_pool_max(cn)], dim=1).flatten(1)
        h_n = self.nl_proj(cn_cat)
        return self.fuse(torch.cat([h_c, h_l, h_n], dim=-1))


class MolGraphGINE(nn.Module):
    """Pure-PyTorch 4-layer residual GINEConv + Virtual-Node 2D molecular graph encoder."""

    def __init__(self, gnn_dim: int = 256, n_layers: int = 4, cross_d: int = 128, dropout: float = 0.12):
        super().__init__()
        self.gnn_dim = gnn_dim
        self.n_layers = n_layers
        self.cross_d = cross_d

        emb_dims = (64, 16, 16, 16, 16)
        self.cat_embs = nn.ModuleList([nn.Embedding(nc, ed) for nc, ed in zip(NODE_CAT_DIMS, emb_dims)])
        self.cont_proj = nn.Sequential(nn.Linear(NODE_CONT_DIM, 128), nn.LayerNorm(128), nn.SiLU())
        self.node_in = nn.Sequential(
            nn.Linear(sum(emb_dims) + 128, gnn_dim),
            nn.LayerNorm(gnn_dim),
            nn.SiLU(),
        )

        self.vn_init = nn.Parameter(torch.zeros(1, gnn_dim))
        self.eps = nn.Parameter(torch.zeros(n_layers))
        self.node_norms = nn.ModuleList([nn.LayerNorm(gnn_dim) for _ in range(n_layers)])
        self.edge_projs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(EDGE_FEAT_DIM, gnn_dim), nn.LayerNorm(gnn_dim))
                for _ in range(n_layers)
            ]
        )
        self.node_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(gnn_dim, gnn_dim * 2),
                    nn.LayerNorm(gnn_dim * 2),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(gnn_dim * 2, gnn_dim),
                )
                for _ in range(n_layers)
            ]
        )
        self.vn_norms = nn.ModuleList([nn.LayerNorm(gnn_dim) for _ in range(n_layers)])
        self.vn_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(gnn_dim, gnn_dim * 2),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(gnn_dim * 2, gnn_dim),
                )
                for _ in range(n_layers)
            ]
        )
        self.drop = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(gnn_dim)
        self.node_pool_attn = nn.Sequential(nn.Linear(gnn_dim, gnn_dim // 2), nn.Tanh(), nn.Linear(gnn_dim // 2, 1))
        self.readout_fuse = nn.Sequential(
            nn.Linear(gnn_dim * 3, gnn_dim),
            nn.LayerNorm(gnn_dim),
            nn.SiLU(),
        )
        self.atom_cross_proj = nn.Sequential(
            nn.Linear(gnn_dim, cross_d),
            nn.LayerNorm(cross_d),
        )

    def forward(
        self,
        node_cats: torch.Tensor,
        node_cont: torch.Tensor,
        edge_uv: torch.Tensor,
        edge_feats: torch.Tensor,
        node_mol_idx: torch.Tensor,
        node_local_idx: torch.Tensor,
        mol_atom_counts: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        n_mols = int(mol_atom_counts.shape[0])
        n_nodes = int(node_cats.shape[0])
        device = node_cats.device

        nc_l = node_cats.long()
        cat_parts = [emb(nc_l[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.cat_embs)]
        cont_f = node_cont.float()
        h = self.node_in(torch.cat(cat_parts + [self.cont_proj(cont_f)], dim=-1))

        # Expand undirected bonds -> directed message passing edges
        if edge_uv.shape[0] > 0:
            u = edge_uv[:, 0].long()
            v = edge_uv[:, 1].long()
            src = torch.cat([u, v], dim=0)
            dst = torch.cat([v, u], dim=0)
            ef = torch.cat([edge_feats.float(), edge_feats.float()], dim=0)
        else:
            src = torch.empty(0, device=device, dtype=torch.long)
            dst = torch.empty(0, device=device, dtype=torch.long)
            ef = torch.empty((0, EDGE_FEAT_DIM), device=device, dtype=torch.float32)

        # Compute exact 1-hop subgraph motif mass per atom for peak-to-atom mass bias
        with torch.no_grad():
            m0 = cont_f[:, 13] * 100.0  # atom + attached H mass (Da)
            m1 = m0.clone()
            if dst.shape[0] > 0:
                m1.index_add_(0, dst, m0[src])
            atom_mass_raw = torch.stack(
                [
                    m0 / 100.0,
                    m1.clamp(0.0, 1000.0) / 200.0,
                    cont_f[:, 1],   # in_ring
                    cont_f[:, 15],  # is_cleavage_endpoint
                    cont_f[:, 0],   # is_aromatic
                    cont_f[:, 14],  # heavy_deg / 4
                ],
                dim=-1,
            )

        vn = self.vn_init.expand(n_mols, self.gnn_dim).to(h.dtype)
        inv_cnt = (1.0 / mol_atom_counts.float().clamp_min(1.0))[:, None]

        for l in range(self.n_layers):
            h_in = self.node_norms[l](h + vn[node_mol_idx])
            if src.shape[0] > 0:
                e_l = self.edge_projs[l](ef.to(h_in.dtype))
                msg = F.silu(h_in[src] + e_l)
                agg = torch.zeros_like(h_in)
                agg.index_add_(0, dst, msg.to(agg.dtype))
            else:
                agg = torch.zeros_like(h_in)
            h_upd = self.node_mlps[l]((1.0 + self.eps[l].to(h_in.dtype)) * h_in + agg)
            h = h + self.drop(h_upd)

            g_sum = torch.zeros((n_mols, self.gnn_dim), device=device, dtype=torch.float32)
            g_sum.index_add_(0, node_mol_idx, h.float())
            g_mean = (g_sum * inv_cnt).to(h.dtype)
            vn = vn + self.drop(self.vn_mlps[l](self.vn_norms[l](vn + g_mean)))

        h_final = self.final_norm(h)
        w_node = _segment_softmax(self.node_pool_attn(h_final).squeeze(-1), node_mol_idx, n_mols)
        g_attn = torch.zeros((n_mols, self.gnn_dim), device=device, dtype=torch.float32)
        g_attn.index_add_(0, node_mol_idx, h_final.float() * w_node[:, None])
        g_sum_f = torch.zeros((n_mols, self.gnn_dim), device=device, dtype=torch.float32)
        g_sum_f.index_add_(0, node_mol_idx, h_final.float())
        g_mean_f = g_sum_f * inv_cnt
        h_mol = self.readout_fuse(torch.cat([g_attn.to(h_final.dtype), g_mean_f.to(h_final.dtype), vn], dim=-1))

        # Scatter per-node cross-attn vectors and mass features into padded [N_mols, V_max, ...]
        v_max = int(mol_atom_counts.max().item()) if n_mols > 0 else 1
        h_atom_cross_flat = self.atom_cross_proj(h_final)
        H_atom = h_atom_cross_flat.new_zeros((n_mols, v_max, self.cross_d))
        H_atom[node_mol_idx, node_local_idx] = h_atom_cross_flat
        atom_mask = torch.zeros((n_mols, v_max), device=device, dtype=torch.bool)
        atom_mask[node_mol_idx, node_local_idx] = True
        atom_m_feat = atom_mass_raw.new_zeros((n_mols, v_max, 6))
        atom_m_feat[node_mol_idx, node_local_idx] = atom_mass_raw
        atom_cleave = cont_f.new_zeros((n_mols, v_max))
        atom_cleave[node_mol_idx, node_local_idx] = cont_f[:, 15]

        return {
            "h_mol": h_mol,
            "H_atom": H_atom,
            "atom_mask": atom_mask,
            "atom_m_feat": atom_m_feat,
            "atom_cleave": atom_cleave,
        }


class ScorerV92GraphSpec(nn.Module):
    """2D Molecular Graph GNN + Peak-to-Atom Cross-Attention MS/MS Candidate Scorer."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg.get("width", 256))
        d_nl = int(cfg.get("nl_width", 192))
        heads = int(cfg.get("heads", 8))
        nl_heads = int(cfg.get("nl_heads", 8))
        n_layers = int(cfg.get("layers", 3))
        n_nl_layers = int(cfg.get("nl_layers", 2))
        gnn_dim = int(cfg.get("gnn_dim", 256))
        gnn_layers = int(cfg.get("gnn_layers", 4))
        emb = int(cfg.get("embedding", 256))
        cross_d = int(cfg.get("cross_dim", 128))
        cross_heads = int(cfg.get("cross_heads", 4))
        p_cross = int(cfg.get("p_cross", 48))
        fp_dim = int(cfg.get("fp_res_dim", 96))
        drop = float(cfg.get("dropout", 0.10))
        mol_drop = float(cfg.get("mol_dropout", 0.12))
        n_freq = int(cfg.get("n_freq", 16))

        assert cross_d % cross_heads == 0
        self.d = d
        self.d_nl = d_nl
        self.heads = heads
        self.gnn_dim = gnn_dim
        self.emb = emb
        self.cross_d = cross_d
        self.cross_heads = cross_heads
        self.cross_hd = cross_d // cross_heads
        self.p_cross = p_cross

        # Spectrum Fourier + diagnostic NL/step RBF encoders
        wavelengths = torch.logspace(math.log10(2000.0), math.log10(0.015), n_freq, dtype=torch.float32)
        self.register_buffer("omega", (2.0 * math.pi) / wavelengths)
        self.register_buffer("diag_nl_masses", torch.tensor(DIAG_NL_MASSES, dtype=torch.float32))
        self.register_buffer("step_dmz_masses", torch.tensor(STEP_DMZ_MASSES, dtype=torch.float32))

        init_gate = torch.linspace(1.0, 0.35, n_freq, dtype=torch.float32)
        self.mz_freq_gate = nn.Parameter(init_gate.clone())
        self.loss_freq_gate = nn.Parameter(init_gate.clone())
        self.nlM_freq_gate = nn.Parameter(init_gate.clone())

        n_diag_rbf = len(DIAG_NL_MASSES) * 2
        self.peak_in = nn.Sequential(nn.Linear(12 + 6 * n_freq + n_diag_rbf, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.nl_in = nn.Sequential(nn.Linear(9 + 4 * n_freq + n_diag_rbf, d_nl), nn.LayerNorm(d_nl), nn.SiLU(), nn.Linear(d_nl, d_nl))
        self.pair_bias_proj = nn.Linear(len(STEP_DMZ_MASSES) + 2, heads, bias=False)
        nn.init.normal_(self.pair_bias_proj.weight, mean=0.0, std=0.05)

        self.meta_enc = nn.Sequential(nn.Linear(META_DIM, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(NUM_ADDUCTS, d)
        self.instr_emb = nn.Embedding(NUM_INSTRUMENTS, d)
        self.cls_peak = nn.Parameter(torch.zeros(1, 1, d))
        self.cls_nl = nn.Parameter(torch.zeros(1, 1, d_nl))
        self.cond_to_nl = nn.Linear(d, d_nl)

        self.peak_layers = nn.ModuleList([RelBiasTransformerLayer(d, heads, ffn_mult=2.5, dropout=drop) for _ in range(n_layers)])
        self.peak_norm = nn.LayerNorm(d)
        self.peak_pool_attn = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

        self.nl_layers = nn.ModuleList([RelBiasTransformerLayer(d_nl, nl_heads, ffn_mult=2.5, dropout=drop) for _ in range(n_nl_layers)])
        self.nl_norm = nn.LayerNorm(d_nl)
        self.nl_pool_attn = nn.Sequential(nn.Linear(d_nl, d_nl // 2), nn.Tanh(), nn.Linear(d_nl // 2, 1))

        self.binned_stream = DualNLBinnedStream(d, dropout=drop)
        self.spec_fuse_in = nn.Linear(d * 3 + d_nl * 2, d * 2)
        self.spec_fuse_out = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d), nn.LayerNorm(d))
        self.multi_spec_attn = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

        # Per-peak fused token projector for Peak-to-Atom Cross-Attention
        self.peak_tok_fuse = nn.Sequential(
            nn.Linear(d + d_nl, cross_d),
            nn.LayerNorm(cross_d),
            nn.SiLU(),
        )
        self.pk_cross_pool_attn = nn.Sequential(nn.Linear(cross_d, cross_d // 2), nn.Tanh(), nn.Linear(cross_d // 2, 1))

        # Spectrum global + auxiliary heads
        self.spec_proj = nn.Linear(d, emb)
        self.comp_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, COMP_DIM))
        self.motif_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, MOTIF_DIM))
        self.cross_q_proj = nn.Sequential(nn.Linear(d, cross_d), nn.LayerNorm(cross_d))

        # 2D Molecular Graph GINEConv + Virtual Node tower
        self.mol_gnn = MolGraphGINE(gnn_dim=gnn_dim, n_layers=gnn_layers, cross_d=cross_d, dropout=mol_drop)
        self.mol_proj = nn.Linear(gnn_dim, emb)
        self.cross_g_proj = nn.Sequential(nn.Linear(gnn_dim, cross_d), nn.LayerNorm(cross_d))

        # Peak-to-Atom Symmetric Bidirectional Cross-Attention + Mass Compatibility Bias
        self.q_cross = nn.Linear(cross_d, cross_d, bias=False)
        self.k_cross = nn.Linear(cross_d, cross_d, bias=False)
        self.v_spec_cross = nn.Linear(cross_d, cross_d)
        self.v_atom_cross = nn.Linear(cross_d, cross_d)
        self.peak_mass_bias_proj = nn.Linear(6, cross_heads * 4)
        self.atom_mass_bias_proj = nn.Linear(6, cross_heads * 4)
        self.cross_attn_temp = nn.Parameter(torch.full((cross_heads,), 8.0))
        self.cross_attn_mlp = nn.Sequential(
            nn.Linear(cross_d * 4 + 2, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(160, 1),
        )
        nn.init.normal_(self.cross_attn_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cross_attn_mlp[-1].bias)

        # Positive-pair atom-level cleavage auxiliary head (training only)
        self.atom_cleave_head = nn.Sequential(
            nn.Linear(cross_d * 3, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

        # Global Graph Bilinear + Hadamard Head
        self.bil_q = nn.Linear(cross_d, cross_d, bias=False)
        self.bil_g = nn.Linear(cross_d, cross_d, bias=False)
        self.graph_bilin_mlp = nn.Sequential(
            nn.Linear(cross_d * 3, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(128, 1),
        )
        nn.init.normal_(self.graph_bilin_mlp[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.graph_bilin_mlp[-1].bias)

        # Compact Morgan2+RDKit+MACCS Fingerprint Residual (~15-20% capacity, strictly secondary)
        self.spec_fp_proj = nn.Sequential(nn.Linear(d, fp_dim), nn.LayerNorm(fp_dim))
        self.mol_fp_proj = nn.Sequential(
            nn.Linear(FP_BITS, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, fp_dim),
        )
        self.fp_scale_raw = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

        # Calibrated Bayes LLR parameters & composition priors
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))
        self.comp_scale_raw = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.llr_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.register_buffer("comp_mean", torch.zeros(COMP_DIM, dtype=torch.float32))
        self.register_buffer("comp_std", torch.ones(COMP_DIM, dtype=torch.float32))

    def set_priors(self, comp_mean: torch.Tensor, comp_std: torch.Tensor):
        self.comp_mean.copy_(comp_mean.to(self.comp_mean.device, dtype=torch.float32))
        self.comp_std.copy_(comp_std.clamp_min(1e-3).to(self.comp_std.device, dtype=torch.float32))

    def standardize_comp(self, comp: torch.Tensor) -> torch.Tensor:
        return ((comp.float() - self.comp_mean) / self.comp_std).clamp(-8.0, 8.0)

    def build_peak_tensors(
        self, raw_peaks: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, augment: bool = False
    ):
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
            abs_prec_diff = signed_loss.abs()
            nl_from_M = (neut - (mz - proton_shift)).clamp_min(0.0)

            sqrt_it = it.sqrt()
            log_it = torch.log1p(100.0 * it) / math.log(101.0)
            tic = (it * valid.float()).sum(dim=1, keepdim=True).clamp_min(1e-8)
            tic_it = it / tic
            order = torch.argsort(-it.masked_fill(~valid, -1.0), dim=1)
            ranks = torch.empty(order.shape, device=device, dtype=torch.float32)
            ranks.scatter_(1, order, torch.arange(L, device=device, dtype=torch.float32)[None, :].expand(B, L))
            rank_norm = ranks / lengths.float().clamp_min(1.0)[:, None]
            is_prec = abs_prec_diff.lt(0.05).float()

            km_mz = mz * (14.0 / 14.01565)
            kmd_mz = km_mz - torch.round(km_mz)
            km_nl = nl_from_M * (14.0 / 14.01565)
            kmd_nl = km_nl - torch.round(km_nl)

            with torch.no_grad():
                d_ld = (loss_da.unsqueeze(-1) - self.diag_nl_masses[None, None, :]).square()
                d_nm = (nl_from_M.unsqueeze(-1) - self.diag_nl_masses[None, None, :]).square()
                d_min = torch.minimum(d_ld, d_nm)
                diag_rbf = torch.cat(
                    [torch.exp(-d_min / (2.0 * (0.015 ** 2))), torch.exp(-d_min / (2.0 * (0.080 ** 2)))],
                    dim=-1,
                )
                dmz = (mz[:, :, None] - mz[:, None, :]).abs()
                dkmd = (kmd_mz[:, :, None] - kmd_mz[:, None, :]).abs().unsqueeze(-1)
                log_dmz = (torch.log1p(dmz) / 7.0).unsqueeze(-1)
                step_d2 = (dmz.unsqueeze(-1) - self.step_dmz_masses[None, None, None, :]).square()
                pair_feat = torch.cat([torch.exp(-step_d2 / (2.0 * (0.025 ** 2))), log_dmz, dkmd], dim=-1)

            mz_ang = mz.unsqueeze(-1) * self.omega
            ld_ang = loss_da.unsqueeze(-1) * self.omega
            nm_ang = nl_from_M.unsqueeze(-1) * self.omega
            mg = self.mz_freq_gate.float()[None, None, :]
            lg = self.loss_freq_gate.float()[None, None, :]
            ng = self.nlM_freq_gate.float()[None, None, :]

            mz_sin = torch.cat([torch.sin(mz_ang) * mg, torch.cos(mz_ang) * mg], dim=-1)
            nl_sin = torch.cat(
                [torch.sin(ld_ang) * lg, torch.cos(ld_ang) * lg, torch.sin(nm_ang) * ng, torch.cos(nm_ang) * ng],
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
            pk_m_feat = torch.stack(
                [
                    mz / 1000.0,
                    abs_prec_diff / 1000.0,
                    nl_from_M / 1000.0,
                    (mz / prec).clamp(0.0, 2.0),
                    sqrt_it,
                    torch.log1p(abs_prec_diff) / 7.0,
                ],
                dim=-1,
            )
            v_f = valid.unsqueeze(-1).float()
            peak_x = torch.cat([peak_cont, mz_sin, nl_sin, diag_rbf], dim=-1) * v_f
            nl_x = torch.cat([nl_cont, nl_sin, diag_rbf], dim=-1) * v_f
        return peak_x, nl_x, pair_feat, mz, loss_da, nl_from_M, sqrt_it, log_it, pk_m_feat, valid

    def encode_single_spectra(
        self,
        raw_peaks: torch.Tensor,
        lengths: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
        instrument: torch.Tensor,
        augment: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = raw_peaks.shape
        device = raw_peaks.device
        meta_in = meta
        instr_in = instrument.clamp(0, NUM_INSTRUMENTS - 1)
        if augment and self.training:
            drop_ins = torch.rand(B, device=device) < 0.15
            instr_in = torch.where(drop_ins, torch.zeros_like(instr_in), instr_in)
            drop_ce = (torch.rand(B, device=device) < 0.05).unsqueeze(-1)
            if drop_ce.any():
                meta_in = meta.clone()
                meta_in[:, 3:7] = torch.where(drop_ce, torch.zeros_like(meta_in[:, 3:7]), meta_in[:, 3:7])

        peak_x, nl_x, pair_feat, mz, loss_da, nl_from_M, sqrt_it, log_it, pk_m_feat, valid = self.build_peak_tensors(
            raw_peaks, lengths, meta_in, augment=augment
        )
        cond = self.meta_enc(meta_in) + self.adduct_emb(adduct.clamp(0, NUM_ADDUCTS - 1)) + self.instr_emb(instr_in)

        pair_bias = self.pair_bias_proj(pair_feat).permute(0, 3, 1, 2)
        full_bias = torch.zeros((B, self.heads, L + 1, L + 1), device=device, dtype=pair_bias.dtype)
        full_bias[:, :, 1:, 1:] = pair_bias
        key_pad = torch.cat([torch.zeros((B, 1), device=device, dtype=torch.bool), ~valid], dim=1)
        full_bias = full_bias.masked_fill(key_pad[:, None, None, :], -1e4)

        p_seq = torch.cat([self.cls_peak.expand(B, -1, -1) + cond[:, None, :], self.peak_in(peak_x)], dim=1)
        for layer in self.peak_layers:
            p_seq = layer(p_seq, attn_mask=full_bias)
        p_seq = self.peak_norm(p_seq)
        h_p_cls, h_p_tok = p_seq[:, 0], p_seq[:, 1:]
        p_w = torch.softmax(self.peak_pool_attn(h_p_tok).squeeze(-1).masked_fill(~valid, -1e4), dim=1)
        h_p_attn = torch.einsum("bl,bld->bd", p_w, h_p_tok)

        nl_mask = torch.zeros((B, 1, 1, L + 1), device=device, dtype=p_seq.dtype).masked_fill(
            key_pad[:, None, None, :], -1e4
        )
        n_seq = torch.cat([self.cls_nl.expand(B, -1, -1) + self.cond_to_nl(cond)[:, None, :], self.nl_in(nl_x)], dim=1)
        for layer in self.nl_layers:
            n_seq = layer(n_seq, attn_mask=nl_mask)
        n_seq = self.nl_norm(n_seq)
        h_n_cls, h_n_tok = n_seq[:, 0], n_seq[:, 1:]
        n_w = torch.softmax(self.nl_pool_attn(h_n_tok).squeeze(-1).masked_fill(~valid, -1e4), dim=1)
        h_n_attn = torch.einsum("bl,bld->bd", n_w, h_n_tok)

        h_bin = self.binned_stream(mz, loss_da, nl_from_M, sqrt_it, valid)
        fa, fb = self.spec_fuse_in(torch.cat([h_p_cls, h_p_attn, h_n_cls, h_n_attn, h_bin], dim=-1)).chunk(2, dim=-1)
        h_spec = self.spec_fuse_out(F.silu(fa) * fb) + cond

        tok_cross = self.peak_tok_fuse(torch.cat([h_p_tok, h_n_tok], dim=-1))
        pk_imp = (sqrt_it + 0.10 * log_it).masked_fill(~valid, -1e4)
        return h_spec, tok_cross, pk_m_feat, pk_imp, valid

    def pool_molecule_spectra(
        self,
        h_spec: torch.Tensor,
        tok_cross: torch.Tensor,
        pk_m_feat: torch.Tensor,
        pk_imp: torch.Tensor,
        valid: torch.Tensor,
        mol_seg_ids: torch.Tensor,
        num_mols: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = self.multi_spec_attn(h_spec).squeeze(-1)
        w_scan = _segment_softmax(scores, mol_seg_ids, num_mols)
        h_mol = torch.zeros((num_mols, h_spec.shape[1]), device=h_spec.device, dtype=torch.float32)
        h_mol.index_add_(0, mol_seg_ids, h_spec.float() * w_scan[:, None])
        h_q = h_mol.to(h_spec.dtype)

        # Select top-P_cross informative peaks per molecule across its scans (vectorized!)
        B_s, L, Dc = tok_cross.shape
        l_scan = min(L, self.p_cross)
        top_imp, top_ix = torch.topk(pk_imp, k=l_scan, dim=1)
        tok_s = torch.gather(tok_cross, 1, top_ix[:, :, None].expand(B_s, l_scan, Dc))
        pm_s = torch.gather(pk_m_feat, 1, top_ix[:, :, None].expand(B_s, l_scan, 6))
        val_s = torch.gather(valid, 1, top_ix)
        imp_s = top_imp + 0.15 * w_scan[:, None]
        imp_s = imp_s.masked_fill(~val_s, -1e4)

        if B_s == num_mols and torch.equal(mol_seg_ids, torch.arange(num_mols, device=h_spec.device)):
            return h_q, tok_s, pm_s, val_s

        # General multi-scan pooling (works for sorted or arbitrary mol_seg_ids)
        counts = torch.bincount(mol_seg_ids, minlength=num_mols)
        max_scans = int(counts.max().item())
        if max_scans == 1:
            H_spec = tok_s.new_zeros((num_mols, l_scan, Dc))
            H_spec[mol_seg_ids] = tok_s
            pm_out = pm_s.new_zeros((num_mols, l_scan, 6))
            pm_out[mol_seg_ids] = pm_s
            val_out = val_s.new_zeros((num_mols, l_scan))
            val_out[mol_seg_ids] = val_s
            return h_q, H_spec, pm_out, val_out

        # Compute within-molecule scan slot (assumes mol_seg_ids is contiguous or sorted)
        order = torch.argsort(mol_seg_ids, stable=True)
        seg_sorted = mol_seg_ids[order]
        starts = torch.cumsum(counts, dim=0) - counts
        scan_slot = torch.arange(B_s, device=h_spec.device) - starts[seg_sorted]

        buf_tok = tok_s.new_zeros((num_mols, max_scans, l_scan, Dc))
        buf_pm = pm_s.new_zeros((num_mols, max_scans, l_scan, 6))
        buf_val = val_s.new_zeros((num_mols, max_scans, l_scan))
        buf_imp = imp_s.new_full((num_mols, max_scans, l_scan), -1e4)

        buf_tok[seg_sorted, scan_slot] = tok_s[order]
        buf_pm[seg_sorted, scan_slot] = pm_s[order]
        buf_val[seg_sorted, scan_slot] = val_s[order]
        buf_imp[seg_sorted, scan_slot] = imp_s[order]

        total_slots = max_scans * l_scan
        k_take = min(self.p_cross, total_slots)
        flat_tok = buf_tok.view(num_mols, total_slots, Dc)
        flat_pm = buf_pm.view(num_mols, total_slots, 6)
        flat_val = buf_val.view(num_mols, total_slots)
        flat_imp = buf_imp.view(num_mols, total_slots)

        _, g_ix = torch.topk(flat_imp, k=k_take, dim=1)
        H_spec = torch.gather(flat_tok, 1, g_ix[:, :, None].expand(num_mols, k_take, Dc))
        pm_out = torch.gather(flat_pm, 1, g_ix[:, :, None].expand(num_mols, k_take, 6))
        val_out = torch.gather(flat_val, 1, g_ix)
        return h_q, H_spec, pm_out, val_out

    def project_spectrum_heads(
        self, h_q: torch.Tensor, H_spec: torch.Tensor, pk_m_feat: torch.Tensor, spec_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        B_q, P, _ = H_spec.shape
        q_c = F.normalize(self.q_cross(H_spec).view(B_q, P, self.cross_heads, self.cross_hd), dim=-1)
        v_s = self.v_spec_cross(H_spec).view(B_q, P, self.cross_heads, self.cross_hd)
        q_mb = self.peak_mass_bias_proj(pk_m_feat.to(q_c.dtype)).view(B_q, P, self.cross_heads, 4)
        tau_sqrt = F.softplus(self.cross_attn_temp).clamp(0.5, 30.0).sqrt().view(1, 1, self.cross_heads, 1).to(q_c.dtype)
        q_aug = torch.cat([q_c * tau_sqrt, q_mb], dim=-1)
        w_p = torch.softmax(self.pk_cross_pool_attn(H_spec).squeeze(-1).masked_fill(~spec_mask, -1e4), dim=1)

        return {
            "h_q": h_q,
            "z_q": F.normalize(self.spec_proj(h_q), dim=-1),
            "u_q": self.cross_q_proj(h_q),
            "z_fp_q": F.normalize(self.spec_fp_proj(h_q), dim=-1),
            "pred_comp": self.comp_head(h_q),
            "pred_motif": self.motif_head(h_q),
            "H_spec": H_spec,
            "q_aug": q_aug,
            "v_spec": v_s,
            "spec_mask": spec_mask,
            "w_p": w_p,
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
        h_spec, tok_cross, pk_m_feat, pk_imp, valid = self.encode_single_spectra(
            raw_peaks, lengths, meta, adduct, instrument, augment=augment
        )
        if mol_seg_ids is None:
            num_mols = int(h_spec.shape[0])
            mol_seg_ids = torch.arange(num_mols, device=h_spec.device, dtype=torch.long)
        elif num_mols is None:
            num_mols = int(mol_seg_ids.max().item()) + 1
        h_q, H_spec, pm_out, val_out = self.pool_molecule_spectra(
            h_spec, tok_cross, pk_m_feat, pk_imp, valid, mol_seg_ids, int(num_mols)
        )
        return self.project_spectrum_heads(h_q, H_spec, pm_out, val_out)

    def encode_molecules(
        self,
        node_cats: torch.Tensor,
        node_cont: torch.Tensor,
        edge_uv: torch.Tensor,
        edge_feats: torch.Tensor,
        node_mol_idx: torch.Tensor,
        node_local_idx: torch.Tensor,
        mol_atom_counts: torch.Tensor,
        fp_bits: torch.Tensor,
        comp_vec: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        g_out = self.mol_gnn(
            node_cats, node_cont, edge_uv, edge_feats, node_mol_idx, node_local_idx, mol_atom_counts
        )
        h_mol = g_out["h_mol"]
        H_atom = g_out["H_atom"]
        N_m, V, _ = H_atom.shape

        k_c = F.normalize(self.k_cross(H_atom).view(N_m, V, self.cross_heads, self.cross_hd), dim=-1)
        v_a = self.v_atom_cross(H_atom).view(N_m, V, self.cross_heads, self.cross_hd)
        k_mb = self.atom_mass_bias_proj(g_out["atom_m_feat"].to(k_c.dtype)).view(N_m, V, self.cross_heads, 4)
        tau_sqrt = F.softplus(self.cross_attn_temp).clamp(0.5, 30.0).sqrt().view(1, 1, self.cross_heads, 1).to(k_c.dtype)
        k_aug = torch.cat([k_c * tau_sqrt, k_mb], dim=-1)

        return {
            "h_m": h_mol,
            "z_m": F.normalize(self.mol_proj(h_mol), dim=-1),
            "u_m": self.cross_g_proj(h_mol),
            "z_fp_m": F.normalize(self.mol_fp_proj(fp_bits.float()), dim=-1),
            "comp_std": self.standardize_comp(comp_vec),
            "H_atom": H_atom,
            "k_aug": k_aug,
            "v_atom": v_a,
            "atom_mask": g_out["atom_mask"],
            "atom_cleave": g_out["atom_cleave"],
        }

    def score_list(
        self,
        spec_out: dict[str, torch.Tensor],
        mol_out: dict[str, torch.Tensor],
        cand_indices: torch.Tensor | None = None,
        return_pos_atom_align: bool = False,
    ) -> dict[str, torch.Tensor]:
        z_q = spec_out["z_q"]
        u_q = spec_out["u_q"]
        z_fp_q = spec_out["z_fp_q"]
        pred_comp = spec_out["pred_comp"]
        H_spec = spec_out["H_spec"]
        q_aug = spec_out["q_aug"]
        v_spec = spec_out["v_spec"]
        spec_mask = spec_out["spec_mask"]
        w_p = spec_out["w_p"]

        B_q, P, H, _ = q_aug.shape
        inv_temp = torch.exp(self.logit_scale.clamp(math.log(5.0), math.log(30.0)))
        fp_w = 0.30 * F.softplus(self.fp_scale_raw).clamp_max(6.0)
        comp_w = F.softplus(self.comp_scale_raw)
        bq = self.bil_q(u_q)

        if cand_indices is None:
            K = mol_out["z_m"].shape[0]
            z_m = mol_out["z_m"][None, :, :].expand(B_q, K, -1)
            u_m = mol_out["u_m"][None, :, :].expand(B_q, K, -1)
            bm = self.bil_g(mol_out["u_m"])[None, :, :].expand(B_q, K, -1)
            z_fp_m = mol_out["z_fp_m"][None, :, :].expand(B_q, K, -1)
            comp_std = mol_out["comp_std"][None, :, :].expand(B_q, K, -1)
            H_atom_c = mol_out["H_atom"][None, :, :, :].expand(B_q, K, -1, -1)
            k_aug_c = mol_out["k_aug"][None, :, :, :, :].expand(B_q, K, -1, -1, -1)
            v_atom_c = mol_out["v_atom"][None, :, :, :, :].expand(B_q, K, -1, -1, -1)
            amask_c = mol_out["atom_mask"][None, :, :].expand(B_q, K, -1)
        else:
            K = cand_indices.shape[1]
            z_m = mol_out["z_m"][cand_indices]
            u_m = mol_out["u_m"][cand_indices]
            bm = self.bil_g(mol_out["u_m"])[cand_indices]
            z_fp_m = mol_out["z_fp_m"][cand_indices]
            comp_std = mol_out["comp_std"][cand_indices]
            H_atom_c = mol_out["H_atom"][cand_indices]
            k_aug_c = mol_out["k_aug"][cand_indices]
            v_atom_c = mol_out["v_atom"][cand_indices]
            amask_c = mol_out["atom_mask"][cand_indices]

        # 1) Global Graph Cosine + Bilinear/Hadamard
        s_bi = inv_temp * torch.einsum("bd,bkd->bk", z_q.float(), z_m.float())
        uq_e = u_q[:, None, :].expand_as(u_m)
        bq_e = bq[:, None, :].expand_as(bm)
        s_bilin = self.graph_bilin_mlp(torch.cat([uq_e * u_m, (uq_e - u_m).abs(), bq_e * bm], dim=-1)).squeeze(-1).float()

        # 2) Symmetric Bidirectional Peak-to-Atom Cross-Attention (in FP32 for softmax stability)
        V = H_atom_c.shape[2]
        with torch.amp.autocast(device_type=q_aug.device.type, enabled=False):
            logits = torch.einsum("bphd,bkvhd->bkhpv", q_aug.float(), k_aug_c.float())
            logits_p2a = logits.masked_fill(~amask_c[:, :, None, None, :], -1e4)
            attn_p2a = torch.softmax(logits_p2a, dim=-1)
            A_for_p = torch.einsum("bkhpv,bkvhd->bkphd", attn_p2a, v_atom_c.float()).reshape(
                B_q, K, P, self.cross_d
            )

            logits_a2p = logits.masked_fill(~spec_mask[:, None, None, :, None], -1e4)
            attn_a2p = torch.softmax(logits_a2p, dim=-2)
            S_for_v = torch.einsum("bkhpv,bphd->bkvhd", attn_a2p, v_spec.float()).reshape(
                B_q, K, V, self.cross_d
            )

            wp_f = w_p.float()[:, None, :, None]
            H_spec_f = H_spec.float()[:, None, :, :]
            z_p2a_match = (wp_f * (A_for_p * H_spec_f)).sum(dim=2)
            z_p2a_mean = (wp_f * A_for_p).sum(dim=2)
            peak_cov = (w_p.float()[:, None, :] * logits_p2a.max(dim=-1).values.mean(dim=2)).sum(dim=-1, keepdim=True)

            wv_f = (amask_c.float() / amask_c.float().sum(dim=-1, keepdim=True).clamp_min(1.0))[:, :, :, None]
            H_atom_f = H_atom_c.float()
            z_a2p_match = (wv_f * (S_for_v * H_atom_f)).sum(dim=2)
            z_a2p_mean = (wv_f * S_for_v).sum(dim=2)
            atom_cov = (wv_f.squeeze(-1) * logits_a2p.max(dim=-2).values.mean(dim=2)).sum(dim=-1, keepdim=True)

            cross_feat = torch.cat(
                [z_p2a_match, z_p2a_mean, z_a2p_match, z_a2p_mean, peak_cov / 10.0, atom_cov / 10.0], dim=-1
            )
        s_cross = self.cross_attn_mlp(cross_feat.to(self.cross_attn_mlp[0].weight.dtype)).squeeze(-1).float()

        # 3) Compact FP residual + Heavy-Atom Composition compatibility + calibrated LLR bias
        s_fp = fp_w * torch.einsum("bd,bkd->bk", z_fp_q.float(), z_fp_m.float())
        s_comp = -comp_w * ((pred_comp.float()[:, None, :] - comp_std.float()).square().mean(dim=-1))
        s_total = s_bi + s_bilin + s_cross + s_fp + s_comp + self.llr_bias.float()

        out = {
            "total": s_total,
            "bi": s_bi,
            "bilin": s_bilin,
            "cross": s_cross,
            "fp": s_fp,
            "comp": s_comp,
        }
        if return_pos_atom_align:
            H_pos = H_atom_f[:, 0]
            S_pos = S_for_v[:, 0]
            cleave_in = torch.cat([H_pos, S_pos, H_pos * S_pos], dim=-1).to(self.atom_cleave_head[0].weight.dtype)
            out["pos_atom_cleave_logits"] = self.atom_cleave_head(cleave_in).squeeze(-1).float()
        return out


def SpectrumCandidateModelV90(cfg: dict) -> nn.Module:
    return ScorerV92GraphSpec(cfg)
