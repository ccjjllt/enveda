"""GraphSpecFormer (SpecGraphX-V2). Structure and scan caches never depend on a candidate set."""
from __future__ import annotations

import math
import re
from itertools import islice
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if __package__:
    from .specgraphx_model import (
        ADDUCT_SPECS, DIAG_NL_MASSES, MAX_PEAKS, NUM_ADDUCTS, NUM_INSTRUMENTS,
        RelBiasTransformer, _parse_float_array, ce_bspline_6, parse_adduct, parse_instrument,
    )
else:
    from specgraphx_model import (
        ADDUCT_SPECS, DIAG_NL_MASSES, MAX_PEAKS, NUM_ADDUCTS, NUM_INSTRUMENTS,
        RelBiasTransformer, _parse_float_array, ce_bspline_6, parse_adduct, parse_instrument,
    )

MAX_FRAGS = 48
MAX_DOUBLE_CUTS = 32  # per family
D, HEADS, J = 256, 4, 4
H_MASS, ELECTRON = 1.00782503223, 0.000548579909
ELEMENTS = (6, 1, 7, 8, 16, 15, 9, 17, 35, 53, 14, 5, 11, 19, 34)
FRAG_OMEGA = 2 * np.pi / np.geomspace(2000., 0.015, 6)


def _component(adj: list[int], start: int) -> int:
    seen = todo = 1 << start
    while todo:
        bit = todo & -todo
        new = adj[bit.bit_length() - 1] & ~seen
        todo = (todo ^ bit) | new
        seen |= new
    return seen


def _cut_pairs(edges):
    # Include pairs among the highest-priority cuts before considering remote ones.
    return islice(((a, b) for j, b in enumerate(edges) for a in edges[:j]), MAX_DOUBLE_CUTS)


def _enumerate(adj, bridges, ring_groups):
    """Each record is (atom bitset, boundary edges, kind). Both shores of a cut are distinct."""
    root = (1 << len(adj)) - 1
    singles, nested, cyclic = [], [], []
    sides = {}
    for edge in bridges:
        u, v = edge
        adj[u] ^= 1 << v
        left = _component(adj, u)
        adj[u] |= 1 << v
        sides[edge] = left
        singles.extend([(left, (edge,), 1), (root ^ left, (edge,), 1)])

    for a, b in _cut_pairs(bridges):
        # The only component touching both boundaries is the intersection of
        # the two shores pointing towards the other bridge.
        x, y = sides[a], sides[b]
        middle = (x if x >> b[0] & 1 else root ^ x) & (y if y >> a[0] & 1 else root ^ y)
        nested.append((middle, (a, b), 2))

    # Round-robin across ring systems. A pair is accepted only if it actually
    # disconnects the graph (e.g. two cuts inside a fused ring may fail).
    queues = [list(_cut_pairs(group)) for group in ring_groups]
    pairs = (q[i] for i in range(MAX_DOUBLE_CUTS) for q in queues if i < len(q))
    for a, b in islice(pairs, MAX_DOUBLE_CUTS):
        for u, v in (a, b):
            adj[u] ^= 1 << v
            adj[v] ^= 1 << u
        left = _component(adj, a[0])
        for u, v in (a, b):
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        if left != root:
            cyclic.extend([(left, (a, b), 3), (root ^ left, (a, b), 3)])

    selected = {root: (root, (), 0)}
    for family in (singles[:28], nested[:10], cyclic[:9], singles[28:], nested[10:], cyclic[9:]):
        for record in family:
            selected.setdefault(record[0], record)
            if len(selected) == MAX_FRAGS:
                return list(selected.values())
    return list(selected.values())


def _relations(tokens, distances, systems):
    size = len(tokens)
    shape = (MAX_FRAGS, MAX_FRAGS)
    relation, path, ring = (np.zeros(shape, np.uint8) for _ in range(3))
    subset = np.zeros(shape, bool)
    root = tokens[0][0]
    rings = [sum(1 << i for i, s in enumerate(systems) if s & mask) for mask, _, _ in tokens]
    # Pad each boundary to four endpoints by repeating an actual endpoint.
    if size > 1:
        ends = np.asarray([(sum(edges, ()) * 2)[:4] for _, edges, _ in tokens[1:]])
        dist = distances[ends[:, None, :, None], ends[None, :, None, :]].min(axis=(2, 3))
        path[1:size, 1:size] = np.minimum(15, 1 + dist)  # 0 = root / no cut
    for i, (a, cuts, kind) in enumerate(tokens):
        for j, (b, other, k) in enumerate(tokens[:i + 1]):
            common = a & b
            if a == b:
                ab = ba = 1
            elif common == b:
                ab, ba = 2, 3
                subset[i, j] = True
            elif common == a:
                ab, ba = 3, 2
                subset[j, i] = True
            else:
                ab = ba = 4 if a ^ b == root else (5 if common else 6)
            shared = 8 if any(e in other for e in cuts) else 0
            relation[i, j] = ab + shared + 16 * kind + 64 * k
            relation[j, i] = ba + shared + 16 * k + 64 * kind
            ring[i, j] = ring[j, i] = bool(rings[i] & rings[j])
    return dict(relation=relation, path=path, ring=ring, subset=subset)


def canonical_parent(smiles: str):
    """One parse per molecule. A disconnected salt cannot be a connected root."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid molecular graph: {smiles!r}")
    # Canonical traversal also fixes tie-breaking for symmetry-equivalent sites.
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.MolToSmiles(mol, canonical=True)
    order = [int(i) for i in re.findall(r"\d+", mol.GetProp("_smilesAtomOutputOrder"))]
    mol = Chem.RenumberAtoms(mol, order)
    components = Chem.GetMolFrags(mol)
    if len(components) == 1:
        return mol
    main = max(components, key=lambda c: (any(mol.GetAtomWithIdx(i).GetAtomicNum() == 6 for i in c), len(c)))
    edit = Chem.RWMol(mol)
    for i in sorted(set(order) - set(main), reverse=True):
        edit.RemoveAtom(i)
    parent = edit.GetMol()
    Chem.GetSymmSSSR(parent)
    return parent


def featurize_molecule(smiles: str) -> dict[str, np.ndarray]:
    return fragment_features(canonical_parent(smiles))


def fragment_features(mol) -> dict[str, np.ndarray]:
    """Mass is the neutral atom sum, with original bound H and no cut capping."""
    from rdkit import Chem

    atoms = list(mol.GetAtoms())
    n, pt = len(atoms), Chem.GetPeriodicTable()
    z = [a.GetAtomicNum() for a in atoms]
    if not all(z):
        raise ValueError("A wildcard atom has no exact mass")
    nh = np.array([a.GetTotalNumHs() for a in atoms], np.int16)
    atomic_mass = np.array([a.GetMass() if a.GetIsotope() else pt.GetMostCommonIsotopeMass(zi)
                            for a, zi in zip(atoms, z)]) + nh * H_MASS
    arom = [a.GetIsAromatic() for a in atoms]
    ring = [a.IsInRing() for a in atoms]
    degree = [a.GetDegree() for a in atoms]
    charge = [a.GetFormalCharge() for a in atoms]
    adj, ring_adj = [0] * n, [0] * n
    bonds = {}
    functional = set()
    for bond in mol.GetBonds():
        u, v = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        adj[u] |= 1 << v
        adj[v] |= 1 << u
        order = bond.GetBondTypeAsDouble()
        if order >= 2 and (z[u] != 6 or z[v] != 6):
            functional.update((u, v))
        if bond.IsInRing():
            ring_adj[u] |= 1 << v
            ring_adj[v] |= 1 << u
        bonds[u, v] = (order, bond.IsInRing(), bond.GetIsConjugated())

    def priority(edge):
        u, v = edge
        order, cyclic, _ = bonds[edge]
        return (order != 1, z[u] == 6 and z[v] == 6, u not in functional and v not in functional,
                not (ring[u] != ring[v] and not cyclic), edge)

    bridges, systems = [], {}
    for u, v in sorted(bonds, key=priority):
        if bonds[u, v][1]:
            system = next((s for s in systems if s >> u & 1), None)
            if system is None:
                system = _component(ring_adj, u)
                systems[system] = []
            systems[system].append((u, v))
        else:
            bridges.append((u, v))
    tokens = _enumerate(adj, bridges, systems.values())
    size = len(tokens)
    # Bitsets -> membership once, then reduce all atom descriptors in bulk.
    width = (n + 7) // 8
    packed = b"".join(mask.to_bytes(width, "little") for mask, _, _ in tokens)
    member = np.unpackbits(np.frombuffer(packed, np.uint8).reshape(size, width),
                           axis=1, count=n, bitorder="little")
    counts = np.zeros((MAX_FRAGS, 119), np.int16)  # indexed by atomic number
    np.add.at(counts[:size].T, z, member.T)
    counts[:size, 1] += member @ nh
    mass = np.zeros(MAX_FRAGS, np.float32)
    mass[:size] = member @ atomic_mass

    x = np.zeros((MAX_FRAGS, 96), np.float32)
    common = counts[:size, ELEMENTS]
    other = counts[:size].sum(1) - common.sum(1)
    x[:size, :16] = np.log1p(np.column_stack((common, other))) / 4
    num = member.sum(1)
    stats = member @ np.array([arom, ring, np.array(z) != 6, charge, np.abs(charge),
                               np.array(degree) == 1, np.array(degree) >= 3], np.float32).T
    x[:size, 16:32] = np.column_stack((num / 50, num / n, stats / 16, stats / num[:, None]))
    for i, (mask, edges, _) in enumerate(tokens):
        for j, (u, v) in enumerate(edges):
            order, cyclic, conj = bonds[u, v]
            if not (mask >> u & 1):
                u, v = v, u
            start = 32 + 16 * j
            x[i, start:start + 16] = (
                order / 3, cyclic, conj, order == 1,
                z[u] / 40, degree[u] / 4, arom[u], ring[u], charge[u], nh[u] / 4,
                z[v] / 40, degree[v] / 4, arom[v], ring[v], charge[v], nh[v] / 4,
            )
    m = mass[:size, None]
    comp = m[0] - m
    angles = np.concatenate((m * FRAG_OMEGA, comp * FRAG_OMEGA,
                             (m - np.rint(m)) * (2 * np.pi * np.array([1, 2, 4, 8]))), axis=1)
    x[:size, 64:] = np.concatenate((np.sin(angles), np.cos(angles)), axis=1)
    distances = Chem.GetDistanceMatrix(mol)
    return dict(x=x, mass=mass, counts=counts, mask=np.arange(MAX_FRAGS) < size,
                **_relations(tokens, distances, systems))


# Scan metadata: precursor, estimated monomer mass, polarity, |z|, multiplicity,
# CE mean / known / dispersion / step count and six basis responses.
META_DIM = 15


def extract_spectrum_features(mzs: Any, ints: Any, precursor: float, adduct: Any,
                              mode: Any, ce_raw: Any, ce_f64=None, instrument=""):
    mz, it = _parse_float_array(mzs), _parse_float_array(ints)
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    good = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[good], it[good]
    peaks = np.zeros((MAX_PEAKS, 2), np.float32)
    if len(mz):
        ix = np.argsort(-it, kind="stable")[:MAX_PEAKS]
        ix = ix[np.argsort(mz[ix], kind="stable")]
        peaks[:len(ix), 0] = mz[ix]
        peaks[:len(ix), 1] = it[ix] / it.max()
    aid, mer, offset, charge, pol = parse_adduct(adduct)
    mode = str(mode).strip().lower()
    if mode.startswith("pos") or mode == "+":
        pol = 1
    elif mode.startswith("neg") or mode == "-":
        pol = -1
    if not aid:
        offset = charge * pol * (H_MASS - ELECTRON)
    prec = float(precursor or 0)
    if not math.isfinite(prec) or prec <= 0:
        prec = 250.
    neutral = max(1., (charge * prec - offset) / mer)
    basis, mean, known, std, steps = ce_bspline_6(ce_raw, ce_f64)
    meta = np.array([prec, neutral, pol, charge, mer, mean, known, std, steps, *basis], np.float32)
    return peaks, meta, aid, parse_instrument(instrument)


def _pair_dot(qk: Tensor) -> Tensor:
    q, k = qk.chunk(2, dim=-1)
    return (q @ k.transpose(-2, -1)) / math.sqrt(32)


class FragmentRelationTransformer(nn.Module):
    """The fifth channel of the structural bias is reserved for reachability."""
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(96, D)
        self.norm = nn.LayerNorm(D)
        self.relation = nn.Embedding(256, HEADS + 1)
        self.path = nn.Embedding(16, HEADS + 1)
        self.ring = nn.Embedding(2, HEADS + 1)
        self.blocks = nn.ModuleList(RelBiasTransformer(D, HEADS, 0.08) for _ in range(6))
        self.final = nn.LayerNorm(D)
        self.readout = nn.Linear(2 * D, 128)

    def forward(self, mol: dict[str, Tensor]):
        mask = mol["mask"]
        h = self.project(mol["x"])
        h = self.norm(h).to(h.dtype)
        bias = (self.relation(mol["relation"].int()) + self.path(mol["path"].int())
                + self.ring(mol["ring"].int())).to(h.dtype)
        attn = bias[..., :HEADS].permute(0, 3, 1, 2).contiguous()
        attn = attn.masked_fill(~mask[:, None, None, :], -1e4)
        for block in self.blocks:
            h = block(h, attn)
        g = self.final(h).to(h.dtype) * mask.unsqueeze(-1)
        mean = g.float().sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        z = self.readout(torch.cat((g[:, 0], mean.to(g.dtype)), -1))
        return g, F.normalize(z.float(), dim=-1), bias[..., -1]


def _fourier(x: Tensor, omega: Tensor) -> Tensor:
    phase = x.unsqueeze(-1) * omega
    return torch.cat((phase.sin(), phase.cos()), -1)


class DirectedExactLossSpecTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("omega", 2 * math.pi / torch.logspace(math.log10(2000), math.log10(.015), 16))
        self.register_buffer("losses", torch.tensor(DIAG_NL_MASSES))
        self.register_buffer("sigmas", torch.tensor([.003, .015, .060]))
        self.register_buffer("offdiag", ~torch.eye(MAX_PEAKS, dtype=torch.bool))
        self.adduct = nn.Embedding(NUM_ADDUCTS, D)
        self.instrument = nn.Embedding(NUM_INSTRUMENTS, D)
        self.condition = nn.Linear(META_DIM - 2, D)
        self.cond_norm = nn.LayerNorm(D)
        self.project = nn.Linear(96, D)
        self.norm = nn.LayerNorm(D)
        self.pair_in = nn.Linear(96, 64)
        self.pair_cond = nn.Linear(D, 64, bias=False)
        self.pair_out = nn.Linear(64, HEADS)
        self.loss_bias = nn.Linear(64, 1, bias=False)
        self.blocks = nn.ModuleList(RelBiasTransformer(D, HEADS, .10) for _ in range(4))
        self.final = nn.LayerNorm(D)
        self.readout = nn.Linear(2 * D, 128)
        self.qk = nn.Linear(D, 2 * 32, bias=False)

    def _features(self, peaks, meta, augment):
        mz, it = peaks.float().unbind(-1)
        if augment and self.training:
            keep = (torch.rand_like(it) >= .06) | (it == it.amax(1, keepdim=True))
            it = it * keep * (.10 * torch.randn_like(it)).exp()
            it = it / it.amax(1, keepdim=True).clamp_min(1e-12)
            mz = mz * (1 + 3e-6 * torch.randn_like(mz))
        valid = it > 0
        mz = mz.masked_fill(~valid, 0.)
        prec, neutral, pol, charge, mer = meta[:, :5].float().split(1, -1)
        # Same-charge precursor relation and monomer -> singly charged product.
        same = (prec - mz) * charge
        single = neutral - (mz - pol * (H_MASS - ELECTRON))
        diff = torch.where((mer == 1) & (charge == 1), same, single)
        product = valid & ((prec - mz).abs() > .8)
        root_i = it.sqrt()
        w = root_i * product
        w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        tic = it / it.sum(1, keepdim=True).clamp_min(1e-12)
        log_i = torch.log1p(100 * it) / math.log(101)
        rank = (-it).argsort(1).argsort(1).float()
        rank_norm = rank / valid.sum(1, keepdim=True).clamp_min(1)
        km = mz * (14. / 14.01565)
        kmd, defect = km - km.round(), mz - mz.round()
        ratio = mz / prec
        relative = torch.stack((
            mz / 1000, prec.expand_as(mz) / 1000, neutral.expand_as(mz) / 1000,
            ratio, mz / neutral, same / 1000, single / 1000, defect, kmd,
            diff - diff.round(), same - same.round(), single - single.round(),
            torch.log1p(diff.abs()) / 7, diff.sign(), (mz > prec).float(), product.float(),
        ), -1)
        intensity = torch.stack((
            it, root_i, log_i, tic, tic.sqrt(), w, rank_norm, 1 / (1 + rank),
            rank.eq(0).float(), rank.lt(5).float(), it.square(), root_i.sqrt(),
            tic * log_i, root_i * ratio, log_i * rank_norm, tic * product,
        ), -1)
        x = torch.cat((_fourier(mz, self.omega), _fourier(diff, self.omega), relative, intensity), -1)
        return x, valid, mz, w, kmd, defect, it

    def _pair_features(self, mz, kmd, defect, it):
        def delta(t):
            return t[:, :, None] - t[:, None, :]

        d = delta(mz)
        err = d.unsqueeze(-1) - self.losses
        rbf = torch.exp(-.5 * (err.unsqueeze(-1) / self.sigmas).square()).flatten(-2)
        double = torch.exp(-.5 * ((2 * d.unsqueeze(-1) - self.losses) / .015).square())
        scalar = torch.stack((delta(kmd), delta(defect), d.sign(), delta(it.clamp_min(1e-8).log()) / 8), -1)
        # 20 x 3 + 20 doubled + 12 signed Fourier + 4 scalar channels.
        return torch.cat((rbf, double, _fourier(d, self.omega[::3]), scalar), -1)

    def forward(self, peaks, meta, adduct, instr, augment=False):
        with torch.autocast(peaks.device.type, enabled=False):
            x, valid, mz, w, kmd, defect, it = self._features(peaks, meta, augment)
            pairs = self._pair_features(mz, kmd, defect, it)
        # Only experimental conditions enter FiLM. No TIC, peak features or precursor.
        cond = self.cond_norm(self.condition(meta[:, 2:]) + self.adduct(adduct) + self.instrument(instr))
        pair_h = F.silu(self.pair_in(pairs) + self.pair_cond(cond)[:, None, None])
        attn = self.pair_out(pair_h).permute(0, 3, 1, 2).contiguous()
        attn = attn.masked_fill(~valid[:, None, None, :], -1e4)
        h = self.project(x)
        h = self.norm(h + cond[:, None].to(h.dtype)).to(h.dtype)
        for block in self.blocks:
            h = block(h, attn)
        h = self.final(h).to(h.dtype) * valid.unsqueeze(-1)
        mean = h.float().sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        z = self.readout(torch.cat((mean, cond), -1))

        # One distribution over ALL ordered, distinct product pairs per scan.
        weight = (w[:, :, None] * w[:, None, :]) * self.offdiag
        u = weight / weight.sum((1, 2), keepdim=True).clamp_min(1e-20)
        logits = _pair_dot(self.qk(h)).float() + self.loss_bias(pair_h).squeeze(-1).float()
        logits = (logits + weight.clamp_min(1e-30).log()).masked_fill(weight == 0, -1e9)
        v = logits.flatten(1).softmax(-1).view_as(weight) * (weight > 0)
        return dict(H=h, z_q=F.normalize(z.float(), dim=-1), c_q=cond, V=v, U=u,
                    mz=mz, w=w, meta=meta, adduct=adduct, instr=instr)


def _carrier_table() -> Tensor:
    """Exact neutral additions for the retained carrier. Electron correction is applied later."""
    # H, C, O, other added mass. Only H/C/O can be lost in this vocabulary.
    na, potassium, cl, nitrogen = 22.989769282, 38.963706486, 34.968852682, 14.003074004
    additions = {
        "[M+Na]+": (0, 0, 0, na), "[2M+Na]+": (0, 0, 0, na),
        "[M+K]+": (0, 0, 0, potassium), "[M+Cl]-": (0, 0, 0, cl),
        "[M+NH4]+": (4, 0, 0, nitrogen), "[2M+NH4]+": (4, 0, 0, nitrogen),
        "[M+CH2O2-H]-": (1, 1, 2, 0), "[2M+CH2O2-H]-": (1, 1, 2, 0),
        "[M+C2H4O2-H]-": (3, 2, 2, 0), "[M+C2H4N]+": (4, 2, 0, nitrogen),
        "[M-H2O+H]+": (-1, 0, -1, 0), "[M-2H2O+H]+": (-3, 0, -2, 0),
        "[M-H2O]+": (-2, 0, -1, 0), "[M-H2O-H]-": (-3, 0, -1, 0),
        "[M-CH3]-": (-3, -1, 0, 0), "[2M+Na-2H]-": (-2, 0, 0, na),
        "[M+2H]2+": (2, 0, 0, 0), "[M-2H]2-": (-2, 0, 0, 0),
        "[2M+H]+": (1, 0, 0, 0), "[2M-H]-": (-1, 0, 0, 0),
    }
    # [M+H]+, [M-H]-, [M]+ and [M]- already occur among the first three states.
    table = torch.zeros(NUM_ADDUCTS, 6)
    for name, (h, c, o, extra) in additions.items():
        aid, mer, _, charge, sign = ADDUCT_SPECS[name]
        shift = h * H_MASS + 12 * c + 15.99491462 * o + extra
        table[aid] = torch.tensor([h, c, o, shift, charge * sign, mer - 1])
    return table


def _ion_density(mz, mu, sigma, pi):
    """FP32 marginal per fragment. Only this large residual grid needs recomputing in backward."""
    delta = mz[:, None, :, None, None] - mu[:, :, None]
    std = sigma[:, :, None]
    narrow = torch.exp(-.5 * (delta / std).square()) / std
    wide = torch.exp(-.5 * (delta / .05).square()) / .05
    return (((.9 * narrow + .1 * wide) * (1 / math.sqrt(2 * math.pi))) * pi[:, :, None]).sum(-1)


class ContinuousIonMixtureHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.film = nn.Linear(D, 2 * D)
        self.emission = nn.Linear(D, J)
        self.noise = nn.Linear(D, 1)
        self.log_error = nn.Embedding(NUM_INSTRUMENTS, 2)
        nn.init.zeros_(self.log_error.weight)
        self.register_buffer("carrier", _carrier_table())
        self.register_buffer("offsets", torch.tensor([0., -1., 1.]))
        self.register_buffer("unknown", torch.tensor([1., -1., 0.]))

    def ion_masses(self, mass, hco, mask, meta, adduct):
        # [scan, candidate, fragment, state]. The first three states are singly
        # charged. If even polarity is unknown, keep both protonation directions.
        pol = meta[:, 2:3].float()
        dh = torch.where(pol != 0, pol + self.offsets, self.unknown)
        sign = torch.where(pol != 0, pol, self.unknown)
        basic = mass[..., None] + (dh * H_MASS - sign * ELECTRON)[:, None, None]
        possible = ((hco[..., :1] + dh[:, None, None]) >= 0) & (sign[:, None, None] != 0)
        carrier = self.carrier[adduct]
        z, extra = carrier[:, 4], carrier[:, 5, None, None]
        # Retaining a dimer means the cleaved fragment plus one intact monomer.
        total = mass + extra * mass[:, :, :1] + carrier[:, 3, None, None]
        retained = (total - z[:, None, None] * ELECTRON) / z.abs().clamp_min(1)[:, None, None]
        composition = hco + extra[..., None] * hco[:, :, :1] + carrier[:, None, None, :3]
        compatible = ((z.sign() == pol[:, 0]) & (z.abs() == meta[:, 3])
                      & (carrier[:, 5] + 1 == meta[:, 4]) & (z != 0))
        can_retain = (composition >= 0).all(-1) & compatible[:, None, None]
        mu = torch.cat((basic, retained[..., None]), -1)
        valid = torch.cat((possible, can_retain[..., None]), -1) & mask[..., None] & (mu > 0)
        return mu.masked_fill(~valid, 0.), valid

    def forward(self, sp, g, mass, hco, mask):
        gamma, beta = self.film(sp["c_q"]).chunk(2, -1)
        state = (1 + gamma[:, None, None]) * g + beta[:, None, None]
        ions = self.emission(state).float()
        noise = self.noise(state[:, :, 0]).float()
        with torch.autocast(g.device.type, enabled=False):
            mu, valid = self.ion_masses(mass.float(), hco.float(), mask, sp["meta"], sp["adduct"])
            logits = ions.masked_fill(~valid, -torch.inf).flatten(2)
            mixture = torch.cat((noise, logits), -1).softmax(-1)
            pi = mixture[..., 1:].view_as(mu)
            abs_scale, ppm_scale = self.log_error(sp["instr"]).float().clamp(-4, 4).exp().unbind(-1)
            sigma = torch.hypot(.003 * abs_scale[:, None, None, None],
                                8e-6 * ppm_scale[:, None, None, None] * mu)
            mz, w = sp["mz"], sp["w"]
            if self.training and g.is_cuda and torch.is_grad_enabled():
                partial = checkpoint(_ion_density, mz, mu, sigma, pi,
                                     use_reentrant=False, preserve_rng_state=False)
            else:
                partial = _ion_density(mz, mu, sigma, pi)
            span = torch.maximum(sp["meta"][:, :1], mz.amax(1, keepdim=True)).clamp_min(1.)
            scale = .5 * span
            bg = 1 / (math.pi * scale * (1 + ((mz - scale) / scale).square()))
            density = (partial.sum(-1) + mixture[..., :1] * bg[:, None]).clamp_min(1e-30)
            score = (w[:, None] * (density.log() - bg[:, None].log())).sum(-1)
            r = (partial / density[..., None]) * (w[:, None, :, None] > 0)
        return score, r


class MultiPeakPathConsistencyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.qk = nn.Linear(D, 64, bias=False)

    def reachability(self, g, bias, subset):
        return torch.sigmoid(_pair_dot(self.qk(g)) + bias) * subset

    def forward(self, sp, r, a):
        # bmm participates in BF16 autocast. Accumulate the signed contrast in FP32.
        flat = r.flatten(0, 1)
        v_hat = torch.bmm(torch.bmm(flat, a.flatten(0, 1)), flat.transpose(1, 2))
        contrast = sp["V"] - sp["U"]
        return (v_hat.float().unflatten(0, r.shape[:2]) * contrast[:, None]).sum((-1, -2))


class GraphSpecFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fragment = FragmentRelationTransformer()
        self.spectrum = DirectedExactLossSpecTransformer()
        self.mixture = ContinuousIonMixtureHead()
        self.path = MultiPeakPathConsistencyHead()
        self.eta = nn.Parameter(torch.tensor([12., 1.5, 4.]).expm1().log())
        self.tau = nn.Parameter(torch.zeros(NUM_ADDUCTS))

    def encode_molecules(self, mol):
        g, z, bias = self.fragment(mol)
        a = self.path.reachability(g, bias, mol["subset"])
        hco = mol["hco"] if "hco" in mol else torch.stack([mol["counts"][..., i] for i in (1, 6, 8)], -1)
        return dict(G=g, z_c=z, A=a, mass=mol["mass"], mask=mol["mask"], hco=hco)

    def encode_spectrum(self, scans, augment=False):
        return self.spectrum(**scans, augment=augment)

    def score_encoded(self, sp, mo, indices):
        """indices[S,K] maps scan-candidate pairs into the unique molecule cache."""
        global_score = (sp["z_q"][:, None] * mo["z_c"][indices]).sum(-1)
        density, r = self.mixture(sp, mo["G"][indices], mo["mass"][indices],
                                  mo["hco"][indices], mo["mask"][indices])
        path = self.path(sp, r, mo["A"][indices])
        lg, ld, lp = F.softplus(self.eta).unbind()
        temp = (self.tau - self.tau.mean()).exp()[sp["adduct"]]
        total = (lg * global_score + ld * density + lp * path) / temp[:, None]
        return dict(total=total, s_global=global_score, s_density=density, s_path=path)

    def _scan_block(self, scans, mo, indices, augment, pair_chunk):
        sp = self.encode_spectrum(scans, augment)
        step = max(1, pair_chunk // indices.shape[1])
        parts = []
        for start in range(0, len(indices), step):
            sl = slice(start, start + step)
            parts.append(self.score_encoded({k: v[sl] for k, v in sp.items()}, mo, indices[sl]))
        return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}

    def forward(self, scans, mol, indices, augment=False, pair_chunk=1024):
        mo = self.encode_molecules(mol)
        # An unusually frequent molecule can exceed the nominal scan budget.
        # Recompute only scan-side activations for these groups, preserving dropout RNG.
        if len(indices) <= 256:
            return self._scan_block(scans, mo, indices, augment, pair_chunk)
        blocks = []
        for start in range(0, len(indices), 256):
            sl = slice(start, start + 256)
            args = ({k: v[sl] for k, v in scans.items()}, mo, indices[sl], augment, pair_chunk)
            if self.training and torch.is_grad_enabled():
                blocks.append(checkpoint(self._scan_block, *args, use_reentrant=False))
            else:
                blocks.append(self._scan_block(*args))
        return {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}
