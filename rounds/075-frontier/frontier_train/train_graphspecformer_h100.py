"""Single-H100 GraphSpecFormer training on the five Wave-170 shards.

python3 train_graphspecformer_h100.py --data-dir /path/to/wave170 --save-dir /path/to/output
python3 train_graphspecformer_h100.py --smoke-synthetic --save-dir /tmp/gsf_smoke
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__:
    from .graphspecformer_model import (
        MAX_PEAKS, META_DIM, GraphSpecFormer, canonical_parent, extract_spectrum_features,
        fragment_features,
    )
else:
    from graphspecformer_model import (
        MAX_PEAKS, META_DIM, GraphSpecFormer, canonical_parent, extract_spectrum_features,
        fragment_features,
    )

K = 16
HardList = dict[int, tuple[tuple[int, ...], tuple[int, ...]]]


def _feature_block(items):
    from rdkit import Chem

    groups, valid_feats, valid_keys = [], [], []
    skipped = 0
    for key, smi in items:
        try:
            mol = canonical_parent(smi)
            feat = fragment_features(mol)
            # An empty Murcko scaffold must not combine all acyclic structures.
            core = Chem.MurckoDecompose(mol)
            group = core if core.GetNumAtoms() else mol
            g_smi = Chem.MolToSmiles(group, isomericSmiles=False)
            # Exact mass includes every element. Only these three can be subtracted.
            counts = feat.pop("counts")
            feat["hco"] = counts[:, [1, 6, 8]]
            valid_keys.append(key)
            groups.append(g_smi)
            valid_feats.append(feat)
        except Exception:
            skipped += 1
    if not valid_feats:
        return [], [], {}, skipped
    return valid_keys, groups, {k: np.stack([f[k] for f in valid_feats]) for k in valid_feats[0]}, skipped


class MolBank:
    """Preallocate the complete feature bank on the training device."""
    def __init__(self, catalog: dict[str, str], device: torch.device, workers: int):
        items = list(catalog.items())
        n_total = len(items)
        self.keys = []
        self.groups = []
        self.tensors = {}
        self.device = device
        blocks = [items[i:i + 128] for i in range(0, n_total, 128)]
        n_valid = 0
        n_skipped = 0
        seen = 0
        next_log = 25000

        def _consume(blk_len, result):
            nonlocal n_valid, n_skipped, seen, next_log
            vkeys, groups, arrays, sk = result
            n_skipped += sk
            seen += blk_len
            if vkeys:
                self._append(n_total, n_valid, vkeys, groups, arrays)
                n_valid += len(vkeys)
            if seen >= next_log or seen == n_total:
                print(f"[MolBank] featurized {seen}/{n_total} (valid={n_valid}, skipped={n_skipped})", flush=True)
                while next_log <= seen:
                    next_log += 25000

        if workers > 1:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
                for blk, result in zip(blocks, pool.map(_feature_block, blocks)):
                    _consume(len(blk), result)
        else:
            for blk in blocks:
                _consume(len(blk), _feature_block(blk))

        if n_valid == 0:
            raise RuntimeError("MolBank had 0 valid molecules")
        if n_valid < n_total:
            self.tensors = {k: v[:n_valid].contiguous() for k, v in self.tensors.items()}
        self.index = {key: i for i, key in enumerate(self.keys)}

    def _append(self, capacity, start, vkeys, groups, arrays):
        self.keys.extend(vkeys)
        self.groups.extend(groups)
        for name, array in arrays.items():
            src = torch.from_numpy(array)
            if name not in self.tensors:
                dtype = _amp_dtype(self.device) if name == "x" and self.device.type == "cuda" else src.dtype
                self.tensors[name] = torch.empty((capacity, *src.shape[1:]), dtype=dtype,
                                                 device=self.device)
            self.tensors[name][start:start + len(vkeys)].copy_(src)

    def gather(self, indices):
        return {k: v.index_select(0, indices) for k, v in self.tensors.items()}


def _keys(values):
    return () if values is None or isinstance(values, float) else map(str, values)


def build_hardneg_lookup(rows, bank: MolBank, train_pool: list[int]) -> HardList:
    """Intersect both endpoints, merge repeated index rows, prefer formula on overlap."""
    allowed = {bank.keys[i]: i for i in train_pool}
    merged = {}
    for row in rows:
        pos = allowed.get(str(row.canon_key14))
        if pos is None:
            continue
        formula, tight = merged.setdefault(pos, (set(), set()))
        for target, keys in ((formula, row.same_formula_keys), (tight, row.tight_mass_keys)):
            target.update(allowed[key] for key in _keys(keys) if key in allowed)
        formula.discard(pos)
        tight.discard(pos)
    return {p: (tuple(sorted(f)), tuple(sorted(t - f))) for p, (f, t) in merged.items()}


def sample_candidates(truths, hard: HardList, train_pool: list[int], mined, rng: random.Random):
    """Reserve the three mined slots before drawing up to seven and four static negatives."""
    if len(train_pool) < K:
        raise ValueError(f"Need at least {K} distinct training keys")
    result = np.empty((len(truths), K), np.int64)
    for i, pos in enumerate(truths):
        same, tight = hard.get(int(pos), ((), ()))
        chosen = [int(pos)]
        if mined is not None:
            chosen.extend(int(v) for v in mined[i] if v >= 0)
        for source, limit in ((same, 7), (tight, 4)):
            available = source if mined is None else [v for v in source if v not in chosen]
            chosen.extend(rng.sample(available, min(limit, len(available))))
        # K distinct draws suffice even if they contain every already selected key.
        for neg in rng.sample(train_pool, K):
            if neg not in chosen:
                chosen.append(neg)
                if len(chosen) == K:
                    break
        result[i] = chosen
    return result


def _device_index(array, device):
    src = torch.from_numpy(np.ascontiguousarray(array, dtype=np.int64))
    if device.type == "cuda":
        return src.pin_memory().to(device, non_blocking=True)
    return src


@dataclass
class ScanBank:
    data: dict[str, Tensor]
    truths: np.ndarray      # one per molecule
    ptr: np.ndarray         # offsets into scans sorted by molecule
    owner: Tensor           # scan -> molecule row
    weights: Tensor         # 1 / (number of adducts * scans of that adduct)

    def batches(self, size, rng=None):
        """Pack intact molecule groups to a scan budget, retaining every scan."""
        order = np.arange(len(self.truths))
        if rng is not None:
            rng.shuffle(order)
        batches, start, count = [], 0, 0
        for i, n in enumerate(np.diff(self.ptr)[order]):
            if count and count + n > size:
                batches.append(order[start:i])
                start, count = i, 0
            count += n
        batches.append(order[start:])
        return batches

    def fetch(self, groups):
        starts = self.ptr[groups]
        lengths = self.ptr[groups + 1] - starts
        ends = lengths.cumsum()
        rows = np.arange(ends[-1]) + np.repeat(starts - (ends - lengths), lengths)
        ix = _device_index(rows, self.owner.device)
        owner = _device_index(np.repeat(np.arange(len(groups)), lengths), self.owner.device)
        scans = {k: v.index_select(0, ix) for k, v in self.data.items()}
        return scans, owner, self.weights.index_select(0, ix)


def prepare_scans(rows, n, bank: MolBank, allowed: set[int]) -> ScanBank:
    peaks = np.zeros((n, MAX_PEAKS, 2), np.float32)
    meta = np.empty((n, META_DIM), np.float32)
    ids = np.empty((n, 4), np.int64)
    unknown = {}
    kept = 0
    for r in rows:
        pos = bank.index.get(str(r.canon_key14))
        if pos not in allowed:
            continue
        pk, mt, aid, iid = extract_spectrum_features(
            getattr(r, "ms2_mzs_top64", getattr(r, "ms2_mzs", None)),
            getattr(r, "ms2_ints_top64", getattr(r, "ms2_normalized_intensities", None)),
            r.precursor_mz, r.adduct, getattr(r, "ionization_mode", ""),
            getattr(r, "collision_energy_raw", getattr(r, "collision_energy_ev", None)),
            getattr(r, "collision_energy_ev_f64", None), getattr(r, "instrument_type", ""),
        )
        if pk[0, 1] <= 0:
            continue
        # Keep aliases of known carriers together. Unknown adducts share a
        # model embedding, but different names/polarities are different groups.
        group = aid
        if aid == 0:
            label = ("".join(str(r.adduct).split()), int(mt[2]))
            group = unknown.setdefault(label, -1 - len(unknown))
        peaks[kept], meta[kept], ids[kept] = pk, mt, (pos, aid, iid, group)
        kept += 1
    if not kept:
        raise ValueError("No eligible spectra")
    order = ids[:kept, 0].argsort(kind="stable")
    pos, aid, iid, adduct_group = ids[order].T
    truths, owner, counts = np.unique(pos, return_inverse=True, return_counts=True)
    ptr = np.r_[0, counts.cumsum()]
    # The same weights serve ranking, frozen global mining, and dev evaluation.
    pair, inverse, repeats = np.unique(np.stack((owner, adduct_group), 1), axis=0,
                                       return_inverse=True, return_counts=True)
    n_adduct = np.bincount(pair[:, 0])
    weights = 1. / (n_adduct[owner] * repeats[inverse.reshape(-1)])
    data = dict(peaks=peaks[order], meta=meta[order], adduct=aid, instr=iid)
    tensors = {k: torch.from_numpy(np.ascontiguousarray(v)).to(bank.device) for k, v in data.items()}
    return ScanBank(tensors, truths, ptr, _device_index(owner, bank.device),
                    torch.as_tensor(weights, device=bank.device, dtype=torch.float32))


def load_data(directory, device, workers):
    import pandas as pd

    # Resolve a single shard directory. No traversal or automatic loading of other panels.
    catalog = pd.read_parquet(directory / "safe_mol_catalog.parquet",
                              columns=["canon_key14", "normalized_smiles", "is_dev2k"])
    dev = pd.read_parquet(directory / "dev_2k.parquet")
    panel = pd.read_parquet(directory / "dev_2k_eval.parquet",
                            columns=["canon_key14", "candidate_key14s"])
    catalog = catalog.dropna(subset=["canon_key14", "normalized_smiles"])
    flagged = catalog.is_dev2k.fillna(True).astype(bool)
    dev_keys = (set(catalog.loc[flagged, "canon_key14"].astype(str)) |
                set(dev.canon_key14.astype(str)) | set(panel.canon_key14.astype(str)))
    bank = MolBank(dict(zip(catalog.canon_key14.astype(str), catalog.normalized_smiles)), device, workers)
    held = {bank.index[k] for k in dev_keys if k in bank.index}
    held_groups = {bank.groups[i] for i in held}
    train_pool = [i for i, group in enumerate(bank.groups) if i not in held and group not in held_groups]
    print(f"[MolBank] total={len(bank.keys)} dev={len(held)} train_pool={len(train_pool)} "
          f"excluded_by_scaffold={len(bank.keys) - len(held) - len(train_pool)}", flush=True)
    hn = pd.read_parquet(directory / "hard_neg_index.parquet",
                         columns=["canon_key14", "same_formula_keys", "tight_mass_keys"])
    hard = build_hardneg_lookup(hn.itertuples(index=False), bank, train_pool)
    del hn
    candidates = {}
    for row in panel.itertuples(index=False):
        key = str(row.canon_key14)
        if key in bank.index:
            keys = dict.fromkeys([key, *_keys(row.candidate_key14s)])
            candidates[bank.index[key]] = [bank.index[k] for k in keys if k in bank.index]
    eval_held = {i for i in held if len(candidates.get(i, ())) >= 2}
    print(
        f"[DevPanel] held={len(held)} eval_held_ge2={len(eval_held)} dropped_lt2={len(held) - len(eval_held)}",
        flush=True,
    )
    min_req = max(1, int(0.8 * len(held))) if len(held) >= 10 else 1
    if len(eval_held) < min_req:
        raise ValueError(f"Too few dev molecules with >=2 candidates: {len(eval_held)}/{len(held)}")
    train = pd.read_parquet(directory / "alladduct_train_600k.parquet")
    tr = prepare_scans(train.itertuples(index=False), len(train), bank, set(train_pool))
    dv = prepare_scans(dev.itertuples(index=False), len(dev), bank, eval_held)
    if any(len(candidates.get(i, ())) < 2 for i in dv.truths):
        raise ValueError("Missing dev candidate list or no available negatives")
    print(f"[Scans] train={tr.ptr[-1]}/{len(train)} dev={dv.ptr[-1]}/{len(dev)} "
          f"train_molecules={len(tr.truths)} dev_molecules={len(dv.truths)}", flush=True)
    return bank, tr, dv, candidates, hard, train_pool


def aggregate(scores, owner, weights, n_mol):
    """Exactly mean_adduct(mean_scan(score)), including uneven replicate counts."""
    out = scores.new_zeros((n_mol, scores.shape[-1]), dtype=torch.float32)
    return out.index_add_(0, owner, scores.float() * weights[:, None])


def score_batch(model, bank, scans, owner, candidates, augment=False):
    # Deduplicate the small CPU id matrix before issuing any GPU gathers. No
    # device-side unique/nonzero with data-dependent host synchronization.
    unique, inverse = np.unique(candidates.ravel(), return_inverse=True)
    mol = bank.gather(_device_index(unique, bank.device))
    lookup = _device_index(inverse.reshape(candidates.shape), bank.device)
    return model(scans, mol, lookup.index_select(0, owner), augment=augment)


def compute_loss(model, out, owner, weights, n_mol):
    scores = aggregate(out["total"], owner, weights, n_mol)
    target = torch.zeros(n_mol, device=scores.device, dtype=torch.long)
    rank_loss = F.cross_entropy(scores, target)
    truth = scores[:, :1]
    wrong = scores[:, 1:].topk(4, dim=1).values
    with torch.no_grad():
        # Ties put the truth last. Only the first four incorrect entries contribute.
        rank_y = 1 + (scores[:, 1:] >= truth).sum(1, keepdim=True)
        rank_j = torch.arange(1, 5, device=scores.device) + (wrong < truth).long()
        utility = (rank_y.float().reciprocal() - rank_j.float().reciprocal()).abs()
    rr = (utility * F.softplus(wrong - truth)).mean()
    global_loss = F.cross_entropy(14 * out["s_global"], target.index_select(0, owner))
    density_loss = -out["s_density"][:, 0].mean()
    return (rank_loss + .25 * rr + .20 * global_loss + .15 * density_loss
            + 1e-3 * model.tau.square().sum())


def _amp_dtype(device):
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _amp(device):
    return torch.autocast("cuda", dtype=_amp_dtype(device), enabled=device.type == "cuda")


@torch.no_grad()
def mine_hard_negatives(model, bank, train, train_pool, hard, batch_size):
    """Frozen previous epoch. Weighted mean of z_q preserves the mean of per-scan dot products."""
    model.eval()
    device = bank.device
    z_c = torch.zeros((len(bank.keys), 128), device=device)
    z_q = torch.zeros((len(train.truths), 128), device=device)
    with _amp(device):
        for start in range(0, len(train_pool), 1024):
            ix = _device_index(train_pool[start:start + 1024], device)
            _, z, _ = model.fragment(bank.gather(ix))
            z_c.index_copy_(0, ix, z.float())
        for start in range(0, len(train.owner), batch_size):
            sl = slice(start, start + batch_size)
            sp = model.encode_spectrum({k: v[sl] for k, v in train.data.items()})
            z_q.index_add_(0, train.owner[sl], sp["z_q"].float() * train.weights[sl, None])

    # Only score each training molecule's own whitelisted neighborhood. Sorting by
    # length avoids padding every neighborhood to the largest one in the bank.
    rows = []
    for i, pos in enumerate(train.truths):
        same, tight = hard.get(int(pos), ((), ()))
        if same or tight:
            rows.append((i, same + tight))
    rows.sort(key=lambda row: len(row[1]))
    mined = torch.full((len(train.truths), 3), -1, dtype=torch.long, device=device)
    for start in range(0, len(rows), 256):
        block = rows[start:start + 256]
        ids = np.full((len(block), max(3, len(block[-1][1]))), -1, np.int64)
        for j, (_, neighbors) in enumerate(block):
            ids[j, :len(neighbors)] = neighbors
        ix = _device_index([i for i, _ in block], device)
        cand = _device_index(ids, device)
        sim = (z_q[ix, None] * z_c[cand.clamp_min(0)]).sum(-1)
        top = sim.masked_fill(cand < 0, -torch.inf).topk(3, dim=1).indices
        mined.index_copy_(0, ix, cand.gather(1, top))
    return mined.cpu().numpy()


@torch.no_grad()
def evaluate_dev(model, bank, dev, candidates, batch_size):
    model.eval()
    ranks = []
    widest = max(len(candidates[i]) for i in dev.truths)
    budget = min(batch_size, max(1, batch_size * K // widest))
    with _amp(bank.device):
        for groups in dev.batches(budget):
            rows = [candidates[pos] for pos in dev.truths[groups]]
            lengths = np.asarray([len(row) for row in rows])
            mat = np.full((len(rows), max(lengths)), rows[0][0], np.int64)
            for i, row in enumerate(rows):
                mat[i, :len(row)] = row
            scans, owner, weights = dev.fetch(groups)
            out = score_batch(model, bank, scans, owner, mat)
            scores = aggregate(out["total"], owner, weights, len(groups))
            valid = torch.arange(mat.shape[1], device=bank.device) < _device_index(lengths, bank.device)[:, None]
            ranks.append(1 + ((scores[:, 1:] >= scores[:, :1]) & valid[:, 1:]).sum(1))
    rank = torch.cat(ranks).cpu().numpy()
    return dict(n_mols=len(rank), mrr=float(np.mean(1 / rank)), top1=float(np.mean(rank == 1)),
                mrr25=float(np.mean((rank <= 25) / rank)))


def make_optimizer(model, lr, wd, device):
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.}],
                             lr=lr, fused=device.type == "cuda")


def learning_rate(step, total, peak, floor):
    warmup = max(1, round(.05 * total))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step + 1 - warmup) / (total - warmup)
    return floor + .5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def train_h100(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Full training requires a CUDA device")
    device = torch.device("cuda")
    amp_dt = _amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dt == torch.float16))
    start = time.monotonic()
    bank, train, dev, candidates, hard, pool = load_data(args.data_dir, device, args.workers)
    model = GraphSpecFormer().to(device)
    opt = make_optimizer(model, args.lr, args.weight_decay, device)
    rng = random.Random(args.seed)
    shuffle = np.random.default_rng(args.seed)
    plan = [train.batches(args.batch_size, shuffle) for _ in range(args.epochs)]
    total_steps = sum(map(len, plan))
    step, best, history = 0, -1., []
    print(f"[Init] gpu={torch.cuda.get_device_name()} amp_dtype={amp_dt} parameters={sum(p.numel() for p in model.parameters())} "
          f"steps={total_steps} setup_s={time.monotonic() - start:.1f}", flush=True)
    for epoch, batches in enumerate(plan, 1):
        t0 = time.monotonic()
        mined = None if epoch == 1 else mine_hard_negatives(
            model, bank, train, pool, hard, args.batch_size)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        running = torch.zeros((), device=device)
        train_start = time.monotonic()
        done_specs = 0
        for ep_step, groups in enumerate(batches, 1):
            mat = sample_candidates(train.truths[groups], hard, pool,
                                    None if mined is None else mined[groups], rng)
            scans, owner, weights = train.fetch(groups)
            lr = learning_rate(step, total_steps, args.lr, args.min_lr)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with _amp(device):
                out = score_batch(model, bank, scans, owner, mat, augment=True)
                loss = compute_loss(model, out, owner, weights, len(groups))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            running += loss.detach()
            done_specs += len(owner)
            step += 1
            if ep_step % 400 == 0:
                rate = done_specs / max(time.monotonic() - train_start, 1e-3)
                print(f"[Ep {epoch}] step {ep_step}/{len(batches)} loss={(running / ep_step).item():.4f} ({rate:.0f} spec/s)", flush=True)

        mean_loss = float((running / len(batches)).cpu())
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"Non-finite epoch loss at epoch {epoch}")
        train_time = time.monotonic() - train_start
        metrics = evaluate_dev(model, bank, dev, candidates, args.batch_size)
        record = dict(epoch=epoch, steps=step, train_loss=mean_loss, dev_2k=metrics,
                      spectra_per_s=round(len(train.owner) / train_time, 1),
                      peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      epoch_s=round(time.monotonic() - t0, 1))
        history.append(record)
        print(json.dumps(record), flush=True)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        state = dict(model_state=model.state_dict(), config=config, epoch=epoch, step=step, dev_2k=metrics)
        torch.save({**state, "optimizer": opt.state_dict()}, args.save_dir / "last_ckpt.pt")
        if metrics["mrr25"] > best:
            best = metrics["mrr25"]
            torch.save(state, args.save_dir / "best_model.pt")
        (args.save_dir / "train_metrics.json").write_text(
            json.dumps(dict(best_dev_mrr25=best, history=history), indent=2), encoding="utf-8")
        if time.monotonic() - start > args.max_hours * 3600:
            print("[TimeGuard] stopping cleanly", flush=True)
            break


def run_synthetic_smoke(save_dir):
    """One small CPU FP32 update, independent candidate chunks and a checkpoint round trip."""
    t0 = time.monotonic()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    smiles = ["CCO", "CCOc1ccccc1", "COC", "CCCO", "CCN", "CC(=O)O", "CCC", "CC(C)O",
              "c1ccccc1", "C1CCCCC1", "CN", "OCCO", "CO", "CCCC", "COC(C)C", "CCCN",
              "OCc1ccccc1", "c1ccncc1", "CC(C)C", "CCOC", "CC(C)N"]
    bank = MolBank({str(i): s for i, s in enumerate(smiles)}, device, workers=0)
    _, _, reordered, sk = _feature_block([("1", "c1ccccc1OCC")])
    assert sk == 0 and any(True for _ in [1])
    if any(not np.array_equal(bank.tensors[k][1].numpy(), v[0]) for k, v in reordered.items()):
        raise RuntimeError("Canonical fragment features changed under atom reordering")
    pool = list(range(len(smiles) - 1))
    rows = [SimpleNamespace(canon_key14=str(i), same_formula_keys=["0", "2", "2", "20", "3"],
                            tight_mass_keys=["1", "2", "4", "5", "20"]) for i in (0, 1)]
    hard = build_hardneg_lookup(rows, bank, pool)
    # Replicate [M+H]+ twice, then one sodium scan for the same molecule.
    scans = [
        ("0", "[M+H]+", 47.04914, [16.03075, 30.04640, 47.04914]),
        ("0", "[M+H]+", 47.04914, [16.03080, 32.02569, 47.04914]),
        ("0", "[M+Na]+", 69.03108, [38.01270, 52.02835, 69.03108]),
        ("1", "[M-2H]2-", 60.02950, [14.01620, 28.03185, 60.02950]),
        ("1", "[2M+H]+", 245.15361, [16.03075, 30.04640, 245.15361]),
    ]
    spectra = [SimpleNamespace(canon_key14=k, adduct=a, precursor_mz=p, ms2_mzs_top64=m,
                               ms2_ints_top64=[1., .6, .1], collision_energy_raw=[15, 32],
                               instrument_type="Orbitrap") for k, a, p, m in scans]
    data = prepare_scans(spectra, len(spectra), bank, set(pool))
    batch, owner, weights = data.fetch(np.arange(len(data.truths)))
    model = GraphSpecFormer()
    count = sum(p.numel() for p in model.parameters())
    opt = make_optimizer(model, 4e-4, .01, device)
    rng = random.Random(42)
    mat = sample_candidates(data.truths, hard, pool, None, rng)
    out = score_batch(model, bank, batch, owner, mat, augment=True)
    if not out["s_path"].abs().any():
        raise RuntimeError("Synthetic peaks did not exercise the path head")
    loss = compute_loss(model, out, owner, weights, len(mat))
    loss.backward()
    finite = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if not torch.isfinite(loss) or not finite:
        raise FloatingPointError("Non-finite loss or missing/non-finite gradients")
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    print(f"[Smoke] parameters={count} loss={loss.detach():.6f} grad_norm={norm:.6f} finite_grads={finite}")

    model.eval()
    mined = mine_hard_negatives(model, bank, data, pool, hard, batch_size=5)
    mat = sample_candidates(data.truths, hard, pool, mined, rng)
    if any(len(set(row)) != K or not set(row).issubset(pool) for row in mat):
        raise RuntimeError("Invalid training candidate set")
    candidates = dict(zip(data.truths, mat.tolist()))
    metrics = evaluate_dev(model, bank, data, candidates, batch_size=5)
    path = save_dir / "smoke_model.pt"
    torch.save({"model_state": model.state_dict()}, path)
    restored = GraphSpecFormer().eval()
    restored.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model_state"])
    with torch.no_grad():
        reference = score_batch(model, bank, batch, owner, mat)["total"]
        reloaded = score_batch(restored, bank, batch, owner, mat)["total"]
        permutation = np.random.default_rng(7).permutation(K)
        pieces = [score_batch(restored, bank, batch, owner, mat[:, ix])["total"]
                  for ix in np.split(permutation, [1, 6, 13])]
        chunked = torch.cat(pieces, 1)[:, np.argsort(permutation)]
        diff = (chunked - reference).abs().max()
        if not torch.equal(reloaded, reference) or not diff < 1e-4:
            raise RuntimeError(f"FP32 checkpoint or chunk mismatch: {diff}")
    print(f"[Smoke] eval_mrr={metrics['mrr']:.6f} fp32_chunk_max_diff={diff:.9g} checkpoint_reload=OK")
    print(f"[Smoke PASS] elapsed={time.monotonic() - t0:.2f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, help="Directory containing the five Wave-170 parquet files")
    p.add_argument("--save-dir", type=Path, default=Path("/kaggle/working/gsf_out"))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256, help="Target scans per batch, keeping groups intact")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-hours", type=float, default=7.5)
    p.add_argument("--smoke-synthetic", action="store_true")
    args = p.parse_args()
    if not args.smoke_synthetic and args.data_dir is None:
        p.error("Specify --data-dir for H100 training")
    if args.batch_size <= 0 or args.epochs <= 0:
        p.error("Batch size and epochs must be positive")
    torch.manual_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke_synthetic:
        run_synthetic_smoke(args.save_dir)
    else:
        train_h100(args)


if __name__ == "__main__":
    main()
