"""Replay native FPNet A scores, then discount duplicate fingerprint partitions within a formula."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from evaluate import baseline
from relist_unseen import original_identities, read_scores
from retrieval_pilot_score import digest


MODEL = 'enveda-075-np-virtual-window-full-main-fpnet-a'
BASE = 'enveda-075-np-recall-reseal'
CONTROL = 'enveda-075-full-main-unseen'
ASSET = 'casmi26-attributed-v4g-reproduction-assets'
RAW_SHA = '53df8277fad638f7a978dbf9dfca6137f084f9b630553115a0d801a53738de91'
CONTROL_SHA = '62a857d612fb7d04bafd8eb3ee32403f1d7bbcc95da93a42bd0f22823ffbe1de'
ARMS = ('native', 'half', 'mean', 'shuffled_half')


def mounted(filename, *namespaces):
    path, = [p for p in Path('/kaggle/input').rglob(filename) if all(x in p.parts for x in namespaces)]
    return path


def partitions(bits, logits, mid, formula):
    n = len(bits)
    orders = {arm: np.arange(n) for arm in ARMS}
    if n < 3:
        return orders, 0, 0
    changes = np.logical_xor(bits, bits[0]).T
    selected = np.any(changes, axis=1)
    if not selected.any():
        return orders, 0, 0
    signatures = np.packbits(changes[selected], axis=1)
    _, group, counts = np.unique(signatures, axis=0, return_inverse=True, return_counts=True)
    counts_by_bit = counts[group.reshape(-1)].astype(float)
    if np.all(counts_by_bit == counts_by_bit[0]):
        return orders, len(counts_by_bit), len(counts)
    root_weight = 1 / np.sqrt(counts_by_bit)
    seed = int.from_bytes(sha256(f'np60-partitions-v1|{mid}|{formula}'.encode()).digest()[:8], 'big')
    weights = {'half': root_weight, 'mean': 1 / counts_by_bit,
               'shuffled_half': np.random.default_rng(seed).permutation(root_weight)}
    # All candidates have the same contribution from the omitted constant bits.
    evidence = bits[:, selected].astype(float)
    for arm, weight in weights.items():
        value = evidence @ (logits[selected] * weight)
        orders[arm] = np.argsort(-value, kind='stable')
    return orders, len(counts_by_bit), len(counts)


def blind():
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Unexpected RDKit version')
    RDLogger.DisableLog('rdApp.*')
    report, final, sources = baseline(mounted('baseline.zip', BASE))
    original = original_identities(final, sources)
    raw = mounted('fpnet_a_scores.parquet', MODEL)
    model = json.loads((raw.parent / 'fpnet_a_score_receipt.json').read_bytes())
    cache = raw.parent / 'fpnet_a_query_logits.npz'
    descriptor = json.loads(cache.with_suffix('.json').read_bytes())
    bit_file = mounted('fp_bits.npy', ASSET, 'casmi26-v2-pool')
    if (digest(raw) != RAW_SHA or digest(cache) != descriptor['logits_sha256']
            or descriptor['inputs'] != model['inputs'] or digest(bit_file) != model['inputs']['bits_sha256']
            or model['inputs']['query_sha256'] != report['queries_sha256']):
        raise ValueError('Native model input or frozen blind score changed')
    with np.load(cache, allow_pickle=False) as z:
        logits = dict(zip(z['molecule_id'], z['logits'], strict=True))
    candidates = read_scores(raw, model, original)
    if set(logits) != set(candidates) or len(logits) != 60:
        raise ValueError('NP60 inputs do not match')
    ref = mounted('unseen_relist_receipt.json', CONTROL)
    sealed = json.loads(ref.read_bytes())
    old = ref.parent / 'unseen_shortlists.parquet'
    if digest(ref) != CONTROL_SHA or digest(old) != sealed['shortlist_sha256']:
        raise ValueError('Frozen shortlist control changed')
    prior_rows = pd.read_parquet(old).query("arm == 'unseen'").sort_values('rank')
    prior = prior_rows.groupby('molecule_id')['smiles'].agg(list).to_dict()
    sys.path.insert(0, str(mounted('fpnet.py', ASSET, 'casmi26-v3-models').parents[1]))
    from casmi import chem
    index = np.load(bit_file, allow_pickle=False)
    predictions, counts = [], []
    for mid, pool in sorted(candidates.items()):
        keys = sorted(pool, key=lambda key: pool[key][0])
        rows = [pool[key][1] for key in keys]
        smiles = [r['smiles'] for r in rows]
        native_unseen = [s for key, s in zip(keys, smiles) if key not in original[mid]]
        if native_unseen[:24] != prior.get(mid, []):
            raise ValueError(f'Original equal-budget unseen shortlist differs at {mid}')
        if not rows:
            counts.append(dict(molecule_id=mid, candidates=0))
            continue
        vec = logits[mid]
        bits = np.stack([chem.raw_fingerprint(s)[index] for s in smiles])
        native = np.array([r['fpnet_a_fz'] for r in rows])
        if not np.isin(bits, [0, 1]).all() or not np.allclose(bits.astype(np.float32) @ vec, native, rtol=1e-5, atol=1e-4):
            raise ValueError(f'Native fingerprint score mismatch at {mid}')
        buckets = defaultdict(list)
        for i, s in enumerate(smiles):
            buckets[CalcMolFormula(Chem.MolFromSmiles(s))].append(i)
        order = {arm: np.arange(len(rows)) for arm in ARMS}
        bit_count = partition_count = 0
        for formula, positions in buckets.items():
            positions = np.array(positions)
            within, active, groups = partitions(bits[positions], vec, mid, formula)
            bit_count += active
            partition_count += groups
            for arm in ARMS:
                order[arm][positions] = positions[within[arm]]
        for arm, perm in order.items():
            unseen_rank = 0
            for rank, i in enumerate(perm, 1):
                seen = keys[i] in original[mid]
                unseen_rank += int(not seen)
                if rank <= 25 or (not seen and unseen_rank <= 24):
                    predictions.append(dict(molecule_id=mid, arm=arm, key=keys[i][0],
                                            heavy=json.dumps(keys[i][1], separators=(',', ':')),
                                            rank=rank, unseen_rank=0 if seen else unseen_rank))
        counts.append(dict(molecule_id=mid, candidates=len(rows), formulas=len(buckets),
                           variable_bits=bit_count, distinct_partitions=partition_count))
    output = Path('/kaggle/working')
    path = output / 'partition_ranks.parquet'
    pd.DataFrame(predictions).to_parquet(path, index=False)
    receipt = dict(arms=ARMS, queries=sorted(original), cases=counts, query_sha256=report['queries_sha256'],
                   native_control_sha256=digest(old), logits_sha256=digest(cache), output_sha256=digest(path))
    (output / 'partition_blind.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    blind()
