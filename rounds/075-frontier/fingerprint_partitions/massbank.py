"""Replicate the frozen fingerprint weighting on 110 external MassBank structures."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from partition_rule import ARMS, partitions
from native_score import MODEL_A_SHA256, V3_HASHES, digest, native_helper, query_cache

BASE = 'enveda-075b-massbank-pipeline'
BLIND = 'enveda-075-fp-partitions-mb110'
LABELS = 'enveda-075b-external-massbank-202611'
QUERY_SHA = '74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5'
LABEL_SHA = '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
PINS = {
    'submission.csv': 'a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1',
    'frozen_candidate_evidence.parquet': '0dcc671e581b5632d971c4422d8a748533dc688eab2d53ef5a41b923589d29f8',
    'source_candidates.parquet': '805a7072a85aa53a0901387bd6b4799b98dc919e83577032749f4db19dfc09ac',
    'pc_lists.json': '58092dc1f9db483f2681a7f90efb81d8f18fb6254c7982d90ca042d80c6d8f6c',
}
OUT = Path('/kaggle/working')


def file(slug, name, expected=None):
    path, = [p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    if expected and digest(path) != expected:
        raise ValueError(f'Input changed: {slug}/{name}')
    return path


def key(text):
    import generate
    value = generate.normalize(text)
    return '|'.join(value) if value else None


def swap(order, ranks, arm):
    # Exchange only a previously supported ordering that the adjusted evidence reverses.
    result = list(order)
    for i, a in enumerate(order[:4]):
        if a not in ranks:
            continue
        for j in range(i + 1, min(len(order), 5)):
            b = order[j]
            if b not in ranks:
                continue
            left, right = ranks[a], ranks[b]
            if left['formula'] == right['formula'] and left['native'] < right['native'] and left[arm] > right[arm]:
                result[i], result[j] = result[j], result[i]
                return result
    return result


def rank_query(item):
    import scan_main_window
    from casmi import chem

    mid, target = item
    candidates, scope = scan_main_window.scan(item)
    entries = []
    for row in candidates:
        raw = chem.raw_fingerprint(row['smiles'])
        if raw is not None:
            bits = raw[BIT_INDEX]
            value = float(bits.astype(np.float32) @ LOGITS[mid])
            if np.isfinite(value):
                entries.append((value, row['smiles'], bits, row['formula'], row['score_key'] + '|' + row['heavy_atoms']))
    entries.sort(key=lambda r: (-r[0], r[1]))
    ranks = {r[4]: {'formula': r[3]} for r in entries}
    if len(ranks) != len(entries):
        raise ValueError('Duplicate metric identity in full main roster')
    formulas = defaultdict(list)
    for i, row in enumerate(entries):
        formulas[row[3]].append(i)
    ordered = {arm: np.arange(len(entries)) for arm in ARMS}
    for formula, indices in formulas.items():
        indices = np.asarray(indices)
        bits = np.stack([entries[i][2] for i in indices])
        within, _, _ = partitions(bits, LOGITS[mid], mid, formula)
        for arm in ARMS:
            ordered[arm][indices] = indices[within[arm]]
    original = FINAL[mid]
    result = dict(n=len(entries), original=original, known=sorted(KNOWN[mid]), window_rows=scope['window_rows'],
                  library_max=LIBRARY[mid], branch={}, outside={}, combined={})
    for arm in ARMS:
        listing = [entries[i][4] for i in ordered[arm]]
        for pos, ident in enumerate(listing, 1):
            ranks[ident][arm] = pos
        result['branch'][arm] = listing[:25]
        result['outside'][arm] = [ident for ident in listing if ident not in KNOWN[mid]][:4]
    for arm in ARMS:
        result['combined'][arm] = swap(original, ranks, arm) if LIBRARY[mid] < .90 else original
    return mid, result


def predict(scratch):
    import generate
    rdkit = rdBase.rdkitVersion
    queries = scratch / 'queries.parquet'
    if rdkit != '2026.03.3' or digest(queries) != QUERY_SHA:
        raise ValueError('Unexpected query or chemistry environment')
    paths = {name: file(BASE, name, pin) for name, pin in PINS.items()}
    model = file('casmi26-v3-models', 'fpnet_0.pt', MODEL_A_SHA256)
    source = model.parent / 'code'
    if {name: digest(source/'casmi'/name) for name in V3_HASHES} != V3_HASHES:
        raise ValueError('Native model source changed')
    sys.path.insert(0, str(source))
    from casmi import chem
    global BIT_INDEX, LOGITS, FINAL, KNOWN, LIBRARY
    idx_path = file('casmi26-v2-pool', 'fp_bits.npy')
    BIT_INDEX = np.load(idx_path, allow_pickle=False)
    generate.initialize(generate.load_pool(file('casmi26-v2-pool', 'pool_meta.parquet')), None, (), {})
    masses = dict(generate.query_masses(queries, chem))
    snapshots = json.loads(paths['pc_lists.json'].read_bytes())
    if set(masses) != set(snapshots) or len(masses) != 110 or not all(masses.values()):
        raise ValueError('Incomplete frozen mass centers')
    for mid, row in snapshots.items():
        if row.get('target') is not None and abs(masses[mid]-row['target']) > 1e-8:
            raise ValueError(f'Archived neutral mass differs at {mid}')
    core, core_sha = native_helper(scratch/'probe_core2.py')
    args = SimpleNamespace(queries=queries, logits=None, model_a=model, outdir=OUT, workers=2)
    provenance = dict(n_bits=len(BIT_INDEX), query_sha256=QUERY_SHA, native_helper_sha256=core_sha,
                      bits_sha256=digest(idx_path), model_sha256=MODEL_A_SHA256)
    LOGITS = query_cache(args, {m: {'target': mass} for m,mass in masses.items()}, chem, core, provenance)
    with paths['submission.csv'].open(newline='') as f:
        FINAL = {r['molecule_id']: [key(s) for s in r['smiles'].split(';')] for r in csv.DictReader(f)}
    KNOWN = {mid: set(order) | {key(s) for s in snapshots[mid]['pc']} for mid,order in FINAL.items()}
    for r in pq.read_table(paths['source_candidates.parquet'], columns=['molecule_id','smiles']).to_pylist():
        KNOWN[r['molecule_id']].add(key(r['smiles']))
    LIBRARY = {}
    for r in pq.read_table(paths['frozen_candidate_evidence.parquet'], columns=['molecule_id','library_max']).to_pylist():
        mid, value = r['molecule_id'], r['library_max']
        if LIBRARY.setdefault(mid,value) != value or not np.isfinite(value):
            raise ValueError('Inconsistent library confidence within a query')
    if (set(masses) != FINAL.keys() or FINAL.keys() != LIBRARY.keys()
            or any(len(v)!=25 or None in KNOWN[m] for m,v in FINAL.items())):
        raise ValueError('Unexpected masked baseline')
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('fork')) as pool:
        result = dict(pool.map(rank_query, sorted(masses.items())))
    path = OUT/'massbank_partitions.json'
    path.write_text(json.dumps(result, separators=(',',':'), allow_nan=False)+'\n')
    seal = dict(output_sha256=digest(path), inputs=provenance, queries=len(result), original_pins=PINS,
                requests='One original FPNet-A representation per molecule; historical final candidates and physical scores fixed.')
    (OUT/'massbank_partition_seal.json').write_text(json.dumps(seal,indent=2)+'\n')


def evaluate(blind_source=BLIND, arms=ARMS, primary=None):
    import generate
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from partition_grade import bootstrap, rr

    generate.TAUTOMER = rdMolStandardize.TautomerEnumerator()
    seal = json.loads(file(blind_source,'massbank_partition_seal.json').read_bytes())
    cases = json.loads(file(blind_source,'massbank_partitions.json',seal['output_sha256']).read_bytes())
    labels = pq.read_table(file(LABELS,'labels.parquet',LABEL_SHA),columns=['molecule_id','candidate_id','truth_smiles']).to_pylist()
    if len(labels)!=110 or {r['molecule_id'] for r in labels} != cases.keys() or seal['inputs']['query_sha256'] != QUERY_SHA:
        raise ValueError('Mismatched sealed population')
    rows=[]
    for label in labels:
        text = label['truth_smiles']
        truth = key(text)
        if not truth or truth.split('|')[0] != label['candidate_id']:
            raise ValueError('Unexpected target identity')
        scaffold = MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(text))
        fam = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else 'acyclic'
        mid=label['molecule_id']; case=cases[mid]
        row=dict(molecule_id=mid,scaffold=fam,known=truth in case['known'],original_candidates=case['n'])
        if 'candidate_ids' in case:
            row['in_full_pool']=truth in case['candidate_ids']
        for arm in arms:
            for kind in ('branch','outside','combined'):
                values=case[kind][arm]
                row[kind+'_'+arm]=values.index(truth)+1 if truth in values else 0
            changed=case['combined'][arm]
            if changed[5:]!=case['original'][5:] or sorted(changed[:5])!=sorted(case['original'][:5]):
                raise ValueError('Combined arm changed frozen roster')
            row['swapped_'+arm]=changed!=case['original']
        rows.append(row)
    if abs(np.mean([rr(r['combined_native']) for r in rows])-.3368516738288762)>1e-12:
        raise ValueError('Historical control score changed')
    summaries={}
    for kind in ('branch','outside','combined'):
        report={}
        for arm in arms:
            col=kind+'_'+arm; native=kind+'_native'
            vals=np.array([r[col] for r in rows]); original=np.array([r[native] for r in rows])
            changes=np.array([[rr(x)-rr(y),int(x==1)-int(y==1)] for x,y in zip(vals,original)])
            interval=bootstrap(rows,changes)
            report[arm]=dict(mrr=float(np.mean([rr(i) for i in vals])),delta_vs_native=float(np.mean(changes[:,0])),
                             scaffold_ci95=interval['delta_mrr25'], top1=int(sum(vals==1)),
                             top5=int(sum((vals>0)&(vals<=5))),hits=int(sum(vals>0)),
                             gained_first=int(sum((vals==1)&(original!=1))),lost_first=int(sum((vals!=1)&(original==1))),
                             combined_swaps=sum(r['swapped_'+arm] for r in rows))
            if 'released_c34' in arms:
                baseline=np.array([r[kind+'_released_c34'] for r in rows])
                differences=np.array([[rr(x)-rr(y),float(x==1)-float(y==1)] for x,y in zip(vals,baseline)])
                report[arm]['delta_vs_released_c34']=float(np.mean(differences[:,0]))
                report[arm]['ci95_vs_released_c34']=bootstrap(rows,differences)['delta_mrr25']
        summaries[kind]=report
    p=OUT/'massbank_partition_rows.csv'
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(queries=110,scaffolds=len({r['scaffold'] for r in rows}),panels=summaries,
                status='SCORED',blind_sha256=seal['output_sha256'],per_query_sha256=digest(p),
                primary=primary or 'Raw branch MRR@25; paired historical final top5 swap; four genuinely new nominations per query.')
    if 'in_full_pool' in rows[0]:
        result['full_pool_true_identities']=sum(r['in_full_pool'] for r in rows)
    (OUT/'massbank_partition_result.json').write_text(json.dumps(result,indent=2)+'\n')


def run(stage, scratch):
    RDLogger.DisableLog('rdApp.*')
    if stage=='blind':
        predict(scratch)
    else:
        evaluate()
