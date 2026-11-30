"""Use cached FPNet A evidence on the exact frozen C34 top 100 for each MB110 query."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.MolStandardize import rdMolStandardize

import generate
import massbank
from native_score import digest
from partition_rule import ARMS,partitions

BLIND='enveda-075-pc-partitions-mb110'
DEPTH='enveda-075b-massbank-pubchem-depth'
ALL_ARMS=('released_c34',*ARMS)
CONTROL_HASH='342971d3abdb3b7b9fc54e944d992d9218b13ca066ce2f1dccbae5b1e7543376'
DEPTH_HASH='ca1042629166b8935e1f08f726586246c763ee31f64de02865c41a19d5363f24'
ENDPOINT='PubChem C34 previously committed top 100, frozen formula slots. Primary comparison half vs native A, and both against published C34 first 25. Historical final top-five only allows one within-formula reversal. Four extra nominations are outside all original sources.'


def per_query(mid):
    from casmi import chem
    pool=DEPTH_ROWS[mid]['pc']
    original=PRIOR[mid]['original']
    known=set(PRIOR[mid]['known'])
    if len(pool)!=100:
        raise ValueError('Original PubChem candidate count changed')
    entries={}
    for s in pool:
        ident=massbank.key(s)
        if ident is not None and ident not in entries:
            raw=chem.raw_fingerprint(s)
            if raw is None:
                raise ValueError('No fingerprint for a retained C34 finalist')
            bits=raw[BIT_INDEX]
            entries[ident]=(s,CalcMolFormula(Chem.MolFromSmiles(s)),bits,float(bits.astype(np.float32)@LOGITS[mid]))
    if not entries:
        raise ValueError('Empty scored PubChem roster')
    ids=list(entries)
    formulas=defaultdict(list)
    for i,ident in enumerate(ids):
        formulas[entries[ident][1]].append(i)
    out={arm:list(ids) for arm in ALL_ARMS}
    ranks={key:{'formula':entry[1]} for key,entry in entries.items()}
    for formula,positions in formulas.items():
        native=sorted(positions,key=lambda i:(-entries[ids[i]][3],entries[ids[i]][0]))
        bits=np.stack([entries[ids[i]][2] for i in native])
        permutations,_,_=partitions(bits,LOGITS[mid],mid,formula)
        for arm in ARMS:
            for index,k in zip(positions,permutations[arm],strict=True):
                out[arm][index]=ids[native[k]]
    for arm in ALL_ARMS:
        for i,ident in enumerate(out[arm],1):
            ranks[ident][arm]=i
    res=dict(n=len(ids),candidate_ids=ids,original=original,known=sorted(known),library_max=PRIOR[mid]['library_max'],branch={},outside={},combined={})
    for arm,order in out.items():
        res['branch'][arm]=order[:25]
        res['outside'][arm]=[v for v in order if v not in known][:4]
        res['combined'][arm]=(massbank.swap(original,ranks,arm) if arm not in ('native','released_c34') and res['library_max']<.90 else original)
    return mid,res


def run(stage,scratch):
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Unexpected RDKit version')
    if stage=='score':
        massbank.evaluate(BLIND,ALL_ARMS,ENDPOINT)
        return
    global PRIOR, DEPTH_ROWS, BIT_INDEX, LOGITS
    generate.TAUTOMER=rdMolStandardize.TautomerEnumerator()
    data=massbank.file(massbank.BLIND,'massbank_partitions.json',CONTROL_HASH)
    parent=json.loads(massbank.file(massbank.BLIND,'massbank_partition_seal.json').read_bytes())
    prior_hashes=parent['inputs']
    if parent['output_sha256']!=CONTROL_HASH or prior_hashes['query_sha256']!=massbank.QUERY_SHA:
        raise ValueError('Inconsistent model input')
    PRIOR=json.loads(data.read_bytes())
    DEPTH_ROWS=json.loads(massbank.file(DEPTH,'pc_depth.json',DEPTH_HASH).read_bytes())
    cache=massbank.file(massbank.BLIND,'fpnet_a_query_logits.npz')
    descriptor=json.loads(cache.with_suffix('.json').read_bytes())
    if digest(cache)!=descriptor['logits_sha256'] or descriptor['inputs']!=prior_hashes:
        raise ValueError('Cached FPNet A logits were computed on a different sample or model')
    with np.load(cache,allow_pickle=False) as f:
        LOGITS=dict(zip(f['molecule_id'],f['logits'],strict=True))
    sys.path.insert(0,str(massbank.file('casmi26-v3-models','fpnet.py').parent.parent))
    BIT_INDEX=np.load(massbank.file('casmi26-v2-pool','fp_bits.npy',prior_hashes['bits_sha256']),allow_pickle=False)
    if len(PRIOR)!=110 or PRIOR.keys()!=DEPTH_ROWS.keys() or PRIOR.keys()!=LOGITS.keys():
        raise ValueError('Mismatched independent cohort')
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('fork')) as workers:
        result=dict(workers.map(per_query,sorted(PRIOR)))
    p=massbank.OUT/'massbank_partitions.json'
    p.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    seal=dict(output_sha256=digest(p),inputs=prior_hashes,scope=ENDPOINT,parent_sha256=CONTROL_HASH,depth_sha256=DEPTH_HASH,
              queries=len(result),cached_model_outputs=descriptor['logits_sha256'],additional_model_calls=0)
    (massbank.OUT/'massbank_partition_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
