"""Independently score the sealed NP60 formula-partition shortlist at fixed retrieval budgets."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import file_digest, sha256
from io import StringIO
import json
from math import fsum
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize


ARMS = ('native', 'half', 'mean', 'shuffled_half')
BASE_SHA = '05509b32cfb9bcbe8ab563244f91c97e89f878eba3cc40263e3f48fd4a1f372d'
LABEL_SHA = 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
QUERY_SHA = '2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4'
NATIVE_SHA = 'eb91e2be682d8a472dc6335eb13cc65b55e8e07975cf28b540fc59f38828e584'
SOURCE_NAMES = ('main', 'engine2', 'pubchem', 'prefusion', 'fused_overflow')
CUTS = (1, 4, 5, 24, 25)
BOOTSTRAP_DRAWS = 4000


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_control(path, identity):
    if digest(path) != BASE_SHA:
        raise ValueError('Different NP60 baseline archive')
    with ZipFile(path) as archive:
        proof = json.loads(archive.read('pilot_arm_receipt.json'))
        if proof['arm'] != 'baseline' or proof['queries_sha256'] != QUERY_SHA or proof['molecules'] != 60:
            raise ValueError('Invalid NP60 baseline seal')
        def member(name):
            contents = archive.read(name)
            if sha256(contents).hexdigest() != proof['hashes'][name]:
                raise ValueError('Baseline artifact changed: '+name)
            return contents
        final_rows = list(csv.DictReader(StringIO(member('submission.csv').decode())))
        sources = json.loads(member('four_source_lists.json'))
    control = {}
    for row in final_rows:
        mid = row['molecule_id']
        ranking = [identity(s) for s in row['smiles'].split(';') if s]
        if mid in control or not 1 <= len(ranking) <= 25:
            raise ValueError('Invalid roster shape in baseline')
        channels = {src: {identity(s) for s in sources[mid][src]} - {None} for src in SOURCE_NAMES}
        known = (set(ranking) - {None}).union(*channels.values())
        control[mid] = ranking, known, channels
    if len(control) != 60 or control.keys() != sources.keys():
        raise ValueError('Different control query populations')
    return control


def normalize_heavy(raw):
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError('Expected element-count pairs')
    values = []
    for element, count in parsed:
        if not isinstance(element, str) or not re.fullmatch('[A-Z][a-z]?', element) or element == 'H' or type(count) is not int or count < 1:
            raise ValueError('Invalid heavy-atom signature')
        values.append((element,count))
    if sorted(values) != values or len({name for name,_ in values}) != len(values):
        raise ValueError('Unordered or repeated heavy-atom signature')
    return tuple(values)


def validate_predictions(predictions, proof, control):
    groups = defaultdict(list)
    populations = {row['molecule_id']: row['candidates'] for row in proof['cases']}
    if len(proof['cases']) != 60 or populations.keys() != control.keys() or proof['queries'] != sorted(control):
        raise ValueError('Blind output does not cover every original query')
    for row in pq.read_table(predictions).to_pylist():
        mid, arm = row['molecule_id'], row['arm']
        if mid not in control or arm not in ARMS or not re.fullmatch('[A-Z]{14}', row['key']):
            raise ValueError('Unexpected query, arm, or InChIKey14')
        key = (row['key'], normalize_heavy(row['heavy']))
        rank, outsider = row['rank'], row['unseen_rank']
        if (type(rank) is not int or type(outsider) is not int or rank < 1 or rank > populations[mid]
                or outsider < 0 or outsider > rank or (outsider == 0) != (key in control[mid][1])
                or (rank > 25 and not 1 <= outsider <= 24)):
            raise ValueError(f'Invalid candidate rank or source membership: {mid}/{arm}')
        groups[mid,arm].append((key,rank,outsider))
    for mid, count in populations.items():
        sizes = set()
        for arm in ARMS:
            rows = groups[mid,arm]
            if (len({k for k,_,_ in rows}) != len(rows) or len({r for _,r,_ in rows}) != len(rows)
                    or {r for _,r,_ in rows if r<=25} != set(range(1,min(count,25)+1))):
                raise ValueError(f'Duplicate candidate or broken top-25 ranking: {mid}/{arm}')
            outside = [u for _,_,u in sorted(rows,key=lambda t:t[1]) if u>0]
            if outside != list(range(1,len(outside)+1)):
                raise ValueError(f'Non-contiguous outside nominations: {mid}/{arm}')
            sizes.add((min(4,len(outside)),min(24,len(outside))))
        if len(sizes)!=1:
            raise ValueError(f'Unbalanced outside nomination budgets: {mid}')
    return groups, populations


def make_rows(groups, populations, truth, control, identity):
    rows = []
    for label in sorted(truth,key=lambda v:v['molecule_id']):
        mid = label['molecule_id']
        key = identity(label['truth_smiles'])
        final, known, channels = control[mid]
        if key is None or key[0] != label['truth_key']:
            raise ValueError(f'Frozen truth differs from the normalized molecule: {mid}')
        row = dict(molecule_id=mid, source=label['source'], scaffold=label['scaffold'], candidate_count=populations[mid],
                   original_final_rank=next((i for i,k in enumerate(final,1) if k==key),0),
                   truth_in_original_union=key in known,
                   original_channels=','.join(src for src,keys in channels.items() if key in keys))
        for arm in ARMS:
            candidates = groups[mid,arm]
            pos = next(((r,u) for k,r,u in candidates if k==key), (0,0))
            row[arm+'_rank25'] = pos[0] if pos[0]<=25 else 0
            row[arm+'_outside24'] = pos[1] if pos[1]<=24 else 0
            row[arm+'_outside4_hit'] = 0 < pos[1] <= 4
        rows.append(row)
    return rows


def rr(rank):
    return 1 / rank if rank else 0.


def bootstrap(rows, deltas):
    names = sorted({r['scaffold'] for r in rows})
    if not names:
        return None
    groups = [np.array([i for i,r in enumerate(rows) if r['scaffold']==name]) for name in names]
    sizes = np.array([len(ids) for ids in groups])
    totals = np.stack([deltas[ids].sum(axis=0) for ids in groups])
    samples = np.random.default_rng(20261128).integers(0,len(groups),size=(BOOTSTRAP_DRAWS,len(groups)))
    estimates = totals[samples].sum(axis=1) / sizes[samples].sum(axis=1)[:,None]
    limits = np.quantile(estimates,[0.025,0.975],axis=0)
    return {key:limits[:,i].tolist() for i,key in enumerate(('delta_mrr25', 'delta_outside4_hit_fraction'))}


def group_summary(rows):
    n=len(rows)
    result=dict(queries=n,scaffolds=len({r['scaffold'] for r in rows}),zero_candidate_queries=sum(r['candidate_count']==0 for r in rows),
                original_final25_hits=sum(r['original_final_rank']>0 for r in rows),arms={},comparisons={})
    for arm in ARMS:
        full=[r[arm+'_rank25'] for r in rows]
        unseen=[r[arm+'_outside24'] for r in rows]
        hits=lambda ranks,cap: sum(0 < k <= cap for k in ranks)
        result['arms'][arm]=dict(
            full_candidates={**{'top'+str(k):hits(full,k) for k in CUTS},'mrr25':fsum(map(rr,full))/n if n else None},
            outsiders={**{'top'+str(k):hits(unseen,k) for k in (1,4,5,24)},'mrr24':fsum(map(rr,unseen))/n if n else None,
                       'four_slot_true_ids':[r['molecule_id'] for r in rows if r[arm+'_outside4_hit']]})
    for arm,reference in (('half','native'),('mean','native'),('shuffled_half','native'),('half','shuffled_half')):
        new=[r for r in rows if r[arm+'_outside4_hit'] and not r[reference+'_outside4_hit']]
        lost=[r for r in rows if r[reference+'_outside4_hit'] and not r[arm+'_outside4_hit']]
        changes=np.asarray([[rr(r[arm+'_rank25'])-rr(r[reference+'_rank25']),
                             int(r[arm+'_outside4_hit'])-int(r[reference+'_outside4_hit'])] for r in rows],dtype=float)
        result['comparisons'][f'{arm}_vs_{reference}']=dict(
            delta_mrr25=float(changes[:,0].mean()) if n else None, outside4_net_hits=len(new)-len(lost),
            outside4_gained_ids=[r['molecule_id'] for r in new],outside4_lost_ids=[r['molecule_id'] for r in lost],
            full_improved=[r['molecule_id'] for r in rows if rr(r[arm+'_rank25'])>rr(r[reference+'_rank25'])],
            full_worsened=[r['molecule_id'] for r in rows if rr(r[arm+'_rank25'])<rr(r[reference+'_rank25'])],
            full_cutoff_net={str(k):sum(int(0<r[arm+'_rank25']<=k)-int(0<r[reference+'_rank25']<=k) for r in rows) for k in CUTS},
            scaffold_bootstrap_95=bootstrap(rows,changes) if n else None)
    return result


def score(blind_dir, labels, baseline_zip, out, seal_sha=None):
    blind_dir,labels,baseline_zip,out=map(Path,(blind_dir, labels, baseline_zip, out))
    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Expected competition RDKit 2026.03.3')
    RDLogger.DisableLog('rdApp.*')
    expected=rdMolStandardize.TautomerEnumerator()
    @lru_cache(maxsize=30000)
    def identity(smiles):
        try:
            m=Chem.MolFromSmiles(smiles)
            if m is None: return None
            atoms=tuple(sorted(Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetSymbol()!='H').items()))
            Chem.RemoveStereochemistry(m)
            k=Chem.MolToInchiKey(expected.Canonicalize(m))[:14]
            return (k,atoms) if len(k)==14 else None
        except (RuntimeError,ValueError,TypeError):
            return None
    seal_path=blind_dir/'partition_blind.json'
    actual=digest(seal_path)
    if seal_sha is not None and actual!=seal_sha:
        raise ValueError('Blind receipt SHA differs from the submitted run')
    seal=json.loads(seal_path.read_bytes())
    path=blind_dir/'partition_ranks.parquet'
    if (list(ARMS)!=seal['arms'] or seal['query_sha256']!=QUERY_SHA or seal['native_control_sha256']!=NATIVE_SHA
            or not re.fullmatch('[0-9a-f]{64}',seal['logits_sha256']) or digest(path)!=seal['output_sha256']):
        raise ValueError('Blind predictions do not match the source manifest')
    control=read_control(baseline_zip,identity)
    groups,populations=validate_predictions(path,seal,control)
    # Ground-truth rows are opened only after verifying the blind predictions and baseline.
    if digest(labels)!=LABEL_SHA:
        raise ValueError('NP60 label SHA differs from the independently archived panel')
    truth=pq.read_table(labels,columns=['molecule_id','truth_key','truth_smiles','source','scaffold']).to_pylist()
    if len(truth)!=60 or {r['molecule_id'] for r in truth}!=control.keys() or any(not r['source'] or not r['scaffold'] for r in truth):
        raise ValueError('Missing NP60 truths, source or scaffold')
    rows=make_rows(groups,populations,truth,control,identity)
    seen=[r for r in rows if r['truth_in_original_union']]
    if len(seen)!=50 or sum(r['original_final_rank']>0 for r in rows)!=48 or len({r['scaffold'] for r in rows})!=48:
        raise ValueError('Original source/roster coverage or frozen scaffold population changed')
    cohorts={'all':rows,'truth_in_original_union':seen,'all_source_misses':[r for r in rows if not r['truth_in_original_union']],
             'original_final25_misses':[r for r in rows if not r['original_final_rank']]}
    cohorts.update({'source/'+source:[r for r in rows if r['source']==source] for source in sorted({r['source'] for r in rows})})
    out.mkdir(parents=True,exist_ok=True)
    per=out/'per_query.csv'
    with per.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=dict(status='scored',queries=60,blind_seal_sha256=actual,predictions_sha256=seal['output_sha256'],
                 labels_sha256=LABEL_SHA,baseline_sha256=BASE_SHA,per_query_sha256=digest(per),
                 primary='half vs native',negative_control='half vs shuffled_half',bootstrap=dict(draws=BOOTSTRAP_DRAWS,
                 unit='whole observed scaffold with replacement',seed=20261128,interval='paired percentile 95%'),
                 interpretation='All arms rank the same finite candidates. Four-slot outside nominations measure whether a true identity is available to a downstream merger; no final competition-list insertion or score is simulated.',
                 cohorts={name:group_summary(subset) for name,subset in cohorts.items()})
    (out/'partition_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('NP60 independent partition score',summary['cohorts']['all']['comparisons']['half_vs_native'],flush=True)
    return summary
