"""Independent post-seal scoring. The builder prepends the same metric and pinned baseline readers."""
import base64
from io import BytesIO
import zlib
import pyarrow.parquet as pq

SOURCE='enveda-075-isomer-site-edit'
LABELS='enveda-075b-external-massbank-202611'
MB_LABEL_SHA='47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
CUTOFFS=(4,16,64)


@lru_cache(maxsize=30000)
def formula(s):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s))


def score(panels, labels, output):
    stats={}
    cases={}
    for name,rosters in panels.items():
        supplied=output[name]
        if len(labels[name])!=len(rosters) or set(labels[name])!=set(rosters) or set(supplied)!=set(rosters):
            raise ValueError('Question IDs disagree')
        report=Counter()
        cases[name]={}
        for mid,ranks in sorted(rosters.items()):
            row=supplied[mid]
            keys=[metric(s) for s in ranks]
            truth=metric(labels[name][mid]['truth_smiles'])
            if truth.split('|')[0]!=labels[name][mid]['verified_key']:
                raise ValueError('Published label disagrees with contest normalization')
            proposals=row['novel']
            new=[r['key'] for r in proposals]
            if (keys!=row['seed_keys'] or len(new)>CAP or len(new)!=len(set(new)) or set(keys)&set(new)
                    or row['attempts']>len(set(keys))*PER_SEED_ATTEMPTS):
                raise ValueError('Candidate membership or local operation budget drifted')
            for p in proposals:
                if metric(p['smiles'])!=p['key'] or not p['supporting_seed_ranks']:
                    raise ValueError('Invalid normalized proposed identity')
                if any(not 1<=r<=len(ranks) or formula(ranks[r-1])!=formula(p['smiles'])
                       for r in p['supporting_seed_ranks']):
                    raise ValueError('Proposed formula differs from one of its parents')
            seedrank=next((i for i,k in enumerate(keys,1) if k==truth),0)
            newrank=next((i for i,k in enumerate(new,1) if k==truth),0)
            same_formula=any(formula(s)==formula(labels[name][mid]['truth_smiles']) for s in ranks)
            report['original_top25_hits']+=int(bool(seedrank))
            report['original_top25_misses']+=int(not seedrank)
            report['misses_with_matching_formula_seed']+=int(not seedrank and same_formula)
            report['new_proposals']+=len(new)
            for k in CUTOFFS:
                report[f'new_hits_with_first_{k}']+=int(not seedrank and 0<newrank<=k)
            cases[name][mid]=dict(original_rank=seedrank,new_candidate_rank=newrank,
                                  same_formula_seed=same_formula,new_slots=len(new),
                                  supporting_seed_ranks=proposals[newrank-1]['supporting_seed_ranks'] if newrank else [])
        if report['original_top25_hits']!={'NP60':48,'MB110':58}[name]:
            raise ValueError('Independent replay did not recover the original fixed top25 count')
        stats[name]=dict(report)
    return stats,cases


def main():
    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Unexpected scoring RDKit')
    RDLogger.DisableLog('rdApp.*')
    receipt_path,=(p for p in ROOT.rglob('positional_edit_receipt.json') if SOURCE in p.parts)
    receipt=json.loads(receipt_path.read_text())
    if receipt['status']!='blind_sealed' or receipt['candidate_cap']!=CAP:
        raise ValueError('Genotyping stage did not seal expected rankings')
    outputs=json.loads(pinned(SOURCE,'positional_edit_shortlist.json',receipt['shortlist_sha256']).read_text())
    if set(outputs)!={'NP60','MB110'}: raise ValueError('Sealed cohort set changed')
    raw=zlib.decompress(base64.b64decode(NP_LABEL_BYTES))
    if sha256(raw).hexdigest()!=NP_LABEL_SHA: raise ValueError('Private NP60 labels mismatch')
    n=pq.read_table(BytesIO(raw),columns=['molecule_id','truth_key','truth_smiles']).to_pylist()
    b=pq.read_table(pinned(LABELS,'labels.parquet',MB_LABEL_SHA),
                    columns=['molecule_id','candidate_id','truth_smiles']).to_pylist()
    labels={'NP60':{r['molecule_id']:dict(truth_smiles=r['truth_smiles'],verified_key=r['truth_key']) for r in n},
            'MB110':{r['molecule_id']:dict(truth_smiles=r['truth_smiles'],verified_key=r['candidate_id']) for r in b}}
    stats,cases=score(fixed_lists(),labels,outputs)
    final=dict(status='scored_reachability',metrics=stats,per_query=cases,blind=receipt,
               semantics='Independent structural reachability. No scores from spectra and no leaderboard inference.',
               label_sha256={'NP60':NP_LABEL_SHA,'MB110':MB_LABEL_SHA})
    (WORK/'positional_edit_result.json').write_text(json.dumps(final,indent=2)+'\n')
    print(json.dumps(stats),flush=True)


if __name__=='__main__':
    main()
