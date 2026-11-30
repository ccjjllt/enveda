"""Reconstruct a completed Koushik run, compare its existing stages, and seal one fixed combined rule."""
from collections import Counter,defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from native import formula,permutation,native_evidence,load_native_lane
from allocations import expanded_consensus, consensus_allocation, last_five_new
from c39_request_cache import identity_function

FILES={
    'c45':'baseline_submission.csv','c48':'submission_reference.csv','c49':'submission_e004_control.csv',
    'c52':'submission_e006_control.csv','c53':'submission_baseline0465.csv',
    'outer_v2':'submission_control_V2.csv','outer_custom':'variants/submission_CUSTOM.csv',
    'pre_mass':'submission_before_mass_lead.csv','pre_rr8':'submission_before_rr8.csv',
    'pre_n1c':'submission_pre_n035net.csv','pre_apex':'submission_pre_apex_extlib.csv',
    'pre_aprior':'submission_pre_aprior.csv','pre_uniq':'submission_pre_uniq.csv',
    'pre_npx':'submission_pre_npx.csv','pre_e180x':'submission_pre_e180x.csv',
    'pre_vt':'submission_before_vt.csv','stock':'koushik_stock.csv','native':'submission.csv'}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rankings(path):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    output={r['molecule_id']:[s.strip() for s in r['smiles'].split(';') if s.strip()] for r in rows}
    if len(output)!=len(rows):raise ValueError('Duplicate IDs: '+path.name)
    return output


def archive(out,cohort,owner_slug,seal_sha):
    identify=identity_function()
    seal_name='e180_confirm_seal.json' if cohort=='e18057' else cohort+'_koushik_seal.json'
    p,=(p for p in Path('/kaggle/input').rglob(seal_name) if owner_slug in p.parts)
    if digest(p)!=seal_sha:raise ValueError('Unrecognized GPU output')
    seal=json.loads(p.read_bytes());root=p.parent
    for name,h in (seal['files'] if cohort=='e18057' else seal['hashes']).items():
        if digest(root/name)!=h:raise ValueError('GPU list differs: '+name)
    slates={k:rankings(root/name) for k,name in FILES.items() if (root/name).is_file()}
    required={'pre_vt','stock','native','c45','c53','outer_v2','pre_apex','pre_aprior'} if cohort=='mb110' else {'pre_vt','stock','native'}
    if not required<=slates.keys():
        raise ValueError('Missing required pipeline stages')
    stock=slates['stock']
    if any(set(slates[k])!=set(stock) for k in slates) or len(stock)!=seal.get('queries',seal.get('molecules')):
        raise ValueError('Stages do not match the same GPU run')
    if cohort=='e18057' and (seal['blind_manifest_sha256']!='6e186305b998e7a6fba5b71204730487cfdc9c57919574fc76d8694d1c14f950'
        or seal['reference_manifest_sha256']!='6b78f5efb1693415f9db7f6e45bd026dff5114873f7850ce053cce4bc273dad0'
        or seal['pretrained_ranker_manifest_sha256']!='f354b6063ad8496aa829f217dab1d0bb24065980c81db257903f01d61d13db09'):
        raise ValueError('Prospective 57-query source or reference selection changed')
    raw=json.loads((root/'pc_lists.json').read_bytes())
    stages=json.loads((root/'e004_candidate_inputs.json').read_bytes())
    source_file=root/'four_source_lists.json'
    sources=json.loads(source_file.read_bytes()) if source_file.is_file() else {}
    native=json.loads((root/'final_top5_c41_provenance.json').read_bytes())
    req,score={},{}
    for model in ('ice','gl'):
        req[model],score[model],_=load_native_lane(root,model,native['file_sha256'])
    files={f:digest(root/f) for f in list(FILES.values())+['four_source_lists.json','e004_candidate_inputs.json','pc_lists.json','final_top5_c41_provenance.json'] if (root/f).exists()}
    audits={}
    for name in ('p5tail_audit','fr3to25_audit','uniq_audit','aprior_audit','npx_audit','e180x_audit','apex_extlib_audit'):
        f=root/(name+'.json')
        if f.is_file():
            a=json.loads(f.read_bytes()); audits[name]={k:v for k,v in a.items() if k in ('status','changed','rank1_changed','counts','changed_molecules','rank1_locked','engine')}
    rows={}
    for mid,base in stock.items():
        pc=stages['pubchem'][mid]['pc']; e2=stages['engine2'].get(mid,{}).get('smiles',[])
        case={k:v[mid] for k,v in slates.items()}
        case.update(raw_pc=raw[mid]['pc'],pc=pc,prefusion=stages['prefusion'].get(mid,[]),engine2=e2)
        if sources:case['main']=sources[mid]['main']
        pc_ranked=dict(enumerate(pc,1))
        order=[identify(s) for s in base]
        proposed={identify(s):s for s in reversed(pc) if identify(s) is not None}
        available={**proposed,**dict(zip(order,base,strict=True))}
        pc_keys=list(dict.fromkeys(identify(s) for s in pc if identify(s) is not None))
        case['tail']=base.copy() if None in order or len(set(order))!=len(order) else [available[k] for k in last_five_new(order,pc_keys)]
        case['consensus']=consensus_allocation(base,pc_ranked,identify)
        case['expanded_consensus']=expanded_consensus(base,pc_ranked,identify)
        if set(map(identify,case['expanded_consensus']))!=set(map(identify,case['tail'])):
            raise ValueError('The combined arm lost a member of its frozen tail expansion')
        # Replay the released open permutation exactly before the pre-existing first-protected comparison.
        strength=native['library'][mid];groups=defaultdict(list);scores={}
        if strength is not None and np.isfinite(strength) and strength<.9:
            budget={m+'_native_candidate_spectra':len(req[m][mid]['cands'])*len(req[m][mid]['spectra']) for m in ('ice','gl') if mid in req[m]}
            if len(budget)==2:
                ev,paired=native_evidence(mid,base[:5],req,score,budget)
                if paired:
                    for i,s in enumerate(base[:5]):
                        f=formula(s)
                        if f:
                            groups[f].append(i)
                            pair=tuple(ev[m]['values'].get(s) for m in ('ice','gl'))
                            if None not in pair:scores[s]=pair
        reopened,_=permutation(base,groups,scores,True)
        if reopened!=case['native']:raise ValueError('Native top-five replay differs: '+mid)
        case['protected'],_=permutation(base,groups,scores,False)
        rows[mid]=dict(slates=case,library=strength,
                       first_pair=[scores.get(s) for s in (base[0],reopened[0])] if base[0]!=reopened[0] else [],
                       excerpt={k:[next((i for i,s in enumerate(case[k],1) if identify(s)==identify(ch)),0)
                                   for ch in (base[0],reopened[0])] for k in ('raw_pc','pc','main','prefusion','engine2') if k in case})
    f=out/'real_stage_predictions.json';f.write_text(json.dumps(rows,separators=(',',':'),allow_nan=False)+'\n')
    info=dict(status='sealed',gpu_sha256=seal_sha,prediction_sha256=digest(f),source_files=files,stage_audits=audits,
              missing_snapshots=[n for n,v in FILES.items() if v not in files],
              protocol='Main, C34 PC, C41 PC and engine2 are parallel branches. Only compare sequential snapshots where both actually exist. For the combined rule, first add up to five fresh PC identities at the bottom beyond rank 20, then permute only the expanded PC identities using scores from the original stock and C41, with k=2. Preserve expanded membership exactly.')
    (out/'real_stage_seal.json').write_text(json.dumps(info,indent=2)+'\n')
    return rows,info


def evaluate(tmp,out,cohort,slug,seal_sha):
    cases,blind=archive(out,cohort,slug,seal_sha)
    cases=json.loads((out/'real_stage_predictions.json').read_bytes())
    identify=identity_function()
    if cohort=='e18057':
        p,=(p for p in Path('/kaggle/input').rglob('labels.parquet') if 'enveda-075-e180-nonprotonated-select' in p.parts)
        if digest(p)!='d6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552':raise ValueError('Invalid prospective labels')
        labels=pq.read_table(p,columns=['molecule_id','truth_smiles','truth_key','generic_murcko','heavy']).to_pylist()
        for row in labels:
            heavy=tuple((str(k),int(v)) for k,v in json.loads(row['heavy']))
            if identify(row['truth_smiles'])!=(row['truth_key'],heavy):raise ValueError('Incorrect prospective label')
            row.update(scaffold=row['generic_murcko'],source='E180')
        label_hash=digest(p)
    else:
        p=tmp/'labels.parquet'
        labels=pq.read_table(p,columns=['molecule_id','truth_smiles','truth_key','scaffold','source']).to_pylist()
        label_hash=digest(p)
    if set(cases)!={r['molecule_id'] for r in labels} or len(cases)!=len(labels):raise ValueError('Incomplete scored cohort')
    rows=[];first_changes=[]
    for r in labels:
        mid=r['molecule_id'];truth=identify(r['truth_smiles'])
        if truth is None or truth[0]!=r['truth_key']:raise ValueError('Stored key does not match official normalization')
        case=cases[mid];record=dict(molecule_id=mid,scaffold=r['scaffold'],source=r['source'])
        for stage,ranking in case['slates'].items():
            record[stage]=next((i for i,s in enumerate(ranking[:25],1) if identify(s)==truth),0)
        if case['first_pair']:
            first_changes.append(dict(molecule_id=mid,original=record['stock'],reordered=record['native'],
                                      original_and_new_ice_gl=case['first_pair'],branch_ranks=case['excerpt']))
        rows.append(record)
    def stats(name,base):
        def rr(value):return 1/value if value else 0.
        diff=[rr(r[name])-rr(r[base]) for r in rows]
        clusters=defaultdict(list)
        for row,x in zip(rows,diff):clusters[row['scaffold']].append(x)
        sums=np.array([sum(v) for v in clusters.values()]);sizes=np.array([len(v) for v in clusters.values()])
        draws=np.random.default_rng(20261128).integers(0,len(sums),(4000,len(sums)))
        d=dict(mrr25=sum(rr(r[name]) for r in rows)/len(rows),delta_mrr25=float(np.mean(diff)),scaffolds=len(clusters),
               paired_scaffold_ci95=np.quantile(sums[draws].sum(1)/sizes[draws].sum(1),[.025,.975]).tolist())
        for k in (1,5,25):
            d['top'+str(k)]=dict(count=sum(0<r[name]<=k for r in rows),gained=[r['molecule_id'] for r in rows if 0<r[name]<=k and not 0<r[base]<=k],
                                  lost=[r['molecule_id'] for r in rows if 0<r[base]<=k and not 0<r[name]<=k])
        return d
    names=list(next(iter(cases.values()))['slates'])
    metrics={k:stats(k,'stock') for k in names}
    mainline=[k for k in ('prefusion','c45','c48','c49','c52','c53','outer_v2','pre_mass','pre_rr8','pre_n1c','pre_apex','pre_aprior','pre_uniq','pre_npx','pre_e180x','pre_vt','stock','native') if k in names]
    edges={a+' -> '+b:stats(b,a) for a,b in zip(mainline,mainline[1:])}
    baseline={}
    if (tmp/'historical_rows.csv').exists():
        with (tmp/'historical_rows.csv').open(newline='') as f:
            archived={r['molecule_id']:r for r in csv.DictReader(f) if r['panel']=='MB110'}
        crosswalk={'raw_pc':'c34','pc':'c41','prefusion':'c43','engine2':'e2','c45':'c45','c48':'c48','c49':'c49','c52':'c52','c53':'c53','outer_v2':'outer_v2','pre_mass':'pre_mass_lead','pre_rr8':'pre_rr8','pre_n1c':'pre_n1c','pre_apex':'pre_apex','stock':'stock'}
        for k,old in crosswalk.items():
            if k not in names:continue
            for r in rows:
                seen=int(archived[r['molecule_id']][old])
                r['historical_'+k]=seen if 0<seen<=25 else 0
            baseline[k]=stats(k,'historical_'+k)
    path=out/'real_stage_rows.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if (tmp/'fixed_controls.json').exists():
        known={r['molecule_id']:r for r in json.loads((tmp/'fixed_controls.json').read_bytes())}
        for r in rows:
            old=known[r['molecule_id']]
            if any(r[k]!=old[name] for k,name in [('stock','stock'),('native','rerank'),('tail','tail_stock'),('consensus','c41_on_stock')]):
                raise ValueError('Previous four independent control ranks differ')
    report=dict(status='scored',cohort=cohort,stage_metrics=metrics,mainline_changes=edges,vs_historical=baseline,
                combined_vs_components={k:stats('expanded_consensus',k) for k in ('stock','tail','consensus')},
                native_first_changes=first_changes,labels_sha256=label_hash,per_query_sha256=digest(path),
                blind=blind,scope='The two source/position policies and native open actions had previously been measured on MB110. The combined hypothesis is retrospective here. Between-run stage differences can also reflect reference masking, weights or upstream inputs.')
    (out/'real_stage_result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
