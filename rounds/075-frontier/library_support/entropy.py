"""Keep the archived one-to-one peak alignment and test entropy similarity on two independent acquisition cohorts."""
import csv
from math import log2

ENTROPY_ARMS=('cosine','entropy','weighted_entropy','weak_only')


def signal_vectors(spectrum):
    mass,root=spectrum[:2]
    p=root*root
    p=p/p.sum()
    h=-float(np.sum(p*np.log(p)))
    if h<3:
        weighted=p**(.25+.25*h)
        weighted/=weighted.sum()
    else:
        weighted=p
    return mass,root,p,weighted


def scores(a,b):
    ma,x,pa,wa=a;mb,y,pb,wb=b
    low=np.searchsorted(mb,ma-.015,'left');high=np.searchsorted(mb,ma+.015,'right')
    pairs=[(x[i]*y[j],i,j) for i in np.where(high>low)[0] for j in range(low[i],high[i])]
    chosen=[];used_a=set();used_b=set();cos=0.
    for w,i,j in sorted(pairs,reverse=True):
        if i in used_a or j in used_b:continue
        used_a.add(i);used_b.add(j);chosen.append((i,j));cos+=w
    if len(chosen)<4:return None
    def shared(p,q):
        return sum((p[i]+q[j])*log2(p[i]+q[j])-p[i]*log2(p[i])-q[j]*log2(q[j]) for i,j in chosen)/2.
    values=float(cos),shared(pa,pb),shared(wa,wb)
    if not all(np.isfinite(v) and 0<=v<=1+1e-10 for v in values):
        raise ValueError('Similarity outside the probability range')
    return values


def score_pairs(grouped,bank,original):
    result={}
    for mid,queries_for_m in sorted(grouped.items()):
        queries=[(ad,mz,q,signal_vectors(q)) for ad,mz,q in queries_for_m]
        seen=set();best={}
        for ident,source,device,code,mass,spec in bank[mid]:
            duplicate=(ident,source_family(source),code,spec[4],round(mass,4))
            if duplicate in seen:continue
            seen.add(duplicate)
            match=[(q,v) for ad,mz,q,v in queries if ad==code and abs(mass-mz)<=mz*1e-5+.002]
            if not match or any(copy(q,spec) for q,_ in match):continue
            ref=signal_vectors(spec)
            for _,vec in match:
                values=scores(vec,ref)
                if values:
                    if ident not in best:best[ident]=values
                    else:best[ident]=tuple(max(x,y) for x,y in zip(best[ident],values,strict=True))
        ranks={arm:sorted(best,key=lambda k:(-best[k][j],k))[:25] for j,arm in enumerate(ENTROPY_ARMS[:3])}
        if ranks['cosine']!=original[mid]['baseline']:
            raise ValueError('Historical cosine differs at '+mid)
        good=bool(ranks['cosine'] and best[ranks['cosine'][0]][0]>=.90)
        ranks['weak_only']=ranks['cosine'] if good else ranks['weighted_entropy']
        result[mid]=dict(ranks=ranks,strong=good,eligible_candidates=len(best))
    return result


def entropy_experiment():
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Unexpected RDKit version')
    train,=(p for p in Path('/kaggle/input').rglob('train.parquet') if COMP in [v.lower() for v in p.parts])
    originals={'NP234':('enveda-075-np-cross-source-library','cross_source_library_blind.json','d3318bc388da21cf01da6683cffaf0bd7d483a65a14c83498c900ccc720bece8'),
               'RIKEN619':('enveda-075-riken-cross-source-library','riken_replication_blind.json','2d02a5629af2149b89bff947e4e65b1513aaa6d7f317aa8907ecf6959e6c7484')}
    grade_inputs={}
    for panel,(slug,name,expected) in originals.items():
        archived,=(p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
        raw=archived.read_bytes()
        if sha256(raw).hexdigest()!=expected:raise ValueError('Changed original cohort')
        original=json.loads(raw)
        if panel=='NP234':
            grouped,answers,availability=queries(train)
            def exclude(source,device):
                return source in UNKNOWN or 'enveda' in source or device in UNKNOWN or 'tims' in device or 'unknown' in device or 'unspecified' in device
            structures=pq.read_table(train,columns=['normalized_smiles'],filters=[('ingest_lib','=',QUERY_LIBRARY)]).column(0).to_pylist()
            families={sha256(('library-source-support/'+describe(s)[0]).encode()).hexdigest()[:20]:scaffold(s) for s in set(structures) if describe(s)}
        else:
            grouped,answers,families,family,availability=replication_queries(train)
            def exclude(source,device):
                return source in UNKNOWN or source==TARGET_SOURCE or 'enveda' in source or analyzer(device) is None or analyzer(device)==family
        bank,_,inventory=collect(train,grouped,exclude)
        if original.keys()!=grouped.keys():raise ValueError('Panel roster changed')
        result=score_pairs(grouped,bank,original)
        path=WORK/(panel+'_entropy_rosters.json')
        path.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
        grade_inputs[panel]=(path,answers,families)
        del bank,result
    reports={};per=[]
    for panel,(path,answers,families) in grade_inputs.items():
        results=json.loads(path.read_bytes());rows=[]
        for mid,case in results.items():
            target=answers[mid][0];lists=case['ranks']
            row=dict(panel=panel,molecule_id=mid,scaffold=sha256(families[mid].encode()).hexdigest(),strong=case['strong'],
                     candidate_count=case['eligible_candidates'])
            for arm,order in lists.items():row[arm]=order.index(target)+1 if target in order else 0
            rows.append(row);per.append(row)
        groups={'all':rows,'weak_cosine_leader':[r for r in rows if not r['strong'] and r['candidate_count']],
                'multiple_candidates':[r for r in rows if r['candidate_count']>=2]}
        def summary(g,a):
            ranks=np.array([r[a] for r in g]);base=np.array([r['cosine'] for r in g])
            rr=lambda x:1/x if x else 0.
            delta=np.array([rr(x)-rr(y) for x,y in zip(ranks,base)])
            cluster=defaultdict(list)
            for r,d in zip(g,delta):cluster[r['scaffold']].append(d)
            sums=np.array([sum(v) for v in cluster.values()]);sizes=np.array([len(v) for v in cluster.values()])
            draw=np.random.default_rng(20261128).integers(0,len(sums),(4000,len(sums)))
            ci=np.quantile(sums[draw].sum(1)/sizes[draw].sum(1),[.025,.975]).tolist()
            return dict(n=len(g),first=int(sum(ranks==1)),gained_first=int(sum((base!=1)&(ranks==1))),
                        lost_first=int(sum((base==1)&(ranks!=1))),top25=int(sum(ranks>0)),mrr25=sum(map(rr,ranks))/len(g),
                        delta_mrr25=float(np.mean(delta)),paired_scaffold_ci95=ci)
        reports[panel]=dict(roster_sha256=sha256(path.read_bytes()).hexdigest(),scoring={gn:{a:summary(g,a) for a in ENTROPY_ARMS} for gn,g in groups.items() if g})
    path=WORK/'entropy_reference_rows.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(per[0]));writer.writeheader();writer.writerows(per)
    result=dict(status='scored',cohorts=reports,per_query_sha256=sha256(path.read_bytes()).hexdigest(),
                primary='Protect cosine>=.90 leaders; otherwise rank by dynamically weighted Jensen-Shannon similarity.',
                method='Li et al. Nat Methods 2021, DOI 10.1038/s41592-021-01331-z. Analytic score only. Original APEX matching tolerances, one-to-one assignment and min 4 matches frozen; not an exact copy of the paper preprocessing.')
    (WORK/'entropy_reference_result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v['scoring']['all']['weak_only'] for k,v in reports.items()},flush=True)
