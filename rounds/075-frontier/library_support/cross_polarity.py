"""Probe measured opposite-polarity reference supply and a fixed uniquely supported empty-list fill."""
import csv
import math

PANELS={'NP234':('enveda-075-np-cross-source-library','cross_source_library_blind.json','d3318bc388da21cf01da6683cffaf0bd7d483a65a14c83498c900ccc720bece8',234),
        'RIKEN619':('enveda-075-riken-cross-source-library','riken_replication_blind.json','2d02a5629af2149b89bff947e4e65b1513aaa6d7f317aa8907ecf6959e6c7484',619)}


class AllQueryCopies:
    """Index all core fragments to safely prune impossible 80%-overlap pairs before the original copy test."""
    def __init__(self, grouped):
        self.queries=[s for cases in grouped.values() for scans in cases.values() for _,_,s in scans]
        self.signatures={q[4] for q in self.queries};self.cache={};self.bins=defaultdict(int);self.compared=0
        for i,q in enumerate(self.queries):
            for code in set(np.floor(q[2]/.02).astype(int)):
                self.bins[int(code)]|=1<<i

    def __call__(self,s):
        if s[4] in self.signatures:return True
        content=sha256(s[2].tobytes()+s[3].tobytes()).digest()
        if content in self.cache:return self.cache[content]
        r=s[2];n=len(r);masks=[]
        for at in np.floor(r/.02).astype(int):
            j=int(at);masks.append(self.bins.get(j-1,0)|self.bins.get(j,0)|self.bins.get(j+1,0))
        # A permitted near copy leaves at most n-ceil(0.8*n) unmatched reference peaks.
        # At least one of any one-more-than-that many anchors must therefore match.
        masks.sort(key=int.bit_count);possible=0
        for mask in masks[:n-(4*n+4)//5+1]:possible|=mask
        while possible:
            bit=possible&-possible;possible^=bit;q=self.queries[bit.bit_length()-1];x=q[2]
            if 5*min(n,len(x))<4*max(n,len(x)):continue
            lim=(4*max(n,len(x))+4)//5
            if np.sum(np.searchsorted(x,r-.01,'left')<np.searchsorted(x,r+.01,'right'))<lim:continue
            self.compared+=1
            if copy(q,s):self.cache[content]=True;return True
        self.cache[content]=False;return False


def lm(prec,spectrum):
    # Reversing ascending product m/z gives ascending neutral loss without altering the matched intensity.
    return (None,None,prec-spectrum[2][::-1],spectrum[3][::-1])


def original_rank(panel):
    slug,name,expected,n=PANELS[panel]
    p,=[p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    raw=p.read_bytes();assert sha256(raw).hexdigest()==expected
    rows=json.loads(raw);assert len(rows)==n
    return {m:v['baseline'] for m,v in rows.items()}


def inventory(train,query,exclude,all_copies):
    targets=[];centers={};qloss={}
    for mid,scans in query.items():
        neutral=[p+NEUTRAL_SHIFT[a] for a,p,_ in scans]
        centers[mid]=float(np.median(neutral))
        for i,(a,pr,s) in enumerate(scans):
            targets.append((neutral[i],mid,i));qloss[mid,i]=lm(pr,s)
    targets.sort();masses=np.array([x[0] for x in targets]);pf=pq.ParquetFile(train)
    assert pf.metadata.num_rows==2539608
    result={m:dict(same=set(),opposite={},seen=set()) for m in query};reason=Counter();by_source=Counter();removed=Counter()
    for batch in pf.iter_batches(batch_size=12288,columns=COL):
        precursor=batch.column('precursor_mz').to_numpy(zero_copy_only=False)
        ad=batch.column('adduct').to_numpy(zero_copy_only=False)
        pre=np.full(len(batch),np.nan)
        for code,shift in NEUTRAL_SHIFT.items():
            use=ad==code;pre[use]=precursor[use]+shift
        low=(pre-.002)/(1+1e-5);high=(pre+.002)/(1-1e-5)
        left=np.searchsorted(masses,low,'left');right=np.searchsorted(masses,high,'right')
        keep=np.isfinite(pre)&(pre>0)&(left<right)
        for j,row in zip(np.flatnonzero(keep),batch.filter(pa.array(keep)).to_pylist(),strict=True):
            src=norm(row['ingest_lib']);device=norm(row['instrument_type'])
            if exclude(src,device):reason['source_or_instrument_rejected']+=1;continue
            spectrum=peaks(row,False);info=describe(row['normalized_smiles'])
            if spectrum is None or info is None:reason['unusable_spectrum_or_identity']+=1;continue
            matches=defaultdict(list)
            for target,mid,i in targets[left[j]:right[j]]:
                if abs(pre[j]-target)<=target*1e-5+.002 and abs(info[2]-centers[mid])<=max(.003,centers[mid]*1e-5):matches[mid].append(i)
            if not matches:continue
            if all_copies(spectrum):
                removed[src]+=1;reason['near_copy_reference_rows']+=1;continue
            reason['licensed_reference_rows_kept']+=1;by_source[src]+=1
            code=row['adduct'];rpr=float(row['precursor_mz']);candidate=info[0];rs=lm(rpr,spectrum)
            for mid,indices in matches.items():
                case=result[mid];duplicate=(candidate,source_family(src),code,spectrum[4],round(rpr,4))
                if duplicate in case['seen']:continue
                case['seen'].add(duplicate)
                for i in indices:
                    a,qpr,qs=query[mid][i]
                    if a==code:case['same'].add(candidate);continue
                    ev=case['opposite'].setdefault(candidate,dict(best_matches=0,best_cos=0.,sources=set(),directions=set(),supported_sources=set(),supported_directions=set(),witness=None))
                    direction=a+' -> '+code;ev['sources'].add(src);ev['directions'].add(direction)
                    score,k=dot(qloss[mid,i],rs,True)
                    if k>=4:ev['supported_sources'].add(src);ev['supported_directions'].add(direction)
                    if ev['witness'] is None or (k,score)>(ev['best_matches'],ev['best_cos']):
                        ev.update(best_matches=int(k),best_cos=float(score),witness=dict(query_scan=int(i),query_precursor=qpr,reference_precursor=rpr,
                                  query_core_signature=qs[4],reference_core_signature=spectrum[4],source=src,analyzer=device,direction=direction))
    for case in result.values():
        del case['seen'];case['same']=sorted(case['same'])
        for ev in case['opposite'].values():
            for k in ('sources','directions','supported_sources','supported_directions'):ev[k]=sorted(ev[k])
    return result,dict(filter_counts=dict(reason),retained_by_ingest_source=dict(by_source),copies_removed_by_source=dict(removed))


def grade_panel(panel,rows,truth,per):
    records=[]
    for mid,v in rows.items():
        key=truth[mid][0];base=v['original_cosine'];alt=v['filled'];r0=base.index(key)+1 if key in base else 0;r1=alt.index(key)+1 if key in alt else 0
        cand=v['opposite'];unique=len(cand)==1;maybe=next(iter(cand.values())) if unique else None
        ev=cand.get(key);n_supported=sum(w['best_matches']>=4 for w in cand.values())
        actual=v['action']=='fill';supported=ev is not None and ev['best_matches']>=4
        if actual and (base or not unique or maybe['best_matches']<4):raise ValueError('Non-prespecified fill')
        row=dict(panel=panel,molecule_id=mid,original_nonempty=bool(base),original_candidates=len(base),same_mass_ids=len(v['same']),opposite_mass_ids=len(cand),
            opposite_supported_ids=n_supported,truth_same_mass=key in v['same'],truth_opposite_mass=ev is not None,truth_opposite_supported=supported,
            truth_opposite_only=ev is not None and key not in v['same'],original_rank=r0,filled_rank=r1,fill=actual,correct_fill=actual and r1==1,
            unique_best_matches=maybe['best_matches'] if unique else None,fill_source='|'.join(maybe['supported_sources']) if actual else '',
            fill_direction='|'.join(maybe['supported_directions']) if actual else '',
            truth_supported_sources='|'.join(ev['supported_sources']) if supported else '',truth_supported_directions='|'.join(ev['supported_directions']) if supported else '')
        records.append(row);per.append(row)
    def summary(group):
        rr=lambda r:1/r if r else 0.
        return dict(n=len(group),same_true_measured_reference=sum(r['truth_same_mass'] for r in group),opposite_true_measured_reference=sum(r['truth_opposite_mass'] for r in group),
                    opposite_only_true_measured_reference=sum(r['truth_opposite_only'] for r in group),opposite_only_true_with_4_core_losses=sum(r['truth_opposite_only'] and r['truth_opposite_supported'] for r in group),
                    any_opposite_true_with_4_core_losses=sum(r['truth_opposite_supported'] for r in group),
                    opposite_candidates_histogram=dict(sorted(Counter(r['opposite_mass_ids'] for r in group).items())),
                    zero_opposite=sum(r['opposite_mass_ids']==0 for r in group),unique_opposite=sum(r['opposite_mass_ids']==1 for r in group),
                    unique_with_4_core_losses=sum(r['opposite_mass_ids']==1 and r['opposite_supported_ids']==1 for r in group),multiple_opposite=sum(r['opposite_mass_ids']>=2 for r in group),
                    fills=sum(r['fill'] for r in group),correct_fills=sum(r['correct_fill'] for r in group),wrong_fills=sum(r['fill'] and not r['correct_fill'] for r in group),
                    baseline_mrr25=(sum(rr(r['original_rank']) for r in group)/len(group) if group else None),filled_mrr25=(sum(rr(r['filled_rank']) for r in group)/len(group) if group else None),
                    fills_by_reference_source_sets=dict(Counter(r['fill_source'] for r in group if r['fill'])),fills_by_direction=dict(Counter(r['fill_direction'] for r in group if r['fill'])))
    return {'all':summary(records),'original_cosine_empty':summary([r for r in records if not r['original_nonempty']]),'original_cosine_nonempty':summary([r for r in records if r['original_nonempty']])}


def main():
    RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3'
    train,=[p for p in Path('/kaggle/input').rglob('train.parquet') if COMP in [s.lower() for s in p.parts]]
    query={};truth={};availability={}
    query['NP234'],truth['NP234'],availability['NP234']=queries(train)
    query['RIKEN619'],truth['RIKEN619'],_,family,availability['RIKEN619']=replication_queries(train)
    assert len(query['NP234'])==234 and len(query['RIKEN619'])==619
    all_copies=AllQueryCopies(query);print('copy index for scans',len(all_copies.queries),flush=True)
    paths={};inventories={}
    for panel,group in query.items():
        if panel=='NP234':
            def exclude(s,d):return s in UNKNOWN or 'enveda' in s or d in UNKNOWN or 'tims' in d or 'unknown' in d or 'unspecified' in d
        else:
            def exclude(s,d):return s in UNKNOWN or s==TARGET_SOURCE or 'enveda' in s or analyzer(d) is None or analyzer(d)==family
        control=original_rank(panel)
        if control.keys()!=group.keys():raise ValueError('Different query roster')
        candidates,inv=inventory(train,group,exclude,all_copies);inventories[panel]=inv
        for mid,c in candidates.items():
            base=control[mid];allowed=c['opposite'];c['action']='keep';c['original_cosine']=base;c['filled']=base
            if not base and len(allowed)==1:
                k,ev=next(iter(allowed.items()))
                if ev['best_matches']>=4:c['filled']=[k];c['action']='fill'
        dest=WORK/(panel+'_cross_polarity_frozen.json');dest.write_text(json.dumps(candidates,separators=(',',':'),allow_nan=False)+'\n');paths[panel]=dest
    per=[];output={panel:grade_panel(panel,json.loads(p.read_bytes()),truth[panel],per) for panel,p in paths.items()}
    file=WORK/'cross_polarity_rows.csv'
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(per[0]));writer.writeheader();writer.writerows(per)
    report=dict(status='scored',cohorts=output,reference_inventory=inventories,query_scope=availability,original_control_sha256={p:x[2] for p,x in PANELS.items()},
                sealed_sha256={p:sha256(v.read_bytes()).hexdigest() for p,v in paths.items()},per_query_sha256=sha256(file.read_bytes()).hexdigest(),
                global_near_copy=dict(query_scans=len(all_copies.queries),core_signatures=len(all_copies.signatures),possible_near_pairs_checked_with_original_copy_rule=all_copies.compared),
                rule='Only empty original cosine lists. Require exactly one official identity among every eligible opposite-polarity mass-window reference before loss matching, plus four distinct one-to-one core neutral losses from one real query-reference scan pair. No ranking of ambiguous opposite candidates.',
                mass='Only [M+H]+ and [M-H]-. Both neutral masses use each measured precursor +/-1.007276. Per scan neutral window 10 ppm + .002 Da; named candidate structural exact mass must fit the original median query neutral estimate (max .003 Da,10 ppm).',
                losses='Each measured precursor minus its own core fragment m/z. Original core: below precursor-.5 Da, >=.5% base peak and top 80, 0.01-Da one-to-one greedy intensity-product matching. All 853 structures/complete frozen query scans were used for absolute-fragment copy rejection, independent of reported precursor and polarity.',
                scope='Measured independent library availability; equality of ingest/instrument filters to historical controls, subject to the original accession provenance limits. These are class-1 reference cohorts, not previously unseen-structure validation.',
                motivation='de Jonge et al., Nat Commun (2026), doi:10.1038/s41467-026-69083-y; no model/weight from the publication used.')
    (WORK/'cross_polarity_result.json').write_text(json.dumps(report,indent=2)+'\n');print({p:output[p]['original_cosine_empty'] for p in output},flush=True)
