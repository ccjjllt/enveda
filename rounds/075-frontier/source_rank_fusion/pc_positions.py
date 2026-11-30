"""Freeze positions not held by C41 PubChem candidates and compare two orderings of the remaining slots."""
import argparse
from collections import Counter,defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

PARENT='enveda-075-cross-source-rank-fusion'
ROSTER_SHA='35e06e62bfd8870833c763a1124a62fa53fdfbf21eaec960fa7021f7fa9ec025'
GRADE_SHA='dace08588eae7c86f14abde91055ef9d66c85b0ce770e69deb8adf89850bafae'
SLUG='enveda-075-c41-fixed-source-slots'
CONSENSUS='enveda-075-c41-fixed-slots-rrf'


def allocate(stock,pc,identify):
    """Return the intersection permutation and the fixed-slot refill, in the original submission representation."""
    base=[identify(s) for s in stock]
    if any(k is None for k in base) or len(set(base))!=len(base):
        return list(stock),list(stock),[]
    old=dict(zip(base,stock,strict=True))
    proposed={}
    for s in pc:
        k=identify(s)
        if k is not None:proposed.setdefault(k,old.get(k,s))
    slots=[i for i,k in enumerate(base) if k in proposed]
    intersection=[s for k,s in proposed.items() if k in old]
    refill=list(proposed.values())[:len(slots)]
    unchanged_members=list(stock);new_members=list(stock)
    for i,s,t in zip(slots,intersection,refill,strict=True):
        unchanged_members[i]=s;new_members[i]=t
    return unchanged_members,new_members,slots


def consensus_allocation(stock,pc_by_rank,identify):
    """Fill existing PubChem positions by the same equal-source RRF used in the unrestricted union."""
    base=[identify(s) for s in stock]
    if None in base or len(set(base)) != len(base):
        return list(stock)
    stock_rank={key:i for i,key in enumerate(base,1)}
    originals=dict(zip(base,stock,strict=True))
    pc={}
    for pos,s in sorted(pc_by_rank.items()):
        k=identify(s)
        if k is not None:
            pc.setdefault(k,(pos,originals.get(k,s)))
    def priority(key):
        pos=stock_rank.get(key)
        total=3/(2+pc[key][0])+(3/(2+pos) if pos is not None else 0.)
        return -total,stock_rank.get(key,99),pc[key][0]
    queue=iter(sorted(pc,key=priority))
    return [pc[next(queue)][1] if k in pc else s for k,s in zip(base,stock,strict=True)]


def mounted(name,expected):
    p,=[p for p in Path('/kaggle/input').rglob(name) if PARENT in p.parts]
    if sha256(p.read_bytes()).hexdigest()!=expected:raise ValueError('Changed archive '+name)
    return p


def from_archive(rows):
    keys={};ranks={}
    for short,elements,pos in rows:
        ident=short+'|'+json.dumps(elements,separators=(',',':'))
        if pos in keys or ident in ranks:raise ValueError('Duplicate source rank or identity')
        keys[pos]=ident;ranks[ident]=pos
    return [keys[i] for i in sorted(keys)],keys


def run(consensus=False):
    out=Path('/kaggle/working')
    original=json.loads(mounted('heldout_ranks.json',ROSTER_SHA).read_bytes())
    data={}
    for panel,cohort in original.items():
        items={}
        for mid,arms in cohort.items():
            stock,stock_rank=from_archive(arms['stock']);pc,pc_rank=from_archive(arms['pc'])
            if set(stock_rank)!=set(range(1,len(stock)+1)) or not 1<=len(stock)<=25 or any(i>25 for i in pc_rank):
                raise ValueError('Frozen lengths differ')
            retained,refilled,slots=allocate(stock,pc,lambda x:x)
            if (set(retained)!=set(stock) or len(set(refilled))!=len(stock)
                    or any(stock[i]!=retained[i] or stock[i]!=refilled[i] for i in set(range(len(stock)))-set(slots))):
                raise ValueError('The non-PubChem ranks or budget changed')
            alternatives={'reorder':retained,'refill':refilled}
            if consensus:
                combined=consensus_allocation(stock,pc_rank,lambda k:k)
                if len(set(combined))!=len(stock) or any(combined[i]!=stock[i] for i in set(range(len(stock)))-set(slots)):
                    raise ValueError('Consensus changed the protected slots or size')
                alternatives={'consensus':combined}
            items[mid]=dict(stock=stock,pc_by_author_rank=pc_rank,**alternatives,eligible_slots=slots,
                            unique_new_members=len(set(combined if consensus else refilled)-set(stock)))
        data[panel]=items
    pred=out/'fixed_position_predictions.json'
    pred.write_text(json.dumps(data,separators=(',',':'))+'\n')
    if {k:len(v) for k,v in data.items()}!={'NP60':60,'MB110':110,'E180':121}:raise ValueError('Unexpected frozen cohorts')
    # Old single-source first-hit ranks suffice since both new rules are subsets of their union.
    with mounted('source_rank_rows.csv',GRADE_SHA).open(newline='') as f:
        gold={(r['panel'],r['molecule_id']):r for r in csv.DictReader(f)}
    data=json.loads(pred.read_bytes())
    stats={};per=[]
    for panel,cohort in data.items():
        rows=[]
        for mid,e in cohort.items():
            g=gold[panel,mid]
            old,pc=map(int,(g['stock'],g['pc']))
            old_key=e['stock'][old-1] if old else None
            pc_key=e['pc_by_author_rank'][str(pc)] if pc else None
            if old_key is not None and pc_key is not None and old_key!=pc_key:raise ValueError('Historical first-hit identity differs by source')
            target=old_key or pc_key
            if bool(target)!=(g['union_contains_truth']=='True'):raise ValueError('Frozen union truth changed')
            row=dict(panel=panel,molecule_id=mid,stock=old,pc=pc,pc_slots=len(e['eligible_slots']),new_members=e['unique_new_members'],
                     top1_slot_eligible=0 in e['eligible_slots'],truth_in_pc=bool(pc))
            variants=('consensus',) if consensus else ('reorder','refill')
            for arm in variants:
                order=e[arm];row[arm]=order.index(target)+1 if target is not None and target in order else 0
                row['changed_'+arm]=order!=e['stock']
                if not pc and row[arm]!=old:raise ValueError('A non-PubChem truth was demoted')
            rows.append(row);per.append(row)
        modes={}
        def reciprocal(rank):return 1/rank if rank else 0.
        for arm in ('stock',*variants):
            modes[arm]=dict(mrr25=sum(reciprocal(r[arm]) for r in rows)/len(rows),
                            delta_mrr25=sum(reciprocal(r[arm])-reciprocal(r['stock']) for r in rows)/len(rows),
                            changes=sum(r.get('changed_'+arm,False) for r in rows),
                            improved=[r['molecule_id'] for r in rows if reciprocal(r[arm])>reciprocal(r['stock'])],
                            worsened=[r['molecule_id'] for r in rows if reciprocal(r[arm])<reciprocal(r['stock'])])
            for k in (1,5,25):
                modes[arm]['top'+str(k)]=dict(count=sum(0<r[arm]<=k for r in rows),
                    gained=sum(0<r[arm]<=k and not 0<r['stock']<=k for r in rows),lost=sum(0<r['stock']<=k and not 0<r[arm]<=k for r in rows))
        stats[panel]=dict(queries=len(rows),truth_in_pc=sum(r['truth_in_pc'] for r in rows),
                pc_slots=dict(Counter(r['pc_slots'] for r in rows)),can_change_first=sum(r['top1_slot_eligible'] for r in rows),
                refill_replacements=sum(r['new_members'] for r in rows),metrics=modes)
    p=out/'fixed_position_rows.csv'
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    report=dict(status='scored',panels=stats,inputs=dict(rosters=ROSTER_SHA,original_scored_ranks=GRADE_SHA),
            prediction_sha256=sha256(pred.read_bytes()).hexdigest(),per_query_sha256=sha256(p.read_bytes()).hexdigest(),
            scope='Historical development panels; the domain failure of whole-list RRF was known before this design. Slots are defined by membership in the C41 list, not by a claimed unique contribution from that source. No ground truth used in the routing function.')
    if consensus:
        report['scope']='Single historical diagnostic frozen after observing the earlier source-gate and C41-only fixed-slot results. Preserve literal non-C41 positions. Prioritize all C41 candidates by the fixed equal stock+PC reciprocal rank, k=2, preserving the original representation; no thresholds or fitting.'
    (out/'fixed_position_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:{a:v['mrr25'] for a,v in g['metrics'].items()} for k,g in stats.items()},flush=True)


def build(out,consensus=False):
    from runpy import run_path
    common=run_path(str(Path(__file__).resolve().parent.parent/'virtual_np/build.py'))
    module=Path(__file__).read_text()
    # The Kaggle entry has no dependency on local project files.
    code=module[:module.index('\ndef build(out,consensus=False):')]+f'\nrun(consensus={consensus!r})\n'
    compile(code,SLUG,'exec');out.mkdir(exist_ok=True,parents=True);(out/'run.py').write_text(code)
    slug=CONSENSUS if consensus else SLUG
    meta=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',kernel_type='script',language='python',is_private=True,
              enable_gpu=False,enable_internet=False,competition_sources=[],dataset_sources=[],
              kernel_sources=['jiyujia/'+PARENT+'/1'],docker_image=common['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--consensus',action='store_true');build(**vars(parser.parse_args()))
