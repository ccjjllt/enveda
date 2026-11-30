"""Route the previously frozen RRF solely from the original final leader's structure."""
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256, file_digest
import json
from pathlib import Path

OUT = Path('/kaggle/working')
ROOT = Path('/kaggle/input')
PARENT = 'enveda-075-cross-source-rank-fusion'
BLIND = 'enveda-075-stock-leader-membership'
PANELS = {'NP60':60,'MB110':110,'E180':121}
ARMS = ('outside_main','within_pc25')
POOL_SHA = '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
RANK_SHA = '35e06e62bfd8870833c763a1124a62fa53fdfbf21eaec960fa7021f7fa9ec025'
LABELS_SHA = 'dace08588eae7c86f14abde91055ef9d66c85b0ce770e69deb8adf89850bafae'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name, value):
    path = OUT/name
    path.write_text(json.dumps(value, separators=(',',':'),allow_nan=False)+'\n')
    return digest(path)


def mounted(slug, name, pin=None):
    path, = (p for p in ROOT.rglob(name) if slug in p.parts)
    if pin and digest(path)!=pin:
        raise ValueError(f'Unexpected input {slug}/{name}')
    return path


def stock_library_witnesses(leaders, identify):
    import pyarrow.parquet as pq
    from rdkit import Chem

    table = pq.read_table(mounted('casmi26-v2-pool','pool_meta.parquet',POOL_SHA),columns=['key','smiles'])
    if table.num_rows != 710701 or table['key'].null_count or table['smiles'].null_count:
        raise ValueError('A complete 710,701-structure pool is required')
    stored, smiles = (table[k].to_pylist() for k in ('key','smiles'))
    raw_keys = {s:Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in leaders}
    keys = set(raw_keys.values())
    official = {s:identify(s) for s in leaders}
    wanted = set(official.values())
    if None in wanted or any(len(k)!=14 for k in keys):
        raise ValueError('Invalid native or official stock leader')
    native_witness, metric_witness = {}, {}
    count = Counter()
    official_keys = {k[0] for k in wanted}
    for i,key in enumerate(stored):
        if key in keys:
            native_witness.setdefault(key,i)
        if key in official_keys or key in keys:
            metric = identify(smiles[i])
            if metric in wanted:
                metric_witness.setdefault(metric,i)
    # A tautomer can have a different stored InChIKey. Search every library row
    # for still unwitnessed official leaders. Heavy composition is a necessary
    # official-metric condition, so mismatching compositions can be skipped.
    unanswered = wanted-set(metric_witness)
    signatures = {k[1] for k in unanswered}
    if unanswered:
        for i,s in enumerate(smiles):
            mol = Chem.MolFromSmiles(s,sanitize=False)
            if mol is None:
                count['unparseable_library_smiles'] += 1
                continue
            signature = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol()!='H').items()))
            if signature not in signatures:
                continue
            count['matched_composition_rows_checked'] += 1
            metric = identify(s)
            if metric is None:
                count['metric_undefined_on_composition_match'] += 1
            elif metric in unanswered:
                metric_witness.setdefault(metric,i)
    # Failed parses have no official identity. Native membership is still checked on every stored key.
    for k,i in metric_witness.items():
        if identify(smiles[i]) != k:
            raise ValueError('Invalid official witness')
    result = {}
    for s in leaders:
        metric,raw = official[s],raw_keys[s]
        n,o = native_witness.get(raw),metric_witness.get(metric)
        result[s]=dict(native_key=raw,official_key=metric[0],native_witness=n,official_witness=o,
                       leader_in_main=n is not None or o is not None)
    return result,dict(rows=len(smiles),unique_stored_keys=len(set(stored)),leaders=len(leaders),
                       distinct_official_leaders=len(wanted),remaining_after_direct_lookup=len(unanswered),
                       full_composition_scan=bool(unanswered),summary=dict(count))


def predict(frozen):
    from c39_request_cache import identity_function
    from rdkit import RDLogger
    from restore import restore_ranks

    RDLogger.DisableLog('rdApp.*')
    identify=identity_function()
    raw=read(frozen)
    previous=read(mounted(PARENT,'heldout_ranks.json',RANK_SHA))
    if raw.keys()!=previous.keys() or set(raw)!=set(PANELS):
        raise ValueError('Unexpected domains')
    leaders={r['stock'][0] for panel in raw.values() for r in panel.values() if r['stock']}
    library,library_audit=stock_library_witnesses(leaders, identify)
    outputs={};decisions={}
    for panel,n in PANELS.items():
        if len(raw[panel])!=n or raw[panel].keys()!=previous[panel].keys():
            raise ValueError('Frozen cohort differs')
        outputs[panel]={};decisions[panel]={}
        for mid,row in raw[panel].items():
            stock,pc=row['stock'],row['pc']
            if not 1<=len(stock)<=25 or len(pc)>25:
                raise ValueError('Invalid RRF or source width')
            rrf=restore_ranks(row,previous[panel][mid])
            leader=stock[0]
            evidence=library[leader]
            pc_rank=next((i for i,s in enumerate(pc,1) if identify(s)==identify(leader)),None)
            apply = dict(outside_main=not evidence['leader_in_main'], within_pc25=pc_rank is not None)
            decisions[panel][mid]=dict(**evidence,stock_leader=leader,stock_leader_c41_rank=pc_rank,apply=apply)
            outputs[panel][mid]={name:rrf if selected else stock for name,selected in apply.items()}
    summary=dict(status='sealed',pool_sha256=POOL_SHA,ranks_sha256=RANK_SHA,original_lists_sha256=digest(frozen),
                 audit=library_audit,policy='(1) use exact historical RRF iff original stock leader outside full native-or-official library; (2) independently use RRF iff original stock leader occurs in post-physical C41 top25 by official identity. No thresholds, labels, or source IDs in routing.',
                 decision_sha256=write('leader_membership_decisions.json',decisions),
                 prediction_sha256=write('leader_membership_predictions.json',outputs))
    write('leader_membership_seal.json',summary)
    print(json.dumps(summary),flush=True)


def score(expected):
    seal=read(mounted(BLIND,'leader_membership_seal.json',expected))
    if seal['status']!='sealed' or seal['ranks_sha256']!=RANK_SHA:
        raise ValueError('Changed prediction protocol')
    decisions=read(mounted(BLIND,'leader_membership_decisions.json',seal['decision_sha256']))
    pred=read(mounted(BLIND,'leader_membership_predictions.json',seal['prediction_sha256']))
    if any(pred[p].keys()!=d.keys() for p,d in decisions.items()):
        raise ValueError('Frozen prediction/decision population differs')
    rows=[]
    with mounted(PARENT,'source_rank_rows.csv',LABELS_SHA).open(newline='') as f:
        for old in csv.DictReader(f):
            source,mid=old['panel'],old['molecule_id'];d=decisions[source][mid]
            row=dict(panel=source,molecule_id=mid,stock=int(old['stock']),pc=int(old['pc']),rrf=int(old['rrf']),
                     native_witness=d['native_witness'],official_witness=d['official_witness'],pc_rank=d['stock_leader_c41_rank'])
            for arm in ARMS:
                use=d['apply'][arm]
                row[arm]=row['rrf'] if use else row['stock']
                row['trigger_'+arm]=use
            rows.append(row)
    def metrics(items,arm):
        rr=lambda r:1/r if r else 0
        n=len(items); ranks=[(r['stock'],r[arm]) for r in items]
        return dict(n=n,fired=sum(r.get('trigger_'+arm,True) for r in items),
                    mrr=sum(rr(r) for _,r in ranks)/n,
                    delta_mrr=sum(rr(r)-rr(b) for b,r in ranks)/n,
                    cutoffs={k:dict(hits=sum(0<r<=k for _,r in ranks),gained=sum(0<r<=k and not 0<b<=k for b,r in ranks),
                                    lost=sum(0<b<=k and not 0<r<=k for b,r in ranks)) for k in (1,5,25)},
                    tail_6_25=dict(count=sum(6<=r<=25 for _,r in ranks),
                       new_from_miss=sum(not b and 6<=r<=25 for b,r in ranks),lost_to_miss=sum(not r and 6<=b<=25 for b,r in ranks),
                       promoted_to_top5=sum(6<=b<=25 and 0<r<=5 for b,r in ranks),demoted_from_top5=sum(0<b<=5 and 6<=r<=25 for b,r in ranks)),
                    improved=[x['molecule_id'] for x in items if rr(x[arm])>rr(x['stock'])],
                    worsened=[x['molecule_id'] for x in items if rr(x[arm])<rr(x['stock'])])
    panels={}
    for panel,n in PANELS.items():
        group=[r for r in rows if r['panel']==panel]
        if len(group)!=n or {r['molecule_id'] for r in group}!=decisions[panel].keys():
            raise ValueError('Scoring population does not match blind seal')
        panels[panel]={a:metrics(group,a) for a in ('stock','rrf',*ARMS)}
    print(json.dumps({p:{k:q['mrr'] for k,q in v.items()} for p,v in panels.items()}),flush=True)
    write('leader_membership_result.json',dict(status='scored',seal_sha256=expected,previous_per_query_sha256=LABELS_SHA,
          predictions_sha256=seal['prediction_sha256'],audit=seal['audit'],panels=panels,per_query=rows,
          scope='Retrospective: NP loss and MB gain from unconditional RRF and failed C43 gates were known. No new external cohort, target-based routing, fitting or competition submission.'))
