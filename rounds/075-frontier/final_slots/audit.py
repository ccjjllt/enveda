"""Measure official-identity duplication and monotonic reuse of unused final-list positions."""
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

TAUTOMER=rdMolStandardize.TautomerEnumerator()
OUT=Path('/kaggle/working')


@lru_cache(maxsize=32_768)
def identity(smiles):
    try:
        mol=Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        elements=tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol()!='H').items()))
        Chem.RemoveStereochemistry(mol)
        key=Chem.MolToInchiKey(TAUTOMER.Canonicalize(mol))[:14]
        return (key,elements) if len(key)==14 else None
    except (ValueError,TypeError,RuntimeError):
        return None


def select(original, extras):
    if not 1<=len(original)<=25:
        raise ValueError('Unusable original list length')
    unique={}
    skipped=[]
    for pos,text in enumerate(original,1):
        key=identity(text)
        if key is None or key in unique:
            skipped.append((pos,'invalid' if key is None else 'duplicate'))
        else:
            unique[key]=text
    compact=list(unique.values())
    for text in extras:
        if len(unique)==25:
            break
        key=identity(text)
        if key is not None:
            unique.setdefault(key,text)
    if not unique:
        # The scorer requires a nonempty list even if all guesses are invalid.
        return list(original),list(original),skipped
    return compact or list(original),list(unique.values()),skipped


def mounted(slug,name,pin=None):
    p,=[f for f in Path('/kaggle/input').rglob(name) if slug in f.parts]
    if pin and sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError('Wrong mounted file: '+name)
    return p


def answers(path):
    with path.open(newline='') as stream:
        return {r['molecule_id']:[s.strip() for s in r['smiles'].split(';') if s.strip()] for r in csv.DictReader(stream)}


def tops(listing):
    positions={}
    for i,s in enumerate(listing,1):
        key=identity(s)
        if key is not None:
            positions.setdefault(key,i)
    return positions


def run(scratch):
    import pyarrow.parquet as pq
    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Wrong chemistry runtime')
    RDLogger.DisableLog('rdApp.*')
    desc='enveda-075-site-prior-native-pairs'
    pairs=json.loads(mounted(desc,'site_pairs_blind.json','8c94a549662851408ddc9d1ad8f367a24686529b4b8a176856535910439247e1').read_bytes())
    stocks={panel:{m:v['control'] for m,v in rows.items()} for panel,rows in pairs.items()}
    src='enveda-075b-massbank-pipeline'
    stocks['MB110']=answers(mounted(src,'submission.csv','a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1'))
    smoke='enveda-0511-koushik-smoke'
    smoke_stock=answers(mounted(smoke,'submission.csv'))
    smoke_vt=json.loads(mounted(smoke,'vt_lists.json').read_bytes())
    stocks['Koushik_smoke']={m:smoke_stock[m] for m in smoke_vt}
    if {k:len(v) for k,v in stocks.items()}!={'NP60':60,'MB110':110,'MB101':101,'E180':121,'Koushik_smoke':12}:
        raise ValueError('Unexpected scoring populations')
    before=answers(mounted(smoke,'submission_before_vt.csv'))
    vt=json.loads(mounted('enveda-075-vt0-coverage-rank','vt0_pre_neural.json','3c02e1b24c37e2684977f7ee3f045660db8aaf9ff5c3f607687c78d262091597').read_bytes())
    records={}
    for panel,orders in stocks.items():
        rows={}
        for mid,old in orders.items():
            target=panel.lower()+':'+mid
            extras=[]
            if panel=='Koushik_smoke':
                extras=before[mid]+smoke_vt[mid]['smiles']
            elif panel in ('NP60','MB110'):
                extras=vt[target]['smiles']
            compact,filled,skipped=select(old,extras)
            first,second=tops(old),tops(filled)
            if any(ident not in second or second[ident]>pos for ident,pos in first.items()):
                raise ValueError(f'An original identity was lost or demoted: {panel}/{mid}')
            rows[mid]=dict(old=old,compact=compact,filled=filled,skipped=skipped,
                           moved=sum(second[k]<v for k,v in first.items()), added=len(second.keys()-first.keys()))
        records[panel]=rows
    predictions=OUT/'slots_blind.json'
    predictions.write_text(json.dumps(records,separators=(',',':'),allow_nan=False)+'\n')
    # Only after all predictions are sealed, open query-level labels or archived first-hit ranks.
    nppath=scratch/'np.parquet'
    if sha256(nppath.read_bytes()).hexdigest()!='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa':
        raise ValueError('Unrecognized NP60 labels')
    label_paths={'NP60':nppath,'MB110':mounted('enveda-075b-external-massbank-202611','labels.parquet','47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419')}
    truth={}
    for panel,path in label_paths.items():
        truth[panel]={r['molecule_id']:identity(r['truth_smiles']) for r in pq.read_table(path,columns=['molecule_id','truth_smiles']).to_pylist()}
    for panel in ('E180','MB101'):
        with (scratch/(panel+'.csv')).open(newline='') as f:
            gold={r['molecule_id']:int(r['open_rank'] or 0) for r in csv.DictReader(f)}
        truth[panel]={m:identity(v[r-1]) if r else None for m,r in gold.items() for v in [stocks[panel][m]]}
        if any(r and tops(stocks[panel][m]).get(truth[panel][m])!=r for m,r in gold.items()):
            raise ValueError('Archived open first-hit rank differs')
    report={};per=[]
    for panel,rows in records.items():
        obs=[]
        if panel in truth and rows.keys()!=truth[panel].keys():
            raise ValueError('Gold population differs from predictions')
        for mid,row in rows.items():
            item=dict(panel=panel,molecule_id=mid,original_slots=len(row['old']),duplicates=sum(t=='duplicate' for _,t in row['skipped']),
                      invalid=sum(t=='invalid' for _,t in row['skipped']),identities_moved_up=row['moved'],filled_vacancies=row['added'])
            if panel in truth:
                for arm in ('old','compact','filled'):
                    item[arm]=tops(row[arm]).get(truth[panel][mid],0)
            per.append(item);obs.append(item)
        summary=dict(queries=len(obs),raw_slots=sum(r['original_slots'] for r in obs),original_short_rows=sum(r['original_slots']<25 for r in obs),
                     duplicates=sum(r['duplicates'] for r in obs),invalid=sum(r['invalid'] for r in obs),rows_with_duplicates=sum(r['duplicates']>0 for r in obs),
                     original_identities_promoted=sum(r['identities_moved_up'] for r in obs),real_appended_identities=sum(r['filled_vacancies'] for r in obs))
        if panel in truth:
            for arm in ('old','compact','filled'):
                summary[arm]=dict(mrr25=sum(1/r[arm] for r in obs if r[arm])/len(obs),top25=sum(r[arm]>0 for r in obs),
                                  gained_first=sum(r[arm]==1 and r['old']!=1 for r in obs))
        report[panel]=summary
    path=OUT/'slots_audit_rows.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(per[0]));writer.writeheader();writer.writerows(per)
    result=dict(panels=report,scope='Visible 12 molecules measure runtime opportunities only. Historical final lists use pre-neural VT50 as tail material only on NP60/MB110. Other two historical panels measure compaction alone.',
                blind_sha256=sha256(predictions.read_bytes()).hexdigest(),per_query_sha256=sha256(path.read_bytes()).hexdigest())
    (OUT/'slots_audit_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(report,flush=True)
