"""Replay the archived PubChem nomination and locate original candidates lost during subsequent fusion."""
from collections import Counter
import csv
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from c39_request_cache import identity_function

PARENTS={'NP60':'enveda-075-np-recall-base','MB110':'enveda-075b-massbank-pipeline',
         'E180':'enveda-075-first-formula-baseline-e180'}
N={'NP60':60,'MB110':110,'E180':121}
PIN={
    ('MB110','pc_lists.json'):'58092dc1f9db483f2681a7f90efb81d8f18fb6254c7982d90ca042d80c6d8f6c',
    ('MB110','submission.csv'):'a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1',
    ('E180','pc_lists.json'):'f9404c9276c1208e82c4dda93329f3fffd8096c8cedf98338feb76776765422f',
    ('E180','e004_candidate_inputs.json'):'7fc3f74d2f88c9952e11b931ef6624e3fd51c374203d1828b691bed94e1a39c7',
    ('E180','submission.csv'):'2675b3cec0607a93b447c4bfbcac256812bc796cf8794b81fc8414c24fe1f55a',
    ('NP60','pc_lists.json'):'d7b28154b1bdf132528300bcf8faa1211984c843d5340ac81191472a452f564b',
}
BLIND='enveda-075-pubchem-merge-replay'
OUT=Path('/kaggle/working')
MB_STAGES={'c48':'submission_reference.csv','c49':'submission_e004_control.csv',
           'c52':'submission_e006_control.csv','c53':'submission_baseline0465.csv',
           'outer_v2':'submission_control_V2.csv','pre_mass_lead':'submission_before_mass_lead.csv',
           'pre_rr8':'submission_before_rr8.csv','pre_n1c':'submission_pre_n1c.csv','pre_apex':'submission_pre_apex_extlib.csv'}
NP_PINS={'baseline_submission.csv': '1fa1a045f8dd19d9ff60184a8a8b04099805be9d9186a41c34717b66cd34ed30', 'e004_candidate_inputs.json': '351cde50db4d8cee1c68b1bd365955e21e18cdff1ca219d8349ca1148739667f', 'frozen_candidate_evidence.parquet': '1980376090633dadfc067f09cea212e941903f58584fdfcd97dfec612bfea063', 'gl_work/gl_in.json': '44f9dbe123ec0e1242a9899460eca60dce69777037b97e37c1a8de583337395b', 'gl_work/gl_out.json': 'cc66cd418bf33292227b430d02ee6fe2f13600926ec970baeb78ce4a729c3f01', 'gl_work/gl_out.json.meta.json': '7e07078db19ae8c1f3806acafdc39b540348eee2812a97ac53a126076012c485', 'ice_work/ice_in.json': '3fbfd6d7c3bf45693525a27e520c52051f49d111388452ff43a795934585ac89', 'ice_work/ice_out.json': 'e483847fbba85e69ce93c0265afec6c2815c2a3a8db8442e1322ae4f036c56f2', 'ice_work/ice_out.json.meta.json': 'd80fdac0bf4e9287e8eea5f9e21c850096b0078dfa4a5be5bb4afd807bd48441', 'pc_lists.json': 'd7b28154b1bdf132528300bcf8faa1211984c843d5340ac81191472a452f564b', 'submission.csv': 'cd23d01c0fd3fe11c8e628ed988d8bb338d9547d53237661a117cf8322c5f1dc'}
KEY=identity_function()


def digest(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def mounted(slug,rel,expected=None):
    parts=Path(rel).parts
    p,=[p for p in Path('/kaggle/input').rglob(parts[-1]) if slug in p.parts and p.parts[-len(parts):]==parts]
    if expected and digest(p)!=expected:raise ValueError('Bad input '+str(p.name))
    return p


def read(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def answers(path):
    return {r['molecule_id']:[s for s in r['smiles'].split(';') if s] for r in read_rows(path)}


@lru_cache(maxsize=30000)
def formula(s):
    m=Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m else None


def rank(order,truth):
    return next((i for i,s in enumerate(order,1) if KEY(s)==truth),0)


def promote(order,nominee):
    ident=KEY(nominee)
    if ident is None or KEY(order[0])==ident:return list(order)
    return ([nominee]+[s for s in order if KEY(s)!=ident])[:len(order)]


def predict(scratch):
    source=mounted('casmi26-v4b-models','chem.py','99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1')
    sys.path.insert(0,str(source.parent.parent))
    from casmi import chem
    panels={};sha={}
    for panel,slug in PARENTS.items():
        names=['submission.csv','e004_candidate_inputs.json','pc_lists.json','frozen_candidate_evidence.parquet',
               'baseline_submission.csv','ice_work/ice_in.json','ice_work/ice_out.json','gl_work/gl_in.json','gl_work/gl_out.json',
               'ice_work/ice_out.json.meta.json','gl_work/gl_out.json.meta.json']
        if panel=='MB110':
            names+=list(MB_STAGES.values())+['pubchem_promotion_audit.csv']
        if panel=='NP60':
            from zipfile import ZipFile
            asset='enveda-075-np60-native-archive'
            archives=[p for p in Path('/kaggle/input').rglob('np60_native_archive.zip') if asset in p.parts]
            if archives:
                archive,=archives;paths={n:scratch/'np_source'/n for n in names}
                with ZipFile(archive) as z:
                    if set(z.namelist())!=set(NP_PINS):raise ValueError('Unexpected NP60 archive members')
                    for n,p in paths.items():
                        p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
            else:
                paths={n:mounted(asset,n) for n in names}
            if set(NP_PINS)!=set(paths) or any(digest(p)!=NP_PINS[n] for n,p in paths.items()):
                raise ValueError('Embedded exact NP60 version differs')
        else:
            paths={n:mounted(slug,n,PIN.get((panel,n))) for n in names}
        sha[panel]={n:digest(p) for n,p in paths.items()}
        final=answers(paths['submission.csv']);merged=answers(paths['baseline_submission.csv'])
        source=read(paths['e004_candidate_inputs.json']);raw=read(paths['pc_lists.json'])
        extra={k:answers(paths[v]) for k,v in MB_STAGES.items()} if panel=='MB110' else {}
        promo={r['molecule_id']:r for r in read_rows(paths['pubchem_promotion_audit.csv'])} if panel=='MB110' else {}
        ledger={}
        for r in pq.read_table(paths['frozen_candidate_evidence.parquet'],columns=['molecule_id','library_max','proxy_gl']).to_pylist():
            mid=r['molecule_id']; val=(r['library_max'],r['proxy_gl'])
            if ledger.setdefault(mid,val)!=val:raise ValueError('Unstable native library evidence')
        if not(len(final)==N[panel] and final.keys()==raw.keys()==source['pubchem'].keys()==merged.keys()==ledger.keys()):
            raise ValueError('Archived query sets differ in '+panel)
        req={};scores={}
        for model in ('ice','gl'):
            rr=read(paths[f'{model}_work/{model}_in.json'])
            req[model]={r['mid']:r for r in rr}
            scores[model]=read(paths[f'{model}_work/{model}_out.json'])
            meta=read(paths[f'{model}_work/{model}_out.json.meta.json'])
            if meta.get('status') not in ('ok','budget') or not str(meta.get('device')).startswith('cuda'):
                raise ValueError('Historical CUDA output unavailable')
        rows={}
        for mid,order in final.items():
            pre=raw[mid]['pc'];post=source['pubchem'][mid]['pc']
            if not order or len(order)>25 or Counter(map(KEY,pre))!=Counter(map(KEY,post)):
                raise ValueError('The C41 score-only reorder changed the PubChem roster')
            row=dict(stock=order,c34=pre,c41=post,c43=source['prefusion'].get(mid,[]),
                     c45=merged[mid],overflow=source['fusion_overflow'].get(mid,[]),
                     e2=source['engine2'].get(mid,{}).get('smiles',[]),library=ledger[mid][0],proxy=ledger[mid][1])
            if panel=='MB110':
                scores_by_key={}; representatives={}
                for j,s in enumerate(row['c43'],1):
                    if not s or s=='CCO':
                        continue
                    k=chem.score_key(s) or s
                    scores_by_key[k]=scores_by_key.get(k,0.)+1/(3.+j)
                    representatives.setdefault(k,s)
                for j,(s,k) in enumerate(zip(row['e2'],source['engine2'][mid]['keys'],strict=True),1):
                    if k:
                        scores_by_key[k]=scores_by_key.get(k,0.)+.6/(3.+j)
                        representatives.setdefault(k,s)
                ordered=[representatives[k] for k in sorted(scores_by_key,key=lambda k:-scores_by_key[k])[:40]]
                row['bare_rrf']=ordered
                row['rrf_members_verified']=Counter(ordered)==Counter(row['c45']+row['overflow'])
                row['later']={k:v[mid] for k,v in extra.items()}
                row['channel_rel']=float(promo[mid]['channel_rel'])
            if not np.isfinite(row['library']):
                raise ValueError('Missing library maximum')
            # The first C41 candidate is nominated before inspecting any evaluation label.
            # Only literal molecules evaluated on the same spectra have comparable forward scores.
            lead=post[0] if post else None
            active=bool(lead and KEY(lead)!=KEY(order[0]) and formula(lead) and formula(lead)==formula(order[0]) and row['library']<.9)
            item={m:req[m].get(mid,{}) for m in ('ice','gl')}
            same=bool(item['ice'].get('spectra')) and item['ice'].get('spectra')==item['gl'].get('spectra')
            comp={}
            if active and same and not row['proxy']:
                for model,request in item.items():
                    candidates=request['cands'];values=scores[model].get(mid,{})
                    pair=[values.get(s) if s in candidates else None for s in (order[0],lead)]
                    if all(isinstance(v,(int,float)) and np.isfinite(v) for v in pair):
                        comp[model]=pair
            wins=len(comp)==2 and all(b>a for a,b in comp.values())
            row.update(matched_spectrum=same,eligible=active,comparison=comp,won=bool(wins),
                       conditional=promote(order,lead) if wins else order,
                       no_physical_gate=promote(order,lead) if active else order)
            rows[mid]=row
        panels[panel]=rows
    path=OUT/'pubchem_merge_ranks.json';path.write_text(json.dumps(panels,separators=(',',':'),allow_nan=False)+'\n')
    seal=dict(status='sealed',output_sha256=digest(path),inputs=sha,
              decision='At most one C41 PubChem leader moves to first. Weak library <.90, same formula, strict wins on both forward models using literal candidates and identical nonempty spectrum observations. Other candidates retain relative order.',
              scope='Historical archives only. Three chronological snapshots are C43 prefusion, C45 postmerge before later overlays, final. Parallel routes and overflow are diagnostics.')
    (OUT/'pubchem_merge_seal.json').write_text(json.dumps(seal,indent=2)+'\n')


def truth_for(panel,scratch):
    if panel in ('NP60','MB110'):
        p=(scratch/'np.parquet' if panel=='NP60' else mounted('enveda-075b-external-massbank-202611','labels.parquet',
             '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'))
        return {r['molecule_id']:KEY(r['truth_smiles']) for r in pq.read_table(p,columns=['molecule_id','truth_smiles']).to_pylist()}
    from e180_labels import blind_labels
    reserve='enveda-075b-e180-d3-reserve-panel'
    original=mounted(reserve,'e180_scan_pipeline_queries_ce.parquet','6b30f38cc7172d8895599502e461546471a368c99b230c27d65147517dcb692d')
    blind=mounted('enveda-075-e180-full-blind-input','test.parquet','6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b')
    panel_table=mounted(reserve,'e180_fresh_d3_panel.parquet','0d493e7127bbc0424c8de121f18ce193b5fe7884d1d6484a5888c2a571409e9a')
    index=blind_labels(blind,original).to_dict()
    metadata={r['query']:r for r in pq.read_table(panel_table).to_pylist()}
    compact=pq.read_table(mounted('casmi26-e180-not-in-train','e180_not_in_train.parquet'),columns=['smiles','ik14'])
    truth={}
    for mid,k in index.items():
        item=metadata[k];r=compact.slice(item['selected_compact_row'],1).to_pylist()[0];ident=KEY(r['smiles'])
        if ident is None or ident[0]!=k or item['raw_key']!=r['ik14']:raise ValueError('Historical E180 label changed')
        truth[mid]=ident
    return truth


def grade(scratch):
    seal=read(mounted(BLIND,'pubchem_merge_seal.json'))
    data=read(mounted(BLIND,'pubchem_merge_ranks.json',seal['output_sha256']))
    arms=('stock','conditional','no_physical_gate','c34','c41','c43','c45','overflow','e2')
    stats={};per=[]
    for panel,cases in data.items():
        truth=truth_for(panel,scratch)
        if truth.keys()!=cases.keys() or len(truth)!=N[panel]:raise ValueError('Unexpected evaluation population')
        obs=[]
        for mid,case in cases.items():
            key=truth[mid]; row=dict(panel=panel,molecule_id=mid,eligible=case['eligible'],paired=len(case['comparison'])==2,
                                     changed=case['won'],library=case['library'])
            row.update({arm:rank(case[arm],key) for arm in arms})
            if panel=='MB110':
                row['bare_rrf']=rank(case['bare_rrf'],key)
                row['rrf_members_verified']=case['rrf_members_verified']
                row['channel_rel']=case['channel_rel']
                row.update({name:rank(order,key) for name,order in case['later'].items()})
            row['missing_after_pc25']=bool(row['c34'] and not row['stock'])
            if row['missing_after_pc25']:
                if not row['c41']:raise ValueError('C41 lost a C34 head identity')
                if not row['c43'] and not row['c45']:where='not admitted to C43 and still absent at C45'
                elif row['c43'] and not row['c45']:where='lost between prefusion and C45 final cut'
                elif row['c45']:where='present at C45 then lost in later stages'
                else:where='absent at C43; later source status unknown'
                if panel=='MB110':
                    chain=['c41','c43','c45',*case['later'],'stock']
                    row['transitions']=';'.join(a+'->'+b+(' dropped' if row[a] else ' returned') for a,b in zip(chain,chain[1:]) if bool(row[a])!=bool(row[b]))
                row['attribution']=where
            else:row['attribution']=''
            obs.append(row);per.append(row)
        rr=lambda r:1/r if 0<r<=25 else 0.
        def metrics(arm):
            diff=[rr(r[arm])-rr(r['stock']) for r in obs]
            return dict(mrr25=sum(rr(r[arm]) for r in obs)/len(obs),delta_vs_stock=sum(diff)/len(obs),
                        first=sum(r[arm]==1 for r in obs),gained_first=sum(r[arm]==1 and r['stock']!=1 for r in obs),
                        lost_first=sum(r[arm]!=1 and r['stock']==1 for r in obs),top25=sum(0<r[arm]<=25 for r in obs))
        stats[panel]=dict(queries=len(obs),eligible=sum(r['eligible'] for r in obs),paired=sum(r['paired'] for r in obs),
            changes=sum(r['changed'] for r in obs),metrics={a:metrics(a) for a in arms if a not in ('overflow','e2')},
            pc_original25_missed_final=[{k:r[k] for k in ('molecule_id','c34','c41','c43','c45','e2','overflow','attribution')} for r in obs if r['missing_after_pc25']])
        if panel=='MB110':
            stats[panel]['bare_rrf_verified']=sum(r['rrf_members_verified'] for r in obs)
            stats[panel]['six_full_trace']=[{k:r[k] for k in ('molecule_id','c34','c41','c43','bare_rrf','rrf_members_verified','c45','overflow',*MB_STAGES,'stock','channel_rel','transitions')} for r in obs if r['missing_after_pc25']]
    expected=0.3368516738288762
    if abs(stats['MB110']['metrics']['stock']['mrr25']-expected)>1e-12 or len(stats['MB110']['pc_original25_missed_final'])!=6:
        raise ValueError('MassBank original union or historical final differs')
    path=OUT/'pubchem_merge_rows.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in per for k in row)));writer.writeheader();writer.writerows(per)
    result=dict(status='scored',panels=stats,per_query_sha256=digest(path),blind_sha256=seal['output_sha256'])
    (OUT/'pubchem_merge_result.json').write_text(json.dumps(result,indent=2)+'\n')


def run(stage,scratch):
    if rdBase.rdkitVersion!='2026.03.3':raise ValueError('Unexpected chemistry runtime')
    RDLogger.DisableLog('rdApp.*')
    if stage=='blind':predict(scratch)
    else:grade(scratch)
