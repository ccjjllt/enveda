"""Grade the frozen 57-molecule, non-protonated timsTOF paired prediction."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SELECT='enveda-075-e180-nonprotonated-select'
QUERIES='enveda-075-e180-nonprotonated-blind'
RUN='enveda-075-0511-e18057-confirmation'
SLUG='enveda-075-0511-e18057-score'
LABEL_SHA='d6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552'
ARMS={'before_vt':'submission_before_vt.csv','stock':'koushik_stock.csv','top5':'submission.csv'}


def locate(slug,name,pin):
    path,=[p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    if sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError('Unexpected input for '+name)
    return path


def grade(seal_sha,blind_manifest_sha,consensus=False):
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import rdBase
    from official_identity import identity

    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Unexpected metric runtime')
    seal=json.loads(locate(RUN,'e180_confirm_seal.json',seal_sha).read_bytes())
    frozen=json.loads(locate(QUERIES,'blind_manifest.json',blind_manifest_sha).read_bytes())
    if (seal['status']!='sealed' or seal['molecules']!=57 or seal['blind_manifest_sha256']!=blind_manifest_sha
            or frozen['molecules']!=57 or frozen['spectra']!=201 or not re.fullmatch(r'[0-9a-f]{64}',seal['reference_manifest_sha256'])):
        raise ValueError('Reference or query freeze differs from the prospective comparison')
    rosters={}
    for arm,name in ARMS.items():
        path=locate(RUN,name,seal['files'][name])
        with path.open(newline='') as f:
            lists=list(csv.DictReader(f))
        out={r['molecule_id']:[v.strip() for v in r['smiles'].split(';') if v.strip()] for r in lists}
        if len(out)!=len(lists) or len(out)!=57 or any(not 1<=len(row)<=25 for row in out.values()):
            raise ValueError('Incomplete '+name)
        rosters[arm]=out
    stock,after=rosters['stock'],rosters['top5']
    if any(after[m][5:]!=s[5:] or sorted(after[m][:5])!=sorted(s[:5]) for m,s in stock.items()):
        raise ValueError('Changed roster outside the specified within-formula head permutation')
    if consensus:
        parent=locate(RUN,ARMS['stock'],seal['files'][ARMS['stock']]).parent
        variants,source_info=seal_c41_consensus(parent,stock,after,identity)
        if source_info['status']!='sealed':
            raise ValueError('The real post-C41 source was not available')
        rosters.update(variants)
    scans=pq.read_table(locate(QUERIES,'test.parquet',frozen['files']['test.parquet']),
                        columns=['molecule_id','adduct','collision_energy_ev']).to_pylist()
    by_mid={}
    for r in scans:
        group=by_mid.setdefault(r['molecule_id'],{'adducts':set(),'ce_known':0,'spectra':0})
        group['adducts'].add(r['adduct']);group['ce_known']+=int(bool(r['collision_energy_ev']));group['spectra']+=1
    truth=pq.read_table(locate(SELECT,'labels.parquet',LABEL_SHA)).to_pylist()
    if len(truth)!=57 or len(scans)!=201 or len({r['generic_murcko'] for r in truth})!=57:
        raise ValueError('Unmatched prospective scaffold or spectrum population')
    if not all(set(v)==set(by_mid)=={r['molecule_id'] for r in truth} for v in rosters.values()):
        raise ValueError('Prediction and truth IDs differ')
    rows=[]
    for item in truth:
        mid=item['molecule_id'];target=identity(item['truth_smiles']);summary=by_mid[mid]
        heavy=tuple((str(symbol),int(count)) for symbol,count in json.loads(item['heavy']))
        if target!=(item['truth_key'],heavy) or item['primary_adduct'] not in summary['adducts']:
            raise ValueError('Stored label or primary adduct differs from observed input')
        row=dict(molecule_id=mid,primary_adduct=item['primary_adduct'],observed='|'.join(sorted(summary['adducts'])),
                 scaffold=item['generic_murcko'],nearest_train_tanimoto=item['nearest_train_tanimoto'],
                 spectra=summary['spectra'],ce_known=summary['ce_known'])
        for arm,values in rosters.items():
            row[arm]=next((i for i,s in enumerate(values[mid],1) if identity(s)==target),0)
        rows.append(row)
    def compare(group,old,new):
        oldr=np.array([r[old] for r in group]);newr=np.array([r[new] for r in group]);n=len(group)
        rrs=lambda ranks:np.array([1/i if i else 0. for i in ranks])
        delta=rrs(newr)-rrs(oldr)
        # Each held-out molecule owns a distinct generic scaffold.
        samples=np.random.default_rng(20261128).integers(0,n,size=(5000,n))
        ret=dict(queries=n,base_mrr25=float(rrs(oldr).mean()),mrr25=float(rrs(newr).mean()),
                 delta_mrr25=float(delta.mean()),paired_scaffold_ci95=np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist())
        for cut in (1,5,25):
            a=(oldr>0)&(oldr<=cut);b=(newr>0)&(newr<=cut)
            ret['top'+str(cut)]=dict(before=int(sum(a)),after=int(sum(b)),gained=int(sum(b&~a)),lost=int(sum(a&~b)))
        return ret
    groups={'all':rows}
    for ion in sorted({r['primary_adduct'] for r in rows}):
        groups['primary/'+ion]=[r for r in rows if r['primary_adduct']==ion]
    for ion in sorted({i for r in by_mid.values() for i in r['adducts']}):
        groups['observed/'+ion]=[r for r in rows if ion in by_mid[r['molecule_id']]['adducts']]
    groups['nearest_train_below_0.8']=[r for r in rows if r['nearest_train_tanimoto']<.8]
    result={g:{'top5_vs_stock':compare(sub,'stock','top5'),'stock_vs_before_vt':compare(sub,'before_vt','stock')}
            for g,sub in groups.items() if sub}
    if consensus:
        for name,sub in groups.items():
            if sub:
                result[name]['c41_consensus']=compare(sub,'stock','c41_on_stock')
                result[name]['c41_after_native']=compare(sub,'top5','c41_on_native')
    out=Path('/kaggle/working')
    per=out/'e180_confirm_rows.csv'
    with per.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    doc=dict(status='scored',cases=len(rows),pretrained_exposure=seal['pretrained_exposure'],arms=ARMS,
             source='prospective E180 structures with no recorded protonated spectrum; joint reference-masked comparison',
             labels_sha256=LABEL_SHA,per_query_sha256=sha256(per.read_bytes()).hexdigest(),
             inference_seal_sha256=seal_sha,reference_manifest_sha256=seal['reference_manifest_sha256'],groups=result)
    if consensus:
        doc['c41_consensus_blind']=source_info
    (out/'e180_confirm_result.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(result['all'],flush=True)


def build(out,seal_sha,blind_manifest_sha,blind_version,version=1,consensus=False):
    import ast
    import inspect
    for val in (seal_sha,blind_manifest_sha):
        if not re.fullmatch(r'[0-9a-f]{64}',val):
            raise ValueError('Pin both completed prediction-only archives before grading')
    if min(version,blind_version)<1:
        raise ValueError('Use a completed Kaggle version')
    src=(HERE.parent/'final_slots/audit.py').read_text()
    node,=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='identity']
    identity_code='\n'.join(src.splitlines()[min(d.lineno for d in node.decorator_list)-1:node.end_lineno])
    metric='from collections import Counter\nfrom functools import lru_cache\nfrom rdkit import Chem\nfrom rdkit.Chem.MolStandardize import rdMolStandardize\nTAUTOMER=rdMolStandardize.TautomerEnumerator()\n'+identity_code
    program=(
        'import csv,json,re,sys,subprocess,tempfile\nfrom pathlib import Path\nfrom hashlib import sha256\n'
        "inputs=Path('/kaggle/input')\n"+COMMON['METRIC_BOOTSTRAP']+'\n'
        +f'SELECT={SELECT!r}\nQUERIES={QUERIES!r}\nRUN={RUN!r}\nARMS={ARMS!r}\nLABEL_SHA={LABEL_SHA!r}\n'
        +inspect.getsource(locate)+'\n'+inspect.getsource(grade)+'\n'
        +(run_path(str(HERE.parent/'source_rank_fusion/koushik_consensus.py'))['bundle']() if consensus else '')
        +f"\nwith tempfile.TemporaryDirectory() as tmp:\n    Path(tmp,'official_identity.py').write_text({metric!r})\n    sys.path.insert(0,tmp)\n    grade({seal_sha!r},{blind_manifest_sha!r},consensus={consensus!r})\n")
    compile(program,SLUG,'exec');compile(metric,'official_identity.py','exec')
    out.mkdir(exist_ok=True,parents=True);(out/'run.py').write_text(program)
    deps=[f'jiyujia/{RUN}/{version}',f'jiyujia/{SELECT}/2',f'jiyujia/{QUERIES}/{blind_version}']
    slug='enveda-075-e18057-c41-consensus' if consensus else SLUG
    meta=dict(id='jiyujia/'+slug,title=slug,language='python',kernel_type='script',code_file='run.py',
              is_private=True,enable_internet=False,enable_gpu=False,docker_image=COMMON['IMAGE'],
              dataset_sources=[COMMON['WHEEL']],kernel_sources=deps,competition_sources=[])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seal-sha',required=True)
    p.add_argument('--blind-manifest-sha',required=True);p.add_argument('--version',type=int,default=1)
    p.add_argument('--consensus',action='store_true')
    p.add_argument('--blind-version',type=int,required=True);build(**vars(p.parse_args()))
