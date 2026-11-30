"""Package and run the independent structure evaluator on sealed Koushik source rosters."""
import argparse,ast
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
SLUG='enveda-075-independent-two-stock-pipeline'


def evaluate(slug, expected, targets, labels_sha):
    from rdkit import Chem,RDLogger,rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    import csv
    assert rdBase.rdkitVersion=='2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    taut=rdMolStandardize.TautomerEnumerator()
    @lru_cache(maxsize=20000)
    def identity(smiles):
        mol=Chem.MolFromSmiles(smiles)
        if mol is None:return None
        heavy=tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol()!='H').items()))
        Chem.RemoveStereochemistry(mol)
        k=Chem.MolToInchiKey(taut.Canonicalize(mol))[:14]
        return (k,heavy) if len(k)==14 else None
    source,=(x for x in Path('/kaggle/input').rglob('isolates_stock_seal.json') if slug in x.parts)
    raw=source.read_bytes();assert sha256(raw).hexdigest()==expected
    seal=json.loads(raw);assert seal['status']=='sealed' and seal['queries']==2 and seal['spectra']==3
    for file,pin in seal['hashes'].items():
        assert sha256((source.parent/file).read_bytes()).hexdigest()==pin
    cases=json.loads(source.with_name('isolates_source_rosters.json').read_bytes())
    if cases.keys()!=targets.keys():raise ValueError('Independent test identity mismatch')
    source_arms=('main','prefusion','c34','c41','engine2','base_tail','fusion_overflow','p5_generated','p5_base','p5_new_eligible',
                 'isolates_pre_p5','isolates_post_p5','vt_pre_neural','submission_before_vt','koushik_stock','submission')
    result={}
    for q,d in targets.items():
        ref=d['key'],tuple(tuple(v) for v in d['heavy'])
        row=cases[q]; arms={}
        for arm in source_arms:
            ids=[identity(s) for s in row[arm]]
            if arm in ('koushik_stock','submission') and None in ids:raise ValueError('Invalid true output candidate')
            arms[arm]=dict(rows=len(ids),unique=len(set(ids)-{None}),invalid=ids.count(None),true_position=(ids.index(ref)+1) if ref in ids else None)
        inserted=[dict(rank=x['rank'],true=identity(x['smiles'])==ref) for x in row['vt_post_merge_inserted']]
        result[q]=dict(identity=d['name'],metric_key=ref[0],scans=d['scans'],stages=arms,vt_window=row['vt_window'],
                       vt_neural_scores=row['vt_scored_neural'],vt_actual_insertions=inserted,p5_parent_counts={k:len(v) for k,v in row['p5_parents'].items() if isinstance(v,list)})
    summary={}
    for k in ('submission_before_vt','koushik_stock','submission'):
        ranks=[x['stages'][k]['true_position'] for x in result.values()]
        summary[k]=dict(mrr25=sum(1/r for r in ranks if r and r<=25)/len(ranks),first=sum(r==1 for r in ranks),
                        top5=sum(bool(r and r<=5) for r in ranks),top25=sum(bool(r and r<=25) for r in ranks))
    report=dict(status='scored',blind_seal_sha256=expected,scoring_labels_sha256=labels_sha,seal=seal,per_query=result,summary=summary,
                scope='Two preselected public pure isolates with independently published structures. Scores are diagnostics from one masked Koushik run; no unchanged hidden competition score is inferred. P5 generated positions are enumeration positions. VT pre-neural positions are the saved roster before final neural insertion.')
    (Path('/kaggle/working')/'isolates_stock_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


def build(owner,out,version,seal,labels_dir,prior):
    if len(seal)!=64 or version<1:raise ValueError('Completed blind execution and SHA required')
    labels=(labels_dir/'scoring_labels.json').read_bytes();bridge=json.loads((labels_dir/'scoring_seal.json').read_bytes())
    archive=json.loads(prior.read_bytes())
    if sha256(labels).hexdigest()!=bridge['scoring_labels_sha256'] or archive['source_seal_sha256']!=bridge['source_seal_sha256']:
        raise ValueError('Independent truth map differs from frozen curator record')
    held={d['raw_inchikey']:(d['key'],d['heavy']) for d in archive['coverage']['rows']}
    truth={}
    for m,g in json.loads(labels).items():
        k,h=held[g['author_full_inchikey']];truth[m]=dict(name=g['compound'],key=k,heavy=h,scans=len(g['source_spectra']))
    common=run_path(str(HERE.parent/'virtual_np/build.py'))
    raw=Path(__file__).read_text();node,=(v for v in ast.parse(raw).body if getattr(v,'name',None)=='evaluate')
    program=("import json,sys,subprocess\nfrom pathlib import Path\nfrom hashlib import sha256\nfrom collections import Counter\n"
         "from functools import lru_cache\ninputs=Path('/kaggle/input')\n"+common['METRIC_BOOTSTRAP']+'\n'
         +ast.get_source_segment(raw,node)+f'\nevaluate({SLUG!r},{seal!r},{truth!r},{bridge["scoring_labels_sha256"]!r})\n')
    compile(program,SLUG,'exec');out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(program)
    (out/'kernel-metadata.json').write_text(json.dumps(dict(id=owner+'/'+SLUG+'-score',title=SLUG+'-score',language='python',
        kernel_type='script',code_file='run.py',is_private=True,enable_gpu=False,enable_internet=False,
        docker_image=common['IMAGE'],dataset_sources=[common['WHEEL']],kernel_sources=[f'{owner}/{SLUG}/{version}'],competition_sources=[]),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--owner',required=True);ap.add_argument('--version',type=int,required=True)
    ap.add_argument('--seal',required=True)
    for k in ('out','labels-dir','prior'):ap.add_argument('--'+k,required=True,type=Path)
    build(**vars(ap.parse_args()))
