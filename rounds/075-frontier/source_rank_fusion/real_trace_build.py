"""Package the paired Koushik trace on the account that owns the completed GPU archive."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CFG={
 'mb110':('ccjjllt','dd3d755feb675e485acd8c61cf56e0683c65a50b696a9d891a0438ff6903472a',Path('/private/tmp/enveda-koushik-mb110-blind-staging/private/score_labels.parquet'),'0511-mb110-native-top5'),
 'np60':('jiyujia','ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa',Path('/private/tmp/enveda-075-retrieval-pilot-panel/private/labels.parquet'),'0511-np60-native-top5'),
 'class1':('jiyujia','ded91fc71d012829020ca30b61f4d741eeea1ef615560f749088fd58bee3b083',Path('/private/tmp/enveda-koushik-class1-blind-staging/private/score_labels.parquet'),'0511-class1-guard'),
 'e18057':('jiyujia','d6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552',None,'0511-e18057-confirmation')}


def functions(path,names):
    raw=path.read_text();lines=raw.splitlines(keepends=True)
    nodes={v.name:v for v in ast.parse(raw).body if isinstance(v,ast.FunctionDef)}
    def body(name):
        n=nodes[name];first=min([n.lineno]+[d.lineno for d in n.decorator_list])
        return ''.join(lines[first-1:n.end_lineno])
    return '\n\n'.join(body(k) for k in names)


def build(cohort,out,seal_sha,version=1):
    h=run_path(str(HERE.parent/'virtual_np/build.py'))
    owner,label_sha,label,reference=CFG[cohort]
    slug='enveda-075-'+cohort+'-real-stage-replay'
    gpu='enveda-075-0511-e18057-confirmation' if cohort=='e18057' else 'enveda-075-0511-'+cohort+'-native-top5'
    data={'real_trace.py':(HERE/'real_trace.py').read_bytes(),
          'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()}
    data['allocations.py']=('\n\n'.join([
        functions(HERE/'protected_tail.py',['last_five_new']),
        functions(HERE/'pc_positions.py',['consensus_allocation']),
        functions(HERE/'expanded_consensus.py',['expanded_consensus'])])).encode()
    phys=HERE.parent/'virtual_np/final_native_top5.py'
    source=(HERE.parent/'final_native_top5_production/route.source')
    prelude='from collections import Counter,defaultdict\nfrom hashlib import sha256\nfrom functools import lru_cache\nimport math,json\nfrom pathlib import Path\nfrom rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula\n'
    data['native.py']=(prelude+functions(phys,['hash_value','formula','native_evidence','permutation'])+'\n'+functions(source,['load_native_lane'])).encode()
    if label is not None:
        labels=label.read_bytes()
        if sha256(labels).hexdigest()!=label_sha:raise ValueError('Unexpected source labels')
        data['labels.parquet']=labels
    receipt=json.loads((ROOT/('data/references/075-'+reference+'-2026-11-28.json')).read_bytes())
    if receipt.get('result') and cohort!='e18057':
        result=receipt['result']
        if result['seal_sha256']!=seal_sha:raise ValueError('Real GPU seal differs')
        data['fixed_controls.json']=json.dumps([{k:r[k] for k in ('molecule_id','stock','rerank','tail_stock','c41_on_stock')} for r in result['per_query']]).encode()
    if cohort=='mb110':
        history=(ROOT/'data/references/075-pubchem-fusion-2026-11-28.csv').read_bytes()
        if sha256(history).hexdigest()!='190a719cbca0397d89201ec12371905beb65150b180326c18cacea78aa3b7cde':raise ValueError('Different historical chemistry control')
        data['historical_rows.csv']=history
    for name,b in data.items():
        if name.endswith('.py'):compile(b,name,'exec')
    bundle={name:h['pack'](b) for name,b in data.items()}
    entry=f"""import base64,sys,subprocess,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
{h['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory() as d:
    tmp=Path(d)
    for name,(s,pin) in {bundle!r}.items():
        raw=zlib.decompress(base64.b64decode(s))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    from real_trace import evaluate
    evaluate(tmp,Path('/kaggle/working'),{cohort!r},{gpu!r},{seal_sha!r})
"""
    compile(entry,slug,'exec');out.mkdir(parents=True,exist_ok=True);(out/'run.py').write_text(entry)
    kernel_sources=[owner+'/'+gpu+'/'+str(version)]
    if cohort=='e18057':kernel_sources.append('jiyujia/enveda-075-e180-nonprotonated-select/2')
    options=dict(id=owner+'/'+slug,title=slug,language='python',code_file='run.py',kernel_type='script',
            enable_gpu=False,enable_internet=False,is_private=True,dataset_sources=[h['WHEEL']],competition_sources=[],
            kernel_sources=kernel_sources,docker_image=h['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(options,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',choices=CFG,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seal-sha',required=True);p.add_argument('--version',type=int,default=1)
    build(**vars(p.parse_args()))
