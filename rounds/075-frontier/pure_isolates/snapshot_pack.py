"""Build the private offline anonymous two-query catalog coverage or independently score a bound seal."""
import argparse,base64,json
from hashlib import sha256
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-anonymous-two-snapshot-windows'
EXPECTED='5fac50acc4a3a35ac3a6aff9fce5299bf50186f57c1131035d8c13864dc5a4f5'


def build(stage,out,blind,seal,labels_dir,record):
    if stage=='blind':
        data=blind.read_bytes()
        if sha256(data).hexdigest()!=EXPECTED:raise ValueError('Invalid anonymous input')
        code=("import base64,sys,subprocess\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"
              +COMMON['METRIC_BOOTSTRAP']+'\n'+(HERE/'snapshot_windows.py').read_text()
              +f'\nrun(base64.b64decode({base64.b64encode(data).decode()!r}))\n')
        kernels=['jiyujia/enveda-075-coconut-2026-full-source/1','jiyujia/enveda-075-npmrd-2025-source/1']
        datasets=[COMMON['WHEEL']];slug=SLUG
    else:
        if not seal or len(seal)!=64:raise ValueError('Need actually completed blind seal SHA')
        label_bytes=(labels_dir/'scoring_labels.json').read_bytes();bridge=json.loads((labels_dir/'scoring_seal.json').read_bytes())
        if sha256(label_bytes).hexdigest()!=bridge['scoring_labels_sha256']:raise ValueError('Previous evaluator label seal mismatch')
        historic=json.loads(record.read_bytes())
        if historic['source_seal_sha256']!=bridge['source_seal_sha256'] or historic['coverage']['status']!='COMPLETE':
            raise ValueError('Independent author structural key binding changed')
        normalized={}
        for r in historic['coverage']['rows']:
            ident=(r['key'],r['heavy'],r['mass'],r['outside_tested_current_tiers'])
            if normalized.setdefault(r['raw_inchikey'],ident)!=ident:raise ValueError('Ambiguous historical chemical ID')
        labels={}
        for q,r in json.loads(label_bytes).items():
            k,h,mass,prior=normalized[r['author_full_inchikey']]
            labels[q]=dict(key=k,heavy=h,mass=mass,prior_outside_train_main_pc_vt=prior,formula=r['formula'],paper_identity=r['compound'])
        code=(HERE/'snapshot_score.py').read_text()+f'\nscore({seal!r},{labels!r},{bridge["scoring_labels_sha256"]!r})\n'
        datasets=[];kernels=['jiyujia/'+SLUG+'/1'];slug=SLUG+'-score'
    compile(code,slug,'exec');out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(code)
    (out/'kernel-metadata.json').write_text(json.dumps(dict(id='jiyujia/'+slug,title=slug,code_file='run.py',
       language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,
       docker_image=COMMON['IMAGE'],dataset_sources=datasets,kernel_sources=kernels,competition_sources=[]),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['blind','score']);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--blind',type=Path);ap.add_argument('--seal');ap.add_argument('--labels-dir',type=Path);ap.add_argument('--record',type=Path)
    build(**vars(ap.parse_args()))
