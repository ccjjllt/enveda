"""Pack one label-free VT0 window/first-50 stage or an independent scoring stage on Kaggle CPU."""
import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import coverage as experiment
from runpy import run_path
common=run_path(str(HERE.parent/'virtual_np/build.py'))
pack=common['pack']
STAGES=('window','rank','raw-score','rank-score')
OUTPUTS={'window':'vt0_window_seal.json','rank':'vt0_rank_seal.json','raw-score':'vt0_raw_metrics.json'}
IMAGE='gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
DEFAULT_SOURCE=Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb')
NPDIR=Path('/private/tmp/enveda-075-retrieval-pilot-panel')


def build(args):
    stage=args.stage
    # Use a unique module name in the kernel to avoid collisions with the coverage.py tool.
    bundled={'vt0_audit.py':pack((HERE/'coverage.py').read_bytes())}
    pins=dict(args.dep or [])
    kernels=[]
    datasets=[common['WHEEL']]
    if stage in ('window','rank'):
        book=json.loads(experiment.verify(args.source,experiment.SOURCE_SHA).read_bytes())
        code=''.join(book['cells'][23]['source'])
        value,=[node.value for node in ast.parse(code).body if isinstance(node,ast.Assign)
                and getattr(node.targets[0],'id',None)=='_VT_FILES']
        for file,data in ast.literal_eval(value).items():
            if stage=='rank' or file=='vt_core.py':
                raw=base64.b64decode(data,validate=True)
                if stage=='rank' and file=='vt_core.py':
                    anchor=b"        seen = set()\n        for o in np.argsort(-s, kind='stable'):"
                    if raw.count(anchor)!=1:
                        raise ValueError('Missing native pre-truncation score boundary')
                    record=(b"        from hashlib import sha256 as audit_hash\n"
                            b"        audit_name = audit_hash(str(mid).encode()).hexdigest() + '.npz'\n"
                            b"        np.savez_compressed(os.path.join(os.environ['VT0_AUDIT_DIR'], audit_name), "
                            b"fz=fz, combined=s, start=parts[0][1])\n")
                    raw=raw.replace(anchor,record+anchor)
                bundled[file]=pack(raw)
        datasets.extend([experiment.LIBRARY,experiment.VT])
    else:
        bundled['c39_request_cache.py']=pack((HERE.parent/'virtual_np/c39_request_cache.py').read_bytes())
        bundled['np_labels.parquet']=pack(experiment.verify(args.np_labels,experiment.LABEL_SHA['np60']).read_bytes())
        kernels.extend(['jiyujia/enveda-075b-external-massbank-202611/1',
                        'jiyujia/enveda-075-final-native-outsider-np60-score/1','jiyujia/enveda-075-mb110-depth50-score/1'])
    def dep(name):
        ref,expected=pins[name].split('@')
        slug=experiment.BASE+'-'+name
        if not ref.startswith('jiyujia/'+slug+'/') or len(expected)!=64:
            raise ValueError('Expected versioned Kaggle notebook and output SHA')
        kernels.append(ref)
        return f'{slug!r},{expected!r}'
    if stage=='window':
        for panel,path in [('np60',args.np_queries),('mb110',args.mb_queries)]:
            bundled[panel+'.parquet']=pack(experiment.verify(path,experiment.QUERY_SHA[panel]).read_bytes())
        invoke='window(inputs,tmp,out)'
    elif stage=='rank':
        datasets.extend([experiment.LP,'dmitriigluzdov/casmi26-fold-safe-fpnet'])
        invoke=f"rank50(inputs,tmp,out,{dep('window')})"
    elif stage=='raw-score':
        invoke=f"score_window(inputs,tmp,out,{dep('window')})"
    else:
        invoke=f"score_rank(inputs,tmp,out,{dep('rank')},{dep('raw-score')})"
    script=f'''import base64, hashlib, subprocess, sys, tempfile, zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{common["METRIC_BOOTSTRAP"]}
with tempfile.TemporaryDirectory(prefix='vt0-coverage-') as d:
    tmp=Path(d)
    for name,(blob,expected) in {bundled!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if hashlib.sha256(raw).hexdigest()!=expected: raise ValueError('Changed payload: '+name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    from vt0_audit import window,rank50,score_window,score_rank
    {invoke}
'''
    slug=experiment.BASE+'-'+stage
    compile(script,slug,'exec')
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'run.py').write_text(script)
    meta=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=IMAGE,kernel_sources=kernels,
              dataset_sources=datasets,competition_sources=[])
    (args.out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(sha256(script.encode()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=STAGES)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    cli.add_argument('--np-queries',type=Path,default=NPDIR/'blind/test.parquet')
    cli.add_argument('--mb-queries',type=Path,default=Path('/private/tmp/enveda-1128-mb110-fr/pipeline_queries.parquet'))
    cli.add_argument('--np-labels',type=Path,default=NPDIR/'private/labels.parquet')
    cli.add_argument('--dep',nargs=2,action='append',metavar=('STAGE','OWNER/NOTEBOOK/VERSION@SHA256'))
    build(cli.parse_args())
