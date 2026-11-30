"""Package a label-free original-gate replay or the separately sealed historical scoring worker."""
import argparse
import ast
import base64
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path
import zlib

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
PRIOR=run_path(str(HERE/'build.py'))
SLUG='enveda-075-c43-rrf-gates'
AUDIT_PINS={'NP60':'ec6ea7c00a89e9be686eb14e057b8d5270f9b171c1901755c7ab5c71dc2f8254',
            'MB110':'cfcd696c09f344a32396c6d034a11b262242f08d1ba0941402dadd1ec7248cc5',
            'E180':'9ef65e634bced0ff0f0e82cbd47024631cca01ecc37c8bc54ecd476ad90fa104'}
RANK_SHA='35e06e62bfd8870833c763a1124a62fa53fdfbf21eaec960fa7021f7fa9ec025'
PACKAGE_SHA='99836bf9f3de454e69aea6e4914b9cfff1fbbb134cfa5ca574f035961b0bea05'


def verified(f,h):
    raw=f.read_bytes()
    if sha256(raw).hexdigest()!=h:raise ValueError('Historical input changed: '+f.name)
    return raw


def recover_file(path,name):
    code=verified(path,PACKAGE_SHA);tree=ast.parse(code)
    d,=[ast.literal_eval(n) for n in ast.walk(tree) if isinstance(n,ast.Dict) and any(isinstance(k,ast.Constant) and k.value=='frozen_lists.json' for k in n.keys)]
    payload,expected=d[name];raw=zlib.decompress(base64.b64decode(payload));assert sha256(raw).hexdigest()==expected
    return raw


def package_blind(args):
    raw_lists=recover_file(args.rank_package,'frozen_lists.json'); lists=json.loads(raw_lists)
    prior=json.loads(verified(args.rank_file,RANK_SHA));subset={}
    if set(prior)!=set(AUDIT_PINS):raise ValueError('Previous seal domains differ')
    for domain,rows in prior.items():
        subset[domain]={m:{a:r[a] for a in ('stock','pc','rrf')} for m,r in rows.items()}
    files={'frozen_lists.json':raw_lists,'prior_ranks.json':json.dumps(subset,separators=(',',':')).encode(),
           'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()}
    evidence={}
    paths={'NP60':(args.np_archive,args.np_archive),'MB110':(args.mb_archive,args.mb_audit_dir),'E180':(args.e180_archive,args.e180_archive)}
    for domain,(root,audit_root) in paths.items():
        p=audit_root/'pubchem_promotion_audit.csv';verified(p,AUDIT_PINS[domain]); audit_rows=list(csv.DictReader(p.open()))
        aud={r['molecule_id']:r for r in audit_rows};assert len(audit_rows)==len(aud)
        data=json.loads(verified(root/'e004_candidate_inputs.json',PRIOR['PINS'][domain][1]))['pubchem']
        if data.keys()!=lists[domain].keys() or not set(aud)<=set(data):raise ValueError('C41 or C43 source set mismatch')
        items={}
        for mid,pc in data.items():
            if lists[domain][mid]['pc']!=pc['pc']:raise ValueError('C41 candidate ordering differs')
            key=pc['pc_keys'][0] if pc['pc'] else None
            def finite(x):return float(x) if isinstance(x,(float,int)) and math.isfinite(x) else None
            items[mid]=dict(audit=aud.get(mid),leader=key,evidence=pc.get('promotion_evidence',{}).get(key) if key else None,
                            fz_top=finite(pc.get('fz_top')),best_pool_fz=finite(pc.get('best_pool_fz')))
        evidence[domain]=items
    pins=dict(original_audit_sha256=AUDIT_PINS,prior_frozen_lists_sha256=sha256(raw_lists).hexdigest(),prior_rank_archive_sha256=RANK_SHA,
              original_c41_inputs_sha256={p:v[1] for p,v in PRIOR['PINS'].items()},prior_rank_job='jiyujia/enveda-075-cross-source-rank-fusion/1')
    files['gate_bindings.json']=json.dumps(evidence,separators=(',',':'),allow_nan=False).encode()
    files['gate_source_pins.json']=json.dumps(pins,sort_keys=True).encode();return files


def build(args):
    if args.stage=='blind':
        slug=SLUG;files=package_blind(args);invoke='predict(scratch)';func='predict';metric=COMMON['METRIC_BOOTSTRAP']
        datasets=[COMMON['WHEEL'],'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'];kernels=[]
    else:
        if not args.seal or len(args.seal)!=64:raise ValueError('Provide the actually completed prediction seal SHA')
        slug=SLUG+'-score';files={'prior_query_ranks.csv':verified(args.query_csv,'dace08588eae7c86f14abde91055ef9d66c85b0ce770e69deb8adf89850bafae')}
        prior=args.rank_package or args.out.parent/'enveda-075-cross-source-rank-fusion'/'run.py'
        for name in ('np_labels.parquet','frozen_identity.py','frozen_energy_labels.py','fit.py'):
            files[name]=recover_file(prior,name)
        mb_control=args.mb_control or args.out.parent/'enveda-mb110-sourceaudit'/'candidate_export.json'
        source=verified(mb_control,'b66c164665ca8ea593a743c2616eb9f2df68760ea957d76310df1b14ee5e11ed')
        files['mb_control.json']=json.dumps({'kernel':'jiyujia/enveda-075b-massbank-pipeline/1','candidate_export_sha256':sha256(source).hexdigest(),
                                             'strata':json.loads(source)['by_stored_main_pool_key']}).encode()
        files['gate_grade_strata.py']=(HERE/'gate_grade_strata.py').read_bytes()
        invoke=f'grade_with_strata(scratch,{args.seal!r})';func='grade_with_strata';metric=COMMON['METRIC_BOOTSTRAP']
        datasets=[COMMON['WHEEL'],'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9','aryanawasthiteykik/casmi26-e180-not-in-train/2']
        kernels=[f'jiyujia/{SLUG}/{args.version}','jiyujia/enveda-075b-external-massbank-202611/1',
                 'jiyujia/enveda-075b-e180-d3-reserve-panel/1','jiyujia/enveda-075-e180-full-blind-input/1']
    files['gate.py']=(HERE/'gate.py').read_bytes();payload={n:COMMON['pack'](b) for n,b in files.items()}
    code=f'''import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{metric}
with tempfile.TemporaryDirectory(prefix='c43-gate-') as directory:
    scratch=Path(directory)
    for name,(encoded,expected) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded));assert hashlib.sha256(raw).hexdigest()==expected
        (scratch/name).write_bytes(raw)
    sys.path.insert(0,directory)
    from {'gate' if args.stage=='blind' else 'gate_grade_strata'} import {func}
    {invoke}
'''
    compile(code,slug,'exec');args.out.mkdir(exist_ok=True,parents=True);(args.out/'run.py').write_text(code)
    meta=dict(id='jiyujia/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,
              enable_gpu=False,enable_internet=False,docker_image=COMMON['IMAGE'],dataset_sources=datasets,kernel_sources=kernels,competition_sources=[])
    (args.out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['blind','score']);cli.add_argument('--out',type=Path,required=True)
    for name in ('np-archive','mb-archive','mb-audit-dir','e180-archive','rank-package','rank-file','query-csv','mb-control'):cli.add_argument('--'+name,type=Path)
    cli.add_argument('--version',type=int,default=1);cli.add_argument('--seal');build(cli.parse_args())
