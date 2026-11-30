"""Deidentify the pre-existing WHUF42 panel and package fully separate candidate and scoring jobs."""
import argparse
import gzip
from hashlib import sha256
import hmac
import json
import lzma
from pathlib import Path
from runpy import run_path
import secrets

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];C=run_path(str(HERE.parent/'virtual_np/build.py'))
NATIVE='c46800c6e2251b06d1c634f73336ac8d1afdd2d28be934e6c7f3d4e9742e926d'
CORRECTED='a6cf74e3bcceea14e8c7961009995e0d800038a9e8c52f4bb6dad72db9e93daf'
BINDINGS='4e104bc8040951bdc2932c13ad222965d18d06708c2c1d9039e86a989b419583'
BLIND='enveda-075-whuf42-dimer-supply';OLD='enveda-075-covalent-homodimer-supply'


def freeze(scratch):
    source=(scratch/'original.json').read_bytes();assert sha256(source).hexdigest()==BINDINGS
    rows=json.loads(source);assert len(rows)==42 and len({r['molecule_id'] for r in rows})==42
    key=scratch/'anon.key'
    if not key.exists():
        with key.open('xb') as h:h.write(secrets.token_bytes(32))
    key.chmod(0o600);salt=key.read_bytes();spectra=[];labels={}
    for r in rows:
        mid='w_'+hmac.new(salt,r['molecule_id'].encode(),'sha256').hexdigest()[:22]
        spectra.append(dict(query=mid,adduct=r['adduct'],precursor_mz=r['precursor_mz'],peaks=r['peaks']))
        labels[mid]={k:r[k] for k in ('molecule_id','smiles','author_sample','author_table_level','author_database_id','source_injection','independently_named_nmr','adduct','precursor_mz')}
    (scratch/'whuf_spectra.json').write_text(json.dumps(sorted(spectra,key=lambda r:r['query']),separators=(',',':'),allow_nan=False)+'\n')
    (scratch/'whuf_labels.json').write_text(json.dumps(labels,separators=(',',':'),allow_nan=False)+'\n')


def build(a):
    local=HERE.parent/'dimer_supply/retrieve.py';original=local.read_bytes()
    if sha256(original).hexdigest()!=NATIVE:original=(a.scratch/'retrieve-v1.py').read_bytes()
    assert sha256(original).hexdigest()==NATIVE
    files={'retrieve.py':original};parents=['jiyujia/enveda-075-coconut-2026-full-source/1'];datasets=[C['WHEEL'],C['ASSETS']]
    if a.stage=='blind':
        freeze(a.scratch);slug=BLIND;files['whuf_spectra.xz']=lzma.compress((a.scratch/'whuf_spectra.json').read_bytes(),preset=6);files['blind.py']=(HERE/'blind.py').read_bytes();call="import lzma\n    (tmp/'whuf_spectra.json').write_bytes(lzma.decompress((tmp/'whuf_spectra.xz').read_bytes()))\n    from blind import run\n    run(tmp,out)"
    elif a.stage=='replicate':
        groups=json.loads((a.scratch/'identity_groups_private.json').read_bytes());pair,=(x for x in groups if len(x)==2)
        assert len(groups)==41 and sum(map(len,groups))==42
        group='wr_'+hmac.new((a.scratch/'anon.key').read_bytes(),('/'.join(sorted(pair))).encode(),'sha256').hexdigest()[:22]
        scans=json.loads((a.scratch/'whuf_spectra.json').read_bytes());picked=[{k:v for k,v in r.items() if k!='query'} for r in scans if r['query'] in pair]
        assert len(picked)==2
        mapping=dict(id=group,members=sorted(pair));(a.scratch/'replicate_map.json').write_text(json.dumps(mapping))
        files['pair.xz']=lzma.compress(json.dumps(dict(**mapping,spectra=picked),separators=(',',':'),allow_nan=False).encode(),preset=6)
        files['replicate_only.py']=(HERE/'replicate_only.py').read_bytes();slug='enveda-075-whuf42-dimer-replicate'
        call="import lzma\n    (tmp/'replicate.json').write_bytes(lzma.decompress((tmp/'pair.xz').read_bytes()))\n    from replicate_only import run\n    run(tmp,out)"

    elif a.stage in ('rerank','compare'):
        corrected=local.read_bytes();assert sha256(corrected).hexdigest()==CORRECTED
        assert a.seal and a.replicate_seal
        files['retrieve.py']=corrected
        parents=[f'jiyujia/{BLIND}/1','jiyujia/enveda-075-whuf42-dimer-replicate/1']
        datasets=[C['WHEEL']]
        slug='enveda-075-whuf42-dimer-rescore'
        if a.stage=='rerank':
            files.update({'whuf_spectra.xz':lzma.compress((a.scratch/'whuf_spectra.json').read_bytes(),preset=6),
                          'blind.py':(HERE/'blind.py').read_bytes(),'rerank.py':(HERE/'rerank.py').read_bytes()})
            call=f"import lzma\n    (tmp/'whuf_spectra.json').write_bytes(lzma.decompress((tmp/'whuf_spectra.xz').read_bytes()))\n    from rerank import run\n    run(tmp,out,{a.seal!r},{a.replicate_seal!r})"
        else:
            assert a.revised_seal and len(a.revised_seal)==64
            parents.append('jiyujia/'+slug+'/1');slug+='-score'
            files.update({'score.py':(HERE/'score.py').read_bytes(),'compare.py':(HERE/'compare.py').read_bytes(),
                          'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes(),
                          'whuf_labels.json':(a.scratch/'whuf_labels.json').read_bytes()})
            call=f'from compare import run\n    run(tmp,out,{a.revised_seal!r},{a.seal!r},{a.replicate_seal!r})'
    else:
        if not a.seal or len(a.seal)!=64:raise ValueError('Need the actual WHUF candidate seal')
        assert a.replicate_seal and len(a.replicate_seal)==64
        slug=BLIND+'-score';parents+=[f'jiyujia/{BLIND}/{a.version}','jiyujia/enveda-075-whuf42-dimer-replicate/1'];files['score.py']=(HERE/'score.py').read_bytes();files['whuf_labels.json']=(a.scratch/'whuf_labels.json').read_bytes()
        files['c39_request_cache.py']=(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes()
        if a.original_seal:
            parents+=[f'jiyujia/{OLD}/1'];original_info=json.loads((REPO/'data/references/075-2026-new-natural-products-2026-11-28.json').read_bytes())
            obj=(a.scratch/'novel_bindings.json').read_bytes();assert sha256(obj).hexdigest()==original_info['bindings_sha256'];b={r['molecule_id']:r for r in json.loads(obj)}
            source=REPO/'artifacts/075-frontier/pure-isolates-2026/independent-scoring/scoring_labels.json';assert sha256(source.read_bytes()).hexdigest()=='9b7e1d90bae2c30dd0c77381b5ff31d62098b4a835218827259333c9fc8abc97'
            other={}
            for q,r in json.loads(source.read_bytes()).items():
                scans=[b[k] for k in r['source_spectra'].values()];assert len({z['smiles'] for z in scans})==1
                import statistics
                m=statistics.median(z['precursor_mz']-({'[M+H]+':1.00727646662,'[M-H]-':-1.00727646662}[z['adduct']]) for z in scans)
                other['novel2:'+q]=dict(molecule_id=q,smiles=scans[0]['smiles'],author_sample=r['compound'],measured_neutral=m)
            files['novel_labels.json']=json.dumps(other).encode()
        if a.coverage_seal:parents+=['jiyujia/enveda-075-whuf0304-isolate-coverage/1']
        call=f'from score import run\n    run(tmp,out,{a.seal!r},{a.original_seal!r},{a.coverage_seal!r},{a.replicate_seal!r})'
    packed={n:C['pack'](raw) for n,raw in files.items()};code=f'''import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{C['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='whuf-dimer-') as d:
    tmp=Path(d)
    for n,(encoded,expected) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded));assert hashlib.sha256(raw).hexdigest()==expected
        (tmp/n).write_bytes(raw)
    sys.path.insert(0,d)
    {call}
'''
    compile(code,slug,'exec');a.out.mkdir(exist_ok=True,parents=True);(a.out/'run.py').write_text(code)
    (a.out/'kernel-metadata.json').write_text(json.dumps(dict(id='jiyujia/'+slug,title=slug,kernel_type='script',language='python',code_file='run.py',is_private=True,enable_gpu=False,enable_internet=False,
        competition_sources=[],kernel_sources=parents,dataset_sources=datasets,docker_image=C['IMAGE']),indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['blind','replicate','score','rerank','compare']);cli.add_argument('--scratch',type=Path,required=True);cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--seal');cli.add_argument('--replicate-seal');cli.add_argument('--original-seal');cli.add_argument('--coverage-seal');cli.add_argument('--revised-seal');cli.add_argument('--version',type=int,default=1);build(cli.parse_args())
