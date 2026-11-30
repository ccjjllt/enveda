import argparse,ast,base64,json,secrets,zlib
from hashlib import sha256
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
def build(out,quant,previous):
    helper=run_path(str(HERE.parent/'pure_isolates/build_positive.py'))['code_subset']
    common=run_path(str(HERE/'build_assets.py'))
    files={'curate.py':(HERE/'curate.py').read_bytes(),'alias_key.bin':secrets.token_bytes(32),
           'metric_keys.py':helper(HERE.parent/'virtual_np/c39_request_cache.py',{'identity_function'}),
           'source_io.py':helper(HERE.parent/'pure_isolates/source.py',{'download','scans','checksum'})}
    public=quant.read_bytes()
    assert sha256(public).hexdigest()=='a68d34300d1c5732d87807ab6223a069d645b3a7419a31a3b424bc637157268a'
    files['verified_public_std_quant.csv']=public
    if previous:
        old=next(ast.literal_eval(n) for n in ast.walk(ast.parse(previous.read_text())) if isinstance(n,ast.Dict) and any(isinstance(k,ast.Constant) and k.value=='alias_key.bin' for k in n.keys))
        encoded,expect=old['alias_key.bin'];raw=zlib.decompress(base64.b64decode(encoded))
        assert sha256(raw).hexdigest()==expect;files['alias_key.bin']=raw
    blobs={k:(base64.b64encode(zlib.compress(data,9)).decode(),sha256(data).hexdigest()) for k,data in files.items()}
    src=f'''import base64,hashlib,json,os,sys,subprocess,tempfile,zlib
from pathlib import Path
with tempfile.TemporaryDirectory() as d:
    tmp=Path(d)
    assert sys.version_info[:2]==(3,12)
    subprocess.run([sys.executable,'-m','pip','download','--disable-pip-version-check','--no-deps','--only-binary',':all:','-d',d,'rdkit==2026.3.3'],check=True)
    w,=tmp.glob('rdkit*.whl')
    assert hashlib.sha256(w.read_bytes()).hexdigest()=='c69a40ad52a2489cf592d55b41f5f6fa482f028341c038f3ed7d6b46834d1d3d'
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-index','--no-deps','--target',str(tmp/'site'),str(w)],check=True)
    for name,(data,expected) in {blobs!r}.items():
        raw=zlib.decompress(base64.b64decode(data));assert hashlib.sha256(raw).hexdigest()==expected
        (tmp/name).write_bytes(raw)
    sys.path[:0]=[d,str(tmp/'site')]
    from curate import curate
    curate(tmp,Path('/kaggle/working'))
'''
    out.mkdir(exist_ok=True,parents=True)
    (out/'run.py').write_text(src)
    slug='enveda-whuf-author-four-curate'
    meta=dict(id='zhuating/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=True,
              dataset_sources=[],kernel_sources=[],competition_sources=[],docker_image=common['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    compile(src,slug,'exec')
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('out',type=Path);c.add_argument('quant',type=Path);c.add_argument('--previous',type=Path);x=c.parse_args();build(x.out,x.quant,x.previous)
