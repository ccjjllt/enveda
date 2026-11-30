"""Add diagnostics and the fixed 1/2/3/4 MIST conditioning arm to the exact sealed original pilot."""
import argparse,base64,json,zlib
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).resolve().parent
def build(original,out):
    source=(original/'run.py').read_bytes()
    if sha256(source).hexdigest()!='f65c48bf178986c32396d98d6db0064b2ca80def0a5420b7750cb6e4e13822ff':raise ValueError('Initial four-query runner changed')
    run=(HERE/'compare.py').read_bytes();blob=base64.b64encode(zlib.compress(run,9))
    marker=b"    subprocess.run([sys.executable,str(tmp/'run_t4.py')],env=env,check=True)"
    if source.count(marker)!=1:raise ValueError('Unknown original entry')
    launch=b"    x=zlib.decompress(base64.b64decode("+repr(blob).encode()+b"))\n    assert hashlib.sha256(x).hexdigest()=="+repr(sha256(run).hexdigest()).encode()+b"\n    (tmp/'compare.py').write_bytes(x)\n"+marker.replace(b"run_t4.py",b"compare.py")
    text=source.replace(marker,launch);compile(text,'paired-conditions','exec')
    out.mkdir(parents=True,exist_ok=True);(out/'run.py').write_bytes(text)
    m=json.loads((original/'kernel-metadata.json').read_bytes());slug='enveda-whuf-four-marlin-paired';m.update(id='zhuating/'+slug,title=slug)
    (out/'kernel-metadata.json').write_text(json.dumps(m,indent=2)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('original',type=Path);a.add_argument('out',type=Path);x=a.parse_args();build(x.original,x.out)
