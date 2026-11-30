"""Publish the two already-frozen query files as a private notebook output, then mount them by SHA."""
import argparse,ast,base64,copy,hashlib,json,zlib
from pathlib import Path

BRIDGE='enveda-075-class1-query-only'
OWNER='ccjjllt'
SOURCE='enveda-075-class1-guard-input'
STOCK='enveda-075-0511-class1-native-top5'
PREVIOUS='ebe7bd105fa8b2be5102d9ec58701ffbd44afbda0ae6145b9c2b2e9fbd68fd49'
FILES={'test.parquet':('class1_anonymous_queries.parquet','aef188a4c89e5c0ec4dea361f793557edd51950fdbbbf33823b727fc5429f09c'),
       'sample_submission.csv':('class1_anonymous_ids.csv','27360320e3baf83237eea6549cdc8e8d013c6d2fbb45d94217632ace38edb760')}


def bridge(out):
    program="""from pathlib import Path
from hashlib import sha256
import csv,json
import pyarrow.parquet as pq
inp=Path('/kaggle/input');out=Path('/kaggle/working')
"""+f'src={SOURCE!r};expected={FILES!r}\n'+"""
for old,(name,h) in expected.items():
    p,=(q for q in inp.rglob(old) if src in q.parts)
    raw=p.read_bytes();assert sha256(raw).hexdigest()==h
    if old.endswith('parquet'):
        q=pq.read_table(p)
        assert q.num_rows==184 and len(set(q['molecule_id'].to_pylist()))==48
        assert set(q.column_names)=={'molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities',
            'adduct','ionization_mode','precursor_mz','base_peak_intensity','collision_energy_orig',
            'collision_energy_orig_units','collision_energy_ev','instrument_type'}
    else:
        with p.open(newline='') as f:r=list(csv.DictReader(f))
        assert len(r)==48 and len({row['molecule_id'] for row in r})==48 and all(row['smiles']=='CCO' for row in r)
    (out/name).write_bytes(raw)
print({name:sha256((out/name).read_bytes()).hexdigest() for name,h in expected.values()},flush=True)
"""
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(program)
    (out/'kernel-metadata.json').write_text(json.dumps(dict(id=OWNER+'/'+BRIDGE,title=BRIDGE,code_file='run.py',
        language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,
        dataset_sources=[],kernel_sources=[OWNER+'/'+SOURCE+'/1'],competition_sources=[]),indent=2)+'\n')


def gpu(original,out,owner):
    meta=json.loads((original/'kernel-metadata.json').read_bytes())
    if meta['id']!=OWNER+'/'+STOCK or not meta['is_private']:raise ValueError('Wrong class1 package')
    raw=(original/meta['code_file']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PREVIOUS:raise ValueError('Changed frozen 48-query notebook')
    book=json.loads(raw);old=copy.deepcopy(book)
    code=''.join(book['cells'][1]['source']);tree=ast.parse(code)
    n,=(n for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='_four_blobs')
    blobs=ast.literal_eval(n.value)
    if set(blobs)!={'test.parquet','sample_submission.csv','mask.json','four_reference_mask.py'}:raise ValueError('Changed blind input schema')
    for k,(_,h) in FILES.items():
        data,prior=blobs.pop(k)
        if prior!=h or hashlib.sha256(zlib.decompress(base64.b85decode(data))).hexdigest()!=h:raise ValueError('Changed original inline query bytes')
    code=code.replace(ast.get_source_segment(code,n),'_four_blobs = '+repr(blobs),1)
    anchor="_four_raw, = {p.resolve() for p in Path('/kaggle/input').rglob('train.parquet')"
    if code.count(anchor)!=1:raise ValueError('Unexpected destination for blinded query files')
    prefix=f"""
for _old,(_file,_sha) in {FILES!r}.items():
    _query_source, = (p for p in Path('/kaggle/input').rglob(_file) if {BRIDGE!r} in p.parts)
    _query_bytes = _query_source.read_bytes()
    if hashlib.sha256(_query_bytes).hexdigest()!=_sha:
        raise ValueError('Changed isolated class1 input: '+_file)
    (_four_root/_old).write_bytes(_query_bytes)
"""
    code=code.replace(anchor,prefix+'\n'+anchor,1)
    compile(code,'class1 masked Koushik input','exec')
    book['cells'][1]['source']=code.splitlines(keepends=True)
    if [i for i,(a,b) in enumerate(zip(old['cells'],book['cells'])) if a!=b]!=[1]:raise ValueError('Non-input code changed')
    meta['id']=owner+'/'+STOCK
    meta['kernel_sources'].append(owner+'/'+BRIDGE+'/1')
    if any('/'+SOURCE+'/' in s for s in meta['kernel_sources']):raise ValueError('A scoring file would be mounted on the GPU')
    out.mkdir(parents=True,exist_ok=True)
    result=(json.dumps(book,ensure_ascii=False,separators=(',',':'))+'\n').encode()
    if len(result)>=1000000:raise ValueError('Kaggle source size limit')
    (out/meta['code_file']).write_bytes(result);(out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(len(raw),len(result),hashlib.sha256(result).hexdigest())



def standalone(out,blind,owner):
    # This account receives authenticated public/competition-derived anonymous query bytes only.
    # No cross-account private predecessor, labels, source names, or raw identity mapping is attached.
    bridge(out)
    p=out/'run.py';code=p.read_text()
    old="    p,=(q for q in inp.rglob(old) if src in q.parts)\n    raw=p.read_bytes();assert sha256(raw).hexdigest()==h"
    if code.count(old)!=1:raise ValueError('Unexpected query extraction code')
    blobs={}
    for old_name,(_,h) in FILES.items():
        raw=(blind/old_name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('Frozen anonymous bytes differ')
        blobs[old_name]=base64.b64encode(zlib.compress(raw,9)).decode()
    code=code.replace('for old,(name,h) in expected.items():',"import zlib,base64,tempfile\nblobs="+repr(blobs)+"\n"
                      +"scratch=tempfile.TemporaryDirectory(prefix='class1-query-only-')\nfor old,(name,h) in expected.items():",1)
    code=code.replace(old,"    raw=zlib.decompress(base64.b64decode(blobs.pop(old)));assert sha256(raw).hexdigest()==h\n"
                      +"    p=Path(scratch.name)/old;p.write_bytes(raw)")
    compile(code,'class1 anonymous standalone','exec')
    if len(code.encode())>=1000000:raise ValueError('Blind CPU source too large')
    p.write_text(code)
    f=out/'kernel-metadata.json';meta=json.loads(f.read_bytes());meta.update(id=owner+'/'+BRIDGE,kernel_sources=[]);f.write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('bridge','standalone','gpu'));ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--original',type=Path);ap.add_argument('--blind',type=Path);ap.add_argument('--owner',default='jiyujia');a=ap.parse_args()
    if a.stage=='bridge':bridge(a.out)
    elif a.stage=='standalone':standalone(a.out,a.blind,a.owner)
    else:gpu(a.original,a.out,a.owner)
