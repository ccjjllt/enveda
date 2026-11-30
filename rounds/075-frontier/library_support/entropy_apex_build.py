"""Extract exact C15 query, external bank, copy filtering, and cosine implementations from the prepared Class 1 kernel."""
import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import textwrap
import zlib

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-class1-apex-entropy'
NOTEBOOK_SHA='ebe7bd105fa8b2be5102d9ec58701ffbd44afbda0ae6145b9c2b2e9fbd68fd49'
CELL_SHA='fa6566f2aed79f98821f71a1212678c0fb2812db070e2787be1e61a35ba1654c'
PINS={'ext_meta.parquet':'617e14729dfb7eeca9ea4c4f27d4d7616b280d218ea281ba139ec09bbeb04de6','ext_mz.npy':'ff0e5fd070320793721b3c2457e9f4e76ad42115f5d53730195021671b7be481',
      'ext_in.npy':'a47fe1d8f270d73eae9ca2d3e59eb618d55a8c1a3801ea1b7abd797c2caa61eb','spectra.parquet':'6ebb46b32ddd344d988c3bdb90e7160d4ce46e6d0b900a1217607aa2234c9477'}


def compiled_source(s):
    q=s[s.index('    # Pre-parse query spectra'):s.index('    # Read existing pipeline library confidence')]
    neutral=s[s.index('    _ADD ='):s.index('    def _ext_key(s):')]
    ref=s[s.index('    # Find external library sources'):s.index("    (Path(work)/'class1_apex_reference_counts.json')")]
    # Append provenance after the original seven tuple positions. Saved material and matching order stay identical.
    edits={
     '    refs = []':"    stats={}\n    provenance=lambda v: isinstance(v,str) and _four_mask.norm(v) not in { _four_mask.norm(x) for x in _four_mask.UNKNOWN }\n    refs = []",
     '            for idx, row in meta_df.iterrows():':"            stats['A_meta_columns']=list(meta_df.columns)\n            for idx, row in meta_df.iterrows():",
     'refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm))':"refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm, 'A', int(idx),provenance(row.get('source_library')) and provenance(row.get('instrument_type'))))",
     '            for row in mb_df.itertuples(index=False):':'            for _index,row in zip(mb_df.index,mb_df.itertuples(index=False)):',
     "refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))":"refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm, 'B',int(_index),(provenance(row.source_institution) or provenance(row.authors)) and provenance(row.instrument_type)))",
     "print(f'[apex-extlib] Source A loading error: {e}')":"raise RuntimeError('Cannot exactly reproduce source A') from e",
     "print(f'[apex-extlib] Source B loading error: {e}')":"raise RuntimeError('Cannot exactly reproduce source B') from e"}
    for a,b in edits.items():
        if ref.count(a)!=1:raise ValueError('Unexpected C15 source at '+a)
        ref=ref.replace(a,b)
    cosine=textwrap.dedent(s[s.index('    def calc_cosine'):s.index('    TAU =')])
    code=("from pathlib import Path\nimport glob,os\nimport numpy as np,pandas as pd\nimport four_reference_mask as _four_mask\n"+
          'def queries_and_mass(te):\n'+q+neutral+'    return queries,_ext_mass_ok\n\n'+
          "def references(inp='/kaggle/input'):\n"+ref+"    stats.update(A_retained=sum(r[7]=='A' for r in refs),B_retained=sum(r[7]=='B' for r in refs))\n    return refs,stats\n\n"+cosine)
    compile(code,'apex_source.py','exec');return code


def build(args):
    original=args.notebook.read_bytes();assert sha256(original).hexdigest()==NOTEBOOK_SHA
    book=json.loads(original);setup=''.join(book['cells'][1]['source']);apex=''.join(book['cells'][15]['source']);assert sha256(apex.encode()).hexdigest()==CELL_SHA
    data=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='_four_blobs')
    payload={}
    for n in ('test.parquet','mask.json','four_reference_mask.py'):
        raw=zlib.decompress(base64.b85decode(data[n][0]));assert sha256(raw).hexdigest()==data[n][1]
        if n=='four_reference_mask.py':
            assert data[n][1]=='98f7382752cfa84a0954f420307b6ad200b648363587866f692b535e5312712f'
            path="PANEL = Path('/tmp/four_arm_comp')";assert raw.count(path.encode())==1;raw=raw.replace(path.encode(),b'PANEL = Path(__file__).parent')
        payload[n]=raw
    funcs=(HERE/'entropy.py').read_text();nodes=[n for n in ast.parse(funcs).body if getattr(n,'name',None) in ('signal_vectors','scores')];assert len(nodes)==2
    entropy_code='import numpy as np\nfrom math import log2\n'+'\n\n'.join(ast.get_source_segment(funcs,n) for n in nodes)
    label=args.labels.read_bytes();assert sha256(label).hexdigest()=='ded91fc71d012829020ca30b61f4d741eeea1ef615560f749088fd58bee3b083'
    payload.update({'score_labels.parquet':label,'apex_source.py':compiled_source(apex).encode(),'entropy_pair.py':entropy_code.encode(),
                    'c39_request_cache.py':(HERE.parent/'virtual_np/c39_request_cache.py').read_bytes(),'worker.py':(HERE/'entropy_apex.py').read_bytes(),
                    'source_model.json':json.dumps({'panel':NOTEBOOK_SHA,'class1_cell_sha256':CELL_SHA,'library_sha256':PINS,'mask_sha256':data['four_reference_mask.py'][1]}).encode()})
    packed={n:COMMON['pack'](b) for n,b in payload.items()}
    code=f'''import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='koushik-class1-apex-') as d:
    scratch=Path(d)
    for name,(encoded,expected) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded));assert hashlib.sha256(raw).hexdigest()==expected
        (scratch/name).write_bytes(raw)
    sys.path.insert(0,d)
    from worker import run
    run(scratch)
'''
    compile(code,SLUG,'exec');args.out.mkdir(exist_ok=True,parents=True);(args.out/'run.py').write_text(code)
    meta=dict(id='jiyujia/'+SLUG,title=SLUG,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=False,
              docker_image=COMMON['IMAGE'],dataset_sources=[COMMON['WHEEL'],'taeyangg4/casmi26-extlib-gnps-full/1','samartalwar/casmi-2026-spectral-library-massbankharmonized/1'],kernel_sources=[],competition_sources=[])
    (args.out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('notebook','labels','out'):cli.add_argument('--'+name,type=Path,required=True)
    build(cli.parse_args())
