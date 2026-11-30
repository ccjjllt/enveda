"""Assemble the paired 57-query Koushik validation notebook against curated E180-free references."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

HERE=Path(__file__).resolve().parent
LIB=run_path(str(HERE.parent/'final_native_top5_production/build_koushik.py'))
SOURCE=LIB['ORIGINAL']
PROD=LIB['production']
MASKS=LIB['masks']
RUN='enveda-075-0511-e18057-confirmation'


def amend(book,cell,old,new):
    PROD.write(book,cell,PROD.replace_once(PROD.text(book,cell),old,new))


def inner(book):
    PROD.patch_inner(book,4,5)
    bundle=PROD.text(book,4)
    packed=ast.literal_eval(MASKS.assignment(bundle,'FROZEN_B64').value)
    data=zlib.decompress(base64.b64decode(packed))
    if hashlib.sha256(data).hexdigest()!=ast.literal_eval(MASKS.assignment(bundle,'FROZEN_SHA256').value):
        raise ValueError('Unexpected intermediate notebook')
    core=json.loads(data)
    amend(core,4,'DATA = locate_data_dir()', "DATA = Path(os.environ['E18057_QUERY_ROOT'])")
    amend(core,26,"COMP = os.path.dirname(find('test.parquet'))","COMP = os.environ['E18057_QUERY_ROOT']")
    amend(core,28,"assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}",
          "assert comp == os.path.realpath(os.environ['E18057_QUERY_ROOT'])")
    amend(core,36,"_EXTERNAL_REFERENCE_STATE = _build_external_reference_cache('work', TABLE, _EXTERNAL_REFERENCE_PINS)",
          "_EXTERNAL_REFERENCE_STATE = dict(path=None, added=0, keys=0, error=None, exclusion='external delta omitted in the prospective source-masked arm')")
    stage=PROD.text(core,32)
    modules=ast.literal_eval(MASKS.assignment(stage,'ENG_FILES').value)
    engine=PROD.replace_once(modules['casmi_engine.py'],'    POOL = build_pool(L, workers)',"""
    import pyarrow.parquet as _pq
    _index = _pq.read_table(os.environ['E18057_STRUCTURES'], columns=['inchikey14','normalized_smiles'])
    POOL = build_pool({'ik':_index['inchikey14'].to_pylist(),'smi':_index['normalized_smiles'].to_pylist()}, workers)
    del _index""")
    engine=PROD.replace_once(engine,'    ours, blocks = fit_rankers(our_rank_path)',"    import joblib\n    ours, blocks = joblib.load(os.environ['E18057_C32_SIM'])")
    engine=PROD.replace_once(engine,'    pvr, nfeat = fit_pv_rankers(pv_rank_path)',"    pvr, nfeat = joblib.load(os.environ['E18057_C32_PV'])")
    compile(engine,'casmi_engine.py','exec')
    modules['casmi_engine.py']=engine
    PROD.write(core,32,MASKS.set_assignment(stage,'ENG_FILES',modules))
    # These early cells only display summary tables for the unrelated public NP training benchmark.
    # The prediction-stage dependencies are instantiated explicitly in cells 26 onward.
    for i in (16,18):
        PROD.write(core,i,"print('Development-panel display omitted during prospective confirmation.')\n")
    amend(core,5,"PANEL = dataset_dir('casmi26-natural-product-panel-benchmark', 'panel.parquet')","PANEL = None")
    amend(core,5,"TABLE = dataset_dir('casmi26-natural-product-knowledge-table', 'natural_products.parquet')","TABLE = None")
    for name in ('casmi26-natural-product-panel-benchmark','casmi26-natural-product-knowledge-table'):
        amend(core,54,"'dmitriigluzdov/"+name+"', ","")
    for c in core['cells']:
        if c['cell_type']=='code':
            compile(''.join(c['source']),'prospective inner','exec')
    revised=json.dumps(core,ensure_ascii=False,separators=(',',':')).encode()
    bundle=MASKS.set_assignment(bundle,'FROZEN_B64',base64.b64encode(zlib.compress(revised,9)).decode())
    PROD.write(book,4,MASKS.set_assignment(bundle,'FROZEN_SHA256',hashlib.sha256(revised).hexdigest()))


def build(source,metadata,out,blind_sha,ref_sha,ranker_sha,blind_version,ref_version,ranker_version):
    for pin in (blind_sha,ref_sha,ranker_sha):
        if not re.fullmatch('[0-9a-f]{64}',pin):
            raise ValueError('Bind the independently prepared query and reference manifests')
    if min(blind_version,ref_version,ranker_version)<1:
        raise ValueError('Input versions must be positive')
    raw=source.read_bytes();meta_raw=metadata.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE or hashlib.sha256(meta_raw).hexdigest()!=LIB['META']:
        raise ValueError('Expected the original Koushik v1 source and input definitions')
    book=json.loads(raw);meta=json.loads(meta_raw)
    inner(book)
    setup=PROD.text(book,1);a=setup.index('COMP = next(');b=setup.index('_ids = pd.read_parquet(COMP',a)
    patch=f"CONFIRM_BLIND_SHA={blind_sha!r}\nCONFIRM_REFERENCE_SHA={ref_sha!r}\nCONFIRM_RANKER_SHA={ranker_sha!r}\n"+(HERE/'confirm_setup.source').read_text()
    PROD.write(book,1,setup[:a]+patch+'\n'+setup[b:])
    amend(book,1,"RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'","assert IS_RERUN\nRUN_PIPELINE = True")
    for name in ('test.parquet','train.parquet'):
        amend(book,14,f'Path(inp).rglob("{name}")',f'[COMP/"{name}"]')
    amend(book,15,"glob.glob(inp + '/**/test.parquet', recursive=True)","[str(COMP/'test.parquet')]")
    for name in ('ext_meta.parquet','ext_mz.npy','ext_in.npy','ext_mass.parquet','spectra.parquet'):
        amend(book,15,f"glob.glob(inp + '/**/{name}', recursive=True)",f"[str(p) for p in CONFIRM_SAFE.rglob('{name}')]")
    # Each below has a dormant commit-only example as well as a production branch.
    for i,flag in ((19,'AP'),(21,'NPX'),(22,'EX')):
        amend(book,i,f'_{flag}_ON = True',f'_{flag}_ON = False')
    for i in (19,20):
        amend(book,i,'Path(inp).rglob(name)','[COMP/name]')
    for i in (19,20,21,22):
        amend(book,i,'INPUT.rglob("train.parquet")','[COMP/"train.parquet"]')
    for i in (21,22):
        amend(book,i,'Path(inp).rglob("train.parquet")','[COMP/"train.parquet"]')
    amend(book,23,"    print(f'VT OVERLAY {VT_RULE}", """    assert not bad and set(R)==set(sub.molecule_id)
    Path(work,'e18057_vt_audit.json').write_text(json.dumps(dict(
        queries=len(R),failures=int(bad),changes=int(changed),kmax=VT_RULE['kmax'])))
    print(f'VT OVERLAY {VT_RULE}""")
    amend(book,23,"if not _vt_rerun or VT_CFG.get('LOUD'):","if True:")
    tail="""from pathlib import Path
_p=Path('/kaggle/working/submission.csv')
_p.with_name('koushik_stock.csv').write_bytes(_p.read_bytes())
"""+PROD.rule_source()+'\n'+(HERE/'confirm_seal.source').read_text()
    book['cells'].append(dict(cell_type='code',execution_count=None,id='confirm-frozen-57',metadata={},outputs=[],
                              source=tail.splitlines(keepends=True)))
    for c in book['cells']:
        if c['cell_type']=='code':
            compile(''.join(c['source']),RUN,'exec');c.update(outputs=[],execution_count=None)
    meta.pop('id_no',None)
    meta.update(id='jiyujia/'+RUN,title=RUN,is_private=True,competition_sources=[],code_file='experiment.ipynb')
    remove={'casmi-2026-spectral-library-massbankharmonized','casmi26-extlib-gnps-full','casmi26-natural-product-panel-benchmark',
            'casmi26-natural-product-knowledge-table','catalogue-experiment-saner'}
    meta['dataset_sources']=[d for d in meta['dataset_sources'] if d.split('/')[-1] not in remove]
    meta['kernel_sources'] += [f'jiyujia/enveda-075-e180-curated-refs/{ref_version}',
                               f'jiyujia/enveda-075-e180-nonprotonated-blind/{blind_version}',
                               f'jiyujia/enveda-075-e180-c32-public-fit/{ranker_version}']
    out.mkdir(exist_ok=True,parents=True)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    path=out/'experiment.ipynb'
    path.write_text(json.dumps(book,ensure_ascii=False,separators=(',',':'))+'\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','metadata','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--blind-sha',required=True);p.add_argument('--ref-sha',required=True);p.add_argument('--ranker-sha',required=True)
    p.add_argument('--blind-version',type=int,required=True);p.add_argument('--ref-version',type=int,required=True)
    p.add_argument('--ranker-version',type=int,required=True)
    print(build(**vars(p.parse_args())))
