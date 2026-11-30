"""Package the fixed four-outside/one-slot audit as an offline CPU notebook."""
import argparse
import ast
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent/'virtual_np'
COMMON = run_path(str(ARCH/'build.py'))
SLUG = 'enveda-075-dreams-existing-rank5-cache'


def build(out):
    stock = ast.parse((ARCH/'final_native_outsider_mb110.py').read_text())
    extra = (ARCH/'build_final_native_outsider_mb110_depth50.py').read_text()
    extra_ast = ast.parse(extra)
    def dictionary(tree, name):
        node, = (n for n in tree.body if isinstance(n,ast.Assign) and n.targets[0].id == name)
        return ast.literal_eval(node.value)
    spectral, = (n for n in extra_ast.body if isinstance(n, ast.FunctionDef) and n.name=='spectral_array_bytes')
    program = ('import sys,subprocess\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\n'
               + COMMON['METRIC_BOOTSTRAP'] + '\nimport json\n'
               + ast.get_source_segment(extra, spectral) + '\n'
               + 'STOCK_PINS='+repr(dictionary(stock,'PINS'))+'\n'
               + 'DEPTH_PINS='+repr(dictionary(extra_ast,'SUPPLEMENT_PINS'))+'\n'
               + (HERE/'cache_replay.py').read_text())
    compile(program,SLUG,'exec')
    kernels=['enveda-075b-massbank-pipeline/1','enveda-075b-massbank-pubchem50/1',
             'enveda-075-mb110-fr-rank5-run/1','enveda-075b-e2-formula-physical/1',
             'enveda-075b-massbank-pubchem-depth/2','enveda-075-dreams-fp-probe-mb110/1',
             'enveda-075b-external-massbank-202611/1']
    meta=dict(id='jiyujia/'+SLUG,title=SLUG,language='python',kernel_type='script',code_file='run.py',
              is_private=True,enable_internet=False,enable_gpu=False,dataset_sources=[COMMON['WHEEL']],
              kernel_sources=['jiyujia/'+k for k in kernels],competition_sources=[],docker_image=COMMON['IMAGE'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (out/'run.py').write_text(program)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('out',type=Path);build(ap.parse_args().out)
