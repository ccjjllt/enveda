"""Prepare independently retrieved public MARLIN/MIST weights, tokenizer and pinned dependencies inside the pilot account."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
SLUG='enveda-whuf-public-marlin-assets'
IMAGE='gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
def build(out):
    parent=HERE.parent/'marlin'
    stage=(parent/'stage.py').read_text().split("if __name__=='__main__':")[0]
    deps=run_path(str(parent/'build.py'))['PYPI']
    body='''
if __name__=='__main__':
    import subprocess,sys
    assert sys.version_info[:2]==(3,12)
    main()
    out=Path('/kaggle/working')
    asset=json.loads((out/'marlin_stage.json').read_bytes())
    expected_tok=TOKENIZER_HASHES
    if asset['source_zip_sha256']!='01ee608c0a10a81f669740e8e1bcea6f2f288b48ec5062d7e783c2890a63759e' or asset['tokenizer_files']!=expected_tok:
        raise ValueError('The author code or tokenizer differs from the previously verified release')
    wheels=out/'marlin_wheels';wheels.mkdir()
    requested=PINNED
    with tempfile.TemporaryDirectory(prefix='dependency-resolution-') as d:
        resolution=Path(d)/'resolved.json'
        subprocess.run([sys.executable,'-m','pip','install','--dry-run','--disable-pip-version-check','--report',str(resolution),*requested],check=True)
        resolved={v['metadata']['name'].lower().replace('_','-'):v['metadata']['version'] for v in json.loads(resolution.read_bytes())['install']}
    if any(n.startswith('nvidia-') or n in ('torch','torchvision','torchaudio','triton') for n in resolved):
        raise ValueError('Public wheelhouse would replace native accelerator stack')
    requirements=sorted(set(requested)|{k+'=='+v for k,v in resolved.items()})
    subprocess.run([sys.executable,'-m','pip','wheel','--disable-pip-version-check','--no-deps','--wheel-dir',str(wheels),*requirements],check=True)
    table={p.name:digest(p) for p in wheels.glob('*.whl')}
    assert table.get('rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl')=='c69a40ad52a2489cf592d55b41f5f6fa482f028341c038f3ed7d6b46834d1d3d'
    (out/'marlin_wheels.json').write_text(json.dumps(table,indent=2)+'\\n')
'''
    # Pin public digests directly from the original verified author hashes.
    readiness=json.loads((HERE.parents[2]/'data/references/075-marlin-readiness-2026-11-28.json').read_bytes())
    tok=readiness['kaggle_asset_stage']['receipt']['tokenizer_files']
    body=body.replace('TOKENIZER_HASHES',repr(tok))
    src=stage+'\nPINNED='+repr(deps)+'\n'+body
    compile(src,SLUG,'exec')
    out.mkdir(exist_ok=True,parents=True)
    (out/'run.py').write_text(src)
    meta=dict(id='zhuating/'+SLUG,title=SLUG,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=True,
              dataset_sources=['kvswim/frigidckpts-casmi26/1'],kernel_sources=[],competition_sources=[],docker_image=IMAGE)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);build(a.parse_args().out)
