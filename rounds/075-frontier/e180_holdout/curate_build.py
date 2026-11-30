"""Package sanitized-reference curation for a private offline Kaggle CPU worker."""
import argparse
import ast
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
COMMON = run_path(str(HERE.parent / 'virtual_np/build.py'))
SLUG = 'enveda-075-e180-curated-refs'


def build(out):
    select = (HERE/'select.py').read_text()
    defs = [n for n in ast.parse(select).body if isinstance(n, ast.FunctionDef) and n.name in {'generic_mol','describe'}]
    assert len(defs) == 2
    identity = ('from collections import Counter\nfrom functools import lru_cache\nfrom rdkit import Chem\n'
                'from rdkit.Chem.MolStandardize import rdMolStandardize\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                'TAUT=rdMolStandardize.TautomerEnumerator()\n' + '\n\n'.join(ast.unparse(d) for d in defs))
    payload = {n:COMMON['pack'](raw) for n,raw in [('frozen_identity.py',identity.encode()),('curate.py',(HERE/'curate.py').read_bytes())]}
    code = f'''import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='e180-refs-') as tmp:
    for name,(body,expected) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(body))
        assert hashlib.sha256(raw).hexdigest()==expected
        (Path(tmp)/name).write_bytes(raw)
    sys.path.insert(0,tmp)
    from curate import main
    main()
'''
    compile(code,SLUG,'exec');out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(code)
    metadata=dict(id='jiyujia/'+SLUG,title=SLUG,code_file='run.py',language='python',kernel_type='script',is_private=True,
                  enable_gpu=False,enable_internet=False,docker_image=COMMON['IMAGE'],
                  dataset_sources=[COMMON['WHEEL'],'taeyangg4/casmi26-extlib-gnps-full/1',
                                   'samartalwar/casmi-2026-spectral-library-massbankharmonized/1'],
                  competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                  kernel_sources=['jiyujia/enveda-075-e180-nonprotonated-select/2'])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--out',type=Path,required=True)
    build(cli.parse_args().out)
