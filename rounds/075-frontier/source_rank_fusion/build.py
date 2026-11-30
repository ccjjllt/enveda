"""Pack rank-only archival inputs and the fixed three-domain conditional-logit experiment."""
import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
COMMON=run_path(str(HERE.parent/'virtual_np/build.py'))
SLUG='enveda-075-cross-source-rank-fusion'
PINS={
    'NP60':('63ffdf07ead065032218caf9ad079502c3be79944a94f42fe77a00b8cc0b47fe','351cde50db4d8cee1c68b1bd365955e21e18cdff1ca219d8349ca1148739667f','70b478a2ede1d92ea73df15c17ba526e7ad40bb8c4c637b14b476b78c32ee145'),
    'MB110':('a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1','124c25cb20d039baf975ac7d62f1205838ec51e1ca878f9b5c58f678e17f04a4','0dcc671e581b5632d971c4422d8a748533dc688eab2d53ef5a41b923589d29f8'),
    'E180':('2675b3cec0607a93b447c4bfbcac256812bc796cf8794b81fc8414c24fe1f55a','7fc3f74d2f88c9952e11b931ef6624e3fd51c374203d1828b691bed94e1a39c7','3b0895aee03299edda67599e255ef77dbd2311d5e82823a2418165b000065f59')}


def extract(parts):
    result={}
    for panel,(final,stage,evidence) in parts.items():
        for f,digest in zip((final,stage,evidence),PINS[panel]):
            if sha256(f.read_bytes()).hexdigest()!=digest:raise ValueError(f'{panel}/{f.name} archive changed')
        if panel=='NP60':
            stock=json.loads(final.read_bytes());strength={m:d['library_max'] for m,d in json.loads(evidence.read_bytes()).items()}
        else:
            stock={r['molecule_id']:r['smiles'].split(';') for r in csv.DictReader(final.open())}
            strength={}
            for r in pq.read_table(evidence, columns=['molecule_id','library_max']).to_pylist():
                m,v=r['molecule_id'],r['library_max']
                if strength.setdefault(m,v)!=v:raise ValueError('Ambiguous native library strength')
        pc=json.loads(stage.read_bytes())['pubchem']
        if stock.keys()!=pc.keys() or stock.keys()!=strength.keys():raise ValueError('Historical query IDs disagree')
        result[panel]={m:dict(stock=rank,pc=pc[m]['pc'],library_max=strength[m]) for m,rank in stock.items()}
    return json.dumps(result,separators=(',',':')).encode()


def build(args):
    parts={'NP60':(args.np_final,args.np_stage,args.np_evidence)}
    for panel,r in [('MB110',args.mb_archive),('E180',args.e180_archive)]:
        parts[panel]=(r/'submission.csv',r/'e004_candidate_inputs.json',r/'frozen_candidate_evidence.parquet')
    raw=args.np_labels.read_bytes()
    if sha256(raw).hexdigest()!='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa':raise ValueError('NP label source changed')
    select=(HERE.parent/'e180_holdout/select.py').read_text()
    identity='from collections import Counter\nfrom functools import lru_cache\nfrom rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\nfrom rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()\n'
    identity+='\n\n'.join(ast.unparse(n) for n in ast.parse(select).body if getattr(n,'name',None) in ('generic_mol','describe'))
    energy=(HERE.parent/'pipeline_candidates/first_formula/score_blind_pair.py').read_bytes()
    pins={p:dict(zip(('historical_final','C41_pc_archive','library_max_archive'),v)) for p,v in PINS.items()}
    pins['historical_runs']={'NP60':'jiyujia/enveda-075-np-recall-base/2 plus byte-pinned historical_final from jiyujia/enveda-075-final-native-top5/1',
                             'MB110':'jiyujia/enveda-075b-massbank-pipeline/1','E180':'jiyujia/enveda-075-first-formula-baseline-e180/2'}
    files={'frozen_lists.json':extract(parts),'np_labels.parquet':raw,'source_pins.json':json.dumps(pins,indent=2).encode(),
           'fit.py':(HERE/'fit.py').read_bytes(),'frozen_identity.py':identity.encode(),'frozen_energy_labels.py':energy}
    payload={n:COMMON['pack'](b) for n,b in files.items()}
    code=f'''import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{COMMON['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='source-rank-') as directory:
    scratch=Path(directory)
    for name,(body,expected) in {payload!r}.items():
        raw=zlib.decompress(base64.b64decode(body));assert hashlib.sha256(raw).hexdigest()==expected
        (scratch/name).write_bytes(raw)
    sys.path.insert(0,directory)
    from fit import main
    main(scratch)
'''
    compile(code,SLUG,'exec');args.out.mkdir(exist_ok=True,parents=True);(args.out/'run.py').write_text(code)
    meta=dict(id='jiyujia/'+SLUG,title=SLUG,code_file='run.py',language='python',kernel_type='script',is_private=True,
              docker_image=COMMON['IMAGE'],enable_gpu=False,enable_internet=False,
              dataset_sources=[COMMON['WHEEL'],'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
              kernel_sources=['jiyujia/enveda-075b-external-massbank-202611/1','jiyujia/enveda-075b-e180-d3-reserve-panel/1','jiyujia/enveda-075-e180-full-blind-input/1'],competition_sources=[])
    (args.out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ('np-final','np-stage','np-evidence','np-labels','mb-archive','e180-archive','out'):cli.add_argument('--'+n,type=Path,required=True)
    build(cli.parse_args())
