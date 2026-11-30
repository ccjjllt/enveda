"""Prepare blind MB110 query files and reference masks on Kaggle CPU, keeping labels separate."""
import argparse
import base64
from hashlib import sha256
import importlib.util
import inspect
import json
from pathlib import Path
import zlib

HERE=Path(__file__).resolve().parent
SLUG='enveda-075-0511-mb110-input'
SOURCE='jiyujia/enveda-075b-external-massbank-202611/1'
INPUTS={'pipeline_queries.parquet':'74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5',
        'labels.parquet':'47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'}


def prepare(inputs,out):
    from collections import Counter
    import pandas as pd
    from rdkit import Chem,rdBase
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    assert rdBase.rdkitVersion=='2026.03.3'
    tautomer=rdMolStandardize.TautomerEnumerator()
    files={}
    for name,h in INPUTS.items():
        path=inputs/name
        assert sha256(path.read_bytes()).hexdigest()==h
        files[name]=pd.read_parquet(path)
    queries,labels=files['pipeline_queries.parquet'],files['labels.parquet']
    assert labels.molecule_id.is_unique and labels.candidate_id.is_unique and queries.spectrum_id.is_unique
    assert len(labels)==110 and len(queries)==170 and set(queries.molecule_id)==set(labels.molecule_id)
    queries=queries.copy()
    assert not any('smiles' in c or 'inchikey' in c or 'truth' in c for c in queries.columns)
    identifiers=queries.spectrum_id.map(lambda s:s.split('-'))
    assert all(len(r)>=3 and r[0]=='MSBNK' for r in identifiers)
    sources=identifiers.map(lambda r:r[1])
    assert set(sources)=={'Eawag','MUI','BAFG','MSSJ'}
    by_source=dict(zip(queries.molecule_id,sources))
    assert all(len(set(sources[g.index]))==1 for _,g in queries.groupby('molecule_id'))
    queries['spectrum_id']=['S'+sha256(('mb110/'+s).encode()).hexdigest()[:18] for s in queries.spectrum_id]
    assert queries.spectrum_id.is_unique
    held=set()
    grouped={}
    for r in labels.itertuples():
        mol=Chem.MolFromSmiles(r.truth_smiles)
        Chem.RemoveStereochemistry(mol)
        mol=tautomer.Canonicalize(mol)
        key=Chem.MolToInchiKey(mol)[:14]
        assert key==r.candidate_id
        scaffold=MurckoScaffold.GetScaffoldForMol(mol)
        grouped[r.molecule_id]=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else ''
        held.add(key)
    masks=dict(blocked_keys=sorted(held),blocked_scaffolds=sorted(set(grouped.values())-{''}),
               block_acyclic='' in grouped.values(),blocked_sources=['massbank','gnps','mona',*sorted(set(sources))])
    (out/'holdout.json').write_text(json.dumps(masks,sort_keys=True)+'\n')
    queries.to_parquet(out/'test.parquet',index=False)
    pd.DataFrame({'molecule_id':sorted(held_mid for held_mid in labels.molecule_id),'smiles':'CCO'}).to_csv(out/'sample_submission.csv',index=False)
    clean=labels[['molecule_id','candidate_id','truth_smiles','msg_train_val_match','truth_license']].copy()
    clean.rename(columns={'candidate_id':'truth_key'},inplace=True)
    clean['source']=clean.molecule_id.map(by_source)
    clean['scaffold']=clean.molecule_id.map(grouped)
    clean.to_parquet(out/'score_labels.parquet',index=False)
    report=dict(source=SOURCE, original_inputs=INPUTS, spectrum_count=len(queries), molecule_count=len(labels),
                molecule_sources=dict(Counter(by_source.values())), generic_scaffold_groups=len(set(grouped.values())),
                query_accessions_removed=True, acyclic_group_held=masks['block_acyclic'],
                output_sha256={n:sha256((out/n).read_bytes()).hexdigest() for n in
                            ('test.parquet','sample_submission.csv','holdout.json','score_labels.parquet')})
    (out/'mb110_freeze.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


def build(raw,out):
    spec=importlib.util.spec_from_file_location('virtual_np',HERE.parent/'virtual_np/build.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    prologue="import subprocess, sys, zlib, json, base64\nfrom pathlib import Path\nfrom hashlib import sha256\ninputs=Path('/kaggle/input')\n"
    code=prologue+helper.METRIC_BOOTSTRAP+f'\nSOURCE={SOURCE!r}\nINPUTS={INPUTS!r}\n'+inspect.getsource(prepare)
    code+="\nraw=Path('/tmp/mb110-source'); raw.mkdir(exist_ok=True)\n"
    for name,h in INPUTS.items():
        data=(raw/name).read_bytes()
        if sha256(data).hexdigest()!=h:raise ValueError(f'Unexpected {name}')
        blob=base64.b64encode(zlib.compress(data,9)).decode()
        code+=f"(raw/{name!r}).write_bytes(zlib.decompress(base64.b64decode({blob!r})))\n"
    code+="prepare(raw,Path('/kaggle/working'))\n"
    compile(code,SLUG,'exec')
    out.mkdir(exist_ok=True,parents=True)
    (out/'prepare.py').write_text(code)
    cfg=dict(id='ccjjllt/'+SLUG,title=SLUG,code_file='prepare.py',language='python',kernel_type='script',
             is_private=True,enable_internet=False,enable_gpu=False,dataset_sources=[helper.WHEEL],kernel_sources=[],
             competition_sources=[],docker_image=helper.IMAGE)
    (out/'kernel-metadata.json').write_text(json.dumps(cfg,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','out'):parser.add_argument('--'+k,required=True,type=Path)
    build(**vars(parser.parse_args()))
