"""Append the fixed-position C41 consensus to the published Koushik v1 scoring entry point."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE_SHA='461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
META_SHA='0d33c0ed54645788e26b8b2a939a8631b29737151220b68791966f3a89894c6d'
SLUG='enveda-075-koushik-c41-consensus'


def apply_rule(work):
    import csv
    from io import StringIO
    from rdkit import rdBase
    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Unexpected official identity normalizer')
    path=work/'submission.csv'
    source=work/'e004_candidate_inputs.json'
    raw=path.read_bytes()
    reader=csv.DictReader(StringIO(raw.decode('utf-8')))
    if reader.fieldnames!=['molecule_id','smiles']:
        raise ValueError('Unexpected submission schema')
    rows=list(reader)
    mids={r['molecule_id'] for r in rows}
    if len(mids)!=len(rows):raise ValueError('Duplicate molecule IDs')
    evidence=json.loads(source.read_bytes())['pubchem']
    execution=json.loads((work/'v43_execution_receipt.json').read_bytes())
    processed=set(execution['processed_ids'])
    if not processed or set(evidence)!=processed or not processed<=mids:
        raise ValueError('Post-C41 evidence does not match the actual processed queries')
    changed=first=added=invalid=0
    for r in rows:
        mid=r['molecule_id']
        if mid not in processed:continue
        stock=r['smiles'].split(';')
        pc=dict(enumerate(evidence[mid]['pc'],1))
        if not 1<=len(stock)<=25 or not all(stock) or len(pc)>25:
            raise ValueError('Invalid original or PubChem budget')
        before=list(map(identity,stock))
        after=consensus_allocation(stock,pc,identity)
        allowed={k for s in pc.values() if (k:=identity(s)) is not None}
        if (len(stock)!=len(after) or any(s!=t and key not in allowed
                for s,t,key in zip(stock,after,before,strict=True))):
            raise ValueError('Protected literal position or budget changed')
        if None in before or len(set(before))!=len(before):
            if after!=stock:raise ValueError('Unresolved original identity was changed')
            invalid+=1
        elif len(set(map(identity,after)))!=len(after):
            raise ValueError('New duplicate official identity')
        if after!=stock:
            r['smiles']=';'.join(after);changed+=1
            first+=int(stock[0]!=after[0]);added+=len(set(map(identity,after))-set(before))
    if changed:
        tmp=work/'submission.c41.tmp'
        with tmp.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=reader.fieldnames)
            writer.writeheader();writer.writerows(rows)
        tmp.replace(path)
    result=dict(status='applied',rows=len(rows),processed=len(processed),changed_queries=changed,
        changed_first=first,new_members=added,unresolved_original=invalid,input_sha256=sha256(raw).hexdigest(),
        output_sha256=sha256(path.read_bytes()).hexdigest(),pc_source_sha256=sha256(source.read_bytes()).hexdigest(),
        new_model_requests=0)
    (work/'c41_production_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
    return result


def definition(path,name):
    text=path.read_text();lines=text.splitlines(keepends=True)
    n,=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name]
    return ''.join(lines[min([n.lineno]+[d.lineno for d in n.decorator_list])-1:n.end_lineno])


def source_code():
    definitions=[
        definition(HERE.parent/'final_slots/audit.py','identity'),
        definition(HERE/'pc_positions.py','consensus_allocation'),
        definition(Path(__file__),'apply_rule')]
    imports='from pathlib import Path\nfrom collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\nimport json\nfrom rdkit import Chem\nfrom rdkit.Chem.MolStandardize import rdMolStandardize\nTAUTOMER=rdMolStandardize.TautomerEnumerator()\n'
    return imports+'\n'+'\n\n'.join(definitions)+'\n'


def build_candidate(source,metadata,out,owner,slug,cell_id,appended):
    original=source.read_bytes();meta=metadata.read_bytes()
    if sha256(original).hexdigest()!=BASE_SHA or sha256(meta).hexdigest()!=META_SHA:
        raise ValueError('This integration is for the audited public v1 only')
    book=json.loads(original);cfg=json.loads(meta)
    first=''.join(book['cells'][0]['source'])
    if first.count("COMMIT_MODE = 'fast'")!=1 or '_vt_overlay(_vt_rerun)' not in ''.join(book['cells'][-1]['source']):
        raise ValueError('Expected the public VT scoring notebook')
    book['cells'][0]['source']=first.replace("COMMIT_MODE = 'fast'","COMMIT_MODE = 'smoke'").splitlines(keepends=True)
    book['cells'].append(dict(cell_type='code',id=cell_id,metadata={},execution_count=None,outputs=[],source=appended.splitlines(keepends=True)))
    for cell in book['cells']:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),slug,'exec')
            cell.update(outputs=[],execution_count=None)
    cfg.pop('id_no',None);cfg.update(id=owner+'/'+slug,title=slug,code_file='experiment.ipynb',is_private=True)
    if cfg['enable_internet'] or not cfg['enable_gpu']:raise ValueError('Offline GPU is required')
    out.mkdir(parents=True,exist_ok=True)
    (out/'experiment.ipynb').write_text(json.dumps(book,separators=(',',':'),ensure_ascii=False)+'\n')
    (out/'kernel-metadata.json').write_text(json.dumps(cfg,indent=2)+'\n')


def build(source,metadata,out,owner):
    appended=source_code()+"\napply_rule(Path('/kaggle/working'))\n"
    build_candidate(source,metadata,out,owner,SLUG,'fixed-c41-after-vt',appended)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','metadata','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--owner',default='jiyujia');build(**vars(p.parse_args()))
