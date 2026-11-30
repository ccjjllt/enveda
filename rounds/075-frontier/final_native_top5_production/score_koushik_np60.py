"""Independently score sealed Koushik rankings with the pinned official identity normalization."""
import argparse
import ast
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BLIND = 'enveda-075-0511-np60-native-top5'
SCORE = 'enveda-075-0511-np60-top5-score'
LABEL_SHA = 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
FILES = {'before_vt':'submission_before_vt.csv', 'stock':'koushik_stock.csv','rerank':'submission.csv'}


def seal_pubchem_tail(work, stock, native):
    """Use the actual post-C41 PubChem order on top of the released post-VT lists."""
    path = work / 'e004_candidate_inputs.json'
    if not path.is_file():
        return {}, {'status': 'missing_candidate_archive'}
    raw = path.read_bytes()
    source = json.loads(raw)['pubchem']
    if set(source) != set(stock):
        return {}, {'status': 'incomplete_candidate_archive'}
    arms = {'tail_stock': {}, 'tail_native': {}}
    unchanged_invalid = []
    for mid, order in stock.items():
        keys = [metric_identity(s) for s in order]
        pc = {}
        for smiles in source[mid]['pc']:
            key = metric_identity(smiles)
            if key is not None:
                pc.setdefault(key, smiles)
        if None in keys or len(set(keys)) != len(keys):
            unchanged_invalid.append(mid)
            result = list(order)
        else:
            representatives = {**pc, **dict(zip(keys, order, strict=True))}
            result = [representatives[k] for k in last_five_new(keys, pc)]
        if sorted(native[mid][:5]) != sorted(order[:5]) or native[mid][5:] != order[5:]:
            raise ValueError('Unexpected upstream change to the protected ranks')
        if result[:20] != order[:20] or len(result) != len(order):
            raise ValueError('PubChem replay changed the protected prefix or budget')
        arms['tail_stock'][mid] = result
        arms['tail_native'][mid] = native[mid][:5] + result[5:]
    out = Path('/kaggle/working/pubchem_tail_predictions.json')
    out.write_text(json.dumps(arms, separators=(',', ':')) + '\n')
    return json.loads(out.read_bytes()), dict(status='sealed', source_sha256=sha256(raw).hexdigest(),
        prediction_sha256=sha256(out.read_bytes()).hexdigest(), unchanged_invalid=unchanged_invalid,
        changed_queries=sum(stock[mid] != order for mid, order in arms['tail_stock'].items()))


def score(seal_path, label_bytes):
    import pandas as pd
    from rdkit import rdBase
    assert rdBase.rdkitVersion=='2026.03.3'
    seal = json.loads(seal_path.read_bytes())
    assert seal['status']=='sealed' and seal['queries']==SIZE
    ranked={}
    for arm,name in FILES.items():
        path=seal_path.parent/name
        assert sha256(path.read_bytes()).hexdigest()==seal['hashes'][name]
        ranked[arm]=answers(path)
    guarded,guard_info=guard_vt_leader(seal_path.parent,ranked['before_vt'],ranked['stock'])
    ranked['guard']=guarded
    tail,tail_info=seal_pubchem_tail(seal_path.parent,ranked['stock'],ranked['rerank'])
    ranked.update(tail)
    source_orders,source_info=seal_c41_consensus(seal_path.parent,ranked['stock'],ranked['rerank'],metric_identity)
    ranked.update(source_orders)
    assert sha256(label_bytes).hexdigest()==LABEL_SHA
    from io import BytesIO
    labels=pd.read_parquet(BytesIO(label_bytes),columns=['molecule_id','truth_smiles','truth_key','source','scaffold'])
    assert labels.molecule_id.is_unique and labels.truth_key.is_unique
    assert all(set(ranks)==set(labels.molecule_id) for ranks in ranked.values())
    rows=[]
    for row in labels.itertuples(index=False):
        truth=metric_identity(row.truth_smiles)
        assert truth and truth[0]==row.truth_key
        scores={name:identified_rank(ranks[row.molecule_id],truth) for name,ranks in ranked.items()}
        rows.append(dict(molecule_id=row.molecule_id,source=row.source,scaffold=row.scaffold,**scores))
    def paired(items,base,arm):
        observations=[dict(row,change_delta_rr=reciprocal(row[arm])-reciprocal(row[base])) for row in items]
        return dict(queries=len(items),
                    delta_mrr25=sum(r['change_delta_rr'] for r in observations)/len(items),
                    new_top1=sum(r[arm]==1 and r[base]!=1 for r in items),
                    lost_top1=sum(r[base]==1 and r[arm]!=1 for r in items),
                    new_top5=sum(0<r[arm]<=5 and not 0<r[base]<=5 for r in items),
                    lost_top5=sum(0<r[base]<=5 and not 0<r[arm]<=5 for r in items),
                    corrected_top25=sum(r[arm]>0 and r[base]==0 for r in items),
                    lost_top25=sum(r[base]>0 and r[arm]==0 for r in items),
                    interval=paired_scaffold_interval(observations,'change'))
    def summary(items):
        return dict(mrr25={k:sum(reciprocal(r[k]) for r in items)/len(items) for k in ranked if k!='guard' or guard_info['complete']},
                    stock_top1=sum(r['stock']==1 for r in items),
                    stock_top5=sum(0<r['stock']<=5 for r in items),
                    stock_top25=sum(r['stock']>0 for r in items),
                    # Optimistic ceilings at the original membership/budget, before eligibility or model errors.
                    stock_any_top5_oracle_gain=sum(1-reciprocal(r['stock']) for r in items
                                                   if 1<r['stock']<=5)/len(items),
                    vt=paired(items,'before_vt','stock'),native_top5=paired(items,'stock','rerank'),
                    vt_guard=paired(items,'stock','guard') if guard_info['complete'] else None,
                    pubchem_tail=paired(items,'stock','tail_stock') if tail else None,
                    pubchem_tail_after_native=paired(items,'rerank','tail_native') if tail else None,
                    c41_consensus=paired(items,'stock','c41_on_stock') if source_orders else None,
                    c41_consensus_after_native=paired(items,'rerank','c41_on_native') if source_orders else None)
    stage_files=('merge_report.json','v8_report.json','n035net_audit.json','p5tail_audit.json','fr3to25_audit.json',
                 'aprior_audit.json','uniq_audit.json','npx_audit.json','e180x_audit.json')
    stage_status={}
    for name in stage_files:
        path=seal_path.parent/name
        if path.exists():
            entry=json.loads(path.read_bytes())
            stage_status[name]={k:entry[k] for k in ('status','engine','molecules','error','gate_ok') if k in entry}
        else:
            stage_status[name]=None
    out=dict(vt_guard_blind=guard_info,pubchem_tail_blind=tail_info,c41_consensus_blind=source_info,stage_status=stage_status,scope='Fixed development panel. Group/source masks apply to references and newly fitted components. '
                   'Exposure of upstream pretrained models and the virtual prior is unresolved.',
             sealed_gpu=seal,seal_sha256=sha256(seal_path.read_bytes()).hexdigest(),labels_sha256=LABEL_SHA,
             overall=summary(rows),by_source={s:summary([r for r in rows if r['source']==s]) for s in sorted(set(labels.source))},
             per_query=rows)
    if COHORT=='class1':out['scope']='48 query identities hash-selected from all 234 Enveda NP examples; independent acquired reference spectra allowed. Class-1 validation only.'
    (Path('/kaggle/working')/f'{COHORT}_koushik_metrics.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['overall']))


def build(labels,out,version,owner='jiyujia',cohort='np60',manifest=None):
    spec=spec_from_file_location('virtual_np_helpers',HERE.parent/'virtual_np/build.py')
    helper=module_from_spec(spec)
    spec.loader.exec_module(helper)
    data=labels.read_bytes()
    label_sha=LABEL_SHA
    size=60
    if cohort=='class1':
        plan=json.loads(manifest.read_text())
        assert plan['molecule_count']==48 and plan['original_identities']==234
        label_sha=plan['output_sha256']['score_labels.parquet']
        size=48
    elif cohort=='mb110':
        plan=json.loads(manifest.read_text())
        if plan['molecule_count']!=110 or plan['source']!='jiyujia/enveda-075b-external-massbank-202611/1':
            raise ValueError('The MB110 panel manifest differs')
        label_sha=plan['output_sha256']['score_labels.parquet']
        size=110
    if sha256(data).hexdigest()!=label_sha:
        raise ValueError('Expected the sealed labels')
    blind=BLIND.replace('np60',cohort)
    slug=SCORE.replace('np60',cohort)
    code = """import base64, csv, json, random, subprocess, sys, zlib
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
"""
    code+=helper.METRIC_BOOTSTRAP+"""
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
TAUTOMER=rdMolStandardize.TautomerEnumerator()
"""
    originals=(HERE.parent/'four_arm/retrieval_pilot_score.py').read_text()
    lines=originals.splitlines(keepends=True)
    for fn in ast.parse(originals).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in ('metric_identity','identified_rank','answers','reciprocal','paired_scaffold_interval'):
            first=min(x.lineno for x in [fn,*fn.decorator_list])-1
            code+='\n'+''.join(lines[first:fn.end_lineno])
    import inspect
    from runpy import run_path
    code+='\n'+run_path(str(HERE.parent/'source_rank_fusion/koushik_consensus.py'))['bundle']()
    tail_module=(HERE.parent/'source_rank_fusion/protected_tail.py').read_text()
    last_five,=[n for n in ast.parse(tail_module).body if isinstance(n,ast.FunctionDef) and n.name=='last_five_new']
    code+='\n'+''.join(tail_module.splitlines(keepends=True)[last_five.lineno-1:last_five.end_lineno])
    code+='\n'+inspect.getsource(seal_pubchem_tail)
    for file in ('guard.source','replay_direct.source'):
        code+='\n'+(HERE.parent/'vt_leader_guard'/file).read_text()
    code+=f'\nFILES={FILES!r}\nLABEL_SHA={label_sha!r}\nSIZE={size}\nCOHORT={cohort!r}\n'+inspect.getsource(score)
    code+=f'\nseal,=[p for p in inputs.rglob("{cohort}_koushik_seal.json") if {blind!r} in p.parts]\n'
    code+=f'score(seal,zlib.decompress(base64.b64decode({helper.pack(data)[0]!r})))\n'
    compile(code,SCORE,'exec')
    opts=dict(id=f'{owner}/{slug}',title=slug,language='python',kernel_type='script',code_file='score.py',
              is_private=True,enable_gpu=False,enable_internet=False,kernel_sources=[f'{owner}/{blind}/{version}'],
              dataset_sources=[helper.WHEEL,helper.ASSETS],competition_sources=[],docker_image=helper.IMAGE)
    out.mkdir(exist_ok=True,parents=True)
    (out/'score.py').write_text(code)
    (out/'kernel-metadata.json').write_text(json.dumps(opts,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--version',type=int,required=True)
    parser.add_argument('--owner',default='jiyujia')
    parser.add_argument('--cohort',choices=('mb110','np60','class1'),default='np60')
    parser.add_argument('--manifest',type=Path)
    build(**vars(parser.parse_args()))
