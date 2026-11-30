"""Compare sealed generated structures to NP60/MassBank labels under the competition identity."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
from math import fsum

import pyarrow.parquet as pq
from c39_request_cache import identity_function


def digest(path):
    with path.open('rb') as f: return file_digest(f,'sha256').hexdigest()


def mount(name,slug):
    path,=(p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
    return path


def score(tmp,out):
    identity=identity_function()
    seal=mount('marlin_generation_receipt.json','enveda-075-marlin-mist-pilot')
    receipt=json.loads(seal.read_bytes())
    path=seal.with_name('marlin_generated.json')
    if receipt['status']!='sealed' or receipt['draws_per_query']!=64 or digest(path)!=receipt['generation_sha256']:
        raise ValueError('Invalid blind generation seal')
    cases=json.loads(path.read_bytes())
    if len(cases)!=16: raise ValueError('Pilot cohort changed')
    refs={'np60':(tmp/'np_labels.parquet','ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa',
                  'enveda-075-final-native-outsider-np60-score','final_native_outsider_np60_per_query.csv',
                  'e0f69d0ff06f89b21863586a53bcfcccca5f1ebd1cb013dae1afb16bb2c52ccf'),
          'mb110':(mount('labels.parquet','enveda-075b-external-massbank-202611'),'47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419',
                   'enveda-075-mb110-depth50-score','final_native_outsider_mb110_depth50_per_query.csv',
                   'a8fe29fe0ca9f0604087dc84a46feef29403341fa6f45eeaffc4506820e92d3a')}
    results,summary=[],{}
    for panel,(label,label_sha,control,filename,control_sha) in refs.items():
        p=mount(filename,control)
        if digest(label)!=label_sha or digest(p)!=control_sha: raise ValueError('Wrong archived truth or baseline')
        truth={r['molecule_id']:identity(r['truth_smiles']) for r in pq.read_table(label,columns=['molecule_id','truth_smiles']).to_pylist()}
        with p.open() as f: base={r['molecule_id']:r for r in csv.DictReader(f)}
        cohort=[]
        for q,d in sorted(cases.items()):
            if not q.startswith(panel+':'): continue
            mid=q.split(':',1)[1]; guesses=[identity(c['smiles']) for c in d['candidates']]
            before=int(base[mid]['top5_rank' if panel=='np60' else 'historical_rank'] or 0)
            unseen=base[mid]['original_sources_missed']=='True' if panel=='np60' else base[mid]['seen_in_original_union']=='False'
            rank=next((i for i,k in enumerate(guesses,1) if k==truth[mid]),0)
            cohort.append(dict(query=q,rank=rank,baseline_rank25=before,baseline_all_source_miss=unseen,
                               valid_candidates=len(guesses),generation_status=d['status']))
        if len(cohort)!=8:raise ValueError('Pilot cohort size differs')
        results.extend(cohort)
        summary[panel]=dict(n=8,answered=sum(r['valid_candidates']>0 for r in cohort),top1=sum(r['rank']==1 for r in cohort),
                            top25=sum(r['rank']>0 for r in cohort),generator_mrr25=fsum(1/r['rank'] for r in cohort if r['rank'])/8,
                            final25_miss_new_hits=[r['query'] for r in cohort if r['rank'] and not r['baseline_rank25']],
                            all_source_new_hits=[r['query'] for r in cohort if r['rank'] and r['baseline_all_source_miss']])
    dest=out/'marlin_per_query.csv'
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    metric=dict(status='scored',panels=summary,per_query_sha256=digest(dest),blind_seal_sha256=digest(seal),
                scope='External pilot. Generator-only ranks; exposure to the public NPLIB or structure corpus was not independently excluded.')
    (out/'marlin_pilot_metrics.json').write_text(json.dumps(metric,indent=2)+'\n'); print(metric,flush=True)
