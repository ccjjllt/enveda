"""Scorer-only diagnosis by true structure membership in the exact historical C34 main pool."""
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import RDLogger
from fit import get_labels
from gate import digest, grade, OUT, PANELS, POLICIES, POOL_SHA, summarize


def grade_with_strata(scratch,seal):
    grade(scratch,seal)
    RDLogger.DisableLog('rdApp.*')
    labels,label_hashes=get_labels(scratch)
    pool_path,=[p for p in Path('/kaggle/input').rglob('pool_meta.parquet') if 'casmi26-v2-pool' in p.parts]
    if digest(pool_path)!=POOL_SHA:raise ValueError('Different pool in scoring-only strata')
    keys=set(pq.read_table(pool_path,columns=['key']).column('key').to_pylist())
    previous=OUT/'c43_gate_result.json';report=json.loads(previous.read_bytes());file=OUT/'c43_gate_rows.csv'
    reader=list(csv.DictReader(file.open()));metrics={}
    for r in reader:
        d=labels[r['panel']][r['molecule_id']]
        r['true_key_in_stored_main_pool']=d[0] in keys
        for a in ('stock','pc','rrf',*POLICIES):r[a]=int(r[a])
    for p in PANELS:
        metrics[p]={}
        for flag,name in [(True,'matched'),(False,'unmatched')]:
            rows=[r for r in reader if r['panel']==p and r['true_key_in_stored_main_pool']==flag]
            metrics[p][name]={a:summarize(rows,a) for a in ('stock','pc','rrf',*POLICIES)}
    # The archived independent MB110 candidate_export uses the same full-table stored-key definition.
    control=json.loads((scratch/'mb_control.json').read_bytes());agreement={}
    for name,reference in control['strata'].items():
        observed=metrics['MB110'][name]['stock']
        agreement[name]=dict(count=observed['n']==reference['molecules'],rank1=observed['cutoffs'][1]['hits']==reference['rank1'],
                             mrr25=abs(observed['mrr25']-reference['mrr_at_25'])<1e-12)
    report['posthoc_truth_pool']={'usage':'Evaluation-only explanation after blind gate rosters were sealed. No truth membership was available when choosing an arm. This is native stored-key global membership without a query-specific mass-window filter, distinct from previous measured-window coverage.',
                                  'pool_sha256':POOL_SHA,'original_scoring_inputs':label_hashes,'panels':metrics,
                                  'mb110_independent_source':control,'mb110_matches_original':agreement}
    report['pre_stratum_rows_sha256']=report['per_query_sha256']
    with file.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(reader[0]));writer.writeheader();writer.writerows(reader)
    report['per_query_sha256']=digest(file);previous.write_text(json.dumps(report,indent=2)+'\n')
