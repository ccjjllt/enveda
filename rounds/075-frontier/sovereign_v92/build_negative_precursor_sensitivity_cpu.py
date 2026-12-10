"""Measure how the compact mass-only insertion reacts to precursor error."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


SLUG = 'enveda-075-wave104-negative-precursor-sensitivity'
BASE_SHA = '14e95d43dc34c7f77dc5eb87ff84fe5e1091b3b8dae042f9209dabb75e3bac2f'
PARENT_REF = 'zhuating/enveda-075-wave97-negative-spectrum-tic/2'
PARENT_SHA = '1e9cf8b2e62aef7bed480d944038742031b7d545ba5d0b242642a632536d2bfb'


RUN = r'''
import pyarrow.compute as pc
import pyarrow.parquet as pq

PROTON = 1.007276466621
TRAIN_SAMPLE_PER_SOURCE = 256
OFFSETS = (-5,-3,-1,0,1,3,5)


def candidate_pool(parent, data):
    tolerance = parent * 15e-6
    smiles, support, mass, index = data
    low,high = np.searchsorted(mass,[parent-tolerance,parent+tolerance])
    records, keys = {},set()
    for i in index[low:high]:
        add_candidate(records,keys,'compact',str(smiles[i]),float(support[i]),parent,tolerance)
    return records


def mass_choice(candidates, head5, parent, ambiguity_ppm=0.):
    offers = [(abs(value[3]-parent)*1e6/parent, -value[2],key)
              for key,value in candidates.items() if key not in head5]
    if not offers:
        return []
    if ambiguity_ppm==0.:
        return [min(offers)[2]]
    best_error=min(item[0] for item in offers)
    return [min((item for item in offers if item[0]<=best_error+ambiguity_ppm),
                key=lambda item:(item[1],item[0],item[2]))[2]]


def errors(values):
    values=np.asarray(values,dtype=float)
    values=values[np.isfinite(values)]
    if not len(values):
        return dict(n=0)
    abs_values=np.abs(values)
    return dict(n=len(values), median_signed_ppm=float(np.median(values)),
                absolute_ppm_quantiles=np.quantile(abs_values,[.10,.50,.90,.95]).tolist(),
                below_ppm={str(cut):int(np.count_nonzero(abs_values<=cut)) for cut in (.02,.1,.25,.5,1.,3.,5.)})


def sample_train():
    path=next(p for p in INPUT.rglob('train.parquet') if p.parent.name.lower()=='enveda-casmi26-molecule-id-mass-spectra')
    cols=['ingest_lib','inchikey14','normalized_smiles','adduct','precursor_mz','precursor_error_ppm']
    sources=defaultdict(dict)
    for batch in pq.ParquetFile(path).iter_batches(columns=cols,batch_size=65536):
        mask=pc.equal(batch.column(3),'[M-H]-')
        for row in batch.filter(mask).to_pylist():
            key=row['inchikey14']
            if key and row['normalized_smiles'] and row['precursor_mz'] and row['ingest_lib']:
                sources[row['ingest_lib']].setdefault(key,(row['precursor_mz'],row['normalized_smiles'],row['precursor_error_ppm']))
    result={}
    for name,data in sorted(sources.items()):
        keys=sorted(data,key=lambda key:hashlib.sha256(key.encode()).digest())[:TRAIN_SAMPLE_PER_SOURCE]
        recalculated,supplied=[],[]
        for key in keys:
            precursor,smiles,metadata=data[key]
            mol=Chem.MolFromSmiles(smiles)
            if mol is None or Chem.GetFormalCharge(mol) or '.' in smiles or not math.isfinite(precursor):
                continue
            parent=float(ExactMolWt(mol))
            if parent>10.:
                recalculated.append((precursor+PROTON-parent)*1e6/parent)
                if metadata is not None:
                    supplied.append(metadata)
        result[name]=dict(available_identities=len(data),recalculated=errors(recalculated),supplied=errors(supplied))
    return result


panel_path=find_file(PANEL_MOUNT,'negative_scaffold_panel.json')
panel=json.loads(pinned_file(panel_path,PANEL_SHA).read_bytes())
pins=panel['output_sha256']
anchor_path=find_file(PARENT_MOUNT,'negative_spectrum_tic_report.json')
parent_report=json.loads(pinned_file(anchor_path,PARENT_SHA).read_bytes())
if parent_report['panel_sha256']!=PANEL_SHA or parent_report['all']['n']!=35:
    raise ValueError('The frozen mass-only reference differs.')
blind_parent=pinned_file(anchor_path.with_name('negative_spectrum_tic_blind.json'),parent_report['predictions_sha256'])
baseline={row['mid']:row['compact'] for row in json.loads(blind_parent.read_bytes())}
queries=pd.read_parquet(pinned_file(panel_path.with_name('pipeline_queries.parquet'),pins['pipeline_queries.parquet']))
if set(queries['adduct'])!={'[M-H]-'}:
    raise ValueError('Expected only singly deprotonated acquisitions.')
parents=queries.groupby('molecule_id')['precursor_mz'].median()+PROTON
compact=grab_pool()
cases={}
for mid,parent in parents.items():
    old=baseline[mid]['head5']
    choices=candidate_pool(parent,compact)
    proposals={f'offset_{offset:+d}ppm':add_at_five(old,mass_choice(choices,old,parent*(1+offset*1e-6)))
               for offset in OFFSETS}
    proposals['ambiguity_0.5ppm']=add_at_five(old,mass_choice(choices,old,parent,.5))
    proposals['ambiguity_1ppm']=add_at_five(old,mass_choice(choices,old,parent,1.))
    cases[mid]=dict(head5=old,wave97_mass=baseline[mid]['mass_slot5'],**proposals)

sealed=json.dumps(cases,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
(OUT/'negative_precursor_sensitivity_blind.json').write_bytes(sealed)
pin=hashlib.sha256(sealed).hexdigest()
print('[negative-precursor-sensitivity] sealed',pin,flush=True)
labels=pd.read_parquet(pinned_file(panel_path.with_name('labels.parquet'),pins['labels.parquet']))
truth={str(row.molecule_id):official_digest_and_scaf(row.truth_smiles)[0] for row in labels.itertuples(index=False)}
delta=[]
for row in labels.itertuples(index=False):
    target=float(ExactMolWt(Chem.MolFromSmiles(row.truth_smiles)))
    delta.append((parents[row.molecule_id]-target)*1e6/target)
if len(cases)!=35 or set(truth)!=set(cases):
    raise ValueError('Acquisitions and sealed ranking report do not have the same roster.')
results, metrics={},{}
for arm in next(iter(cases.values())):
    values=np.asarray([reciprocal(row[arm],truth[key]) for key,row in cases.items()])
    metrics[arm]=values
    results[arm]=dict(mrr25=float(values.mean()),**bootstrap(values-metrics['head5']),
                      top25=sum(truth[key] in row[arm] for key,row in cases.items()),
                      changes=sum(row[arm]!=row['head5'] for row in cases.values()))
for magnitude in (1,3,5):
    each_sign=(metrics[f'offset_+{magnitude}ppm']+metrics[f'offset_-{magnitude}ppm'])/2
    results[f'offset_±{magnitude}ppm']=dict(mrr25=float(each_sign.mean()),**bootstrap(each_sign-metrics['head5']))
report=dict(status='AUDITED',competition_submission=False,n=len(cases),panel_sha256=PANEL_SHA,
            parent_report_sha256=PARENT_SHA,predictions_sha256=pin,
            mass_only_match_to_w97=sum(row['offset_+0ppm']==row['wave97_mass'] for row in cases.values()),
            discovery_residuals=errors(delta),negative_training_residuals=sample_train(),
            fixed_roster_assumption='Candidate membership is held at the original precursor window across offsets.',
            arms=results,elapsed_s=round(time.monotonic()-START,3))
raw=json.dumps(report,indent=2,sort_keys=True,allow_nan=False).encode()
(OUT/'negative_precursor_sensitivity_report.json').write_bytes(raw)
print('[negative-precursor-sensitivity] complete',hashlib.sha256(raw).hexdigest(),flush=True)
'''


def build(tic, output):
    raw=(tic/'run.py').read_bytes()
    if sha256(raw).hexdigest()!=BASE_SHA:
        raise ValueError('Expected the exact Wave-97 v2 runtime.')
    source=raw.decode()
    core=source.split("module_dir =",1)[0].replace('import torch\n','')
    names={'grab_pool','add_candidate','pinned_file','reciprocal','bootstrap','official_digest_and_scaf','add_at_five'}
    helpers='\n\n'.join(ast.get_source_segment(source,node) for node in ast.parse(source).body
                         if isinstance(node,ast.FunctionDef) and node.name in names)
    settings=(f"PARENT_SHA={PARENT_SHA!r}\nPARENT_MOUNT={PARENT_REF.split('/')[1]!r}\n"
              "PANEL_MOUNT='enveda-075-wave90-negative-scaffold-panel'\nfrom hashlib import file_digest")
    runtime='\n\n'.join((core,settings,helpers,RUN))
    compile(runtime,SLUG,'exec')
    meta=json.loads((tic/'kernel-metadata.json').read_text())
    meta.update(id=f'zhuating/{SLUG}',title=SLUG,enable_gpu=False,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                kernel_sources=[meta['kernel_sources'][0],PARENT_REF])
    meta.pop('machine_shape')
    output.mkdir(parents=True,exist_ok=False)
    (output/'run.py').write_text(runtime)
    (output/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tic',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    build(args.tic,args.out)
