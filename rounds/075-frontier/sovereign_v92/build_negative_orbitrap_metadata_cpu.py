"""Isolate the effect of a verified Orbitrap instrument token on compact ranking."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


SLUG = 'enveda-075-wave102-negative-orbitrap-token'
BASE_SHA = '14e95d43dc34c7f77dc5eb87ff84fe5e1091b3b8dae042f9209dabb75e3bac2f'
METADATA_REF = 'zhuating/enveda-075-wave101-negative-acquisition-metadata/1'
METADATA_SHA = '592e6d1cf196f71c5fd7014fec9899c943c644e6b246b80185f25b66e9eca3d5'


RUN = r'''
STANDARD = ('native', 'orbitrap', 'masked')
TRACKED_MODELS = {'Exploris 240 Orbitrap Thermo Scientific','Exploris 240 Thermo Scientific','QExactive Plus'}


def freeze_candidates(parent, pool):
    tolerance = parent * 15e-6
    smiles, prior, masses, index = pool
    low, high = np.searchsorted(masses, [parent-tolerance,parent+tolerance])
    candidates, allowed = {}, set()
    for i in index[low:high]:
        add_candidate(candidates,allowed,'compact',str(smiles[i]),float(prior[i]),parent,tolerance)
    return candidates


def change_instrument(scans, name):
    return [dict(scan,instrument_type=name) for scan in scans]


def grade(cases, gold, variants):
    stock = np.asarray([reciprocal(row['stock'],gold[row['mid']]) for row in cases])
    output, scores = {}, {}
    for variant in variants:
        lists = [row['variants'][variant] for row in cases]
        rank = [reciprocal(order,gold[row['mid']]) for row,order in zip(cases,lists,strict=True)]
        slot = np.asarray([reciprocal(add_at_five(row['stock'],order),gold[row['mid']])
                           for row,order in zip(cases,lists,strict=True)])
        scores[variant] = (np.asarray(rank),slot)
        output[variant] = dict(mrr25=float(scores[variant][0].mean()), slot5_mrr25=float(slot.mean()),
                               slot5_vs_head5=bootstrap(slot-stock),
                               actions=sum(add_at_five(row['stock'],order)!=row['stock'] for row,order in zip(cases,lists,strict=True)),
                               top1=sum(a[:1]==[gold[row['mid']]] for row,a in zip(cases,lists,strict=True)),
                               top5=sum(gold[row['mid']] in a[:5] for row,a in zip(cases,lists,strict=True)))
    contrasts = {}
    for arm in variants:
        if arm=='orbitrap':
            continue
        contrasts[f'orbitrap_vs_{arm}'] = dict(ranking=bootstrap(scores['orbitrap'][0]-scores[arm][0]),
                                              slot5=bootstrap(scores['orbitrap'][1]-scores[arm][1]))
    return dict(n=len(cases),head5_mrr25=float(stock.mean()),variants=output,contrasts=contrasts)


hardware_path = find_file(METADATA_MOUNT,'negative_acquisition_metadata_report.json')
hardware = json.loads(pinned_file(hardware_path,METADATA_SHA).read_bytes())
if (hardware['panel_sha256'] != PANEL_SHA or hardware['scans'] != 35
        or set(hardware['instrument_names']) != TRACKED_MODELS
        or sum(hardware['instrument_names'].values()) != 35):
    raise ValueError('The frozen instrument attestation differs.')

panel_path = find_file(PANEL_MOUNT,'negative_scaffold_panel.json')
panel = json.loads(pinned_file(panel_path,PANEL_SHA).read_bytes())
pins = panel['output_sha256']
query_path = pinned_file(panel_path.with_name('pipeline_queries.parquet'),pins['pipeline_queries.parquet'])
queries = pd.read_parquet(query_path)
if set(queries['instrument_type']) != {'LC-ESI-QFT'} or set(queries['adduct']) != {'[M-H]-'}:
    raise ValueError('Unexpected coarse acquisition metadata.')
groups = {str(mid):frame.to_dict('records') for mid,frame in queries.groupby('molecule_id',sort=True)}
parents = {mid:float(np.median([neutral_mass_from_adduct(scan['precursor_mz'],scan['adduct']) for scan in scans]))
           for mid,scans in groups.items()}
stock = wide_parent()
if set(groups) != set(stock) or len(groups) != 35:
    raise ValueError('C34 and instrument audit refer to different queries.')
if tuple(feature_module.parse_instrument(v) for v in ('LC-ESI-QFT','Orbitrap','unknown')) != (4,2,0):
    raise ValueError('The pinned scorer does not map the expected instrument tokens.')
compact_pool = grab_pool()
cases, parity = [], None
for mid,scans in groups.items():
    records = freeze_candidates(parents[mid],compact_pool)
    keys = list(records)
    candidates = [row[0] for row in records.values()]
    views = dict(native=scans,orbitrap=change_instrument(scans,'Orbitrap'),masked=change_instrument(scans,'unknown'))
    donor = paired_wrong(groups,parents,mid)
    if donor:
        views['orbitrap_wrong'] = change_instrument(donor,'Orbitrap')
    if parity is None and candidates:
        sample = candidates[:32]
        reference = scorer.score_candidates(scans,sample)
        shared = score_views(scorer,{'native':scans},sample)['native']
        finite = np.isfinite(reference)
        if not np.array_equal(finite,np.isfinite(shared)) or not np.allclose(reference[finite],shared[finite],rtol=1e-5,atol=1e-5):
            raise ValueError('Compact shared-encoding CPU scores differ from the scorer.')
        if finite.any():
            parity = dict(count=int(finite.sum()),max_abs_error=float(np.max(np.abs(reference[finite]-shared[finite]))))
    scores = score_views(scorer,views,candidates)
    orders = {name:rerank(values,keys,records,set(),parents[mid]) for name,values in scores.items()}
    cases.append(dict(mid=mid,stock=stock[mid],variants=orders,n_candidates=len(candidates)))
    scorer._mol_cache.clear()

predictions = json.dumps(cases,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
(OUT/'negative_orbitrap_token_blind.json').write_bytes(predictions)
pin = hashlib.sha256(predictions).hexdigest()
print('[negative-orbitrap-token] sealed',pin,flush=True)
label_path = pinned_file(panel_path.with_name('labels.parquet'),pins['labels.parquet'])
truth = {str(row.molecule_id):official_digest_and_scaf(row.truth_smiles)[0]
         for row in pd.read_parquet(label_path).itertuples(index=False)}
paired = [row for row in cases if 'orbitrap_wrong' in row['variants']]
report = dict(status='SCORED',competition_submission=False,panel_sha256=PANEL_SHA,metadata_sha256=METADATA_SHA,
              c34_parent_sha256=WIDE_REPORT_SHA,predictions_sha256=pin,parity=parity,
              candidate_count=sum(row['n_candidates'] for row in cases),
              all=grade(cases,truth,STANDARD),paired=grade(paired,truth,(*STANDARD,'orbitrap_wrong')) if paired else None,
              changed_orders=sum(row['variants']['orbitrap']!=row['variants']['native'] for row in cases),
              elapsed_s=round(time.monotonic()-START,3))
data = json.dumps(report,indent=2,sort_keys=True,allow_nan=False).encode()
(OUT/'negative_orbitrap_token_report.json').write_bytes(data)
print('[negative-orbitrap-token] complete',hashlib.sha256(data).hexdigest(),flush=True)
'''


def build(base, output):
    original = (base/'run.py').read_bytes()
    if sha256(original).hexdigest() != BASE_SHA:
        raise ValueError('The verified TIC runtime is required.')
    source = original.decode()
    core = source.split('\ndef zscore',1)[0]
    core = core.replace("if not torch.cuda.is_available():\n    raise RuntimeError('Expected an enabled Kaggle CUDA device.')\n",'')
    core = core.replace("device='cuda'", "device='cpu'")
    names = {'zscore','grab_pool','add_candidate','pinned_file','paired_wrong','reciprocal','bootstrap',
             'official_digest_and_scaf','project','score_views','rerank','wide_parent','add_at_five'}
    helpers = '\n\n'.join('\n'.join(source.splitlines()[min([node.lineno,*[d.lineno for d in node.decorator_list]])-1:node.end_lineno])
                          for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name in names)
    helpers = helpers.replace('    torch.cuda.synchronize()\n','')
    helpers = helpers.replace("with torch.autocast(device_type='cuda',dtype=torch.float16):",'with nullcontext():')
    header = (f'METADATA_SHA={METADATA_SHA!r}\nMETADATA_MOUNT={METADATA_REF.split("/")[1]!r}\n'
              "PANEL_MOUNT='enveda-075-wave90-negative-scaffold-panel'\nfrom hashlib import file_digest\n"
              'from contextlib import nullcontext\nimport features_v90 as feature_module\nTIMINGS=defaultdict(float)')
    runtime = '\n\n'.join((core,header,helpers,RUN))
    compile(runtime,SLUG,'exec')
    metadata = json.loads((base/'kernel-metadata.json').read_text())
    metadata.update(id=f'zhuating/{SLUG}',title=SLUG,enable_gpu=False)
    metadata.pop('machine_shape')
    metadata['kernel_sources'].append(METADATA_REF)
    output.mkdir(parents=True,exist_ok=False)
    (output/'run.py').write_text(runtime)
    (output/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args = cli.parse_args()
    build(args.base,args.out)
