"""Freeze the unmodified C32 public fits as separate external models without releasing row-level features."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import time
import zipfile

os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import joblib
import numpy as np
import pyarrow.parquet as pq
import sklearn
from public_fit import fit_rankers, fit_pv_rankers

ASSETS = 'casmi26-attributed-v4g-reproduction-assets'
SIM = 'casmi26-simulated-ranker-rows'
PV = 'casmi26-ranker-features'
PV_SHA = '41ccec87fba5f8ab255aaf5a723567f25bd766064265c5cc2b83ba2cf15f57f8'


def file_at(slug, filename, bundled):
    hits = [p for p in Path('/kaggle/input').rglob(filename) if slug in p.parts and (ASSETS in p.parts) == bundled]
    if len(hits) != 1:
        raise ValueError(f'{slug}/{filename}: {len(hits)} copies for bundled={bundled}')
    return hits[0]


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def npz_layout(path):
    arrays = {}
    with zipfile.ZipFile(path) as z:
        for entry in z.namelist():
            with z.open(entry) as f:
                version = np.lib.format.read_magic(f)
                shape, _, dtype = np.lib.format._read_array_header(f,version)
                arrays[Path(entry).stem] = dict(shape=list(shape), dtype=str(dtype))
    return arrays


def main():
    out = Path('/kaggle/working')
    src = {'sim':file_at(SIM,'sim_rank_rows_nofp.npz',True),'pv':file_at(PV,'rank_train.npz',True)}
    standalone = {'sim':file_at(SIM,'sim_rank_rows_nofp.npz',False),'pv':file_at(PV,'rank_train.npz',False)}
    digests = {role:sha(path) for role,path in src.items()}
    assert digests == {role:sha(path) for role,path in standalone.items()} and digests['pv'] == PV_SHA
    layout = {role:npz_layout(path) for role,path in src.items()}
    sidecar = file_at(PV,'rank_train.parquet',False)
    pf = pq.ParquetFile(sidecar)
    fields = {f.name:str(f.type) for f in pf.schema_arrow}
    with np.load(src['sim'], allow_pickle=False) as z:
        sets=z['sets'].tolist()
        assert len(sets)==7 and set(np.unique(z['Q']))==set(range(7)) and all(isinstance(v,str) and len(v)<=11 for v in sets)
        query_sets={v:dict(candidate_rows=int((z['Q']==i).sum()),groups=int(np.unique(z['G'][z['Q']==i]).size)) for i,v in enumerate(sets)}
    report = dict(status='inspected', sim_query_sets=query_sets, inputs_sha256=digests, layout=layout, pv_sidecar=dict(sha256=sha(sidecar),rows=pf.metadata.num_rows,fields=fields),
                  public_inputs={'attributed':'dmitriigluzdov/'+ASSETS+'/9','sim':'megayak/'+SIM+'/4','pv':'prvsiyan/'+PV+'/7'},
                  runtime=dict(sklearn=sklearn.__version__,numpy=np.__version__,joblib=joblib.__version__),
                  exposure='No private E180 inputs. This reproduces the published serving fit over precomputed rows with unresolved source/identity exposure. Raw training arrays and query grouping maps are not released.')
    manifest = out/'ranker_manifest.json'
    def save():
        manifest.write_text(json.dumps(report,indent=2)+'\n')
    save();print('C32 layout',layout,fields,flush=True)
    # Stop for explicit mapping if the original NPZ or sibling parquet contains molecular identity-bearing fields.
    suspicious = [k for k,t in fields.items() if any(s in k.lower() for s in ('smiles','inchi','scaffold','accession','molecule','source')) or 'string' in t]
    for role, arrays in layout.items():
        for key, info in arrays.items():
            if key.lower() in ('blocks','names','feature_names','feat_names','features','sets'):
                continue
            if info['dtype'].startswith(('<U','|S','object')) or any(s in key.lower() for s in ('smiles','inchi','scaffold','accession','molecule','source')):
                suspicious.append(role+'/'+key)
    if suspicious:
        report.update(status='needs_row_mapping_review',fields_to_trace=suspicious);save();return
    start = time.monotonic()
    (out/'pretrained').mkdir()
    files = {}
    for label,fit,expected in [('sim',fit_rankers,12),('pv',fit_pv_rankers,8)]:
        models,extra = fit(str(src[label]))
        assert len(models) == expected and all(hasattr(m,'predict_proba') and len(m.classes_)==2 for m in models)
        p = out/'pretrained'/('c32_'+label+'.joblib')
        joblib.dump((models,extra),p,compress=3)
        files[str(p.relative_to(out))] = sha(p)
    report.update(status='sealed_external_pretraining',files=files,seconds=time.monotonic()-start,
                  interface='joblib.load(pretrained/c32_sim.joblib) -> (12 estimators, ordered blocks); joblib.load(pretrained/c32_pv.joblib) -> (8 estimators, feature count).',
                  classification='Public labeled candidate rows, shared external pretraining for the two arms. Megayak identifies seven competition training collections as its query sources. Original per-molecule structures and historical spectral references are unbound. Prvsiyan NP250 and hard569 indexes do not identify every historical record. Not claimed heldout-clean.')
    save();print('C32 models frozen',files,flush=True)


if __name__ == '__main__':
    main()
