"""Hash-select Class 1 controls before seeing cross-source rankings."""
import json
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from rdkit.Chem.Scaffolds import MurckoScaffold

COUNT=48
SALT='enveda-075-class1-vt-guard-20261128'


def prepare():
    train,=(p for p in Path('/kaggle/input').rglob('train.parquet') if COMP in [part.lower() for part in p.parts])
    grouped,answers,inventory=queries(train)
    assert len(grouped)==234
    selected=sorted(grouped,key=lambda q:sha256((SALT+'/'+q).encode()).digest())[:COUNT]
    real=pq.read_table(train,filters=[('ingest_lib','=',QUERY_LIBRARY)]).to_pylist()
    rows=[];labels=[];structures={}
    for qid in selected:
        raw={}
        for row in real:
            desc=describe(row['normalized_smiles'])
            if not desc or desc[0]!=answers[qid][0] or norm(row['instrument_type'])!=QUERY_INSTRUMENT:continue
            spec=peaks(row,True)
            if spec is not None:
                raw.setdefault((row['adduct'],float(row['precursor_mz']),spec[4]),row)
                structures[qid]=row['normalized_smiles']
        for number,(ad,mass,spec) in enumerate(grouped[qid]):
            row=raw[ad,mass,spec[4]]
            query={k:v for k,v in row.items() if k not in ('ingest_lib','normalized_smiles','inchikey','inchikey14','molecular_formula',
                                                           'adduct_orig','num_peaks','precursor_error_ppm')}
            query.update(molecule_id=qid,spectrum_id=f's_{qid}_{number}')
            rows.append(query)
        mol=Chem.MolFromSmiles(structures[qid]);Chem.RemoveStereochemistry(mol)
        scaffold=MurckoScaffold.GetScaffoldForMol(TAUT.Canonicalize(mol))
        group=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else '@acyclic'
        labels.append(dict(molecule_id=qid,truth_key=answers[qid][0].split('|')[0],truth_smiles=structures[qid],
                           source=QUERY_LIBRARY,scaffold=group))
    assert len(labels)==COUNT
    test_schema=pq.read_schema(train.parent/'test.parquet').names
    pd.DataFrame(rows)[test_schema].to_parquet(WORK/'test.parquet',index=False)
    pd.DataFrame({'molecule_id':selected,'smiles':'CCO'}).to_csv(WORK/'sample_submission.csv',index=False)
    pd.DataFrame(labels).to_parquet(WORK/'score_labels.parquet',index=False)
    (WORK/'holdout.json').write_text(json.dumps(dict(blocked_sources=['enveda','nist'],blocked_keys=[],blocked_scaffolds=[],block_acyclic=False))+'\n')
    result=dict(source='enveda-np-examples/timsTOF',original_identities=len(grouped),molecule_count=len(selected),
                spectrum_count=len(rows),salt=SALT,selection='lowest SHA256(salt/query ID) on entire 234-identity roster',
                truth_structure_exclusion=False,original_query_counts=inventory,
                generic_scaffolds=len({r['scaffold'] for r in labels}),molecule_sources={QUERY_LIBRARY:COUNT},
                output_sha256={f:sha256((WORK/f).read_bytes()).hexdigest() for f in
                                ['test.parquet','sample_submission.csv','score_labels.parquet','holdout.json']})
    (WORK/'class1_freeze.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':prepare()
