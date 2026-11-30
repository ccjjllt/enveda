"""Release validated prediction-only files from the E180 prospective cohort to a separate private kernel."""
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil

import pandas as pd
import pyarrow.parquet as pq


def digest(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def blind(out,expected,energy_slug):
    inputs=Path('/kaggle/input')
    source,=(p for p in inputs.rglob('e180_prospective_energy.json') if energy_slug in p.parts)
    if digest(source)!=expected:raise ValueError('Energy recovery seal changed')
    doc=json.loads(source.read_bytes())
    folder=source.parent/'inference_files'
    columns=['molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']
    if doc['status']!='sealed' or set(doc['files'])!={'test.parquet','sample_submission.csv'}:
        raise ValueError('Not a sealed two-file release')
    for name,d in doc['files'].items():
        if digest(folder/name)!=d:raise ValueError('Changed anonymous artifact: '+name)
    if pq.ParquetFile(folder/'test.parquet').schema_arrow.names!=columns:raise ValueError('Additional/unexpected query columns')
    rows=pd.read_parquet(folder/'test.parquet',columns=['molecule_id','spectrum_id','adduct','collision_energy_ev'])
    sample=pd.read_csv(folder/'sample_submission.csv')
    if (len(rows)!=doc['selected_spectra'] or len(sample)!=doc['selected_molecules'] or not sample.molecule_id.is_unique
            or set(rows.molecule_id)!=set(sample.molecule_id) or not rows.spectrum_id.is_unique or not sample.smiles.eq('C').all()
            or not all(re.fullmatch('m_[a-f0-9]{28}',s) for s in rows.molecule_id)
            or not all(re.fullmatch('s_[a-f0-9]{28}',s) for s in rows.spectrum_id) or rows.adduct.eq('[M+H]+').any()):
        raise ValueError('Opaque IDs, counts, or non-protonated restriction changed')
    for name in doc['files']:
        shutil.copyfile(folder/name,out/name)
    public=dict(status='frozen',molecules=len(sample),spectra=len(rows),files=doc['files'],
                with_collision_energy=doc['spectra_with_unique_official_energy'],adducts=rows.adduct.value_counts().to_dict(),
                scope='Prediction-only prospective E180 holdout. No labels, original structure names, accession numbers, library source file or mapping are included.')
    (out/'blind_manifest.json').write_text(json.dumps(public,indent=2)+'\n')
    print(public,flush=True)
