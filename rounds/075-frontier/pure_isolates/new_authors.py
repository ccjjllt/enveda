"""Validate three original GNPS spectra and independent NMR structure cards for two new fungal isolates."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

SOURCES={
    'CCMSLIB00017469764':dict(name='Paecilamide',key='CUDGZQLYLSTDTK-UHFFFAOYSA-N',card='NP0354136',pi='Melong Raduis',collector='Melong Raduis',
        manuscript='https://doi.org/10.1016/j.phytol.2026.104253',adduct='[M+H]+',source_token='paecilamide.mgf',compound='1',
        structure='CCCCC1=CC=C(N=C1)C(=O)NCCCC(=O)NCCCC(O)=O',formula='C18H27N3O4'),
    'CCMSLIB00018115627':dict(name='anthracaurisin A',key='RGJXGGKEBQNIQH-IUTXIYRXSA-N',card='NP0353960',pi='Sandra Loesgen',collector='Bastien Petit',
        manuscript='https://doi.org/10.1021/acs.jnatprod.6c00531',adduct='[M-H]-',source_token='anthrac_A_neg_cid45_mz553_sample2',compound='6',
        structure='[H][C@@]1([C@H](C)[C@@]2(C)[C@@H]3[C@H]([C@@H](OC(C)=O)C(O)=C2C1=O)C3(C)C)[C@@]1([H])[C@H](C)[C@@]2(C)[C@@H]3[C@H]([C@@H](OC(C)=O)C(O)=C2C1=O)C3(C)C',formula='C32H42O8'),
}
SOURCES['CCMSLIB00018115628']={**SOURCES['CCMSLIB00018115627'],'source_token':'anthrac_A_neg_cid15_mz553_sample2'}


def assemble(directory,out):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    rows=[];traces=[]
    for sid,ref in SOURCES.items():
        path=directory/(sid+'.json')
        data=json.loads(path.read_bytes());a=data['annotations'][0];sp=data['spectruminfo']
        if (a['SpectrumID']!=sid or sp['library_membership']!='GNPS-LIBRARY' or sp['ms_level']!='2'
                or a['Compound_Name'].casefold()!=ref['name'].casefold() or a['Compound_Source']!='Isolated'
                or a['PI']!=ref['pi'] or a['Data_Collector']!=ref['collector'] or ref['source_token'] not in sp['source_file']):
            raise ValueError('Source identity and physical sample evidence disagree: '+sid)
        molecule=Chem.MolFromSmiles(ref['structure'])
        if Chem.MolToInchiKey(molecule)!=ref['key'] or CalcMolFormula(molecule)!=ref['formula']:
            raise ValueError('Structure disagrees with independent NMR card: '+sid)
        if sid=='CCMSLIB00017469764' and Chem.MolToInchiKey(Chem.MolFromSmiles(a['Smiles']))!=ref['key']:
            raise ValueError('The original Paecilamide GNPS structure changed')
        peaks=json.loads(sp['peaks_json']);count=len(peaks)
        if (count<3 or not all(len(x)==2 and all(math.isfinite(v) for v in x) and x[0]>0 and x[1]>=0 for x in peaks)
                or max(x[1] for x in peaks)<=0):raise ValueError('Insufficient actual MS2 data: '+sid)
        precursor=float(a['Precursor_MZ'])
        rows.append(dict(molecule_id=sid,scan=sp['scan'],smiles=ref['structure'],adduct=ref['adduct'],compound_key=ref['key'],
                         source_injection=sp['source_file'],precursor_mz=precursor,peaks=peaks,collision_energy_ev=None))
        traces.append(dict(compound=ref['name'],compound_in_publication=ref['compound'],spectrum_id=sid,
            gnps_url='https://gnps.ucsd.edu/ProteoSAFe/gnpslibraryspectrum.jsp?SpectrumID='+sid,
            source_response_sha256=sha256(path.read_bytes()).hexdigest(),gnps_upload=a['create_time'],author=a['Data_Collector'],pi=a['PI'],
            gnps_library_class=a['Library_Class'],gnps_material=a['Compound_Source'],source_injection=sp['source_file'],
            adduct=ref['adduct'],instrument=a['Instrument'],raw_peaks=count,measured_precursor=precursor,formula=ref['formula'],
            full_structure_key=ref['key'],structure_card='https://np-mrd.org/natural_products/'+ref['card'],nmr_publication=ref['manuscript']))
    out.mkdir(parents=True,exist_ok=True)
    path=out/'pure_isolate_bindings.json';path.write_text(json.dumps(rows,separators=(',',':'))+'\n')
    result=dict(status='verified',unique_normalized_targets=2,spectra=len(rows),sources=traces,bindings_sha256=sha256(path.read_bytes()).hexdigest(),
        provenance='GNPS individual submissions mark the physical materials Isolated, identify the acquisition scientist and original sample filename, and carry measured MS2 peaks. All three GNPS submissions are class 3 in GNPS curation; this differs from the CASMI competition definition. The evidence goes beyond that GNPS curation label via independent compound-level isolation/NMR sources. Anthracaurisin A has no SMILES in either GNPS entry: the original author paper explicitly associates the GNPS deposit and NP-MRD card with isolated compound 6. The two negative scans are two spectra of one chemical identity.',
        license={'direct_GNPS_reference_spectra':'CC0 under the direct-contribution terms','GNPS_terms':'https://ccms-ucsd.github.io/GNPSDocumentation/batchupload/','NP_MRD_structural_metadata':'CC BY-NC 4.0','NP_MRD_terms':'https://np-mrd.org/about'},
        dates={'paecilamide':'Crossref DOI created 2026-09-16, bibliographic issue 2026-12, journal 76:104253. The original GNPS entry is dated 2026-05-29.','anthracaurisin_A':'Journal article online 2026-06-11, original GNPS spectra 2026-06-18.'},
        limitations='No NCE/eV was inferred from filenames. No gold class-3 assignment or pretraining independence is assumed. Each target can already exist in a public identity or spectral database; direct source-library/reference masking is necessary for prospective use.')
    dest=out/'pure_isolate_receipt.json';dest.write_text(json.dumps(result,indent=2)+'\n');return sha256(dest.read_bytes()).hexdigest()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('directory',type=Path);cli.add_argument('out',type=Path)
    x=cli.parse_args();print(assemble(x.directory,x.out))
