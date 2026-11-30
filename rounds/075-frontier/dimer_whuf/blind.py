"""Apply the frozen dimer retrieval unchanged to every anonymous WHUF42 measurement."""
from collections import defaultdict
import json
from pathlib import Path
import retrieve


def run(scratch,out):
    spectra=json.loads((scratch/'whuf_spectra.json').read_bytes());assert len(spectra)==42
    def inputs(_):
        targets={};signals=defaultdict(list)
        for row in spectra:
            if set(row)!={'query','adduct','precursor_mz','peaks'} or row['adduct']!='[M+H]+':raise ValueError('Bad blinded input')
            mid=row['query'];p=float(row['precursor_mz']);mass_shift=retrieve.ION[row['adduct']]
            if mid in targets:raise ValueError('Duplicate WHUF spectrum')
            targets[mid]=p-mass_shift
            x,y=zip(*row['peaks']);scan=retrieve.peaks(x,y,p)
            if scan:signals[mid].append((mass_shift,*scan))
        return targets,signals
    retrieve.query_inputs=inputs
    retrieve.run(scratch,out)
    original=json.loads((out/'dimer_seal.json').read_bytes());assert original['queries']==42
    seal={'status':'sealed','cohort':'WHUF42','inputs_sha256':retrieve.digest(scratch/'whuf_spectra.json'),'algorithm_sha256':retrieve.digest(scratch/'retrieve.py'),
          'original_archive':original,'roster':'All 42 frozen singly protonated pure-isolate reference spectra; peaks, measured precursor and ion only. Previously inspected FT-21 graph topology. No spectral rank or prediction selected the cohort.'}
    (out/'whuf_dimer_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
