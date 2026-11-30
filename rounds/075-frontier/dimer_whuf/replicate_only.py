"""Use the native median mass and max-over-native-scans rule for the lone WHUF replicate pair."""
import json
import numpy as np
import retrieve


def run(tmp,out):
    a=json.loads((tmp/'replicate.json').read_bytes());assert len(a['spectra'])==2
    def inputs(_):
        targets=[];signals=[]
        for r in a['spectra']:
            p=r['precursor_mz'];ion=retrieve.ION[r['adduct']];targets.append(p-ion);x,y=zip(*r['peaks']);v=retrieve.peaks(x,y,p)
            if v:signals.append((ion,*v))
        return {a['id']:float(np.median(targets))},{a['id']:signals}
    retrieve.query_inputs=inputs;retrieve.run(tmp,out)
    s=json.loads((out/'dimer_seal.json').read_bytes());assert s['queries']==1 and len(s['per_query'])==1
    (out/'whuf_replicate_seal.json').write_text(json.dumps(dict(status='sealed',members=a['members'],group_id=a['id'],native=s,
        inputs_sha256=retrieve.digest(tmp/'replicate.json'),algorithm_sha256=retrieve.digest(tmp/'retrieve.py'),scope='Only the one previously frozen pair of repeat spectra is aggregated, anonymously, before scoring.'),indent=2)+'\n')
