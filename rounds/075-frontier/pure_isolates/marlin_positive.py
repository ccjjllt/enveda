"""Decode measured positive-mode MS2 using the top ranked blind formula and the archived MARLIN(MIST) weights."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np
import torch
import yaml

from marlin_runtime import runtime,strict_decoder,locate,verify,digest,MIST_SHA,DECODER_SHA
from metric_keys import identity_function

def run(tmp,out):
    stage,src=runtime(tmp)
    from rdkit import RDLogger
    from mist import utils
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula
    from marlin.chem.mass_features import neutral_mass_from_precursor
    from marlin.encoders import MistEncoder
    from dlm.utils.benchmark_utils import binarize_fingerprint
    from math import prod

    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    base=Path(__file__).parent
    formula_seal=json.loads((base/'formula_seal.json').read_bytes())
    ranks=json.loads(verify(base/'formula_ranks.json',formula_seal['ranks_sha256']).read_bytes())
    payload=verify(base/'spectra.json',formula_seal['input_sha256']).read_bytes()
    scans=json.loads(payload)
    positives=[s for s in scans if (s['ion_type'],s['polarity'])==('[M+H]+','Positive')]
    if len(positives)!=1 or len(scans)!=3:
        raise ValueError('Anonymous cohort changed')
    scan=positives[0]
    q=scan['query_id']
    ordered=ranks[q]
    if ordered[0]['rank']!=1:
        raise ValueError('Invalid first blind formula')
    formula=ordered[0]['formula']
    if prod(int(n or 1)+1 for _,n in re.findall(r'([A-Z][a-z]?)(\d*)',formula))>4_000_000:
        raise ValueError('Blind formula exceeds the existing MIST subformula memory budget')
    weights=verify(locate('mist_canopus.pt','frigidckpts-casmi26'),MIST_SHA)
    config=yaml.safe_load((src/'marlin/configs/infer_nplib1_mist.yaml').read_text())['mist_encoder']
    config['checkpoint']=str(weights)
    encoder=MistEncoder(config,'cpu',threshold=.187)
    state=torch.load(weights,map_location='cpu',weights_only=False)
    raw=state.get('state_dict',state)
    sd={name.removeprefix('encoder.'):v for name,v in raw.items() if name.startswith('encoder.')} or raw
    trained=dict(encoder.model.named_parameters())
    if not trained or any(name not in sd or not torch.equal(param,sd[name]) for name,param in trained.items()):
        raise ValueError('MIST learned weights differ')
    del state,raw,sd,trained
    if scan['instrument']!='qTof' or utils.instrument_to_type['Q-ToF (LCMS)']!='qtof':
        raise ValueError('Unsupported measured instrument')
    peaks=np.asarray(scan['peaks'],dtype=np.float64)
    processed=utils.process_spec_file({'parentmass':scan['precursor_mz']},[('ms2',peaks)],max_peaks=50,max_inten=.001)
    subforms=utils.get_output_dict(q,processed,formula,'ppm',20,scan['ion_type'])
    subdir=tmp/'subformulae';subdir.mkdir()
    (subdir/(q+'.json')).write_text(json.dumps(subforms))
    sample=Spectra(spectra_name=q,spectra_formula=formula,instrument='Q-ToF (LCMS)')
    feats=PeakFormula(subform_folder=str(subdir),cls_type='ms1',magma_modulo=512,inten_transform='float')
    prob=encoder.predict_proba(batch=feats.collate_fn([feats.featurize(sample)]))
    fp=binarize_fingerprint(prob,.187).reshape(-1)
    if fp.shape!=(4096,) or not np.isfinite(prob).all() or not np.logical_or(fp==0,fp==1).all():
        raise ValueError('Invalid measured-spectrum fingerprint')
    del encoder
    mass=neutral_mass_from_precursor(scan['precursor_mz'],scan['ion_type'])
    device=torch.device('cpu')
    start=time.monotonic();generator=strict_decoder(stage,device);cold=time.monotonic()-start
    torch.manual_seed(int.from_bytes(sha256(('marlin-mist-c34-20261128'+q).encode()).digest()[:4],'big'))
    accepted=[]
    elapsed=[]
    for i in range(4):
        start=time.monotonic()
        draw=generator.generate(target_mass=mass,isotope=None,fingerprint=fp.astype(np.float32),num_candidates=16,
                                ppm_tol=10.,softmax_temp=1.,enable_mass_shell_prune=True,h_slack=4.,use_kv_cache=True,
                                fp_diversity=1.,fp_drop_rate=.3)
        accepted.extend(draw['candidates']);elapsed.append(time.monotonic()-start)
        print('draw batch',i+1,round(elapsed[-1],2),'accepted',sum(bool(c.get('accepted')) for c in accepted),flush=True)
    ranked=generator.rank(accepted,fp,fp_bits=4096,fp_radius=2)
    metric=identity_function()
    rows=[]
    for i,r in enumerate(ranked[:25],1):
        identity=metric(r['smiles'])
        if identity is None or abs(r['mass_err_ppm'])>10.000001:
            raise ValueError('Invalid structure output')
        rows.append(dict(rank=i,smiles=r['smiles'],metric_key=identity[0],metric_heavy=identity[1],
                         spectrum_fp_tanimoto=float(r['tanimoto_to_f']),mass_error_ppm=float(r['mass_err_ppm'])))
    file=out/'positive_ranked_structures.json'
    file.write_text(json.dumps({q:rows},indent=2,allow_nan=False)+'\n')
    timing=dict(status='sealed',device=str(device),accepted=sum(bool(c.get('accepted')) for c in accepted),distinct_decoder_ranked=len(ranked),draws=64,
                top25=len(rows),sampling_seconds=elapsed,cold_seconds=cold,query_id=q,scan_id=scan['scan_id'],
                raw_peaks=len(peaks),assigned_subformulae=len((subforms['output_tbl'] or {}).get('formula',[])),
                on_bits=int(fp.sum()),formula_condition=ordered[0]['formula'],formula_rank=1,inputs_sha256=digest(base/'spectra.json'),
                formula_ranks_sha256=formula_seal['ranks_sha256'],input_formula_seal_sha256=digest(base/'formula_seal.json'),
                measured_neutral_mass=mass,source_checkpoint_sha256=DECODER_SHA,encoder_sha256=MIST_SHA,ranked_sha256=digest(file),
                driver_sha256=digest(Path(__file__)),scorer_keys='Official 2026.03.3 normalized key and heavy atom composition.')
    (out/'positive_structure_seal.json').write_text(json.dumps(timing,indent=2)+'\n')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder),Path('/kaggle/working'))
