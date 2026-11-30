"""Four-preselected-positive MS2 structure pilot, using an independently prepared public checkpoint on T4."""
from hashlib import sha256
import json,os,re,tempfile,time
from math import prod
from pathlib import Path
import numpy as np
import torch
import yaml

from marlin_runtime import runtime,strict_decoder,locate,verify,digest,MIST_SHA,DECODER_SHA
from metric_keys import identity_function

def fingerprint(scan,formula,encoder,tmp):
    from mist import utils
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula
    from dlm.utils.benchmark_utils import binarize_fingerprint
    if prod(int(n or 1)+1 for _,n in re.findall(r'([A-Z][a-z]?)(\d*)',formula))>4_000_000:
        return None,dict(status='subformula_budget_exceeded')
    if scan['instrument']!='qTof' or utils.instrument_to_type['Q-ToF (LCMS)']!='qtof':
        raise ValueError('Incompatible instrument')
    q=scan['query_id']
    peaks=np.asarray(scan['peaks'],dtype=np.float64)
    processed=utils.process_spec_file({'parentmass':scan['precursor_mz']},[('ms2',peaks)],max_peaks=50,max_inten=.001)
    label=utils.get_output_dict(q,processed,formula,'ppm',20,scan['ion_type'])
    (tmp/(q+'.json')).write_text(json.dumps(label))
    s=Spectra(spectra_name=q,spectra_formula=formula,instrument='Q-ToF (LCMS)')
    f=PeakFormula(subform_folder=str(tmp),cls_type='ms1',magma_modulo=512,inten_transform='float')
    probability=encoder.predict_proba(batch=f.collate_fn([f.featurize(s)]))
    fp=binarize_fingerprint(probability,.187).reshape(-1)
    if fp.shape!=(4096,) or not np.isfinite(probability).all() or not np.logical_or(fp==0,fp==1).all():
        raise ValueError('Invalid measured-spectrum fingerprint')
    return fp,dict(assigned_subformulae=len((label['output_tbl'] or {}).get('formula',[])),on_bits=int(fp.sum()))

def run(tmp,out):
    stage,src=runtime(tmp)
    from rdkit import RDLogger
    from marlin.chem.mass_features import neutral_mass_from_precursor
    from marlin.encoders import MistEncoder
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    if not torch.cuda.is_available():raise ValueError('This is a GPU pilot')
    device=torch.device('cuda:0')
    if 'T4' not in torch.cuda.get_device_name(device):raise ValueError('Different configured device')
    base=Path(__file__).parent
    formula=json.loads((base/'formula_seal.json').read_bytes())
    ranks=json.loads(verify(base/'formula_ranks.json',formula['ranks_sha256']).read_bytes())
    scans=json.loads(verify(base/'anonymous_spectra.json',formula['input_sha256']).read_bytes())
    roster={s['query_id'] for s in scans}
    if len(scans)!=4 or len(roster)!=4 or roster!=set(ranks):raise ValueError('Different four-query roster')
    if any((s['ion_type'],s['polarity'])!=('[M+H]+','Positive') for s in scans):raise ValueError('Unsupported adduct')
    mist=verify(locate('mist_canopus.pt','frigidckpts-casmi26'),MIST_SHA)
    conf=yaml.safe_load((src/'marlin/configs/infer_nplib1_mist.yaml').read_text())['mist_encoder'];conf['checkpoint']=str(mist)
    enc=MistEncoder(conf,'cpu',threshold=.187)
    ckpt=torch.load(mist,map_location='cpu',weights_only=False);sd=ckpt.get('state_dict',ckpt)
    sd={k.removeprefix('encoder.'):v for k,v in sd.items() if k.startswith('encoder.')} or sd
    trained=dict(enc.model.named_parameters())
    if not trained or any(n not in sd or not torch.equal(p,sd[n]) for n,p in trained.items()):raise ValueError('Wrong trained MIST weights')
    del ckpt,sd,trained
    t=time.monotonic();sampler=strict_decoder(stage,device);torch.cuda.synchronize();cold=time.monotonic()-t
    normalize=identity_function()
    output={};details={};warm_secs=[]
    for scan in sorted(scans,key=lambda s:s['query_id']):
        q=scan['query_id'];row=dict(scan_id=scan['scan_id'],raw_peaks=len(scan['peaks']))
        output[q]=[];details[q]=row
        if not ranks[q]:
            row['status']='no_formula_proposal';continue
        first=ranks[q][0];assert first['rank']==1
        proposal=first['formula'];row.update(blind_formula=proposal,formula_rank=1)
        fp,extra=fingerprint(scan,proposal,enc,tmp)
        row.update(extra)
        if fp is None:continue
        mass=neutral_mass_from_precursor(scan['precursor_mz'],scan['ion_type'])
        torch.manual_seed(int.from_bytes(sha256(('marlin-mist-c34-20261128'+q).encode()).digest()[:4],'big'))
        generated=[];times=[]
        for i in range(4):
            torch.cuda.synchronize();start=time.monotonic()
            draw=sampler.generate(target_mass=mass,isotope=None,fingerprint=fp.astype(np.float32),num_candidates=16,ppm_tol=10.,
                                  softmax_temp=1.,enable_mass_shell_prune=True,h_slack=4.,use_kv_cache=True,fp_diversity=1.,fp_drop_rate=.3)
            generated.extend(draw['candidates']);torch.cuda.synchronize();times.append(time.monotonic()-start)
        ranked=sampler.rank(generated,fp,fp_bits=4096,fp_radius=2)
        for i,c in enumerate(ranked[:25],1):
            target=normalize(c['smiles'])
            if target is None or abs(c['mass_err_ppm'])>10.000001:raise ValueError('Invalid ranked structure')
            output[q].append(dict(rank=i,smiles=c['smiles'],key=target[0],heavy=target[1],
                                  spectrum_fp_tanimoto=float(c['tanimoto_to_f']),mass_error_ppm=float(c['mass_err_ppm'])))
        row.update(status='generated',draws=64,accepted=sum(bool(c.get('accepted')) for c in generated),
                   distinct_decoder_candidates=len(ranked),measured_neutral_mass=mass,sampling_seconds=times)
        warm_secs.extend(times)
        print(q,'seconds',round(sum(times),2),'accepted',row['accepted'],'ranked',len(output[q]),flush=True)
    path=out/'whuf_ranked_structures.json';path.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    seal=dict(status='sealed',device=torch.cuda.get_device_name(device),torch_version=torch.__version__,
              max_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device),max_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device),
              decoder_cold_seconds=cold,total_draw_seconds=sum(warm_secs),draws_per_ready_query=64,queries=len(scans),cases=details,
              ranked_sha256=digest(path),formula_ranks_sha256=formula['ranks_sha256'],anonymous_spectra_sha256=formula['input_sha256'],
              formula_seal_sha256=digest(base/'formula_seal.json'),driver_sha256=digest(Path(__file__)),
              decoder_sha256=DECODER_SHA,mist_sha256=MIST_SHA,public_assets_manifest_sha256=digest(stage))
    (out/'whuf_gpu_seal.json').write_text(json.dumps(seal,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        run(Path(d),Path('/kaggle/working'))
