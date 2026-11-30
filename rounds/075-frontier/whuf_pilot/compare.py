"""Use the original sampler twice with coupled per-batch RNG states and a fixed rank-1 scoring fingerprint."""
from collections import Counter
from hashlib import sha256
import json,math,tempfile,time
from pathlib import Path

import numpy as np
import torch
import yaml
from marlin_runtime import runtime,strict_decoder,locate,verify,digest,MIST_SHA,DECODER_SHA
from metric_keys import identity_function
from run_t4 import fingerprint

def sample(sampler,fp,mass,record_eos):
    torch.cuda.synchronize();start=time.monotonic()
    sampled=sampler.generate(target_mass=mass,isotope=None,fingerprint=fp.astype(np.float32),num_candidates=16,ppm_tol=10.,
                             softmax_temp=1.,enable_mass_shell_prune=True,h_slack=4.,use_kv_cache=True,fp_diversity=1.,fp_drop_rate=.3)
    torch.cuda.synchronize()
    if len(sampled['candidates'])!=16 or len(record_eos)!=16:raise ValueError('Per-draw diagnostics missing')
    for i,r in enumerate(sampled['candidates']):
        r['eos_present']=record_eos[i]
    return sampled['candidates'],time.monotonic()-start

def explain(candidate,max_blocks):
    from rdkit import Chem
    smi=candidate.get('smiles')
    if candidate['accepted']:reason='accepted'
    elif not candidate['safe']:reason='empty_safe'
    elif not smi:reason='no_smiles_after_safe_decode'
    elif Chem.MolFromSmiles(smi) is None:reason='smiles_failed_rdkit'
    elif candidate['mass_pred']<=0 or not math.isfinite(candidate['mass_pred']):reason='no_positive_scored_mass'
    else:reason='valid_structure_outside_10ppm'
    return dict(reason=reason,deadend=bool(candidate['deadend']),at_block_limit=candidate['n_blocks']==max_blocks,
                eos_present=bool(candidate['eos_present']))

def rankings(sampler,pool,reference_fp,normalize):
    ranked=sampler.rank(pool,reference_fp,fp_bits=4096,fp_radius=2)
    records=[]
    for i,r in enumerate(ranked,1):
        identity=normalize(r['smiles'])
        if identity is None:raise ValueError('Unscoreable accepted output')
        records.append(dict(rank=i,smiles=r['smiles'],key=identity[0],heavy=identity[1],
                            spectrum_fp_tanimoto=float(r['tanimoto_to_f']),mass_error_ppm=float(r['mass_err_ppm'])))
    return records

def run(tmp,out):
    stage,src=runtime(tmp)
    from rdkit import RDLogger
    from marlin.chem.mass_features import neutral_mass_from_precursor
    from marlin.encoders import MistEncoder
    RDLogger.DisableLog('rdApp.*');torch.set_num_threads(2)
    device=torch.device('cuda:0');assert 'T4' in torch.cuda.get_device_name(device)
    base=Path(__file__).parent
    fs=json.loads((base/'formula_seal.json').read_bytes())
    ranks=json.loads(verify(base/'formula_ranks.json',fs['ranks_sha256']).read_bytes())
    scans=json.loads(verify(base/'anonymous_spectra.json',fs['input_sha256']).read_bytes())
    assert len(scans)==4 and all(s['ion_type']=='[M+H]+' for s in scans)
    weights=verify(locate('mist_canopus.pt','frigidckpts-casmi26'),MIST_SHA)
    cfg=yaml.safe_load((src/'marlin/configs/infer_nplib1_mist.yaml').read_text())['mist_encoder'];cfg['checkpoint']=str(weights)
    encoder=MistEncoder(cfg,'cpu',threshold=.187)
    cp=torch.load(weights,map_location='cpu',weights_only=False);raw=cp.get('state_dict',cp);sd={k.removeprefix('encoder.'):v for k,v in raw.items() if k.startswith('encoder.')} or raw
    trained=dict(encoder.model.named_parameters())
    if not trained or any(k not in sd or not torch.equal(v,sd[k]) for k,v in trained.items()):raise ValueError('MIST weights differ')
    del cp,raw,sd,trained
    start=time.monotonic();sampler=strict_decoder(stage,device);torch.cuda.synchronize();cold=time.monotonic()-start
    max_blocks=max(2,(sampler.max_position_embeddings-1)//sampler.block_size)
    # Read final token IDs without modifying the sampler, sampling probabilities, EOS logic, or RNG.
    method=sampler._decode_and_accept
    has_eos=[]
    def observe_final(sequence,*args):
        has_eos[:]=(sequence==sampler.eos_index).any(dim=1).detach().cpu().tolist()
        return method(sequence,*args)
    sampler._decode_and_accept=observe_final
    normalize=identity_function()
    order={'baseline':[1,1,1,1],'mixture':[1,2,3,4]}
    allrank={arm:{} for arm in order}; alldraw={arm:{} for arm in order}; details={}
    for s in sorted(scans,key=lambda r:r['query_id']):
        q=s['query_id'];assert len(ranks[q])>=4
        fp={};marks={};feature_seconds={}
        for i in range(1,5):
            tt=time.monotonic()
            p=ranks[q][i-1]
            assert p['rank']==i
            fp[i],diag=fingerprint(s,p['formula'],encoder,tmp)
            marks[i]={'blind_formula':p['formula'],**diag,'fallback_to_rank1':fp[i] is None}
            if fp[i] is None:
                if i==1:raise RuntimeError('Previously valid rank-1 MIST missing')
                fp[i]=fp[1]
            feature_seconds[i]=time.monotonic()-tt
        mass=neutral_mass_from_precursor(s['precursor_mz'],s['ion_type'])
        seed=int.from_bytes(sha256(('marlin-mist-c34-20261128'+q).encode()).digest()[:4],'big')
        details[q]=dict(seed=seed,measured_neutral_mass=mass,feature_seconds=feature_seconds,formulas=marks,arms={})
        states=[]
        for arm,route in order.items():
            torch.manual_seed(seed);pool=[];times=[]
            for batch_id,formula_rank in enumerate(route):
                if arm=='baseline':states.append((torch.get_rng_state().clone(),torch.cuda.get_rng_state(device).clone()))
                else:
                    torch.set_rng_state(states[batch_id][0]);torch.cuda.set_rng_state(states[batch_id][1],device)
                draws,seconds=sample(sampler,fp[formula_rank],mass,has_eos);times.append(seconds)
                for i,row in enumerate(draws):
                    row['batch']=batch_id;row['index_in_batch']=i;row['conditioning_formula_rank']=formula_rank
                    row.update(explain(row,max_blocks))
                    if not math.isfinite(row['mass_err_ppm']):row['mass_err_ppm']=None
                pool.extend(draws)
            records=rankings(sampler,pool,fp[1],normalize);allrank[arm][q]=records;alldraw[arm][q]=pool
            counts=dict(Counter(c['reason'] for c in pool));accepted=counts.get('accepted',0)
            details[q]['arms'][arm]=dict(draws=64,reasons=counts,accepted=accepted,unique_accepted=len(records),
                duplicate_accepted=accepted-len(records),truncated_at_25=max(0,len(records)-25),deadend=sum(c['deadend'] for c in pool),
                rejection_deadend=sum(c['deadend'] and not c['accepted'] for c in pool),eos=sum(c['eos_present'] for c in pool),
                rejected_eos=sum(c['eos_present'] and not c['accepted'] for c in pool),
                rejected_no_eos_at_cap=sum((not c['eos_present']) and c['at_block_limit'] and not c['accepted'] for c in pool),
                sampling_seconds=times)
            print(q,arm,counts,len(records),flush=True)
    def write(name,obj):
        dest=out/name;dest.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');return digest(dest)
    files={name:write(name,value) for name,value in [('paired_full_ranks.json',allrank),('paired_draws.json',alldraw)]}
    summary=dict(status='sealed',inputs_sha256=fs['input_sha256'],formula_ranks_sha256=fs['ranks_sha256'],driver_sha256=digest(Path(__file__)),
        writes=files,device=torch.cuda.get_device_name(device),decoder_sha256=DECODER_SHA,mist_sha256=MIST_SHA,cold_seconds=cold,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        max_blocks=max_blocks,details=details,ranking='Both arms use the same rank-1 predicted fingerprint to rank their complete accepted union with the author sampler.',
        pairing='The baseline uses the original seed and code. The challenger restores the exact CPU/CUDA RNG state present at the start of each corresponding baseline batch. Sampling proceeds autonomously within each 16-draw batch.')
    write('paired_seal.json',summary)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:run(Path(d),Path('/kaggle/working'))
