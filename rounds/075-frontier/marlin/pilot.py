"""Blind adaptation of the published MARLIN(MIST) decoder to a formula predicted by the frozen C34 branch."""
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZipFile


STAGE = 'enveda-075-marlin-decoder-assets'
PREP = 'enveda-075-marlin-mist-prepare'
SAMPLE = 'enveda-075-marlin-mist-pilot'
VERSION = '4ebbdb462109c6779175a07b950f75bda62f3f1c'
DECODER_SHA = '80aaf2856119cbb818fb5e4f367ebb0bba518a3b668b2421274247b81f461f9d'
MIST_SHA = '2ddefb5cdf05982bed94f2a449a15e82edb39caaf7c9161e7e624880dcf6c57b'
QUERY = 'enveda-075-vt0-coverage-window'
QUERY_SHA = '2e6f42c35dd2d0298aa6d2d83418cb25338167503be1a884e51a1cbe338ebfee'
PC = {'np60': ('enveda-075-np-recall-base', 'd7b28154b1bdf132528300bcf8faa1211984c843d5340ac81191472a452f564b'),
      'mb110': ('enveda-075b-massbank-pipeline', '58092dc1f9db483f2681a7f90efb81d8f18fb6254c7982d90ca042d80c6d8f6c')}
SEED = 'marlin-mist-c34-20261128'
COUNT = 8


def locate(name, slug):
    p, = (p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
    return p


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError('Source digest differs: ' + path.name)
    return path


def runtime(temp):
    stage = locate('marlin_stage.json', STAGE)
    meta = json.loads(stage.read_bytes())
    if meta['source_commit'] != VERSION or meta['status'] != 'verified':
        raise ValueError('Unexpected upstream stage')
    with ZipFile(verify(stage.with_name('marlin-source.zip'), meta['source_zip_sha256'])) as repo:
        if repo.comment.decode() != VERSION:
            raise ValueError('MARLIN source revision changed')
        repo.extractall(temp, [n for n in repo.namelist() if n.startswith(f'MARLIN-{VERSION}/src/')])
    source = temp / ('MARLIN-' + VERSION) / 'src'
    hub = temp / 'hf' / 'models--datamol-io--safe-gpt'
    (hub / 'refs').mkdir(parents=True, exist_ok=True)
    (hub / 'snapshots').mkdir(exist_ok=True)
    for name, expected in meta['tokenizer_files'].items():
        verify(stage.parent / 'tokenizer' / name, expected)
    (hub / 'refs' / 'main').write_text(meta['tokenizer_revision'])
    snapshot = hub / 'snapshots' / meta['tokenizer_revision']
    if not snapshot.exists(): snapshot.symlink_to(stage.parent / 'tokenizer', target_is_directory=True)
    os.environ.update(HF_HUB_CACHE=str(hub.parent), HUGGINGFACE_HUB_CACHE=str(hub.parent), HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    sys.path[:0] = [str(source), str(source.parent)]
    return stage, source


def strict_decoder(stage, device):
    import marlin.model as model
    from marlin.sampler import MassShellSampler
    get_tokenizer = model.get_tokenizer
    model.get_tokenizer = lambda *args, **kwargs: get_tokenizer(None)
    author_on_load=model.MarlinDecoder.on_load_checkpoint
    def checked_on_load(instance, checkpoint):
        if not checkpoint.get('ema') or not checkpoint['ema'].get('shadow_params'):
            raise ValueError('Trained EMA parameters are absent from the published checkpoint')
        return author_on_load(instance,checkpoint)
    model.MarlinDecoder.on_load_checkpoint=checked_on_load
    try:
        decoder = model.MarlinDecoder.load_from_checkpoint(str(verify(stage.with_name('marlin_decoder.ckpt'), DECODER_SHA)),
                                                          map_location=device, strict=True)
    finally:
        model.MarlinDecoder.on_load_checkpoint=author_on_load
        model.get_tokenizer=get_tokenizer
    decoder = decoder.to(device).eval()
    if decoder.ema is None:
        raise ValueError('Author EMA weights not present')
    decoder.ema.store(decoder.parameters())
    decoder.ema.copy_to(decoder.parameters())
    return MassShellSampler('', device=device, model=decoder)


def prepare(temp,out):
    stage,source = runtime(temp)
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from mist import utils
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula
    from marlin.chem.mass_features import neutral_mass_from_precursor
    from marlin.encoders import MistEncoder
    from dlm.utils.benchmark_utils import binarize_fingerprint

    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    decoder_start=time.monotonic()
    probe=strict_decoder(stage,'cpu')
    decoder_params=sum(p.numel() for p in probe.model.parameters())
    del probe
    decoder_cold=time.monotonic()-decoder_start
    mist=verify(locate('mist_canopus.pt','frigidckpts-casmi26'),MIST_SHA)
    config=yaml.safe_load((source/'marlin/configs/infer_nplib1_mist.yaml').read_text())['mist_encoder']
    config['checkpoint']=str(mist)
    encoder=MistEncoder(config,'cpu',threshold=0.187)
    ckpt=torch.load(mist,map_location='cpu',weights_only=False)
    raw=ckpt.get('state_dict',ckpt)
    sd={k.removeprefix('encoder.'):v for k,v in raw.items() if k.startswith('encoder.')} or raw
    trained=dict(encoder.model.named_parameters())
    if not trained or any(name not in sd or not torch.equal(value,sd[name]) for name,value in trained.items()):
        raise ValueError('Published MIST model did not load all learned parameters')
    del ckpt,raw,sd
    spectra=pd.read_parquet(verify(locate('vt0_queries.parquet',QUERY),QUERY_SHA))
    spectra=spectra[spectra.adduct.eq('[M+H]+')]
    proposal_path=Path(__file__).with_name('blind_first_c34.json')
    proposals=json.loads(proposal_path.read_bytes())
    subdir=temp/'subformulae'
    subdir.mkdir(exist_ok=True)
    rows,ids,vectors=[],[],[]
    for panel in PC:
        groups=spectra[spectra.molecule_id.str.startswith(panel+':')].groupby('molecule_id')
        keys=sorted(groups.groups,key=lambda x: sha256((SEED+'|'+x).encode()).hexdigest())[:COUNT]
        for mid in keys:
            scan=sorted(groups.get_group(mid).itertuples(),key=lambda r:(-len(r.ms2_mzs),str(r.spectrum_id)))[0]
            record=dict(query=mid,spectrum_id=str(scan.spectrum_id),precursor_mz=float(scan.precursor_mz),adduct=scan.adduct)
            rows.append(record)
            candidates=proposals[mid]
            if not candidates:
                record['status']='no_c34_proposal'
                continue
            formula=CalcMolFormula(Chem.MolFromSmiles(candidates[0]))
            record['predicted_formula']=formula
            # The vendored MIST subformula enumeration scales with the product of the element counts.
            from math import prod
            import re
            if prod(int(n or 1)+1 for _,n in re.findall(r'([A-Z][a-z]?)(\d*)',formula))>4_000_000:
                record['status']='subformula_budget_exceeded'
                continue
            peaks=np.column_stack([scan.ms2_mzs,scan.ms2_normalized_intensities]).astype(np.float64)
            processed=utils.process_spec_file({'parentmass':scan.precursor_mz},[('ms2',peaks)],max_peaks=50,max_inten=.001)
            label=utils.get_output_dict(mid,processed,formula,'ppm',20,scan.adduct)
            (subdir/(mid+'.json')).write_text(json.dumps(label))
            record['n_assigned']=len((label['output_tbl'] or {}).get('formula',[]))
            spec=Spectra(spectra_name=mid,spectra_formula=formula,instrument='unknown')
            features=PeakFormula(subform_folder=str(subdir),cls_type='ms1',magma_modulo=512,inten_transform='float')
            batch=features.collate_fn([features.featurize(spec)])
            probability=encoder.predict_proba(batch=batch)
            fp=binarize_fingerprint(probability,0.187).reshape(-1)
            if fp.shape!=(4096,) or not np.isfinite(probability).all() or not np.logical_or(fp==0,fp==1).all():
                raise ValueError('MIST returned invalid fingerprint')
            ids.append(mid);vectors.append(fp.astype(np.uint8))
            record.update(status='ready',neutral_mass=neutral_mass_from_precursor(scan.precursor_mz,scan.adduct),on_bits=int(fp.sum()))
    np.savez(out/'marlin_blind_fps.npz',ids=np.asarray(ids),fps=np.stack(vectors))
    (out/'marlin_blind_cases.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    result=dict(status='sealed',source=VERSION,decoder_sha256=DECODER_SHA,mist_sha256=MIST_SHA,stage_sha256=digest(stage),
                variant='Author MARLIN decoder and FRIGID CANOPUS MIST, using blind C34 top-1 formula in place of SIRIUS/MIST-CF',
                cohort='8 deterministic ID hashes per positive-adduct panel; most-peaks scan per query',total=len(rows),
                ready=len(ids),decoder_cpu_load_seconds=decoder_cold,decoder_parameters=decoder_params,mist_parameters_checked=len(trained),
                queries_sha256=QUERY_SHA,pc_sha256={p:v[1] for p,v in PC.items()},first_proposals_sha256=digest(proposal_path),
                cases_sha256=digest(out/'marlin_blind_cases.json'),fps_sha256=digest(out/'marlin_blind_fps.npz'))
    (out/'marlin_prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


def generate(temp,out):
    stage,_=runtime(temp)
    import numpy as np
    import torch
    from rdkit import Chem
    if not torch.cuda.is_available(): raise RuntimeError('Short MARLIN pilot needs a Kaggle GPU')
    seal=locate('marlin_prepare.json',PREP)
    receipt=json.loads(seal.read_bytes())
    if receipt['status']!='sealed' or receipt['stage_sha256']!=digest(stage): raise ValueError('Different preparation or stage')
    rows=json.loads(verify(seal.with_name('marlin_blind_cases.json'),receipt['cases_sha256']).read_bytes())
    with np.load(verify(seal.with_name('marlin_blind_fps.npz'),receipt['fps_sha256'])) as stored:
        fps=dict(zip(stored['ids'],stored['fps'],strict=True))
    device=torch.device('cuda:0')
    t=time.monotonic(); sampler=strict_decoder(stage,device); cold=time.monotonic()-t
    cases={}
    for spec in rows:
        q=spec['query']
        if q not in fps:
            cases[q]={'status':spec['status'],'candidates':[]};continue
        fp=fps[q].astype(np.float32); M=spec['neutral_mass']
        torch.manual_seed(int.from_bytes(sha256((SEED+q).encode()).digest()[:4],'big'))
        accepted=[]
        t=time.monotonic()
        for _ in range(4):
            run=sampler.generate(target_mass=M,isotope=None,fingerprint=fp,num_candidates=16,ppm_tol=10.,
                                 softmax_temp=1.,enable_mass_shell_prune=True,h_slack=4.,use_kv_cache=True,
                                 fp_diversity=1.,fp_drop_rate=.3)
            accepted.extend(run['candidates'])
        result=sampler.rank(accepted,fp,fp_bits=4096,fp_radius=2)
        candidates=[dict(smiles=r['smiles'],spectrum_fp_tanimoto=float(r['tanimoto_to_f']),mass_err_ppm=float(r['mass_err_ppm']))
                    for r in result[:25]]
        if any(Chem.MolFromSmiles(c['smiles']) is None or abs(c['mass_err_ppm'])>10.000001 for c in candidates):
            raise ValueError('Invalid structure or mass in author output')
        cases[q]=dict(status='generated',seconds=time.monotonic()-t,draws=64,candidates=candidates,spectrum_id=spec['spectrum_id'])
        print(q,cases[q]['seconds'],len(candidates),flush=True)
    path=out/'marlin_generated.json';path.write_text(json.dumps(cases,indent=2,allow_nan=False)+'\n')
    summary=dict(status='sealed',gpu=torch.cuda.get_device_name(device),torch=torch.__version__,peak_bytes=torch.cuda.max_memory_allocated(device),
                 cold_start_seconds=cold,draws_per_query=64,queries=len(cases),generation_sha256=digest(path),prepare_sha256=digest(seal))
    (out/'marlin_generation_receipt.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    import tempfile
    with tempfile.TemporaryDirectory(prefix='marlin-io-') as directory:
        {'prepare':prepare,'generate':generate}[sys.argv[1]](Path(directory),Path('/kaggle/working'))
