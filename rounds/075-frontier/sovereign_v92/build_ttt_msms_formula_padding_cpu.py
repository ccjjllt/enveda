"""Compare batch-local and author-sized formula padding on the same TTT benchmark."""

import argparse
import json
from pathlib import Path

from build_e217_paired_scan_cpu import RUNNER as PAIR, pick_functions
from build_native_forward_top5_cpu import RUNNER as FORWARD
from build_ttt_msms_assets_cpu import RUNNER as ASSETS, SLUG as ASSET_SLUG
from build_ttt_msms_enveda_pilot_cpu import RUNNER as PILOT
from build_ttt_msms_nplib1_control_cpu import BENCHMARK_URL, DRIVER as REFERENCE_DRIVER, SLUG as REFERENCE_SLUG
from build_ttt_msms_runtime_cpu import SLUG as RUNTIME_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave82-ttt-formula-padding'
DRIVER = r'''
import numpy as np
import torch.nn.functional as F
from analytical_fm.data.datamodules import MultiModalDataCollator
from datasets import Dataset


def training_formulas(benchmark, author):
    root = author / 'paper_replication/msms/data_preparation/nplib1-full_split'
    membership = set((root / 'train.txt').read_text().splitlines())
    rows = []
    with ZipFile(benchmark) as archive:
        names = sorted(map(PurePosixPath,archive.namelist()))
        index, = (path for path in names if path.name == 'compound_ids.tsv' and '__MACOSX' not in path.parts)
        listed = csv.DictReader(StringIO(archive.read(str(index)).decode('utf-8-sig')),delimiter='\t')
        spectra = {path.stem: path for path in names if path.parent.name == 'public_data' and path.suffix == '.ms'}
        for item in listed:
            path = spectra.get(item['name'])
            if path is None:
                continue
            fields, conditions = read_ms(archive.read(str(path)).decode())
            if not (fields.get('formula') and fields.get('smiles') and conditions):
                continue
            molecule = Chem.MolFromSmiles(fields['smiles'])
            if molecule is not None and Chem.MolToSmiles(molecule) in membership:
                rows.extend([fields['formula']] * len(conditions))
    if len(rows) < 10000:
        raise ValueError('The source training roster is too small for the author sampling rule')
    return rows


def prep(batch, collator):
    return collator.prepare_encoder_input({'Formula':[row['formula'] for row in batch],
                                           'MSMS':[row['peaks'] for row in batch]}, 'pt')


def teacher_logp(model, encoded, enc_pad, target_tokenizer, target_smiles):
    backend = model.hf_model
    if type(backend).__name__ != 'CustomModel':
        raise ValueError('The documented author model type differs')
    tokens = target_tokenizer(target_smiles, padding=True, return_tensors='pt', truncation=False)
    if tokens['input_ids'].shape[1] > 128:
        raise ValueError('Target exceeds the author maximum length')
    pad = target_tokenizer.pad_token_id
    attention = (~enc_pad).int().T
    inputs = model.multimodal_embedding({name: ids.T for name, ids in encoded.items()})
    memory = backend.encoder(attention_mask=attention, inputs_embeds=inputs)
    target = tokens['input_ids'][:, 1:]
    logits = backend(encoder_outputs=memory, attention_mask=attention,
                     decoder_input_ids=tokens['input_ids'][:, :-1],
                     decoder_attention_mask=tokens['attention_mask'][:, :-1]).logits
    if target.shape != logits.shape[:2]:
        raise ValueError('The documented author decoder and target token shapes differ')
    loss = F.cross_entropy(logits.transpose(1,2).float(),target,ignore_index=pad,reduction='none')
    logp = -loss.sum(dim=1) / target.ne(pad).sum(dim=1)
    if not torch.isfinite(logp).all():
        raise ValueError('Nonfinite author teacher score')
    return [None if target_tokenizer.unk_token_id in sequence else value
            for sequence, value in zip(tokens['input_ids'], logp.tolist(), strict=True)]


def decode(model, tokenizer, encoded, mask, batch, target_keys):
    generated = model.generate({'encoder_input':encoded,'encoder_pad_mask':mask},n_beams=8)
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    if len(decoded) != len(batch) * 8:
        raise ValueError('Unexpected beam count')
    results = []
    for i, row in enumerate(batch):
        parsed = formula_match = 0
        exact = False
        for value in decoded[i * 8:(i + 1) * 8]:
            mol = Chem.MolFromSmiles(value.replace(' ',''))
            if mol is None or not mol.GetNumAtoms():
                continue
            parsed += 1
            if CalcMolFormula(mol) == row['formula']:
                formula_match += 1
                exact |= Chem.MolToSmiles(mol, isomericSmiles=False) == target_keys[i]
        results.append(dict(id=row['id'],parsed=parsed,formula_match=formula_match,exact=exact))
    return results


assets, bart, source_tree, corpus, legacy, destination = map(Path,sys.argv[1:])
torch.manual_seed(3247)
torch.set_num_threads(4)
np.random.seed(3247)
RDLogger.DisableLog('rdApp.*')
cases, eligible = choose_cases(corpus,source_tree)
targets, rows = zip(*cases,strict=True)
old_plan = json.loads(legacy.read_bytes())
assert eligible == 1398 and [row['id'] for row in rows] == [row['id'] for row in old_plan]
assert all(row['beams'] == 8 and not row['accepted'] for row in old_plan)
model, config, preprocessors, tokenizer, _ = model_and_preprocessors(assets,bart)
assert list(config)[:2] == ['Formula','MSMS']
train = training_formulas(corpus,source_tree)
common = dict(preprocessors=preprocessors,data_config=config,model_type='CustomModel',max_target_length=128)
author = MultiModalDataCollator(dataset={'train':Dataset.from_dict({'Formula':train})}, **common)
author_size = author.max_source_length['Formula']
cases_scored, decoded = [], []
with torch.inference_mode():
    for initial in range(0,len(rows),4):
        batch, molecules = rows[initial:initial+4], targets[initial:initial+4]
        local_size = max(map(len,preprocessors['Formula']([row['formula'] for row in batch],
                                                         padding=False)['input_ids'])) + 5
        local = MultiModalDataCollator(dataset={},max_source_length={'Formula':local_size},**common)
        pack_local, mask_local = prep(batch,local)
        pack_author, mask_author = prep(batch,author)
        if pack_local['Formula'].shape[0] != local_size or pack_author['Formula'].shape[0] != author_size:
            raise ValueError('Formula padding differs from the registered local and author sizes')
        if not torch.equal(pack_local['MSMS'],pack_author['MSMS']):
            raise ValueError('Padding comparison unexpectedly changed spectrum tokens')
        a = teacher_logp(model,pack_local,mask_local,tokenizer,molecules)
        b = teacher_logp(model,pack_author,mask_author,tokenizer,molecules)
        cases_scored.extend(dict(id=row['id'],local_size=local_size,local_logp=x,author_logp=y)
                            for row,x,y in zip(batch,a,b,strict=True))
        if initial < 8:
            decoded.extend(decode(model,tokenizer,pack_author,mask_author,batch,molecules))
        print('[ttt-padding] processed',len(cases_scored),'decoded',len(decoded),flush=True)
deltas = np.asarray([row['author_logp']-row['local_logp'] for row in cases_scored if row['author_logp'] is not None])
if len(deltas) < 12:
    raise ValueError('Too few reference targets are representable by the author tokenizer')
payload = json.dumps(dict(teachers=cases_scored,decoded=decoded), separators=(',', ':'), allow_nan=False).encode()
destination.with_name('ttt_formula_padding_blind.json').write_bytes(payload)
report = dict(n_teacher=len(deltas), n_decoded=len(decoded), train_records=len(train), author_formula_length=author_size,
              local_formula_lengths=sorted({row['local_size'] for row in cases_scored}), mean_logp_delta=float(deltas.mean()),
              median_logp_delta=float(np.median(deltas)), improved_teacher_cases=int((deltas>0.).sum()),
              parsed_beams=sum(row['parsed'] for row in decoded), cases_with_formula_candidate=sum(row['formula_match']>0 for row in decoded),
              exact=sum(row['exact'] for row in decoded), prediction_sha256=hashlib.sha256(payload).hexdigest())
destination.write_text(json.dumps(report,allow_nan=False))
'''


RUNNER = r'''
start = monotonic()
old = pin(find_file(REFERENCE_SLUG,'ttt_nplib1_control_blind.json'),REFERENCE_PREDICTION)
with TemporaryDirectory(prefix='enveda-ttt-padding-') as folder:
    work = Path(folder)
    archive = work / 'canopus.zip'
    source = download(BENCHMARK_URL,archive,CORPUS_BYTES,CORPUS_PIN)
    argv, env = environment(work)
    author = work / 'source' / f'MultimodalAnalytical-{AUTHOR_COMMIT}'
    output = work / 'ttt_formula_padding_results.json'
    subprocess.run([*argv,str(author),str(archive),str(old),str(output)],env=env,cwd=work,check=True,timeout=4800)
    report = json.loads(output.read_bytes())
    blind = output.with_name('ttt_formula_padding_blind.json').read_bytes()
    if sha256(blind).hexdigest() != report['prediction_sha256']:
        raise ValueError('Unexpected diagnostic output hash')
(OUT/'ttt_formula_padding_blind.json').write_bytes(blind)
report.update(status='SCORED_DIAGNOSTIC',competition_inputs=False,competition_submission=False,
              baseline_prediction_sha256=REFERENCE_PREDICTION,source=source,author_commit=AUTHOR_COMMIT,
              elapsed_s=round(monotonic()-start,3))
(OUT/'ttt_formula_padding_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('[ttt-padding] complete',json.dumps(report),flush=True)
'''


def build(out, runtime, reference):
    base = json.loads(runtime.read_bytes())
    old = json.loads(reference.read_bytes())
    base_ref = f'zhuating/{RUNTIME_SLUG}/2'
    ref = f'zhuating/{REFERENCE_SLUG}/1'
    if base['ref'] != base_ref or old['ref'] != ref or old['runtime_sha256'] != base['report_sha256']:
        raise ValueError('Expected the two exact author runtime and benchmark receipts')
    initial = REFERENCE_DRIVER.split('\nassets, bart, source_tree, benchmark, output',1)[0]
    driver = initial.replace('import generate, model_and_preprocessors','import model_and_preprocessors') + DRIVER
    settings = dict(ASSET_SLUG=ASSET_SLUG,RUNTIME_SLUG=RUNTIME_SLUG,REFERENCE_SLUG=REFERENCE_SLUG,
                    RUNTIME_PIN=base['report_sha256'],REFERENCE_PREDICTION=old['prediction_sha256'],
                    CORPUS_BYTES=old['source']['bytes'],CORPUS_PIN=old['source']['sha256'],
                    AUTHOR_COMMIT=old['source_commit'],BENCHMARK_URL=BENCHMARK_URL,DRIVER=driver)
    preamble = """import json
import os
from pathlib import Path
import subprocess
import tarfile
from hashlib import sha256, file_digest
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import Request, urlopen
from zipfile import ZipFile
INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
"""
    shared = (pick_functions(PAIR,('find_file',)),pick_functions(FORWARD,('pin',)),
              pick_functions(ASSETS,('download',)),pick_functions(PILOT,('environment',)))
    header = '\n'.join(f'{key} = {value!r}' for key,value in settings.items())
    code = '\n'.join((header,preamble,*shared,RUNNER))
    compile(driver,'ttt_padding_driver','exec')
    compile(code,SLUG,'exec')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(code)
    metadata = dict(id=f'zhuating/{SLUG}',title=SLUG,code_file='run.py',language='python',kernel_type='script',
                    is_private=True,enable_gpu=False,enable_internet=True,enable_tpu=False,docker_image=CPU_IMAGE,
                    dataset_sources=[],competition_sources=[],kernel_sources=[f'zhuating/{ASSET_SLUG}/1',base_ref,ref])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(metadata['id'],len(code),out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('out','runtime','reference'):
        parser.add_argument(f'--{field}',type=Path,required=True)
    build(**vars(parser.parse_args()))
