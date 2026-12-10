"""Score frozen same-formula candidates with the author's TTT-MS/MS decoder."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, pick_functions
from build_native_forward_top5_cpu import RUNNER as FORWARD
from build_native_forward_utility_cpu import FORWARD_PIN, RUNNER as UTILITY
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from build_ttt_msms_assets_cpu import SLUG as ASSET_SLUG
from build_ttt_msms_enveda_pilot_cpu import RUNNER as PILOT
from build_ttt_msms_runtime_cpu import SLUG as RUNTIME_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave66-ttt-msms-candidate-likelihood'

DRIVER = r'''
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from analytical_fm.data.datamodules import MultiModalDataCollator
from ttt_msms_decode import model_and_preprocessors


assets, bart, source, destination = map(Path, sys.argv[1:])
torch.manual_seed(3247)
torch.set_num_threads(4)
model, config, preprocessors, tokenizer, _ = model_and_preprocessors(assets, bart)
jobs = json.loads(source.read_bytes())
formula_size = max(len(ids) for ids in preprocessors['Formula']([row['formula'] for row in jobs], padding=False)['input_ids'])
collate = MultiModalDataCollator(preprocessors=preprocessors, data_config=config, model_type='CustomModel', dataset={},
                                 max_source_length={'Formula': formula_size + 5}, max_target_length=128)
unique = sorted({literal for row in jobs for literal in row['candidates']})
tokenized = tokenizer(text=unique, padding=False, truncation=False)['input_ids']
usable = {literal for literal, ids in zip(unique, tokenized, strict=True)
          if 2 < len(ids) <= 128 and tokenizer.unk_token_id not in ids}
inputs_by_view = {row['id']: row for row in jobs}
targets, order = [], []
output = {}
for row in jobs:
    candidate_group = row['candidates']
    output[row['id']] = [None] * len(candidate_group)
    if any(literal not in usable for literal in candidate_group):
        continue
    for slot, literal in enumerate(candidate_group):
        targets.append(literal)
        order.append((row['id'], slot))
backbone = model.hf_model
if type(backbone).__name__ != 'CustomModel':
    raise ValueError('The pinned candidate scorer expects the author CustomModel')
with torch.inference_mode():
    for start in range(0, len(targets), 12):
        end = min(start + 12, len(targets))
        chunk = order[start:end]
        view_index = {key: i for i, key in enumerate(dict.fromkeys(key for key, _ in chunk))}
        views = [inputs_by_view[key] for key in view_index]
        inputs, padding = collate.prepare_encoder_input({'Formula': [row['formula'] for row in views],
                                                        'MSMS': [row['peaks'] for row in views]}, 'pt')
        tokens = collate.prepare_target({'Smiles': targets[start:end]}, 'pt')
        target = tokens['input_ids'][:, 1:]
        pad = tokenizer.pad_token_id
        embeddings = model.multimodal_embedding({name: ids.transpose(1, 0) for name, ids in inputs.items()})
        attention = (~padding).int().T
        encoded = backbone.encoder(attention_mask=attention, inputs_embeds=embeddings)
        repeated = torch.tensor([view_index[key] for key, _ in chunk], dtype=torch.long)
        states = encoded['last_hidden_state'].index_select(0, repeated)
        prediction = backbone(encoder_outputs={'last_hidden_state': states},
                              attention_mask=attention.index_select(0, repeated),
                              decoder_input_ids=tokens['input_ids'][:, :-1],
                              decoder_attention_mask=tokens['attention_mask'][:, :-1]).logits
        if target.shape != prediction.shape[:2]:
            raise ValueError('Author model logits differ from the decoder target layout')
        loss = F.cross_entropy(prediction.transpose(1, 2).float(), target, ignore_index=pad, reduction='none')
        values = -loss.sum(dim=1) / target.ne(pad).sum(dim=1)
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite author likelihood')
        for (key, slot), value in zip(chunk, values.tolist(), strict=True):
            output[key][slot] = value
        if start % 240 == 0 or end == len(targets):
            print('[ttt-candidate] scored', end, 'of', len(targets), flush=True)
destination.write_text(json.dumps(output, sort_keys=True, separators=(',', ':'), allow_nan=False))
'''

RUNNER = r'''
def prepare():
    jobs = []
    for panel, mount in PANEL_MOUNTS.items():
        root = find_file(mount, 'koushik_stock.csv').parent
        original = read_csv_rankings(root / 'koushik_stock.csv')
        previous = read_csv_rankings(root / 'submission_before_vt.csv')
        virtual_file = root / 'vt_lists.json'
        virtual = json.loads(virtual_file.read_bytes()) if virtual_file.is_file() else {}
        frame = pd.read_parquet(root / 'effective_query_spectra.parquet')
        scans, donors = measured_scans(frame)
        for row in ROSTER[panel]:
            mid, slots = row['mid'], row['rivals']
            if not slots or not scans.get(mid):
                continue
            keys = [row['stock'][slot] for slot in slots]
            candidates = resolve(keys, (original[mid], previous[mid], (virtual.get(mid) or {}).get('smiles', ())))
            formula = candidates[0][1]
            if not formula or any(literal is None or value != formula for literal, value in candidates):
                raise ValueError(f'Candidate formula changed for {panel}/{mid}')
            smiles = [Chem.MolToSmiles(Chem.MolFromSmiles(text), isomericSmiles=False) for text, _ in candidates]
            primary = max(scans[mid], key=lambda scan: len(scan[-1][0]))
            donor = wrong_scan(mid, primary, donors)
            mz, intensity = primary[-1]
            views = {'real': primary[-1], 'shift': (mz + .213, intensity)}
            if donor is not None:
                views['wrong'] = donor[-1]
            for name, peaks in views.items():
                jobs.append(dict(id=f'{mid}/{name}', formula=formula, candidates=smiles, peaks=peaks_for_author(peaks)))
    return jobs


def decide(rows, scores, paired):
    arms = ('real', 'shift', 'real_minus_shift', 'wrong') if paired else ('real', 'shift', 'real_minus_shift')
    proposals = {arm: [] for arm in arms}
    for row in rows:
        mid, slots = row['mid'], np.asarray(row['rivals'][1:])
        names = ('real', 'shift', 'wrong') if paired else ('real', 'shift')
        inputs = {view: scores.get(f'{mid}/{view}', []) for view in names}
        if not all(len(values) == len(slots) + 1 and None not in values for values in inputs.values()):
            continue
        features = {name: np.asarray(values) for name, values in inputs.items()}
        features['real_minus_shift'] = features['real'] - features['shift']
        for name, x in features.items():
            gaps = (x[1:] - x[0]) * (1 - 1 / (slots + 1))
            best = int(gaps.argmax())
            proposals[name].append((float(gaps[best]), mid, int(slots[best])))
    n = len(proposals['real'])
    budget = math.ceil(n * .10)
    return {name: {mid: slot for _, mid, slot in sorted(these, key=lambda item: (-item[0], item[1]))[:budget]}
            for name, these in proposals.items()}, n


jobs = prepare()
if not jobs:
    raise ValueError('No author-compatible spectra overlap the sealed Enveda candidate list')
print('[ttt-candidate] formula and view requests', len(jobs), flush=True)
with TemporaryDirectory(prefix='enveda-ttt-candidate-') as directory:
    work = Path(directory)
    argv, env = environment(work)
    source, output = work / 'input.json', work / 'output.json'
    source.write_text(json.dumps(jobs, allow_nan=False))
    subprocess.run([*argv, str(source), str(output)], cwd=work, env=env, check=True, timeout=7000)
    raw = output.read_bytes()
scores = json.loads(raw)
if scores.keys() != {row['id'] for row in jobs}:
    raise ValueError('Author likelihood output does not match the requested coordinates')
(OUT / 'ttt_msms_candidate_scores.json').write_bytes(raw)
plans, coverage = {}, {}
for name, paired in (('standalone', False), ('paired', True)):
    plans[name], coverage[name] = {}, {}
    for panel, rows in ROSTER.items():
        plans[name][panel], coverage[name][panel] = decide(rows, scores, paired)
    first, second = plans[name]['e180121'], plans[name]['e18096']
    plans[name]['enveda'] = {k: first[k] | second[k] for k in first}
sealed = json.dumps(plans, sort_keys=True, separators=(',', ':')).encode()
(OUT / 'ttt_msms_candidate_moves.json').write_bytes(sealed)

rows = [row | {'panel': panel} for panel, part in ROSTER.items() for row in part]
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truth = {panel: bind_e180_truth(mount, compact) for panel, mount in PANEL_MOUNTS.items()}
for row in rows:
    target, row['scaffold'] = truth[row['panel']][row['mid']]
    row['before'] = row['stock'].index(target) + 1 if target in row['stock'] else 0
panels = {panel: [row for row in rows if row['panel'] == panel] for panel in ROSTER} | {'enveda': rows}
contrasts = dict(real_vs_shift=('real', 'shift'), residual_vs_real=('real_minus_shift', 'real'))
paired_contrasts = contrasts | dict(real_vs_wrong=('real', 'wrong'), residual_vs_wrong=('real_minus_shift', 'wrong'))
results = {name: {panel: grade(panels[panel], moves, paired_contrasts if name == 'paired' else contrasts)
                  for panel, moves in plan.items()} for name, plan in plans.items()}
report = dict(status='SCORED', competition_submission=False, source_sha256=FORWARD_PIN, runtime_sha256=RUNTIME_PIN,
              scores_sha256=hashlib.sha256(raw).hexdigest(), moves_sha256=hashlib.sha256(sealed).hexdigest(),
              coverage=coverage, requests=len(jobs), results=results,
              simulated_training_exposure='Unverified for this fixed development cohort.',
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'ttt_msms_candidate_likelihood_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[ttt-candidate] scored frozen slates', json.dumps({name: value['enveda'] for name, value in results.items()}), flush=True)
'''


def build(out, frozen, receipt):
    raw = frozen.read_bytes()
    if sha256(raw).hexdigest() != FORWARD_PIN:
        raise ValueError('Expected the exact Wave-33 sealed candidate list')
    rows = json.loads(raw)
    roster = {panel: [dict(mid=row['mid'], stock=row['stock'][:5],
                           rivals=row['rivals'] if row['scores']['real'] else [])
                      for row in rows if row['panel'] == panel] for panel in PANEL_SOURCES}
    model = json.loads(receipt.read_bytes())
    expected = f'zhuating/{RUNTIME_SLUG}/2'
    if model['ref'] != expected or model['status'] != 'VERIFIED_CPU_DECODE':
        raise ValueError('Expected the verified author runtime on the same Kaggle account')
    helpers, mounts, _ = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS={panel: mounts[panel] for panel in roster},
                    ROSTER=roster, FORWARD_PIN=FORWARD_PIN, RUNTIME_PIN=model['report_sha256'],
                    ASSET_SLUG=ASSET_SLUG, RUNTIME_SLUG=RUNTIME_SLUG, DRIVER=DRIVER)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    setup = PILOT[:PILOT.index('\nPROTON =')]
    shared = '\n'.join((pick_functions(FORWARD, ('pin', 'scan_condition', 'measured_scans', 'wrong_scan')),
                        pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings', 'resolve')),
                        pick_functions(PILOT, ('peaks_for_author', 'environment')), pick_functions(UTILITY, ('grade',))))
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n'.join((header, preamble, setup, shared, RUNNER))
    compile(code, SLUG, 'exec')
    compile(DRIVER, 'ttt_likelihood_driver', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[f'zhuating/{ASSET_SLUG}/1', expected, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    build(**vars(parser.parse_args()))
