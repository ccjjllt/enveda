"""Locate whether formula compatibility is lost during TTT decoding or later filtering."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_deep_attrition_cpu import REBASE_SHA
from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, pick_functions
from build_missing_catalogue_cpu import RUNNER as CATALOGUE
from build_native_forward_top5_cpu import RUNNER as FORWARD
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from build_ttt_msms_assets_cpu import SLUG as ASSET_SLUG
from build_ttt_msms_enveda_pilot_cpu import RUNNER as PILOT
from build_ttt_msms_runtime_cpu import SLUG as RUNTIME_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave71-ttt-formula-decoder-diagnostic'

DRIVER = r'''
from collections import Counter
import json
from pathlib import Path
import sys

import torch
from analytical_fm.data.datamodules import MultiModalDataCollator
from analytical_fm.generation.logit_processors import GuidedFormulaProcessor
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from ttt_msms_decode import model_and_preprocessors


assets, bart, source, destination = map(Path, sys.argv[1:])
torch.manual_seed(3247)
torch.set_num_threads(4)
RDLogger.DisableLog('rdApp.*')
model, config, preprocessors, tokenizer, _ = model_and_preprocessors(assets, bart)
beams = 8
jobs = json.loads(source.read_bytes())
formula_ids = preprocessors['Formula']([job['formula'] for job in jobs], padding=False)['input_ids']
collator = MultiModalDataCollator(preprocessors=preprocessors, data_config=config, model_type='CustomModel', dataset={},
                                  max_source_length={'Formula': max(map(len, formula_ids)) + 5}, max_target_length=128)
output = {}
for job, ids in zip(jobs, formula_ids, strict=True):
    formula = [job['formula']]
    encoded, mask = collator.prepare_encoder_input({'Formula': formula, 'MSMS': [job['peaks']]}, 'pt')
    processor = [GuidedFormulaProcessor(beams, formula, tokenizer)] if job['guided'] else None
    with torch.inference_mode():
        generated = model.generate({'encoder_input': encoded, 'encoder_pad_mask': mask}, n_beams=beams,
                                   logits_processor=processor)
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    if len(decoded) != beams:
        raise ValueError('Unexpected release decoder beam count')
    counts, formulas, accepted = Counter(), Counter(), {}
    for emitted in decoded:
        literal = emitted.replace(' ', '')
        if not literal:
            counts['empty'] += 1
            continue
        mol = Chem.MolFromSmiles(literal)
        if mol is None or not mol.GetNumAtoms():
            counts['unparseable'] += 1
            continue
        counts['parseable'] += 1
        actual = CalcMolFormula(mol)
        formulas[actual] += 1
        if actual == job['formula']:
            counts['expected_formula'] += 1
            accepted.setdefault(Chem.MolToSmiles(mol, isomericSmiles=False), None)
    output[job['id']] = dict(counts=dict(counts), formula_variants=len(formulas), same_formula=list(accepted),
                             formula_tokens_outside_vocab=ids.count(preprocessors['Formula'].unk_token_id))
    print('[ttt-formula-diagnostic] decoded', len(output), 'of', len(jobs), dict(counts), flush=True)
destination.write_text(json.dumps(output, sort_keys=True, separators=(',', ':'), allow_nan=False))
'''

RUNNER = r'''
from collections import Counter, defaultdict


def roster_order(mid):
    return hashlib.sha256(('ttt-formula-diagnosis/' + mid).encode()).digest()


prepared = prepare()
outside = sorted((mid for mid in prepared if mid in MISSING and prepared[mid]['real']), key=roster_order)[:2]
inside = sorted((mid for mid in prepared if mid not in MISSING and prepared[mid]['real']), key=roster_order)[:4]
roster = outside + inside
if len(roster) != 6:
    raise ValueError('Expected six fixed diagnostic cases with native spectra')
requests = []
for mid in roster:
    row = prepared[mid]
    for view, guided in (('real', False), ('real', True), ('wrong', True)):
        if row[view] is not None:
            mode = ('guided' if guided else 'unguided') + '_' + view
            requests.append(dict(id=f'{mid}/{mode}', formula=row['predicted_formula'], peaks=row[view], guided=guided))
with TemporaryDirectory(prefix='enveda-ttt-formula-diagnosis-') as folder:
    work = Path(folder)
    argv, env = environment(work)
    source, result = work / 'decode_inputs.json', work / 'decode_outputs.json'
    source.write_text(json.dumps(requests, allow_nan=False))
    subprocess.run([*argv, str(source), str(result)], cwd=work, env=env, check=True, timeout=4800)
    raw = result.read_bytes()
output = json.loads(raw)
if output.keys() != {row['id'] for row in requests}:
    raise ValueError('Author decoder diagnosis differs from the sealed input roster')
(OUT / 'ttt_formula_diagnostic_blind.json').write_bytes(raw)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
label_sets = {panel: labels(mount, compact)[0] for panel, mount in PANEL_MOUNTS.items()}
counts = defaultdict(Counter)
for key, result in output.items():
    mid, mode = key.split('/', 1)
    row = prepared[mid]
    target = label_sets[row['panel']][mid][0]
    passed_mass, exact = set(), False
    for literal in result['same_formula']:
        mol = Chem.MolFromSmiles(literal)
        if mol is not None and abs(ExactMolWt(mol) - row['neutral_mass']) <= row['neutral_mass'] * 1e-5:
            normalized, _ = official_digest_and_scaf(literal)
            passed_mass.add(normalized)
            exact |= normalized == target
    summary = counts[mode]
    summary.update(result['counts'])
    summary['cases'] += 1
    summary['beam_cases_with_expected_formula'] += bool(result['same_formula'])
    summary['cases_with_10ppm_candidate'] += bool(passed_mass)
    summary['exact_structures'] += exact
    summary['formula_token_oov_cases'] += result['formula_tokens_outside_vocab'] > 0
report = dict(status='SCORED_DIAGNOSTIC', competition_submission=False, baseline_sha256=BASELINE_SHA,
              runtime_sha256=RUNTIME_PIN, decode_sha256=hashlib.sha256(raw).hexdigest(), n=len(roster),
              outside_catalogue=len(outside), counts={key: dict(value) for key, value in counts.items()},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'ttt_formula_diagnostic_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[ttt-formula-diagnostic] complete', json.dumps(report['counts']), flush=True)
'''


def build(out, baseline, catalogue, runtime):
    source = baseline.read_bytes()
    if sha256(source).hexdigest() != REBASE_SHA:
        raise ValueError('Expected the pinned Wave-38 terminal baseline')
    miss = json.loads(catalogue.read_bytes())
    receipt = json.loads(runtime.read_bytes())
    version = f'zhuating/{RUNTIME_SLUG}/2'
    if miss['rebase_sha256'] != REBASE_SHA or len(miss['rows']) != 25 or receipt['ref'] != version:
        raise ValueError('Expected the fixed 25-query diagnostic and verified author runtime')
    slates = json.loads(source)
    cases = {panel: {row['mid']: slates[panel][row['mid']]['slates']['vtchk_v90s2_e1'] for row in miss['rows']
                     if row['panel'] == panel} for panel in PANEL_SOURCES}
    helpers, mounts, _ = panel_bundle()
    helpers += '\n\n' + pick_functions(CATALOGUE, ('labels',))
    settings = dict(HELPERS=helpers, PANEL_MOUNTS={panel: mounts[panel] for panel in cases}, CASES=cases,
                    MISSING=[row['mid'] for row in miss['rows'] if not row['target_matches']],
                    BASELINE_SHA=REBASE_SHA, RUNTIME_PIN=receipt['report_sha256'], ASSET_SLUG=ASSET_SLUG,
                    RUNTIME_SLUG=RUNTIME_SLUG, DRIVER=DRIVER, PROTON=1.007276466621)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    setup = PILOT[:PILOT.index('\nPROTON =')]
    shared = '\n'.join((pick_functions(FORWARD, ('pin','scan_condition','measured_scans','wrong_scan')),
                        pick_functions(EXCLUSIVE, ('candidate_identity','read_csv_rankings','resolve')),
                        pick_functions(PILOT, ('peaks_for_author','prepare','environment'))))
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n'.join((header, preamble, setup, shared, RUNNER))
    compile(code, SLUG, 'exec')
    compile(DRIVER, 'author_formula_diagnostic', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[f'zhuating/{ASSET_SLUG}/1', version, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('out', 'baseline', 'catalogue', 'runtime'):
        parser.add_argument('--' + arg, type=Path, required=True)
    build(**vars(parser.parse_args()))
