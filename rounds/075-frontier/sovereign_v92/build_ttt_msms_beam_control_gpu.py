"""Evaluate the author's default beam width on the fixed public NPLIB1 controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_e217_paired_scan_cpu import pick_functions
from build_ttt_msms_enveda_pilot_cpu import RUNNER as PILOT
from build_ttt_msms_formula_padding_cpu import DRIVER as PADDING_DRIVER
from build_ttt_msms_nplib1_control_cpu import DRIVER as REFERENCE_DRIVER


SLUG = 'enveda-075-wave84-ttt-nplib1-author-beams'
PADDING_PACKAGE_SHA = 'de83cda8b173b92012e16442e9d27dccaeea894d5f5620ca5f15f7d08c28888e'
T4_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'

DECODE = r'''
def decode(model, tokenizer, collator, rows, width):
    inputs, mask = prep(rows, collator)
    args = {'encoder_input': {name: value.cuda() for name, value in inputs.items()},
            'encoder_pad_mask': mask.cuda()}
    with torch.inference_mode():
        tokens = model.generate(args, n_beams=width).cpu()
    candidates = tokenizer.batch_decode(tokens, skip_special_tokens=True)
    if len(candidates) != len(rows) * width:
        raise ValueError('The author decoder returned an unexpected number of beams')
    results = []
    for i, row in enumerate(rows):
        parsed = 0
        accepted = {}
        for literal in candidates[i * width:(i + 1) * width]:
            molecule = Chem.MolFromSmiles(literal.replace(' ', ''))
            if molecule is not None and molecule.GetNumAtoms():
                parsed += 1
                if CalcMolFormula(molecule) == row['formula']:
                    accepted.setdefault(Chem.MolToSmiles(molecule, isomericSmiles=False), None)
        results.append(dict(id=row['id'], parsed=parsed, accepted=list(accepted)))
    return results


assets, bart, source_tree, corpus, old, output = map(Path, sys.argv[1:])
RDLogger.DisableLog('rdApp.*')
torch.manual_seed(3247)
torch.backends.cuda.matmul.allow_tf32 = False
if not torch.cuda.is_available() or torch.__version__ != '2.6.0+cu124':
    raise RuntimeError('This comparison requires the registered CUDA torch build and a GPU')
cases, eligible = choose_cases(corpus, source_tree)
targets, rows = zip(*cases, strict=True)
legacy = json.loads(old.read_bytes())
if eligible != 1398 or [row['id'] for row in rows] != [row['id'] for row in legacy]:
    raise ValueError('The registered 24 public controls changed')
model, config, preprocessors, tokenizer, _ = model_and_preprocessors(assets, bart)
train = training_formulas(corpus, source_tree)
collator = MultiModalDataCollator(dataset={'train': Dataset.from_dict({'Formula': train})},
                                  preprocessors=preprocessors, data_config=config, model_type='CustomModel',
                                  max_target_length=128)
if len(train) != 14897 or collator.max_source_length['Formula'] != 14:
    raise ValueError('The public reference padding differs from the Wave-82 reconstruction')
model.cuda()
print('[ttt-author-beams] running', torch.cuda.get_device_name(), flush=True)
plans = {'8': [], '50': []}
for width, batch_size in ((8, 4), (50, 1)):
    for start in range(0, len(rows), batch_size):
        plans[str(width)].extend(decode(model, tokenizer, collator, rows[start:start + batch_size], width))
        print('[ttt-author-beams] decoded', width, len(plans[str(width)]), flush=True)
sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
output.with_name('ttt_author_beams_blind.json').write_bytes(sealed)
grades = {}
for width, results in plans.items():
    n = len(results)
    ranks = [row['accepted'].index(truth) + 1 if truth in row['accepted'] else 0
             for row, truth in zip(results, targets, strict=True)]
    grades[width] = dict(n=n, parsed_beams=sum(row['parsed'] for row in results),
                         with_formula=sum(bool(row['accepted']) for row in results),
                         exact_top1=ranks.count(1), exact_top10=sum(0 < rank <= 10 for rank in ranks),
                         exact_any=sum(rank > 0 for rank in ranks))
report = dict(grades=grades, prediction_sha256=hashlib.sha256(sealed).hexdigest(),
              torch=torch.__version__, device=torch.cuda.get_device_name(),
              peak_gpu_bytes=torch.cuda.max_memory_allocated())
output.write_text(json.dumps(report, allow_nan=False))
'''

RUN = r'''
start = monotonic()
prior = pin(find_file(REFERENCE_SLUG, 'ttt_nplib1_control_blind.json'), REFERENCE_PREDICTION)
with TemporaryDirectory(prefix='enveda-ttt-author-beams-') as folder:
    work = Path(folder)
    archive = work / 'canopus.zip'
    source = download(BENCHMARK_URL, archive, CORPUS_BYTES, CORPUS_PIN)
    argv, env = environment(work)
    gpu_site = work / 'cuda-site'
    gpu_wheels = work / 'cuda-wheels'
    pip = [argv[0], '-m', 'pip', '--isolated']
    subprocess.run([*pip, 'download', '--only-binary=:all:', '--no-cache-dir', '--dest', str(gpu_wheels),
                    '--index-url', 'https://download.pytorch.org/whl/cu124',
                    'torch==2.6.0+cu124'], cwd=work, env=env, check=True, timeout=1200)
    paths = sorted(gpu_wheels.glob('*.whl'))
    if not paths or len(paths) != len(list(gpu_wheels.iterdir())):
        raise ValueError('Expected a complete CUDA wheel set')
    wheels = {}
    for path in paths:
        with path.open('rb') as handle:
            wheels[path.name] = file_digest(handle, 'sha256').hexdigest()
    subprocess.run([*pip, 'install', '--no-index', '--no-deps', '--target', str(gpu_site), *map(str, paths)],
                   cwd=work, env=env, check=True, timeout=600)
    for path in paths:
        path.unlink()
    env['PYTHONPATH'] = os.pathsep.join((env['PYTHONPATH'], str(gpu_site)))
    author = work / 'source' / f'MultimodalAnalytical-{AUTHOR_COMMIT}'
    output = work / 'ttt_author_beams_report.json'
    subprocess.run([*argv, str(author), str(archive), str(prior), str(output)],
                   cwd=work, env=env, check=True, timeout=5400)
    report = json.loads(output.read_bytes())
    sealed = pin(output.with_name('ttt_author_beams_blind.json'), report['prediction_sha256']).read_bytes()
(OUT / 'ttt_author_beams_blind.json').write_bytes(sealed)
report.update(status='SCORED_DIAGNOSTIC', competition_inputs=False, competition_submission=False,
              baseline_prediction_sha256=REFERENCE_PREDICTION, source=source, author_commit=AUTHOR_COMMIT,
              gpu_wheels=wheels, elapsed_s=round(monotonic() - start, 3))
(OUT / 'ttt_author_beams_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[ttt-author-beams] complete', json.dumps(report['grades']), flush=True)
'''


def build(out, padding):
    raw = (padding / 'run.py').read_bytes()
    if sha256(raw).hexdigest() != PADDING_PACKAGE_SHA:
        raise ValueError('Expected the exact Wave-82 public control package')
    source = raw.decode()
    imports = source[source.index('\nimport json\n'):source.index('\ndef environment(work):')]
    first = source[:source.index('\nDRIVER = ')]
    driver = REFERENCE_DRIVER.split('\nassets, bart, source_tree, benchmark, output', 1)[0]
    driver = driver.replace('import generate, model_and_preprocessors', 'import model_and_preprocessors')
    driver += PADDING_DRIVER[:PADDING_DRIVER.index('\ndef teacher_logp')] + DECODE
    compile(driver, 'ttt_author_beams_driver', 'exec')
    environment = pick_functions(PILOT, ('environment',)).replace(
        "for name, value in seal['wheels'].items()]", "for name, value in seal['wheels'].items() if not name.startswith('torch-')]")
    code = '\n'.join((first, f'DRIVER = {driver!r}', imports, environment, RUN))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = json.loads((padding / 'kernel-metadata.json').read_bytes())
    metadata.update(id=f'zhuating/{SLUG}', title=SLUG, enable_gpu=True, machine_shape='NvidiaTeslaT4',
                    docker_image=T4_IMAGE)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--padding', type=Path, required=True)
    build(**vars(parser.parse_args()))
