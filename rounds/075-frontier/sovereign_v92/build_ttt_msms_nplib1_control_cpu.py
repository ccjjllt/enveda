"""Replay the released TTT decoder on spectra from its own held-out benchmark."""

import argparse
import json
from pathlib import Path

from build_e217_paired_scan_cpu import RUNNER as PAIR
from build_e217_paired_scan_cpu import pick_functions
from build_native_forward_top5_cpu import RUNNER as FORWARD
from build_ttt_msms_assets_cpu import RUNNER as ASSETS, SLUG as ASSET_SLUG
from build_ttt_msms_enveda_pilot_cpu import RUNNER as PILOT
from build_ttt_msms_runtime_cpu import SLUG as RUNTIME_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave72-ttt-nplib1-reference-control'
BENCHMARK_URL = 'https://bio.informatik.uni-jena.de/wp-content/uploads/2020/08/svm_training_data.zip'
DRIVER = r'''
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from ttt_msms_decode import generate, model_and_preprocessors


def molecule_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol and mol.GetNumAtoms() else None


def read_ms(raw):
    metadata, spectra, active = {}, [], None
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith(('>collision', '>ms2peaks')):
            active = []
        elif line.startswith('>'):
            key, _, value = line[1:].partition(' ')
            metadata[key] = value
        elif active is not None and not line:
            if active:
                spectra.append(active)
            active = None
        elif active is not None and not line.startswith('#'):
            pieces = line.split()
            if len(pieces) == 2:
                active.append(tuple(map(float, pieces)))
    return metadata, spectra


def choose_cases(archive_path, author_source):
    folder = author_source / 'paper_replication/msms/data_preparation/nplib1-full_split'
    test = set((folder / 'test.txt').read_text().splitlines())
    non_test = {molecule_key(smiles) for split in ('train', 'val')
                for smiles in (folder / f'{split}.txt').read_text().splitlines()}
    by_key = {}
    with ZipFile(archive_path) as archive:
        names = sorted(map(PurePosixPath, archive.namelist()))
        index, = (p for p in names if p.name == 'compound_ids.tsv' and '__MACOSX' not in p.parts)
        roster = csv.DictReader(StringIO(archive.read(str(index)).decode('utf-8-sig')), delimiter='\t')
        allowed = {row['name'] for row in roster}
        for path in names:
            if path.parent.name != 'public_data' or path.suffix != '.ms' or path.stem not in allowed:
                continue
            metadata, spectra = read_ms(archive.read(str(path)).decode())
            if metadata.get('ionization', '').replace(' ', '') != '[M+H]+' or not spectra:
                continue
            mol = Chem.MolFromSmiles(metadata.get('smiles', ''))
            if not mol or not mol.GetNumAtoms() or Chem.MolToSmiles(mol) not in test:
                continue
            key = Chem.MolToSmiles(mol, isomericSmiles=False)
            if key in non_test or key in by_key:
                continue
            formula = metadata.get('formula')
            if not formula or formula != CalcMolFormula(mol):
                continue
            for spectrum in spectra:
                scale = max(intensity for _, intensity in spectrum)
                if scale <= 0:
                    continue
                scaled = [(mz, round(intensity * 100. / scale, 5)) for mz, intensity in spectrum]
                peaks = [[mz, intensity] for mz, intensity in scaled if intensity > 1.]
                if peaks:
                    by_key[key] = dict(id=path.stem, formula=formula, peaks=peaks)
                    break
    ordered = sorted(by_key, key=lambda key: hashlib.sha256(('nplib1-reference-v1/' + key).encode()).digest())
    if len(ordered) < 24:
        raise ValueError(f'Only {len(ordered)} qualifying public test identities')
    return [(key, by_key[key]) for key in ordered[:24]], len(ordered)


assets, bart, source_tree, benchmark, output = map(Path, sys.argv[1:])
torch.manual_seed(3247)
torch.set_num_threads(4)
RDLogger.DisableLog('rdApp.*')
cases, eligible = choose_cases(benchmark, source_tree)
rows = [row for _, row in cases]
if len({row['id'] for row in rows}) != len(rows):
    raise ValueError('Benchmark spectrum IDs must be unique')
runtime = model_and_preprocessors(assets, bart)
results = []
for start in range(0, len(rows), 4):
    results.extend(generate(*runtime[:4], rows[start:start + 4], 8))
    print('[ttt-reference] decoded', len(results), 'of', len(rows), flush=True)
if [row['id'] for row in results] != [row['id'] for row in rows]:
    raise ValueError('Decoder result and benchmark case order differ')
blind = json.dumps(results, separators=(',', ':'), allow_nan=False).encode()
output.with_name('ttt_nplib1_control_blind.json').write_bytes(blind)
ranks = [next((i for i, smiles in enumerate(row['accepted'], 1) if molecule_key(smiles) == key), None)
         for (key, _), row in zip(cases, results, strict=True)]
output.write_text(json.dumps(dict(eligible=eligible, n=len(rows), beams=8,
                                 cases_with_formula_candidate=sum(bool(row['accepted']) for row in results),
                                 exact_top1=ranks.count(1), exact_top8=sum(rank is not None for rank in ranks),
                                 mean_reciprocal_rank=sum(1 / rank for rank in ranks if rank) / len(ranks),
                                 prediction_sha256=hashlib.sha256(blind).hexdigest()), allow_nan=False))
'''


RUNNER = r'''
start = monotonic()
with TemporaryDirectory(prefix='enveda-ttt-benchmark-') as folder:
    work = Path(folder)
    archive = work / 'canopus.zip'
    source = download(BENCHMARK_URL, archive, 1 << 30)
    argv, env = environment(work)
    release = json.loads(pin(find_file(RUNTIME_SLUG, 'ttt_msms_cpu_runtime_report.json'), RUNTIME_PIN).read_bytes())
    author = work / 'source' / f'MultimodalAnalytical-{release["source_commit"]}'
    output = work / 'ttt_nplib1_control_results.json'
    subprocess.run([*argv, str(author), str(archive), str(output)], env=env, cwd=work, check=True, timeout=4800)
    report = json.loads(output.read_bytes())
    blind = output.with_name('ttt_nplib1_control_blind.json').read_bytes()
    if sha256(blind).hexdigest() != report['prediction_sha256']:
        raise ValueError('Unexpected benchmark prediction seal')
(OUT / 'ttt_nplib1_control_blind.json').write_bytes(blind)
report.update(status='SCORED_REFERENCE', competition_inputs=False, competition_submission=False,
              source=source, source_commit=release['source_commit'], runtime_sha256=RUNTIME_PIN,
              elapsed_s=round(monotonic() - start, 3))
(OUT / 'ttt_nplib1_control_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[ttt-reference] complete', json.dumps(report), flush=True)
'''


def build(out, receipt):
    runtime = json.loads(receipt.read_bytes())
    ref = f'zhuating/{RUNTIME_SLUG}/2'
    if runtime['ref'] != ref or runtime['status'] != 'VERIFIED_CPU_DECODE':
        raise ValueError('Expected the successful author runtime receipt')
    settings = dict(ASSET_SLUG=ASSET_SLUG, RUNTIME_SLUG=RUNTIME_SLUG,
                    RUNTIME_PIN=runtime['report_sha256'], BENCHMARK_URL=BENCHMARK_URL, DRIVER=DRIVER)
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
    shared = (pick_functions(PAIR, ('find_file',)), pick_functions(FORWARD, ('pin',)),
              pick_functions(ASSETS, ('download',)), pick_functions(PILOT, ('environment',)))
    header = '\n'.join(f'{key} = {value!r}' for key, value in settings.items())
    source = '\n'.join((header, preamble, *shared, RUNNER))
    compile(DRIVER, 'author_benchmark_driver', 'exec')
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=True,
                    enable_tpu=False, docker_image=CPU_IMAGE, dataset_sources=[], competition_sources=[],
                    kernel_sources=[f'zhuating/{ASSET_SLUG}/1', ref])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    build(**vars(parser.parse_args()))
