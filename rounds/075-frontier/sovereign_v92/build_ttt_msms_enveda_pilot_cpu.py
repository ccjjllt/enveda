"""Measure TTT-MS/MS candidate supply on the fixed Enveda deep-pool misses."""

import argparse
import hashlib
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
from build_ttt_msms_runtime_cpu import SLUG as RUNTIME_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave47-ttt-msms-enveda-pilot'

DRIVER = r'''
import json
from pathlib import Path
import sys

import torch
from ttt_msms_decode import generate, model_and_preprocessors

assets, bart, source, output = map(Path, sys.argv[1:5])
beams = int(sys.argv[5])
torch.manual_seed(3247)
torch.set_num_threads(4)
runtime = model_and_preprocessors(assets, bart)
rows = json.loads(source.read_bytes())
results = []
for start in range(0, len(rows), 4):
    results.extend(generate(*runtime[:4], rows[start:start + 4], beams))
    print('[ttt-enveda] decoded', len(results), 'of', len(rows), flush=True)
output.write_text(json.dumps(results, separators=(',', ':'), allow_nan=False))
'''

RUNNER = r'''
import tarfile
from collections import Counter
from hashlib import file_digest
from tempfile import TemporaryDirectory
from zipfile import ZipFile

PROTON = 1.007276466621
BEAMS = 16


def peaks_for_author(peaks):
    mz, intensity = peaks
    percent = intensity * (100. / intensity.max())
    order = np.argsort(mz, kind='stable')
    return [[float(mz[i]), round(float(percent[i]), 5)] for i in order if percent[i] > 1.]


def prepare():
    prepared = {}
    for panel, source in PANEL_MOUNTS.items():
        mount = find_file(source, 'koushik_stock.csv').parent
        stock = read_csv_rankings(mount / 'koushik_stock.csv')
        before_vt = read_csv_rankings(mount / 'submission_before_vt.csv')
        virtual_file = mount / 'vt_lists.json'
        virtual = json.loads(virtual_file.read_bytes()) if virtual_file.is_file() else {}
        scans, donors = measured_scans(pd.read_parquet(mount / 'effective_query_spectra.parquet'))
        for mid, slate in CASES[panel].items():
            record = dict(panel=panel, predicted_formula='', neutral_mass=None, real=None, wrong=None)
            if scans.get(mid):
                best = max(scans[mid], key=lambda scan: len(scan[-1][0]))
                donor = wrong_scan(mid, best, donors)
                _, formula = resolve(slate[:1], (stock[mid], before_vt[mid], (virtual.get(mid) or {}).get('smiles', ())))[0]
                record.update(predicted_formula=formula, neutral_mass=best[2] - PROTON,
                              real=peaks_for_author(best[-1]), wrong=peaks_for_author(donor[-1]) if donor else None)
            prepared[mid] = record
    if len(prepared) != 25:
        raise ValueError('The frozen 25-query diagnostic roster changed')
    return prepared


def environment(work):
    runtime = find_file(RUNTIME_SLUG, 'ttt_msms_cpu_runtime_report.json')
    seal = json.loads(pin(runtime, RUNTIME_PIN).read_bytes())
    if seal['status'] != 'VERIFIED_CPU_DECODE' or seal['competition_inputs']:
        raise ValueError('The author runtime has no successful offline decode')
    root = runtime.parent
    archive = find_file(ASSET_SLUG, 'ttt_msms_assets_report.json')
    manifest = json.loads(pin(archive, seal['asset_pin']).read_bytes())
    for name, item in manifest['files'].items():
        pin(archive.with_name(name), item['sha256'])
    python_tar = pin(root / seal['python']['filename'], seal['python']['sha256'])
    with tarfile.open(python_tar) as tar:
        tar.extractall(work, filter='data')
    source_path = work / 'source'
    with ZipFile(archive.with_name('ttt_msms_source.zip')) as bundle:
        bundle.extractall(source_path)
    author = source_path / f'MultimodalAnalytical-{seal["source_commit"]}' / 'src'
    wheel_dir, site, bart = (work / name for name in ('wheels', 'site', 'bart'))
    bart.mkdir()
    (bart / 'config.json').write_bytes(pin(root / seal['bart']['filename'], seal['bart']['sha256']).read_bytes())
    with ZipFile(pin(root / seal['wheelhouse']['filename'], seal['wheelhouse']['sha256'])) as bundle:
        if set(bundle.namelist()) != set(seal['wheels']):
            raise ValueError('Unexpected TTT wheelhouse inventory')
        bundle.extractall(wheel_dir)
    wheels = [pin(wheel_dir / name, value['sha256']) for name, value in seal['wheels'].items()]
    python = work / 'python/bin/python3'
    env = dict(os.environ, PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TORCH_FORCE_WEIGHTS_ONLY_LOAD='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    subprocess.run([str(python), '-m', 'pip', '--isolated', 'install', '--no-index', '--no-deps',
                    '--target', str(site), *map(str, wheels)], env=env, check=True, timeout=600)
    env['PYTHONPATH'] = os.pathsep.join(map(str, (site, author)))
    env['MPLBACKEND'] = 'Agg'
    decoder = seal['decoder']
    (work / decoder['filename']).write_bytes(pin(root / decoder['filename'], decoder['sha256']).read_bytes())
    driver = work / 'infer.py'
    driver.write_text(DRIVER)
    return [str(python), str(driver), str(archive.parent), str(bart)], env


def run_arm(work, argv, env, rows, formulas, arm):
    requests = []
    for mid, row in rows.items():
        formula = formulas.get(mid, '')
        if formula:
            for view in ('real', 'wrong'):
                if row[view]:
                    requests.append(dict(id=f'{mid}/{view}', formula=formula, peaks=row[view]))
    query_path, output_path = (work / f'{arm}-{kind}.json' for kind in ('input', 'output'))
    query_path.write_text(json.dumps(requests, allow_nan=False))
    if not requests:
        output_path.write_text('[]')
    else:
        subprocess.run([*argv, str(query_path), str(output_path), str(BEAMS)], cwd=work, env=env, check=True, timeout=7800)
    predictions = {row['id']: row['accepted'] for row in json.loads(output_path.read_bytes())}
    if predictions.keys() != {req['id'] for req in requests}:
        raise ValueError(f'TTT decode roster differs for {arm}')
    sealed = hashlib.sha256(output_path.read_bytes()).hexdigest()
    print('[ttt-enveda] sealed', arm, len(predictions), sealed, flush=True)
    return predictions, sealed


def ranks(predictions, mid, mode, target, mass):
    literals = predictions.get(f'{mid}/{mode}', [])
    order = {}
    for literal in literals:
        mol = Chem.MolFromSmiles(literal)
        if mol is None or abs(ExactMolWt(mol) - mass) > mass * 1e-5:
            continue
        key, _ = official_digest_and_scaf(literal)
        order.setdefault(key, len(order) + 1)
    return order.get(target), len(order)


def summarize(details):
    sums = Counter()
    for row in details:
        sums['predicted_formula_correct'] += row['formula_correct']
        for arm, info in row['arms'].items():
            sums[f'{arm}_feasible_cases'] += info['n_candidates'] > 0
            sums[f'{arm}_exact_hits'] += info['rank'] is not None
            sums[f'{arm}_top1'] += info['rank'] == 1
    return dict(n=len(details), counts=dict(sums))


prepared = prepare()
with TemporaryDirectory(prefix='enveda-ttt-pilot-') as directory:
    work = Path(directory)
    argv, env = environment(work)
    guessed = {mid: row['predicted_formula'] for mid, row in prepared.items()}
    predicted, seal_predicted = run_arm(work, argv, env, prepared, guessed, 'predicted')
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    label_sets = {panel: labels(mount, compact)[0] for panel, mount in PANEL_MOUNTS.items()}
    truths = {mid: label_sets[row['panel']][mid] for mid, row in prepared.items()}
    oracle_formulas = {mid: CalcMolFormula(Chem.MolFromSmiles(truth[1])) for mid, truth in truths.items()}
    oracle, seal_oracle = run_arm(work, argv, env, prepared, oracle_formulas, 'oracle')
    details = []
    for mid, row in prepared.items():
        arms = {}
        mass = row['neutral_mass']
        for arm, predictions in (('predicted', predicted), ('oracle', oracle)):
            for view in ('real', 'wrong'):
                rank, n = ranks(predictions, mid, view, truths[mid][0], mass) if mass else (None, 0)
                arms[f'{arm}_{view}'] = dict(rank=rank, n_candidates=n)
        details.append(dict(mid=mid, panel=row['panel'], formula_correct=guessed[mid] == oracle_formulas[mid],
                            measured=bool(row['real']), paired=bool(row['wrong']), arms=arms))
report = dict(status='SCORED_DIAGNOSTIC', competition_submission=False, baseline_sha256=BASELINE_SHA,
              catalogue_report_sha256=CATALOGUE_PIN, runtime_sha256=RUNTIME_PIN, beams=BEAMS,
              prediction_sha256=seal_predicted, oracle_sha256=seal_oracle,
              model_training_exposure='Unresolved for this cohort; estimates target this fixed diagnosis only.',
              results=dict(all=summarize(details), outside_main_window=summarize([r for r in details if r['mid'] in MISSING]),
                           paired=summarize([r for r in details if r['paired']])),
              details=details, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'ttt_msms_enveda_pilot_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[ttt-enveda] exact candidate supply', json.dumps(report['results']), flush=True)
'''


def build(out, baseline, catalogue_report, runtime_report, runtime_version):
    catalogue = catalogue_report.read_bytes()
    case_rows = json.loads(catalogue)['rows']
    raw_baseline = baseline.read_bytes()
    if hashlib.sha256(raw_baseline).hexdigest() != REBASE_SHA or len(case_rows) != 25:
        raise ValueError('Expected the original frozen ranking and the 25 catalogue misses')
    runtime = runtime_report.read_bytes()
    if json.loads(runtime)['status'] != 'VERIFIED_CPU_DECODE':
        raise ValueError('An actual author checkpoint decoding receipt is required')
    archive = json.loads(raw_baseline)
    cases = {panel: {row['mid']: archive[panel][row['mid']]['slates']['vtchk_v90s2_e1'] for row in case_rows
                     if row['panel'] == panel} for panel in PANEL_SOURCES}
    helpers, mounts, _ = panel_bundle()
    helpers += '\n\n' + pick_functions(CATALOGUE, ('labels',))
    settings = dict(HELPERS=helpers, PANEL_MOUNTS={panel: mounts[panel] for panel in cases}, CASES=cases,
                    MISSING=[row['mid'] for row in case_rows if not row['target_matches']],
                    BASELINE_SHA=REBASE_SHA, CATALOGUE_PIN=hashlib.sha256(catalogue).hexdigest(),
                    RUNTIME_PIN=hashlib.sha256(runtime).hexdigest(), ASSET_SLUG=ASSET_SLUG, RUNTIME_SLUG=RUNTIME_SLUG,
                    DRIVER=DRIVER)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    shared = '\n'.join((pick_functions(FORWARD, ('pin', 'scan_condition', 'measured_scans', 'wrong_scan')),
                        pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings', 'resolve'))))
    entry = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + shared + RUNNER
    compile(entry, SLUG, 'exec')
    compile(DRIVER, 'ttt_msms_pilot_driver', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[f'zhuating/{ASSET_SLUG}/1', f'zhuating/{RUNTIME_SLUG}/{runtime_version}', *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--catalogue-report', type=Path, required=True)
    parser.add_argument('--runtime-report', type=Path, required=True)
    parser.add_argument('--runtime-version', type=int, required=True)
    args = parser.parse_args()
    build(args.out, args.baseline, args.catalogue_report, args.runtime_report, args.runtime_version)
