"""Replay SIRIUS 4.9.3 on a fixed E18057 shortlist and grade it separately."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import file_digest, sha256
from inspect import getsource
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
from runpy import run_path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


HERE = Path(__file__).resolve().parent
from sirius_native_formula_smoke import (
    ADDUCTS, LEGACY_INPUT_PIN, QUERY, QUERY_PIN, RANK, RANK_ROWS_PIN, RESULT, digest,
)


SLUG = 'enveda-075-e18057-sirius-native-formula-eval'
SMOKE_REF = 'jiyujia/enveda-075-e18057-sirius-native-formula-smoke-493/2'
SMOKE_INPUTS = 'sirius_native_formula_smoke_inputs.json'
RELEASE = 'jiyujia/enveda-075-sirius-493-release/1'
RELEASE_PIN = '7595ad114dde43dd1f767ed7526aa4928f92a97c361b161623d27cc9c340f39b'
RELEASE_ASSET = 'af1548ed2164f4ecbec91ee6775f3a02d62724b52131992015933f62937928a9'
CATALOG = 'jiyujia/enveda-075-e18057-catalog-formula/1'
CATALOG_PIN = '316b9c2f6c7af3c47d71afef31bfee9586f9cda2dcb92f1434a37224374ee18e'
LABELS = 'jiyujia/enveda-075-e180-nonprotonated-select/2'
LABELS_PIN = 'd6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552'
REACHABILITY = 'jiyujia/enveda-075-los-formula-reachability/1'
REACHABILITY_PIN = 'e3eb7aff876120efe71821d2ddb6f3659da847c339cee98a379d929c6ad1b04d'
REACHABILITY_ROWS_PIN = '3480018ff633d8beeaf81e6fdc9127fcb1cf722606d6f045f6415367d886f036'
EVAL_SEAL = 'sirius_native_formula_eval_seal.json'
PREDICTIONS = 'sirius_native_formula_eval_predictions.json'
EVAL_RESULT = 'sirius_native_formula_eval_result.json'
EVAL_ROWS = 'sirius_native_formula_eval_rows.csv'
ARMS = ('original', 'real', 'wrong', 'real_common', 'wrong_common')


def scored_formulas(call, candidates):
    if call is None or call['return_code'] != 0 or call.get('parse_error') or call.get('rejected'):
        return {}
    accepted = call.get('accepted', [])
    scores = {item['formula']: item['tree_score'] for item in accepted}
    if (len(scores) != len(accepted) or not scores.keys() <= set(candidates)
            or not all(math.isfinite(value) for value in scores.values())):
        raise ValueError('A tree score is duplicated, nonfinite, or outside the fixed shortlist')
    return scores


def verify_smoke(seal_file, smoke_pin):
    if digest(seal_file) != smoke_pin:
        raise ValueError('The SIRIUS 4.9.3 v2 smoke seal digest differs')
    seal = json.loads(seal_file.read_bytes())
    expected = dict(status='SMOKE_VERIFIED', sirius_version='4.9.3', release=RELEASE,
                    release_seal_sha256=RELEASE_PIN, asset_sha256=RELEASE_ASSET,
                    query=QUERY, query_sha256=QUERY_PIN, rank=RANK, rank_rows_sha256=RANK_ROWS_PIN,
                    input_sha256=LEGACY_INPUT_PIN, selected=6, candidate_slots=22, no_truth=True,
                    expected_adducts=sorted(ADDUCTS))
    if any(seal.get(key) != value for key, value in expected.items()):
        raise ValueError('SIRIUS 4.9.3 v2 has not verified all six original native adduct cases')
    paths = seal_file.with_name(SMOKE_INPUTS), seal_file.with_name(RESULT)
    if any(digest(path) != seal[key] for path, key in zip(paths, ('input_sha256', 'result_sha256'), strict=True)):
        raise ValueError('The original smoke input or output bytes differ')
    plan, calls = (json.loads(path.read_bytes()) for path in paths)
    if (len(plan) != 6 or sorted(plan) != seal['verified'] or calls.keys() != plan.keys()
            or {case['adduct'] for case in plan.values()} != ADDUCTS
            or sum(len(case['candidates']) for case in plan.values()) != 22):
        raise ValueError('The v2 smoke artifact does not bind the six cases and 22 candidate slots')
    coverage = 0
    for mid, case in plan.items():
        candidates = case['candidates']
        scores = scored_formulas(calls[mid], candidates)
        if not scores or calls[mid]['missing'] != [f for f in candidates if f not in scores]:
            raise ValueError(f'The v2 smoke has no auditable passing tree for {mid}')
        coverage += len(scores)
    if coverage != seal['valid_tree_rows']:
        raise ValueError('The v2 smoke tree coverage does not reconcile with its seal')
    return coverage


def frozen_cases(inputs):
    import pyarrow.parquet as pq

    manifest = json.loads(artifact(inputs, QUERY, 'blind_manifest.json', MANIFEST_PIN).read_bytes())
    rank_seal = json.loads(artifact(inputs, RANK, 'complete_formula_seal.json', RANK_PIN).read_bytes())
    catalog_seal = json.loads(artifact(inputs, CATALOG, 'e180_catalog_formula_seal.json', CATALOG_PIN).read_bytes())
    if ((manifest['molecules'], manifest['spectra'], manifest['files']['test.parquet']) != (57, 201, QUERY_PIN)
            or (rank_seal['status'], rank_seal['cases'], rank_seal['candidates'], rank_seal['rankings_sha256'])
            != ('sealed', 57, 5580, RANK_ROWS_PIN)
            or (catalog_seal['status'], catalog_seal['cases'], catalog_seal['scans'], catalog_seal['query_manifest_sha256'])
            != ('sealed', 57, 201, MANIFEST_PIN)):
        raise ValueError('Frozen anonymous query or formula inventory geometry differs')
    ranked = json.loads(artifact(inputs, RANK, 'complete_formula_predictions.json', RANK_ROWS_PIN).read_bytes())
    catalog = json.loads(artifact(inputs, CATALOG, 'e180_catalog_formula_predictions.json',
                                  catalog_seal['predictions_sha256']).read_bytes())
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = pq.read_table(artifact(inputs, QUERY, 'test.parquet', QUERY_PIN), columns=columns).to_pylist()
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row['molecule_id']][row['adduct']].append(row)
    if (len(rows) != 201 or len({r['spectrum_id'] for r in rows}) != 201 or len(groups) != 57
            or groups.keys() != ranked.keys() or groups.keys() != catalog.keys()):
        raise ValueError('Frozen prediction, catalog, and spectral rosters differ')

    neutral = {mid: row['neutral'] for mid, row in catalog.items()}
    if any(not math.isfinite(x) or x <= 0 for x in neutral.values()):
        raise ValueError('Invalid frozen catalog neutral mass')
    cases = {}
    for mid, entry in sorted(ranked.items()):
        adduct = min(groups[mid], key=lambda ion: (-len(groups[mid][ion]), ion))
        if adduct != entry['adduct']:
            raise ValueError(f'The dominant native adduct differs for {mid}')
        arms = entry['arms']
        proposals = {arm: arms[arm][:2] for arm in ('fiddle', 'c34')}
        candidates = list(dict.fromkeys(f for pair in zip_longest(*proposals.values()) for f in pair if f is not None))
        if (not 1 <= len(candidates) <= 4 or not set(candidates) <= set(arms['mass'])
                or len({frozenset(composition(f).items()) for f in candidates}) != len(candidates)):
            raise ValueError(f'Invalid fixed FIDDLE/C34 shortlist for {mid}')
        scans = sorted(groups[mid][adduct], key=lambda row: row['spectrum_id'])
        choices = [(abs(neutral[mid] - neutral[other]), other) for other in groups if other != mid
                   and len(groups[other].get(adduct, ())) == len(scans) and abs(neutral[mid] - neutral[other]) <= 10.]
        distance, donor = min(choices) if choices else (None, None)
        donor_scans = sorted(groups[donor][adduct], key=lambda row: row['spectrum_id']) if donor else []
        cases[mid] = dict(adduct=adduct, cohort=0, formulas=candidates, proposals=proposals, scans=scans,
                          donor=donor, donor_distance_da=distance, donor_scans=donor_scans)
    coverage = Counter(case['adduct'] for case in cases.values())
    if coverage.keys() != ADDUCTS:
        raise ValueError('The 57-case evaluation no longer covers the six frozen adducts')
    for case in cases.values():
        case['cohort'] = coverage[case['adduct']]
    return cases


def run_case(executable, work, outputs, mid, arm, case):
    run_id = f'{mid}-{arm}'
    input_path = work / f'{run_id}.ms'
    plan = write_ms(input_path, mid, case)
    with TemporaryDirectory(prefix=f'{run_id}-', dir=work) as directory:
        project = Path(directory) / 'project'
        command = [str(executable), '--input', str(input_path), '--output', str(project), 'formula', '--profile', 'qtof',
                   '--ppm-max', '10', '--ppm-max-ms2', '10', '--no-isotope-filter', '--no-isotope-score',
                   '--tree-timeout', '12', '--compound-timeout', '100', '--candidates', str(len(case['formulas'])),
                   '--database', 'none', '--ions-considered', case['adduct'], '--ions-enforced', case['adduct']]
        for formula in case['formulas']:
            command.extend(('--formulas', formula))
        start = monotonic()
        log = outputs / f'{run_id}.log'
        with log.open('w') as stream:
            try:
                code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=180, cwd=work).returncode
            except subprocess.TimeoutExpired:
                code = 'TIMEOUT'
        paths = list(project.rglob('formula_candidates.tsv'))
        call = dict(return_code=code, seconds=round(monotonic() - start, 3), log_sha256=digest(log), summary_count=len(paths))
        if len(paths) == 1:
            raw = outputs / f'{run_id}.tsv'
            raw.write_bytes(paths[0].read_bytes())
            call['raw_summary_sha256'] = digest(raw)
            try:
                call.update(tree_rows(raw, mid, case, legacy=True))
            except ValueError as error:
                call['parse_error'] = str(error)
        terms = ('unmatched argument', 'error', 'exception', 'no candidates')
        if code != 0 or len(paths) != 1 or call.get('parse_error'):
            call['diagnostics'] = [line for line in log.read_text(errors='replace').splitlines()
                                   if any(term in line.lower() for term in terms)][:10]
    return plan, call


def rank_arms(candidates, calls):
    real, wrong = (scored_formulas(calls[arm], candidates) for arm in ('real', 'wrong'))
    common = real.keys() & wrong.keys()

    def rank(scores, support):
        # Stable sorting keeps exact ties in their original supported order.
        sorted_formulas = iter(sorted((f for f in candidates if f in support), key=lambda f: -scores[f]))
        return [next(sorted_formulas) if f in support else f for f in candidates]

    arms = dict(original=candidates, real=rank(real, real), wrong=rank(wrong, wrong),
                real_common=rank(real, common), wrong_common=rank(wrong, common))
    return arms, dict(real=len(real), wrong=len(wrong), common=len(common))


def predict(inputs, out, smoke_pin):
    coverage = verify_smoke(artifact(inputs, SMOKE_REF, SEAL, smoke_pin), smoke_pin)
    release = json.loads(artifact(inputs, RELEASE, 'sirius_release_seal.json', RELEASE_PIN).read_bytes())
    if (release['status'], release['version'], release['archive_sha256']) != ('PINNED', '4.9.3', RELEASE_ASSET):
        raise ValueError('Unexpected official SIRIUS 4.9.3 release')
    archive = artifact(inputs, RELEASE, release['archive'], RELEASE_ASSET)
    cases = frozen_cases(inputs)
    output_files = out / 'sirius_eval_calls'
    output_files.mkdir()
    rankings = {}
    with TemporaryDirectory(prefix='sirius-native-eval-') as directory:
        work = Path(directory)
        subprocess.run(['unzip', '-q', str(archive), '-d', str(work)], check=True, timeout=180)
        executable = work / release['executable']
        version = subprocess.run([str(executable), '--version'], capture_output=True, text=True, check=True,
                                 timeout=50, cwd=work)
        if '4.9.3' not in version.stdout + version.stderr:
            raise ValueError('Official SIRIUS executable reported a different version')
        for mid, case in cases.items():
            real_input, real = run_case(executable, work, output_files, mid, 'real', case)
            wrong_input, wrong = None, None
            if case['donor'] is not None:
                scans = [dict(target, ms2_mzs=source['ms2_mzs'], ms2_normalized_intensities=source['ms2_normalized_intensities'])
                         for target, source in zip(case['scans'], case['donor_scans'], strict=True)]
                wrong_input, wrong = run_case(executable, work, output_files, mid, 'wrong', dict(case, scans=scans))
                if any(real_input[key] != wrong_input[key] for key in real_input if key != 'ms_sha256'):
                    raise ValueError(f'The wrong-spectrum call changed non-fragment inputs for {mid}')
                wrong_input['donor_spectrum_ids'] = [row['spectrum_id'] for row in case['donor_scans']]
            calls = dict(real=real, wrong=wrong)
            arms, support = rank_arms(case['formulas'], calls)
            rankings[mid] = dict(adduct=case['adduct'], donor=case['donor'], donor_distance_da=case['donor_distance_da'],
                                 candidates=case['formulas'], ms_inputs=dict(real=real_input, wrong=wrong_input),
                                 calls=calls, arms=arms, support=support)
            print(mid, case['adduct'], support, flush=True)
    pin = write_json(out / PREDICTIONS, rankings)
    write_json(out / EVAL_SEAL, dict(status='sealed', cases=len(rankings), paired=sum(bool(r['donor']) for r in rankings.values()),
                                    candidate_slots=sum(len(r['candidates']) for r in rankings.values()),
                                    smoke_ref=SMOKE_REF, smoke_seal_sha256=smoke_pin, smoke_tree_rows=coverage,
                                    query_sha256=QUERY_PIN, rank_rows_sha256=RANK_ROWS_PIN, catalog_sha256=CATALOG_PIN,
                                    rankings_sha256=pin, no_truth=True))


def metrics(rows, arms):
    return {arm: dict(top1=sum(r[arm] == 1 for r in rows), top2=sum(0 < r[arm] <= 2 for r in rows),
                      mrr=sum(1 / r[arm] for r in rows if r[arm]) / len(rows) if rows else None) for arm in arms}


def describe(rows):
    paired = [r for r in rows if r['donor']]
    by_adduct = {ion: [r for r in rows if r['adduct'] == ion] for ion in sorted({r['adduct'] for r in rows})}

    def support(group):
        return dict(cases=len(group), candidate_slots=sum(row['candidate_count'] for row in group),
                    usable_tree_rows={arm: sum(row[f'{arm}_support'] for row in group) for arm in ('real', 'wrong', 'common')},
                    usable_cases={arm: sum(row[f'{arm}_support'] > 0 for row in group) for arm in ('real', 'wrong')},
                    common_support_at_least_two=sum(row['common_support'] >= 2 for row in group))

    return dict(cases=len(rows), covered_neutral_formulas=sum(bool(r['original']) for r in rows),
                coverage=support(rows), metrics=metrics(rows, ('original', 'real')),
                real_vs_original={f'top{k}': paired_interval(rows, 'real', 'original', k) for k in (1, 2)},
                matched=dict(cases=len(paired), coverage=support(paired), metrics=metrics(paired, ARMS),
                             real_vs_wrong_same_support={f'top{k}': paired_interval(paired, 'real_common', 'wrong_common', k)
                                                         for k in (1, 2)}),
                by_adduct={ion: dict(coverage=support(group), metrics=metrics(group, ('original', 'real')),
                                     matched_cases=sum(bool(r['donor']) for r in group),
                                     common_metrics=metrics([r for r in group if r['donor']], ('real_common', 'wrong_common')))
                           for ion, group in by_adduct.items()})


def grade(inputs, out, prediction_ref, prediction_pin):
    import pyarrow.parquet as pq
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use the competition RDKit version for independent formula labels')
    seal = json.loads(artifact(inputs, prediction_ref, EVAL_SEAL, prediction_pin).read_bytes())
    if (seal['status'], seal['cases'], seal['no_truth'], seal['smoke_ref'], seal['query_sha256'],
            seal['rank_rows_sha256'], seal['catalog_sha256']) != (
            'sealed', 57, True, SMOKE_REF, QUERY_PIN, RANK_ROWS_PIN, CATALOG_PIN):
        raise ValueError('Expected sealed anonymous SIRIUS predictions with the frozen roster')
    predictions = json.loads(artifact(inputs, prediction_ref, PREDICTIONS, seal['rankings_sha256']).read_bytes())
    result = json.loads(artifact(inputs, REACHABILITY, 'los_formula_reachability_result.json', REACHABILITY_PIN).read_bytes())
    if (result['status'], result['cases'], result['witnessed_stock_misses'], result['pins']['labels'], result['rows_sha256']) != (
            'scored', 57, 42, LABELS_PIN, REACHABILITY_ROWS_PIN):
        raise ValueError('The frozen LOTS witness roster differs')
    witness_path = artifact(inputs, REACHABILITY, 'los_formula_reachability_rows.csv', REACHABILITY_ROWS_PIN)
    with witness_path.open(newline='') as stream:
        roster = list(csv.DictReader(stream))
    witnesses = {row['molecule_id']: row for row in roster}
    table = pq.read_table(artifact(inputs, LABELS, 'labels.parquet', LABELS_PIN),
                          columns=['molecule_id', 'truth_smiles', 'generic_murcko']).to_pylist()
    labels = {row['molecule_id']: row for row in table}
    if (len(roster) != 57 or len(table) != 57 or len(labels) != 57 or labels.keys() != predictions.keys()
            or labels.keys() != witnesses.keys() or len({row['generic_murcko'] for row in table}) != 57
            or not all(isinstance(row['generic_murcko'], str) and row['generic_murcko'] for row in table)):
        raise ValueError('Labels and witnesses must cover the same 57 independently grouped scaffolds')
    graded = []
    for mid, record in sorted(predictions.items()):
        label, witness = labels[mid], witnesses[mid]
        donor = record['donor']
        if donor is not None and (donor not in labels or donor == mid or labels[donor]['generic_murcko'] == label['generic_murcko']
                                  or not 0 <= record['donor_distance_da'] <= 10.):
            raise ValueError(f'The frozen wrong-spectrum pair does not pass independent scaffold audit for {mid}')
        if ((donor is None) != (record['calls']['wrong'] is None) or record['adduct'] not in ADDUCTS
                or witness['lot_witness'] not in ('True', 'False') or witness['formula_status'] != 'verified'):
            raise ValueError(f'Unreconciled acquisition or LOTS witness record for {mid}')
        arms, support = rank_arms(record['candidates'], record['calls'])
        if arms != record['arms'] or support != record['support']:
            raise ValueError(f'Invalid reconstruction of the frozen candidate ranking for {mid}')
        mol = Chem.MolFromSmiles(label['truth_smiles'])
        truth = hill(CalcMolFormula(mol)) if mol is not None and not Chem.GetFormalCharge(mol) else None
        if truth is None:
            raise ValueError(f'Could not verify a neutral reference formula for {mid}')
        ranks = {arm: truth_position(arms[arm], truth) for arm in ARMS}
        union_access = any(0 < int(witness[arm]) <= 2 for arm in ('fiddle_top5', 'c34_mass_top5'))
        if any(bool(rank) != union_access for rank in ranks.values()):
            raise ValueError(f'The formula inventory differs from the independently graded baseline for {mid}')
        graded.append(dict(molecule_id=mid, scaffold=sha256(label['generic_murcko'].encode()).hexdigest(),
                           adduct=record['adduct'], donor=donor or '', candidate_count=len(record['candidates']),
                           lots_witnessed_stock_miss=witness['lot_witness'] == 'True' and int(witness['stock_rank']) == 0,
                           **{f'{arm}_support': n for arm, n in support.items()}, **ranks))
    witnessed = [row for row in graded if row['lots_witnessed_stock_miss']]
    if (sum(bool(row['original']) for row in graded), len(witnessed), sum(bool(row['original']) for row in witnessed),
            sum(bool(row['donor']) for row in graded), sum(row['candidate_count'] for row in graded)) != (
            55, 42, 40, seal['paired'], seal['candidate_slots']):
        raise ValueError('Prediction counts or independently graded formula coverage do not match the frozen design')
    with (out / EVAL_ROWS).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(graded[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(graded)
    write_json(out / EVAL_RESULT, dict(status='scored', cases=len(graded), prediction=prediction_ref,
                                      prediction_seal_sha256=prediction_pin, rows_sha256=digest(out / EVAL_ROWS),
                                      groups=dict(all=describe(graded), lots_witnessed_stock_misses=describe(witnessed)),
                                      scope='Fixed-shortlist formula ranking. LOTS formula access does not measure structure ranking.'))


def build(args):
    smoke = run_path(str(HERE / 'sirius_native_formula_smoke.py'))
    own_constants = ('SMOKE_REF', 'SMOKE_INPUTS', 'RELEASE', 'RELEASE_PIN', 'RELEASE_ASSET', 'CATALOG', 'CATALOG_PIN',
                     'LABELS', 'LABELS_PIN', 'REACHABILITY', 'REACHABILITY_PIN', 'REACHABILITY_ROWS_PIN',
                     'EVAL_SEAL', 'PREDICTIONS', 'EVAL_RESULT', 'EVAL_ROWS', 'ARMS')
    shared_constants = ('SEAL', 'RESULT', 'LEGACY_INPUT_PIN', 'QUERY', 'MANIFEST_PIN', 'QUERY_PIN', 'RANK', 'RANK_PIN',
                        'RANK_ROWS_PIN', 'ADDUCTS', 'NON_PROTON_CARRIERS')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    bootstrap = ''
    wheels = []
    helpers = [smoke[name] for name in ('digest', 'artifact', 'write_json')]
    if args.stage == 'predict':
        if not re.fullmatch(r'[a-f0-9]{64}', args.smoke_seal or '') or args.smoke_output is None:
            raise ValueError('Provide the three verified v2 smoke JSON files and exact seal SHA-256')
        verify_smoke(args.smoke_output / smoke['SEAL'], args.smoke_seal)
        helpers.extend(smoke[name] for name in ('composition', 'ion_composition', 'write_ms', 'tree_rows'))
        functions = (scored_formulas, verify_smoke, frozen_cases, run_case, rank_arms, predict)
        mounts = [SMOKE_REF, RELEASE, smoke['QUERY'], smoke['RANK'], CATALOG]
        slug, call = SLUG, f'predict(inputs,out,{args.smoke_seal!r})'
        own_constants = tuple(k for k in own_constants if k not in ('LABELS', 'LABELS_PIN', 'REACHABILITY', 'REACHABILITY_PIN',
                                                                   'REACHABILITY_ROWS_PIN', 'EVAL_RESULT', 'EVAL_ROWS'))
    else:
        if (not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', args.predict_ref or '')
                or not re.fullmatch(r'[a-f0-9]{64}', args.predict_seal or '')):
            raise ValueError('Provide the exact version and seal of the anonymous prediction')
        rank = run_path(str(HERE.parent / 'e180_holdout/complete_formula_fpnet_head.py'))
        helpers.extend((rank['truth_position'], rank['paired_interval'], run_path(str(HERE / 'catalog_prior.py'))['hill']))
        functions = (scored_formulas, rank_arms, metrics, describe, grade)
        mounts = [args.predict_ref, LABELS, REACHABILITY]
        slug, call = SLUG + '-score', f'grade(inputs,out,{args.predict_ref!r},{args.predict_seal!r})'
        bootstrap, wheels = common['METRIC_BOOTSTRAP'], [common['WHEEL']]
    constants = {key: globals()[key] for key in own_constants} | {key: smoke[key] for key in shared_constants}
    imports = Path(__file__).read_text().split('\n\nHERE =', 1)[0]
    assignments = '\n'.join(f'{key}=frozenset({sorted(value)!r})' if isinstance(value, set) else f'{key}={value!r}'
                            for key, value in constants.items())
    runtime = '\n\n'.join((imports, "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')", bootstrap,
                           assignments, *(getsource(fn) for fn in (*helpers, *functions)), call)) + '\n'
    compile(runtime, slug, 'exec')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run.py').write_text(runtime)
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    dataset_sources=wheels, competition_sources=[], kernel_sources=mounts)
    (args.out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), mounts=mounts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke-output', type=Path)
    parser.add_argument('--smoke-seal')
    parser.add_argument('--predict-ref')
    parser.add_argument('--predict-seal')
    args = parser.parse_args()
    print(json.dumps(build(args)))
