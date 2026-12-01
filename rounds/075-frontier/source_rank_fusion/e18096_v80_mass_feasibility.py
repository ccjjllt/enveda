"""Transfer the frozen MB110 feasibility ranker to independently measured E18096."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import e180121_v80_public_truth_proof as truth_proof
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_c41_route_precedence as route
import v80_mass_feasibility_transfer as base
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-e18096-v80-mass-feasibility'
HELD_SEAL = 'e18096_v80_mass_feasibility_seal.json'
HELD_ORDERS = 'e18096_v80_mass_feasibility_orders.json'
HELD_SCORE = 'e18096_v80_mass_feasibility_score.json'
TRANSFER_POLICY = (
    'Apply the original MB110 fit and first-five swap unchanged after reproducing the verified NP60 blind bytes. '
    'Use the independent original v80 terminal lists and all 241 archived E18096 measured protonated '
    'timsTOF acquisitions at 20, 40 or 60 eV. The detached primary score excludes any exact MB110 '
    'calibration identity or nonempty generic scaffold. Contrast stock, mass/rank, coverage, detailed '
    'feasibility and the original deterministic shifted spectra. No threshold tuning, candidate insertion, '
    'new model requests or competition submission.'
)


def predict(calibration, cfg, original_fit):
    from tempfile import TemporaryDirectory

    if any(inputs.rglob('e180_not_in_train.parquet')) or any(inputs.rglob('e18096_v80_native_stage_ranks.csv')):
        raise ValueError('The prediction runtime cannot see E18096 scoring inputs')
    per_query = read_bridge_metadata(inputs, cfg)
    archive_path = file_for(inputs, cfg['archive'], 'pc_guard_blind_seal.json')
    seal = read_json(archive_path, cfg['seal'])
    gpu = read_json(archive_path.with_name('pc_guard_gpu_archive.json'), cfg['gpu'])
    expected = ('sealed', cfg['cases'], cfg['scans'], cfg['query'])
    if (any((row['status'], row['cases'], row['scans'], row['query_sha256']) != expected for row in (seal, gpu))
            or (seal['stock_last'], seal['new_model_requests'], seal['bridge_sha256'], seal['gpu_archive_sha256'],
                gpu['source_sha256'], gpu['hashes']['koushik_stock.csv'])
            != (True, 0, cfg['bridge_pin'], cfg['gpu'], cfg['source'], cfg['stock_pin'])):
        raise ValueError('The frozen E18096 terminal archive changed')
    stock = rankings(payload(archive_path.with_name('koushik_stock.csv'), cfg['stock_pin']))
    if stock.keys() != per_query.keys() or len(stock) != cfg['cases'] or any(not slate for slate in stock.values()):
        raise ValueError('The measured acquisition and terminal rosters differ')
    bridge = file_for(inputs, cfg['bridge'], 'test.parquet')
    acquired = scan_rows(BytesIO(payload(bridge, cfg['query'])), stock, cfg['scans'])
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        models, groups = fit_and_predict(calibration, output_directory=directory)
        original = json.loads(payload(directory / SEAL, original_fit['pin']))
        payload(directory / ORDERS, original_fit['orders_pin'])
    if ((original['fit_cases'], original['fit_adducts'], original['orders_sha256'], len(models), len(groups))
            != (38, {'[M+H]+': 38}, original_fit['orders_pin'], 3, 110)):
        raise ValueError('The original MB110 fit and held NP60 prediction must reproduce')
    orders = project_orders(acquired, stock, models)
    order_pin = dump(out / HELD_ORDERS, dict(rows=orders, fit_groups=groups))
    report = dict(status='sealed', cases=cfg['cases'], scans=cfg['scans'], fit_cases=38,
                  fit_np60_seal_sha256=original_fit['pin'], fit_np60_orders_sha256=original_fit['orders_pin'],
                  no_held_labels=True, new_model_requests=0, competition_submission=False, policy=TRANSFER_POLICY,
                  query_sha256=cfg['query'], stock_sha256=cfg['stock_pin'], orders_sha256=order_pin,
                  eligible=sum(row['eligible'] for row in orders.values()),
                  actions={arm: sum(bool(row['swaps'][arm]) for row in orders.values()) for arm in ARMS})
    print(json.dumps(dict(seal_sha256=dump(out / HELD_SEAL, report), cases=report['cases'])), flush=True)


def grade(cfg, prediction_pin, original_fit, score_pins):
    path = file_for(inputs, PREDICTION_REF, HELD_SEAL)
    seal = read_json(path, prediction_pin)
    if (seal['status'], seal['policy'], seal['cases'], seal['scans'], seal['fit_cases'], seal['fit_np60_seal_sha256'],
        seal['query_sha256'], seal['stock_sha256'], seal['no_held_labels'], seal['competition_submission']) != (
            'sealed', TRANSFER_POLICY, CASES, SCANS, 38, original_fit['pin'], cfg['query'], cfg['stock_pin'], True, False):
        raise ValueError('The exact prediction lineage changed')
    data = read_json(path.with_name(HELD_ORDERS), seal['orders_sha256'])
    snapshots = data['rows']
    key_fit, scaffold_fit = (set(column) - {''} for column in zip(*data['fit_groups'], strict=True))
    grade_ref, grade_name, grade_pin, ranks_name, ranks_pin, terminal = cfg['grade']
    historical = file_for(inputs, grade_ref, grade_name)
    previous = read_json(historical, grade_pin)
    if ((previous['status'], previous['cases'], previous['scans'], previous['rows_sha256'], previous['archive']['ref'],
         previous['archive']['stage_files']['koushik_stock.csv']) != (
            'scored', CASES, SCANS, ranks_pin, cfg['archive'], cfg['stock_pin'])):
        raise ValueError('The previous detached v80 terminal score changed')
    reader = csv.DictReader(StringIO(payload(historical.with_name(ranks_name), ranks_pin).decode()))
    expected = {row['molecule_id']: int(row[terminal]) for row in reader}
    compact_ref, compact_pin, expected_truth = score_pins
    gold, binding, actual_truth = read_public_assignment(inputs, cfg['bridge'], cfg['bridge_pin'], compact_ref, compact_pin)
    if (actual_truth != expected_truth or binding != dict(exact_compact_scan_bindings=SCANS,
            distinct_peak_signatures=SCANS, ambiguous_scan_signatures=0)
            or gold.keys() != snapshots.keys() or gold.keys() != expected.keys() or len(gold) != CASES):
        raise ValueError('The independent measured truths or terminal roster changed')

    identify, rows = identity_function(), []
    for mid, label in gold.items():
        stock, slots = (snapshots[mid][key] for key in ('stock', 'swaps'))
        target = label['identity']
        key, scaffold = label['calibration_group']
        if set(slots) != set(ARMS) or slots['stock'] or not 1 <= len(stock) <= 25:
            raise ValueError('The frozen ranker arms or stock width changed')
        ranks = {}
        for arm, slot in slots.items():
            if type(slot) is not int or slot and (not snapshots[mid]['eligible'] or not 2 <= slot <= min(5, len(stock))):
                raise ValueError('An arm broke the original first-five swap rule')
            slate = stock.copy()
            if slot:
                slate[0], slate[slot - 1] = slate[slot - 1], slate[0]
            ranks[arm] = next((rank for rank, literal in enumerate(slate, 1) if identify(literal) == target), 0)
        if ranks['stock'] != expected[mid]:
            raise ValueError('The original v80 terminal rank did not reproduce')
        rows.append(dict(ranks, molecule_id=mid, scaffold=label['scaffold'] or mid,
                         eligible=snapshots[mid]['eligible'], slots=slots,
                         disjoint=key not in key_fit and scaffold not in scaffold_fit))

    primary = [row for row in rows if row['disjoint']]
    strata = {'primary_mb110_disjoint': primary, 'all_descriptive': rows,
              'eligible_primary': [row for row in primary if row['eligible']]}
    results = {}
    for name, items in strata.items():
        scores = {}
        if items:
            comparisons = [(arm, 'stock') for arm in ARMS[1:]]
            comparisons.extend((('feasibility', 'coverage'), ('feasibility', 'shifted_feasibility')))
            for arm, ref in comparisons:
                stats = summary(items, arm, ref)
                for counts in stats['cutoffs'].values():
                    counts.update(gained=len(counts['gained']), lost=len(counts['lost']))
                scores[f'{arm}_vs_{ref}'] = stats
        results[name] = dict(cases=len(items), actions={arm: sum(bool(row['slots'][arm]) for row in items) for arm in ARMS},
                             scores=scores)
    report = dict(status='scored', cases=len(rows), scans=SCANS, fit_cases=38, stock_rank_parity=len(rows),
                  fit_np60_seal_sha256=original_fit['pin'], prediction_seal_sha256=prediction_pin,
                  truth_sha256=actual_truth, metrics=results, held_labels_exported=False,
                  no_individual_rows=True, competition_submission=False, new_model_requests=0,
                  excluded_calibration_overlap=len(rows) - len(primary), policy=TRANSFER_POLICY)
    print(json.dumps(dict(result_sha256=dump(out / HELD_SCORE, report), cases=report['cases'])), flush=True)


def truth_with_calibration_group(smiles, identify):
    label = original_truth_row(smiles, identify)
    label['calibration_group'] = grouping_digest(smiles, label['identity'])
    return label


def build(stage, out, blind_pin=None):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    cfg = split.frozen_inputs(OWNER)['e18096']
    cfg['energies'] = route.e96.ENERGIES
    prior = json.loads((REFS / '075-v80-mass-feasibility-fit-2026-11-30.json').read_bytes())
    if (prior['status'], prior['kaggle_status'], prior['result']['fit_cases'], prior['result']['fit_adducts']) != (
            'VERIFIED_FIT', 'COMPLETE', 38, {'[M+H]+': 38}):
        raise ValueError('Expected precisely the verified 38-query MB110 fit')
    original_fit = dict(pin=prior['aggregate_sha256'], orders_pin=prior['result']['orders_sha256'])
    constants = dict(CONFIG=cfg, ORIGINAL_FIT=original_fit, TRANSFER_POLICY=TRANSFER_POLICY, HELD_SEAL=HELD_SEAL,
                     HELD_ORDERS=HELD_ORDERS, HELD_SCORE=HELD_SCORE, PREDICTION_REF=f'{OWNER}/{SLUG}/1')
    helpers = (functions(HERE / 'sim_pair_real_blind.py', ('file_for',)), getsource(route.recovery.read_json))
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        with TemporaryDirectory() as folder:
            directory = Path(folder) / 'original'
            original = base.build('fit', directory)
            source = (directory / 'run.py').read_text()
        prelude, invocation = source.rsplit('\nfit_and_predict(', 1)
        config, = (ast.literal_eval(arg) for arg in ast.parse('fit_and_predict(' + invocation).body[0].value.args)
        if config != prior['result']['config'] or original['mounts'] != prior['kernel_sources']:
            raise ValueError('The generated calibration inputs differ from the verified fit receipt')
        parts = (prelude, 'from hashlib import file_digest', *helpers,
                 getsource(route.read_bridge_metadata), getsource(predict), f'predict({config!r}, CONFIG, ORIGINAL_FIT)')
        kernels = [*original['mounts'], cfg['archive'], cfg['bridge']]
        slug, output = SLUG, HELD_SEAL
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Independent scoring requires the exact verified prediction seal')
        reference = json.loads((REFS / '075-e18096-v80-c41-recovery-score-2026-11-30.json').read_bytes())
        if (reference['status'] not in ('VERIFIED', 'VERIFIED_SCORE') or reference['kaggle_status'] != 'COMPLETE'
                or reference['result']['stock_sha256'] != cfg['stock_pin']):
            raise ValueError('Independent public truth commitment does not bind the same slate')
        compact = split.panel.COMPACT
        pins = (compact, split.panel.PINS['compact'], reference['result']['truth_sha256'])
        constants.update(CASES=cfg['cases'], SCANS=cfg['scans'], ENERGIES=cfg['energies'], ARMS=base.ARMS,
                         COMPACT_NAME=truth_proof.COMPACT_NAME)
        prelude = ('import base64,csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
                   'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
                   'from pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
        parts = (prelude, common['METRIC_BOOTSTRAP'], 'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                 'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
                 *helpers, functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                 functions(HERE / 'npx_head_protection.py', ('payload', 'dump', 'summary')),
                 functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                 functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'describe')),
                 getsource(base.grouping_digest), getsource(truth_proof.truth_row), getsource(truth_with_calibration_group),
                 'original_truth_row = truth_row\ntruth_row = truth_with_calibration_group',
                 *map(getsource, (truth_proof.peak_signature, route.e96_public_acquisitions, route.e96_truth_digest)),
                 'read_acquisitions = e96_public_acquisitions',
                 getsource(truth_proof.read_public_assignment).replace('roster_digest(by_alias, truth)', 'e96_truth_digest(truth)'),
                 getsource(grade), f'grade(CONFIG, {blind_pin!r}, ORIGINAL_FIT, {pins!r})')
        kernels = [constants['PREDICTION_REF'], cfg['bridge'], cfg['grade'][0]]
        datasets.append(compact)
        slug, output = SLUG + '-score', HELD_SCORE
    source = '\n\n'.join((*parts[:-1], '\n'.join(f'{k}={v!r}' for k, v in constants.items()), parts[-1])) + '\n'
    compile(source, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=kernels, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, source.encode(), dict(observer_output=output,
                         held_labels_mounted=stage == 'grade', timeout_seconds=1800))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
