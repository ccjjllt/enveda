"""Compare the published H-only GLACIER policy on frozen MultiMS2 H/Na pairs."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys

import exp355_terminal_fresh as fresh
import exp355_terminal_physical as physical
import mb110_v80_first_formula_physics as forward
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = FRONTIER.parents[1] / 'data/references'
OWNER = 'qingyu1232'
SLUG = 'enveda-075-multims2-exp355-gl-proton'
SEAL = 'multims2_exp355_gl_proton_seal.json'
ORDERS = 'multims2_exp355_gl_proton_orders.json'
RESULT = 'multims2_exp355_gl_proton_grade.json'
ARMS = ('stock', 'pooled', 'proton', 'pooled_shift', 'proton_shift')
POLICY = ('On the same MultiMS2 terminal top-25 and archived positive H/Na acquisitions, keep ICEBERG pooled '
          'and compare the published paired-input GLACIER with the exact Kozykappa H-only policy. Keep original '
          'formula slots and all candidates, fixed reciprocal-rank baseline and 0.5/0.5 within-formula fusion. '
          'Compare each lane with the same signed 0.073 Da shift. Score only groups of at least three candidates '
          'where both models cover every candidate in every intervention. This panel has no proxy-only queries. '
          'The measured source and near-copy matches were masked in its already archived base pipeline; '
          'the structure identities are known to official training. Detached grade binds public author spectra.')


def pinned(name):
    return json.loads((REFS / f'075-{name}-2026-12-01.json').read_bytes())


def blind():
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Require the competition runtime for candidate formulae')
    RDLogger.DisableLog('rdApp.*')
    bridge_path = checked(mounted('acquisition_bridge_seal.json', PINS['bridge']['ref'].split('/')[1]),
                          PINS['bridge']['pin'])
    bridge = json.loads(bridge_path.read_bytes())
    relay_path = checked(mounted(RELAY_SEAL, PINS['relay']['ref'].split('/')[1]), PINS['relay']['pin'])
    relay = json.loads(relay_path.read_bytes())
    stock_sha = PINS['arms']['stock']['files']['submission.csv']
    stock = rankings(checked(relay_path.with_name('stock__submission.csv'), stock_sha).read_bytes())
    if ((bridge['status'], bridge['cases'], bridge['scans'], bridge['labels_exported'], bridge['scope']) !=
            ('BRIDGED', 32, 64, False, SCOPE) or relay != RELAY or len(stock) != 32):
        raise ValueError('The frozen label-free acquisition and ranking cohort differs')

    queries = pq.read_table(checked(bridge_path.with_name('test.parquet'),
                                    bridge['output_sha256']['test.parquet'])).to_pylist()
    spectra = defaultdict(list)
    for row in queries:
        if (row['ionization_mode'] != 'positive' or row['instrument_type'] != 'QTOF'
                or row['adduct'] not in ('[M+H]+', '[M+Na]+') or len(row['collision_energy_ev']) != 1):
            raise ValueError('Expected native positive QTOF H/Na scans with a measured single energy')
        spectra[row['molecule_id']].append(
            dict(mz=row['ms2_mzs'], it=row['ms2_normalized_intensities'], prec=row['precursor_mz'],
                 adduct=row['adduct'], mode=row['ionization_mode'], instrument=row['instrument_type'],
                 ce_ev=row['collision_energy_ev'], ce_orig=row['collision_energy_orig'],
                 ce_units=row['collision_energy_orig_units']))
    if spectra.keys() != stock.keys() or len(queries) != 64:
        raise ValueError('Paired acquisitions do not reproduce the sealed stock roster')

    requests, plans = [], {}
    for mid, slate in sorted(stock.items()):
        pair = spectra[mid]
        if (len(pair) != 2 or {r['adduct'] for r in pair} != {'[M+H]+', '[M+Na]+'}
                or pair[0]['ce_ev'] != pair[1]['ce_ev']):
            raise ValueError('Both native ions must share measured collision energy')
        formulas = [CalcMolFormula(mol) if (mol := Chem.MolFromSmiles(smi)) is not None else ''
                    for smi in slate]
        counts = Counter(formulas)
        groups = {f: {s for s, label in zip(slate, formulas, strict=True) if label == f}
                  for f, n in counts.items() if n >= 3 and f}
        candidates = [s for s, f in zip(slate, formulas, strict=True) if f in groups]
        plans[mid] = formulas, groups, candidates
        if not candidates:
            continue
        shifted = make_shift(mid, pair)
        versions = {'pooled': pair, 'proton': [r for r in pair if r['adduct'] == '[M+H]+'],
                    'pooled_shift': shifted, 'proton_shift': [r for r in shifted if r['adduct'] == '[M+H]+']}
        requests.extend(dict(mid=f'{mid}:{lane}', spectra=events, cands=candidates)
                        for lane, events in versions.items())

    packages = mounted_models(inputs)
    helpers = {model: original_helper(packages[model], model) for model in MODELS}
    wire = {r['mid']: json.dumps(r['spectra']).encode() for r in requests}
    with TemporaryDirectory(prefix='multims2-exp355-', dir=out) as dest:
        predictions, runtime = run_forward(requests, wire, packages, helpers, EXACT_RUNTIME, Path(dest))
    result, coverage = {}, Counter()
    for mid, (formulas, groups, candidates) in plans.items():
        slate = stock[mid]
        baseline = list(range(len(slate)))
        ice = {lane: predictions['ice'].get(f'{mid}:{lane}', {}) for lane in ('pooled', 'pooled_shift')}
        gl = {arm: predictions['gl'].get(f'{mid}:{arm}', {}) for arm in ARMS[1:]}
        finite = {s for s in candidates if all(finite_score(lane.get(s)) for lane in [*ice.values(), *gl.values()])}
        complete = [g for g in groups.values() if g <= finite]
        allowed = set().union(*complete)
        orders = {'stock': baseline}
        for arm in ARMS[1:]:
            ice_lane = 'pooled_shift' if arm.endswith('_shift') else 'pooled'
            lanes = [{s: lane[s] for s in allowed} for lane in (ice[ice_lane], gl[arm])]
            order = helpers['gl'].rerank_multi(slate, None, [1. / (i + 1) for i in baseline], formulas, lanes,
                                               [.5, .5], top_n=25, min_covered=2) if allowed else baseline
            if sorted(order) != baseline or any(formulas[i] != formulas[j] for i, j in enumerate(order)):
                raise ValueError('The GLACIER policy changed slots outside its original formula group')
            orders[arm] = order
            coverage[f'{arm}_changed'] += order != baseline
        result[mid] = orders
        coverage.update(planned_groups=len(groups), complete_groups=len(complete), full_cases=bool(complete),
                        planned_candidates=len(candidates), complete_candidates=len(allowed))
    report = dict(status='sealed', policy=POLICY, cases=len(stock), coverage=dict(coverage), stock_sha256=stock_sha,
                  pins=PINS, model_runs=runtime, weights=MODEL_PINS, labels_mounted=False,
                  competition_submission=False, orders_sha256=write_json(out / ORDERS, result),
                  runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(seal_sha256=write_json(out / SEAL, report), **report)), flush=True)


def grade(blind_pin):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Require the exact competition structure metric runtime')
    RDLogger.DisableLog('rdApp.*')
    seal_path = checked(mounted(SEAL, SLUG + '-blind'), blind_pin)
    seal = json.loads(seal_path.read_bytes())
    if (seal['status'], seal['policy'], seal['pins'], seal['labels_mounted'],
        seal['competition_submission']) != ('sealed', POLICY, PINS, False, False):
        raise ValueError('The blind result must bind the fixed protocol')
    orders = json.loads(checked(seal_path.with_name(ORDERS), seal['orders_sha256']).read_bytes())
    freeze = PINS['freeze']
    source = PINS['asset']
    freeze_path = checked(mounted(freeze['seal'], freeze['ref'].split('/')[1]), freeze['pin'])
    roster = json.loads(checked(freeze_path.with_name(freeze['roster']), freeze['roster_pin']).read_bytes())
    source_path = checked(mounted(SOURCE_SEAL, source['ref'].split('/')[1]), source['pin'])
    asset = json.loads(source_path.read_bytes())
    if roster['scope'] != SCOPE or asset['data_license'] != 'CC0-1.0':
        raise ValueError('Unexpected independently read author labels')
    labels, _, _ = bind_truth(checked(source_path.with_name(SOURCE_ROWS), asset['cid_sha256']), roster['pairs'])
    chosen = {}
    for alias, identity in sorted(labels.items()):
        chosen.setdefault(identity, alias)
    truth = {alias: identity for identity, alias in chosen.items()}
    relay = PINS['relay']
    relay_path = checked(mounted(RELAY_SEAL, relay['ref'].split('/')[1]), relay['pin'])
    stock = rankings(checked(relay_path.with_name('stock__submission.csv'), seal['stock_sha256']).read_bytes())
    if set(truth) != stock.keys() or stock.keys() != orders.keys() or len(stock) != 32:
        raise ValueError('The final score must cover the exact independent author roster')
    identify = identity_function()
    rows = []
    for mid, slate in sorted(stock.items()):
        base = list(range(len(slate)))
        frozen = orders[mid]
        if set(frozen) != set(ARMS) or frozen['stock'] != base or any(sorted(o) != base for o in frozen.values()):
            raise ValueError('Final readback invalidated the frozen permutation')
        rank = next((i for i, s in enumerate(slate, 1) if identify(s) == truth[mid]), 0)
        rows.append(dict(molecule_id=mid, scaffold=mid,
                         **{arm: order.index(rank - 1) + 1 if rank else 0 for arm, order in frozen.items()}))
    contrasts = (('stock', 'stock'), ('pooled', 'stock'), ('proton', 'stock'), ('proton', 'pooled'),
                 ('proton_shift', 'pooled_shift'), ('pooled', 'pooled_shift'), ('proton', 'proton_shift'))
    metrics = {f'{arm}_vs_{base}': summary(rows, arm, base) for arm, base in contrasts}
    for score in metrics.values():
        score['paired_identity_ci95'] = score.pop('paired_scaffold_ci95')
        for cutoff in score['cutoffs'].values():
            cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
    stock_evidence = metrics['stock_vs_stock']
    actual = [stock_evidence['mrr25'], *[stock_evidence['cutoffs'][k]['count'] for k in (1, 5, 25)]]
    if abs(actual[0] - BASELINE[0]) > 1e-12 or actual[1:] != BASELINE[1:]:
        raise ValueError('Detached labels did not independently reproduce the archived terminal grade')
    report = dict(status='scored', cases=len(stock), policy=POLICY, blind_sha256=blind_pin, coverage=seal['coverage'],
                  metrics=metrics, per_query_labels_exported=False, competition_submission=False,
                  runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / RESULT, report), **report)), flush=True)


def build(role, out, blind_pin=None):
    sys.path.insert(0, str(FRONTIER / 'library_support'))
    import multims2_adduct_c34_grade as labels
    import multims2_v80_terminal_grade as precedent
    import riken_fp_uniq as custody

    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    relay = pinned('multims2-v80-terminal-prediction-relay-three-arm')
    prior = pinned('multims2-v80-terminal-grade-three-arm')
    if (relay['status'], prior['status'], prior['result']['cases']) != ('VERIFIED_PREDICTION_RELAY', 'VERIFIED_SCORE', 32):
        raise ValueError('Require completed exact source-held terminal rankings and independent grade')
    pins = prior['result']['pinned_inputs']
    if pins['relay'] != dict(ref=relay['ref'], pin=relay['aggregate_sha256']):
        raise ValueError('The source-held grade did not bind the frozen prediction relay')
    stock = prior['result']['metrics']['submission.csv']['stock']
    runtime = pinned('riken80-exp355-terminal-fresh')['blind']['result']['model_runs']
    const = dict(SLUG=SLUG, POLICY=POLICY, SEAL=SEAL, ORDERS=ORDERS, RESULT=RESULT, ARMS=ARMS, PINS=pins,
                 RELAY=relay['result'], RELAY_SEAL=precedent.RELAY_SEAL, SCOPE=labels.prediction.MULTIMS2_SCOPE)
    header = ('import csv,glob,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import isfinite\n'
              'from pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    code = [header, common['METRIC_BOOTSTRAP'], *map(getsource, (custody.digest, custody.checked, custody.mounted)),
            getsource(physical.write_json), functions(HERE / 'npx_head_protection.py', ('rankings',))]
    datasets = [common['WHEEL'] + '/1']
    if role == 'blind':
        const.update(MODELS=('ice', 'gl'), MODEL_PINS=physical.MODEL_PINS, EXACT_RUNTIME=runtime)
        code.extend((forward.installer(), getsource(fresh.make_shift),
                     functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
                     functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                     functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
                     functions(HERE / 'v80_depth_apply.py', ('finite_score',)), getsource(forward.run_forward), getsource(blind)))
        mounts = [pins[k]['ref'] for k in ('bridge', 'relay')]
        datasets.append(forward.ASSET)
        extra, image, outputs, body = {'machine_shape': 'NvidiaTeslaT4'}, forward.GPU_IMAGE, [SEAL, ORDERS], 'blind()'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Independent grade requires the exact verified blind seal')
        const.update(BASELINE=[stock['mrr25'], *[stock['cutoffs'][str(k)]['count'] for k in (1, 5, 25)]],
                     SOURCE_SEAL=labels.census.SOURCE_SEAL, SOURCE_ROWS=labels.census.SOURCE_ROWS)
        code.extend(('import numpy as np\nfrom functools import lru_cache',
                     functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                     functions(FRONTIER / 'e180_holdout/curate.py', ('normalize',)),
                     functions(HERE / 'npx_head_protection.py', ('summary',)),
                     *map(getsource, (labels.measured_energy, labels.peak_key, labels.bind_truth, grade))))
        mounts = [f'{OWNER}/{SLUG}-blind/1', *[pins[name]['ref'] for name in ('relay', 'asset', 'freeze')]]
        extra, image, outputs, body = {}, common['IMAGE'], [RESULT], f'grade({blind_pin!r})'
    program = '\n\n'.join((*code, '\n'.join(f'{key}={value!r}' for key, value in const.items()), body)) + '\n'
    slug = f'{SLUG}-{role}'
    compile(program, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=bool(extra), enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=image, **extra)
    return write_package(out, metadata, program.encode(), dict(stage=role, device='NvidiaTeslaT4' if extra else 'CPU',
                         outputs=outputs, labels_mounted=role == 'grade', blind_pin=blind_pin))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('blind', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
