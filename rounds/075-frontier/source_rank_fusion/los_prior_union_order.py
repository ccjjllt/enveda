"""Evaluate the frozen formula-only prior inside the original FIDDLE/C34 union."""

import argparse
import json
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from runpy import run_path

from los_formula_reachability import neutral_formula
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-los-prior-fixed-union'
SEAL = 'los_prior_union_seal.json'
PREDICTIONS = 'los_prior_union_predictions.json'
RESULT = 'los_prior_union_result.json'
ROWS = 'los_prior_union_rows.csv'
BUDGETS = ('fixed2', 'published_top2_width', 'fixed5')
POLICY = ('Freeze the distinct interleaved measured FIDDLE and C34 top-five formula union. Preserve every member and '
          'compare the published interleaving with the formula-only fitted order restricted to that union. Both arms use '
          'the same per-query budget: 2, the distinct top-two union width, or 5, capped at the union size. '
          'The primary budget is the original top-two union width. The spectrum-dependent head is unused.')


def read_head(config):
    path = mounted(config['head'].split('/')[1], 'complete_formula_seal.json')
    seal = checked(path, config['head_pin'])
    order = checked(path.with_name('complete_formula_predictions.json'), seal['rankings_sha256'])
    if (seal['status'] != 'sealed' or seal['inputs']['proposal_pin'] != config['proposal_pin']
            or seal['cases'] != 57 or len(order) != 57 or seal['candidates'] != 5580):
        raise ValueError('The complete formula-only head does not bind the original E18057 probes')
    return order


def predict(out, config):
    from itertools import zip_longest

    rows = {}
    for mid, row in read_head(config).items():
        a, b, full = (row['arms'][arm] for arm in ('fiddle', 'c34', 'formula'))
        base = list(dict.fromkeys(f for pair in zip_longest(a, b) for f in pair if f is not None))
        union = set(base)
        prior = [f for f in full if f in union]
        if (not base or len(a) > 5 or len(set(a)) != len(a) or len(b) > 5 or len(set(b)) != len(b)
                or len(full) != row['candidates'] or len(full) != len(set(full))
                or len(prior) != len(base) or set(prior) != union):
            raise ValueError(f'Formula order must preserve the frozen union for {mid}')
        width = len(set(a[:2] + b[:2]))
        if set(base[:width]) != set(a[:2] + b[:2]):
            raise ValueError(f'Interleaving did not reproduce the published top-two preference for {mid}')
        rows[mid] = dict(base=base, prior=prior,
                         budgets=dict(zip(BUDGETS, (min(2, len(base)), width, min(5, len(base))), strict=True)))
    pin = emit(out / PREDICTIONS, rows)
    emit(out / SEAL, dict(status='sealed', inputs=config, cases=len(rows), predictions_sha256=pin, policy=POLICY))


def coverage(rows, budget):
    from collections import defaultdict

    import numpy as np

    components = defaultdict(list)
    gains = losses = 0
    for row in rows:
        k = row[budget]
        a, b = (0 < row[arm] <= k for arm in ('base_rank', 'prior_rank'))
        components[row['scaffold']].append(int(b) - int(a))
        gains += b and not a
        losses += a and not b
    sums = np.array([sum(rs) for rs in components.values()])
    sizes = np.array([len(rs) for rs in components.values()])
    sample = np.random.default_rng(1128).integers(len(sums), size=(5000, len(sums)))
    return dict(baseline=sum(0 < r['base_rank'] <= r[budget] for r in rows),
                prior=sum(0 < r['prior_rank'] <= r[budget] for r in rows), gains=gains, losses=losses,
                net=gains-losses, slots=sum(r[budget] for r in rows),
                delta_ci95=np.quantile(sums[sample].sum(1) / sizes[sample].sum(1), [.025, .975]).tolist())


def grade(out, config):
    import csv

    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(config['prior'].split('/')[1], SEAL)
    seal = checked(path, config['prior_pin'])
    options = checked(path.with_name(PREDICTIONS), seal['predictions_sha256'])
    reach_path = mounted(config['reach'].split('/')[1], 'los_formula_reachability_result.json')
    reach = checked(reach_path, config['reach_pin'])
    witness_file = reach_path.with_name('los_formula_reachability_rows.csv')
    label_path = mounted(config['label'].split('/')[1], 'labels.parquet')
    label_file = pq.read_table(label_path, columns=['molecule_id', 'truth_smiles', 'generic_murcko']).to_pylist()
    with witness_file.open(newline='') as stream:
        witness = {r['molecule_id']: r for r in csv.DictReader(stream)}
    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or seal['cases'] != 57
            or reach['status'] != 'scored' or reach['witnessed_stock_misses'] != 42
            or reach['pins']['proposal_seal'] != seal['inputs']['proposal_pin']
            or reach['pins']['labels'] != config['label_pin'] or digest(label_path) != config['label_pin']
            or digest(witness_file) != reach['rows_sha256'] or len(label_file) != 57
            or {r['molecule_id'] for r in label_file} != options.keys() or options.keys() != witness.keys()):
        raise ValueError('Independent label and full-corpus witness sources differ')
    rows = []
    for label in label_file:
        mid = label['molecule_id']
        case, evidence = options[mid], witness[mid]
        truth = neutral_formula(label['truth_smiles'])
        if (truth is None or evidence['formula_status'] != 'verified'
                or evidence['lot_witness'] not in ('True', 'False')):
            raise ValueError('The exact formula and raw LOTS witness must be verified independently')
        ranks = {arm+'_rank': case[arm].index(truth)+1 if truth in case[arm] else 0 for arm in ('base', 'prior')}
        row = dict(molecule_id=mid, scaffold=sha256(label['generic_murcko'].encode()).hexdigest(),
                   lot_witness=evidence['lot_witness']=='True', stock_rank=int(evidence['stock_rank']),
                   union_size=len(case['base']), **ranks, **case['budgets'])
        in_top5 = any(int(evidence[key]) > 0 for key in ('fiddle_top5', 'c34_mass_top5'))
        in_top2 = any(0 < int(evidence[key]) <= 2 for key in ('fiddle_top5', 'c34_mass_top5'))
        if bool(ranks['base_rank']) != in_top5 or (0 < ranks['base_rank'] <= row['published_top2_width']) != in_top2:
            raise ValueError('Published membership or two-per-route preference did not reproduce')
        rows.append(row)
    misses = [r for r in rows if r['lot_witness'] and not r['stock_rank']]
    if (len(misses) != 42 or sum(bool(r['base_rank']) for r in misses) != 41
            or sum(0 < r['base_rank'] <= r['published_top2_width'] for r in misses) != 40):
        raise ValueError('Expected 40/41 true formulas among the frozen 42 known missing structures')
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparisons = {group: {k: coverage(part, k) for k in BUDGETS}
                   for group, part in (('all', rows), ('lots_witnessed_stock_misses', misses))}
    emit(out / RESULT, dict(status='scored', inputs=config, prior_seal_sha256=config['prior_pin'], cases=len(rows),
                            witnessed_stock_misses=len(misses), witnessed_union_ceiling=41,
                            comparisons=comparisons, rows_sha256=digest(table), policy=POLICY,
                            scope='Formula allocation diagnostic. The physical candidate budget and structure rankings are not observed.'))


def build(stage, out, prior=None, pin=None):
    def reference(name):
        return json.loads((REFS / f'075-{name}-2026-11-28.json').read_bytes())

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    helpers = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ['checked', 'mounted', 'digest', 'emit', 'hill'])
    if stage == 'predict':
        head = reference('e18057-complete-formula-head')
        proposals = reference('e180-los-blind-formula-prefix')
        config = dict(head=head['prediction'], head_pin=head['prediction_seal_sha256'],
                      proposal_pin=proposals['proposal_seal_sha256'])
        if head['status'] != 'SCORED' or head['prediction_status'] != 'COMPLETE':
            raise ValueError('No completed prediction to compare')
        mounts, methods, bootstrap = [config['head']], [read_head, predict], ''
    else:
        if not prior or not pin:
            raise ValueError('Grade needs the exact sealed prediction')
        old, reach = map(reference, ('0511-e18057-confirmation', 'e180-los-formula-reachability'))
        config = dict(prior=prior, prior_pin=pin, reach=reach['benchmark'], reach_pin=reach['result_sha256'],
                      label=old['selection'], label_pin=old['labels_sha256'])
        mounts = [prior, config['reach'], config['label']]
        methods, bootstrap = [neutral_formula, coverage, grade], common['METRIC_BOOTSTRAP']
    constants = '\n'.join(f'{k}={globals()[k]!r}' for k in ('SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'BUDGETS', 'POLICY'))
    runtime = '\n\n'.join(('import json,re,subprocess,sys\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path'
                            '\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")', bootstrap, constants,
                            helpers, *(getsource(m) for m in methods), f'{stage}(out,{config!r})'))
    slug = SLUG + ('-score' if stage == 'grade' else '')
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(runtime)
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    kernel_sources=mounts, competition_sources=[],
                    dataset_sources=[common['WHEEL']] if stage == 'grade' else [])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(sha256(runtime.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prior')
    parser.add_argument('--pin')
    build(**vars(parser.parse_args()))
