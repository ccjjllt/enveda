"""Test JESTR on the fixed MassBank graph shortlists with detached scoring."""

import argparse
import base64
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import e180121_jestr_tail as jestr
import mb110_fragment_inverse_retrieval as graph
import mb110_maxsim_deep_grade as independent
import mb110_maxsim_deep_recall as pool
import mb110_mist_aug_preflight as plan
import mb110_mist_deep_reservoir as reservoir
import mb110_v80_deep_c34_score as stock
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-mb110-jestr-shortlist'
SEAL = 'mb110_jestr_shortlist_seal.json'
ORDER = 'mb110_jestr_shortlist_orders.json'
RESULT = 'mb110_jestr_shortlist_grade.json'
LISTS = ('coarse', 'real', 'shift')
VIEWS = ('base', 'measured', 'precursor', 'shifted', 'residual')
ARMS = tuple(f'{lane}_{view}' for lane in LISTS for view in VIEWS)
SLOTS = (2, 6)
TOP = 25
POLICY = (
    'Keep the exact three equal-width graph /2 shortlists. Encode each union candidate once and score it '
    'on the frozen measured and precursor-only scans and the signed 1.1 Da nonprecursor shift. '
    'Use the same official JESTR training checkpoints and author 999 intensity scale. Rerank each unchanged '
    'shortlist by equal reciprocal-rank fusion, offset 60, using each score or measured minus precursor. '
    'Use original shortlist order for ties. Protect original library-guarded rows and require a non-stock '
    'outsider in every arm for any one-entry rank-2 or rank-6 comparison. Grade separately; no labels in blind.'
)


def read_shortlists():
    rules, counts = frozen_plan()
    path = file_for(inputs, GRAPH_REF, GRAPH_SEAL)
    seal = json.loads(checked(path, GRAPH_PIN))
    if ((seal['status'], seal['no_labels'], seal['competition_submission'], seal['cases'],
         seal['strict_wrong_cases'], seal['plan_sha256'], seal['order_sha256'], seal['pool_sha256'])
            != ('sealed', True, False, len(rules), 0, PLAN_PIN, GRAPH_ORDER_PIN, PINS['pool_sha256'])):
        raise ValueError('Expected the exact label-free graph shortlist archive')
    archived = json.loads(checked(path.with_name(GRAPH_ORDER), GRAPH_ORDER_PIN))
    if archived.keys() != rules.keys() or sum(row['candidate_count'] for row in archived.values()) != counts['deep_candidate_positions']:
        raise ValueError('Graph shortlists do not cover the frozen cohort and reservoir')
    for mid, row in archived.items():
        width = min(TOP, row['candidate_count'])
        if row['candidate_count'] != sum(rules[mid]['deep_counts'].values()) or any(
                len(row['shortlist'][lane]) != width or len(set(row['shortlist'][lane])) != width
                for lane in LISTS):
            raise ValueError('A fixed graph shortlist changed width')
    return rules, archived


def shortlist_candidates(archived):
    seal, tables = read_reservoir(inputs, PINS['pool_ref'], PINS['pool_sha256'])
    if seal['output']['sha256'] != PINS['pool_rows_sha256']:
        raise ValueError('Normalized C34 pool changed')
    counts = {mid: entry['normalized'] for mid, entry in seal['counts'].items()}
    cases = {mid: {} for mid in archived}
    for mid, table in cases_from_row_groups(tables, counts, ('molecule_id', 'rank', 'smiles', 'identity')):
        if mid in archived:
            union = {rank for lane in LISTS for rank in archived[mid]['shortlist'][lane]}
            cases[mid] = {rank: (literal, signature) for rank, literal, signature in zip(
                table['rank'], table['smiles'], table['identity'], strict=True) if rank in union}
            if set(cases[mid]) != union:
                raise ValueError('A shortlist references a candidate outside the exact reservoir')
    if any(not cases[mid] and archived[mid]['candidate_count'] for mid in archived):
        raise ValueError('A nonempty graph shortlist did not bind to the reservoir')
    return cases


def spectral_views(scan, sign):
    masses, intensities = scan_peaks(scan)
    precursor = float(scan['precursor_mz'])
    measured = spectrum_vector(masses, intensities)
    fragment = np.abs(masses - precursor) > precursor * 1e-5
    if not np.isfinite(precursor) or not np.isclose(abs(sign), .1):
        raise ValueError('Expected the frozen graph shift sign and measured precursor')
    shifted = spectrum_vector(masses + fragment * np.copysign(1.1, sign), intensities)
    return dict(measured=measured, precursor=spectrum_vector([precursor], [1.]), shifted=shifted)


def fuse(order, scores):
    rank_weight = 1. / (60. + np.arange(1, len(order) + 1))
    values = np.array([scores[rank] for rank in order])
    model_weight = np.empty_like(rank_weight)
    model_weight[np.argsort(-values, kind='stable')] = rank_weight
    return [order[i] for i in np.argsort(-(rank_weight + model_weight), kind='stable')]


def dump(path, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def blind():
    import torch
    from rdkit import RDLogger, rdBase

    globals()['torch'] = torch
    globals()['F'] = torch.nn.functional
    require_blind(inputs)
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use the original identity runtime')
    torch.set_num_threads(2)
    rules, archived = read_shortlists()
    cases = shortlist_candidates(archived)
    path = file_for(inputs, QUERY_REF, 'test.parquet')
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    scans = pq.read_table(BytesIO(checked(path, QUERY_PIN)), columns=columns).to_pylist()
    by_scan = {row['spectrum_id']: row for row in scans}
    if len(scans) != SCANS or len(by_scan) != SCANS:
        raise ValueError('Anonymous acquisition roster changed')
    weights, digests = load_weights()
    if digests != JESTR_SHA:
        raise ValueError('Official network differs from the independently verified model')
    cache, predictions, counters = {}, {}, Counter()
    with torch.inference_mode():
        for mid, candidates in sorted(cases.items()):
            rule, fixed = rules[mid], archived[mid]['shortlist']
            scan = by_scan[rule['spectrum_id']]
            if (scan['molecule_id'], scan['adduct']) != (mid, '[M+H]+'):
                raise ValueError('Frozen spectral and candidate units disagree')
            spectra = spectral_views(scan, float(rule['fixed_shift']))
            counters['shifted_bins_changed'] += not np.array_equal(spectra['measured'], spectra['shifted'])
            scores = {}
            for literal, _ in candidates.values():
                if literal not in cache:
                    cache[literal] = encode_molecule(literal, weights['mol_enc'])
            encoded = [cache[literal] for literal, _ in candidates.values()]
            if encoded and all(x is not None and torch.isfinite(x).all() for x in encoded):
                embeddings = torch.stack(encoded)
                scores = {name: jestr_scores(embeddings, [vector], weights) for name, vector in spectra.items()}
                if not all(np.isfinite(value).all() for value in scores.values()):
                    raise ValueError('Nonfinite JESTR score on sealed structures')
                scores['residual'] = scores['measured'] - scores['precursor']
                scores = {name: dict(zip(candidates, values, strict=True)) for name, values in scores.items()}
                counters['scored_cases'] += 1
                counters['scored_positions'] += len(encoded)
            elif encoded:
                counters['encoding_abstentions'] += 1
            counters['union_positions'] += len(encoded)
            predictions[mid] = {f'{lane}_{view}': fuse(fixed[lane], scores[view]) if view in scores else fixed[lane]
                                for lane in LISTS for view in VIEWS}
    digest = dump(out / ORDER, predictions)
    result = dict(status='sealed', policy=POLICY, graph_sha256=GRAPH_PIN, order_sha256=digest, cases=len(cases),
                  counts=dict(counters), weights_sha256=digests, labels_mounted=False, competition_submission=False,
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    dump(out / SEAL, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def rank_in(order, candidate_ids, truth):
    return next((i for i, rank in enumerate(order, 1) if candidate_ids[rank] == truth), 0)


def summarize(rows):
    def metrics(arm):
        ranks = [row[arm] for row in rows]
        return dict(mrr25=fsum(1. / rank for rank in ranks if rank) / len(rows), top1=ranks.count(1),
                    top5=sum(0 < rank <= 5 for rank in ranks), top25=sum(bool(rank) for rank in ranks))

    def paired(arm, base):
        by_scaffold = defaultdict(list)
        gained = lost = 0
        for row in rows:
            a, b = row[arm], row[base]
            gained += bool(a) and not b
            lost += bool(b) and not a
            by_scaffold[row['cluster']].append(((1. / a if a else 0.) - (1. / b if b else 0.),
                                               int(bool(a)) - int(bool(b))))
        groups = sorted(by_scaffold)
        sums = np.array([np.sum(by_scaffold[k], axis=0) for k in groups])
        sizes = np.array([len(by_scaffold[k]) for k in groups])
        draws = np.random.default_rng(20261201).integers(0, len(groups), (4096, len(groups)))
        estimates = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None]
        n = gained + lost
        probability = min(1., 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / (2 ** n))
        return dict(delta_mrr25=float(sums[:, 0].sum() / len(rows)),
                    mrr_ci95=np.quantile(estimates[:, 0], [.025, .975]).tolist(),
                    recall_ci95=np.quantile(estimates[:, 1], [.025, .975]).tolist(),
                    gained_top25=gained, lost_top25=lost, paired_top25_exact_p=probability)

    contrast = [('real_base', 'coarse_base'), ('real_base', 'shift_base'),
                ('real_measured', 'coarse_measured'), ('real_measured', 'shift_measured'),
                *((f'{lane}_measured', f'{lane}_{view}') for lane in LISTS for view in ('base', 'precursor', 'shifted')),
                ('real_residual', 'real_base')]
    terminal = [('real_measured', base) for base in ('coarse_measured', 'real_base', 'real_precursor', 'real_shifted', 'real_residual')]
    paired_names = contrast + [(f'{arm}_at{slot}', f'{base}_at{slot}') for slot in SLOTS for arm, base in terminal]
    paired_names += [(f'real_measured_at{slot}', 'stock') for slot in SLOTS]
    return dict(cases=len(rows), actions=sum(row['offered'] for row in rows), retrieval={arm: metrics(arm) for arm in ARMS},
                terminal={arm: metrics(arm) for arm in ('stock', *(f'{a}_at{s}' for a in ARMS for s in SLOTS))},
                paired={f'{arm}_vs_{base}': paired(arm, base) for arm, base in paired_names})


def grade():
    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, BLIND_PIN))
    if ((seal['status'], seal['labels_mounted'], seal['competition_submission'], seal['policy'], seal['graph_sha256'])
            != ('sealed', False, False, POLICY, GRAPH_PIN)):
        raise ValueError('The separately sealed experimental orders changed')
    predictions = json.loads(checked(path.with_name(ORDER), seal['order_sha256']))
    _, archived = read_shortlists()
    cases = shortlist_candidates(archived)
    truths, _ = grade_truths(inputs)
    trained, seen_scaffolds, fold_metadata = author_exposure()
    training = {identity_key(value) for value in trained}
    if predictions.keys() != archived.keys() or not predictions.keys() <= truths.keys() or len(predictions) != seal['cases']:
        raise ValueError('Experimental and detached scoring rosters differ')
    rows = []
    for mid, orders in sorted(predictions.items()):
        truth, stock_keys, label = truths[mid]
        fixed = archived[mid]['shortlist']
        ids = {rank: data[1] for rank, data in cases[mid].items()}
        if orders.keys() != set(ARMS) or any(orders[f'{lane}_base'] != fixed[lane] or any(
                len(orders[f'{lane}_{view}']) != len(fixed[lane]) or set(orders[f'{lane}_{view}']) != set(fixed[lane])
                for view in VIEWS) for lane in LISTS):
            raise ValueError('A JESTR arm changed its prespecified shortlist')
        existing = set(stock_keys)
        offers = {arm: next((rank for rank in order if ids[rank].hex() not in existing), None)
                  for arm, order in orders.items()}
        use_offer = bool(archived[mid]['offers']) and None not in offers.values()
        old = CONTROL[mid][0]
        scaffold = label['scaffold']
        row = dict(stock=old, offered=use_offer, cluster=scaffold or mid, identity_held=truth not in training,
                   scaffold_held=truth not in training and bool(scaffold) and scaffold not in seen_scaffolds)
        for arm, order in orders.items():
            row[arm] = rank_in(order, ids, truth)
            for slot in SLOTS:
                edited = old
                if use_offer:
                    if ids[offers[arm]] == truth:
                        edited = slot
                    elif slot <= old:
                        edited = old + 1 if old < 25 else 0
                row[f'{arm}_at{slot}'] = edited
        rows.append(row)
    scopes = dict(all=rows, stock_misses=[r for r in rows if not r['stock']],
                  jestr_identity_held=[r for r in rows if r['identity_held']],
                  jestr_scaffold_held=[r for r in rows if r['scaffold_held']],
                  jestr_scaffold_held_misses=[r for r in rows if r['scaffold_held'] and not r['stock']])
    result = dict(status='scored', policy=POLICY, prediction_sha256=BLIND_PIN, graph_sha256=GRAPH_PIN,
                  jestr_folds=fold_metadata, scopes={name: summarize(group) if group else {'cases': 0}
                                                    for name, group in scopes.items()},
                  individual_rows_exported=False, competition_submission=False,
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    dump(out / RESULT, result)
    print(json.dumps({name: result['scopes'][name]['cases'] for name in scopes}), flush=True)


def build(stage, out, blind_pin=None, author_split=None):
    prior = json.loads((REFS / '075-mb110-fragment-inverse-retrieval-2026-12-01.json').read_bytes())
    preflight = json.loads((REFS / '075-mb110-mist-aug-preflight-2026-12-01.json').read_bytes())
    query = json.loads((REFS / '075-mb110-native-ce-query-transport-retry-2026-11-30.json').read_bytes())
    evidence = json.loads((REFS / '075-e180121-jestr-tail-2026-12-01.json').read_bytes())
    source = prior['blind']
    if (prior['status'] != 'VERIFIED_SCORE' or source['kaggle_status'] != 'COMPLETE'
            or preflight['status'] != 'VERIFIED_PREFLIGHT' or query['status'] != 'VERIFIED_BRIDGE'
            or not evidence['blind']['readback_source_matches']):
        raise ValueError('Expected verified immutable graph, queries and model evidence')
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    pins = reservoir.verified_pins()
    constants = {name: globals()[name] for name in ('SEAL', 'ORDER', 'RESULT', 'LISTS', 'VIEWS', 'ARMS', 'SLOTS', 'TOP', 'POLICY')}
    constants.update(GRAPH_REF=source['ref'], GRAPH_PIN=source['result_sha256'], GRAPH_ORDER_PIN=source['result']['order_sha256'],
                     GRAPH_SEAL=graph.SEAL, GRAPH_ORDER=graph.ORDER, PLAN_REF=preflight['ref'], PLAN_PIN=preflight['result_sha256'],
                     PLAN=plan.PLAN, PLAN_SEAL=plan.SEAL, PINS=pins,
                     **{x: getattr(pool, x) for x in ('PREP_FILE', 'PREP_SEAL', 'LIMIT', 'CASES', 'SCANS')})
    definitions = [pool.checked_parquet, pool.identity_key, pool.cases_from_row_groups, pool.read_reservoir,
                   graph.frozen_plan, read_shortlists, shortlist_candidates, dump]
    mounts = [constants['GRAPH_REF'], constants['PLAN_REF'], pins['pool_ref']]
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        constants.update(QUERY_REF=query['ref'], QUERY_PIN=query['result']['output']['sha256'],
                         WEIGHT_REF=jestr.WEIGHT_REF, WEIGHTS=jestr.WEIGHTS,
                         JESTR_SHA=evidence['blind']['result']['weights_sha256'])
        mounts.append(constants['QUERY_REF'])
        datasets.append(jestr.WEIGHT_REF)
        definitions += [pool.require_blind, jestr.git_blob, jestr.load_weights, jestr.encode_molecule, jestr.project,
                        jestr.spectrum_vector, jestr.jestr_scores, jestr.scan_peaks, spectral_views, fuse, blind]
        exposure = ''
        entry, output = 'blind()', SEAL
    else:
        raw = author_split.read_bytes() if author_split else b''
        if len(blind_pin or '') != 64 or jestr.git_blob(raw) != jestr.SPLIT_BLOB:
            raise ValueError('Verified blind seal and exact released model fold roster are mandatory')
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/1', BLIND_PIN=blind_pin,
                         AUTHOR_SPLIT=base64.b64encode(zlib.compress(raw, 9)).decode(), SPLIT_BLOB=jestr.SPLIT_BLOB,
                         AUTHOR_COMMIT=jestr.AUTHOR_COMMIT, CONTROL=stock.frozen_control(),
                         **{x: getattr(stock, x) for x in ('BASE_REF', 'BASE_STOCK_PIN', 'LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
        mounts += [constants['BLIND_REF'], stock.BASE_REF, stock.LABEL_REF]
        exposure = ('from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                    'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT = rdMolStandardize.TautomerEnumerator()\n'
                    + functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'describe')))
        definitions += [jestr.git_blob, jestr.exposure_row, jestr.author_exposure, stock.label_data, independent.grade_truths,
                        rank_in, summarize, grade]
        entry, output = 'identify = identity_function()\ngrade()', RESULT
    code = '\n\n'.join((
        'import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha1,sha256\nfrom io import BytesIO,StringIO\n'
        'from math import comb,fsum\nfrom pathlib import Path\nimport numpy as np\nimport pyarrow.parquet as pq\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()), exposure,
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
        functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *map(getsource, definitions), entry,
    )) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, language='python', code_file='run.py', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(stage=stage, device='CPU', output=output,
                         graph_sha256=constants['GRAPH_PIN'], labels_mounted=stage == 'grade'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-pin')
    cli.add_argument('--author-split', type=Path)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
