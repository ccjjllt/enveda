"""Rank the sealed MassBank five-formula reservoir by candidate-specific fragment evidence."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import mb110_maxsim_deep_grade as independent
import mb110_maxsim_deep_recall as pool
import mb110_mist_aug_preflight as plan
import mb110_mist_deep_reservoir as previous
import mb110_v80_deep_c34_score as stock
import native_reciprocal_fragment_likelihood as graph
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-mb110-fragment-inverse'
SEAL = 'mb110_fragment_inverse_seal.json'
ORDER = 'mb110_fragment_inverse_orders.json'
GRADE = 'mb110_fragment_inverse_grade.json'
ORDER_ARMS = ('coarse', 'fragment', 'real', 'shift')
SLOTS = (2, 6)
TOP = 25
POLICY = (
    'Keep every neutral connected C34 candidate from the registered first five 10 ppm formulas. '
    'Enumerate closed-shell bridge and two-edge ring fragments with the existing deterministic graph rules. '
    'Match measured ion masses or observed precursor-referenced neutral losses. Count each observed peak at most '
    'once per candidate, give ring-only evidence half weight, and inverse-weight candidate-wide fragment support. '
    'Report fragment-only ranking and equal-weight reciprocal-rank fusion with authentic C34 ranks (offset 60). '
    'The signed 0.1 Da peak shift and the fragment-free precursor baseline retain exactly the same candidates; '
    'fragment-free fusion equals the coarse arm. Do not substitute a donor when strict matched spectra are absent. '
    'Offer one non-stock outsider at rank 2 or 6 on shared support, preserving strong-library rows. '
    'Generate blind orders before reading detached labels; use no trained fragment weights.'
)


def frozen_plan():
    path = file_for(inputs, PLAN_REF, PLAN_SEAL)
    seal = json.loads(checked(path, PLAN_PIN))
    if (seal['status'] != 'sealed' or seal['competition_submission'] or not seal['no_labels']
            or seal['counts']['cases'] != 53 or seal['counts']['strict_wrong'] != 0):
        raise ValueError('Use the exact frozen anonymous five-formula protocol')
    rules = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']))
    if len(rules) != 53 or any(rule['wrong_spectrum_id'] is not None for rule in rules.values()):
        raise ValueError('Frozen case roster or strict donor availability changed')
    return rules, seal['counts']


def scan_peaks(scan):
    parent = float(scan['precursor_mz'])
    peaks = {}
    for mass, intensity in zip(scan['ms2_mzs'], scan['ms2_normalized_intensities'], strict=True):
        if not isfinite(mass) or not isfinite(intensity):
            raise ValueError('Nonfinite peak in sealed measured scan')
        if 35 <= mass <= parent - 15 and intensity > 0:
            peaks[mass] = max(peaks.get(mass, 0.), intensity)
    masses = sorted(sorted(peaks, key=lambda mass: (-peaks[mass], mass))[:64])
    weight = np.sqrt(np.array([peaks[mass] for mass in masses], dtype=float))
    return np.array(masses, dtype=float), weight / weight.sum() if weight.size else weight


def supports(estimated, observed, tolerance, parent_delta):
    if not estimated or not observed.size:
        return np.zeros(len(observed), dtype=np.float32)
    masses, quality = zip(*estimated, strict=True)
    masses, quality = np.array(masses), np.array(quality, dtype=np.float32)
    match = ((np.abs(observed[:, None] - masses) <= tolerance[:, None])
             | (np.abs((observed - parent_delta)[:, None] - masses) <= tolerance[:, None]))
    return np.max(match * quality, axis=1)


def rank_case(task):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mid, rule, scan, candidates, stock_ids, guard = task
    RDLogger.DisableLog('rdApp.*')
    ranks, identity, real, shifted = [], [], [], []
    formulas = Counter()
    mz, intensity = scan_peaks(scan)
    alt = mz + float(rule['fixed_shift'])
    tolerance = np.clip(mz * 20e-6, .003, .015)
    parent = float(scan['precursor_mz'])
    for rank, literal, signature in candidates:
        mol = Chem.MolFromSmiles(literal)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
            continue
        formula = CalcMolFormula(mol)
        if formula not in rule['formulas']:
            continue
        mass = CalcExactMolWt(mol)
        delta = parent - (mass + PROTON)
        if abs(delta) > parent * 10.0001e-6:
            raise ValueError('An authenticated feasible formula exceeds the native mass window')
        proposals = tuple((value, .5 if kind.startswith('ring:') else 1.)
                          for value, kind in fragments(literal, formula, mass)) if mz.size else ()
        ranks.append(rank)
        identity.append(signature)
        real.append(supports(proposals, mz, tolerance, delta))
        shifted.append(supports(proposals, alt, tolerance, delta))
        formulas[formula] += 1
    if formulas != Counter(rule['deep_counts']) or ranks != sorted(ranks) or len(set(identity)) != len(ranks):
        raise ValueError('Scored candidate pool differs from the authenticated formula counts')
    if not ranks:
        return mid, dict(candidate_count=0, selected_formulas=len(rule['formulas']), peaks=len(mz),
                         positive_real=0, positive_shift=0, protected=guard, offers={},
                         shortlist={arm: [] for arm in ORDER_ARMS})
    ranks = np.asarray(ranks, dtype=int)
    coarse = np.arange(len(ranks))
    coarse_score = 1. / (60 + coarse + 1)

    def choose(rows):
        values = np.stack(rows)
        inverse_support = np.log((len(ranks) + 1.) / (1. + (values > 0).sum(axis=0)))
        score = np.sum(values * (inverse_support * intensity), axis=1)
        position = np.lexsort((ranks, -score))
        reciprocal = np.empty(len(ranks), dtype=float)
        reciprocal[position] = coarse_score
        return position, np.lexsort((ranks, -(coarse_score + reciprocal))), int((score > 0).sum())

    fragment, fused_real, positive_real = choose(real)
    _, fused_shift, positive_shift = choose(shifted)
    orders = dict(zip(ORDER_ARMS, (coarse, fragment, fused_real, fused_shift), strict=True))
    offers = {}
    if mz.size >= 4 and not guard:
        for arm, order in orders.items():
            pick = next((int(ranks[i]) for i in order if identity[i] not in stock_ids), None)
            if pick is not None:
                offers[arm] = pick
    if offers and set(offers) != set(ORDER_ARMS):
        raise ValueError('The controls differ in outsider budget')
    return mid, dict(candidate_count=len(ranks), selected_formulas=len(rule['formulas']), peaks=len(mz),
                     positive_real=positive_real, positive_shift=positive_shift, protected=guard, offers=offers,
                     shortlist={arm: ranks[order[:TOP]].tolist() for arm, order in orders.items()})


def blind_rank():
    from multiprocessing import get_context
    import os
    from rdkit import rdBase

    started = monotonic()
    require_blind(inputs)
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Wrong metric RDKit')
    rules, counts = frozen_plan()
    query = file_for(inputs, QUERY_REF, 'test.parquet')
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    scans = pq.read_table(BytesIO(checked(query, QUERY_PIN)), columns=columns).to_pylist()
    scan_by_id = {row['spectrum_id']: row for row in scans}
    if len(scans) != 170 or len(scan_by_id) != len(scans):
        raise ValueError('Frozen measured scans changed')
    source = file_for(inputs, BASE_REF, 'koushik_stock.csv')
    stock = original_slates(checked(source, BASE_STOCK_PIN))
    library = json.loads(checked(source.with_name('final_top5_c41_provenance.json'), PINS['provenance_sha256']))['library']
    if set(stock) != set(library) or not set(rules) <= stock.keys():
        raise ValueError('The original terminal and sealed case roster differ')
    manifest, table = read_reservoir(inputs, PINS['pool_ref'], PINS['pool_sha256'])
    if manifest['output']['sha256'] != PINS['pool_rows_sha256']:
        raise ValueError('Normalized C34 universe changed')
    identify = identity_function()
    expected = {mid: row['normalized'] for mid, row in manifest['counts'].items()}
    candidates_by_case = {}
    for mid, row in cases_from_row_groups(table, expected, ('molecule_id', 'rank', 'smiles', 'identity')):
        if mid in rules:
            candidates_by_case[mid] = list(zip(row['rank'], row['smiles'], row['identity'], strict=True))
    tasks = []
    for mid, rule in sorted(rules.items()):
        scan = scan_by_id[rule['spectrum_id']]
        if (scan['molecule_id'], scan['adduct']) != (mid, '[M+H]+'):
            raise ValueError('Registered measured scan and native ion no longer align')
        keys = [identify(literal) for literal in stock[mid]]
        if None in keys or len(set(keys)) != 25:
            raise ValueError('Original terminal identity protection changed')
        value = library[mid]
        guard = not isinstance(value, (int, float)) or not isfinite(value) or value >= .825
        tasks.append((mid, rule, scan, candidates_by_case.get(mid, ()), {identity_key(key) for key in keys}, guard))
    workers = min(4, len(os.sched_getaffinity(0)))
    rows = {}
    with get_context('fork').Pool(workers) as executor:
        for mid, details in executor.imap_unordered(rank_case, tasks):
            rows[mid] = details
            if len(rows) % 10 == 0:
                print(f'Scored {len(rows)} frozen query pools', flush=True)
    candidates = sum(row['candidate_count'] for row in rows.values())
    if candidates != counts['deep_candidate_positions']:
        raise ValueError('Blind orders do not cover the complete frozen formula pool')
    raw = (json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / ORDER).write_bytes(raw)
    result = dict(status='sealed', no_labels=True, competition_submission=False, cases=len(rows),
                  candidate_count=candidates, plan_sha256=PLAN_PIN, order_sha256=sha256(raw).hexdigest(),
                  pool_sha256=PINS['pool_sha256'], workers=workers, policy=POLICY,
                  active_cases=sum(bool(row['offers']) for row in rows.values()),
                  real_positive_positions=sum(row['positive_real'] for row in rows.values()),
                  shift_positive_positions=sum(row['positive_shift'] for row in rows.values()),
                  strict_wrong_cases=counts['strict_wrong'], elapsed_seconds=monotonic() - started,
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)


def summarize(rows):
    arms = ['stock', *(f'{arm}_at{slot}' for slot in SLOTS for arm in ORDER_ARMS)]

    def metrics(key):
        ranks = [row[key] for row in rows]
        return dict(mrr25=fsum(1. / i for i in ranks if i) / len(ranks),
                    top1=ranks.count(1), top5=sum(0 < i <= 5 for i in ranks), top25=sum(i > 0 for i in ranks))

    def delta(arm, base):
        clusters = defaultdict(list)
        for row in rows:
            a, b = row[arm], row[base]
            clusters[row['scaffold']].append((1. / a if a else 0.) - (1. / b if b else 0.))
        groups = sorted(clusters)
        sums = np.array([fsum(clusters[group]) for group in groups])
        sizes = np.array([len(clusters[group]) for group in groups])
        draws = np.random.default_rng(20261201).integers(0, len(groups), (4096, len(groups)))
        sampled = sums[draws].sum(1) / sizes[draws].sum(1)
        return dict(delta_mrr25=float(sums.sum() / len(rows)), scaffold_ci95=np.quantile(sampled, [.025, .975]).tolist(),
                    gained_top25=sum(bool(row[arm]) and not row[base] for row in rows),
                    lost_top25=sum(bool(row[base]) and not row[arm] for row in rows))

    return dict(cases=len(rows), actions=sum(row['active'] for row in rows),
                terminal={arm: metrics(arm) for arm in arms},
                deep_top25={arm: sum(row[f'{arm}_deep'] for row in rows) for arm in ORDER_ARMS},
                retrieval={arm: metrics(arm) for arm in ORDER_ARMS},
                comparisons={f'real_at{slot}_vs_{base}': delta(f'real_at{slot}', base)
                             for slot in SLOTS for base in ('stock', f'coarse_at{slot}', f'shift_at{slot}')})


def grade():
    path = file_for(inputs, BLIND_REF, SEAL)
    sealed = json.loads(checked(path, BLIND_PIN))
    if (sealed['status'] != 'sealed' or sealed['competition_submission'] or not sealed['no_labels']
            or sealed['plan_sha256'] != PLAN_PIN or sealed['pool_sha256'] != PINS['pool_sha256']
            or sealed['cases'] != 53 or sealed['strict_wrong_cases']):
        raise ValueError('Expected the exact registered blind ranking')
    predictions = json.loads(checked(path.with_name(ORDER), sealed['order_sha256']))
    rules, counts = frozen_plan()
    truths, _ = grade_truths(inputs)
    manifest, table = read_reservoir(inputs, PINS['pool_ref'], PINS['pool_sha256'])
    if (predictions.keys() != rules.keys() or not set(rules) <= truths.keys()
            or manifest['output']['sha256'] != PINS['pool_rows_sha256']):
        raise ValueError('Independent labels or archived reservoir do not bind the predictions')
    expected = {mid: row['normalized'] for mid, row in manifest['counts'].items()}
    by_case = {}
    for mid, data in cases_from_row_groups(table, expected, ('molecule_id', 'rank', 'identity')):
        if mid in rules:
            by_case[mid] = dict(zip(data['rank'], data['identity'], strict=True))
    rows = []
    for mid in sorted(rules):
        truth, keys, label = truths[mid]
        identities = by_case.get(mid, {})
        old = CONTROL[mid][0]
        record = predictions[mid]
        tops, offers = record['shortlist'], record['offers']
        if (set(tops) != set(ORDER_ARMS) or record['candidate_count'] != sum(rules[mid]['deep_counts'].values())
                or any(len(set(ranks)) != len(ranks) or len(ranks) != min(TOP, record['candidate_count'])
                       or not set(ranks) <= identities.keys() for ranks in tops.values())
                or (offers and (set(offers) != set(ORDER_ARMS) or record['protected'] or record['peaks'] < 4
                                or not set(offers.values()) <= identities.keys()
                                or any(identities[rank].hex() in keys for rank in offers.values())))):
            raise ValueError('Blind order or outsider budget failed detached validation')
        row = dict(scaffold=label['scaffold'], stock=old, active=bool(offers))
        for arm in ORDER_ARMS:
            retrieved = next(((i, rank) for i, rank in enumerate(tops[arm], 1) if identities[rank] == truth), (0, 0))
            row[arm], source_rank = retrieved
            row[f'{arm}_deep'] = source_rank > 100
            for slot in SLOTS:
                changed = old
                if offers:
                    if identities[offers[arm]] == truth:
                        changed = slot
                    elif slot <= old:
                        changed = old + 1 if old < 25 else 0
                row[f'{arm}_at{slot}'] = changed
        rows.append(row)
    if len(rows) != 53 or sum(x['active'] for x in rows) != sealed['active_cases']:
        raise ValueError('The detached grader does not cover all 53 cases')
    subsets = {'all': rows, 'stock_misses': [r for r in rows if not r['stock']],
               'offers': [r for r in rows if r['active']]}
    result = dict(status='scored', competition_submission=False, no_individual_rows=True, policy=POLICY,
                  protocol_sha256=PLAN_PIN, prediction_sha256=BLIND_PIN, candidates=counts['deep_candidate_positions'],
                  results={name: summarize(group) for name, group in subsets.items() if group},
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (out / GRADE).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: result['results']['all'][key] for key in ('cases', 'actions', 'terminal', 'retrieval')}), flush=True)


def build(stage, out, blind_pin=None, version=1):
    receipt = json.loads((REFS / '075-mb110-mist-aug-preflight-2026-12-01.json').read_bytes())
    query = json.loads((REFS / '075-mb110-native-ce-query-transport-retry-2026-11-30.json').read_bytes())
    if receipt['status'] != 'VERIFIED_PREFLIGHT' or query['status'] != 'VERIFIED_BRIDGE':
        raise ValueError('Require verified anonymous formula and scan inputs')
    pins = previous.verified_pins()
    constants = dict(PLAN_REF=receipt['ref'], PLAN_PIN=receipt['result_sha256'], PLAN=plan.PLAN, PLAN_SEAL=plan.SEAL,
                     PINS=pins, SEAL=SEAL, ORDER=ORDER, GRADE=GRADE, POLICY=POLICY,
                     ORDER_ARMS=ORDER_ARMS, SLOTS=SLOTS, TOP=TOP, BASE_REF=stock.BASE_REF,
                     BASE_STOCK_PIN=stock.BASE_STOCK_PIN,
                     **{k: getattr(pool, k) for k in ('PREP_FILE', 'PREP_SEAL', 'LIMIT', 'CASES', 'SCANS')})
    local = (pool.checked_parquet, pool.identity_key, pool.cases_from_row_groups, pool.read_reservoir, frozen_plan)
    mounts = [constants['PLAN_REF'], pins['pool_ref'], stock.BASE_REF]
    if stage == 'grade':
        if len(blind_pin or '') != 64:
            raise ValueError('Use the confirmed blind ranking seal checksum')
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/{version}', BLIND_PIN=blind_pin, CONTROL=stock.frozen_control(),
                         **{k: getattr(stock, k) for k in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES')})
        mounts += [constants['BLIND_REF'], stock.LABEL_REF]
        local += (stock.label_data, independent.grade_truths, summarize, grade)
        slug, output, entry = SLUG + '-grade', GRADE, 'grade()'
    else:
        constants.update(QUERY_REF=query['ref'], QUERY_PIN=query['result']['output']['sha256'],
                         **{k: getattr(graph, k) for k in ('ELEMENT_MASS', 'PROTON', 'MAX_ATOMS', 'MAX_BRIDGES',
                                                           'MAX_RING_PAIRS', 'MAX_MASSES', 'MIN_FRAGMENT', 'MIN_LOSS')})
        mounts.append(constants['QUERY_REF'])
        local += (pool.require_blind, graph.cut_class, graph.disconnect, graph.closed_shell, graph.fragments,
                  scan_peaks, supports, rank_case, blind_rank)
        slug, output, entry = SLUG + '-blind', SEAL, 'blind_rank()'
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    code = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\nfrom itertools import combinations\n'
        'from math import fsum,isclose,isfinite\nfrom pathlib import Path\nfrom time import monotonic\n'
        "import numpy as np\nimport pyarrow.parquet as pq\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *map(getsource, local), f"if __name__ == '__main__':\n    {entry}\n",
    ))
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(stage=stage, device='CPU', output=output,
                         plan_sha256=constants['PLAN_PIN']), version=version if stage == 'blind' else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--version', type=int, default=1, help='Exact blind Kaggle version')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
