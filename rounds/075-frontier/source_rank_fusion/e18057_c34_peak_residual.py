"""Test metadata-prior subtraction in the full, frozen E18057 PubChem pool."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e18057_c34_fragment_frequency as replay


SLUG = 'enveda-075-e18057-c34-peak-residual'
SEAL_FILE = 'e18057_c34_peak_residual_seal.json'
RANKINGS = 'e18057_c34_peak_residual_rankings.json'
REPORT = 'e18057_c34_peak_residual_score.json'
VIEWS = ('raw', 'prior', 'half', 'residual')
MATCHED = ('matched_real', 'matched_wrong', 'matched_residual', 'matched_wrong_residual')
MAX_DONOR_DELTA = 10.
POLICY = (
    'Keep the exact C34 ensemble, candidate source, four formula routes, neutral mass windows, and per-route '
    'ranking budgets. An empty-peak forward pass preserves each recipient precursor, adduct, polarity, '
    'collision energy and scan count, including the original merged views. Rank by stock logits, empty-peak '
    'logits, and stock minus one-half or all of the empty-peak logits. Compare real and matched foreign '
    'fragment peaks with identical recipient metadata and the same subtraction, independently excluding '
    'donors with the same identity or scaffold. Retain the original top 20 in the protected terminal arm.'
)


def query_vectors(bank, ids, raw, groups, metadata):
    entries = []
    for mid in ids:
        for scan, row in zip(groups[mid], metadata[mid], strict=True):
            if scan['adduct'] != row.adduct or scan['prec'] != float(row.precursor_mz):
                raise ValueError('Anonymous spectrum and metadata order diverged')
            energy = row.collision_energy_ev
            energy = tuple(energy) if energy is not None and len(energy) == 1 and math.isfinite(energy[0]) else ()
            peak_hash = sha256(scan['mz'].astype('<f8').tobytes() + scan['it'].astype('<f8').tobytes()).digest()
            entries.append((mid, row.spectrum_id, row.instrument_type, energy, scan, peak_hash))

    by_case = defaultdict(list)
    by_acquisition = defaultdict(list)
    for entry in entries:
        mid, _, instrument, energy, scan, _ = entry
        by_case[mid].append(entry)
        if energy:
            by_acquisition[instrument, scan['adduct'], energy].append(entry)

    vectors, support = {}, {}
    empty = np.empty(0, dtype=np.float64)
    for mid, original in zip(ids, raw, strict=True):
        scans = groups[mid]
        prior = prior_logits(bank, [dict(scan, mz=empty, it=empty) for scan in scans])
        current = dict(raw=original, prior=prior, half=original - .5 * prior, residual=original - prior)
        real, wrong, donors, deltas = [], [], set(), []
        for _, _, instrument, energy, scan, peak_hash in by_case[mid]:
            choices = []
            for other, scan_id, _, _, counterpart, other_hash in by_acquisition[instrument, scan['adduct'], energy]:
                delta = abs(scan['prec'] - counterpart['prec'])
                if other != mid and other_hash != peak_hash and delta <= MAX_DONOR_DELTA:
                    choices.append((delta, other, str(scan_id), counterpart))
            if not choices:
                continue
            delta, donor, _, counterpart = min(choices, key=lambda row: row[:3])
            real.append(scan)
            wrong.append(dict(scan, mz=counterpart['mz'], it=counterpart['it']))
            donors.add(donor)
            deltas.append(delta)
        if real:
            same_prior = prior_logits(bank, [dict(scan, mz=empty, it=empty) for scan in real])
            actual, control = molecule_logits(bank, real), molecule_logits(bank, wrong)
            current.update(matched_real=actual, matched_wrong=control, matched_residual=actual - same_prior,
                           matched_wrong_residual=control - same_prior)
        if any(logits.shape != (N_BITS,) or logits.dtype != np.float32 or not np.isfinite(logits).all()
               for logits in current.values()):
            raise ValueError('C34 evidence has invalid scores or fingerprint axes')
        vectors[mid] = current
        support[mid] = dict(scans=len(scans), matched_scans=len(real), donors=sorted(donors),
                            max_donor_delta_da=max(deltas, default=0.),
                            metadata_prior_l2_fraction=float(np.linalg.norm(prior) / np.linalg.norm(original)))
    return vectors, support


def predict(pins):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    ids, raw, bits, masses, proposals, cache = frozen_inputs(pins)
    source, candidates, literals = read_candidates(pins, proposals)
    stock, stock_pin = original_stock()
    chem_path, = (path for path in inputs.rglob('chem.py') if path.parent.name == 'casmi'
                  and ASSETS.split('/')[1] in path.parts and 'casmi26-v3-models' in path.parts)
    if (set(stock) != set(ids) or rdBase.rdkitVersion != '2026.03.3' or not np.isfinite(raw).all()
            or any(digest(chem_path.with_name(name)) != pin for name, pin in cache['source']['runtime_source_sha256'].items())):
        raise ValueError('C34 source, chemistry, stock roster, or fingerprint array changed')
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    if len(bits) != N_BITS or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError('The input does not contain all original C34 fingerprint coordinates')
    bank, groups, metadata, difference = native_model_and_queries(cache, ids, raw, bits)
    vectors, support = query_vectors(bank, ids, raw, groups, metadata)
    rankings, runtime = rank_all(candidates, ids, masses, proposals, vectors, bits, chem)
    if (source['output_rows'], len(literals), runtime['distinct_literals']) != (856464, 856463, 856463):
        raise ValueError('Prediction did not read the complete frozen PubChem source')
    pin = emit(out / RANKINGS, dict(rankings=rankings, support=support))
    fractions = [value['metadata_prior_l2_fraction'] for value in support.values()]
    report = dict(status='sealed', competition_submission=False, no_labels=True, cases=57, scans=201,
                  policy=POLICY, source_file_sha256=source['sha256'], source_rows=source['output_rows'],
                  original_stock_sha256=stock_pin, raw_vector_max_error=difference, rankings_sha256=pin,
                  metadata_prior_l2_fraction=dict(median=float(np.median(fractions)), maximum=max(fractions)),
                  matched_cases=sum(bool(item['matched_scans']) for item in support.values()),
                  matched_scans=sum(item['matched_scans'] for item in support.values()), runtime=runtime)
    emit(out / SEAL_FILE, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def summarize(items):
    main = (('prior', 'raw'), ('half', 'raw'), ('residual', 'raw'), ('residual', 'prior'))
    paired = (('matched_real', 'matched_wrong'), ('matched_residual', 'matched_wrong_residual'),
              ('matched_residual', 'matched_real'), ('matched_wrong_residual', 'matched_wrong'))
    cohorts = {'all': items, 'stock_misses': [row for row in items if not row['stock_rank']]}
    result = {name: {value + '_vs_' + control: compare(group, value, control) for value, control in main}
              for name, group in cohorts.items()}
    for name in ('matched', 'strict_pair'):
        group = [row for row in items if row[name]]
        result[name] = {value + '_vs_' + control: compare(group, value, control) for value, control in paired}
        if group:
            rank = np.asarray([[row[view][0] for view in MATCHED] for row in group])
            actual, wrong, residual, wrong_residual = reciprocal(rank).T
            gain = (residual - wrong_residual) - (actual - wrong)
            result[name]['extra_real_peak_signal'] = dict(cases=len(group), delta_mrr25=float(gain.mean()),
                                                         paired_scaffold_ci95=interval(gain))
    return result


def grade(pins, blind_pin):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    RDLogger.DisableLog('rdApp.*')
    path = mounted(BLIND_REF.split('/')[1], SEAL_FILE)
    seal = checked(path, blind_pin)
    stored = checked(path.with_name(RANKINGS), seal['rankings_sha256'])
    ids, _, _, masses, proposals, cache = frozen_inputs(pins['base'])
    source, _, candidates = read_candidates(pins['base'], proposals)
    old_path = mounted(pins['legacy_ref'].split('/')[1], LEGACY_SEAL)
    old = checked(old_path, pins['legacy_pin'])
    previous = checked(old_path.with_name(LEGACY_RANKINGS), old['rankings_sha256'])
    stock, stock_pin = original_stock()
    if (rdBase.rdkitVersion != '2026.03.3' or (seal['status'], seal['policy'], seal['cases'], seal['scans'])
            != ('sealed', POLICY, 57, 201) or not seal['no_labels'] or seal['competition_submission']
            or old['inputs'] != pins['base'] or old['cache_array_sha256'] != cache['logits_sha256']
            or not stock_pin == old['stock_payload_sha256'] == seal['original_stock_sha256']
            or not source['sha256'] == old['source_file_sha256'] == seal['source_file_sha256']
            or any(set(ids) != set(group) for group in (stock, previous, stored['support'], stored['rankings']))):
        raise ValueError('Pinned blind predictions and the legacy full-pool comparator do not align')
    label_path = mounted(pins['label_ref'].split('/')[1], 'labels.parquet')
    if digest(label_path) != pins['label_pin']:
        raise ValueError('Independent truth file changed')
    labels = pq.read_table(label_path, columns=['molecule_id', 'truth_smiles', 'truth_key', 'heavy',
                                               'generic_murcko']).to_pylist()
    lookup = {row['molecule_id']: row for row in labels}
    if len(labels) != 57 or set(lookup) != set(ids) or len({row['generic_murcko'] for row in labels}) != 57:
        raise ValueError('Expected one independent label per query scaffold')
    identify = identity_function()

    @lru_cache(maxsize=100_000)
    def exact_mass(literal):
        mol = Chem.MolFromSmiles(literal)
        return float(CalcExactMolWt(mol)) if mol is not None else np.nan

    routes = {route: [] for route in ARMS}
    stock_ranks, rank_parity = [], 0
    for i, mid in enumerate(ids):
        label, support = lookup[mid], stored['support'][mid]
        expected = label['truth_key'], tuple(tuple(item) for item in json.loads(label['heavy']))
        if identify(label['truth_smiles']) != expected:
            raise ValueError('Truth structure does not reproduce its independently verified key')
        stock_rank = first_rank(stock[mid], expected, identify)
        stock_ranks.append(stock_rank)
        donors = support['donors']
        matched = bool(donors) and all(other != mid and lookup[other]['truth_key'] != label['truth_key']
                                     and lookup[other]['generic_murcko'] != label['generic_murcko'] for other in donors)
        expected_views = {*VIEWS, *MATCHED} if support['matched_scans'] else set(VIEWS)
        if set(stored['rankings'][mid]) != set(ARMS):
            raise ValueError('Original route set changed')
        for route in ARMS:
            current = stored['rankings'][mid][route]
            legacy = previous[mid][route]['native_10ppm']
            width, views = current['scoreable'], current['views']
            raw, reference = views['raw'], legacy['full_top100']
            if (width != legacy['scoreable'] or set(views) != expected_views or len(raw) != len(reference)
                    or any((left['smiles'], left['source_ordinal']) != (right['smiles'], right['source_ordinal'])
                           or not math.isclose(left['full_score'], right['full_score'], rel_tol=1e-6, abs_tol=1e-4)
                           for left, right in zip(raw, reference, strict=True))):
                raise ValueError('The legacy C34 ranking did not reproduce on the complete fixed pool')
            rank_parity += 1
            allowed = set(proposals[mid][route])
            scored = dict(stock_rank=stock_rank, matched=matched, strict_pair=matched and support['max_donor_delta_da'] <= .1)
            for view, records in views.items():
                names = [row['smiles'] for row in records]
                keys = {identify(literal) for literal in names}
                if len(records) > min(FULL_LIMIT, width) or None in keys or len(keys) != len(records):
                    raise ValueError('Ranked candidate identities are not unique in their fixed budget')
                order = []
                for item in records:
                    literal, cid, score = item['smiles'], item['source_ordinal'], item['full_score']
                    formula, known_cid = candidates.get(literal, (None, None))
                    if (formula not in allowed or cid != known_cid or not math.isfinite(score)
                            or not within_native(exact_mass(literal), masses[i])):
                        raise ValueError('An arm ranked a candidate outside the common formula, mass, or source pool')
                    order.append((-score, cid, literal))
                if order != sorted(order):
                    raise ValueError('Candidate rank does not agree with its frozen score')
                scored[view] = (first_rank(names, expected, identify),
                                first_rank(conservative(stock[mid], names, identify), expected, identify))
            routes[route].append(scored)
    if sorted(rank for rank in stock_ranks if rank) != [4]:
        raise ValueError('Original independent terminal validation did not reproduce exactly')
    result = dict(status='scored', competition_submission=False, no_individual_rows=True, policy=POLICY,
                  blind_seal_sha256=blind_pin, cases=57, scans=201, original_rank_parity=57,
                  baseline_rankings_parity=rank_parity, stock_hits=1, stock_mrr25=1 / (4 * 57),
                  groups={route: summarize(items) for route, items in routes.items()})
    emit(out / REPORT, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out, donor=None, blind_pin=None, blind_version=1):
    original, full_pool, cache_source = replay.original, replay.full_pool, replay.cache_source
    refs = replay.ROOT / 'data/references'
    prior = json.loads((refs / '075-e18057-pubchem-full-source-fingerprint-2026-11-29.json').read_bytes())
    verified = json.loads((refs / '075-e18057-c34-fragment-frequency-score-2026-11-30.json').read_bytes())
    truth = json.loads((refs / '075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
    base = prior['prediction']['inputs']
    mounts = [base['strict_ref'], base['cache_ref'], base['proposal_ref'], cache_source.C34]
    if (prior['status'] != 'SCORED' or verified['status'] != 'VERIFIED'
            or verified['result']['baseline_rankings_parity'] != 228 or truth['gpu']['ref'] != cache_source.C34
            or base['c34'] != cache_source.C34_SEAL or prior['prediction']['source_rows'] != 856464):
        raise ValueError('Signed C34 inputs and exact full candidate replay are required')
    common = run_path(str(replay.HERE.parent / 'virtual_np/build.py'))
    shared = replay.functions(replay.HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit'))
    identity = replay.functions(replay.HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    constants = {name: getattr(original, name) for name in (
        'ASSETS', 'C34', 'C34_SEAL', 'QUERY_MANIFEST', 'QUERY_PIN', 'ARRAY', 'BIT_PIN', 'N_BITS', 'SEAL',
        'E180_PINS', 'PROPOSAL_FILE', 'PROPOSAL_SEAL', 'CASES', 'ARMS', 'FULL_LIMIT', 'STOCK_LIMIT',
        'STOCK_HEAD', 'PPM', 'STOCK_FILE')}
    constants.update({name: getattr(full_pool, name) for name in (
        'CORPUS_SHA', 'MAX_CID', 'SOURCE_ROWS', 'HEADER', 'MAX_ROW_BYTES', 'OUTPUT', 'STRICT_SEAL_FILE')})
    constants.update({name: globals()[name] for name in (
        'SEAL_FILE', 'RANKINGS', 'REPORT', 'VIEWS', 'MATCHED', 'MAX_DONOR_DELTA', 'POLICY')})
    blind_ref = f'{replay.OWNER}/{SLUG}/{blind_version}'
    shared_functions = (full_pool.DigestReader, original.frozen_inputs, full_pool.read_candidates,
                        original.original_stock, original.within_native)
    datasets = [common['WHEEL'] + '/1']
    if stage == 'predict':
        if donor is None or blind_pin is not None:
            raise ValueError('Blind ranking requires only the frozen original C34 notebook')
        mounts.append(cache_source.BLIND)
        datasets.extend((cache_source.ASSETS + '/9', cache_source.FOLD + '/5'))
        constants.update(BLIND=cache_source.BLIND, FOLD=cache_source.FOLD, C34_LISTS=cache_source.C34_LISTS)
        observation_source = (replay.HERE.parent / 'virtual_np/score.py').read_text()
        constants.update(cache_source.literals(observation_source, 'SPECTRUM_FIELDS'))
        native = replay.native_helper(donor)
        merge = "mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])"
        if native.count(merge) != 1:
            raise ValueError('Exact C34 merged-view ablation site changed')
        empty = native.replace('def molecule_logits(', 'def prior_logits(', 1).replace(
            merge, 'mm, ii = np.empty(0, np.float64), np.empty(0, np.float64)', 1)
        body = (cache_source.function(observation_source, 'observations'), native, empty,
                *map(getsource, (*shared_functions, replay.native_model_and_queries, query_vectors,
                                 original.best_unique, replay.rank_all, predict)), f'predict({base!r})')
        slug, terminal, timeout = SLUG, SEAL_FILE, 6000
    elif stage == 'grade':
        if donor is not None or not re.fullmatch(r'[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Independent grade requires only the exact blind seal SHA-256')
        pins = dict(base=base, legacy_ref=prior['predict_ref'], legacy_pin=prior['prediction_pin'],
                    label_ref=truth['selection'], label_pin=truth['labels_sha256'])
        mounts.extend((blind_ref, pins['legacy_ref'], pins['label_ref']))
        constants.update(BLIND_REF=blind_ref, LEGACY_SEAL=full_pool.PREDICTION_SEAL, LEGACY_RANKINGS=full_pool.PREDICTIONS)
        body = (*map(getsource, (*shared_functions, original.first_rank, original.conservative, replay.reciprocal,
                                 replay.interval, replay.compare, summarize, grade)), f'grade({pins!r}, {blind_pin!r})')
        slug, terminal, timeout = SLUG + '-score', REPORT, 1600
    else:
        raise ValueError('Unknown stage')
    if any(not re.fullmatch(rf'{replay.OWNER}/[a-z0-9-]+/[1-9][0-9]*', ref) for ref in mounts):
        raise ValueError('Expect versioned same-account assets')
    runtime = '\n\n'.join((
        'import io,json,math,os,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n'
        'for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[name]="1"',
        common['METRIC_BOOTSTRAP'], 'import numpy as np\nimport pandas as pd',
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()), shared, identity, *body, '',
    ))
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{replay.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    dataset_sources=datasets, competition_sources=[], docker_image=common['IMAGE'])
    report = replay.write_package(out, metadata, runtime.encode(), dict(output=terminal, remote_timeout_seconds=timeout,
                                                                       labels_mounted=stage == 'grade'))
    if stage == 'predict':
        report['ref'] = blind_ref
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--donor', type=Path)
    cli.add_argument('--blind-pin')
    cli.add_argument('--blind-version', type=int, choices=(1, 2), default=1)
    print(json.dumps(build(**vars(cli.parse_args())), ensure_ascii=False))
