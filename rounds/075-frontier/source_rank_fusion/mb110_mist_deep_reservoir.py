"""Measure whether the isolated MIST posterior recovers deep same-formula C34 identities."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_maxsim_deep_recall as pool
import mb110_maxsim_deep_grade as known
import mb110_v80_deep_c34_score as archive
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-mb110-mist-deep-reservoir'
BLIND_REF = f'jiyujia/{SLUG}/1'
SEAL = 'mb110_mist_deep_seal.json'
ORDERS = 'mb110_mist_deep_orders.json'
RESULT = 'mb110_mist_deep_grade.json'
PREDICTION_VIEWS = ('measured', 'shifted', 'matched_wrong')
BASE_ARMS = ('c34', 'measured', 'fusion', 'permuted', 'shifted')
TOP = 100
SLOTS = (6, 25)
POLICY = ('Use the same authenticated C34 reservoir and the first blind formula in every arm. '
          'Compare authentic C34 order, MIST soft Tanimoto, and equal reciprocal-rank fusion with constant 60. '
          'Apply the same fusion to the shifted and density-preserving bit-permuted controls, and, where '
          'available, strict matched wrong spectra. Preserve the first five terminal places and strong-library '
          'guards. Offer at most one identity beyond original C34 rank 100 absent from the terminal roster. '
          'Join labels only in the independent scoring kernel.')


def posterior_inputs():
    pre = json.loads(checked(file_for(inputs, PINS['posterior_ref'], 'diffms_mb110_mist_posteriors.json'),
                             PINS['posterior_sha256']))
    eligible_path = file_for(inputs, PINS['eligible_ref'], 'diffms_mb110_mist_eligible.json')
    eligible = json.loads(checked(eligible_path, PINS['eligible_sha256']))
    if (pre['labels_mounted'] or pre['cases'] != 53 or pre['fingerprint_bits'] != 4096
            or pre['posteriors_sha256'] != PINS['npz_sha256'] or pre['mist_sha256'] != PINS['model_sha256']
            or pre['eligible_sha256'] != PINS['eligible_sha256']):
        raise ValueError('Expected the exact isolated real-spectrum posterior')
    path = file_for(inputs, PINS['posterior_ref'], 'diffms_mb110_mist_posteriors.npz')
    with np.load(BytesIO(checked(path, PINS['npz_sha256'])), allow_pickle=False) as data:
        mids, formulas = data['mids'].tolist(), data['formulas'].tolist()
        values = {v: data[v].copy() for v in PREDICTION_VIEWS}
        counts = {v: data[f'{v}_fragments'].tolist() for v in PREDICTION_VIEWS}
    if (mids != sorted(eligible) or len(mids) != 53 or len(set(mids)) != 53
            or len(formulas) != len(mids) or not all(formulas)):
        raise ValueError('The corrected MIST isolation roster changed')
    rows = {mid: {} for mid in mids}
    for view in PREDICTION_VIEWS:
        if values[view].shape != (53, 4096) or values[view].dtype != np.float32 or len(counts[view]) != 53:
            raise ValueError('Invalid MIST posterior dimensions')
        seen = 0
        for mid, vector, count in zip(mids, values[view], counts[view], strict=True):
            if count == -1 and view == 'matched_wrong' and np.isnan(vector).all():
                continue
            if count < 0 or not (np.isfinite(vector).all() and (vector >= 0).all() and (vector <= 1).all()):
                raise ValueError('Unexpected non-probabilistic fingerprint')
            seen += 1
            if count:
                rows[mid][view] = vector
        if seen != pre['available_cases'][view]:
            raise ValueError('Posterior coverage differs from the original seal')
    return dict(zip(mids, formulas, strict=True)), rows


def rank_candidates(fingerprints, ranks, views):
    def order(scores):
        return np.lexsort((ranks, -scores))

    reference = 1. / (60 + np.arange(1, len(ranks) + 1))
    cardinality = fingerprints.sum(axis=1)
    arms = {'c34': ranks.tolist()}
    for view, vector in views.items():
        overlap = fingerprints @ vector
        similarity = overlap / np.maximum(1e-12, cardinality + vector.sum() - overlap)
        by_similarity = order(similarity)
        ordinal = np.empty(len(ranks), dtype=int)
        ordinal[by_similarity] = np.arange(1, len(ranks) + 1)
        if view == 'measured':
            arms['measured'] = ranks[by_similarity].tolist()
        fused = order(reference + 1. / (60 + ordinal))
        arms['fusion' if view == 'measured' else view] = ranks[fused].tolist()
    return arms


def predict():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

    require_blind(inputs)
    RDLogger.DisableLog('rdApp.*')
    started = monotonic()
    formulas, posterior = posterior_inputs()
    manifest, table = read_reservoir(inputs, PINS['pool_ref'], PINS['pool_sha256'])
    if manifest['output']['sha256'] != PINS['pool_rows_sha256']:
        raise ValueError('Original normalized C34 candidate bytes changed')
    path = file_for(inputs, BASE_REF, 'koushik_stock.csv')
    stock = original_slates(checked(path, BASE_STOCK_PIN))
    provenance = json.loads(checked(path.with_name('final_top5_c41_provenance.json'), PINS['provenance_sha256']))
    strengths = provenance['library']
    if not set(formulas) <= stock.keys() or strengths.keys() != stock.keys():
        raise ValueError('Expected original terminal and library-strength rosters')
    identify = identity_function()
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    permutation = np.random.default_rng(20261201).permutation(4096)
    per_case = {mid: dict(arms={}, proposals={}, scoreable=0, supported_views=sorted(posterior[mid]))
                for mid in formulas}
    expected = {mid: result['normalized'] for mid, result in manifest['counts'].items()}
    census = Counter()
    for mid, data in cases_from_row_groups(table, expected, FIELDS):
        if mid not in formulas:
            continue
        census['with_reservoir'] += 1
        old = {identity_key(identify(s)) for s in stock[mid]}
        ranks, fingerprints, keys = [], [], {}
        for rank, literal, key in zip(data['rank'], data['smiles'], data['identity'], strict=True):
            mol = Chem.MolFromSmiles(literal)
            if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
                    or rdMolDescriptors.CalcMolFormula(mol) != formulas[mid]):
                continue
            Chem.RemoveStereochemistry(mol)
            ranks.append(rank)
            fingerprints.append(generator.GetFingerprintAsNumPy(mol))
            keys[rank] = key
        if not ranks:
            continue
        if len(set(keys.values())) != len(ranks):
            raise ValueError('Duplicate normalized proposal identity')
        views = dict(posterior[mid])
        if 'measured' in views:
            views['permuted'] = views['measured'][permutation]
        matrix = np.stack(fingerprints).astype(np.float32)
        orders = rank_candidates(matrix, np.asarray(ranks), views)
        guarded = np.isfinite(strengths[mid]) and strengths[mid] < .825
        proposals = {arm: next((r for r in order if r > TOP and keys[r] not in old), None)
                     for arm, order in orders.items()} if guarded else {}
        record = per_case[mid]
        record.update(arms={arm: order[:TOP] for arm, order in orders.items()},
                      proposals=proposals, scoreable=len(ranks))
        census.update(with_same_formula_pool=1, same_formula_rows=len(ranks),
                      guarded=bool(guarded), measured_actions=proposals.get('fusion') is not None)
    raw = (json.dumps(per_case, sort_keys=True, separators=(',', ':')) + '\n').encode()
    (out / ORDERS).write_bytes(raw)
    result = dict(status='sealed', formula_only=True, no_labels=True, policy=POLICY, pins=PINS,
                  cases=len(formulas), counters=dict(census), ground_truth_read=False,
                  competition_submission=False, orders_sha256=sha256(raw).hexdigest(),
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  elapsed_seconds=monotonic() - started)
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)


def score_group(rows, arms):
    if not rows:
        return {'cases': 0}
    result = {'cases': len(rows), 'retrieval': {}, 'terminal': {}, 'controls': {}}
    for arm in arms:
        values = [row['retrieval'][arm] for row in rows]
        result['retrieval'][arm] = {f'top{k}': sum(0 < x <= k for x in values) for k in (1, 5, 25, TOP)}
        for slot in SLOTS:
            key = f'{arm}_at{slot}'
            stats = summary(rows, key, 'stock')
            for level in stats['cutoffs'].values():
                level.update(gained=len(level['gained']), lost=len(level['lost']))
            result['terminal'][key] = stats
    result['stock_mrr25'] = sum(1. / r['stock'] for r in rows if r['stock']) / len(rows)
    for alternative in [v for v in arms if v not in ('fusion', 'measured')]:
        for slot in SLOTS:
            stats = summary(rows, f'fusion_at{slot}', f'{alternative}_at{slot}')
            for level in stats['cutoffs'].values():
                level.update(gained=len(level['gained']), lost=len(level['lost']))
            result['controls'][f'fusion_vs_{alternative}_at{slot}'] = stats
    return result


def evaluate():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, BLIND_PIN))
    if (seal['status'] != 'sealed' or not seal['no_labels'] or seal['ground_truth_read']
            or seal['policy'] != POLICY or seal['pins'] != PINS or seal['cases'] != 53
            or seal['runtime_sha256'] != BLIND_CODE):
        raise ValueError('Expected the exact previously sealed blind run')
    ledger = json.loads(checked(path.with_name(ORDERS), seal['orders_sha256']))
    if len(ledger) != 53:
        raise ValueError('Changed detached ledger roster')
    posterior = file_for(inputs, PINS['posterior_ref'], 'diffms_mb110_mist_posteriors.npz')
    with np.load(BytesIO(checked(posterior, PINS['npz_sha256'])), allow_pickle=False) as data:
        formulas = dict(zip(data['mids'].tolist(), data['formulas'].tolist(), strict=True))
    if formulas.keys() != ledger.keys():
        raise ValueError('The frozen formula and detached prediction rosters differ')
    truths, _ = grade_truths(inputs)
    manifest, table = read_reservoir(inputs, PINS['pool_ref'], PINS['pool_sha256'])
    pool_rows = {}
    expected = {mid: result['normalized'] for mid, result in manifest['counts'].items()}
    for mid, data in cases_from_row_groups(table, expected, ('molecule_id', 'rank', 'identity')):
        if mid in ledger:
            pool_rows[mid] = dict(zip(data['rank'], data['identity'], strict=True))
    result_rows = []
    for mid, record in ledger.items():
        truth, original, label = truths[mid]
        original = [bytes.fromhex(k) for k in original]
        stock_rank = original.index(truth) + 1 if truth in original else 0
        rows = pool_rows.get(mid, {})
        truth_author = next((rank for rank, key in rows.items() if key == truth), 0)
        one = dict(molecule_id=mid, scaffold=label['scaffold'] or mid, stock=stock_rank, retrieval={},
                   author_rank=truth_author,
                   formula_hit=CalcMolFormula(Chem.MolFromSmiles(label['truth_smiles'])) == formulas[mid],
                   has_measured='measured' in record['supported_views'],
                   has_shifted='shifted' in record['supported_views'], has_wrong='matched_wrong' in record['supported_views'])
        if set(record['arms']) - set((*BASE_ARMS, 'matched_wrong')) or set(record['proposals']) - record['arms'].keys():
            raise ValueError('Unknown score or proposal family')
        for arm in (*BASE_ARMS, 'matched_wrong'):
            top = record['arms'].get(arm, [])
            if (arm in record['arms'] and len(top) != min(TOP, record['scoreable'])
                    or len(set(top)) != len(top) or any(rank not in rows for rank in top)):
                raise ValueError('Invalid or unmatched original rank provenance')
            one['retrieval'][arm] = top.index(truth_author) + 1 if truth_author in top else 0
            proposal = record['proposals'].get(arm)
            if proposal is not None and (proposal not in rows or proposal <= TOP or rows[proposal] in original):
                raise ValueError('Proposal violates the guarded deep novelty check')
            for slot in SLOTS:
                ordered = original if proposal is None else [*original[:slot - 1], rows[proposal], *original[slot - 1:-1]]
                one[f'{arm}_at{slot}'] = ordered.index(truth) + 1 if truth in ordered else 0
        result_rows.append(one)
    groups = {
        'all': (result_rows, BASE_ARMS),
        'original_stock_misses': ([r for r in result_rows if not r['stock']], BASE_ARMS),
        'real_and_shifted': ([r for r in result_rows if r['has_measured'] and r['has_shifted']], BASE_ARMS),
        'strict_wrong': ([r for r in result_rows if r['has_measured'] and r['has_wrong']],
                         (*BASE_ARMS, 'matched_wrong')),
    }
    stock_misses = groups['original_stock_misses'][0]
    report = dict(status='scored', no_individual_rows=True, competition_submission=False, cases=len(result_rows),
                  blind_sha256=BLIND_PIN, blind_census=seal['counters'],
                  stock_misses_with_deep_truth=sum(r['author_rank'] > TOP for r in stock_misses),
                  stock_misses_with_formula_and_deep_truth=sum(r['formula_hit'] and r['author_rank'] > TOP
                                                              for r in stock_misses),
                  metrics={key: score_group(*value) for key, value in groups.items()})
    (out / RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v['cases'] for k, v in report['metrics'].items()}), flush=True)


def verified_pins():
    normalized = json.loads((REFS / '075-jiyujia-mb110-c34-normalized-reservoir-2026-11-30.json').read_bytes())
    model = json.loads((REFS / '075-diffms-v3-public-assets-2026-12-01.json').read_bytes())['mist_exposure']
    posterior = json.loads((REFS / '075-mb110-msgpt-likelihood-2026-12-01.json').read_bytes())['posterior']
    if (normalized['status'] != 'VERIFIED_NORMALIZED' or normalized['kaggle_status'] != 'COMPLETE'
            or model['posterior_status'] != 'COMPLETE' or model['isolated_overlap_status'] != 'COMPLETE'
            or model['eligible'] != 53 or model['posterior_receipt_sha256'] != posterior['seal_sha256']):
        raise ValueError('The original reservoir and held spectrum posterior must both be verified')
    return dict(pool_ref=normalized['ref'], pool_sha256=normalized['aggregate_sha256'],
                pool_rows_sha256=normalized['result']['output']['sha256'], posterior_ref=posterior['ref'],
                posterior_sha256=posterior['seal_sha256'], eligible_ref=model['isolated_overlap_run'],
                eligible_sha256=model['eligible_sha256'], npz_sha256=model['posteriors_sha256'],
                model_sha256=posterior['result']['mist_sha256'],
                provenance_sha256='9c688b6f3e10297cf17687f92d7f0fb5a2f542b8e8f7e6d591450946804fee05')


def build(stage, out, blind_pin=None, blind_code=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in (
        'BLIND_REF', 'SEAL', 'ORDERS', 'RESULT', 'PREDICTION_VIEWS', 'BASE_ARMS', 'TOP', 'SLOTS', 'POLICY',
    )}
    constants.update({key: getattr(archive, key) for key in (
        'BASE_REF', 'BASE_STOCK_PIN', 'CASES', 'LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'SOURCES',
    )})
    constants.update({key: getattr(pool, key) for key in ('PREP_FILE', 'PREP_SEAL', 'LIMIT', 'SCANS', 'FIELDS')})
    pins = verified_pins()
    constants.update(PINS=pins)
    mounts = [pins['pool_ref'], archive.BASE_REF]
    if stage == 'blind':
        mounts.extend((pins['posterior_ref'], pins['eligible_ref']))
        stage_logic = (*map(getsource, (pool.require_blind, posterior_inputs, rank_candidates, predict)), 'predict()')
        slug = SLUG
    else:
        if any(not re.fullmatch('[0-9a-f]{64}', value or '') for value in (blind_pin, blind_code)):
            raise ValueError('Pin the exact completed blind seal and code digests')
        mounts.extend((BLIND_REF, archive.LABEL_REF, pins['posterior_ref']))
        constants.update(BLIND_PIN=blind_pin, BLIND_CODE=blind_code, CONTROL=archive.frozen_control())
        stage_logic = (
            functions(HERE / 'npx_head_protection.py', ('summary',)),
            *map(getsource, (archive.label_data, known.grade_truths, score_group, evaluate)), 'evaluate()',
        )
        slug = SLUG + '-grade'
    code = '\n\n'.join((
        'import csv,json,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'from io import BytesIO,StringIO\nfrom pathlib import Path\nfrom time import monotonic\n'
        "os.environ['OPENBLAS_NUM_THREADS']='1'\nimport numpy as np\nimport pyarrow.parquet as pq\n"
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *map(getsource, (pool.checked_parquet, pool.identity_key, pool.cases_from_row_groups, pool.read_reservoir)),
        *stage_logic,
    )) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(stage=stage, device='CPU',
                         output=SEAL if stage == 'blind' else RESULT))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--blind-code')
    print(json.dumps(build(**vars(parser.parse_args()))))
