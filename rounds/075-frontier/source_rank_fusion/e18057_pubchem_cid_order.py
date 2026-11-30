"""Freeze a CID and public documentation shortlist from the full strict E18057 pool."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import los_full_fingerprint_rerank as stock
import los_pubchem_full_source_fingerprint as strict
from los_prior_union_order import read_head
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e18057-pubchem-cid-order'
DOC_DATA = 'dmitriigluzdov/casmi26-pubchem-popularity-prior/13'
DOC_LAYOUT = {'pc': 105875489, 'delta_pc': 36303, 'growth_pc': 11177}
ORDERS = ('c34', 'cid', 'formula_round_robin', 'documentation')
BUDGETS = ('top25', 'stock_head20_new5')
NATIVE = 'native_10ppm'
SEAL_FILE = 'e18057_pubchem_cid_order_seal.json'
PREDICTIONS = 'e18057_pubchem_cid_order_predictions.json'
RESULT = 'e18057_pubchem_cid_order_result.json'
ROWS = 'e18057_pubchem_cid_order_rows.csv'
POLICY = (
    'Keep the full strict PubChem source, the existing four route proposals and the original 10 ppm neutral mass '
    'window. Compare the archived global C34 top-100 union with the lowest CID, the lowest CID within each formula '
    'interleaved in frozen formula-prior order, and the largest published ln(1+SID) + ln(1+PMID) at exact representative '
    'CID (ascending CID ties). Candidate CIDs missing from the public documentation arrays receive zero documentation '
    'score. Collapse official identities before retaining at most 100 per order. None of the new arms use fingerprint '
    'scores. The protected arm holds the first 20 stock identities and adds five only if absent from the stock.'
)


def formula_mass(formula, table):
    import math

    groups = re.findall(r'([A-Z][a-z]?)([1-9][0-9]*)?', formula)
    if not groups or ''.join(elem + count for elem, count in groups) != formula:
        raise ValueError(f'Invalid sealed molecular formula {formula}')
    return math.fsum(table.GetMostCommonIsotopeMass(element) * int(count or 1) for element, count in groups)


def documentation(cids):
    import numpy as np

    # October's representative tier CIDs may miss a stereo alias in the November source.
    # Never join across different CIDs and never remove candidates for missing metadata.
    catalog = mounted(DOC_DATA.split('/')[1], 'pc_cid.npy').parent
    unique = np.asarray(sorted(cids), dtype=np.int32)
    lookup = np.full(MAX_CID + 1, -1, dtype=np.int32)
    lookup[unique] = np.arange(len(unique), dtype=np.int32)
    scores = np.zeros(len(unique), dtype=np.float32)
    matched = np.zeros(len(unique), dtype=np.bool_)
    files, observed = {}, {}
    for family, expected in DOC_LAYOUT.items():
        paths = [catalog / f'{family}_{field}.npy' for field in ('cid', 'lsid', 'lpmid')]
        for path in paths:
            files[path.name] = {'bytes': path.stat().st_size, 'sha256': digest(path)}
        source, sid, pmid = (np.load(path, mmap_mode='r', allow_pickle=False) for path in paths)
        if any(arr.shape != (expected,) for arr in (source, sid, pmid)) or source.dtype.kind not in 'iu' or any(
                arr.dtype.kind != 'f' for arr in (sid, pmid)):
            raise ValueError(f'Unexpected documentation array layout in {family}')
        hits = 0
        for start in range(0, expected, 1_000_000):
            block = source[start:start+1_000_000]
            keep = np.flatnonzero((block > 0) & (block <= MAX_CID))
            destinations = lookup[block[keep]]
            present = destinations >= 0
            dest = destinations[present]
            offsets = start + keep[present]
            value = sid[offsets].astype(np.float32) + pmid[offsets].astype(np.float32)
            if not np.isfinite(value).all() or (value < 0).any():
                raise ValueError(f'Invalid observed documentation counts in {family}')
            # Duplicate representatives across snapshot components take the largest recorded documentation value.
            np.maximum.at(scores, dest, value)
            matched[dest] = True
            hits += len(dest)
        observed[family] = hits
    return dict(zip(unique[matched].tolist(), scores[matched].tolist(), strict=True)), dict(
        files=files, family_matches=observed, exact_cid_matches=int(matched.sum()), distinct_source_cids=len(unique),
        positive_documentation=int((scores > 0).sum()))


def unique_head(entries, identify):
    seen, result = set(), []
    for _, literal in entries:
        key = identify(literal)
        if key is None or key in seen:
            continue
        seen.add(key)
        result.append(literal)
        if len(result) == FULL_LIMIT:
            break
    return result


def predict(out, pins):
    from collections import defaultdict
    from heapq import merge
    from itertools import zip_longest
    from math import isfinite
    from time import monotonic

    from rdkit import Chem, RDLogger, rdBase

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Unexpected competition RDKit version')
    ids, _, _, masses, proposals, _ = frozen_inputs(pins)
    source, by_formula, by_literal = read_candidates(pins, proposals)
    stock_slates, stock_pin = original_stock()
    prior = read_head(pins)
    prior_path = mounted(pins['archived_ref'].split('/')[1], ALLFP_SEAL)
    archived = checked(prior_path, pins['archived_pin'])
    existing = checked(prior_path.with_name(ALLFP_PREDICTIONS), archived['rankings_sha256'])
    if (archived['status'] != 'sealed' or archived['inputs'] != {k: pins[k] for k in (
            'strict_ref', 'strict_seal', 'cache_ref', 'cache', 'proposal_ref', 'proposal', 'c34')}
            or archived['source_rows'] != source['output_rows'] or archived['source_file_sha256'] != source['sha256']
            or archived['stock_payload_sha256'] != stock_pin or archived['native_ppm'] != PPM
            or archived['unscoreable_distinct_literals'] != 0 or archived['distinct_literals'] != len(by_literal)
            or set(ids) != set(prior) or set(ids) != set(stock_slates) or set(ids) != set(existing)):
        raise ValueError('Archived C34 and new arms do not use the same strict source, scope, and stock')
    doc, doc_review = documentation(cid for _, cid in by_literal.values())
    table = Chem.GetPeriodicTable()
    theoretical = {formula: formula_mass(formula, table) for formula in by_formula}
    identify = identity_function()
    rows = {}
    for q, mass in zip(ids, masses, strict=True):
        formulas = {f for route in proposals[q].values() for f in route if f in by_formula}
        if any(abs(abs(theoretical[f] - mass) - mass * PPM * 1e-6) <= 1e-8 for f in formulas):
            raise ValueError(f'The theoretical-mass shortcut is ambiguous at the native window edge for {q}')
        viable = {f for f in formulas if within_native(theoretical[f], mass)}
        documented, original = [], []
        for arm in ARMS:
            measured = existing[q][arm][NATIVE]
            # Strict resolution excludes components, charge and explicit isotopes. The sum of native
            # formula masses therefore matches individual exact mass outside the checked rounding band.
            if measured['scoreable'] != sum(len(by_formula[f]) for f in viable.intersection(proposals[q][arm])):
                raise ValueError(f'Native full-pool size differs from archived per-molecule mass for {q} {arm}')
            for row in measured['full_top100']:
                literal, cid, score = (row[k] for k in ('smiles', 'source_ordinal', 'full_score'))
                if (not isfinite(score) or literal not in by_literal or by_literal[literal][1] != cid
                        or by_literal[literal][0] not in viable.intersection(proposals[q][arm])):
                    raise ValueError(f'Unbound archived C34 ranking entry for {q} {arm}')
                original.append((-score, cid, literal))
        ordered_formula = [f for f in prior[q]['arms']['formula'] if f in viable]
        if len(ordered_formula) != len(viable) or set(ordered_formula) != viable:
            raise ValueError(f'Frozen prior does not cover exact native formulas for {q}')
        lists = [by_formula[f] for f in ordered_formula]
        c34 = unique_head(((cid, s) for _, cid, s in sorted(original)), identify)
        cid = unique_head(merge(*lists), identify)
        round_robin = unique_head((row for same_position in zip_longest(*lists) for row in same_position if row), identify)
        for candidates in lists:
            documented.extend(((-doc.get(cid, 0.0), cid), literal) for cid, literal in candidates)
        docs = unique_head(sorted(documented), identify)
        heads = dict(zip(ORDERS, (c34, cid, round_robin, docs), strict=True))
        rows[q] = dict(stock=stock_slates[q], native_source_literals=sum(map(len, lists)),
                       matched_documentation=sum(key[1] in doc for key, _ in documented),
                       arms={arm: dict(head=head, top25=head[:STOCK_LIMIT],
                                       stock_head20_new5=conservative(stock_slates[q], head, identify))
                             for arm, head in heads.items()})
    pin = emit(out / PREDICTIONS, rows)
    seal = dict(status='sealed', cases=len(rows), inputs=pins, policy=POLICY, predictions_sha256=pin,
                source_rows=source['output_rows'], source_sha256=source['sha256'], native_ppm=PPM,
                documentation=doc_review, new_model_requests=0, runtime_seconds=monotonic() - started)
    emit(out / SEAL_FILE, seal)
    print(json.dumps(dict(cases=len(rows), documentation=doc_review, seconds=seal['runtime_seconds'])), flush=True)


def score_rows(rows, field):
    ranks = [row[field] for row in rows]
    return dict(mrr25=sum(1 / rank for rank in ranks if 0 < rank <= 25) / len(ranks),
                recall100=sum(bool(rank) for rank in ranks), top1=ranks.count(1),
                top5=sum(0 < rank <= 5 for rank in ranks), top25=sum(0 < rank <= 25 for rank in ranks))


def grade(out, pins):
    import csv

    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    seal_path = mounted(pins['predict_ref'].split('/')[1], SEAL_FILE)
    sealed = checked(seal_path, pins['predict_pin'])
    data = checked(seal_path.with_name(PREDICTIONS), sealed['predictions_sha256'])
    table_path = mounted(pins['label_ref'].split('/')[1], 'labels.parquet')
    if (sealed['status'] != 'sealed' or sealed['cases'] != CASES or sealed['native_ppm'] != PPM
            or sealed['new_model_requests'] != 0 or sealed['policy'] != POLICY
            or sealed['inputs'] != pins['blind_inputs'] or digest(table_path) != pins['labels']):
        raise ValueError('Different fixed blind prediction or independent labels')
    labels = pq.read_table(table_path, columns=['molecule_id', 'truth_smiles', 'truth_key', 'generic_murcko']).to_pylist()
    if (len(labels) != len(data) or set(data) != {row['molecule_id'] for row in labels}
            or len({row['generic_murcko'] for row in labels}) != CASES):
        raise ValueError('E180 unique query and scaffold roster changed')

    upper = {}
    if 'upper_ref' in pins:
        upper_path = mounted(pins['upper_ref'].split('/')[1], ALLFP_RESULT)
        full_grade = checked(upper_path, pins['upper_pin'])
        full_rows = upper_path.with_name(ALLFP_ROWS)
        if (full_grade['status'] != 'scored' or full_grade['cases'] != CASES
                or full_grade['inputs']['predict_seal'] != sealed['inputs']['archived_pin']
                or full_grade['labels_sha256'] != pins['labels'] or full_grade['rows_sha256'] != digest(full_rows)):
            raise ValueError('The strict source upper bound is not the independently graded archived C34 pool')
        with full_rows.open(newline='') as stream:
            upper = {row['molecule_id']: any(int(row[f'{arm}__{NATIVE}__strict_candidate_present']) for arm in ARMS)
                     for row in csv.DictReader(stream)}
        if upper.keys() != data.keys():
            raise ValueError('The strict source upper-bound roster differs')

    rows = []
    for label in sorted(labels, key=lambda row: row['molecule_id']):
        q = label['molecule_id']
        key = identify(label['truth_smiles'])
        if key is None or key[0] != label['truth_key']:
            raise ValueError('Label does not match its frozen metric identity')
        case = data[q]
        stock_slate, arms = case['stock'], case['arms']
        if set(arms) != set(ORDERS):
            raise ValueError('Candidate arms differ from blind protocol')
        row = dict(molecule_id=q, stock_rank=first_rank(stock_slate, key, identify),
                   native_source_literals=case['native_source_literals'], matched_documentation=case['matched_documentation'])
        if q in upper:
            row['strict_native_candidate_present'] = upper[q]
        for arm in ORDERS:
            group = arms[arm]
            head = group['head']
            keys = {identify(s) for s in head}
            if (len(head) > FULL_LIMIT or len(keys) != len(head) or None in keys or group['top25'] != head[:STOCK_LIMIT]
                    or group['stock_head20_new5'] != conservative(stock_slate, head, identify)):
                raise ValueError(f'Candidate identity or slot accounting changed for {q} {arm}')
            for budget in ('head', *BUDGETS):
                row[f'{arm}__{budget}'] = first_rank(group[budget], key, identify)
        rows.append(row)
    misses = [row for row in rows if not row['stock_rank']]
    if len(misses) != 56:
        raise ValueError('The reference original stock one-hit should reproduce')

    def groups(items):
        rng = np.random.default_rng(18057)
        bootstrap = rng.integers(len(items), size=(4000, len(items)))
        control = score_rows(items, 'stock_rank')
        summary = dict(cases=len(items), original=control, arms={})
        if upper:
            summary['strict_native_coverage'] = sum(r['strict_native_candidate_present'] for r in items)
        for arm in ORDERS:
            summary['arms'][arm] = result = {'head': score_rows(items, f'{arm}__head')}
            for budget in BUDGETS:
                field, baseline = f'{arm}__{budget}', f'c34__{budget}'
                result[budget] = metric = score_rows(items, field)
                paired = np.array([(1 / r[field] if r[field] else 0.0) -
                                   (1 / r[baseline] if r[baseline] else 0.0) for r in items])
                metric.update(delta_vs_c34=float(paired.mean()),
                              paired_ci95=np.quantile(paired[bootstrap].mean(axis=1), [.025, .975]).tolist(),
                              gained=sum(bool(r[field]) and not r[baseline] for r in items),
                              lost=sum(bool(r[baseline]) and not r[field] for r in items))
        return summary

    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', cases=len(rows), inputs=pins, prediction_seal_sha256=pins['predict_pin'],
                  rows_sha256=digest(table), groups={'all': groups(rows), 'stock_misses': groups(misses)})
    emit(out / RESULT, result)
    print(json.dumps(result['groups']['all']), flush=True)


def build(stage, out, predict_ref=None, predict_pin=None):
    def load(name, date='2026-11-28'):
        return json.loads((REFS / f'075-{name}-{date}.json').read_bytes())

    archived = load('e18057-pubchem-full-source-fingerprint', '2026-11-29')
    head = load('e18057-complete-formula-head')
    proposal = load('e180-los-blind-formula-prefix')
    original = load('0511-e18057-confirmation')
    if (archived['prediction']['status'] != 'sealed' or head['prediction_status'] != 'COMPLETE'
            or proposal['proposal_status'] != 'COMPLETE' or original['gpu']['status'] != 'COMPLETE'):
        raise ValueError('Required existing blind archives are unavailable')
    blind = dict(archived['prediction']['inputs'], archived_ref=archived['predict_ref'],
                 archived_pin=archived['prediction_pin'], head=head['prediction'],
                 head_pin=head['prediction_seal_sha256'], proposal_pin=proposal['proposal_seal_sha256'],
                 documentation_ref=DOC_DATA)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    datasets = [common['WHEEL'] + '/1']
    if stage == 'predict':
        if predict_ref or predict_pin:
            raise ValueError('No downstream scores or labels enter the prediction package')
        pins = blind
        mounts = [blind[key] for key in ('strict_ref', 'cache_ref', 'proposal_ref', 'archived_ref', 'head')]
        mounts.append(stock.C34)
        datasets.append(DOC_DATA)
        methods = [strict.DigestReader, stock.frozen_inputs, strict.read_candidates, stock.original_stock,
                   stock.within_native, stock.conservative, read_head, formula_mass, documentation, unique_head, predict]
    else:
        if (not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', predict_ref or '')
                or not re.fullmatch(r'[0-9a-f]{64}', predict_pin or '')):
            raise ValueError('Exact prediction version and digest are required')
        pins = dict(predict_ref=predict_ref, predict_pin=predict_pin, blind_inputs=blind,
                    label_ref=original['selection'], labels=original['labels_sha256'])
        mounts = [predict_ref, pins['label_ref']]
        grade_pin = archived.get('grade_pin') or archived.get('result_pin') or archived.get('grade_output_sha256')
        if (archived.get('status') in ('VERIFIED', 'SCORED') and archived.get('grade_ref')
                and re.fullmatch(r'[0-9a-f]{64}', grade_pin or '')):
            pins.update(upper_ref=archived['grade_ref'], upper_pin=grade_pin)
            mounts.append(archived['grade_ref'])
        methods = [stock.first_rank, stock.conservative, score_rows, grade]
    fixed = {name: globals()[name] for name in ('DOC_DATA', 'DOC_LAYOUT', 'ORDERS', 'BUDGETS', 'NATIVE', 'SEAL_FILE',
                                               'PREDICTIONS', 'RESULT', 'ROWS', 'POLICY')}
    fixed.update({name: getattr(stock, name) for name in ('C34', 'C34_SEAL', 'QUERY_MANIFEST', 'QUERY_PIN', 'ARRAY',
                  'BIT_PIN', 'N_BITS', 'SEAL', 'E180_PINS', 'PROPOSAL_FILE', 'PROPOSAL_SEAL', 'CASES', 'ARMS',
                  'VIEWS', 'FULL_LIMIT', 'STOCK_LIMIT', 'STOCK_HEAD', 'PPM', 'STOCK_FILE')})
    fixed.update({name: getattr(strict, name) for name in ('CORPUS_SHA', 'MAX_CID', 'SOURCE_ROWS', 'HEADER',
                                                               'MAX_ROW_BYTES', 'OUTPUT', 'STRICT_SEAL_FILE')})
    fixed.update(ALLFP_SEAL=strict.PREDICTION_SEAL, ALLFP_PREDICTIONS=strict.PREDICTIONS,
                 ALLFP_RESULT=strict.RESULT, ALLFP_ROWS=strict.ROWS)
    helpers = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ['checked', 'mounted', 'digest', 'emit'])
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function'])
    imports = ('import io, json, re, subprocess, sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
               'from hashlib import sha256\nfrom pathlib import Path\ninputs = Path("/kaggle/input")\n'
               'out = Path("/kaggle/working")')
    code = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k} = {v!r}' for k, v in fixed.items()),
                        helpers, identity, *(getsource(fn) for fn in methods), f'{stage}(out, {pins!r})')) + '\n'
    slug = SLUG + ('-score' if stage == 'grade' else '')
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts, competition_sources=[],
                dataset_sources=datasets, docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(code.encode()).hexdigest(), mounts=mounts,
                artifacts=[SEAL_FILE, PREDICTIONS] if stage == 'predict' else [RESULT, ROWS])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--predict-ref')
    parser.add_argument('--predict-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
