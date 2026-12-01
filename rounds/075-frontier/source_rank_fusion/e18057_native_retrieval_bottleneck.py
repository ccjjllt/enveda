"""Attribute mode-specific headroom across the frozen E18057 retrieval stages."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e18057-native-retrieval-gap'
RESULT = 'e18057_native_retrieval_gap.json'
CASES = 57
TERMINAL_ROUTES = ('c45', 'c53', 'outer_v2', 'pre_apex', 'pre_vt', 'raw_pc', 'pc', 'prefusion', 'engine2')
SOURCE_ROUTES = ('catalog_top5', 'fiddle_top5', 'c34_mass_top5')
CONTROL_ROUTE = 'shifted_fiddle_top5'
FORMULA_ROUTES = ('catalog', 'fiddle', 'c34', 'formula', 'spectral')
ATTRIBUTION = ('other_archived_top25', 'full_source_top25', 'full_source_rank26_100',
               'strict_source_below_top100', 'formula_source_outside_native_mass', 'legacy_formula_without_structure',
               'expanded_formula_only', 'formula_not_reached')
POLICY = ('Grade-only crosswalk of four independently sealed score exports for the same 57 source-held '
          'nonprotonated identities. Group by the original prospectively assigned observed adduct. '
          'Only real formula arms enter the strict source union. A structure below Top100 may be available through '
          'any one of the original exact candidate windows, never a new reranking result. Oracle scores assume truth '
          'is known at scoring time and do not fit or predict an action. No structures, truth labels or individual '
          'ranks are exported. These fixed cohorts cannot estimate competition composition or public improvement.')


def bound_bytes(inputs, ref, filename, pin):
    source = ref.split('/')[1].lower()
    path, = (p for p in inputs.rglob(filename) if source in {part.lower() for part in p.parts})
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Changed detached export: {filename}')
    return raw


def read_rows(inputs, source):
    ref, filename, pin = source
    rows = list(csv.DictReader(StringIO(bound_bytes(inputs, ref, filename, pin).decode())))
    indexed = {row['molecule_id']: row for row in rows}
    if len(rows) != len(indexed) or len(rows) != CASES or '' in indexed:
        raise ValueError(f'Unexpected query roster: {filename}')
    return indexed


def branch_rank(value, cap):
    rank = int(value)
    if not 0 <= rank <= cap:
        raise ValueError(f'Rank outside the sealed budget <= {cap}')
    return rank


def first_rank(ranks):
    return min((rank for rank in ranks if rank), default=0)


def source_route(row, route):
    def read_view(view):
        stem = f'{route}__{view}__'
        present = bool(branch_rank(row[stem + 'strict_candidate_present'], 1))
        rank = branch_rank(row[stem + 'full_top100_rank'], 100)
        top25 = branch_rank(row[stem + 'lots_top25_rank'], 25)
        if (rank > 0 and not present) or top25 != (rank if rank <= 25 else 0):
            raise ValueError('Detached structural rank and source membership disagree')
        return present, rank

    relaxed, _ = read_view('formula')
    native, native_rank = read_view('native_10ppm')
    if native and not relaxed:
        raise ValueError('The strict match is absent from the wider formula window')
    return dict(formula=branch_rank(row[route + '_formula_rank'], 5) > 0, relaxed=relaxed,
                strict=native, rank=native_rank)


def ceiling_metric(rows, item):
    rank = [row[item] for row in rows]
    return {f'top{k}': sum(0 < r <= k for r in rank) for k in (1, 5, 25, 100)} | {
        'mrr25': sum(1 / r for r in rank if 0 < r <= 25) / len(rank)}


def summarize(rows):
    misses = [row for row in rows if not row['stock']]
    stages = {key: ceiling_metric(rows, key) for key in ('stock', 'stock_top5_oracle', 'archived_best_rank',
               'archived_top1_oracle', 'source_best_rank', 'strict_top1_oracle')}
    counts = dict.fromkeys(ATTRIBUTION, 0)
    for row in misses:
        counts[row['gap']] += 1
    if sum(counts.values()) != len(misses):
        raise ValueError('Attribution is not exhaustive')
    coverage = {key: sum(row[key] for row in misses) for key in ('legacy_formula', 'expanded_formula',
                'wrong_spectrum_formula', 'strict_present', 'rounded_formula_present', 'shifted_strict')}
    coverage['best_strict_top100'] = sum(bool(row['source_best_rank']) for row in misses)
    coverage['best_strict_top25'] = sum(0 < row['source_best_rank'] <= 25 for row in misses)
    coverage['new_tail25_oracle_delta'] = coverage['strict_present'] / (len(rows) * 25)
    per_route = {route: {key: sum(row['routes'][route][key] for row in misses) for key in ('formula', 'relaxed', 'strict')}
                 | {'top100': sum(bool(row['routes'][route]['rank']) for row in misses)}
                 for route in (*SOURCE_ROUTES, CONTROL_ROUTE)}
    return dict(cases=len(rows), stock_misses=len(misses), stage_metrics=stages,
                stock_miss_coverage=coverage, stock_miss_first_bottleneck=counts, source_routes=per_route)


def grade(inputs, out, pins, stock_metric, expected_primary):
    prior, formula, source, acquisition = (read_rows(inputs, pins[key])
                                           for key in ('terminal', 'formula', 'full_source', 'acquisition'))
    if not (prior.keys() == formula.keys() == source.keys() == acquisition.keys()):
        raise ValueError('Detached score rosters disagree')
    rows = []
    for mid, old in prior.items():
        forms, raw_source, original_acquisition = formula[mid], source[mid], acquisition[mid]
        stock = branch_rank(old['stock'], 25)
        if any(stock != branch_rank(cell, 25) for cell in (forms['stock_rank'], raw_source['stock_rank'],
                                                            original_acquisition['stock'])):
            raise ValueError('Stock did not reproduce across all four independent scores')
        adduct = original_acquisition['primary_adduct']
        if adduct not in original_acquisition['observed'].split('|'):
            raise ValueError('Original assigned adduct is unobserved')
        routes = {route: source_route(raw_source, route) for route in (*SOURCE_ROUTES, CONTROL_ROUTE)}
        original = [routes[route] for route in SOURCE_ROUTES]
        strict = any(view['strict'] for view in original)
        relaxed = any(view['relaxed'] for view in original)
        legacy_formula = any(view['formula'] for view in original)
        expanded_formula = legacy_formula or any(int(forms[key]) > 0 for key in FORMULA_ROUTES)
        archive = first_rank([stock, *(branch_rank(old[name], 25) for name in TERMINAL_ROUTES)])
        source_rank = first_rank([view['rank'] for view in original])
        flags = (archive > 0, 0 < source_rank <= 25, 25 < source_rank <= 100, strict, relaxed,
                 legacy_formula, expanded_formula, True)
        gap = next(name for name, flag in zip(ATTRIBUTION, flags, strict=True) if flag)
        rows.append(dict(adduct=adduct, formula_dominant=forms['primary_adduct'], stock=stock,
                         stock_top5_oracle=1 if 0 < stock <= 5 else stock, archived_best_rank=archive,
                         archived_top1_oracle=int(bool(archive)), source_best_rank=source_rank,
                         strict_top1_oracle=int(bool(archive) or strict), gap=gap,
                         legacy_formula=legacy_formula, expanded_formula=expanded_formula,
                         wrong_spectrum_formula=int(forms['wrong_spectrum']) > 0, strict_present=strict,
                         rounded_formula_present=relaxed, shifted_strict=routes[CONTROL_ROUTE]['strict'], routes=routes))
    if Counter(row['adduct'] for row in rows) != expected_primary:
        raise ValueError('Frozen primary adduct groups changed')
    by_adduct = {ion: summarize([row for row in rows if row['adduct'] == ion]) for ion in sorted(expected_primary)}
    report = dict(status='scored', cases=CASES, policy=POLICY, pins=pins, aggregate=summarize(rows),
                  by_primary_adduct=by_adduct, no_individual_rows=True, new_model_requests=0,
                  formula_adduct_matches_assigned=sum(row['adduct'] == row['formula_dominant'] for row in rows),
                  competition_submission=False)
    if report['aggregate']['stage_metrics']['stock']['mrr25'] != stock_metric:
        raise ValueError('Historical terminal MRR did not reproduce')
    raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw)
    print(json.dumps(dict(cases=CASES, result_sha256=sha256(raw).hexdigest())), flush=True)


def build(out, version):
    def receipt(name, date):
        return json.loads((REFERENCES / f'075-{name}-{date}.json').read_bytes())

    prior = receipt('e18057-real-stage-replay', '2026-11-28')
    formula = receipt('e18057-complete-formula-head', '2026-11-28')
    source = receipt('e18057-pubchem-full-source-fingerprint', '2026-11-29')
    stock = receipt('0511-e18057-confirmation', '2026-11-28')
    if (any(doc['result']['status'] != 'scored' for doc in (prior, formula, source))
            or prior['result']['labels_sha256'] != source['result']['labels_sha256']
            or prior['result']['labels_sha256'] != formula['result']['inputs']['labels_pin']
            or prior['result']['labels_sha256'] != stock['result']['labels_sha256']
            or formula['result']['cases'] != source['result']['cases'] or source['result']['cases'] != CASES):
        raise ValueError('Missing independently scored input receipts')
    pins = dict(terminal=(prior['ref'], 'real_stage_rows.csv', prior['result']['per_query_sha256']),
                formula=(formula['grade'], 'complete_formula_rows.csv', formula['result']['rows_sha256']),
                full_source=(source['score_ref'], 'e18057_pubchem_allfp_rows.csv', source['result']['rows_sha256']),
                acquisition=(stock['score']['ref'], 'e180_confirm_rows.csv', stock['result']['per_query_sha256']))
    if any(not re.fullmatch(r'jiyujia/[^/]+/[1-9][0-9]*', ref) or not re.fullmatch(r'[0-9a-f]{64}', pin)
           for ref, _, pin in pins.values()):
        raise ValueError('Unexpected exact predecessor refs or hashes')
    primary = {key.split('/', 1)[1]: item['stock_vs_before_vt']['queries'] for key, item in stock['result']['groups'].items()
               if key.startswith('primary/')}
    if sum(primary.values()) != CASES:
        raise ValueError('Unexpected original primary adduct coverage')
    names = ('CASES', 'TERMINAL_ROUTES', 'SOURCE_ROUTES', 'CONTROL_ROUTE', 'FORMULA_ROUTES',
             'ATTRIBUTION', 'POLICY', 'RESULT')
    runtime = '\n\n'.join((
        'import csv,json\nfrom collections import Counter\nfrom hashlib import sha256\nfrom io import StringIO\nfrom pathlib import Path',
        '\n'.join(f'{key} = {globals()[key]!r}' for key in names),
        *(getsource(fn) for fn in (bound_bytes, read_rows, branch_rank, first_rank, source_route,
                                    ceiling_metric, summarize, grade)),
        f'grade(Path("/kaggle/input"), Path("/kaggle/working"), {pins!r}, '
        f'{prior["result"]["stage_metrics"]["stock"]["mrr25"]!r}, {primary!r})')) + '\n'
    compile(runtime, SLUG, 'exec')
    image = run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE']
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[], kernel_sources=[ref for ref, _, _ in pins.values()], docker_image=image)
    return write_package(out, meta, runtime.encode(), dict(observer_output=RESULT, inputs=pins), version=version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--version', type=int, choices=(2,), default=2)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.version)))
