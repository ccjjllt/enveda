"""Replay two same-adduct reference banks before ranking gates, with detached truth."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import riken64_cross_adduct_reference as cross
import riken_v80_msg_terminal as msg
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-riken64-h-reference-gap'
GAP_BLIND = f'zhuating/{SLUG}/1'
GAP_SEAL = 'riken64_h_reference_gap_seal.json'
GAP_ORDERS = 'riken64_h_reference_gap_orders.json'
GAP_RESULT = 'riken64_h_reference_gap_result.json'
BANKS = ('official_h', 'msg_h')
GAP_POLICY = (
    'Rank pinned measured official H and MassSpecGym H separately on the exact prospective RIKEN64 roster. '
    'Use 10 ppm measured neutral mass, a canonical identity, named official sources outside the held-out RIKEN '
    'and NIST exclusions, and no APEX spectra. Before capping at four references per identity, reject unusable '
    'peaks and near-copies of queries, controls or another retained reference. The candidate set, reference '
    'views, receiving mass windows and query counts are identical for both arms. Use a full acquisition-matched '
    'wrong donor when available; otherwise apply deterministic signed 0.375 Da shift. Record greedy cosine '
    'before the legacy four-fragment and score gates. Evaluate the legacy rank/score/view criteria as diagnostics, '
    'not as a terminal intervention. Distinguish the five-source official FT stratum from other official spectra. '
    'Only detached scoring identifies the five previously covered stock misses. Export aggregates without '
    'structures, query identities, source accessions or peaks.'
)


def indexed_h(table, kind, indices, query_neutral, identify, counts):
    fields = (('normalized_smiles', 'ingest_lib', 'instrument_type') if kind == 'official_h'
              else ('smiles', 'source_id'))
    rows, offset = {}, 0
    for batch in table.iter_batches(columns=['precursor_mz', 'adduct', *fields], batch_size=8192):
        mass = np.asarray(batch.column('precursor_mz').to_numpy(zero_copy_only=False), dtype=float)
        low, high = windows(mass - IONS[H], query_neutral)
        candidates = np.flatnonzero((low < high) & np.isfinite(mass) & (mass > 40))
        for i, row in zip(candidates, batch.take(candidates).to_pylist(), strict=True):
            if adduct(row['adduct']) != H:
                continue
            if kind == 'official_h':
                source = norm(row['ingest_lib'])
                if source in UNKNOWN or any(term in re.sub(r'[^a-z0-9]', '', source) for term in SOURCE_MASK):
                    continue
                device = norm(row['instrument_type'])
                ft = source in BANK_SOURCES and 'tims' not in device and legacy_is_ft(device)
                literal = row['normalized_smiles']
            else:
                source, ft, literal = 'massspecgym', False, row['smiles']
            key = identify_digest(identify, literal)
            if key is None:
                continue
            at = offset + int(i)
            ordinal = str(at) if kind == 'official_h' else str(row['source_id'])
            rows[at] = (key, float(mass[i]), sorted({mid for _, mid, _ in indices[low[i]:high[i]]}),
                        source, ft, sha256(f'reference/{SEED}/{ordinal}'.encode()).hexdigest())
        offset += len(batch)
    counts[kind + '_indexed_rows'] = len(rows)
    return rows


def comparison_views(roster):
    comparisons = {}
    for mid, (real, paired, wrong, donor, ppm) in roster.items():
        if wrong is not None and len(wrong) == len(paired) == len(real):
            comparisons[mid] = (paired, wrong, 'wrong', donor, ppm)
        else:
            shift = .375 if int(sha256(mid.encode()).hexdigest()[-1], 16) % 2 else -.375
            control = [(p, (s[0] + shift, s[1], s[2] + shift, s[3], 'shift/' + s[4])) for p, s in real]
            comparisons[mid] = (real, control, 'shift', None, None)
    return comparisons


def fixed_h_bank(table, kind, indices, query_neutral, identify, views, counts):
    indexed = indexed_h(table, kind, indices, query_neutral, identify, counts)
    bank = {mid: defaultdict(list) for mid in views}
    metadata = {mid: set() for mid in views}
    for key, _, mids, _, _, _ in indexed.values():
        for mid in mids:
            metadata[mid].add(key)
    for at, row in selected_peaks(table, indexed):
        key, mass, mids, source, ft, order = indexed[at]
        spectrum = peaks(dict(row, precursor_mz=mass), False)
        if spectrum is None:
            counts[kind + '_unusable_peaks'] += 1
            continue
        near = any(copy_in_either_view(spectrum, mass, query, precursor) for mid in mids
                   for side in views[mid][:2] for precursor, query in side
                   if abs(mass - precursor) <= (precursor - IONS[H]) * PPM)
        if near:
            counts[kind + '_near_copy'] += 1
            continue
        for mid in mids:
            bank[mid][key].append((order, at, mass, spectrum, source, ft))
    for hypotheses in bank.values():
        for key, candidates in hypotheses.items():
            picked = []
            for item in sorted(candidates, key=lambda x: x[:2]):
                if any(near_replica(item[3], old[3]) for old in picked):
                    counts[kind + '_within_identity_copies'] += 1
                    continue
                picked.append(item)
                if len(picked) == MAX_REFS:
                    break
            hypotheses[key] = picked
    return bank, metadata


def rank_h(queries, candidates):
    def view_count(scans):
        chosen = []
        for i in sorted(scans):
            query = queries[i][1]
            if not any(near_replica(query, other) for other in chosen):
                chosen.append(query)
        return len(chosen)

    ranked = []
    for key, refs in candidates.items():
        best = (0., 0, '', False)
        four = (0., 0, '', False)
        qualified, supported = set(), set()
        for index, (mass, query) in enumerate(queries):
            for _, _, precursor, ref, source, ft in refs:
                if abs(mass - precursor) > (mass - IONS[H]) * PPM:
                    continue
                aligned = matches(query, ref)
                cosine = min(1., math.fsum(item[0] for item in aligned))
                if aligned:
                    candidate = (cosine, len(aligned), source, ft)
                    best = max(best, candidate)
                    if len(aligned) >= 4:
                        four = max(four, candidate)
                        qualified.add(index)
                        if cosine >= .72:
                            supported.add(index)
        ranked.append([key, *best, four[0], view_count(qualified), view_count(supported),
                       sorted({ref[4] for ref in refs}), any(ref[5] for ref in refs), len(refs)])
    return sorted(ranked, key=lambda row: (-row[1], -row[2], row[0]))


def gap_predict(config, audit_pin):
    verify_runtime()
    if any(inputs.rglob('prospective_score_labels.json')):
        raise ValueError('Detached labels entered the blind replay')
    stock, _, _, routes, stock_pin = frozen_stock(config)
    prior = json.loads(find(OLD_CROSS, SEAL, audit_pin).read_bytes())
    if (prior['inputs'] != config or prior['stock_sha256'] != stock_pin or not prior['no_labels']
            or prior['raw_structures_exported']):
        raise ValueError('The earlier same-adduct metadata audit differs')
    indices, masses, _ = neutral_index(config, stock)
    identify, counts = identity_function(), Counter()
    roster = acquisition(config, set(stock), counts)
    if any(len(case[0]) < 2 for case in roster.values()) or sum(len(case[0]) for case in roster.values()) != SCANS:
        raise ValueError('Unexpected usable acquisition roster')
    views = comparison_views(roster)
    ledger = {mid: dict(control=view[2], donor=view[3], ppm=view[4], pairs=len(view[0]),
                        eligible=routes[mid]['eligible'], banks={}) for mid, view in views.items()}
    tables = (pq.ParquetFile(find(COMPETITION, 'train.parquet', TRAIN_SHA)),
              pq.ParquetFile(find(config['msg_ref'], 'msg_public_peaks.parquet', config['msg_peaks'])))
    find(config['msg_ref'], 'msg_public_peaks_seal.json', config['msg_seal'])
    if tuple(t.metadata.num_rows for t in tables) != (2539608, 54345):
        raise ValueError('Unexpected original peak bank census')
    for name, table in zip(BANKS, tables, strict=True):
        bank, metadata = fixed_h_bank(table, name, indices, masses, identify, views, counts)
        for mid, view in views.items():
            real, control = (rank_h(side, bank[mid]) for side in view[:2])
            if {x[0]: x[-1] for x in real} != {x[0]: x[-1] for x in control}:
                raise ValueError('The two arms lost their fixed candidate or reference counts')
            ledger[mid]['banks'][name] = dict(metadata=sorted(metadata[mid]), real=real, control=control)
        counts[name + '_candidate_budget'] = sum(len(x) for x in bank.values())
    report = dict(status='sealed', policy=GAP_POLICY, config=config, cases=CASES, scans=SCANS,
                  stock_sha256=stock_pin, cross_blind_sha256=audit_pin, no_labels=True,
                  raw_structures_exported=False, peak_arrays_exported=False, competition_submission=False,
                  counts=dict(sorted(counts.items())), control_cases=dict(Counter(v[2] for v in views.values())),
                  orders_sha256=dump(out/GAP_ORDERS, ledger))
    print(json.dumps(dict(report, seal_sha256=dump(out/GAP_SEAL, report)), allow_nan=False), flush=True)


def target_readout(order, key):
    for rank, row in enumerate(order, 1):
        if row[0] != key:
            continue
        placements = sorted((item for item in order if item[5] >= .72), key=lambda item: (-item[5], item[0]))
        return dict(usable=True, positive_rank=rank if row[1] else 0,
                    rank_fraction=rank/len(order) if row[1] else None, cosine=row[1], shared=row[2],
                    best_source=row[3] or None, best_is_ft=row[4], four_cosine=row[5], four_views=row[6],
                    cutoff_views=row[7], sources=row[8], any_ft=row[9],
                    legacy_rank=next((i for i, item in enumerate(placements, 1) if item[0] == key), 0))
    return dict(usable=False, positive_rank=0, rank_fraction=None, cosine=0., shared=0, best_source=None,
                best_is_ft=False, four_cosine=0., four_views=0, cutoff_views=0, sources=[], any_ft=False, legacy_rank=0)


def aggregate_gap(rows):
    rank = [row['positive_rank'] for row in rows]
    return dict(cases=len(rows), usable=sum(row['usable'] for row in rows), aligned=sum(r>0 for r in rank),
                mrr25=fsum(1/r for r in rank if 0<r<=25)/len(rows) if rows else 0.,
                top={str(k):sum(0<r<=k for r in rank) for k in (1,5,10,25)},
                rank_bands=dict(Counter('none' if not r else str(r) if r <= 25 else '>25' for r in rank)),
                mean_rank_fraction=(fsum(row['rank_fraction'] for row in rows if row['rank_fraction'] is not None)
                                    / sum(r>0 for r in rank) if any(rank) else None),
                cosine_bands=dict(Counter('0' if not row['cosine'] else '<.40' if row['cosine'] < .4 else
                                          '.40–.71' if row['cosine'] < .72 else '.72–.79' if row['cosine'] < .8 else
                                          '>=.80' for row in rows)),
                shared_fragments=dict(Counter(str(row['shared']) for row in rows)),
                independent_four_views=dict(Counter(str(row['four_views']) for row in rows)),
                independent_cutoff_views=dict(Counter(str(row['cutoff_views']) for row in rows)),
                legacy_072_hits=sum(row['legacy_rank']>0 for row in rows),
                legacy_072_heads=sum(row['legacy_rank']==1 for row in rows),
                true_ft_eligible_candidates=sum(row['any_ft'] for row in rows),
                source_selections=dict(Counter(row['best_source'] or 'none' for row in rows)),
                bank_source_presence=dict(Counter(src for row in rows for src in row['sources'])))


def gap_grade(config, expected, audit_pin, blind_pin):
    verify_runtime()
    report = json.loads(find(GAP_BLIND, GAP_SEAL, blind_pin).read_bytes())
    if ((report['status'], report['policy'], report['config'], report['cases'], report['scans'],
         report['no_labels'], report['cross_blind_sha256'], report['competition_submission']) !=
            ('sealed', GAP_POLICY, config, CASES, SCANS, True, audit_pin, False)):
        raise ValueError('Unexpected blind same-adduct rank ledger')
    ledger = json.loads(find(GAP_BLIND, GAP_ORDERS, report['orders_sha256']).read_bytes())
    cross_report = json.loads(find(OLD_CROSS, SEAL, audit_pin).read_bytes())
    prior = json.loads(find(OLD_CROSS, EVIDENCE, cross_report['evidence_sha256']).read_bytes())
    proof = json.loads(find(expected['proof_ref'], TRUTH_PROOF, expected['proof_pin']).read_bytes())
    stock, _, _, routes, stock_pin = frozen_stock(config)
    labels, commitment = recover_source(inputs, read_bridge(inputs))
    truth_map = {row['molecule_id']: row['truth_smiles'] for row in labels}
    if (stock_pin != report['stock_sha256'] or stock_pin != cross_report['stock_sha256']
            or not truth_map.keys() == stock.keys() == ledger.keys() == prior.keys()
            or commitment != expected['truth_pin'] or proof['roster_truth_sha256'] != commitment
            or proof['cases'] != CASES or proof['scans'] != SCANS or proof['labels_exported']
            or proof['role'] != 'source' or proof['exact_unique_physical_scan_matches'] != SCANS):
        raise ValueError('Original stock and independent acquisition roster disagree')
    identify = identity_function()
    keys = {mid: identify_digest(identify, smiles) for mid, smiles in truth_map.items()}
    ranks, comparison, gaps = [], defaultdict(list), defaultdict(list)
    controls, budgets = Counter(), Counter()
    for mid, key in keys.items():
        slate = [identify_digest(identify, item) for item in stock[mid]]
        if key is None or None in slate or not 1 <= len(slate) <= 25 or len(slate) != len(set(slate)):
            raise ValueError('Invalid canonical rank identities')
        rank = slate.index(key) + 1 if key in slate else 0
        ranks.append(rank)
        view = ledger[mid]
        donor, ppm, pairs = view['donor'], view['ppm'], view['pairs']
        if (view['eligible'] != routes[mid]['eligible'] or not 2 <= pairs <= 3
                or set(view['banks']) != set(BANKS)
                or (view['control'] == 'wrong' and (donor not in keys or keys[donor] == key or not 0 <= ppm <= PAIRED_PPM))
                or (view['control'] == 'shift' and (donor is not None or ppm is not None))
                or view['control'] not in ('wrong', 'shift')):
            raise ValueError('A control or prior route exclusion differs')
        controls[view['control']] += 1
        for kind, arm in view['banks'].items():
            real, control = arm['real'], arm['control']
            real_budget, control_budget = ({row[0]:row[-1] for row in order} for order in (real, control))
            if (real_budget != control_budget or len(real) != len(real_budget) or len(control) != len(control_budget)
                    or any(not 1 <= cap <= MAX_REFS for cap in real_budget.values())
                    or not set(real_budget) <= set(arm['metadata'])):
                raise ValueError('Reference bank or arm budget lost parity')
            budgets[kind] += len(real_budget)
            for side, order in (('real', real), ('control', control)):
                score = target_readout(order, key)
                comparison[(kind, 'all', side)].append(score)
                comparison[(kind, view['control'], side)].append(score)
                if not rank and key in prior[mid].get(kind, []):
                    if not view['eligible'] or key not in arm['metadata']:
                        raise ValueError('The previously covered guarded miss no longer exists before scoring')
                    gaps[(kind, side)].append(score)
    mrr = fsum(1/r for r in ranks if r)/CASES
    if ([sum(0<r<=n for r in ranks) for n in (1,5,25)] != expected['cutoffs']
            or abs(mrr-expected['mrr25']) > 1e-12 or dict(controls) != report['control_cases']
            or any(budgets[k] != report['counts'][k + '_candidate_budget'] for k in BANKS)
            or [len(gaps[(kind,'real')]) for kind in BANKS] != [2,3]):
        raise ValueError('Original benchmark endpoints or five audited misses changed')
    retrieval = {kind:{group:{side:aggregate_gap(comparison[(kind, group, side)]) for side in ('real','control')}
                       for group in ('all', *sorted(controls))} for kind in BANKS}
    for groups in retrieval.values():
        for results in groups.values():
            results['delta_mrr25'] = results['real']['mrr25'] - results['control']['mrr25']
    report = dict(status='scored', cases=CASES, scans=SCANS, original_misses=ranks.count(0),
                  stock_mrr25=mrr, original_cutoffs=expected['cutoffs'], control_cases=dict(controls),
                  candidate_budget=dict(budgets), all_retrieval=retrieval,
                  audited_covered_misses={kind:{side:aggregate_gap(gaps[(kind,side)]) for side in ('real','control')}
                                          for kind in BANKS},
                  blind_seal_sha256=blind_pin, prior_cross_blind_sha256=audit_pin,
                  individual_rows_exported=False, raw_structures_exported=False, peak_arrays_exported=False,
                  new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(report, result_sha256=dump(out/GAP_RESULT, report)), allow_nan=False), flush=True)


def entry_data(line):
    call = ast.parse(line).body[0].value
    return [ast.literal_eval(item) for item in call.args]


def build(stage, out, blind_pin=None):
    guide = json.loads((cross.prospective.REFS/'075-riken64-cross-adduct-ref-blind-2026-11-30.json').read_bytes())
    if (guide['ref'] != cross.BLIND_REF or guide['status'] != 'VERIFIED_BLIND'
            or guide['kaggle_status'] != 'COMPLETE' or not guide['result']['no_labels']):
        raise ValueError('The exact earlier blind coverage report must be verified')
    audit_pin = guide['aggregate_sha256']
    with TemporaryDirectory() as folder:
        package = Path(folder)/'base'
        cross.build(stage, package, blind_pin)
        source = (package/'run.py').read_text()
        meta = json.loads((package/'kernel-metadata.json').read_bytes())
    constants = {k:globals()[k] for k in ('BANKS','GAP_POLICY','GAP_BLIND','GAP_SEAL','GAP_ORDERS','GAP_RESULT')}
    constants.update(OLD_CROSS=cross.BLIND_REF, PAIRED_PPM=msg.PAIRED_PPM)
    common = run_path(str(HERE.parent/'virtual_np/build.py'))
    baseline = run_path(str(cross.ft.SUPPORT/'learned_peak_pairs.py'))
    constants['MAX_REFS'] = baseline['MAX_REFS']
    if stage == 'blind':
        prefix, invocation = source.rsplit('\npreparation(',1)
        config, = entry_data('preparation(' + invocation)
        constants.update({k:baseline[k] for k in ('BANK_SOURCES','SCANS_COLUMNS','SEED','TOL')})
        helpers = ('def is_ft(device):\n    return analyzer(device) == "FT"',
                   functions(cross.ft.SUPPORT/'replicate.py', ('analyzer',)),
                   functions(cross.ft.SUPPORT/'learned_peak_pairs.py', ('matches',)),
                   getsource(baseline['is_ft']).replace('def is_ft(', 'def legacy_is_ft('),
                   getsource(msg.acquisition).replace('= mounted(', '= archive_mounted('),
                   *map(getsource,(indexed_h,comparison_views,fixed_h_bank,rank_h,gap_predict)),
                   f'gap_predict({config!r},{audit_pin!r})')
        meta['dataset_sources'] = [common['WHEEL']+'/1']
        meta['kernel_sources'].append(cross.BLIND_REF)
        slug, outputs = SLUG, [GAP_SEAL,GAP_ORDERS]
    else:
        prefix, invocation = source.rsplit('\ngrading(',1)
        config, expected, _ = entry_data('grading(' + invocation)
        helpers = (*map(getsource,(target_readout,aggregate_gap,gap_grade)),
                   f'gap_grade({config!r},{expected!r},{audit_pin!r},{blind_pin!r})')
        meta['kernel_sources'].append(GAP_BLIND)
        slug, outputs = SLUG+'-score', [GAP_RESULT]
    code = '\n\n'.join((prefix, '\n'.join(f'{name}={value!r}' for name,value in sorted(constants.items())), *helpers))+'\n'
    compile(code, slug, 'exec')
    owner = cross.OWNER
    return write_package(out, dict(meta,id=f'{owner}/{slug}',title=slug), code.encode(),
                         dict(outputs=outputs, device='CPU', detached=stage=='grade',timeout_seconds=3600))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind','grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())),allow_nan=False))
