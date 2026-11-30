"""Package a source-held head-gate calibration on the exact strict FT panel."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import learned_peak_pairs as base
import learned_peak_pairs_ft_recall as ft


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-library-ft-source-calibration'
RESULT = 'ft_source_calibration_seal.json'
PRIOR = HERE.parents[2] / 'data/references/075-library-learned-peak-pairs-ft-recall-2026-11-30.json'
FIXED_HEAD, FIXED_SECOND = .80, .72
MIN_FIT_SCAFFOLDS = 8
LOSS_COST = 3
PROFILES = (
    (FIXED_HEAD, None, 0.),
    (.80, .000, 0.), (.80, .025, 0.), (.80, .050, 0.),
    (.84, .000, 0.), (.84, .025, 0.), (.84, .050, 0.),
    (.80, .025, .025), (.84, .025, .025), (.86, .050, .025),
)
ARMS = ('stock', 'empty_only', 'strict_union', 'head_anchored', 'fixed', 'calibrated')


def freeze(stock, cosine, strict):
    ft_order = tuple(row[0] for row in strict)
    union = tuple(combine(stock, cosine, strict))
    locked = bool(stock and cosine[0] >= LOCK)
    anchor = (stock[0], *[key for key in union if key != stock[0]][:MAX_ALTERNATIVES-1]) if stock else union
    nominee = strict[0][0] if strict else None
    score = strict[0][1] if strict else 0.
    competitors = [value for key, value in zip(stock, cosine, strict=True) if key != nominee]
    competitors.extend(row[1] for row in strict[1:])
    supported = nominee in stock[:3]
    eligible = bool(stock and not locked and nominee in anchor and nominee != stock[0])
    return dict(stock=stock, empty_only=stock or ft_order, strict_union=union, head_anchored=anchor,
                nominee=nominee, score=score, margin=score-max(competitors) if competitors else None,
                supported=supported, eligible=eligible, locked=locked)


def order(row, profile):
    first, gap, support_slack = profile
    anchor, nominee = row['head_anchored'], row['nominee']
    if not row['eligible'] or row['score'] < FIXED_SECOND:
        return anchor
    cutoff = gap - (support_slack if row['supported'] else 0.) if gap is not None else None
    confidence = cutoff is None or (row['margin'] is not None and row['margin'] >= cutoff)
    index = 0 if row['score'] >= first and confidence else 1
    others = tuple(key for key in anchor if key != nominee)
    return (*others[:index], nominee, *others[index:])


def rank(slate, truth):
    return slate.index(truth) + 1 if truth in slate else 0


def choose(rows):
    opportunities = {row['scaffold'] for row in rows if row['eligible'] and row['score'] >= FIXED_HEAD}
    if len(opportunities) < MIN_FIT_SCAFFOLDS:
        return PROFILES[0], dict(head_opportunity_scaffolds=len(opportunities), fallback=True)
    best_key, report, best_profile = None, {}, None
    for profile in PROFILES:
        wins = losses = promoted = 0
        improvements = []
        for row in rows:
            old = row['head_anchored']
            new = order(row, profile)
            truth = row['truth']
            before, after = rank(old, truth), rank(new, truth)
            wins += (before != 1 and after == 1)
            losses += (before == 1 and after != 1)
            promoted += bool(old and old[0] != new[0])
            improvements.append((1/after if after else 0.) - (1/before if before else 0.))
        delta = fsum(improvements)
        utility = wins - LOSS_COST * losses
        metric = (utility, delta, -promoted)
        if best_key is None or metric > best_key:
            best_key, best_profile = metric, profile
            report = dict(head_wins=wins, head_losses=losses, head_promotions=promoted, utility=utility,
                          delta_mrr25=delta/len(rows), head_opportunity_scaffolds=len(opportunities), fallback=False)
    return best_profile, report


def source_folds(rows):
    folds, all_scores = {}, []
    for held_source in HELD_QUERY:
        held = [row for row in rows if row['source'] == held_source]
        fit_pool = [row for row in rows if row['source'] != held_source]
        held_ident = {row['truth'] for row in held}
        held_scaffold = {row['scaffold'] for row in held}
        fitting = [row for row in fit_pool if row['truth'] not in held_ident and row['scaffold'] not in held_scaffold]
        if not held or any(row['source'] == held_source or row['truth'] in held_ident
                           or row['scaffold'] in held_scaffold for row in fitting):
            raise ValueError('Fold labels are not entirely source, truth identity and generic scaffold disjoint')
        profile, calibration = choose(fitting)
        scored = []
        actions = Counter()
        for record in held:
            slates = {arm: record[arm] for arm in ARMS[:4]}
            for arm, rule in (('fixed', PROFILES[0]), ('calibrated', profile)):
                values = order(record, rule)
                if (len(set(values)) != len(values) or set(values) != set(record['head_anchored'])
                        or record['locked'] and values != record['stock']
                        or not record['stock'] and values != record['empty_only']):
                    raise ValueError('The gate changed a frozen candidate set, a locked list or empty rescue')
                slates[arm] = values
                if values != record['head_anchored']:
                    actions[arm + '_changed_order'] += 1
                    actions[arm + ('_head_promotions' if values[0] != record['head_anchored'][0]
                                   else '_rank2_changes')] += 1
            scored.append(dict(scaffold=record['scaffold'], **{arm: rank(values, record['truth'])
                                                               for arm, values in slates.items()}))
        folds[held_source] = dict(test_cases=len(held), fit_cases_before_purge=len(fit_pool), fit_cases=len(fitting),
                                  shared_fit_truth_rows=sum(row['truth'] in held_ident for row in fit_pool),
                                  shared_fit_scaffold_rows=sum(row['scaffold'] in held_scaffold for row in fit_pool),
                                  fit_rows_removed=len(fit_pool)-len(fitting),
                                  fit_scaffolds=len({row['scaffold'] for row in fitting}),
                                  profile=profile, calibration_fit_only=calibration, actions=dict(actions),
                                  results=report_metrics(scored))
        all_scores.extend(scored)
    return folds, all_scores


def report_metrics(rows):
    return dict(versus_original_non_ft={arm: metrics(rows, arm, 'stock') for arm in ARMS},
                calibrated_versus_fixed=metrics(rows, 'calibrated', 'fixed'),
                calibrated_versus_exact_union=metrics(rows, 'calibrated', 'strict_union'))


def label_panel(inputs, refs):
    blind, data, preparation = read_preparation(inputs, refs['held'], 'blind')
    path = pin(kernel_file(inputs, refs['strict']['ref'], SEAL_FT), refs['strict']['sha256'])
    ft_seal = json.loads(path.read_bytes())
    prior = json.loads(pin(kernel_file(inputs, refs['prior']['ref'], RESULT_FT), refs['prior']['sha256']).read_bytes())
    if (ft_seal['status'] != 'sealed' or ft_seal['blind'] != refs['held'] or ft_seal['scope'] != FT_SCOPE
            or ft_seal['source_sha256'] != TRAIN_SHA or ft_seal['label_columns'] or preparation['label_columns']
            or ft_seal['competition_submission'] is not False or ft_seal['queries'] != len(blind)
            or prior['blind'] != refs['held'] or prior['prediction'] != refs['strict']
            or prior['reference_bank'] != ft_seal['reference_bank'] or prior['source_sha256'] != TRAIN_SHA
            or prior['scope'] != FT_SCOPE or prior['status'] != 'verified' or prior['competition_submission'] is not False):
        raise ValueError('Held preparation, strict reference candidates and prior detached grade do not bind')
    ft = json.loads(pin(path.with_name(PREDICTIONS_FT), ft_seal['outputs'][PREDICTIONS_FT]).read_bytes())
    if ft.keys() != blind.keys() or len(ft) != 1335 or any(set(row) != {'standard', 'strict'} for row in ft.values()):
        raise ValueError('Unexpected frozen panel size or strict candidates')
    view = read_arrays(data, preparation['coverage']['spectra_pairs'], ('real', 'wrong', 'zero'))['real'][2]
    train = pq.ParquetFile(source_train(inputs))
    offsets = {row['offset'] for row in blind.values()} | {r[2] for item in ft.values() for r in item['strict']}
    raw = fetch(train, offsets, META_COLUMNS)
    describe = chemistry_factory()
    rows = []
    census = Counter()
    for key, obs in blind.items():
        stock = tuple(obs['candidate_ids'])
        cosine = view[obs['start']:obs['start'] + obs['size'], 0].tolist()
        candidates = ft[key]['strict']
        if (len(stock) != len(cosine) or len(set(stock)) != len(stock) or len(stock) > MAX_ALTERNATIVES
                or cosine != sorted(cosine, reverse=True) or len(candidates) > MAX_ALTERNATIVES
                or len(candidates) != len({row[0] for row in candidates})
                or candidates != sorted(candidates, key=lambda row: (-row[1], row[0]))):
            raise ValueError('Candidate scores or offsets no longer match the sealed ranking')
        q = raw[obs['offset']]
        label = describe(q['normalized_smiles'])
        device = channel(q)
        if (label is None or not label[2] or label[1] != obs['scaffold'] or device is None or device[0] != obs['source']
                or key != code_hash(f"anonymous-query/{SEED}/{obs['offset']}")[:24]):
            raise ValueError('Held labels do not bind to the exact approved scan')
        for identity, score, offset in candidates:
            ref = raw[offset]
            ref_label = describe(ref['normalized_smiles'])
            if (not isfinite(score) or not 0 <= score <= 1.000001 or offset == obs['offset']
                    or ref['ingest_lib'] not in BANK_SOURCES or norm(ref['ingest_lib']) == device[0]
                    or not is_ft(norm(ref['instrument_type'])) or ref_label is None or ref_label[0] != identity
                    or not ref_label[2] or ref['adduct'] != q['adduct']
                    or abs(ref_label[4] - q['precursor_mz'] - NEUTRAL_SHIFT[q['adduct']]) > max(.003, ref_label[4] * 1e-5)):
                raise ValueError('A strict FT record fails its source, identity, mass or paired-reference checks')
        frozen = freeze(stock, cosine, candidates)
        rows.append(dict(frozen, truth=label[0], scaffold=label[1], source=obs['source']))
        census.update(queries=1, stock_candidates=len(stock), strict_candidates=len(candidates),
                      frozen_gated_members=len(frozen['head_anchored']), empty_queries=not stock,
                      locked_queries=frozen['locked'], eligible_nonempty=frozen['eligible'],
                      agreeing_non_ft_top3=frozen['eligible'] and frozen['supported'],
                      head_added_back_to_union=bool(stock and stock[0] not in frozen['strict_union']))
    return rows, dict(census), prior['results']


def run(inputs, out, refs):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the official structure metric')
    start = monotonic()
    panel, census, prior = label_panel(inputs, refs)
    folds, scores = source_folds(panel)
    results = report_metrics(scores)
    measured = results['versus_original_non_ft']
    if (len(scores), census['empty_queries'], measured['strict_union']['top1_gain'],
            measured['strict_union']['top1_loss']) != (1335, 873, 95, 7):
        raise ValueError('The accepted reference result did not reproduce')
    comparisons = {'stock': 'stock', 'empty_only': 'empty_rescue_strict', 'strict_union': 'union_strict'}
    for new, old in comparisons.items():
        for observed, expected in ((measured, prior['overall']), *(
                (fold['results']['versus_original_non_ft'], prior[source]) for source, fold in folds.items())):
            if (any(observed[new][k] != expected[old][k] for k in ('n', 'top1', 'top1_gain', 'top1_loss', 'top25'))
                    or not isclose(observed[new]['mrr25'], expected[old]['mrr25'], rel_tol=0., abs_tol=1e-12)):
                raise ValueError('A previously sealed source-specific FT baseline did not reproduce')
    result = dict(status='scored', referrals=refs, source_sha256=TRAIN_SHA, competition_submission=False,
                  scope='Retrospective source-held library routing. Prior results on both sources were already viewed. '
                        'These numbers apply to the fixed library panel and do not estimate Kaggle leaderboard MRR.',
                  design='Freeze strict union members, force back the old head if displaced, and use identical members '
                         'for head-anchored, fixed and calibrated arms. Preserve the entire stock list at cosine .90. '
                         'Retain identical rescue on empty stock. Keep rank-2 fallback at .72. '
                         'Choose a fixed confidence profile using the other source only, deleting shared truth '
                         'identities and generic scaffolds. Candidate scoring uses only frozen score margin and top-3 '
                         'non-FT agreement, while all truth stays in this scoped scoring job.',
                  profiles=PROFILES, head_loss_cost=LOSS_COST, min_fit_scaffolds=MIN_FIT_SCAFFOLDS,
                  grade_cases=len(scores), costs=dict(census, new_model_requests=0, new_spectral_matches=0,
                                                      cpu_elapsed_seconds=monotonic()-start),
                  all_cross_fitted=results, folds=folds, individual_rows_exported=False)
    emit(out / RESULT, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(out):
    evidence = json.loads(PRIOR.read_bytes())
    blind, graded = (evidence['stages'][stage] for stage in ('blind', 'grade'))
    strict_ref = f'{base.OWNER}/{ft.SLUG}-blind/1'
    grade_ref = f'{base.OWNER}/{ft.SLUG}-grade/1'
    checked = graded['result']
    refs = dict(held=checked['blind'], strict=checked['prediction'], prior=dict(ref=grade_ref, sha256=graded['output_sha256']))
    if (evidence['status'] != 'VERIFIED' or blind['status'] != 'VERIFIED_BLIND' or graded['status'] != 'VERIFIED'
            or blind['ref'] != strict_ref or graded['ref'] != grade_ref
            or refs['held']['ref'] != ft.BLIND_REF or refs['strict']['ref'] != strict_ref
            or refs['strict']['sha256'] != blind['prediction_seal_sha256']
            or any(not re.fullmatch(r'[0-9a-f]{64}', item['sha256']) for item in refs.values())):
        raise ValueError('Expected the exact prior blind and detached grade receipts')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    native = (HERE / 'run.py').read_text()
    norm = next(ast.get_source_segment(native, node) for node in ast.parse(native).body
                if isinstance(node, ast.FunctionDef) and node.name == 'norm')
    values = {n: getattr(base, n) for n in ('TRAIN_SHA', 'COMPETITION', 'ROLE_SCOPE', 'BLIND_ROWS', 'BLIND_DATA',
              'SEAL', 'FIT_QUERY', 'HELD_QUERY', 'MAX_ALTERNATIVES', 'BANK_SOURCES', 'META_COLUMNS', 'SEED',
              'PEAKS', 'PEAK_FEATURES', 'PAIR_FEATURES', 'LOCK')}
    values.update(SEAL_FT=ft.SEAL_FT, RESULT_FT=ft.RESULT_FT, PREDICTIONS_FT=ft.PREDICTIONS_FT, FT_SCOPE=ft.SCOPE,
                  NEUTRAL_SHIFT={'[M+H]+': -1.007276, '[M-H]-': 1.007276})
    values.update({n: globals()[n] for n in ('RESULT', 'FIXED_HEAD', 'FIXED_SECOND', 'MIN_FIT_SCAFFOLDS',
                                           'LOSS_COST', 'PROFILES', 'ARMS')})
    startup = ('import json, subprocess, sys\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom math import fsum, isclose, isfinite\nfrom pathlib import Path\n'
               'from time import monotonic\nimport numpy as np\nimport pyarrow.parquet as pq\n'
               "inputs=Path('/kaggle/input'); out=Path('/kaggle/working')")
    functions = (base.file_sha, base.pin, base.emit, base.code_hash, base.source_train, base.chemistry_factory,
                 base.channel, base.is_ft, base.fetch, base.kernel_file, base.read_preparation, base.read_arrays,
                 base.metrics, ft.combine, freeze, order, rank, choose, source_folds, report_metrics, label_panel, run)
    script = '\n\n'.join((startup, common['METRIC_BOOTSTRAP'], 'from rdkit import Chem',
                           '\n'.join(f'{k} = {v!r}' for k, v in values.items()),
                           norm, *map(getsource, functions), f'run(inputs, out, {refs!r})')) + '\n'
    compile(script, SLUG, 'exec')
    mounts = [refs[name]['ref'] for name in ('held', 'strict', 'prior')]
    metadata = dict(id=f'{base.OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[base.COMPETITION], dataset_sources=[common['WHEEL'] + '/1'],
                    docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out/'run.py').write_text(script)
    (out/'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{metadata["id"]}/1', refs=refs, runtime_sha256=sha256(script.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), expected_output=RESULT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(cli.parse_args().out)))
