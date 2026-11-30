"""Replay fixed C45 and FT terminal rules on the prospective RIKEN64 holdout."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import c45_terminal_witness as c45
import pc_guard_blind_score as original
import pluskal_v80_c45_ft_replication as replication
import riken64_msg_truth_proof as truth
import riken_msg_prospective_v80_archive as prospective
import riken_v80_c45_ft_combination as combo
import riken_v80_ft_terminal_transfer as ft
import riken_v80_msg_terminal as msg
import v80_vt_c45_crossover as crossover
import v80_vt_score_only_diagnostic as vt
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken64_v80_c41_route_choice import archive_mounted


HERE = Path(__file__).resolve().parent
OWNER = 'zhuating'
SLUG = 'enveda-075-riken64-v80-c45-ft'
BLIND_VERSION = 2
BLIND_REF = f'{OWNER}/{SLUG}/{BLIND_VERSION}'
SEAL = 'riken64_v80_c45_ft_seal.json'
DECISIONS = 'riken64_v80_c45_ft_decisions.json'
RESULT = 'riken64_v80_c45_ft_result.json'
ARMS = (*combo.ARMS, 'score_only', 'score_only_then_c45', 'score_only_then_c45_ft_terminal',
        'score_only_then_c45_ft_rank2')
POLICY = (
    'Use the exact prospective RIKEN64 positive protonated source-held v80 stock. Apply the published '
    'research C45 early-only transposition behind observed original APEX non-promotion and finite '
    'library_max below .825. Use the exact five-source official FT reference bank with the original '
    'source, mass, instrument, structure and spectrum-copy exclusions. Require complete native '
    'stages for FT. Use the original .80 rank-one and .72 rank-two scores, and compare C45 followed '
    'by FT at rank two against C45 alone. For matched wrong-acquisition controls require the same '
    'acquisition signature and at most 10 ppm; use identical receiving precursors, scan counts, '
    'candidate banks and near-copy exclusions. Real decisions ignore donor availability. Only a '
    'detached scoring job recovers official RIKEN truth, and it exports aggregate metrics only. '
    'Also replay the native VT merge byte-for-byte, remove only bulk fill at the original width, '
    'and apply the same C45 and FT rules in that order to the score-only VT slate.'
)


def evidence(entries, pre, post, identify, eligible):
    keys = normalized_digests([row['smiles'] for row in entries], identify)
    best = entries[0]['score'] if entries else 0.0
    target = (1 if best >= .80 else 2 if best >= .72 else 0) if eligible else 0
    return dict(target=target, ft=[dict(key=key, score=row['score'], in_pre_apex=key in pre, in_post_apex=key in post)
                                  for key, row in zip(keys, entries, strict=True)])


def shared_references(references, measured, comparisons):
    def allowed(ref):
        spectrum = measured[ref[1]]
        if spectrum is None:
            return False
        for _, query in comparisons:
            core, matches = dot(query, spectrum, core=True)
            if copy(query, spectrum) or (core >= .95 and matches >= .70 * min(len(query[2]), len(spectrum[2]))):
                return False
        return True

    return {key: [row for row in refs if allowed(row)] for key, refs in references.items()}


def score_only_stock(config, stock):
    path = archive_mounted(config['archive_ref'].split('/')[1], ARCHIVE_SEAL)
    gpu = checked_json(path.with_name(ARCHIVE), config['gpu_pin'])
    pins = gpu['hashes']
    spec = dict(ref=config['archive_ref'], seal_sha256=config['archive_pin'],
                gpu_archive_sha256=config['gpu_pin'], query_sha256=config['query_pin'], cases=CASES,
                scans=SCANS, pre_vt_sha256=pins[BEFORE], stock_sha256=pins[STOCK])
    before, replay, records, active, _, _, _ = verify_panel(spec)
    if replay != stock:
        raise ValueError('The native VT replay disagrees with the separately verified stock archive')
    no_fill = {key: value for key, value in RULE.items() if key != 'fill'}
    slates, abstentions = {}, 0
    for mid, slate in stock.items():
        scores = records.get(mid)
        alt = merge(before[mid], scores, no_fill) if mid in active and scores is not None else before[mid]
        if len(alt) != len(slate):
            alt = slate
            abstentions += 1
        slates[mid] = alt
    return slates, abstentions


def compose_all(case):
    arms = compose(case)
    alt = compose(dict(case, **case['score_only']))
    if len(alt['stock']) != len(arms['stock']):
        raise ValueError('Removing VT bulk fill changed the slot budget')
    return dict(arms, score_only=alt['stock'], score_only_then_c45=alt['c45'],
                score_only_then_c45_ft_terminal=alt['c45_then_ft_terminal'],
                score_only_then_c45_ft_rank2=alt['c45_then_ft_rank2'])


def predict(config):
    from rdkit import RDLogger

    verify_runtime()
    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob('prospective_score_labels.json')):
        raise ValueError('Detached labels must stay outside the blind FT job')
    stock, before, after, route, stock_pin = frozen_stock(config)
    early = original_votes(config, stock)
    no_fill, abstentions = score_only_stock(config, stock)
    bridge_path = archive_mounted(config['bridge_ref'].split('/')[1], 'acquisition_bridge_seal.json')
    bridge = json.loads(payload(bridge_path, config['bridge_pin']))
    if ((bridge['status'], bridge['roster_sha256'], tuple(bridge['source_holdout']), bridge['labels_exported'],
         bridge['train_sha256'], bridge['cases'], bridge['scans']) !=
            ('BRIDGED', config['roster_pin'], SOURCE_MASK, False, TRAIN_SHA, CASES, SCANS)
            or BANK_SOURCES & set(SOURCE_MASK)):
        raise ValueError('The source-held acquisition or allowed reference bank differs')
    queries = physical_queries(config, stock)
    identify, counters = identity_function(), Counter()
    controls = acquisition(config, stock.keys(), counters)
    train = pq.ParquetFile(source_train(inputs))
    bank = index_ft(train, queries, identify, counters)
    offsets = {idx: mass for identities in bank.values() for refs in identities.values()
               for _, idx, mass, *_ in refs}
    measured = {}
    for idx, row in fetch(train, offsets, SCANS_COLUMNS).items():
        mass = offsets[idx]
        masked = copied_spectrum(mass, *(row[name] for name in SCANS_COLUMNS))
        counters['native_mask_removed'] += masked
        measured[idx] = None if masked else peaks(dict(row, precursor_mz=mass), False)

    decisions, actions = {}, Counter()
    for mid, slate in sorted(stock.items()):
        flag, reference = route[mid]['apex_promotion'], route[mid]['library_max']
        c45_ok = flag is False and reference is not None and reference < LOCK
        slot, _ = c45_choice(slate, early[mid], c45_ok, identify)
        alt_slot, _ = c45_choice(no_fill[mid], early[mid], c45_ok, identify)
        eligible = route[mid]['eligible']
        pre, post = ({key_digest(key) for smiles in stage[mid] if (key := identify(smiles)) is not None}
                     for stage in (before, after))
        primary = evidence(ranked_ft(queries[mid], bank[mid], measured, counters), pre, post, identify, eligible)
        real, paired_real, wrong, donor, ppm = controls[mid]
        if len(real) != len(queries[mid]) or [p for p, _ in real] != [p for p, _ in queries[mid]]:
            raise ValueError('The matched control uses a different receiving acquisition roster')
        paired = None
        if eligible and wrong is not None:
            refs = shared_references(bank[mid], measured, [*paired_real, *wrong])
            paired = {side: evidence(ranked_ft(scans, refs, measured, Counter()), pre, post, identify, eligible)
                      for side, scans in (('real', paired_real), ('wrong', wrong))}
            paired.update(donor=donor, ppm=ppm, scans=len(wrong))
        case = dict(stock=normalized_digests(slate, identify), slot=slot, c45_eligible=c45_ok,
                    ft_eligible=eligible, apex_promotion=flag, library_max=reference, paired=paired,
                    score_only=dict(stock=normalized_digests(no_fill[mid], identify), slot=alt_slot), **primary)
        arms = compose_all(case)
        actions.update(arm for arm, order in arms.items() if order != case['stock'])
        decisions[mid] = case
    report = dict(status='sealed', policy=POLICY, config=config, blind_ref=BLIND_REF, stock_sha256=stock_pin,
                  decisions_sha256=dump(out / DECISIONS, decisions), cases=CASES, scans=SCANS,
                  stock_literal_parity=len(stock), train_sha256=TRAIN_SHA, bank_sources=sorted(BANK_SOURCES),
                  actions=dict(actions), counters=dict(counters), no_labels=True,
                  stock_vt_csv_byte_parity=True, vt_budget_abstentions=abstentions,
                  paired_cases=sum(record['paired'] is not None for record in decisions.values()),
                  new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(report, seal_sha256=dump(out / SEAL, report)), allow_nan=False), flush=True)


def score(config, expected, blind_pin):
    verify_runtime()
    path = archive_mounted(BLIND_REF.split('/')[1], SEAL)
    seal = json.loads(payload(path, blind_pin))
    if ((seal['status'], seal['policy'], seal['config'], seal['blind_ref'], seal['no_labels'], seal['new_model_requests'],
         seal['competition_submission'], seal['stock_literal_parity'], seal['cases'], seal['scans'],
         seal['stock_vt_csv_byte_parity']) != ('sealed', POLICY, config, BLIND_REF, True, 0, False, CASES, CASES, SCANS, True)):
        raise ValueError('Expected the independently sealed blind FT predictions')
    decisions = json.loads(payload(path.with_name(DECISIONS), seal['decisions_sha256']))
    stock, _, _, routes, stock_pin = frozen_stock(config)
    early = original_votes(config, stock)
    no_fill, abstentions = score_only_stock(config, stock)
    truth_rows, truth_pin = recover_source(inputs, read_bridge(inputs))
    labels = {row['molecule_id']: row for row in truth_rows}
    if (truth_pin != expected['truth_pin'] or stock_pin != seal['stock_sha256']
            or abstentions != seal['vt_budget_abstentions']
            or not labels.keys() == decisions.keys() == stock.keys()):
        raise ValueError('Independent source truth, stock bytes or query roster differs')
    identify = identity_function()
    answers = {mid: key_digest(identify(label['truth_smiles'])) for mid, label in labels.items()}
    rows, paired, actions = [], [], Counter()
    for mid, case in decisions.items():
        route = routes[mid]
        flag, reference = route['apex_promotion'], route['library_max']
        c45_ok = flag is False and reference is not None and reference < LOCK
        slot, _ = c45_choice(stock[mid], early[mid], c45_ok, identify)
        alt_slot, _ = c45_choice(no_fill[mid], early[mid], c45_ok, identify)
        if (case['stock'] != normalized_digests(stock[mid], identify)
                or case['c45_eligible'] is not c45_ok
                or case['slot'] != slot
                or case['score_only'] != dict(stock=normalized_digests(no_fill[mid], identify), slot=alt_slot)
                or (case['ft_eligible'], case['apex_promotion'], case['library_max']) !=
                (route['eligible'], route['apex_promotion'], route['library_max'])):
            raise ValueError('The blind stock identities or strong-reference protections differ')
        answer = answers[mid]
        arms = compose_all(case)

        def rank(order):
            return order.index(answer) + 1 if answer in order else 0

        row = dict(molecule_id=mid, scaffold=labels[mid]['scaffold_component'],
                   **{arm: rank(order) for arm, order in arms.items()})
        rows.append(row)
        actions.update(arm for arm, order in arms.items() if order != case['stock'])
        entry = next((item for item in case['ft'] if item['key'] == answer), None)
        actions['ft_true_outside_stock'] += entry is not None and answer not in case['stock']
        actions['ft_true_outside_apex'] += entry is not None and not (entry['in_pre_apex'] or entry['in_post_apex'])
        if (control := case['paired']) is not None:
            donor = control['donor']
            if (donor not in answers or donor == mid or answers[donor] == answer or not case['ft_eligible']
                    or not 0 <= control['ppm'] <= PAIRED_PPM or not 1 <= control['scans'] <= 3):
                raise ValueError('The blind wrong-spectrum control does not have independent truth or fixed budget')
            views = {side: compose_all(dict(case, **control[side])) for side in ('real', 'wrong')}
            paired.append(dict(row, **{f'{arm}_{side}': rank(order) for side, orders in views.items()
                                       for arm, order in orders.items()}))

    def assess(records, arm, baseline):
        report = summary(records, arm, baseline)
        for cut in report['cutoffs'].values():
            cut.update(gained=len(cut['gained']), lost=len(cut['lost']))
        return report

    metrics = {arm: assess(rows, arm, 'stock') for arm in COMPARISONS}
    baseline = metrics['stock']
    if (len(paired) != seal['paired_cases'] or abs(baseline['mrr25'] - expected['mrr25']) > 1e-12
            or [cut['count'] for cut in baseline['cutoffs'].values()] != expected['cutoffs']
            or {arm: actions[arm] for arm in COMPARISONS if actions[arm]} != seal['actions']):
        raise ValueError('The exact independent stock endpoints or action census differs')
    report = dict(status='scored', policy=POLICY, cases=CASES, scans=SCANS, stock_rank_parity=len(rows),
                  blind_ref=BLIND_REF, blind_seal_sha256=blind_pin, roster_truth_sha256=truth_pin, metrics=metrics,
                  against_c45={arm: assess(rows, arm, 'c45') for arm in COMBO_ARMS[-2:]},
                  vt_ablation=dict(combined_vs_vt=assess(rows, 'score_only_then_c45_ft_rank2', 'score_only'),
                                   combined_vs_c45_ft=assess(rows, 'score_only_then_c45_ft_rank2',
                                                            'c45_then_ft_rank2'),
                                   ft_vs_vt_c45=assess(rows, 'score_only_then_c45_ft_rank2', 'score_only_then_c45')),
                  paired_cases=len(paired), real_vs_wrong={arm: assess(paired, arm + '_real', arm + '_wrong')
                                                          for arm in (*COMBO_ARMS[2:], *COMPARISONS[-2:])} if paired else {},
                  stock_vt_csv_byte_parity=True, vt_budget_abstentions=abstentions,
                  actions=dict(actions), individual_rows_exported=False,
                  new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(report, result_sha256=dump(out / RESULT, report)), allow_nan=False), flush=True)


def build(stage, out, blind_pin=None):
    bridge = prospective.verified_bridge()
    archive = json.loads((prospective.REFS / '075-msg-prospective-riken-v80-source-held-2026-11-30.json').read_bytes())
    observed = archive['result']
    if ((archive['status'], archive['kaggle_status'], archive['ref'], archive['competition_submission']) !=
            ('VERIFIED_ARCHIVE', 'COMPLETE', f'{OWNER}/{prospective.ARCHIVE_SLUG}/1', False)
            or (observed['cases'], observed['scans'], observed['bridge_sha256'], observed['query_sha256']) !=
            (prospective.CASE_LIMIT, prospective.SCANS, prospective.BRIDGE_PIN,
             bridge['output_sha256']['test.parquet'])):
        raise ValueError('The original prospective RIKEN64 v80 archive is unavailable')
    config = dict(archive_ref=archive['ref'], archive_pin=archive['aggregate_sha256'],
                  gpu_pin=observed['gpu_archive_sha256'], bridge_ref=prospective.BRIDGE_REF,
                  bridge_pin=prospective.BRIDGE_PIN, query_pin=observed['query_sha256'],
                  roster_pin=bridge['roster_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(POLICY=POLICY, SEAL=SEAL, DECISIONS=DECISIONS, RESULT=RESULT, COMBO_ARMS=combo.ARMS,
                     COMPARISONS=ARMS, METRIC_PIN=replication.METRIC_PIN,
                     ARMS=c45.ARMS, BRANCHES=c45.BRANCHES, LOCK=c45.LOCK,
                     BLIND_REF=BLIND_REF, CASES=prospective.CASE_LIMIT, SCANS=prospective.SCANS,
                     V80=prospective.BASE_SHA, ARCHIVE_SEAL=original.BLIND_SEAL, ARCHIVE=original.ARCHIVE,
                     STOCK=original.STOCK, PRE=original.PRE_APEX, POST=original.POST_APEX, APEX=original.APEX,
                     ACTIONS=original.ACTIONS, LIBRARY=original.LIBRARY, PAIRED_PPM=msg.PAIRED_PPM)
    constants.update(BLIND_FILE=original.BLIND_FILE, PRE_APEX=original.PRE_APEX, POST_APEX=original.POST_APEX,
                     BLIND_SEAL=original.BLIND_SEAL, AUTHOR_SHA=prospective.BASE_SHA,
                     **{key: getattr(vt.attribution, key) for key in ('BEFORE', 'VT_RECORDS', 'VT_ROUTE', 'PRE_UNIQ', 'RULE')})
    author_merge = run_path(str(HERE.parent / 'vt_fill/build.py'))['auth_merge'](vt.attribution.AUTHOR).decode()
    mounted_helpers = functions(HERE / 'npx_head_protection.py', ('payload', 'dump', 'rankings', 'summary'))
    pieces = (mounted_helpers, getsource(archive_mounted), author_merge,
              functions(HERE / 'pc_guard_blind_score.py', ('checked_json', 'archived_rankings')),
              getsource(vt.verify_panel).replace('mounted(BLIND_SEAL, name)', 'archive_mounted(name, BLIND_SEAL)'),
              *(getsource(fn).replace('= mounted(', '= archive_mounted(')
                for fn in (ft.frozen_stock, replication.original_votes, ft.physical_queries)
                if stage == 'blind' or fn in (ft.frozen_stock, replication.original_votes)),
              *map(getsource, (c45.ranks, c45.molecular_formula, c45.nominate, crossover.c45_choice,
                               replication.key_digest, replication.normalized_digests, ft.terminal,
                               replication.compose, score_only_stock, compose_all)))
    mounts = [config['archive_ref'], config['bridge_ref']]
    if stage == 'blind':
        base = run_path(str(ft.SUPPORT / 'learned_peak_pairs.py'))
        constants.update(ADDUCT=ft.ADDUCT, META_COLUMNS=ft.META_COLUMNS, COPIES=None,
                         SOURCE_MASK=prospective.SOURCE_MASK, NEUTRAL_SHIFT={ft.ADDUCT: -1.007276},
                         **{key: base[key] for key in ('TRAIN_SHA', 'COMPETITION', 'SEED', 'MAX_REFS',
                                                       'MAX_ALTERNATIVES', 'TOL', 'SCANS_COLUMNS')})
        mask = functions(HERE.parent / 'four_arm/baseline/reference_mask.py', ('peaks', 'copied_spectrum'))
        lazy, end = mask.index('    if COPIES is None:'), mask.index('    nearby =')
        mask = mask[:lazy] + "    if COPIES is None:\n        raise ValueError('Anonymous query copies must be pinned first')\n" + mask[end:]
        mask = re.sub(r'\bpeaks\(', 'original_mask_peaks(', mask)
        prefix = ('import csv,json,math,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
                  'from functools import lru_cache\nfrom hashlib import sha256,file_digest\n'
                  'from io import BytesIO,StringIO\nfrom math import isfinite\nfrom pathlib import Path\n'
                  'import numpy as np\nimport pyarrow.parquet as pq\n'
                  'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
        prefix += '\n\n' + common['METRIC_BOOTSTRAP']
        query_source = getsource(msg.acquisition).replace('= mounted(', '= archive_mounted(')
        query_check = "not (is_ft(device) or device in ('esi-qft', 'lc-esi-qft', 'lc-esi-itft'))"
        if query_source.count(query_check) != 1:
            raise ValueError('Unexpected FT instrument condition in the donor selector')
        query_source = query_source.replace(query_check, "analyzer(device) != 'FT'")
        pieces += (f'BANK_SOURCES=frozenset({sorted(base["BANK_SOURCES"])!r})', mask,
                   functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   functions(HERE / 'native_head_training_roster.py', ('digest', 'checked')),
                   functions(ft.SUPPORT / 'harmonized_msg_peaks.py', ('verify_runtime', 'near_replica')),
                   functions(ft.SUPPORT / 'run.py', ('norm', 'peaks', 'dot', 'copy')),
                   functions(ft.SUPPORT / 'replicate.py', ('analyzer',)), query_source,
                   functions(ft.SUPPORT / 'learned_peak_pairs.py',
                             ('file_sha', 'pin', 'source_train', 'code_hash', 'is_ft', 'fetch', 'matches')),
                   *map(getsource, (ft.index_ft, ft.ranked_ft, evidence, shared_references, predict)),
                   f'predict({config!r})')
        slug, outputs, competitions = SLUG, [SEAL, DECISIONS], [base['COMPETITION']]
    else:
        if not re.fullmatch(r'[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Use the exact detached blind seal SHA-256')
        source = json.loads((prospective.REFS / '075-riken64-msg-truth-source-v2-2026-11-30.json').read_bytes())
        baseline = json.loads((prospective.REFS / '075-riken64-msg-onslate-source-grade-2026-11-30.json').read_bytes())
        truth_pin = source['result']['roster_truth_sha256']
        if (source['status'] != 'VERIFIED_PROOF' or source['kaggle_status'] != 'COMPLETE'
                or baseline['status'] != 'VERIFIED' or baseline['kaggle_status'] != 'COMPLETE'
                or truth_pin != baseline['result']['truth_proof']['roster_truth_sha256']
                or source['result']['bridge_sha256'] != config['bridge_pin']):
            raise ValueError('The detached native RIKEN truth commitment is unavailable')
        with TemporaryDirectory() as temporary:
            package = Path(temporary) / 'source'
            prior = truth.build('source', package, version=2)
            if any(source[key] != prior[key] for key in ('ref', 'runtime_sha256', 'metadata_sha256')):
                raise ValueError('The already verified source-truth runtime differs')
            prefix, invocation = (package / 'run.py').read_text().rsplit('\nprove(', 1)
            if not invocation.startswith("out, 'source',"):
                raise ValueError('The detached source-truth main entry point differs')
            competitions = json.loads((package / 'kernel-metadata.json').read_bytes())['competition_sources']
        prefix += '\nimport csv,math\nfrom io import BytesIO,StringIO\nfrom math import isfinite'
        stock = baseline['result']['metrics']['stock']
        expected = dict(truth_pin=truth_pin, mrr25=stock['mrr25'],
                        cutoffs=[stock['cutoffs'][str(k)]['count'] for k in (1, 5, 25)])
        pieces += (getsource(score), f'score({config!r}, {expected!r}, {blind_pin!r})')
        mounts.append(constants['BLIND_REF'])
        slug, outputs = SLUG + '-score', [RESULT]
    code = '\n\n'.join((prefix, '\n'.join(f'{key}={value!r}' for key, value in constants.items()), *pieces)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(outputs=outputs, device='CPU', new_model_requests=0,
                         raw_rows_in_package=False, detached_truth=stage == 'grade', timeout_seconds=2400),
                         version=BLIND_VERSION if stage == 'blind' else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
