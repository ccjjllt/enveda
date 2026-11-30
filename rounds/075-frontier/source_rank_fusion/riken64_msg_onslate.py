"""Prospective same-formula MSG rank-one rescue on the sealed RIKEN64 v80 slate."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import pc_guard_blind_score as archived
import riken_c45_terminal_witness as c45
import riken_msg_prospective_v80_archive as prospective
import riken_v80_ft_terminal_transfer as ft
import riken_v80_msg_terminal as msg
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / 'library_support'
OWNER = 'zhuating'
SLUG = 'enveda-075-riken64-msg-onslate'
BLIND_REF = f'{OWNER}/{SLUG}-blind/1'
LABEL_REF = 'jiyujia/enveda-075-msg-prospective-riken-labels/1'
SEAL = 'riken64_msg_onslate_seal.json'
PLAN = 'riken64_msg_onslate_identity_orders.json'
RESULT = 'riken64_msg_onslate_score.json'
POLICY = (
    'Freeze a same-formula swap between original v80 terminal rank 1 and one of ranks 2–5. '
    'The same candidate must reach cosine .90 and beat the measured incumbent and other measured '
    'same-formula top-five candidates by .08 on each of two non-near-copy queries. '
    'Keep finite library_max < .825, observed original APEX non-promotion, complete native stages, '
    'and the original C45 head priority. Keep the verified native v80 stock as the denominator. '
    'Compare the old novelty-only rank 1/2/25 rules using this same stock, MSG bank and query near-copy '
    'mask, excluding original stock and both original APEX slates from novel candidates. '
    'No appended legacy FT intervention or its extra reference deduplication is replicated here. '
    'Real predictions are independent of wrong-donor assignment. Compare wrong and real acquisitions '
    'only at equal scan counts and 10 ppm in the same reference pool, and require distinct truths '
    'after scoring. No label inputs to blind prediction; no new model requests or competition submission.'
)


def identity_digest(identity):
    if identity is None:
        raise ValueError('Invalid official metric identity')
    return sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()


def onslate_slot(stock, scans, bank, identify):
    formula = molecular_formula(stock[0])
    if not formula:
        return 0
    rivals = {identify(smiles): slot for slot, smiles in enumerate(stock[:5], 1)
              if molecular_formula(smiles) == formula}
    references = {key: refs for key, refs in bank.items() if key in rivals}
    incumbent = identify(stock[0])
    if incumbent not in references or len(references) < 2:
        return 0
    supporters = defaultdict(list)
    for mass, query in scans:
        hits = aligned_candidates([(mass, query)], references)
        measured = {identify(hit['smiles']): hit['score'] for hit in hits}
        if len(measured) < 2 or incumbent not in measured:
            continue
        winning, score = max(measured.items(), key=lambda item: item[1])
        runner_up = max(value for key, value in measured.items() if key != winning)
        if winning != incumbent and score >= HEAD_SCORE and score - runner_up >= HEAD_MARGIN:
            supporters[rivals[winning]].append(query)
    qualified = [slot for slot, views in supporters.items()
                 if any(not near_replica(left, right) for i, left in enumerate(views) for right in views[i + 1:])]
    return qualified[0] if len(qualified) == 1 else 0


def frozen_c45(config, stock, route, identify):
    path = mounted(config['archive_ref'].split('/')[1], ARCHIVE_SEAL)
    gpu = json.loads(payload(path.with_name(ARCHIVE), config['gpu_pin']))
    pins = gpu['hashes']
    audit = json.loads(payload(path.with_name(C45_AUDIT), pins[C45_AUDIT]))
    early = rankings(payload(path.with_name(BASELINE), pins[BASELINE]))
    if (audit['baseline_sha256'] != pins[BASELINE] or audit['metric_source_sha256'] != METRIC_PIN
            or audit['monotone_rank_assertions_passed'] is not True or early.keys() != stock.keys()):
        raise ValueError('The original C45 proof does not bind these exact stock decisions')
    branch = dict.fromkeys(BRANCHES, ())
    return {mid: bool(nominate(order, early[mid], branch, not route[mid]['eligible'], identify)['slots']['early_only'])
            for mid, order in stock.items()}


def variant(stock, scans, references, blocked, protected, identify):
    if protected:
        return dict.fromkeys(VARIANTS, stock)
    fixed = stock.copy()
    slot = onslate_slot(stock, scans, references, identify)
    if slot:
        fixed[0], fixed[slot - 1] = fixed[slot - 1], fixed[0]
    novelty = aligned_candidates(scans, {key: refs for key, refs in references.items() if key not in blocked})
    injected = proposals(stock, novelty, False, identify)
    return dict(onslate=fixed, **{f'novel_{k}': v for k, v in injected.items()})


def predict(out, cfg):
    verify_runtime()
    if any(inputs.rglob('prospective_score_labels.json')):
        raise ValueError('Detached labels must never enter this blind replay')
    stock, before, after, route, stock_pin = frozen_stock(cfg['archive'])
    identify, census = identity_function(), Counter()
    protected = frozen_c45(cfg['archive'], stock, route, identify)
    roster = acquisition(cfg['archive'], set(stock), census)
    table = peak_asset(inputs, cfg['asset'], cfg['asset_meta'])
    bank = new_bank(table, roster, {mid: dict(eligible=value['eligible'], blocked=set())
                                   for mid, value in route.items()}, identify, census)
    result = {}
    for mid, (real, paired, wrong, donor, ppm) in roster.items():
        order = stock[mid]
        blocked = set(map(identify, [*order, *before[mid], *after[mid]]))
        guard = protected[mid] or not route[mid]['eligible']
        refs = selected_references(real, None, bank[mid], {}, census)
        main = variant(order, real, refs, blocked, guard, identify)
        paired_arms = None
        if paired is not None:
            refs = selected_references(real, wrong, bank[mid], {}, census)
            paired_arms = {name: variant(order, scans, refs, blocked, guard, identify)
                           for name, scans in (('real', paired), ('wrong', wrong))}
        order_hashes = lambda slate: [identity_digest(identify(smiles)) for smiles in slate]
        result[mid] = dict(stock=order_hashes(order), eligible=route[mid]['eligible'], protected=guard,
                           primary={arm: order_hashes(slate) for arm, slate in main.items()},
                           paired=None if paired_arms is None else
                           {side: {arm: order_hashes(slate) for arm, slate in variants.items()}
                            for side, variants in paired_arms.items()},
                           donor=donor, donor_ppm=ppm, paired_scans=len(wrong) if wrong else 0)
    for arm in VARIANTS:
        census[arm + '_actions'] = sum(case['primary'][arm] != case['stock'] for case in result.values())
    census['eligible_cases'] = sum(case['eligible'] for case in result.values())
    census['protected_cases'] = sum(case['protected'] for case in result.values())
    pred = dump(out / PLAN, result)
    info = dict(status='sealed', config=cfg, stock_sha256=stock_pin, plan_sha256=pred, policy=POLICY,
                cases=CASES, scans=SCANS, counts=dict(census), no_labels=True,
                no_new_model_requests=True, competition_submission=False)
    pin = dump(out / SEAL, info)
    print(json.dumps(dict(info, seal_sha256=pin), allow_nan=False), flush=True)


def grade(out, cfg):
    verify_runtime()
    path = mounted(cfg['blind_ref'].split('/')[1], SEAL)
    blind = json.loads(payload(path, cfg['blind_pin']))
    if (blind['status'] != 'sealed' or blind['policy'] != POLICY or not blind['no_labels']
            or not blind['no_new_model_requests'] or blind['competition_submission']
            or (blind['cases'], blind['scans']) != (CASES, SCANS)
            or blind['config']['archive']['bridge_pin'] != BRIDGE_PIN):
        raise ValueError('Expected sealed same-slate MSG decisions')
    cases = json.loads(payload(path.with_name(PLAN), blind['plan_sha256']))
    bridge_path = mounted(BRIDGE_REF.split('/')[1], 'acquisition_bridge_seal.json')
    bridge = json.loads(payload(bridge_path, BRIDGE_PIN))
    path = mounted(cfg['label_ref'].split('/')[1], 'prospective_labels_seal.json')
    label_seal = json.loads(payload(path, cfg['label_pin']))
    label_pin = label_seal.pop('label_sha256')
    if label_seal != dict(bridge, status='LABELS_SEALED', labels_exported=True):
        raise ValueError('Detached truth was not independently reconstructed from the same bridge')
    truth_rows = json.loads(payload(path.with_name('prospective_score_labels.json'), label_pin))
    identify = identity_function()
    labels = {r['molecule_id']: (identity_digest(identify(r['truth_smiles'])), r['scaffold_component'])
              for r in truth_rows}
    if (len(truth_rows) != CASES or labels.keys() != cases.keys()
            or len({truth for truth, _ in labels.values()}) != CASES
            or len({scaffold for _, scaffold in labels.values()}) != CASES):
        raise ValueError('The detached independent-case mapping changed')
    rows, paired_rows = [], []
    for mid, case in cases.items():
        truth, scaffold = labels[mid]
        stock = case['stock']
        rank = lambda order: order.index(truth) + 1 if truth in order else 0

        def ranks_for(arms):
            if set(arms) != set(VARIANTS):
                raise ValueError('Incomplete experiment arms')
            for name, slate in arms.items():
                changed = [i for i, (a, b) in enumerate(zip(stock, slate)) if a != b]
                if (len(slate) != len(stock) or len(set(slate)) != len(stock)
                        or not 1 <= len(stock) <= 25 or case['protected'] and changed
                        or name in ('novel_rank2', 'novel_rank25') and slate[0] != stock[0]
                        or name == 'onslate' and (set(stock) != set(slate)
                            or changed and (len(changed) != 2 or changed[0] != 0 or changed[1] >= 5))):
                    raise ValueError('A stock protection, candidate set, or transposition differs')
            return {arm: rank(slate) for arm, slate in arms.items()}

        row = dict(molecule_id=mid, scaffold=scaffold, stock=rank(stock), **ranks_for(case['primary']))
        rows.append(row)
        donor = case['donor']
        if donor is not None:
            if (donor == mid or donor not in labels or labels[donor][0] == truth
                    or not 0 <= case['donor_ppm'] <= PAIRED_PPM or case['paired_scans'] < 1):
                raise ValueError('Wrong-scan control is not independent')
            left, right = (ranks_for(case['paired'][side]) for side in ('real', 'wrong'))
            if case['eligible']:
                paired_rows.append(dict(row, **{f'{arm}_{side}': rank for side, ranks in
                                                (('real', left), ('wrong', right)) for arm, rank in ranks.items()}))
        elif case['paired'] is not None or case['paired_scans']:
            raise ValueError('Unbound wrong-scan control')

    def aggregate(records, arm, baseline):
        metric = summary(records, arm, baseline)
        for values in metric['cutoffs'].values():
            values.update(gained=len(values['gained']), lost=len(values['lost']))
        return metric

    result = dict(status='scored', scope=POLICY, cases=CASES, scans=SCANS, blind_sha256=cfg['blind_pin'],
                  label_sha256=label_pin, paired_cases=len(paired_rows), counts=blind['counts'],
                  metrics={arm: aggregate(rows, arm, 'stock') for arm in ('stock', *VARIANTS)},
                  paired={arm: aggregate(paired_rows, f'{arm}_real', f'{arm}_wrong') for arm in VARIANTS}
                  if paired_rows else {}, individual_rows_exported=False, competition_submission=False)
    print(json.dumps(dict(result, result_sha256=dump(out / RESULT, result)), allow_nan=False), flush=True)


def build(stage, out, blind_pin=None, label_pin=None):
    readings = prospective.REFS
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    bridge = prospective.verified_bridge()
    pkg = dict(case_count=prospective.CASE_LIMIT, scan_count=prospective.SCANS)
    constants = {key: globals()[key] for key in ('SEAL', 'PLAN', 'RESULT', 'POLICY')}
    constants.update(CASES=prospective.CASE_LIMIT, SCANS=prospective.SCANS, BRIDGE_PIN=prospective.BRIDGE_PIN,
                     BRIDGE_REF=prospective.BRIDGE_REF, PAIRED_PPM=msg.PAIRED_PPM,
                     VARIANTS=('onslate', *(f'novel_rank{s}' for s in msg.SLOTS)))
    loader = functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'rankings', 'dump'))
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    if stage == 'blind':
        archive = json.loads((readings / '075-msg-prospective-riken-v80-source-held-2026-11-30.json').read_bytes())
        verified = archive.get('result', {})
        if (archive['status'] != 'VERIFIED_ARCHIVE' or archive['kaggle_status'] != 'COMPLETE'
                or archive['ref'] != f'{OWNER}/{prospective.ARCHIVE_SLUG}/1'
                or (verified.get('cases'), verified.get('scans')) != (constants['CASES'], constants['SCANS'])
                or verified['bridge_sha256'] != prospective.BRIDGE_PIN
                or verified['query_sha256'] != bridge['output_sha256']['test.parquet']):
            raise ValueError('The exact prospective v80 archive must verify before blind packaging')
        asset = json.loads((readings / '075-harmonized-msg-peaks-2026-11-30.json').read_bytes())['stages']['assets']
        if asset['status'] != 'VERIFIED' or asset['ref'].split('/')[0] != OWNER:
            raise ValueError('Missing independently released same-owner MassSpecGym reference peaks')
        asset_meta = asset['result']['metadata']
        constants.update(ARCHIVE_SEAL=archived.BLIND_SEAL, ARCHIVE=archived.ARCHIVE, STOCK=archived.STOCK,
                         PRE=archived.PRE_APEX, POST=archived.POST_APEX, APEX=archived.APEX, ACTIONS=archived.ACTIONS,
                         LIBRARY=archived.LIBRARY, **{k: getattr(c45, k) for k in
                         ('V80', 'C45_AUDIT', 'BASELINE', 'METRIC_PIN', 'ARMS', 'BRANCHES')})
        base = run_path(str(SUPPORT / 'learned_peak_pairs.py'))
        constants.update(**{k: base[k] for k in ('SEED', 'MAX_REFS', 'MAX_ALTERNATIVES', 'TOL', 'SCANS_COLUMNS')},
                         ASSET='msg_public_peaks.parquet', ASSET_SEAL='msg_public_peaks_seal.json',
                         SOURCE_COUNTS=asset['result']['sources'], EXPECTED_ADDUCTS=asset['result']['adducts'],
                         FIELDS=tuple(asset_meta['preserved_columns']), RELEASE_SHA=asset_meta['release_sha256'],
                         RELEASE_MD5=asset_meta['release_md5'],
                         **{k: getattr(msg, k) for k in ('SLOTS', 'MIN_SCORE', 'HEAD_SCORE', 'HEAD_MARGIN', 'HEAD_SCANS')})
        cfg = dict(archive=dict(archive_ref=archive['ref'], archive_pin=archive['aggregate_sha256'],
                                gpu_pin=verified['gpu_archive_sha256'], bridge_ref=prospective.BRIDGE_REF,
                                bridge_pin=prospective.BRIDGE_PIN, query_pin=verified['query_sha256']),
                   asset=dict(ref=asset['ref'], sha256=asset['result_sha256']), asset_meta=asset_meta)
        logic = (functions(SUPPORT / 'run.py', ('norm', 'peaks', 'dot')),
                 functions(SUPPORT / 'replicate.py', ('analyzer',)), "def is_ft(device):\n    return analyzer(device) == 'FT'",
                 functions(SUPPORT / 'learned_peak_pairs.py', ('file_sha', 'pin', 'kernel_file', 'code_hash', 'matches')),
                 functions(SUPPORT / 'harmonized_msg_peaks.py', ('peak_asset', 'verify_runtime', 'near_replica')),
                 *(getsource(fn) for fn in (ft.frozen_stock, ft.terminal, c45.ranks, c45.molecular_formula, c45.nominate,
                                           msg.acquisition, msg.new_bank, msg.selected_references, msg.aligned_candidates,
                                           msg.proposals, onslate_slot, frozen_c45, variant, predict)),
                 f'predict(out, {cfg!r})')
        owner, mounts, outputs = OWNER, [archive['ref'], prospective.BRIDGE_REF, asset['ref']], [SEAL, PLAN]
    else:
        if any(not re.fullmatch(r'[0-9a-f]{64}', val or '') for val in (blind_pin, label_pin)):
            raise ValueError('Detached grading needs both actual sealed package hashes')
        cfg = dict(blind_ref=BLIND_REF, blind_pin=blind_pin, label_ref=LABEL_REF, label_pin=label_pin)
        logic = (functions(SUPPORT / 'harmonized_msg_peaks.py', ('verify_runtime',)),
                 functions(HERE / 'npx_head_protection.py', ('summary',)),
                 getsource(grade), f'grade(out, {cfg!r})')
        owner, mounts, outputs = 'jiyujia', [BLIND_REF, prospective.BRIDGE_REF, LABEL_REF], [RESULT]
    prelude = ('import csv,json,math,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256,file_digest\nfrom io import BytesIO,StringIO\n'
               'from pathlib import Path\nimport numpy as np\nimport pyarrow.parquet as pq\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    code = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                         loader, identity, getsource(identity_digest), *logic)) + '\n'
    slug = f'{SLUG}-{stage}'
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    compile(code, slug, 'exec')
    return write_package(out, meta, code.encode(), dict(**pkg, outputs=outputs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-pin')
    cli.add_argument('--label-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
