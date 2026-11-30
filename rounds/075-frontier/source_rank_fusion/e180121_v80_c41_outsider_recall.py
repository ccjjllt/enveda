"""Seal a controlled E180121 C41 candidate recall probe and its detached grade."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as original
from e18096_v80_native_stage_grade import identity_digest
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'zhuating'
SLUG = 'enveda-075-e180121-c41-outsiders'
BLIND_REF = f'{OWNER}/{SLUG}-blind/1'
SEAL = 'e180121_c41_outsiders_seal.json'
PLAN = 'e180121_c41_outsiders_plan.json'
SCORE = 'e180121_c41_outsiders_score.json'
ARMS = ('c41', 'measured', 'shifted', 'residual', 'wrong')
POLICY = (
    'Freeze up to four identities from the first twelve archived C41 positions, absent from the terminal slate '
    'and matching its first neutral formula. On verified weak-library rows without APEX promotion, compare each '
    'offer with the first same-formula terminal candidate at ranks 6–10. The original scans must exactly match '
    'both archived native requests. Evaluate the same candidate packet with the original two models for measured '
    'spectra, symmetric fragment ±0.375 Da shifts with unchanged precursor, and an available same-acquisition '
    'wrong-spectrum donor at 10 ppm. Both model gaps must exceed five percent of their original interdecile spans. '
    'The residual arm also requires this margin after subtracting the averaged shifted gap. Use maximin model '
    'support with earlier C41 position for ties. Keep the original first five, insert at most one candidate at '
    'rank six, and truncate to the original width. Independent grading checks exact rank parity and excludes '
    'same-identity and same-scaffold wrong-spectrum pairs.'
)


def shift_fragments(spectra, offset):
    shifted = []
    for scan in spectra:
        peaks = [(float(mz) + offset, intensity) for mz, intensity in zip(scan['mz'], scan['it'], strict=True)
                 if 0 < float(mz) + offset < scan['prec']]
        if not peaks:
            return []
        shifted.append(dict(scan, mz=[peak[0] for peak in peaks], it=[peak[1] for peak in peaks]))
    return shifted


def candidate_offers(slate, early, identify):
    composition = formula(slate[0]) if slate else None
    if not composition:
        return None, []
    anchor = next((literal for literal in slate[5:10] if formula(literal) == composition), None)
    occupied = set(map(identify, slate))
    offers = []
    if anchor is not None:
        for literal in early[:12]:
            key = identify(literal)
            if key is not None and key not in occupied and formula(literal) == composition:
                offers.append(literal)
                occupied.add(key)
                if len(offers) == 4:
                    break
    return anchor, offers


def choose_donor(mid, selected, scans):
    keys = [native_key(scan) for scan in selected]
    if None in keys or len(set(keys)) != len(keys) or not keys:
        return None, []
    options = []
    for candidate, entries in scans.items():
        if candidate == mid or len(entries) != len(selected):
            continue
        by_key = {native_key(scan): scan for _, scan in entries}
        if set(keys) != by_key.keys():
            continue
        wrong = [by_key[key] for key in keys]
        gaps = [abs(a['prec'] - b['prec']) / a['prec'] for a, b in zip(selected, wrong, strict=True)]
        if max(gaps) <= 1e-5 and all((a['mz'], a['it']) != (b['mz'], b['it'])
                                    for a, b in zip(selected, wrong, strict=True)):
            options.append((max(gaps), candidate, wrong))
    if not options:
        return None, []
    _, donor, spectra = min(options)
    return donor, spectra


def prepare(data):
    from numpy import quantile

    stock, early, scans, protected, lanes, runtime = data
    identify = identity_function()
    rows, packet, counts = {}, [], Counter()
    for mid, slate in sorted(stock.items()):
        terminal = list(map(identify, slate))
        row = dict(stock=[identity_digest(key) for key in terminal], offers=[], launches={}, donor=None)
        rows[mid] = row
        if protected[mid] or not 6 <= len(slate) <= 25 or None in terminal or len(set(terminal)) != len(terminal):
            counts['protected_or_irregular_stock'] += 1
            continue
        anchor, offers = candidate_offers(slate, early[mid], identify)
        row['offers'] = [identity_digest(identify(literal)) for literal in offers]
        if not offers:
            counts['no_offers'] += 1
            continue
        measured = [scan for _, scan in scans[mid]]
        if any(lanes[model][0].get(mid, {}).get('spectra') != measured for model in MODELS):
            counts['missing_exact_archived_request'] += 1
            continue
        if not all(finite_score(scan['prec']) and scan['prec'] > 0 for scan in measured):
            counts['missing_precursor'] += 1
            continue
        native_scores = [lanes[model][1].get(mid, {}) for model in MODELS]
        common = sorted(set(native_scores[0]) & native_scores[1].keys())
        common = [literal for literal in common if all(finite_score(lane[literal]) for lane in native_scores)]
        if len(common) < 5:
            counts['missing_score_span'] += 1
            continue
        lo, hi = quantile([[lane[literal] for literal in common] for lane in native_scores], [.1, .9], axis=1)
        spans = [float(span) for span in hi - lo]
        if any(not finite_score(span) or span <= 0 for span in spans):
            counts['missing_score_span'] += 1
            continue
        minus, plus = (shift_fragments(measured, offset) for offset in (-.375, .375))
        if not minus or not plus:
            counts['missing_shift_support'] += 1
            continue
        donor, wrong = choose_donor(mid, measured, scans)
        views = dict(measured=measured, minus=minus, plus=plus)
        if wrong:
            views['wrong'] = wrong
        literals = [anchor, *offers]
        row.update(donor=donor, spans=spans, literals=literals)
        for view, spectra in views.items():
            request_id = f'{mid}:{view}'
            packet.append(dict(mid=request_id, spectra=spectra, cands=literals))
            row['launches'][view] = request_id
        counts.update(requested=1, wrong_requested=bool(wrong), offers=len(offers))
    return rows, packet, dict(counts), runtime


def choose(gaps):
    minimum = [min(pair) for pair in gaps]
    return max((i for i, margin in enumerate(minimum, 1) if margin >= .05),
               key=lambda i: (minimum[i - 1], -i), default=0)


def score_offers(row, scores):
    variants = dict.fromkeys(ARMS, 0)
    if not row['launches']:
        return variants, False, False
    anchor, *offers = row['literals']
    variants['c41'] = 1
    gaps = {}
    for view, request in row['launches'].items():
        lanes = [scores[model][request] for model in MODELS]
        if any(not finite_score(lane[literal]) for lane in lanes for literal in row['literals']):
            continue
        gaps[view] = [[(lane[literal] - lane[anchor]) / span for lane, span in zip(lanes, row['spans'], strict=True)]
                      for literal in offers]
    common = {'measured', 'minus', 'plus'} <= gaps.keys()
    if not common:
        return dict.fromkeys(ARMS, 0), False, False
    shifted = [[(left + right) / 2 for left, right in zip(minus, plus, strict=True)]
               for minus, plus in zip(gaps['minus'], gaps['plus'], strict=True)]
    contrasted = [[min(real, real - null) for real, null in zip(real_row, null_row, strict=True)]
                  for real_row, null_row in zip(gaps['measured'], shifted, strict=True)]
    variants.update(measured=choose(gaps['measured']), shifted=choose(shifted), residual=choose(contrasted),
                    wrong=choose(gaps['wrong']) if 'wrong' in gaps else 0)
    return variants, True, 'wrong' in gaps


def predict():
    if any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('The GPU prediction must remain label free')
    rows, packet, counts, runtime = prepare(load_panel(CONFIG))
    if len(rows) != CASES or len(packet) > 4 * CASES or len({row['mid'] for row in packet}) != len(packet):
        raise ValueError('The sealed E180121 roster or score budget changed')
    packages = mounted_models(inputs)
    helpers = {model: original_helper(package, model) for model, package in packages.items()}
    with TemporaryDirectory(dir=out) as directory:
        work = Path(directory)
        requests = work / 'request.json'
        wire = json.dumps(packet).encode()
        requests.write_bytes(wire)
        scores, workers = run_forward(packet, spectral_array_bytes(requests, allow_empty=True), packages, helpers,
                                      runtime, work)
    plans = {}
    for mid, row in rows.items():
        variants, support, wrong = score_offers(row, scores)
        plans[mid] = dict(stock=row['stock'], offers=row['offers'], variants=variants, support=support,
                          wrong_support=wrong, donor=row['donor'])
    raw = (json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / PLAN).write_bytes(raw)
    seal = dict(status='sealed', policy=POLICY, no_labels=True, competition_submission=False, config=CONFIG,
                cases=CASES, scans=SCANS, requests=len(packet), request_sha256=sha256(wire).hexdigest(), workers=workers,
                counts=counts, supported=sum(row['support'] for row in plans.values()),
                wrong_supported=sum(row['wrong_support'] for row in plans.values()), plan_sha256=sha256(raw).hexdigest())
    (out / SEAL).write_text(json.dumps(seal, allow_nan=False) + '\n')
    print(json.dumps(seal, allow_nan=False), flush=True)


def comparison(rows, arm, baseline):
    if not rows:
        return dict(queries=0)
    report = summary(rows, arm, baseline)
    for cutoff in report['cutoffs'].values():
        cutoff.update(gained=len(cutoff.pop('gained')), lost=len(cutoff.pop('lost')))
    return report


def grade(pin):
    blind_path = file_for(inputs, BLIND_REF, BLIND_SEAL)
    seal = json.loads(checked(blind_path, pin).read_bytes())
    if (seal['status'], seal['policy'], seal['config'], seal['cases'], seal['scans'],
        seal['no_labels'], seal['competition_submission']) != ('sealed', POLICY, CONFIG, CASES, SCANS, True, False):
        raise ValueError('The sealed label-free E180121 plan differs from the frozen experiment')
    requests, workers = seal['requests'], seal['workers']
    if (type(requests) is not int or not 0 <= requests <= 4 * CASES or (not requests and workers)
            or (requests and (set(workers) != set(MODELS) or any(
                worker['device'] != 'cuda' or worker['n_mols'] != requests
                or not 2 * requests <= worker['n_cands'] <= 5 * requests
                or not 0 <= worker['n_scored'] <= worker['n_cands']
                or worker['request_sha256'] != seal['request_sha256'] for worker in workers.values())
                or len({worker['n_cands'] for worker in workers.values()}) != 1))):
        raise ValueError('The two native reports must cover the exact common candidate requests')
    plans = json.loads(checked(blind_path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    root, files = archive_manifest(inputs, CONFIG)
    terminal_path = root / 'koushik_stock.csv'
    stock = original_slates(checked(terminal_path, files[terminal_path.name]).read_bytes())
    early = json.loads(checked(root / CONFIG['early'], files[CONFIG['early']]).read_bytes())['pubchem']
    actions_name = 'pc_guard_blind_actions.json'
    actions = json.loads(checked(root / actions_name, files[actions_name]).read_bytes())
    truth, alignment, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                          TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (truth_pin != TRUTH_SHA or alignment != dict(exact_compact_scan_bindings=SCANS,
                                                    distinct_peak_signatures=SCANS, ambiguous_scan_signatures=0)
            or len(stock) != CASES or not stock.keys() == plans.keys() == truth.keys() == actions.keys()
            or not stock.keys() <= early.keys()):
        raise ValueError('The independently qualified terminal, plan and true rosters differ')
    expected = json.loads(checked(file_for(inputs, C41['ref'], C41['file']), C41['pin']).read_bytes())
    if (expected['pins']['stock_sha256'], expected['roster_truth_sha256'], expected['matched_stock_orders']) != (
            files[terminal_path.name], truth_pin, CASES):
        raise ValueError('The previous independent score used different exact inputs')
    identify = identity_function()
    rows = []
    for mid, plan in sorted(plans.items()):
        slate = stock[mid]
        identities = list(map(identify, slate))
        allowed = (actions[mid]['guarded_no_apex_weak'] and 6 <= len(slate) <= 25
                   and None not in identities and len(set(identities)) == len(identities))
        _, offers = candidate_offers(slate, early[mid]['pc'], identify) if allowed else (None, [])
        offers = [identity_digest(identify(literal)) for literal in offers]
        if (plan['stock'] != list(map(identity_digest, identities)) or plan['offers'] != offers
                or set(plan['variants']) != set(ARMS) or type(plan['support']) is not bool
                or type(plan['wrong_support']) is not bool
                or (plan['wrong_support'] and (plan['donor'] not in truth or plan['donor'] == mid
                                               or not plan['support']))
                or plan['variants']['c41'] != int(plan['support'])):
            raise ValueError('The blind candidates or protected rows differ from their frozen archive')
        label = truth[mid]
        key = identity_digest(label['identity'])
        donor = truth.get(plan['donor'])
        paired = bool(plan['wrong_support'] and label['scaffold'] and donor['scaffold']
                      and donor['scaffold'] != label['scaffold'] and donor['identity'] != label['identity'])
        before = plan['stock']
        ranks = dict(molecule_id=mid, scaffold=label['scaffold'] or mid,
                     stock=before.index(key) + 1 if key in before else 0, eligible=bool(offers),
                     available=key in offers, supported=plan['support'], paired=paired)
        for arm, choice in plan['variants'].items():
            if (type(choice) is not int or not 0 <= choice <= len(offers)
                    or (choice and (not plan['support'] or (arm == 'wrong' and not plan['wrong_support'])))):
                raise ValueError('A blind nomination exceeds its offers or lacks physical support')
            after = (before[:5] + [offers[choice - 1]] + before[5:-1]) if choice else before
            if after[:5] != before[:5] or len(after) != len(before):
                raise ValueError('A nomination modified the frozen leading five or output width')
            ranks[arm] = after.index(key) + 1 if key in after else 0
        rows.append(ranks)
    baseline = comparison(rows, 'stock', 'stock')
    if (not isclose(baseline['mrr25'], expected['metrics']['all']['stock_mrr25'], rel_tol=0, abs_tol=1e-12)
            or baseline['cutoffs'][25]['count'] != CASES - 15):
        raise ValueError('The detached grade did not reproduce the stock terminal ranks and misses')
    misses = [row for row in rows if not row['stock']]
    matched = [row for row in rows if row['paired']]
    supported = [row for row in rows if row['supported']]
    report = dict(status='scored', policy=POLICY, cases=CASES, scans=SCANS, original_rank_parity=CASES,
                  competition_submission=False, blind_seal_sha256=pin, roster_truth_sha256=truth_pin,
                  stock_misses=len(misses), stock_misses_with_offers=sum(row['eligible'] for row in misses),
                  correct_offers_in_stock_misses=sum(row['available'] for row in misses),
                  supported_correct_offers_in_stock_misses=sum(row['available'] and row['supported'] for row in misses),
                  stock=baseline, arms={arm: comparison(rows, arm, 'stock') for arm in ARMS if arm != 'wrong'},
                  common_physical_support={arm: comparison(supported, arm, 'stock') for arm in ARMS if arm != 'wrong'},
                  measured_vs_shifted=comparison(supported, 'measured', 'shifted'),
                  residual_vs_c41=comparison(supported, 'residual', 'c41'),
                  measured_vs_wrong=comparison(matched, 'measured', 'wrong'),
                  labels_exported=False, individual_rows_exported=False)
    result_sha = emit(out / SCORE, report)
    print(json.dumps(dict(result_sha256=result_sha, result=report), allow_nan=False), flush=True)


def build(stage, out, blind_pin):
    cfg = original.frozen_config()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    datasets = [common['WHEEL'] + '/1']
    mounts = [cfg['archive'], cfg['bridge']]
    constants = dict(CONFIG=cfg, ARMS=ARMS, POLICY=POLICY, PLAN=PLAN, SCORE=SCORE,
                     MODELS=split.forward.MODELS, NATIVE_FILES=original.NATIVE_FILES,
                     CASES=cfg['cases'], SCANS=cfg['scans'])
    helper_files = HERE / 'sim_pair_real_blind.py'
    blind = stage == 'blind'
    if blind:
        constants.update(SEAL=SEAL, MODEL_PINS=split.forward.MODEL_PINS)
        forward = getsource(split.forward.run_forward)
        if forward.count('(5000, 3000)') != 1:
            raise ValueError('The pinned worker deadline source changed')
        runtime = (
            'import csv,glob,json,os,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
            'from math import isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
            'inputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            common['METRIC_BOOTSTRAP'], original.declarations(constants),
            functions(helper_files, ('file_for', 'checked', 'original_slates')),
            functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file')),
            functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
            functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
            functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
            functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
            functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
            split.forward.installer(), forward.replace('(5000, 3000)', '(1250, 900)'),
            *map(getsource, (split.native.read_lane, split.load_panel)), 'load_configured_panel = load_panel',
            *map(getsource, (original.archive_manifest, original.load_panel, split.native_key, split.e180_head.formula,
                             identity_digest, shift_fragments, candidate_offers, choose_donor, prepare, choose,
                             score_offers, predict)),
            'predict()',
        )
        datasets.append(split.forward.ASSET)
        image, code_file, output = split.forward.GPU_IMAGE, 'experiment.ipynb', SEAL
    else:
        import re

        if not blind_pin or not re.fullmatch('[a-f0-9]{64}', blind_pin):
            raise ValueError('Independent scoring requires the exact completed blind aggregate SHA-256')
        truth = public_grade.verified_truth()
        c41 = original.verified_c41(cfg, original.DEFAULT_C41)
        if not c41:
            raise ValueError('The detached stock score must already be verified')
        constants.update(BLIND_REF=BLIND_REF, BLIND_SEAL=SEAL, C41=c41, TRUTH=truth,
                         TRUTH_SHA=public_grade.TRUTH_SHA)
        runtime = (
            'import csv,re\nfrom collections import defaultdict\nfrom io import StringIO\nfrom math import isclose',
            *proof.proof_runtime(common, 'public'), 'out=Path("/kaggle/working")', original.declarations(constants),
            functions(helper_files, ('file_for', 'original_slates')),
            functions(HERE / 'npx_head_protection.py', ('summary',)),
            functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('emit',)),
            *map(getsource, (original.archive_manifest, split.e180_head.formula, identity_digest, candidate_offers,
                             comparison, grade)),
            f'grade({blind_pin!r})',
        )
        mounts.extend((BLIND_REF, c41['ref']))
        datasets.append(truth['compact_ref'])
        image, code_file, output = common['IMAGE'], 'run.py', SCORE
    suffix = 'blind' if blind else 'score'
    slug = f'{SLUG}-{suffix}'
    code = '\n\n'.join(runtime) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file=code_file, language='python',
                kernel_type='notebook' if blind else 'script', is_private=True, enable_gpu=blind,
                enable_internet=False, competition_sources=[], kernel_sources=mounts, dataset_sources=datasets,
                docker_image=image)
    if blind:
        meta['machine_shape'] = 'NvidiaTeslaT4'
        notebook = dict(nbformat=4, nbformat_minor=5, metadata={'kernelspec': dict(
            name='python3', display_name='Python 3', language='python')}, cells=[
                dict(cell_type='code', id='e180121-c41-outsiders', metadata={}, outputs=[], execution_count=None,
                     source=code.splitlines(keepends=True))])
        code = json.dumps(notebook, allow_nan=False) + '\n'
    return write_package(out, meta, code.encode(), dict(outputs=[output, PLAN] if blind else [output],
                                                       labels_mounted=not blind, timeout_seconds=3000 if blind else 1200))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
