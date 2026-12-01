"""Replay the complete native C41 route on two frozen timsTOF cohorts."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_public_grade as e121_grade
import e180121_v80_c41_recovery as recovery
import e180121_v80_public_truth_proof as truth_proof
import e180121_v80_split_acquisition as e121
import e18096_v80_source_held_archive as e96
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SEAL = 'v80_c41_route_precedence_seal.json'
PLAN = 'v80_c41_route_precedence_orders.json'
RESULT = 'v80_c41_route_precedence_score.json'
ARMS = ('stock', 'h1', 'raw_c41', 'c41_first', 'c41_membership', 'c41_shared', 'c41_first5', 'pre_vt')
POLICY = (
    'On every fixed protonated timsTOF query, retain stock for protected APEX or library evidence and '
    'incomplete original stages. Keep the entire candidate budget. Primary places the original C41 '
    'list first and appends stock for any vacancies. Diagnostics isolate candidate membership by preserving '
    'stock order within the primary arm’s exact set, isolate rank order in shared slots, prioritize only '
    'the original C41 top five, or restore the archived complete pre-VT order. Unconditional raw C41 '
    'and prior strict H1 reproduce earlier scores. Decisions are frozen before reading labels. '
    'No fitting, new model requests or competition submission.'
)


def read_bridge_metadata(inputs, cfg):
    import pyarrow.parquet as pq

    path = file_for(inputs, cfg['bridge'], 'acquisition_bridge_seal.json')
    seal = read_json(path, cfg['bridge_pin'])
    if ((seal['status'], seal['cases'], seal['scans'], seal['scan_eV'], seal['labels_exported'],
         seal['competition_submission'], seal['output_sha256']['test.parquet'])
            != ('BRIDGED', cfg['cases'], cfg['scans'], cfg['energies'], False, False, cfg['query'])):
        raise ValueError('Unexpected anonymous timsTOF acquisition bridge')
    source = path.with_name('test.parquet')
    with source.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != cfg['query']:
            raise ValueError('Changed acquisition bytes')
    rows = pq.read_table(source, columns=['molecule_id', 'spectrum_id', 'instrument_type', 'adduct',
                                        'ionization_mode', 'collision_energy_ev',
                                        'collision_energy_orig_units']).to_pylist()
    energies, per_query, scans = Counter(), defaultdict(set), set()
    for row in rows:
        mid, sid, ce = row['molecule_id'], row['spectrum_id'], row['collision_energy_ev']
        if (not mid or not sid or sid in scans or row['instrument_type'] != 'timsTOF'
                or row['ionization_mode'] != 'positive' or row['adduct'] != '[M+H]+'
                or row['collision_energy_orig_units'] != 'eV' or len(ce or ()) != 1
                or str(ce[0]) not in cfg['energies']):
            raise ValueError('By design, every held acquisition has exact measured timsTOF eV')
        scans.add(sid)
        energies[str(ce[0])] += 1
        per_query[mid].add(ce[0])
    if (len(per_query), len(scans), len(rows), dict(energies)) != (
            cfg['cases'], cfg['scans'], cfg['scans'], cfg['energies']):
        raise ValueError('Changed anonymous acquisition coverage')
    return per_query


def read_original(inputs, cfg):
    import pyarrow.parquet as pq

    root = file_for(inputs, cfg['archive'], 'pc_guard_blind_seal.json').parent
    archive = read_json(root / 'pc_guard_blind_seal.json', cfg['seal'])
    gpu = read_json(root / 'pc_guard_gpu_archive.json', cfg['gpu'])
    expected = ('sealed', cfg['cases'], cfg['scans'], cfg['query'])
    if (any((row['status'], row['cases'], row['scans'], row['query_sha256']) != expected
            for row in (archive, gpu)) or archive['gpu_archive_sha256'] != cfg['gpu']
            or archive['stock_last'] is not True or archive['bridge_sha256'] != cfg['bridge_pin']
            or archive['new_model_requests'] != 0 or gpu['source_sha256'] != cfg['source']):
        raise ValueError('The original full GPU replay changed')
    hashes = gpu['hashes']

    def read(name):
        return checked(root / name, hashes[name])

    if hashes['koushik_stock.csv'] != cfg['stock_pin']:
        raise ValueError('The archived stock differs from the prior detached grade')
    stock = original_slates(read('koushik_stock.csv'))
    pre_vt = original_slates(read('submission_before_vt.csv'))
    early = json.loads(read('e004_candidate_inputs.json'))['pubchem']
    actions = json.loads(read('pc_guard_blind_actions.json'))
    apex = json.loads(read('pc_guard_apex_provenance.json'))
    library = pq.read_table(BytesIO(read('frozen_candidate_evidence.parquet')),
                            columns=['molecule_id', 'library_max']).to_pandas().groupby('molecule_id').library_max.max()
    status = gpu['stage_status']
    complete = (status['uniq'] == status['e180x'] == 'applied'
                and (status['npx'] == 'applied' or status['npx'] == 'gate failed: original bytes kept'
                     and hashes['pc_guard_pre_npx.csv'] == hashes['pc_guard_pre_e180x.csv']))
    if (not (stock.keys() == pre_vt.keys() == early.keys() == actions.keys())
            or apex['verified_both_sources'] is not True or len(stock) != cfg['cases']):
        raise ValueError('The stock, C41 and protection rosters differ')
    protections = {}
    for mid in stock:
        strength, promotion = library.get(mid), apex['observed'].get(mid)
        strength = float(strength) if strength is not None and isfinite(strength) else None
        weak = promotion is False and strength is not None and strength < .825
        action = actions[mid]
        if (action['apex_promotion'] is not promotion or action['library_max'] != strength
                or type(action['guarded_no_apex_weak']) is not bool):
            raise ValueError('The original library and APEX observations disagree')
        if not weak or not action['guarded_no_apex_weak']:
            protections[mid] = 'apex_or_library'
        elif not complete or (status['npx'] == 'applied' and action['complete_stages'] is not True):
            protections[mid] = 'incomplete_stage'
        else:
            protections[mid] = 'unprotected'
    return stock, pre_vt, early, protections, status


def precedence(stock, c41, pre_vt, h1, eligible):
    if not eligible:
        return (stock, h1, c41, stock, stock, stock, stock, stock)
    width = len(stock)
    primary = list(dict.fromkeys(c41 + stock))[:width]
    primary_set, stock_set, c41_set = set(primary), set(stock), set(c41)
    shared = iter(key for key in c41 if key in stock_set)
    return (stock, h1, c41, primary,
            [key for key in stock if key in primary_set] + [key for key in primary if key not in stock_set],
            [next(shared) if key in c41_set else key for key in stock],
            list(dict.fromkeys(c41[:5] + stock))[:width],
            list(dict.fromkeys(pre_vt + stock))[:width])


def freeze(cfg):
    if any(inputs.rglob('e180_not_in_train.parquet')) or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('The blind package cannot see scoring truth')
    per_query = read_bridge_metadata(inputs, cfg)
    stock, pre_vt, early, protections, status = read_original(inputs, cfg)
    if per_query.keys() != stock.keys():
        raise ValueError('The acquisition and ranking rosters differ')
    path = file_for(inputs, cfg['prior'], cfg['prior_file'])
    seal = read_json(path, cfg['prior_pin'])
    if ((seal['archive'], seal['stock_sha256'], seal['cases'], seal['scans'], seal['no_labels'],
         seal['competition_submission'], seal['plan_sha256'])
            != (cfg['archive'], cfg['stock_pin'], cfg['cases'], cfg['scans'], True, False, cfg['prior_plan'])):
        raise ValueError('The existing detached C41 and H1 orders changed')
    previous = read_json(path.with_name(cfg['prior_orders']), cfg['prior_plan'])
    if previous.keys() != stock.keys():
        raise ValueError('The existing C41 and H1 roster changed')
    identify = identity_function()

    def identities(literals):
        return list(dict.fromkeys(identity_digest(key) for literal in literals
                                  if (key := identify(literal)) is not None))

    orders, disposition, changed = {}, Counter(), Counter()
    for mid, terminal in sorted(stock.items()):
        base, c41 = identities(terminal), identities(early[mid]['pc'])
        pin = previous[mid]['orders']
        if (len(base) != len(terminal) or len(c41) > 25 or base != pin['stock'] or c41 != pin['raw_c41']
                or len(pin['h1']) != len(base) or set(pin['h1']) != set(base)):
            raise ValueError('The original candidates do not match the independently sealed C41 and H1 orders')
        reason = protections[mid]
        if reason == 'unprotected' and len(c41) < 5:
            reason = 'short_c41_route'
        exercise = reason == 'unprotected'
        arms = dict(zip(ARMS, precedence(base, c41, identities(pre_vt[mid]), pin['h1'], exercise), strict=True))
        if (any(len(values) != len(base) or len(values) != len(set(values))
                for arm, values in arms.items() if arm != 'raw_c41')
                or set(arms['c41_first']) != set(arms['c41_membership']) or set(arms['c41_shared']) != set(base)):
            raise ValueError('An experimental arm changed its intended candidate budget')
        disposition[reason] += 1
        changed.update(arm for arm in ARMS if arms[arm] != base)
        orders[mid] = dict(reason=reason, distinct_energies=len(per_query[mid]), orders=arms)
    pin = emit(out / PLAN, orders)
    report = dict(status='sealed', policy=ROUTE_POLICY, panel=cfg['panel'], cases=cfg['cases'], scans=cfg['scans'],
                  input_archive=cfg['archive'], stock_sha256=cfg['stock_pin'], prior_seal_sha256=cfg['prior_pin'],
                  original_stage_status=status, disposition=dict(disposition), actions=dict(changed),
                  orders_sha256=pin, no_labels=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=emit(out / ROUTE_SEAL, report), **report)), flush=True)


def e96_public_acquisitions(inputs, bridge_ref, bridge_pin):
    import pyarrow.parquet as pq

    path = file_for(inputs, bridge_ref, 'acquisition_bridge_seal.json')
    seal = read_json(path, bridge_pin)
    if ((seal['status'], seal['cases'], seal['scans'], seal['labels_exported'], seal['competition_submission'],
         seal['source_holdout'], seal['scan_eV'], seal['output_sha256']['test.parquet'])
            != ('BRIDGED', CASES, SCANS, False, False, ['enveda180'], ENERGIES, CONFIG['query'])):
        raise ValueError('The detached grade requires the original E18096 bridge')
    by_alias = defaultdict(list)
    query = checked(path.with_name('test.parquet'), CONFIG['query'])
    fields = ['precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    for row in pq.read_table(query, columns=['molecule_id', *fields]).to_pylist():
        by_alias[row['molecule_id']].append({k: row[k] for k in fields})
    if len(by_alias) != CASES or sum(map(len, by_alias.values())) != SCANS:
        raise ValueError('The detached E18096 roster changed')
    return by_alias


def e96_truth_digest(truth):
    if (set(truth) != {f'E96_{number:04d}' for number in range(1, CASES + 1)}
            or len({label['identity'] for label in truth.values()}) != CASES):
        raise ValueError('Expected one distinct truth identity per anonymous E18096 case')
    binding = [(mid, label['identity'], label['scaffold']) for mid, label in sorted(truth.items())]
    raw = json.dumps(binding, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(raw).hexdigest()


def grade(cfg, grade_cfg, blind_pin):
    path = file_for(inputs, grade_cfg['blind_ref'], ROUTE_SEAL)
    blind = read_json(path, blind_pin)
    actual = (blind['status'], blind['policy'], blind['cases'], blind['scans'], blind['input_archive'],
              blind['stock_sha256'], blind['prior_seal_sha256'], blind['no_labels'], blind['competition_submission'])
    expected = ('sealed', ROUTE_POLICY, cfg['cases'], cfg['scans'], cfg['archive'],
                cfg['stock_pin'], cfg['prior_pin'], True, False)
    if actual != expected or blind['new_model_requests'] != 0:
        raise ValueError('The score must bind the exact blind replay')
    orders = read_json(path.with_name(PLAN), blind['orders_sha256'])
    truth, binding, truth_pin = read_public_assignment(inputs, cfg['bridge'], cfg['bridge_pin'],
                                                       grade_cfg['compact'], grade_cfg['compact_pin'])
    if (truth_pin != grade_cfg['truth_pin'] or orders.keys() != truth.keys()
            or binding != dict(exact_compact_scan_bindings=cfg['scans'], distinct_peak_signatures=cfg['scans'],
                               ambiguous_scan_signatures=0)):
        raise ValueError('The public source does not reproduce the exact detached truth commitment')
    rows, disposition, changed = [], Counter(), Counter()
    for mid, item in sorted(orders.items()):
        group = item['orders']
        width = len(group['stock'])
        if (not 1 <= width <= 25 or set(group) != set(ARMS) or item['distinct_energies'] not in (1, 2, 3)
                or any(len(values) != len(set(values)) or len(values) > 25 for values in group.values())
                or any(len(group[arm]) != width for arm in ARMS if arm != 'raw_c41')
                or set(group['c41_first']) != set(group['c41_membership'])
                or set(group['c41_shared']) != set(group['stock'])):
            raise ValueError('An arm no longer preserves its original budget or identity set')
        if item['reason'] != 'unprotected' and any(group[arm] != group['stock'] for arm in ARMS[3:]):
            raise ValueError('A protected prediction changed')
        changed.update(arm for arm in ARMS if group[arm] != group['stock'])
        disposition[item['reason']] += 1
        answer = identity_digest(truth[mid]['identity'])
        row = dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, reason=item['reason'],
                   distinct_energies=item['distinct_energies'])
        row.update({arm: choices.index(answer) + 1 if answer in choices else 0 for arm, choices in group.items()})
        rows.append(row)
    if dict(disposition) != blind['disposition'] or dict(changed) != blind['actions']:
        raise ValueError('The frozen disposition and actions changed')

    def score_group(group):
        metrics = {}
        if group:
            for arm, baseline in (*((arm, 'stock') for arm in ARMS), ('c41_first', 'c41_membership'),
                                  ('c41_first', 'c41_shared'), ('c41_first', 'h1')):
                item = summary(group, arm, baseline)
                for counts in item['cutoffs'].values():
                    counts.update(gained=len(counts['gained']), lost=len(counts['lost']))
                metrics[f'{arm}_vs_{baseline}'] = item
        return dict(cases=len(group), metrics=metrics)

    groups = {'all': score_group(rows)}
    groups.update({name: score_group([row for row in rows if (row['reason'] == 'unprotected') == eligible])
                   for name, eligible in (('eligible', True), ('protected_or_short', False))})
    groups.update({name: score_group([row for row in rows if row['reason'] == 'unprotected'
                                      and (row['distinct_energies'] == 1) == single])
                   for name, single in (('eligible_single_energy', True), ('eligible_multi_energy', False))})
    for arm, (mrr, top1, top5, top25) in grade_cfg['parity'].items():
        metrics = groups['all']['metrics'][f'{arm}_vs_stock']
        if (abs(metrics['mrr25'] - mrr) > 1e-12
                or [metrics['cutoffs'][k]['count'] for k in (1, 5, 25)] != [top1, top5, top25]):
            raise ValueError(f'The independent original {arm} grade did not reproduce')
    report = dict(status='scored', policy=ROUTE_POLICY, cases=cfg['cases'], scans=cfg['scans'], panel=cfg['panel'],
                  original_rank_parity=cfg['cases'], truth_sha256=truth_pin, blind_seal_sha256=blind_pin,
                  groups=groups, actions=dict(changed), disposition=dict(disposition), labels_exported=False,
                  individual_rows_exported=False, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(aggregate_sha256=emit(out / ROUTE_RESULT, report), cases=cfg['cases'])), flush=True)


def config(panel):
    if panel == 'e180121':
        cfg = e121.frozen_config()
        cfg.update(energies=e121.head.source.ENERGIES, stock_pin=recovery.frozen_h1()['stock'])
        owner = 'zhuating'
    else:
        cfg = {key: value for key, value in split.frozen_inputs('ccjjllt')[panel].items() if key != 'grade'}
        cfg.update(energies=e96.ENERGIES)
        owner = 'ccjjllt'
    prior = json.loads((REFS / f'075-{panel}-v80-c41-recovery-blind-2026-11-30.json').read_bytes())
    original = prior['result']
    expected = (f'{owner}/enveda-075-{panel}-v80-c41-recovery-blind/1', 'VERIFIED_BLIND', 'COMPLETE',
                cfg['archive'], cfg['stock_pin'], cfg['cases'], cfg['scans'], True, False)
    if (prior['ref'], prior['status'], prior['kaggle_status'], original['archive'], original['stock_sha256'],
            original['cases'], original['scans'], original['no_labels'], original['competition_submission']) != expected:
        raise ValueError('Expected the same-owner verified original candidate orders')
    stem = f'{panel}_v80_c41_recovery_'
    cfg.update(panel=panel, prior=prior['ref'], prior_pin=prior['aggregate_sha256'], prior_plan=original['plan_sha256'],
               prior_file=stem + 'seal.json', prior_orders=stem + 'plan.json')
    return owner, cfg


def build(panel, stage, out, blind_pin, version=1):
    owner, cfg = config(panel)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    prelude = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
               'from io import BytesIO,StringIO\nfrom math import isfinite\nfrom pathlib import Path\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    constants = dict(CONFIG=cfg, ARMS=ARMS, ROUTE_POLICY=POLICY, ROUTE_SEAL=SEAL, PLAN=PLAN, ROUTE_RESULT=RESULT)
    files = HERE / 'sim_pair_real_blind.py'
    shared = (getsource(recovery.read_json), getsource(recovery.identity_digest),
              functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest', 'emit')))
    datasets = [common['WHEEL'] + '/1']
    kernels = []
    (datasets if panel == 'e18096' else kernels).append(cfg['bridge'])
    stem = f'enveda-075-{panel}-c41-precedence'
    if version == 2:
        failed = json.loads((REFS / '075-e18096-c41-precedence-score-2026-11-30.json').read_bytes())
        if (panel, stage, failed['ref'], failed['status'], failed['kaggle_status']) != (
                'e18096', 'grade', f'{owner}/{stem}-score/1', 'REMOTE_ERROR', 'ERROR'):
            raise ValueError('Version 2 repairs the exact failed E18096 score only')
    if stage == 'blind':
        runtime = (prelude, common['METRIC_BOOTSTRAP'], e121.declarations(constants), *shared,
                   functions(files, ('file_for', 'checked', 'original_slates')),
                   functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   *map(getsource, (read_bridge_metadata, read_original, precedence, freeze)), 'freeze(CONFIG)')
        slug, outputs = stem, [SEAL, PLAN]
        kernels.extend((cfg['archive'], cfg['prior']))
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Independent scoring requires the verified label-free seal digest')
        filename = (f'075-{panel}-v80-c41-recovery-score-v2-2026-11-30.json' if panel == 'e180121' else
                    f'075-{panel}-v80-c41-recovery-score-2026-11-30.json')
        prior = json.loads((REFS / filename).read_bytes())
        old = prior['result']
        if (prior['status'], prior['kaggle_status'], old['blind_seal_sha256'], old['stock_sha256']) not in (
                ('VERIFIED', 'COMPLETE', cfg['prior_pin'], cfg['stock_pin']),
                ('VERIFIED_SCORE', 'COMPLETE', cfg['prior_pin'], cfg['stock_pin'])):
            raise ValueError('The original detached stock and C41 scores must match')
        parity = {}
        for arm in ARMS[:3]:
            metric = old['panels']['all']['metrics'][f'{arm}_vs_stock']
            parity[arm] = (metric['mrr25'], *(metric['cutoffs'][str(k)]['count'] for k in (1, 5, 25)))
        if panel == 'e180121':
            truth = e121_grade.verified_truth()
            paired = truth_proof.proof_runtime(common, 'public')
            truth_pins = (truth['compact_ref'], truth['compact_sha256'], e121_grade.TRUTH_SHA)
        else:
            paired = (
                common['METRIC_BOOTSTRAP'],
                'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
                e121.declarations(dict(CASES=cfg['cases'], SCANS=cfg['scans'], ENERGIES=cfg['energies'],
                                       COMPACT_NAME=truth_proof.COMPACT_NAME)),
                functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe')),
                *map(getsource, (truth_proof.peak_signature, truth_proof.truth_row,
                                 e96_public_acquisitions, e96_truth_digest)),
                'read_acquisitions = e96_public_acquisitions',
                getsource(truth_proof.read_public_assignment).replace('roster_digest(by_alias, truth)', 'e96_truth_digest(truth)'),
            )
            truth_pins = (split.panel.COMPACT, split.panel.PINS['compact'], old['truth_sha256'])
        compact, compact_pin, truth_pin = truth_pins
        blind_ref = f'{owner}/{stem}/1'
        grade_cfg = dict(blind_ref=blind_ref, compact=compact, compact_pin=compact_pin, truth_pin=truth_pin, parity=parity)
        runtime = (prelude, *paired, e121.declarations(constants), *shared, functions(files, ('file_for',)),
                   functions(HERE / 'npx_head_protection.py', ('summary',)),
                   getsource(grade), f'grade(CONFIG, {grade_cfg!r}, {blind_pin!r})')
        slug, outputs = stem + '-score', [RESULT]
        kernels.append(blind_ref)
        datasets.append(compact)
    code = '\n\n'.join(runtime) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=kernels, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                                                        new_model_requests=0, device='CPU', timeout_seconds=1800),
                         version=version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=('e180121', 'e18096'))
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--version', type=int, choices=(1, 2), default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
