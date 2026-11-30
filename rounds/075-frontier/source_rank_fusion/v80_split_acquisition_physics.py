"""Build a bounded blind split-acquisition v80 comparison and a detached score."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e18096_v80_native_stage_grade as e180
import e18096_v80_c41_physical_head as e180_head
import mb110_v80_first_formula_physics as forward
import pc_guard_blind_score as riken
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import riken_pc_dual_margin_replay as native
import timstof_np_v2_e18096 as panel


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUGS = {'blind': 'enveda-075-v80-split-acquisition', 'grade': 'enveda-075-v80-split-acquisition-score'}
SEAL = 'v80_split_acquisition_seal.json'
PLAN = 'v80_split_acquisition_positions.json'
RESULT = 'v80_split_acquisition_score.json'
ARMS = ('pooled_head', 'split_head', 'pooled_five', 'split_five')
GPU_TIMEOUT = 2400
REPLAY_TIMEOUT = 1200
REPLAY_WORKER_LIMITS = (500, 400)
POLICY = (
    'Leave the original slate unchanged unless there is verified no APEX promotion and finite original library '
    'strength below .825. Candidate identities must already be on the exact terminal slate and carry the same '
    'neutral formula as the incumbent. Head challenges are early top-five witnesses already at ranks 2–5. '
    'Separately consider the best early top-five witness at final ranks 6–10 to exchange with rank 5, leaving '
    'the head fixed. Freeze coverage before prediction. Select at most one measured scan per finite reported '
    'native energy for an identical instrument, ion mode and adduct. Require at least two distinct native energy '
    'values with the same units and mutually compatible precursor mass. Compare pooled evidence to agreement '
    'in every individual scan using the original ICEBERG and GLACIER workers and an identical literal pool. '
    'Candidate gaps are normalized to the frozen original p90–p10 span; each model must reach .05. '
    'A metadata-matched wrong control is reported only where eligible full matched spectra exist, and any '
    'same-scaffold control pairs are removed at detached scoring. No training, candidate insertion, or submission.'
)


def frozen_inputs(blind_owner=OWNER):
    def load(name):
        return json.loads((REFS / (name + '.json')).read_bytes())

    e180_receipt = load('075-e18096-v80-native-stage-score-2026-11-30')
    e180_bridge = load('075-e18096-v80-source-held-2026-11-30')['stages']['bridge']
    e180_grade = e180_receipt['stages']['grade']
    riken_receipt = load('075-riken-pc-guard-v80-archive-2026-11-29')
    riken_bridge = load('075-riken-pc-guard-acquisition-bridge-2026-11-29')
    riken_trace = load('075-riken-v80-terminal-loss-map-2026-11-30')['result']
    riken_replay = load('075-riken-pc-dual-margin-2026-11-29')
    ea = e180_grade['result']['archive']
    rb = riken_receipt['blind_seal']
    if (e180_grade['status'] != 'VERIFIED' or e180_bridge['status'] != 'VERIFIED'
            or e180_bridge['seal_sha256'] != ea['bridge_sha256'] or riken_receipt['status'] != 'SCORED'
            or riken_receipt['gpu_status'] != 'COMPLETE' or riken_receipt['grade_status'] != 'COMPLETE'
            or riken_bridge['status'] != 'BRIDGED' or riken_bridge['seal_sha256'] != rb['bridge_sha256']
            or riken_trace['archive_ref'] != riken_receipt['gpu_ref'] or ea['source_sha256'] != riken.V80_SHA):
        raise ValueError('Require the independent exact v80 panel seals and original stock grades')
    lane_receipt = riken_replay['prediction']
    if (riken_replay['status'] != 'VERIFIED' or riken_replay['kernel_status'] != 'COMPLETE'
            or riken_replay['archive_ref'] != riken_receipt['gpu_ref']
            or riken_replay['archive_seal_sha256'] != riken_receipt['blind_seal_sha256']
            or lane_receipt['inputs']['archive_pin'] != riken_receipt['blind_seal_sha256']
            or lane_receipt['inputs']['bridge_pin'] != rb['bridge_sha256']
            or lane_receipt['gpu_archive_sha256'] != rb['gpu_archive_sha256']
            or lane_receipt['original_predictions_sha256'] != rb['predictions_sha256']
            or (lane_receipt['status'], lane_receipt['cases'], lane_receipt['scans'],
                lane_receipt['no_labels'], lane_receipt['new_model_requests']) != ('sealed', 80, 212, True, 0)):
        raise ValueError('The independently sealed RIKEN native worker files do not bind the original archive')
    lane_names = {f'{model}_work/{model}{suffix}' for model in forward.MODELS
                  for suffix in ('_in.json', '_out.json', '_out.json.meta.json')}
    riken_pins = {name: digest for lane in lane_receipt['lane_artifacts'].values()
                  for name, digest in lane['hashes'].items()}
    e180_pins = {name: ea['stage_files'][name] for name in sorted(lane_names)}
    if riken_pins.keys() != lane_names or any(not re.fullmatch('[a-f0-9]{64}', pin)
                                             for pin in (*e180_pins.values(), *riken_pins.values())):
        raise ValueError('Both panels must pin the six exact original native worker files')
    e180_bridge_ref = e180_bridge['ref']
    if blind_owner == 'ccjjllt':
        mirror = load('075-e18096-v80-archive-relay-2026-11-30')
        suffix = e180_bridge_ref.split('/', 1)[1]
        if (mirror['status'] != 'VERIFIED' or mirror['source_ref'] != e180_bridge_ref or mirror['dataset_version'] != 1
                or mirror['ref'] != f'{blind_owner}/{suffix}' or mirror['archive_ref'] != ea['ref']
                or mirror['source_seal_sha256'] != ea['bridge_sha256']
                or mirror['files']['acquisition_bridge_seal.json'] != ea['bridge_sha256']
                or mirror['files']['test.parquet'] != ea['query_sha256']
                or mirror['labels_mounted'] or mirror['competition_submission']):
            raise ValueError('Expected the already verified byte-exact anonymous bridge on ccjjllt')
        e180_bridge_ref = mirror['ref']
    elif blind_owner != OWNER:
        raise ValueError('Only owners with a verified exact anonymous bridge are supported')
    return {
        'e18096': dict(cases=96, scans=241, archive=ea['ref'], seal=ea['seal_sha256'], gpu=ea['gpu_archive_sha256'],
                       source=ea['source_sha256'], query=ea['query_sha256'], bridge=e180_bridge_ref,
                       bridge_pin=ea['bridge_sha256'], early='e004_candidate_inputs.json',
                       early_pin=ea['stage_files']['e004_candidate_inputs.json'],
                       stock_pin=ea['stage_files']['koushik_stock.csv'], native_pins=e180_pins,
                       grade=(e180_grade['ref'], e180.RESULT, e180_grade['result_sha256'], e180.ROWS,
                              e180_grade['result']['rows_sha256'], 'terminal')),
        'riken80': dict(cases=80, scans=212, archive=riken_receipt['gpu_ref'], seal=riken_receipt['blind_seal_sha256'],
                       gpu=rb['gpu_archive_sha256'], source=riken.V80_SHA, query=rb['query_sha256'],
                       bridge=riken_bridge['kernel'], bridge_pin=rb['bridge_sha256'],
                       early='baseline_submission.csv', early_pin=riken_trace['stage_hashes']['c45'],
                       stock_pin=riken_trace['stage_hashes']['final'], native_pins=riken_pins,
                       grade=(riken_receipt['grade_ref'], riken.RESULT, riken_receipt['result_sha256'], riken.ROWS,
                              riken_receipt['result']['rows_sha256'], 'stock')),
    }


def load_panel(cfg):
    import pyarrow.parquet as pq

    path = file_for(inputs, cfg['archive'], 'pc_guard_blind_seal.json')
    blind = json.loads(checked(path, cfg['seal']))
    gpu = json.loads(checked(path.with_name('pc_guard_gpu_archive.json'), cfg['gpu']))
    for seal in (blind, gpu):
        if (seal['status'], seal['cases'], seal['scans'], seal['query_sha256']) != (
                'sealed', cfg['cases'], cfg['scans'], cfg['query']):
            raise ValueError('The original competition candidate archive has a different roster')
    if (blind['stock_last'] is not True or blind['new_model_requests'] or blind['gpu_archive_sha256'] != cfg['gpu']
            or blind['bridge_sha256'] != cfg['bridge_pin'] or gpu['source_sha256'] != cfg['source']):
        raise ValueError('Original source bridge or full v80 execution binding changed')
    native_pins = cfg['native_pins']
    if any(gpu['hashes'].get(name, pin) != pin for name, pin in native_pins.items()):
        raise ValueError('Original archive and independent native worker file hashes disagree')
    pins = {**gpu['hashes'], **native_pins}

    def archived(name):
        return checked(path.parent / name, pins[name])

    if pins['koushik_stock.csv'] != cfg['stock_pin']:
        raise ValueError('The stock output differs from the detached grade')
    stock = original_slates(archived('koushik_stock.csv'))
    early_bytes = checked(path.with_name(cfg['early']), cfg['early_pin'])
    early = ({mid: row['pc'] for mid, row in json.loads(early_bytes)['pubchem'].items()}
             if cfg['early'].endswith('json') else original_slates(early_bytes))
    bridge_path = file_for(inputs, cfg['bridge'], 'acquisition_bridge_seal.json')
    bridge = json.loads(checked(bridge_path, cfg['bridge_pin']))
    if (bridge['status'], bridge['cases'], bridge['scans'], bridge['output_sha256']['test.parquet']) != (
            'BRIDGED', cfg['cases'], cfg['scans'], cfg['query']):
        raise ValueError('Expected exactly the original measured scans')
    scans = bridge_scans(bridge_path, bridge)
    scan_ids = [sid for group in scans.values() for sid, _ in group]
    if scans.keys() != stock.keys() or not stock.keys() <= early.keys() or len(stock) != cfg['cases'] or (
            len(scan_ids) != cfg['scans'] or len(set(scan_ids)) != cfg['scans']):
        raise ValueError('Archive, upstream witness or scan roster differ')

    apex = json.loads(archived('pc_guard_apex_provenance.json'))
    actions = json.loads(archived('pc_guard_blind_actions.json'))
    library = pq.read_table(BytesIO(archived('frozen_candidate_evidence.parquet')),
                            columns=['molecule_id', 'library_max']).to_pandas().groupby('molecule_id').library_max.max()
    if apex['verified_both_sources'] is not True or actions.keys() != stock.keys():
        raise ValueError('The original APEX and inner library evidence is incomplete')
    protected = {}
    for mid in stock:
        maximum = library.get(mid)
        strength = maximum if maximum is not None and isfinite(maximum) else None
        promotion = apex['observed'].get(mid)
        protected[mid] = promotion is not False or strength is None or strength >= .825
        if (promotion is not None and type(promotion) is not bool
                or actions[mid]['apex_promotion'] is not promotion or actions[mid]['library_max'] != strength
                or actions[mid]['guarded_no_apex_weak'] is not (not protected[mid])):
            raise ValueError('Original APEX/library eligibility differs from the frozen action')
    lanes = {model: read_lane(path.parent, model, stock) for model in MODELS}
    runtime = {}
    for model, lane in lanes.items():
        if any(pins[name] != value for name, value in lane[2]['hashes'].items()):
            raise ValueError('The archived CUDA inputs or scores differ from the pinned stage')
        meta = json.loads(archived(f'{model}_work/{model}_out.json.meta.json'))
        runtime[model] = {key: meta[key] for key in ('rdkit', 'torch')}
    return stock, early, scans, protected, lanes, runtime


def native_key(scan):
    units = str(scan['ce_units']).strip().casefold()
    if units not in ('nce', 'ev') or not scan['instrument'] or not scan['adduct'] or not scan['mode']:
        return None
    value = re.sub(r'\s*(?:eV|NCE|%)\s*$', '', str(scan['ce_orig']), flags=re.I).strip('[]() ')
    if not re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', value) or float(value) <= 0 or not isfinite(float(value)):
        return None
    return (scan['instrument'], scan['adduct'], scan['mode'], units), float(value)


def selected_scans(entries):
    groups = defaultdict(dict)
    for sid, scan in entries:
        key = native_key(scan)
        if key is not None and finite_score(scan['prec']) and scan['prec'] > 0:
            group, energy = key
            groups[group].setdefault(energy, (sid, scan))
    eligible = []
    for by_energy in groups.values():
        pairs = list(by_energy.values())
        masses = [scan['prec'] for _, scan in pairs]
        if len(pairs) >= 2 and max(masses) - min(masses) <= min(masses) * 1e-5:
            eligible.append(pairs)
    return max(eligible, key=len, default=[])


def matched_pairs(anchor, candidates, mid):
    keys = [native_key(scan) for _, scan in anchor]
    options = []
    for other, group in candidates.items():
        if other == mid:
            continue
        index = {native_key(scan): scan for _, scan in group}
        if any(key not in index for key in keys):
            continue
        scans = [index[key] for key in keys]
        gaps = [abs(a['prec'] - b['prec']) / a['prec'] for (_, a), b in zip(anchor, scans, strict=True)]
        if max(gaps) <= 1e-5 and all((a['mz'], a['it']) != (b['mz'], b['it'])
                                    for (_, a), b in zip(anchor, scans, strict=True)):
            options.append((max(gaps), other, scans))
    return min(options, default=(None, None, []))


def plan_panel(panel, data):
    from numpy import quantile

    stock, early, scans, protected, lanes, runtime = data
    identity = identity_function()
    selected = {mid: selected_scans(entries) for mid, entries in scans.items()}
    selected = {mid: choices for mid, choices in selected.items() if choices}
    details, requests, counts = {}, [], Counter()
    for mid, slate in sorted(stock.items()):
        details[mid] = dict(size=len(slate), donor=None, reason='protected', pairs=None, controls={})
        if protected[mid]:
            counts['protected'] += 1
            continue
        if mid not in selected:
            details[mid]['reason'] = 'no_measured_energy_pair'
            counts['no_measured_energy_pair'] += 1
            continue
        measured = [scan for _, scan in scans[mid]]
        if any(lane[0].get(mid, {}).get('spectra') != measured for lane in lanes.values()):
            details[mid]['reason'] = 'no_exact_lane'
            counts['no_exact_lane'] += 1
            continue
        score_lanes = [lanes[model][1].get(mid, {}) for model in MODELS]
        common = sorted(set(score_lanes[0]) & score_lanes[1].keys())
        early_ranks = {key: slot for slot, literal in reversed(list(enumerate(early[mid][:5], 1)))
                       if (key := identity(literal)) is not None}
        identities = set(map(identity, slate))
        if len(common) < 5 or not slate or None in identities or len(identities) != len(slate):
            details[mid]['reason'] = 'no_original_common_scores'
            counts['no_original_common_scores'] += 1
            continue
        lo, hi = quantile([[score[s] for s in common] for score in score_lanes], [.1, .9], axis=1)
        spans = [float(n) for n in hi - lo]
        if any(not isfinite(n) or n <= 0 for n in spans):
            details[mid]['reason'] = 'no_original_common_scores'
            counts['no_original_common_scores'] += 1
            continue
        pools = {}
        for name, anchor, end in (('head', 1, 5), ('five', 5, 10)):
            if len(slate) <= anchor or slate[anchor - 1] not in common:
                continue
            structure = formula(slate[anchor - 1])
            prior = early_ranks.get(identity(slate[anchor - 1]), 6)
            options = [i for i in range(anchor + 1, min(len(slate), end) + 1)
                       if slate[i - 1] in common and structure is not None and formula(slate[i - 1]) == structure
                       and early_ranks.get(identity(slate[i - 1]), 6) < prior]
            if name == 'five' and options:
                options = [min(options, key=lambda i: (early_ranks[identity(slate[i - 1])], i))]
            if options:
                pools[name] = (anchor, options)
        if not pools:
            details[mid]['reason'] = 'no_early_supported_challenge'
            counts['no_early_supported_challenge'] += 1
            continue
        slots = sorted({i for anchor, choices in pools.values() for i in (anchor, *choices)})
        if len(slots) > 6:
            raise ValueError('Frozen comparison exceeded six literals')
        literals = [slate[slot - 1] for slot in slots]
        view = [scan for _, scan in selected[mid]]
        dest = f'{panel}:{mid}'
        _, donor, wrong = matched_pairs(selected[mid], selected, mid)
        arms = {'pooled': [view], 'split': [[scan] for scan in view]}
        if wrong:
            arms.update(wrong_pooled=[wrong], wrong_split=[[scan] for scan in wrong])
        keys = {}
        for name, spans_of_scans in arms.items():
            keys[name] = []
            for index, blocks in enumerate(spans_of_scans):
                request_id = f'{dest}:{name}:{index}'
                requests.append(dict(mid=request_id, spectra=blocks, cands=literals))
                keys[name].append(request_id)
        details[mid].update(reason='scored', donor=donor, launch=keys, pools=pools,
                            literals=dict(zip(slots, literals, strict=True)), spans=spans,
                            energy_count=len(view))
        counts.update(scored=1, wrong=bool(wrong), measured_energy_acquisitions=len(view),
                      head='head' in pools, five='five' in pools)
    return details, requests, dict(counts), runtime


def choose(case, identifiers, scores, pool):
    anchor, positions = case['pools'][pool]
    incumbent = case['literals'][anchor]
    candidates = {}
    for slot in positions:
        literal = case['literals'][slot]
        gaps = []
        for identifier in identifiers:
            for model, span in zip(MODELS, case['spans'], strict=True):
                lane = scores[model][identifier]
                gaps.append((lane[literal] - lane[incumbent]) / span)
        if min(gaps) >= .05:
            candidates[slot] = min(gaps)
    return max(candidates, key=lambda slot: (candidates[slot], -slot), default=0)


def supported_pair(case, scores, pool, prefix=''):
    launches = case.get('launch', {})
    identifiers = [item for stage in ('pooled', 'split') for item in launches.get(prefix + stage, [])]
    if not identifiers or pool not in case['pools']:
        return False
    anchor, positions = case['pools'][pool]
    return all(finite_score(scores[model][key][case['literals'][i]])
               for model in MODELS for key in identifiers for i in (anchor, *positions))


def predict():
    plans, requests, counts, runtimes = {}, [], {}, []
    for name, cfg in CONFIG.items():
        plans[name], packet, counts[name], runtime = plan_panel(name, load_panel(cfg))
        runtimes.append(runtime)
        requests.extend(packet)
    # Each original query adds at most one pooled replay plus its selected scans and corresponding wrong control.
    if len(requests) > 1258 or len({row['mid'] for row in requests}) != len(requests) or any(
            len(row['cands']) > 6 for row in requests):
        raise ValueError('Split-acquisition job exceeded the fixed packet cap')
    if any(runtime != runtimes[0] for runtime in runtimes[1:]):
        raise ValueError('The two sealed native runtime versions differ')
    packets = sha256(json.dumps(requests).encode()).hexdigest()
    packages = mounted_models(inputs)
    helpers = {model: original_helper(package, model) for model, package in packages.items()}
    with TemporaryDirectory(dir=out) as directory:
        work = Path(directory)
        path = work / 'request.json'
        path.write_bytes(json.dumps(requests).encode())
        scores, receipt = run_forward(requests, spectral_array_bytes(path, allow_empty=True), packages, helpers,
                                      runtimes[0], work)
    output = {}
    for panel, cases in plans.items():
        rows = {}
        for mid, case in sorted(cases.items()):
            variants, paired = {}, {}
            for pool in ('head', 'five'):
                real = supported_pair(case, scores, pool)
                paired[pool] = real and supported_pair(case, scores, pool, 'wrong_')
                for path, supported in (('', real), ('wrong_', paired[pool])):
                    for treatment in ('pooled', 'split'):
                        arm = path + treatment
                        variants[f'{arm}_{pool}'] = choose(case, case['launch'][arm], scores, pool) if supported else 0
                counts[panel][f'{pool}_common_support'] = counts[panel].get(f'{pool}_common_support', 0) + real
            rows[mid] = dict(size=case['size'], donor=case['donor'], reason=case['reason'], slots=variants,
                             wrong_support=paired)
        output[panel] = rows
    raw = (json.dumps(output, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if REPLAY is not None:
        fields = ('device', 'n_cands', 'n_mols', 'n_scored', 'rdkit', 'torch')
        fingerprints = {model: {key: value[key] for key in fields} for model, value in receipt.items()}
        if (len(requests) != REPLAY['requests'] or packets != REPLAY['request_sha256']
                or sha256(raw).hexdigest() != REPLAY['plan_sha256'] or counts != REPLAY['counts']
                or fingerprints != REPLAY['worker_fingerprints']):
            raise ValueError('The shortened Kaggle run did not reproduce the full verified original plan')
    (out / PLAN).write_bytes(raw)
    report = dict(status='sealed', no_labels=True, competition_submission=False, policy=POLICY,
                  inputs={name: {k: v for k, v in cfg.items() if k != 'grade'} for name, cfg in CONFIG.items()},
                  counts=counts, request_sha256=packets, requests=len(requests), plan_sha256=sha256(raw).hexdigest(),
                  workers=receipt)
    (out / SEAL).write_text(json.dumps(report, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)


def aggregate(rows, arm, baseline):
    result = summary(rows, arm, baseline)
    for counts in result['cutoffs'].values():
        counts.update(gained=len(counts['gained']), lost=len(counts['lost']))
    return result


def grade(pin):
    path = file_for(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(path, pin))
    expected = {name: {key: value for key, value in cfg.items() if key != 'grade'} for name, cfg in CONFIG.items()}
    if (seal['status'], seal['no_labels'], seal['competition_submission'], seal['policy'], seal['inputs']) != (
            'sealed', True, False, POLICY, expected):
        raise ValueError('The actual detached slot plan is not the frozen experiment')
    plans = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']))
    _, _, e180_truth, audit = load_partition()
    if (audit['excluded'] or audit['both_scaffold_disjoint'] != 7 or audit['source_hashes'] != E180_LABEL_PINS
            or e180_truth.keys() != plans['e18096'].keys()):
        raise ValueError('The independent E18096 label and scaffold reconstruction changed')
    groups = {}
    for panel, cfg in CONFIG.items():
        ref, filename, report_pin, rows_name, rows_pin, column = cfg['grade']
        report_path = file_for(inputs, ref, filename)
        prior = json.loads(checked(report_path, report_pin))
        matched_archive = (prior['archive']['seal_sha256'] == cfg['seal'] if panel == 'e18096'
                           else prior['blind_seal_sha256'] == cfg['seal'])
        if prior['status'] != 'scored' or prior['rows_sha256'] != rows_pin or not matched_archive:
            raise ValueError('Original truth ranks lack the frozen score seal')
        previous = list(csv.DictReader(StringIO(checked(report_path.with_name(rows_name), rows_pin).decode())))
        labels = {row['molecule_id']: row for row in previous}
        if len(labels) != cfg['cases'] or labels.keys() != plans[panel].keys():
            raise ValueError('The blind and detached original rosters differ')
        scaffolds = ({mid: value['scaffold'] for mid, value in e180_truth.items()} if panel == 'e18096'
                     else {mid: value['scaffold'] for mid, value in labels.items()})
        rows = []
        for mid, case in plans[panel].items():
            label = labels[mid]
            original = int(label[column])
            distinct = (case['donor'] is not None and bool(scaffolds[mid]) and bool(scaffolds[case['donor']])
                        and scaffolds[case['donor']] != scaffolds[mid])
            by_arm = dict(molecule_id=mid, scaffold=scaffolds[mid] or mid, stock=original,
                          strict=label.get('scaffold_disjoint') == 'True',
                          wrong={key: supported and distinct for key, supported in case['wrong_support'].items()})
            for arm, slot in case['slots'].items():
                first = 1 if arm.endswith('head') else 5
                last = 5 if first == 1 else 10
                if slot and (case['reason'] != 'scored' or not first < slot <= min(case['size'], last)):
                    raise ValueError('A sealed transposition exceeds its frozen position bounds')
                by_arm[arm] = first if slot and original == slot else slot if slot and original == first else original
            rows.append(by_arm)
        paired = {mode: [row for row in rows if row['wrong'][mode]] for mode in ('head', 'five')}
        groups[panel] = dict(cases=len(rows), wrong_pairs={key: len(group) for key, group in paired.items()},
                             original_rank_parity=len(rows), arms={arm: aggregate(rows, arm, 'stock') for arm in ARMS},
                             split_vs_pooled={end: aggregate(rows, f'split_{end}', f'pooled_{end}')
                                              for end in ('head', 'five')},
                             real_vs_wrong={arm: aggregate(paired[mode], arm, f'wrong_{arm}') for arm in ARMS
                                            if (mode := arm.rsplit('_', 1)[-1]) and paired[mode]})
        if panel == 'e18096':
            strict = [row for row in rows if row['strict']]
            if len(strict) != 7:
                raise ValueError('The original double scaffold-isolation subset changed')
            groups[panel]['strict_scaffold'] = {arm: aggregate(strict, arm, 'stock') for arm in ARMS}
    result = dict(status='scored', competition_submission=False, blind_seal_sha256=pin, counts=seal['counts'],
                  panels=groups, policy=POLICY)
    (out / RESULT).write_text(json.dumps(result, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)


def verified_replay():
    path = REFS / '075-v80-split-acquisition-blind-v2-2026-11-30.json'
    receipt = json.loads(path.read_bytes())
    result = receipt['result']
    if (receipt['ref'] != f"ccjjllt/{SLUGS['blind']}/2" or receipt['status'] != 'VERIFIED_BLIND'
            or receipt['kaggle_status'] != 'COMPLETE' or result['status'] != 'sealed'
            or result['no_labels'] is not True or result['competition_submission'] is not False
            or set(result['workers']) != set(forward.MODELS) or not 1 <= result['requests'] <= 1258):
        raise ValueError('A shortened same-account replay requires the verified complete original T4 packet')
    fields = ('device', 'n_cands', 'n_mols', 'n_scored', 'rdkit', 'torch')
    expected = {key: result[key] for key in ('requests', 'request_sha256', 'plan_sha256', 'counts')}
    expected['worker_fingerprints'] = {model: {key: value[key] for key in fields}
                                       for model, value in result['workers'].items()}
    return expected


def build(stage, out, blind_pin=None, blind_owner=OWNER, blind_version=1, verified_short_replay=False):
    if blind_version != 1 and (blind_owner, blind_version) != ('ccjjllt', 2):
        raise ValueError('Only the ccjjllt input-manifest repair has a second blind version')
    if verified_short_replay and (stage, blind_owner, blind_version) != ('blind', OWNER, 1):
        raise ValueError('The quota-bounded replay runs once on the independent scoring account')
    config = frozen_inputs(blind_owner)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    blind_ref = f"{blind_owner}/{SLUGS['blind']}/{blind_version}"
    constants = dict(CONFIG=config, BLIND_REF=blind_ref, SEAL=SEAL, PLAN=PLAN, RESULT=RESULT,
                     ARMS=ARMS, POLICY=POLICY)
    prelude = ('import csv,glob,json,os,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO,StringIO\n'
               'from math import isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    datasets = [common['WHEEL'] + '/1']
    helpers = [functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates'))]
    if stage == 'blind':
        # Labels and their references are excluded from all GPU metadata and code.
        constants['CONFIG'] = {name: {k: v for k, v in cfg.items() if k != 'grade'} for name, cfg in config.items()}
        constants.update(MODELS=forward.MODELS, MODEL_PINS=forward.MODEL_PINS)
        constants['REPLAY'] = verified_replay() if verified_short_replay else None
        native_forward = getsource(forward.run_forward)
        if native_forward.count('(5000, 3000)') != 1:
            raise ValueError('The original worker timeout declaration changed')
        worker_limits = REPLAY_WORKER_LIMITS if verified_short_replay else (1100, 850)
        native_forward = native_forward.replace('(5000, 3000)', repr(worker_limits))
        helpers.extend((
            functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            getsource(e180_head.formula),
            functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans', 'payload_file')),
            functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest',)),
            functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
            functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
            functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
            functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
            forward.installer(), native_forward, getsource(native.read_lane),
            *map(getsource, (load_panel, native_key, selected_scans, matched_pairs, plan_panel, choose,
                             supported_pair, predict))))
        refs = [cfg[key] for cfg in config.values() for key in ('archive', 'bridge')]
        datasets.append(forward.ASSET)
        if blind_owner == 'ccjjllt':
            bridge_dataset = config['e18096']['bridge']
            refs.remove(bridge_dataset)
            datasets.append(bridge_dataset)
        image, code_file, entry, outputs = forward.GPU_IMAGE, 'experiment.ipynb', 'predict()', [SEAL, PLAN]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Score requires the exact label-free seal SHA-256')
        constants.update({key: getattr(panel, key) for key in ('PANEL', 'C41', 'PRIOR', 'FOLDS', 'COMPACT', 'PINS', 'SCAN_COLUMNS')})
        constants['E180_LABEL_PINS'] = e180.verified_inputs(False)[0]['label_inputs']
        helpers.extend((
            functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('hill', 'mounted', 'digest')),
            "def checked_json(path, pin):\n    return json.loads(checked(path, pin))",
            'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
            'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
            functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe')),
            functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            getsource(panel.load_partition).replace('checked(', 'checked_json('),
            functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(aggregate), getsource(grade)))
        refs = [blind_ref, *[case['grade'][0] for case in config.values()],
                panel.PANEL, panel.C41, panel.PRIOR]
        datasets.extend((panel.FOLDS, panel.COMPACT))
        image, code_file, entry, outputs = common['IMAGE'], 'run.py', f'grade({blind_pin!r})', [RESULT]
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                           *helpers, entry)) + '\n'
    slug = SLUGS[stage]
    compile(runtime, slug, 'exec')
    owner = blind_owner if stage == 'blind' else OWNER
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file=code_file, language='python',
                    kernel_type='notebook' if stage == 'blind' else 'script', is_private=True,
                    enable_gpu=stage == 'blind', enable_internet=False, competition_sources=[],
                    kernel_sources=refs, dataset_sources=datasets, docker_image=image)
    data = runtime.encode()
    if stage == 'blind':
        metadata['machine_shape'] = 'NvidiaTeslaT4'
        metadata_kernel = dict(name='python3', display_name='Python 3', language='python')
        notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=metadata_kernel), cells=[
            dict(cell_type='code', id='v80-split', metadata={}, outputs=[], execution_count=None,
                 source=runtime.splitlines(keepends=True))])
        data = (json.dumps(notebook) + '\n').encode()
    limit = REPLAY_TIMEOUT if verified_short_replay else GPU_TIMEOUT
    return write_package(out, metadata, data, dict(outputs=outputs, labels_mounted=stage == 'grade',
                         timeout_seconds=limit if stage == 'blind' else 2400),
                         version=blind_version if stage == 'blind' else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=SLUGS)
    parser.add_argument('--blind-owner', choices=(OWNER, 'ccjjllt'), default=OWNER)
    parser.add_argument('--blind-version', choices=(1, 2), type=int, default=1)
    parser.add_argument('--verified-short-replay', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
