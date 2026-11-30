"""Shadow one licensed spectrum-library addition on the exact RIKEN v80+C45+FT slate."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys
from tempfile import TemporaryDirectory

import pc_guard_blind_score as prior
import riken_c45_terminal_witness as c45
import riken_v80_ft_terminal_transfer as ft
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / 'library_support'
OWNER = 'zhuating'
SLUG = 'enveda-075-riken-v80-msg-terminal'
SEAL = 'riken_v80_msg_terminal_seal.json'
PREDICTIONS = 'riken_v80_msg_terminal_predictions.json'
RESULT = 'riken_v80_msg_terminal_result.json'
ROWS = 'riken_v80_msg_terminal_rows.csv'
SLOTS = (2, 25, 1)
MIN_SCORE = .72
HEAD_SCORE, HEAD_MARGIN, HEAD_SCANS = .90, .08, 2
PAIRED_PPM = 10.
POLICY = (
    'On the exact RIKEN80 source-masked v80 archive reconstruct the previously scored C45-to-FT '
    'slate, requiring a byte-identical replay of the sealed C45 decision and replaying the sealed '
    'FT placement under the production thresholds. '
    'Only finite library_max < .825, confirmed original APEX non-promotion and complete stages '
    'are eligible. Test new identities absent from the combined slate and both archived APEX slates. '
    'Require four matched peaks and the original same-ion mass windows, veto query, control, '
    'prior FT and within-identity near copies, retain at most four references per identity. '
    'The paired arm uses equal scan counts, acquisition-matched 10 ppm control spectra, shared '
    'mass windows and reference pool. Insert one identity at rank 2 or the last slot while '
    'preserving the prior head and length. '
    'Test rank 1 separately at .90, .08 margin and two supporting scans with both prior C45 and '
    'FT head claims protected. No fitting, labels in the blind run, or competition submission.'
)


def old_decision(spec, seal_name, candidate_name):
    path = mounted(spec['ref'].split('/')[1], seal_name)
    seal = json.loads(payload(path, spec['pin']))
    if (seal['status'] != 'sealed' or not seal['no_labels'] or seal['competition_submission']
            or seal['new_model_requests'] or (seal['cases'], seal['scans']) != (CASES, SCANS)):
        raise ValueError('Expected an already scored exact decision on the RIKEN80 panel')
    return seal, json.loads(payload(path.with_name(candidate_name), seal['predictions_sha256']))


def original_routes(cfg):
    stock, before, after, route, stock_pin = frozen_stock(cfg['archive'])
    with TemporaryDirectory(prefix='c45-exact-') as tmp:
        path = Path(tmp)
        replay_c45(path, cfg['c45']['config'])
        c45_seal = json.loads(payload(path / C45_SEAL, cfg['c45']['pin']))
        if c45_seal['predictions_sha256'] != cfg['c45']['predictions_sha256']:
            raise ValueError('Cannot reproduce the prior C45 transpositions byte for byte')
        earlier = json.loads(payload(path / C45_PRED, cfg['c45']['predictions_sha256']))
    ft_seal, original_ft = old_decision(cfg['ft'], FT_SEAL, FT_PRED)
    if (c45_seal['stock_sha256'] != stock_pin or ft_seal['stock_sha256'] != stock_pin
            or ft_seal['config'] != cfg['archive'] or set(stock) != set(earlier) or set(stock) != set(original_ft)):
        raise ValueError('Old decisions no longer bind the same archive and query roster')
    identify = identity_function()
    output = {}
    for mid, slate in stock.items():
        a, b = earlier[mid], original_ft[mid]
        slot, target = a['slot'], b['target']
        leader = b['ft'][0] if b['ft'] else None
        checked_target = 0 if not route[mid]['eligible'] or not leader else 1 if leader['score'] >= .80 else 2 if leader['score'] >= .72 else 0
        if (a['size'] != len(slate) or b['eligible'] is not route[mid]['eligible']
                or b['apex_promotion'] is not route[mid]['apex_promotion']
                or b['library_max'] != route[mid]['library_max'] or target != checked_target
                or (slot and (a['protected'] or not 2 <= slot <= min(5, len(slate))))
                or terminal(slate, leader, target, identify) != b['terminal']):
            raise ValueError('Prior C45 and FT decisions do not replay at ' + mid)
        swapped = slate.copy()
        if slot:
            swapped[0], swapped[slot - 1] = swapped[slot - 1], swapped[0]
        combined = terminal(swapped, leader, target, identify)
        combined_keys = set(map(identify, combined))
        if None in combined_keys or len(combined) != len(slate) or len(combined_keys) != len(combined):
            raise ValueError('Invalid combined identity or candidate budget')
        blocked = combined_keys | set(map(identify, [*before[mid], *after[mid]]))
        output[mid] = dict(stock=slate, combined=combined, eligible=route[mid]['eligible'],
                           preserve_head=bool(slot or target == 1), old_ft=b['ft'], blocked=blocked)
    return output, stock_pin


def acquisition(cfg, expected, census):
    path = mounted(cfg['bridge_ref'].split('/')[1], 'acquisition_bridge_seal.json')
    seal = json.loads(payload(path, cfg['bridge_pin']))
    if (seal['status'] != 'BRIDGED' or seal['output_sha256']['test.parquet'] != cfg['query_pin']
            or (seal['cases'], seal['scans']) != (CASES, SCANS)):
        raise ValueError('Wrong exact RIKEN acquisition source')
    columns = ('molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
               'collision_energy_orig', 'collision_energy_orig_units', *SCANS_COLUMNS)
    table = pq.read_table(BytesIO(payload(path.with_name('test.parquet'), cfg['query_pin'])), columns=list(columns))
    cases = {mid: [] for mid in expected}
    spectra_ids = set()
    for row in table.to_pylist():
        mid, mass, device = row['molecule_id'], row['precursor_mz'], norm(row['instrument_type'])
        if (mid not in cases or row['spectrum_id'] in spectra_ids or row['adduct'] != '[M+H]+'
                or norm(row['ionization_mode']) != 'positive' or 'tims' in device
                or not (is_ft(device) or device in ('esi-qft', 'lc-esi-qft', 'lc-esi-itft'))
                or not math.isfinite(mass) or mass <= 40):
            raise ValueError('The archive no longer consists of positive, protonated FT acquisitions')
        spectra_ids.add(row['spectrum_id'])
        spec = peaks(row, True)
        energy = re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\s*(?:eV|NCE|%)?', str(row['collision_energy_orig']).strip(), re.I)
        signature = (device, norm(row['collision_energy_orig_units']),
                     math.floor(float(energy[1]) / 10) if energy else None)
        if spec is not None:
            cases[mid].append((mass, spec, signature, row['spectrum_id']))
    if table.num_rows != SCANS or {row['molecule_id'] for row in table.select(['molecule_id']).to_pylist()} != expected:
        raise ValueError('Original bridge scan roster changed')

    roster = {}
    for mid, scans in cases.items():
        real = [(ma, spec) for ma, spec, _, _ in scans]
        # Choose one other blinded ID and compare only acquisition-matched scans in both paired arms.
        options = []
        for other, donor in cases.items():
            if mid == other:
                continue
            used, assigned = set(), []
            for mass, view, signature, _ in scans:
                nearby = sorted((abs(mass - p) / mass * 1e6, label, measured)
                                for p, measured, acq, label in donor if acq == signature and label not in used
                                and signature[2] is not None and abs(mass - p) <= mass * PAIRED_PPM * 1e-6)
                match = next(((ppm, label, measured) for ppm, label, measured in nearby if not near_replica(view, measured)), None)
                if match is not None:
                    ppm, label, measured = match
                    used.add(label)
                    assigned.append((ppm, mass, view, measured))
            if assigned:
                options.append((-len(assigned), max(ppm for ppm, _, _, _ in assigned), other, assigned))
        if options:
            _, ppm, donor, assigned = min(options, key=lambda item: item[:3])
            paired_real = [(mass, spec) for _, mass, spec, _ in assigned]
            wrong = [(mass, spec) for _, mass, _, spec in assigned]
            census['assigned_wrong_cases'] += 1
        else:
            paired_real, wrong, donor, ppm = None, None, None, None
        roster[mid] = (real, paired_real, wrong, donor, ppm)
    return roster


def new_bank(table, roster, cases, identify, census):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    windows = sorted({(mass, mid) for mid, (real, _, _, _, _) in roster.items()
                      if cases[mid]['eligible'] for mass, _ in real})
    masses = np.asarray([mass for mass, _ in windows])
    bank = defaultdict(lambda: defaultdict(list))
    if not windows:
        return bank
    for batch in table.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            if row['adduct'] != '[M+H]+' or row['peak_count'] < 4 or row['precursor_mz'] <= 40:
                continue
            p = row['precursor_mz']
            lo = np.searchsorted(masses, (p - .002) / (1. + 1e-5), 'left')
            hi = np.searchsorted(masses, (p + .002) / (1. - 1e-5), 'right')
            if lo == hi:
                continue
            literal = row['smiles']
            mol = Chem.MolFromSmiles(literal)
            if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
                continue
            key = identify(literal)
            if key is None:
                continue
            neutral = CalcExactMolWt(mol)
            enrolled = {mid for mass, mid in windows[lo:hi] if key not in cases[mid]['blocked']
                        and abs(neutral - mass + 1.007276) <= max(.003, neutral * 1e-5)}
            if not enrolled:
                continue
            ref = peaks(row, False)
            if ref is None:
                continue
            accession = row['source_id']
            for mid in enrolled:
                bank[mid][key].append((code_hash(f'public-msg/{SEED}/{accession}'), accession, p, ref, literal))
                census['public_candidate_reference_pairs'] += 1
    return bank


def selected_references(real, wrong, candidates, old, census):
    selected = {}
    views = [spec for _, spec in [*real, *(wrong or [])]]
    for key, refs in candidates.items():
        accepted = []
        for _, accession, mass, spectrum, literal in sorted(refs, key=lambda item: item[:2]):
            if any(near_replica(spec, spectrum) for spec in views):
                census['public_query_or_control_near_copies'] += 1
            elif old.get(key) is not None and near_replica(old[key], spectrum):
                census['public_old_ft_near_copies'] += 1
            elif any(near_replica(item[2], spectrum) for item in accepted):
                census['public_within_identity_near_copies'] += 1
            else:
                accepted.append((accession, mass, spectrum, literal))
                if len(accepted) == MAX_REFS:
                    break
        if accepted:
            selected[key] = accepted
    return selected


def aligned_candidates(scans, candidates):
    result = []
    for key, refs in candidates.items():
        scores = []
        for i, (mass, query) in enumerate(scans):
            for accession, p, ref, literal in refs:
                if abs(mass - p) <= mass * 1e-5 + .002:
                    aligned = matches(query, ref)
                    if len(aligned) >= 4:
                        scores.append((math.fsum(item[0] for item in aligned), len(aligned), i, accession, literal))
        if scores:
            value, n, _, accession, literal = min(scores, key=lambda item: (-item[0], -item[1], item[3], item[2]))
            support = len({i for score, _, i, _, _ in scores if score >= MIN_SCORE})
            result.append((-value, key, n, accession, literal, support))
    return [dict(score=-score, aligned=aligned, source_id=accession, smiles=literal, supporting_scans=support)
            for score, _, aligned, accession, literal, support in sorted(result)[:MAX_ALTERNATIVES]]


def proposals(combined, candidates, protected, identify):
    chosen = candidates[0] if candidates and candidates[0]['score'] >= MIN_SCORE else None
    alternate = candidates[1]['score'] if len(candidates) > 1 else 0.
    stages = {}
    for slot in SLOTS:
        allowed = chosen is not None and len(combined) > 1
        if slot == 1:
            allowed = (allowed and not protected and chosen['score'] >= HEAD_SCORE
                       and chosen['score'] - alternate >= HEAD_MARGIN and chosen['supporting_scans'] >= HEAD_SCANS)
        edited = terminal(combined, chosen, min(slot, len(combined)), identify) if allowed else combined
        identities = set(map(identify, edited))
        if (len(edited) != len(combined) or len(identities) != len(combined) or None in identities
                or slot != 1 and edited[0] != combined[0]):
            raise ValueError('A protected head or candidate budget changed')
        stages[f'rank{slot}'] = edited
    return stages


def predict_msg(out, cfg):
    verify_runtime()
    cases, stock_pin = original_routes(cfg)
    census = Counter()
    roster = acquisition(cfg['archive'], set(cases), census)
    identify = identity_function()
    table = peak_asset(inputs, cfg['asset'], cfg['asset_meta'])
    bank = new_bank(table, roster, cases, identify, census)
    train = pq.ParquetFile(source_train(inputs))
    offsets = {x['official_row']: x['smiles'] for c in cases.values() if c['eligible'] for x in c['old_ft']}
    old = {}
    for offset, row in fetch(train, offsets, ('normalized_smiles', 'adduct', 'precursor_mz', *SCANS_COLUMNS)).items():
        if row['normalized_smiles'] != offsets[offset] or row['adduct'] != '[M+H]+':
            raise ValueError('Old FT reference row differs from the sealed prediction')
        old[offset] = peaks(row, False)
    result = {}
    for mid, (real, paired_real, wrong, donor, ppm) in roster.items():
        case = cases[mid]
        legacy = {identify(x['smiles']): old[x['official_row']] for x in case['old_ft']} if case['eligible'] else {}
        pairs = selected_references(real, wrong, bank[mid], legacy, census)
        real_candidates = aligned_candidates(real, pairs)
        paired_candidates = aligned_candidates(paired_real, pairs) if paired_real is not None else None
        wrong_candidates = aligned_candidates(wrong, pairs) if wrong is not None else None
        census['eligible'] += case['eligible']
        census['eligible_with_wrong'] += case['eligible'] and wrong is not None
        census['eligible_paired_scans_per_arm'] += len(wrong) if case['eligible'] and wrong is not None else 0
        census['public_pool_identities'] += len(pairs)
        result[mid] = dict(stock=case['stock'], combined=case['combined'],
                           eligible=case['eligible'], preserve_head=case['preserve_head'],
                           pool=[refs[0][3] for _, refs in sorted(pairs.items())], donor=donor, donor_ppm=ppm,
                           paired_scans=len(wrong) if wrong is not None else 0,
                           real=real_candidates, paired_real=paired_candidates, wrong=wrong_candidates,
                           proposed_real=proposals(case['combined'], real_candidates, case['preserve_head'], identify),
                           proposed_paired_real=proposals(case['combined'], paired_candidates, case['preserve_head'], identify)
                           if paired_candidates is not None else None,
                           proposed_wrong=proposals(case['combined'], wrong_candidates, case['preserve_head'], identify)
                           if wrong_candidates is not None else None)
    counts = dict(census)
    for arm in ('real', 'paired_real', 'wrong'):
        for slot in SLOTS:
            counts[f'{arm}_rank{slot}_actions'] = sum(
                x[f'proposed_{arm}'] is not None and x[f'proposed_{arm}'][f'rank{slot}'] != cases[mid]['combined']
                for mid, x in result.items())
    summarize = dict(status='sealed', input=cfg, stock_sha256=stock_pin, policy=POLICY, cases=CASES, scans=SCANS,
                     no_labels=True, competition_submission=False, new_model_requests=0,
                     predictions_sha256=dump(out / PREDICTIONS, result), counts=counts)
    seal_pin = dump(out / SEAL, summarize)
    print(json.dumps(dict(riken_msg_prediction_seal_sha256=seal_pin, **summarize), allow_nan=False), flush=True)


def pins():
    read = lambda name: json.loads((prior.REFS / name).read_bytes())
    current = read('075-harmonized-msg-peaks-2026-11-30.json')
    c45_run = read('075-riken-c45-terminal-witness-qingyu-2026-11-30.json')
    ft_run = read('075-riken-v80-ft-terminal-transfer-2026-11-30.json')
    combo_run = read('075-riken-v80-c45-ft-combination-2026-11-30.json')
    asset, scored = (current['stages'][stage] for stage in ('assets', 'grade'))
    blind = ft_run['stages']['blind']
    combo = combo_run['stages']['combo']
    if (any(run['status'] != 'VERIFIED' for run in (current, c45_run, ft_run, combo_run))
            or (asset['status'], scored['status']) != ('VERIFIED', 'VERIFIED')
            or scored['result']['results']['all']['union_real']['paired_scaffold_ci95'][0] <= 0
            or c45_run['prediction']['stock_sha256'] != blind['seal']['stock_sha256']
            or not 0 < combo['result']['metrics']['c45_then_ft_terminal']['mrr25']):
        raise ValueError('Expected independently verified public gain and exact old C45 and FT decisions')
    return dict(archive=blind['seal']['config'], asset=dict(ref=asset['ref'], sha256=asset['result_sha256']),
                asset_meta=asset['result']['metadata'], asset_result_sha256=scored['result_sha256'],
                c45=dict(ref=c45_run['ref'], pin=c45_run['prediction_seal_sha256'],
                         predictions_sha256=c45_run['prediction']['predictions_sha256'],
                         config=c45_run['prediction']['inputs']),
                ft=dict(ref=blind['ref'], pin=blind['prediction_seal_sha256']),
                combo=dict(ref=combo['ref'], pin=combo['result_sha256'], rows_sha256=combo['result']['rows_sha256']))


def package(out):
    cfg = pins()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    base = run_path(str(SUPPORT / 'learned_peak_pairs.py'))
    msg = (SUPPORT / 'harmonized_msg_peaks.py')
    sys.path.insert(0, str(SUPPORT))
    try:
        metadata = run_path(str(SUPPORT / 'harmonized_msg_metadata_overlap.py'))
        old_asset = run_path(str(msg))
    finally:
        sys.path.pop(0)
    constants = {name: globals()[name] for name in ('SEAL', 'PREDICTIONS', 'POLICY', 'SLOTS', 'MIN_SCORE', 'HEAD_SCORE',
                                                    'HEAD_MARGIN', 'HEAD_SCANS', 'PAIRED_PPM')}
    constants.update(CASES=ft.CASES, SCANS=ft.SCANS, V80=prior.V80_SHA, ARCHIVE_SEAL=prior.BLIND_SEAL,
                     ARCHIVE=prior.ARCHIVE, STOCK=prior.STOCK, PRE=prior.PRE_APEX, POST=prior.POST_APEX,
                     APEX=prior.APEX, ACTIONS=prior.ACTIONS, LIBRARY=prior.LIBRARY,
                     C45_SEAL=c45.SEAL, C45_PRED=c45.PREDICTIONS, FT_SEAL=ft.SEAL, FT_PRED=ft.PREDICTIONS,
                     **{k: base[k] for k in ('TRAIN_SHA', 'COMPETITION', 'SEED', 'MAX_REFS', 'MAX_ALTERNATIVES', 'TOL', 'SCANS_COLUMNS')},
                     ASSET=old_asset['ASSET'], ASSET_SEAL=old_asset['ASSET_SEAL'], SOURCE_COUNTS=old_asset['SOURCE_COUNTS'],
                     RELEASE_SHA=cfg['asset_meta']['release_sha256'], RELEASE_MD5=cfg['asset_meta']['release_md5'],
                     FIELDS=metadata['FIELDS'], EXPECTED_ADDUCTS=metadata['EXPECTED_ADDUCTS'])
    constants.update(C45_POLICY=c45.POLICY, **{k: getattr(c45, k) for k in (
        'ARMS', 'BRANCHES', 'LOCK', 'BASELINE', 'BASELINE_PIN', 'C45_AUDIT', 'C45_AUDIT_PIN', 'METRIC_PIN')})
    replay = getsource(c45.predict).replace('def predict(', 'def replay_c45(', 1)
    for name, replacement in (('POLICY', 'C45_POLICY'), ('SEAL', 'C45_SEAL'), ('PREDICTIONS', 'C45_PRED')):
        replay = re.sub(rf'\b{name}\b', replacement, replay)
    prelude = ('import csv,json,math,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256,file_digest\nfrom io import BytesIO,StringIO\n'
               'from pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'import numpy as np\nimport pyarrow.parquet as pq\ninputs=Path("/kaggle/input")')
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                           functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'rankings', 'dump')),
                           functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                           functions(SUPPORT / 'run.py', ('norm', 'peaks', 'dot')),
                           functions(SUPPORT / 'learned_peak_pairs.py', ('file_sha', 'pin', 'kernel_file', 'source_train',
                                                                       'code_hash', 'is_ft', 'fetch', 'matches')),
                           functions(msg, ('peak_asset', 'verify_runtime', 'near_replica')),
                           *(getsource(fn) for fn in (c45.ranks, c45.molecular_formula, c45.nominate)), replay,
                           *(getsource(fn) for fn in (ft.frozen_stock, ft.terminal, old_decision, original_routes,
                                                     acquisition, new_bank, selected_references, aligned_candidates,
                                                     proposals, predict_msg)),
                           f'predict_msg(Path("/kaggle/working"), {cfg!r})')) + '\n'
    mounts = [cfg['archive'][name] for name in ('archive_ref', 'bridge_ref')] + [cfg[x]['ref'] for x in ('ft', 'asset')]
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[base['COMPETITION']],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    serialized = (json.dumps(meta, indent=2) + '\n').encode()
    compile(runtime, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(serialized)
    return dict(ref=f'{OWNER}/{SLUG}/1', mounts=mounts, scope=cfg, outputs=[SEAL, PREDICTIONS],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(serialized).hexdigest())


def official_rank(keys, truth):
    for index, (key, formula) in enumerate(keys, 1):
        if f"{key}|{','.join(f'{atom}{count}' for atom, count in formula)}" == truth:
            return index
    return 0


def summarize_msg(rows, arm, baseline):
    metrics = summary(rows, arm, baseline)
    for cut in metrics['cutoffs'].values():
        cut['gained'], cut['lost'] = len(cut['gained']), len(cut['lost'])
    return metrics


def grade_msg(out, options, cfg):
    verify_runtime()
    input_cfg, original, combo_metrics = cfg['input'], cfg['original'], cfg['combo_metrics']
    panel, labels, query, _ = read_roster(options['query_ref'], options['query_pin'], options['expected'],
                                          options['bridge_ref'], options['bridge_pin'])
    previous = mounted('pc_guard_blind_result.json', original['ref'].split('/')[1])
    old = checked_json(previous, original['pin'])
    previous_rows = checked(previous.with_name('pc_guard_blind_score_rows.csv'), original['rows'])
    old_rows = {r['molecule_id']:r for r in csv.DictReader(StringIO(previous_rows.read_text()))}
    path = mounted(MSG_SEAL, cfg['ref'].split('/')[1])
    seal = checked_json(path, cfg['pin'])
    cases = checked_json(path.with_name(MSG_PREDICTIONS), seal['predictions_sha256'])
    if (len(cases) != CASES or set(cases) != set(panel) or set(old_rows) != set(panel)
            or seal['input'] != input_cfg or seal['policy'] != POLICY or seal['status'] != 'sealed'
            or (seal['cases'], seal['scans']) != (CASES, SCANS) or not seal['no_labels']
            or seal['competition_submission'] or seal['new_model_requests']
            or old['status'] != 'scored' or original['rows'] != old['rows_sha256']
            or input_cfg['archive']['gpu_pin'] != old['gpu_archive_sha256']
            or old['query_sha256'] != query or query != input_cfg['archive']['query_pin']):
        raise ValueError('Detached label and native grade do not match the frozen blind roster')
    identify, rows = identity_function(), []
    for mid, case in sorted(cases.items()):
        truth, scaffold = labels[mid][0], panel[mid]['scaffold_sha256']
        stock = official_rank(checked_slate(case['stock'], identify, mid), truth)
        combined = checked_slate(case['combined'], identify, mid)
        if (stock != int(old_rows[mid]['stock']) or scaffold != old_rows[mid]['scaffold']
                or len(combined) != len(case['stock'])):
            raise ValueError('Native archived rank or list length differs')
        keys = [identify(literal) for literal in case['pool']]
        if None in keys or len(set(keys)) != len(keys) or set(keys).intersection(combined):
            raise ValueError('Invalid new candidate pool in blind predictions')
        paired = (case['donor'] is not None and labels[case['donor']][0] != truth and case['eligible'])
        if case['donor'] == mid or (case['donor'] is not None) != bool(case['paired_scans']):
            raise ValueError('Non-independent anonymous control selection')
        if case['donor'] is not None and not (0 <= case['donor_ppm'] <= PAIRED_PPM):
            raise ValueError('An anonymous control is outside the predeclared mass window')
        row = dict(molecule_id=mid, scaffold=scaffold, eligible=case['eligible'], paired=paired, stock=stock,
                   combined=official_rank(combined, truth), pool_reached=bool(official_rank(keys, truth)))
        for arm in ('real', 'paired_real', 'wrong'):
            candidates = case[arm]
            changed = case[f'proposed_{arm}']
            if candidates is None:
                if changed is not None or case['donor'] is not None or arm == 'real':
                    raise ValueError('Missing paired arm forecasts')
                continue
            scored = [identify(candidate['smiles']) for candidate in candidates]
            if len(scored) > MAX_ALTERNATIVES or any(identity not in keys for identity in scored):
                raise ValueError('Alignment used a candidate outside the common pool')
            if changed != proposals(case['combined'], candidates, case['preserve_head'], identify):
                raise ValueError('A candidate moved outside the frozen terminal strategy')
            row[f'{arm}_only'] = official_rank(scored, truth)
            for slot in SLOTS:
                name = f'rank{slot}'
                row[f'{arm}_{name}'] = official_rank(checked_slate(changed[name], identify, mid), truth)
        rows.append(row)
    if json.loads(json.dumps(summary(rows, 'combined', 'stock'))) != combo_metrics:
        raise ValueError('Old combined metrics do not reproduce from the separately reconstructed labels')
    paired_rows = [row for row in rows if row['paired']]
    absent = [row for row in rows if not row['combined']]
    result = dict(
        status='scored', cases=CASES, scans=SCANS, policy=POLICY, blind_ref=cfg['ref'],
        blind_seal_sha256=cfg['pin'], baseline='C45 then sealed FT terminal',
        original_grade=original, combined_grade=input_cfg['combo'], matched_original_stock_ranks=CASES,
        exact_combined_summary_parity=True, no_new_model_requests=True, competition_submission=False,
        reach=dict(pool=sum(row['pool_reached'] for row in rows), aligned_top25=sum(bool(row['real_only']) for row in rows),
                   absent_before=len(absent), absent_pool=sum(row['pool_reached'] for row in absent),
                   absent_aligned_top25=sum(bool(row['real_only']) for row in absent)),
        all={arm:summarize_msg(rows, arm, 'combined') for arm in ['combined', *(f'real_rank{s}' for s in SLOTS)]},
        paired_cases=len(paired_rows),
        paired={f'rank{s}':summarize_msg(paired_rows, f'paired_real_rank{s}', f'wrong_rank{s}') for s in SLOTS}
        if paired_rows else {},
    )
    table = out / MSG_ROWS
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result['rows_sha256'] = sha256(table.read_bytes()).hexdigest()
    result_pin = dump(out / MSG_RESULT, result)
    print(json.dumps(dict(riken_msg_grade_sha256=result_pin, **result), allow_nan=False), flush=True)


def grade_package(out, pin):
    if not re.fullmatch('[a-f0-9]{64}', pin or ''):
        raise ValueError('Require the exact prior blind seal hash')
    archive = json.loads((prior.REFS / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    combo = json.loads((prior.REFS / '075-riken-v80-c45-ft-combination-2026-11-30.json').read_bytes())
    input_cfg = pins()
    cfg = dict(ref=f'{OWNER}/{SLUG}/1', pin=pin, input=input_cfg,
               original=dict(ref=archive['grade_ref'], pin=archive['result_sha256'], rows=archive['result']['rows_sha256']),
               combo_metrics=combo['stages']['combo']['result']['metrics']['c45_then_ft_terminal'])
    with TemporaryDirectory(prefix='riken-msg-labels-') as folder:
        scratch = Path(folder) / 'frozen'
        archived = prior.build(scratch, archive['gpu_ref'], archive['blind_seal_sha256'])
        runtime = (scratch / 'run.py').read_text()
        meta = json.loads((scratch / 'kernel-metadata.json').read_text())
    cursor = runtime.rindex('with tempfile.TemporaryDirectory')
    suffix = runtime[cursor:]
    grade_call = ast.parse(suffix).body[0].body[-1].value
    options = ast.literal_eval(grade_call.args[1])
    suffix = suffix[:suffix.rindex('    grade(out,')]
    header = 'import csv,math\nfrom io import StringIO\n'
    constants = dict(MSG_SEAL=SEAL, MSG_PREDICTIONS=PREDICTIONS, MSG_RESULT=RESULT, MSG_ROWS=ROWS,
                     CASES=ft.CASES, SCANS=ft.SCANS, POLICY=POLICY, SLOTS=SLOTS, MIN_SCORE=MIN_SCORE,
                     HEAD_SCORE=HEAD_SCORE, HEAD_MARGIN=HEAD_MARGIN, HEAD_SCANS=HEAD_SCANS, PAIRED_PPM=PAIRED_PPM,
                     MAX_ALTERNATIVES=run_path(str(SUPPORT / 'learned_peak_pairs.py'))['MAX_ALTERNATIVES'])
    code = '\n\n'.join((runtime[:runtime.index('def archived_rankings')], header,
                       '\n'.join(f'{k}={v!r}' for k,v in constants.items()),
                       functions(HERE / 'npx_head_protection.py', ('summary', 'dump')), getsource(prior.checked_slate),
                       functions(SUPPORT / 'harmonized_msg_peaks.py', ('verify_runtime',)),
                       *(getsource(fn) for fn in (ft.terminal, proposals, official_rank, summarize_msg, grade_msg)),
                       suffix + f'    grade_msg(out,{options!r},{cfg!r})\n'))
    slug = SLUG + '-score'
    mounts = [cfg['ref'], *archived['sources'][1:], cfg['original']['ref']]
    meta.update(id=f'{OWNER}/{slug}', title=slug, kernel_sources=mounts,
                dataset_sources=[f"{meta['dataset_sources'][0]}/1"])
    serialized = (json.dumps(meta, indent=2) + '\n').encode()
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(serialized)
    return dict(ref=f'{OWNER}/{slug}/1', mounts=mounts, pin=pin, outputs=[RESULT, ROWS],
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(serialized).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--grade-pin')
    args = parser.parse_args()
    print(json.dumps(grade_package(args.out, args.grade_pin) if args.grade_pin else package(args.out)))
