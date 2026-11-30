"""E180121 measured MassSpecGym reference addition with independently detached grading."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_physical_head as original
import e180121_v80_c41_public_grade as original_grade
import e180121_v80_public_truth_proof as proof
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / 'library_support'
REFS = original.source.REFERENCES
OWNER = original.OWNER
SLUG = 'enveda-075-e180121-v80-msg-reference'
ASSET_REF = f'{OWNER}/enveda-075-harmonized-msg-peaks-assets/1'
ASSET = 'msg_public_peaks.parquet'
ASSET_SEAL = 'msg_public_peaks_seal.json'
BLIND_SEAL = 'e180121_v80_msg_reference_seal.json'
PLAN = 'e180121_v80_msg_reference_plan.json'
RESULT_MSG = 'e180121_v80_msg_reference_score.json'
ADDUCT = '[M+H]+'
PROTON = 1.007276466621
OLD_COLUMNS = ('ingest_lib', 'instrument_type', 'normalized_smiles', 'adduct', 'precursor_mz', 'num_peaks')
MSG_COLUMNS = ('source_id', 'smiles', 'precursor_mz', 'adduct', 'source_instrument', 'peak_count')
SLOTS = {1: .80, 2: .72, 25: .72}
POLICY_MSG = (
    'Use the exact anonymous E180121 timsTOF positive protonated acquisitions. Compare the official old five '
    'measured source families with the same bank plus only the vetted CC-BY-4.0 MassSpecGym measured rows. '
    'Use the same ion, precursor, exact neutral mass, fragment conditioning, four matches and 25 compounds '
    'on both sides. Run the official archive APEX-no-promotion, weak-library and complete-stage guards before '
    'fixed-slot insertion. Remove query spectral copies across the whole panel and remove MassSpecGym copies '
    'of eligible old references or earlier MassSpecGym reference rows for the same normalized structure. '
    'Keep up to four old spectra and add up to four new spectra per identity. Paired real and wrong scans '
    'use the same scalar collision energy, intersected precursor windows and frozen reference inventory. '
    'The independent grader excludes wrong donors with shared identity or nonempty scaffold. '
    'Blind and grade export no molecule structures or truth assignments.'
)


def stock_panel(inputs, cfg, ids):
    path = checked(mounted(inputs, cfg['archive_ref'], 'pc_guard_blind_seal.json'), cfg['archive_sha256'])
    seal = json.loads(path.read_bytes())
    gpu = json.loads(checked(path.with_name('pc_guard_gpu_archive.json'), seal['gpu_archive_sha256']).read_bytes())
    hashes = gpu['hashes']
    expected = ('sealed', CASES, SCANS, QUERY_SHA)
    if (any((v['status'], v['cases'], v['scans'], v['query_sha256']) != expected for v in (seal, gpu))
            or seal['bridge_sha256'] != cfg['bridge_sha256'] or hashes[SEAL] != cfg['bridge_sha256']
            or gpu['source_sha256'] != cfg['author_sha256'] or 'Tesla T4' not in gpu['device']
            or seal['stock_last'] is not True or seal['new_model_requests'] != 0
            or seal['predictions_sha256'] != hashes['pc_guard_blind_predictions.json']
            or hashes['koushik_stock.csv'] != cfg['stock_sha256']):
        raise ValueError('The frozen E180121 stock provenance changed')

    def read(name):
        return checked(path.with_name(name), hashes[name])

    stock, before, after = (pc_guard_rankings(read(name), ids) for name in (
        'koushik_stock.csv', 'submission_pre_apex_extlib.csv', 'pc_guard_post_apex.csv'))
    apex, actions, predictions = (json.loads(read(name).read_bytes()) for name in (
        'pc_guard_apex_provenance.json', 'pc_guard_blind_actions.json', 'pc_guard_blind_predictions.json'))
    evidence = pq.read_table(read('frozen_candidate_evidence.parquet'), columns=['molecule_id', 'library_max'])
    maxima = evidence.to_pandas().groupby('molecule_id').library_max.max().to_dict()
    observed = apex['observed']
    if (apex['verified_both_sources'] is not True or not observed.keys() <= ids or not maxima.keys() <= ids
            or actions.keys() != ids or predictions.keys() != ids):
        raise ValueError('The old APEX and library coverage did not reproduce')
    eligible = {}
    for mid in ids:
        flag, strength, action = observed.get(mid), maxima.get(mid), actions[mid]
        strength = float(strength) if strength is not None and isfinite(strength) else None
        guarded = flag is False and strength is not None and strength < .825
        eligible[mid] = guarded and action['complete_stages'] is True
        if ((mid in observed and (type(flag) is not bool or flag != (before[mid][0] != after[mid][0])))
                or action['apex_promotion'] is not flag or action['library_max'] != strength
                or action['guarded_no_apex_weak'] is not guarded or predictions[mid]['stock'] != stock[mid]
                or predictions[mid]['eligible'] is not eligible[mid]):
            raise ValueError('An original E180121 route cannot be verified')
    return stock, eligible


def load_asset(inputs, cfg):
    pin = cfg['msg']
    manifest = checked(mounted(inputs, ASSET_REF, ASSET_SEAL), pin['seal'])
    seal = json.loads(manifest.read_bytes())
    if (seal['status'], seal['license'], seal['rows'], seal['metadata']['source'],
            seal['metadata']['authors_source'], seal['includes_gnps_records'],
            seal['peaks_sha256'], seal['release_sha256']) != (
            'sealed', 'CC-BY-4.0', 54345, 'https://zenodo.org/records/20042904', 'MassSpecGym',
            False, pin['peaks'], pin['release']):
        raise ValueError('The original measured MassSpecGym licensing or asset provenance changed')
    table = pq.ParquetFile(checked(manifest.with_name(ASSET), pin['peaks']))
    if table.metadata.num_rows != 54345 or tuple(table.schema_arrow.names) != (*MSG_COLUMNS, *SCANS_COLUMNS):
        raise ValueError('The licensed raw-peak table has unexpected coverage or columns')
    return table


def acquisition_peaks(raw, counts):
    result = {}
    for mid, rows in raw.items():
        scans = []
        for row in rows:
            spec = peaks(row, True)
            if spec is not None:
                scans.append((float(row['precursor_mz']), float(row['collision_energy_ev'][0]), spec))
        counts['usable_acquisitions'] += len(scans)
        result[mid] = sorted(scans, key=lambda scan: (scan[1], scan[0], scan[2][4]))
    return result


def archive_copy(precursor, row, archive_scans):
    matched = [(x, y) for mass, x, y in archive_scans if abs(mass - precursor) <= max(.01, mass * 20e-6)]
    if not matched:
        return False
    mx, my = archive_mask_peaks(row['ms2_mzs'], row['ms2_normalized_intensities'], precursor)
    order = np.argsort(mx, kind='stable')
    for x, y in matched:
        if not len(x) or not len(mx):
            continue
        # The archived source mask conditions fragments before greedy 10 mDa peak alignment.
        a = (None, None, x, y)
        b = (None, None, mx[order], my[order])
        score, n = dot(a, b, core=True)
        if n >= min(4, len(x), len(mx)) and score >= .98:
            return True
    return False


def mass_window(query, reference):
    return abs(query - reference) <= query * 1e-5 + .002


def near_copy(left, right):
    if left[4] == right[4]:
        return True
    core, matched = dot(left, right, core=True)
    return core >= .95 and matched >= .70 * min(len(left[2]), len(right[2]))


def matched_donors(scans):
    result = {}
    for mid, real in scans.items():
        matches = []
        if not real:
            continue
        for donor, wrong in scans.items():
            if donor == mid:
                continue
            possible = sorted((abs(a[0] - b[0]), i, j) for i, a in enumerate(real)
                              for j, b in enumerate(wrong) if a[1] == b[1] and mass_window(a[0], b[0])
                              and not near_copy(a[2], b[2]))
            used_real, used_wrong, pairs, distance = set(), set(), [], 0.
            for difference, i, j in possible:
                if i in used_real or j in used_wrong:
                    continue
                used_real.add(i)
                used_wrong.add(j)
                pairs.append((i, j))
                distance += difference
            if pairs:
                matches.append((-len(pairs), distance, donor, pairs))
        if matches:
            _, _, donor, pairs = min(matches)
            result[mid] = (donor, pairs)
    return result


def collect(table, scans, archive_scans, kind, identify, counts):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    @lru_cache(maxsize=24000)
    def molecule(literal):
        mol = Chem.MolFromSmiles(literal) if literal else None
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
            return None
        key = identify(literal)
        return (key, CalcExactMolWt(mol)) if key is not None else None

    windows = sorted((mass, mid, i) for mid, spectra in scans.items() for i, (mass, _, _) in enumerate(spectra))
    ordered = np.array([mass for mass, _, _ in windows])
    roster = {mid: defaultdict(list) for mid in scans}
    candidates = {}
    names = OLD_COLUMNS if kind == 'old' else MSG_COLUMNS
    old_sources = pa.array(sorted(BANK_SOURCES))
    offset = 0
    for batch in table.iter_batches(batch_size=32768, columns=list(names)):
        precursor = batch.column('precursor_mz').to_numpy(zero_copy_only=False)
        adduct = batch.column('adduct').to_numpy(zero_copy_only=False)
        lower = np.searchsorted(ordered, (precursor - .002) / (1. + 1e-5), 'left')
        upper = np.searchsorted(ordered, (precursor + .002) / (1. - 1e-5), 'right')
        allowed = np.isfinite(precursor) & (adduct == ADDUCT) & (lower < upper)
        if kind == 'old':
            allowed &= pc.is_in(batch.column('ingest_lib'), value_set=old_sources).to_numpy(zero_copy_only=False)
        selected = np.flatnonzero(allowed)
        for i, row in zip(selected.tolist(), batch.take(selected).to_pylist(), strict=True):
            counts['mass_window_rows'] += 1
            if kind == 'old':
                source, device, literal, peak_count = (row[name] for name in (
                    'ingest_lib', 'instrument_type', 'normalized_smiles', 'num_peaks'))
            else:
                source, device, literal, peak_count = ('MassSpecGym', row['source_instrument'],
                                                        row['smiles'], row['peak_count'])
            info = molecule(literal) if (peak_count or 0) >= 4 else None
            if info is None:
                continue
            key, exact = info
            p = float(precursor[i])
            if abs(p - PROTON - exact) > max(.003, exact * 1e-5):
                counts['reference_neutral_mass_rejected'] += 1
                continue
            nearby = windows[lower[i]:upper[i]]
            members = {mid for mass, mid, _ in nearby if abs(mass - PROTON - exact) <= max(.003, exact * 1e-5)}
            if members:
                ref_id = offset + i
                candidates[ref_id] = (p, exact, source, str(device or '').casefold(), nearby)
                for mid in members:
                    roster[mid][key].append(ref_id)
        offset += len(batch)
    measured = fetch(table, candidates, SCANS_COLUMNS)
    vetted = {}
    for ref_id, (p, exact, source, device, nearby) in candidates.items():
        spec = peaks(dict(precursor_mz=p, **measured[ref_id]), True)
        if spec is None:
            counts['unusable_fragment_arrays'] += 1
        elif archive_copy(p, measured[ref_id], archive_scans) or any(
                near_copy(spec, scans[mid][j][2]) for _, mid, j in nearby):
            counts['near_copy_of_panel_scan'] += 1
        else:
            vetted[ref_id] = (spec, p, exact, source, device)
    for keys in roster.values():
        for key, values in keys.items():
            keys[key] = [index for index in values if index in vetted]
    counts['vetted_rows'] = len(vetted)
    return roster, vetted


def score_bank(mid, scans, pairing, old_keys, msg_keys, old_vetted, msg_vetted, counts):
    universe = {}
    msg_candidates = []
    for key in sorted(old_keys.keys() | msg_keys.keys()):
        old = []
        for index in old_keys.get(key, ()):
            ref = old_vetted[index]
            if not any(near_copy(other[0], ref[0]) for _, other in old):
                old.append((index, ref))
        msg = []
        for index in msg_keys.get(key, ()):
            ref = msg_vetted[index]
            if any(near_copy(other[0], ref[0]) for _, other in (*old, *msg)):
                counts['msg_overlap_removed'] += 1
            else:
                msg.append((index, ref))
        # Preserve the four-reference old budget. Blend the two sources by scoring all available
        # old references plus at most four added unique measurements per identity.
        old_slot = [(0, i, ref) for i, ref in old[:4]]
        added = [(1, i, ref) for i, ref in msg[:4]]
        if added:
            msg_candidates.append(key_digest(key))
        if old_slot or added:
            universe[key] = old_slot + added
            counts['eligible_msg_references'] += len(added)
            counts['eligible_msg_identities'] += bool(added)
            counts['eligible_msg_only_identities'] += bool(added and not old_slot)
            counts['eligible_msg_tims_references'] += sum('tims' in ref[2][-1] for ref in added)
    counts['cases_with_msg_reference'] += bool(msg_candidates)
    real = scans[mid]
    sources = {'real': [(mass, mass, spec) for mass, _, spec in real]}
    if pairing:
        donor, pairs = pairing
        wrong = scans[donor]
        sources['paired_real'] = [(real[i][0], wrong[j][0], real[i][2]) for i, j in pairs]
        sources['wrong'] = [(real[i][0], wrong[j][0], wrong[j][2]) for i, j in pairs]
    views = {}
    for role, source in sources.items():
        lists = {'old': [], 'union': []}
        for key, refs in universe.items():
            best = {0: None, 1: None}
            for kind, index, (spec, p, exact, _, _) in refs:
                tolerance = max(.003, exact * 1e-5)
                alignments = [dot(scan, spec) for real_mz, wrong_mz, scan in source
                              if mass_window(real_mz, p) and mass_window(wrong_mz, p)
                              and abs(real_mz - PROTON - exact) <= tolerance
                              and abs(wrong_mz - PROTON - exact) <= tolerance]
                measured = [(score, matched) for score, matched in alignments if matched >= 4]
                if measured:
                    score, matched = max(measured)
                    item = (-score, -matched, kind, index, key_digest(key))
                    if best[kind] is None or item < best[kind]:
                        best[kind] = item
            if best[0] is not None:
                lists['old'].append(best[0])
            choices = [item for item in best.values() if item is not None]
            if choices:
                lists['union'].append(min(choices))
        views[role] = {name: [(item[-1], -item[0], item[2] == 1) for item in sorted(hits)[:25]]
                       for name, hits in lists.items()}
    return views, msg_candidates


def key_digest(key):
    return sha256(repr(key).encode()).hexdigest()


def stock_keys(stock, identify):
    values = [identify(literal) for literal in stock]
    if any(key is None for key in values) or len(values) != len(set(values)):
        raise ValueError('The frozen original slate is not canonical-identity unique')
    return list(map(key_digest, values))


def fixed_slot(stock, candidate, target):
    if not candidate or target > len(stock) or candidate in stock[:target]:
        return stock
    new = [key for key in stock if key != candidate]
    new.insert(target - 1, candidate)
    return new[:len(stock)]


def orders(stock, eligible, views):
    result = {}
    winners = {}
    for name, library in views.items():
        top, value, added = library[0] if library else (None, 0., False)
        winners[name] = (top, value, added)
        result[name + '_library'] = [key for key, _, _ in library]
        for target, threshold in SLOTS.items():
            result[f'{name}_r{target}'] = fixed_slot(stock, top if eligible and value >= threshold else None, target)
    return dict(winners=winners, orders=result)


def emit_msg(path, value):
    data = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def blind(inputs, out, cfg):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(any(inputs.rglob(name)) for name in ('e180121_score_only_labels.json', 'e180_not_in_train.parquet')):
        raise ValueError('A truth-bearing asset must never be mounted in the blind job')
    raw = read_acquisitions(inputs, cfg['bridge_ref'], cfg['bridge_sha256'])
    bridge = json.loads(checked(mounted(inputs, cfg['bridge_ref'], SEAL), cfg['bridge_sha256']).read_bytes())
    if tuple(bridge['source_holdout']) != SOURCE_MASK:
        raise ValueError('The original training-source mask changed')
    original_slates, eligible = stock_panel(inputs, cfg, raw.keys())
    identify = identity_function()
    counts, old_counts, msg_counts = Counter(), Counter(), Counter()
    scans = acquisition_peaks(raw, counts)
    archive_scans = [(row['precursor_mz'], *archive_mask_peaks(
        row['ms2_mzs'], row['ms2_normalized_intensities'], row['precursor_mz']))
        for rows in raw.values() for row in rows]
    donors = matched_donors(scans)
    train = pq.ParquetFile(source_train(inputs))
    if train.metadata.num_rows != 2539608:
        raise ValueError('The pinned official reference inventory changed')
    old, old_vetted = collect(train, scans, archive_scans, 'old', identify, old_counts)
    msg, msg_vetted = collect(load_asset(inputs, cfg), scans, archive_scans, 'msg', identify, msg_counts)
    results = {}
    for mid, slate in original_slates.items():
        baseline = stock_keys(slate, identify)
        pairing = donors.get(mid)
        evidence, msg_candidates = score_bank(mid, scans, pairing, old[mid], msg[mid], old_vetted, msg_vetted, counts)
        results[mid] = dict(stock=baseline, eligible=eligible[mid], donor=pairing[0] if pairing else None,
                            matched_scans=len(pairing[1]) if pairing else 0, msg_candidates=msg_candidates,
                            views={role: orders(baseline, eligible[mid], result) for role, result in evidence.items()})
    file_pin = emit_msg(out / PLAN, results)
    report = dict(status='sealed', policy=POLICY_MSG, plan_sha256=file_pin, pins=cfg,
                  cases=CASES, scans=SCANS, qualified_original_routes=sum(eligible.values()),
                  blind_wrong_pairs=len(donors), paired_acquisitions=sum(len(pairs) for _, pairs in donors.values()),
                  counts=dict(counts), old_counts=dict(old_counts),
                  msg_counts=dict(msg_counts), truth_mounted=False, competition_submission=False)
    print(json.dumps(dict(seal_sha256=emit_msg(out / BLIND_SEAL, report), **report)), flush=True)


def rank(order, key):
    return order.index(key) + 1 if key in order else 0


def metrics(rows):
    if not rows:
        return dict(n=0)
    controls = {}
    for target in SLOTS:
        name = f'r{target}'
        old, union = f'old_{name}', f'union_{name}'
        diffs = [(1 / row[union] if row[union] else 0.) - (1 / row[old] if row[old] else 0.) for row in rows]
        changed, gains, losses = sum(row[old] != row[union] for row in rows), sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
        controls[name] = dict(delta_mrr25=fsum(diffs) / len(rows), rank_changed=changed, gains=gains, losses=losses)
    arms = {name: dict(mrr25=fsum(1 / row[name] for row in rows if row[name]) / len(rows),
                       top1=sum(row[name] == 1 for row in rows), top5=sum(0 < row[name] <= 5 for row in rows),
                       top25=sum(bool(row[name]) for row in rows)) for name in rows[0]}
    return dict(n=len(rows), arms=arms, added_reference_effect=controls)


def grade(inputs, out, cfg, truth_pins, blind_pin):
    path = checked(mounted(inputs, f'{OWNER}/{SLUG}/1', BLIND_SEAL), blind_pin)
    seal = json.loads(path.read_bytes())
    if (seal['status'], seal['cases'], seal['scans'], seal['pins'], seal['policy'],
            seal['truth_mounted'], seal['competition_submission']) != (
            'sealed', CASES, SCANS, cfg, POLICY_MSG, False, False):
        raise ValueError('The immutable blind record does not use the exact original package')
    plan = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    truth, binding, truth_pin = read_public_assignment(inputs, cfg['bridge_ref'], cfg['bridge_sha256'],
                                                       truth_pins['compact_ref'], truth_pins['compact_sha256'])
    if truth_pin != truth_pins['truth'] or binding != dict(exact_compact_scan_bindings=299,
                                                          distinct_peak_signatures=299, ambiguous_scan_signatures=0):
        raise ValueError('The independently committed whole-panel ground truth did not reproduce')
    slates, eligible = stock_panel(inputs, cfg, truth.keys())
    if plan.keys() != truth.keys() or sum(eligible.values()) != seal['qualified_original_routes']:
        raise ValueError('The graded truth, blind roster and archived source guard differ')
    identify = identity_function()
    rows = defaultdict(list)
    supply = Counter()
    wrong_excluded = winners_affected = added_correct_winners = 0
    for mid, actual in truth.items():
        line = plan[mid]
        stock = stock_keys(slates[mid], identify)
        if line['stock'] != stock or line['eligible'] is not eligible[mid]:
            raise ValueError('An original stock candidate order or guard changed')
        key = key_digest(actual['identity'])
        has_reference = key in line['msg_candidates']
        supply['any_vetted_msg_reference'] += bool(line['msg_candidates'])
        supply['correct_vetted_msg_reference'] += has_reference
        supply['correct_vetted_msg_reference_guarded'] += has_reference and eligible[mid]
        supply['correct_vetted_msg_reference_stock_miss'] += has_reference and key not in stock
        supply['correct_vetted_msg_reference_guarded_stock_miss'] += has_reference and eligible[mid] and key not in stock
        donor = line['donor']
        roles = {'real', 'paired_real', 'wrong'} if donor is not None else {'real'}
        if (set(line['views']) != roles or (donor is not None and
                (donor not in truth or mid == donor or not line['matched_scans']))):
            raise ValueError('Invalid frozen acquisition donor')
        donor_truth = truth.get(donor)
        paired = donor_truth is not None and (actual['identity'] != donor_truth['identity']
                 and not (actual['scaffold'] and actual['scaffold'] == donor_truth['scaffold']))
        wrong_excluded += donor is not None and not paired
        for role, view in line['views'].items():
            by_name = view['orders']
            for bank in ('old', 'union'):
                top, value, from_msg = view['winners'][bank]
                library = by_name[f'{bank}_library']
                if (len(library) > 25 or len(library) != len(set(library))
                        or (top != library[0] if library else top is not None)
                        or not 0 <= value <= 1.00000001 or (bank == 'old' and from_msg)):
                    raise ValueError('Invalid frozen measured candidate order')
                for target, threshold in SLOTS.items():
                    contender = top if eligible[mid] and value >= threshold else None
                    if by_name[f'{bank}_r{target}'] != fixed_slot(stock, contender, target):
                        raise ValueError('A fixed slot deviated from the guarded source comparison')
            values = dict(stock=rank(stock, key), **{name: rank(order, key) for name, order in by_name.items()})
            if role == 'real':
                old, union = (view['winners'][bank][0] for bank in ('old', 'union'))
                winners_affected += old != union
                added_correct_winners += union == key and union != old
                rows['all'].append(values)
                if eligible[mid]:
                    rows['guarded'].append(values)
                if not values['stock']:
                    rows['stock_misses'].append(values)
            if paired and role != 'real':
                rows['paired_real' if role == 'paired_real' else 'paired_wrong'].append(values)
    baseline = metrics(rows['all'])
    proof_stock = baseline['arms']['stock']
    if (baseline['n'] != CASES or proof_stock['top25'] != cfg['stock_metrics'][1]
            or abs(proof_stock['mrr25'] - cfg['stock_metrics'][0]) > 1e-12):
        raise ValueError('The original independently graded stock score did not reproduce')
    sections = {name: metrics(rows[name]) for name in ('all', 'guarded', 'stock_misses', 'paired_real', 'paired_wrong')}
    result = dict(status='scored', policy=POLICY_MSG, blind_seal_sha256=blind_pin, truth_sha256=truth_pin,
                  sections=sections, vetted_eligibility=dict(blind=seal['counts'], old=seal['old_counts'],
                      msg=seal['msg_counts'], qualified_original_routes=seal['qualified_original_routes'],
                      blind_wrong_pairs=seal['blind_wrong_pairs'], paired_acquisitions=seal['paired_acquisitions'],
                      wrong_excluded_same_structure_or_scaffold=wrong_excluded,
                      winners_affected=winners_affected, added_correct_winners=added_correct_winners,
                      exact_candidate_supply=dict(supply)),
                  individual_rows_exported=False, competition_submission=False)
    print(json.dumps(dict(result_sha256=emit_msg(out / RESULT_MSG, result), **result)), flush=True)


def configuration():
    pins = original.build_inputs()
    receipt = json.loads((REFS / '075-e180121-v80-c41-public-grade-2026-11-30.json').read_bytes())
    asset = json.loads((REFS / '075-harmonized-msg-peaks-2026-11-30.json').read_bytes())['stages']['assets']
    source = asset['result']
    if ((asset['ref'], asset['status'], asset['kaggle_status'], source['license'], source['includes_gnps_records'])
            != (ASSET_REF, 'VERIFIED', 'COMPLETE', 'CC-BY-4.0', False)
            or (receipt['status'], receipt['kaggle_status']) != ('VERIFIED', 'COMPLETE')
            or receipt['result']['pins']['archive_ref'] != pins['archive_ref']):
        raise ValueError('The exact old stock and open raw reference receipts are required')
    old = receipt['result']['metrics']['all']
    return dict(**pins, stock_sha256=receipt['result']['pins']['stock_sha256'],
                author_sha256=original.source.BASE_SHA, stock_metrics=[old['stock_mrr25'], old['cutoffs']['25']['count']],
                msg=dict(seal=asset['result_sha256'], peaks=source['peaks_sha256'], release=source['release_sha256']))


def build(stage, out, blind_pin=None):
    cfg = configuration()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    library = run_path(str(SUPPORT / 'learned_peak_pairs.py'))
    prefix = proof.proof_runtime(common, 'public')
    constants = {name: globals()[name] for name in (
        'OWNER', 'SLUG', 'ASSET_REF', 'ASSET', 'ASSET_SEAL', 'BLIND_SEAL', 'PLAN', 'RESULT_MSG', 'ADDUCT',
        'PROTON', 'OLD_COLUMNS', 'MSG_COLUMNS', 'SLOTS', 'POLICY_MSG')}
    mounts = [cfg['archive_ref'], cfg['bridge_ref']]
    datasets = [common['WHEEL'] + '/1']
    competitions = []
    imports = ('from collections import defaultdict\nfrom math import fsum, isfinite\n'
               'import pyarrow.parquet as pq')
    shared = (functions(HERE / 'pc_guard_riken_archive.source', ('pc_guard_rankings',)),
              *map(getsource, (stock_panel, key_digest, stock_keys, fixed_slot, emit_msg)))
    if stage == 'blind':
        prefix = tuple(piece for piece in prefix if piece.startswith((
            'from collections import Counter', 'SEAL = ', 'def digest(', 'def identity_function(',
            'def read_acquisitions(')) or piece == common['METRIC_BOOTSTRAP'])
        constants.update({k: library[k] for k in ('TRAIN_SHA', 'COMPETITION', 'SCANS_COLUMNS')})
        constants.update(BANK_SOURCES=tuple(sorted(library['BANK_SOURCES'])), SOURCE_MASK=original.source.SOURCE_MASK)
        imports += '\nimport pyarrow as pa\nimport pyarrow.compute as pc'
        mask = functions(HERE.parent / 'four_arm/baseline/reference_mask.py', ('peaks',))
        shared += (mask.replace('def peaks(', 'def archive_mask_peaks(', 1),
                   functions(SUPPORT / 'run.py', ('peaks', 'dot')),
                   functions(SUPPORT / 'learned_peak_pairs.py', ('file_sha', 'pin', 'source_train', 'fetch')),
                   *map(getsource, (load_asset, acquisition_peaks, archive_copy, mass_window, near_copy, matched_donors, collect,
                                    score_bank, orders, blind)))
        mounts.append(ASSET_REF)
        competitions.append(library['COMPETITION'])
        slug, outputs = SLUG, [BLIND_SEAL, PLAN]
        entry = f'blind(inputs, Path("/kaggle/working"), {cfg!r})'
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Detached grade requires the actual blind seal digest')
        verified = original_grade.verified_truth()
        truth = {key: verified[key] for key in ('compact_ref', 'compact_sha256')}
        truth['truth'] = original_grade.TRUTH_SHA
        shared += tuple(map(getsource, (rank, metrics, grade)))
        mounts.append(f'{OWNER}/{SLUG}/1')
        datasets.append(truth['compact_ref'])
        slug, outputs = SLUG + '-score', [RESULT_MSG]
        entry = f'grade(inputs, Path("/kaggle/working"), {cfg!r}, {truth!r}, {blind_pin!r})'
    runtime = '\n\n'.join((imports, *prefix, '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
                           *shared, entry)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                dataset_sources=datasets, kernel_sources=mounts, docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(outputs=outputs, competition_sources=competitions,
                         dataset_sources=datasets, labels_mounted=stage == 'grade', device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
