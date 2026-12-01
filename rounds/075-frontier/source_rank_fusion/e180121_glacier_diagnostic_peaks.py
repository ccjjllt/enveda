"""Grade reproducible candidate-specific GLACIER peaks on the frozen E180121 head."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as held
import foam_glacier_e180121_smoke as glacier
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'zhuating'
SLUG = 'enveda-075-e180121-glacier-diagnostic'
PREDICTIONS = 'e180121_glacier_diagnostic_positions.json'
DIAGNOSTIC_SEAL = 'e180121_glacier_diagnostic_seal.json'
GRADE = 'e180121_glacier_diagnostic_grade.json'
STOCK_PIN = 'af85671c958f55e789450b07962a7695bc8a8e70eb69a8dbcb62efb6222e09f6'
BLIND_VIEWS = ('real', 'shift')
OBJECTIVES = ('cosine', 'exclusive', 'signed')
POLICY = ('Protect original strong-library and APEX rows. Only exchange the original first position with one '
          'same-formula original rank 2–5. Compare the original model weights with conventional cosine, positive '
          'candidate-exclusive signal, and candidate-exclusive signal with absent-peak subtraction. Require '
          'positive support on two distinct measured eV values, with the same condition, peaks and candidate '
          'budgets across arms. Shift measured peaks by +0.073 Da as the primary wrong-mass control. A secondary '
          'donor swaps the measured arrays of an independently blind nearest precursor with identical native '
          'energy and instrument, exactly matching the number of retained peaks. The decoder maps timsTOF to QTOF. '
          'This is a frozen E180121 v80 transfer diagnostic for a model shared with the published 0.512 pipeline.')


def peak_matches(query, target):
    if not len(target):
        return np.zeros(len(query), dtype=bool)
    right = np.minimum(np.searchsorted(target, query), len(target) - 1)
    left = np.maximum(right - 1, 0)
    difference = np.minimum(np.abs(query - target[left]), np.abs(query - target[right]))
    return difference <= np.maximum(.01, query * 20e-6)


def exclusive_signal(query, prediction, alternative):
    query_mz, query_i = query
    predicted_mz, predicted_i = prediction
    other_mz, other_i = alternative
    strong = (predicted_i >= .12 * predicted_i.max()) & (predicted_mz >= query_mz[0]) & (predicted_mz <= query_mz[-1])
    strong_mz, strong_i = predicted_mz[strong], predicted_i[strong]
    exclusive = ~peak_matches(strong_mz, other_mz[other_i >= .03 * other_i.max()])
    masses, intensities = strong_mz[exclusive], strong_i[exclusive]
    observed = peak_matches(masses, query_mz)
    support = float(np.sqrt(query_i[peak_matches(query_mz, masses)]).sum() / np.sqrt(query_i).sum())
    absent = float(intensities[~observed].sum())
    return support, absent


def limit_peaks(peaks, count):
    mz, intensity = peaks
    accepted = np.sort(np.argsort(intensity, kind='stable')[-count:])
    return mz[accepted], intensity[accepted] / intensity[accepted].sum()


def scan_donors(scans):
    bank = defaultdict(list)
    for mid, rows in scans.items():
        for row in rows:
            bank[row['collision_energy_ev'][0]].append((mid, row))
    donors = {}
    for energy, rows in bank.items():
        for mid, row in rows:
            mass, count = row['precursor_mz'], len(row['ms2_mzs'])
            choices = []
            for other, donor in bank[energy]:
                if mid == other:
                    continue
                gap = abs(mass - donor['precursor_mz'])
                if gap <= 10.:
                    choices.append((gap > mass * 1e-5, abs(count-len(donor['ms2_mzs'])), gap, other,
                                    donor['spectrum_id'], donor))
            if choices:
                _, _, gap, other, _, donor = min(choices)
                donors[row['spectrum_id']] = (other, donor, gap / mass * 1e6)
    return donors


def evaluate(selected, candidates, estimated, donors):
    actual, matched, sources = [], [], []
    for row in selected:
        energy = row['collision_energy_ev'][0]
        precursor = row['precursor_mz']
        query = clean_peaks(row['ms2_mzs'], row['ms2_normalized_intensities'], precursor)
        if len(query[0]) < 4:
            continue
        views = {slot: clean_peaks(*model, precursor) for slot, literal in candidates.items()
                 if (model := estimated.get((literal, ION, INSTRUMENT, energy))) is not None}
        if set(views) != candidates.keys() or any(not len(peaks[0]) for peaks in views.values()):
            continue
        actual.append((query, views))
        if pair := donors.get(row['spectrum_id']):
            other, donor, ppm = pair
            wrong = clean_peaks(donor['ms2_mzs'], donor['ms2_normalized_intensities'], precursor)
            shared = min(len(query[0]), len(wrong[0]))
            if shared >= 4:
                matched.append((limit_peaks(query, shared), limit_peaks(wrong, shared), views))
                sources.append((other, ppm))

    def decision(spectra):
        gaps = {slot: {objective: [] for objective in OBJECTIVES} for slot in candidates if slot}
        for query, views in spectra:
            base = views[0]
            baseline = cosine(query, base)
            for slot, values in gaps.items():
                prediction = views[slot]
                yes, absent = exclusive_signal(query, prediction, base)
                no, baseline_absent = exclusive_signal(query, base, prediction)
                values['cosine'].append(cosine(query, prediction) - baseline)
                values['exclusive'].append(yes - no)
                values['signed'].append(yes - no + .25 * (baseline_absent - absent))
        result = {}
        for objective in OBJECTIVES:
            supported = [(fsum(values[objective]) / len(spectra), -slot) for slot, values in gaps.items()
                         if sum(delta > .01 for delta in values[objective]) >= 2]
            margin, slot = max(supported, default=(0., 0))
            result[objective] = -slot if margin >= .05 else 0
        return result

    decisions = {'real': decision(actual), 'shift': decision([((q[0] + .073, q[1]), p) for q, p in actual]),
                 'paired_real': decision([(q, p) for q, _, p in matched]),
                 'paired_wrong': decision([(q, p) for _, q, p in matched])}
    return decisions, len(actual), sources


def frozen_stock():
    archive, files = archive_manifest(inputs, CONFIG)
    if files['koushik_stock.csv'] != STOCK_PIN:
        raise ValueError('Original terminal stock changed')
    return original_slates(read_bytes_checked(archive / 'koushik_stock.csv', STOCK_PIN)), archive, files


def blind(tmp, out):
    import pyarrow.parquet as pq

    started = monotonic()
    bridge_path = file_for(inputs, CONFIG['bridge'], 'acquisition_bridge_seal.json')
    bridge = json.loads(checked(bridge_path, CONFIG['bridge_pin']))
    raw_scans = checked(bridge_path.with_name('test.parquet'), CONFIG['query'])
    fields = ['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz',
              'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = pq.read_table(BytesIO(raw_scans), columns=fields).to_pylist()
    stock, archive, files = frozen_stock()
    scans = defaultdict(list)
    for row in sorted(rows, key=lambda row: (row['molecule_id'], row['spectrum_id'])):
        if (row['adduct'] != ION or row['ionization_mode'] != 'positive' or row['instrument_type'] != 'timsTOF'
                or row['collision_energy_ev'] not in ([20.], [40.], [60.])):
            raise ValueError('Unexpected measured acquisition metadata')
        scans[row['molecule_id']].append(row)
    if scans.keys() != stock.keys() or (len(scans), len(rows), bridge['status']) != (121, 299, 'BRIDGED'):
        raise ValueError('Frozen stock and anonymous acquisitions differ')
    evidence = pq.read_table(BytesIO(checked(archive / 'frozen_candidate_evidence.parquet',
                                           files['frozen_candidate_evidence.parquet'])),
                             columns=['molecule_id', 'library_max']).to_pandas().groupby('molecule_id').library_max.max()
    apex = json.loads(checked(archive / 'pc_guard_apex_provenance.json', files['pc_guard_apex_provenance.json']))
    if apex['verified_both_sources'] is not True:
        raise ValueError('The original APEX provenance is incomplete')
    model, predictor, rdkit, torch = load_model(tmp)
    if model.instr_token({'instrument': 'timsTOF'}) != INSTRUMENT:
        raise ValueError('The original model instrument mapping changed')
    eligible, counts, requests = {}, Counter(), set()
    for mid, slate in stock.items():
        limit = evidence.get(mid)
        if apex['observed'].get(mid) is not False or limit is None or not isfinite(limit) or limit >= .825:
            counts['protected'] += 1
            continue
        distinct = {}
        for row in scans[mid]:
            distinct.setdefault(row['collision_energy_ev'][0], row)
        if len(distinct) < 2:
            counts['one_energy'] += 1
            continue
        composition = formula(slate[0])
        formula_slots = {i: s for i, s in enumerate(slate[:5]) if composition and formula(s) == composition
                         and model.smiles_ok(s)[0]}
        if 0 not in formula_slots or len(formula_slots) < 2:
            counts['no_same_formula_model_pair'] += 1
            continue
        eligible[mid] = (list(distinct.values()), formula_slots)
        requests.update((literal, ION, INSTRUMENT, energy) for literal in formula_slots.values() for energy in distinct)
    estimates = prediction_jobs(model, predictor, requests)
    donors = scan_donors(scans)
    records = {}
    for mid, (selected, candidate_slots) in eligible.items():
        decisions, energies, pairs = evaluate(selected, candidate_slots, estimates, donors)
        counts['scoreable'] += energies >= 2
        counts['paired'] += len(pairs) >= 2
        records[mid] = dict(slots=list(candidate_slots), energies=energies, donors=pairs, decisions=decisions)
    pin = emit(out / PREDICTIONS, records)
    result = dict(status='sealed', labels_mounted=False, competition_submission=False, stock_sha256=STOCK_PIN,
                  cases=len(stock), scans=len(rows), guarded_model_pairs=len(eligible), counts=dict(counts),
                  model_conditions=len(requests), model_conditions_nonempty=sum(v is not None for v in estimates.values()),
                  weight_sha256=WEIGHTS, runtime_rdkit=rdkit, runtime_torch=torch, positions_sha256=pin,
                  protocol=POLICY, seconds=round(monotonic() - started, 3))
    emit(out / DIAGNOSTIC_SEAL, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def score(pin, ref, truth_pins, out):
    from collections import defaultdict

    path = file_for(inputs, ref, DIAGNOSTIC_SEAL)
    seal = json.loads(read_bytes_checked(path, pin))
    if (seal['status'], seal['labels_mounted'], seal['competition_submission'], seal['stock_sha256'],
            seal['weight_sha256'], seal['protocol']) != ('sealed', False, False, STOCK_PIN, WEIGHTS, POLICY):
        raise ValueError('The detached GLACIER decision seal changed')
    positions = json.loads(read_bytes_checked(path.with_name(PREDICTIONS), seal['positions_sha256']))
    stock, _, _ = frozen_stock()
    truth, binding, truth_hash = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       truth_pins['compact_ref'], truth_pins['compact_sha256'])
    if (truth_hash != TRUTH_SHA or truth.keys() != stock.keys() or not positions.keys() <= stock.keys()
            or len(positions) != seal['guarded_model_pairs'] or binding != dict(exact_compact_scan_bindings=299,
                                                                 distinct_peak_signatures=299, ambiguous_scan_signatures=0)):
        raise ValueError('The held roster or independently verified truth changed')
    identify = identity_function()
    metrics = defaultdict(list)
    scope = Counter()
    for mid, slate in stock.items():
        original_rank = next((i + 1 for i, literal in enumerate(slate) if identify(literal) == truth[mid]['identity']), 0)
        case = positions.get(mid)
        if case and case['energies'] >= 2:
            scope['scoreable_top1'] += original_rank == 1
            scope['scoreable_top2_to_5_same_formula'] += original_rank > 1 and original_rank - 1 in case['slots']
        distinct = bool(case and all(not truth[mid]['scaffold'] or truth[other]['scaffold'] != truth[mid]['scaffold']
                                     for other, _ in case['donors']))
        for view in (*BLIND_VIEWS, 'paired_real', 'paired_wrong'):
            if view.startswith('paired') and (not case or len(case['donors']) < 2):
                continue
            if view.startswith('paired') and any(truth[other]['identity'] == truth[mid]['identity']
                                                 for other, _ in case['donors']):
                raise ValueError('A donor equals the held truth identity')
            for objective in OBJECTIVES:
                slot = case['decisions'][view][objective] + 1 if case and case['decisions'][view][objective] else 0
                if slot and (slot - 1 not in case['slots'] or not 2 <= slot <= min(5, len(slate))
                             or formula(slate[0]) != formula(slate[slot - 1])):
                    raise ValueError('A frozen transposition escaped the original same-formula first five')
                rank = slot if slot and original_rank == 1 else 1 if slot and original_rank == slot else original_rank
                metrics[f'{view}/{objective}'].append((original_rank, rank, bool(slot)))
                if view.startswith('paired') and distinct:
                    metrics[f'{view}_distinct_scaffold/{objective}'].append((original_rank, rank, bool(slot)))
                if view.startswith('paired') and all(ppm <= 10. for _, ppm in case['donors']):
                    metrics[f'{view}_within_10ppm/{objective}'].append((original_rank, rank, bool(slot)))
    summary = {}
    for name, cohort in sorted(metrics.items()):
        before = sum(1 / old if old else 0. for old, _, _ in cohort) / len(cohort)
        after = sum(1 / new if new else 0. for _, new, _ in cohort) / len(cohort)
        summary[name] = dict(cases=len(cohort), stock_mrr25=before, mrr25=after, delta=after-before,
                             stock_top1=sum(old == 1 for old, _, _ in cohort), top1=sum(new == 1 for _, new, _ in cohort),
                             gained_top1=sum(old != 1 and new == 1 for old, new, _ in cohort),
                             lost_top1=sum(old == 1 and new != 1 for old, new, _ in cohort),
                             stock_top5=sum(0 < old <= 5 for old, _, _ in cohort),
                             top5=sum(0 < new <= 5 for _, new, _ in cohort), actions=sum(c for _, _, c in cohort))
    result = dict(status='scored', cases=len(stock), metrics=summary, truth_sha256=truth_hash, scope=dict(scope),
                  blind_ref=ref, blind_sha256=pin, individual_rows_exported=False, competition_submission=False)
    emit(out / GRADE, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out, blind_pin, blind_version, grade_version=1):
    config = held.frozen_config()
    native_gl = held.split.forward.MODEL_PINS['gl'][2]
    if (native_gl['gl_runner.py'], native_gl['ckpt/glacier.pt']) != (glacier.RUNNER, glacier.WEIGHTS):
        raise ValueError('Expected the exact model runner and weights shared with the v80 route')
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    imports = ('import csv,json,re,sys,tempfile\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import sha256\n'
               'from pathlib import Path\nfrom math import fsum,isfinite\nfrom time import monotonic\n'
               'from io import BytesIO,StringIO\nimport numpy as np\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    constants = {name: globals()[name] for name in ('PREDICTIONS', 'DIAGNOSTIC_SEAL', 'GRADE', 'STOCK_PIN',
                                                   'BLIND_VIEWS', 'OBJECTIVES', 'POLICY')}
    constants.update(CONFIG=config, WEIGHTS=glacier.WEIGHTS, RUNNER=glacier.RUNNER, ION=glacier.ION,
                     INSTRUMENT=glacier.INSTRUMENT, NATIVE_FILES=held.NATIVE_FILES,
                     TRUTH_SHA=public_grade.TRUTH_SHA)
    formula_path = FRONTIER / 'formula_fiddle'
    helpers = [functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
               'read_bytes_checked = checked',
               functions(formula_path / 'catalog_prior.py', ('digest', 'emit')),
               getsource(held.archive_manifest), getsource(held.split.e180_head.formula), getsource(frozen_stock)]
    mounts = [config['archive'], config['bridge']]
    if stage == 'blind':
        slug, image = SLUG, glacier.GL_IMAGE
        datasets = [glacier.GLACIER, glacier.WHEELS]
        helpers.extend((functions(formula_path / 'catalog_prior.py', ('mounted',)),
                        functions(formula_path / 'catalog_glacier_rank.py', ('load_model', 'clean_peaks', 'cosine')),
                        functions(formula_path / 'catalog_np234_glacier.py', ('prediction_jobs',)),
                        *map(getsource, (peak_matches, exclusive_signal, limit_peaks, scan_donors, evaluate, blind))))
        entry = 'with tempfile.TemporaryDirectory(prefix="glacier-diagnostic-") as tmp:\n    blind(Path(tmp), out)'
        outputs = [DIAGNOSTIC_SEAL, PREDICTIONS]
    else:
        if not blind_pin or len(blind_pin) != 64 or not all(char in '0123456789abcdef' for char in blind_pin):
            raise ValueError('A terminal verified blind seal is required')
        truth = public_grade.verified_truth()
        ref = f'{OWNER}/{SLUG}/{blind_version}'
        slug, image = SLUG + '-score', common['IMAGE']
        datasets = [common['WHEEL'] + '/1', truth['compact_ref']]
        mounts.append(ref)
        # Public acquisition readers require Path-returning checked and three-argument mounted.
        helpers.extend((*proof.proof_runtime(common, 'public'), getsource(score)))
        entry = f'score({blind_pin!r}, {ref!r}, {truth!r}, out)'
        outputs = [GRADE]
    declarations = '\n'.join(f'{key}={value!r}' for key, value in constants.items())
    # The proof runtime has independent constants for the acquisition bridge.
    runtime = '\n\n'.join((imports, *helpers, declarations, entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=image)
    return write_package(out, metadata, runtime.encode(), dict(outputs=outputs, device='CPU',
                         labels_mounted=stage == 'grade'), version=blind_version if stage == 'blind' else grade_version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    parser.add_argument('--blind-version', type=int, default=2)
    parser.add_argument('--grade-version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
