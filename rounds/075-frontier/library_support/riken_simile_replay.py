"""Replay the deterministic SIMILE paper score on the frozen RIKEN619 library panel."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-riken619-library-simile'
OWNER = 'jiyujia'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
STOCK_REF = 'jiyujia/enveda-075-riken-cross-source-library/1'
STOCK_FILE = 'riken_replication_blind.json'
STOCK_PIN = '2d02a5629af2149b89bff947e4e65b1513aaa6d7f317aa8907ecf6959e6c7484'
NATIVE_REF = 'jiyujia/enveda-075-riken-hcd-source-modes/1'
NATIVE_FILE = 'riken_hcd_source_modes_scans.json'
TRAIN_PIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
PRED = 'riken619_library_simile_positions.json'
SEAL = 'riken619_library_simile_seal.json'
SCORE = 'riken619_library_simile_score.json'
METHOD = 'https://doi.org/10.1038/s41467-022-30118-9'
PEAKS = 16
HEAD = 6
REFS_PER_ID = 2
MASS_TOL = .01
ARMS = ('stock', 'cosine_budget', 'simile', 'cosine_wrong', 'simile_wrong')
POLICY = (
    'Start from the exact archived RIKEN619 cross-source cosine order. Keep leaders with cosine at least '
    '0.90 and keep every member of the stock top 25. Among the first six positions, select one native '
    'acquisition with the most eligible slots, including slot one and at least one challenger. Use the '
    'same adduct, original precursor window, no query copies, up to two references per identity '
    'by original full-peak cosine, and exactly 16 intensity-selected core peaks in every comparison. '
    'Cosine and deterministic SIMILE use exactly the same selected peaks and references. SIMILE uses '
    'the article m/z graph, pseudoinverse, and zero-gap ordered alignment score, with 0.01 Da full '
    'difference-count interval. The wrong donor has a different structure and scaffold, identical '
    'recorded instrument, adduct, and native collision-energy setting, and precursor within 10 Da. '
    'The donor changes only the 16 query peaks. Permutations reorder only the selected positions. '
    'Output all eligible, matched, and close-precursor matched results and a detached coverage oracle.'
)


def checksum(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def pinned_json(ref, filename, pin):
    slug = ref.split('/')[1]
    path, = (p for p in INPUTS.rglob(filename) if slug in p.parts)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected published digest for {filename}')
    return json.loads(raw)


def sealed_json(filename, value):
    raw = (json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (WORK / filename).write_bytes(raw)
    return sha256(raw).hexdigest()


def cohort():
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact competition metric RDKit')
    RDLogger.DisableLog('rdApp.*')
    train, = (p for p in INPUTS.rglob('train.parquet') if COMP in [part.lower() for part in p.parts])
    if checksum(train) != TRAIN_PIN:
        raise ValueError('Expected the fixed official training archive')
    groups, answers, families, device_family, _ = replication_queries(train)
    archive = pinned_json(STOCK_REF, STOCK_FILE, STOCK_PIN)
    if set(groups) != set(answers) or set(groups) != set(archive) or len(groups) != 619 or sum(map(len, groups.values())) != 2293:
        raise ValueError('The original frozen RIKEN query roster differs')
    return train, groups, answers, families, device_family, archive


def native_settings(groups):
    rows = pinned_json(NATIVE_REF, NATIVE_FILE, NATIVE_PIN)
    result = {}
    for row in rows:
        mid, index = row['molecule_id'], row['scan_index']
        if mid not in groups or not 0 <= index < len(groups[mid]):
            raise ValueError('Unexpected original native-energy roster')
        if row['original_unit'] is not None:
            key = mid, index
            if key in result:
                raise ValueError('Ambiguous original native-energy assignment')
            result[key] = (row['instrument_label'], row['original_unit'], row['original_energy'])
    return result


def capped(signal):
    mass, intensity = signal[2:4]
    if len(mass) < PEAKS:
        return None
    indices = np.sort(np.argsort(-intensity, kind='stable')[:PEAKS])
    selected = intensity[indices]
    return mass[indices], selected / np.linalg.norm(selected)


def simile(left, right):
    """The deterministic part of equations in Treen et al. Nat Commun 13, 2510."""
    masses = np.concatenate((left[0], right[0]))
    difference = np.subtract.outer(masses, masses)
    counts = np.empty(difference.shape, dtype=float)
    for start, end in ((0, PEAKS), (PEAKS, 2 * PEAKS)):
        block = difference[start:end]
        sorted_deltas = np.sort(block, axis=None)
        counts[start:end] = (np.searchsorted(sorted_deltas, block + MASS_TOL / 2, side='right')
                             - np.searchsorted(sorted_deltas, block - MASS_TOL / 2, side='left'))
    transition = counts / counts.sum(axis=1, keepdims=True)
    values, vectors = np.linalg.eig(transition.T)
    stationary = vectors[:, np.argmin(abs(values - 1))].real
    stationary /= stationary.sum()
    if np.any(stationary <= 0):
        raise ValueError('Invalid stationary distribution in SIMILE graph')
    root = np.sqrt(stationary)
    laplacian = root[:, None] * (np.eye(len(masses)) - transition) / root[None, :]
    kernel = np.linalg.pinv((laplacian + laplacian.T) / 2, hermitian=True)[:PEAKS, PEAKS:]
    previous = np.zeros(PEAKS + 1)
    for row in kernel:
        previous[1:] = np.maximum.accumulate(np.maximum(previous[1:], previous[:-1] + row))
    if not np.isfinite(previous[-1]):
        raise ValueError('Non-finite SIMILE alignment')
    return float(previous[-1])


def reference_options(query_rows, stock, refs):
    """Select one acquisition and old top-six slots without using truth or donors."""
    seen = set()
    by_scan = defaultdict(lambda: defaultdict(list))
    positions = {key: i for i, key in enumerate(stock[:HEAD])}
    for key, source, device, adduct, mass, signal in refs:
        if key not in positions or (short := capped(signal)) is None:
            continue
        origin = source_family(source)
        token = (key, origin, adduct, signal[4], round(mass, 4))
        if token in seen:
            continue
        seen.add(token)
        compatible = [(i, query) for i, (code, precursor, query) in enumerate(query_rows)
                      if code == adduct and abs(mass - precursor) <= precursor * 1e-5 + .002]
        if any(copy(query, signal) for _, query in compatible):
            continue
        for i, query in compatible:
            cosine, matches = dot(query, signal)
            if matches >= 4:
                by_scan[i][positions[key]].append((-cosine, source, device, signal[4], signal, short))
    return by_scan


def donor_index(groups, native):
    bins = defaultdict(list)
    for (mid, pos), (device, unit, energy) in native.items():
        adduct, mass, signal = groups[mid][pos]
        if capped(signal) is not None:
            bins[device, adduct, unit, energy].append((mass, signal[4], mid, pos))
    for values in bins.values():
        values.sort()
    return bins


def find_donor(mid, index, groups, families, native, bins):
    device, unit, energy = native[mid, index]
    adduct, mass, signal = groups[mid][index]
    candidates = bins[device, adduct, unit, energy]
    lower = bisect_left(candidates, (mass - 10,))
    upper = bisect_right(candidates, (mass + 10, '\uffff'))
    for delta, _, other, other_pos in sorted((abs(mass - v), sig, ident, i)
                                             for v, sig, ident, i in candidates[lower:upper]
                                             if ident != mid and families[ident] != families[mid]):
        comparison = groups[other][other_pos][2]
        if not any(copy(comparison, q) for _, _, q in groups[mid]):
            return other, other_pos, delta
    return None


def reorder(stock_size, scores):
    order = list(range(stock_size))
    for target, source in zip(sorted(scores), sorted(scores, key=lambda i: (-scores[i], i)), strict=True):
        order[target] = source
    return order


def compare(groups, families, native, bank, archive):
    bins = donor_index(groups, native)
    record, counts = {}, Counter()
    for mid, queries_for_m in sorted(groups.items()):
        stock = archive[mid]['baseline']
        identity = list(range(len(stock)))
        row = dict(orders={name: identity for name in ARMS}, slots=[], donor=None,
                   weak=bool(stock and archive[mid]['evidence'][stock[0]][0] < .90))
        record[mid] = row
        if not row['weak'] or len(stock) < 2:
            continue
        options = reference_options(queries_for_m, stock, bank[mid])
        available = [(-len(by_position), queries_for_m[i][2][4], i)
                     for i, by_position in options.items()
                     if (mid, i) in native and capped(queries_for_m[i][2]) is not None
                     and 0 in by_position and len(by_position) >= 2]
        if not available:
            continue
        _, _, selected = min(available)
        donors = find_donor(mid, selected, groups, families, native, bins)
        query = capped(queries_for_m[selected][2])
        views = [('', query)]
        if donors is not None:
            other, other_pos, delta = donors
            views.append(('_wrong', capped(groups[other][other_pos][2])))
            row['donor'] = [other, other_pos, delta]
        references = {}
        for pos, candidates in options[selected].items():
            chosen = []
            for item in sorted(candidates, key=lambda value: value[:4]):
                if all(not copy(item[4], other[4]) for other in chosen):
                    chosen.append(item)
                if len(chosen) == REFS_PER_ID:
                    break
            references[pos] = [item[-1] for item in chosen]
        row['slots'] = sorted(references)
        row['scan'] = selected
        for suffix, spectrum in views:
            cosine = {pos: max(dot(spectrum, ref)[0] for ref in refs) for pos, refs in references.items()}
            aligned = {pos: max(simile(spectrum, ref) for ref in refs) for pos, refs in references.items()}
            row['orders']['cosine_wrong' if suffix else 'cosine_budget'] = reorder(len(stock), cosine)
            row['orders']['simile' + suffix] = reorder(len(stock), aligned)
        counts.update(eligible=1, matched=int(donors is not None), slots=len(references),
                      references=sum(map(len, references.values())), comparisons=len(views) * sum(map(len, references.values())))
    return record, dict(counts)


def predict():
    train, groups, _, families, device_family, archive = cohort()

    def exclude(source, device):
        return (source in UNKNOWN or source == TARGET_SOURCE or 'enveda' in source or 'nist' in source
                or analyzer(device) is None or analyzer(device) == device_family)

    bank, formulas, inventory = collect(train, groups, exclude)
    rebuilt = rank(groups, bank, formulas, inventory)
    if any(rebuilt[mid]['baseline'] != archive[mid]['baseline'] or rebuilt[mid]['evidence'] != archive[mid]['evidence']
           for mid in archive):
        raise ValueError('Filtered source bank failed exact archived cosine parity')
    del rebuilt, formulas
    native = native_settings(groups)
    plans, counts = compare(groups, families, native, bank, archive)
    plan_pin = sealed_json(PRED, plans)
    report = dict(status='sealed', policy=POLICY, method=METHOD, competition_submission=False,
                  input_cases=619, input_scans=2293, original_cosine_parity=619,
                  exact_stock_pin=STOCK_PIN, train_sha256=TRAIN_PIN, plan_sha256=plan_pin,
                  counts=counts, native_assignments=len(native), native_archive_sha256=NATIVE_PIN,
                  reference_inventory=dict(inventory), peak_cap=PEAKS, candidate_cap=HEAD,
                  references_per_identity_cap=REFS_PER_ID, individual_labels_exported=False)
    sealed_json(SEAL, report)
    print(report, flush=True)


def stats(rows, arm, base):
    def reciprocal(x):
        return 1 / x if x else 0.

    deltas = [reciprocal(row[arm]) - reciprocal(row[base]) for row in rows]
    clustered = defaultdict(list)
    for row, delta in zip(rows, deltas, strict=True):
        clustered[row['scaffold']].append(delta)
    interval = None
    if clustered:
        sums = np.array([sum(v) for v in clustered.values()])
        sizes = np.array([len(v) for v in clustered.values()])
        choices = np.random.default_rng(750619).integers(0, len(sums), (4000, len(sums)))
        interval = np.quantile(sums[choices].sum(1) / sizes[choices].sum(1), [.025, .975]).tolist()
    return dict(mrr25=float(np.mean([reciprocal(row[arm]) for row in rows])) if rows else None,
                delta_mrr25=float(np.mean(deltas)) if deltas else None, paired_scaffold_ci95=interval,
                top1=sum(row[arm] == 1 for row in rows), top25=sum(row[arm] > 0 for row in rows),
                new_first=sum(row[arm] == 1 and row[base] != 1 for row in rows),
                lost_first=sum(row[arm] != 1 and row[base] == 1 for row in rows))


def grade(blind_pin):
    _, groups, answers, families, _, archive = cohort()
    native = native_settings(groups)
    seal = pinned_json(BLIND_REF, SEAL, blind_pin)
    if (seal['status'], seal['policy'], seal['exact_stock_pin'], seal['original_cosine_parity'],
            seal['native_archive_sha256']) != ('sealed', POLICY, STOCK_PIN, 619, NATIVE_PIN):
        raise ValueError('Blind oracle scope differs from the declared policy')
    plans = pinned_json(BLIND_REF, PRED, seal['plan_sha256'])
    if plans.keys() != archive.keys():
        raise ValueError('Unexpected blind roster')
    rows = []
    for mid, plan in plans.items():
        target = answers[mid][0]
        stock = archive[mid]['baseline']
        order = list(range(len(stock)))
        slots, donor = set(plan['slots']), plan['donor']
        unlocked = bool(stock and archive[mid]['evidence'][stock[0]][0] < .90)
        if (plan['weak'] is not unlocked or not slots <= set(order[:HEAD])
                or (slots and (not unlocked or len(slots) < 2 or 0 not in slots
                               or (mid, plan['scan']) not in native)) or (donor is not None and not slots)):
            raise ValueError('Blind plan exceeds native, head, or candidate eligibility')
        if donor is not None:
            other, other_pos, delta = donor
            left, right = groups[mid][plan['scan']], groups[other][other_pos]
            if (answers[other][0] == target or families[mid] == families[other] or left[0] != right[0]
                    or native[mid, plan['scan']] != native.get((other, other_pos))
                    or abs(left[1] - right[1]) != delta or delta > 10
                    or any(copy(right[2], q) for _, _, q in groups[mid])):
                raise ValueError('Invalid detached wrong-spectrum assignment')
        row = dict(scaffold=families[mid], weak=plan['weak'], eligible=bool(slots), matched=donor is not None,
                   close=donor is not None and donor[2] <= 1., raw_true_present=target in archive[mid]['evidence'],
                   candidate_true_present=any(stock[i] == target for i in slots))
        for arm in ARMS:
            ranks = plan['orders'][arm]
            if (sorted(ranks) != order or any(old != new for old, new in enumerate(ranks) if old not in slots)
                    or (arm == 'stock' and ranks != order) or ('wrong' in arm and donor is None and ranks != order)):
                raise ValueError('Blind ordering altered frozen slots or members')
            row[arm] = next((pos for pos, i in enumerate(ranks, 1) if stock[i] == target), 0)
        rows.append(row)
    baseline = stats(rows, 'stock', 'stock')
    if baseline['top1'] != 260 or not np.isclose(baseline['mrr25'], .44626011955670797, rtol=0, atol=1e-12):
        raise ValueError('Archived cosine ground-truth evaluation drifted')
    panels = {'all': rows, **{name: [r for r in rows if r[name]] for name in ('weak', 'eligible', 'matched', 'close')}}
    out = {}
    for name, selected in panels.items():
        report = dict(cases=len(selected), scaffold_groups=len({r['scaffold'] for r in selected}),
                      oracle_raw_true_present=sum(r['raw_true_present'] for r in selected),
                      oracle_capped_true_present=sum(r['candidate_true_present'] for r in selected),
                      oracle_capped_recoverable=sum(r['candidate_true_present'] and r['stock'] != 1 for r in selected),
                      arms={arm: stats(selected, arm, 'stock') for arm in ARMS[:3]},
                      simile_vs_budgeted_cosine=stats(selected, 'simile', 'cosine_budget'))
        if name in ('matched', 'close'):
            report.update(simile_vs_wrong=stats(selected, 'simile', 'simile_wrong'),
                          cosine_vs_wrong=stats(selected, 'cosine_budget', 'cosine_wrong'))
        out[name] = report
    result = dict(status='scored', policy=POLICY, method=METHOD, competition_submission=False,
                  input_cases=619, original_rank_parity=619, blind_seal_sha256=blind_pin,
                  individual_labels_exported=False, panels=out)
    sealed_json(SCORE, result)
    print(result, flush=True)


def build(stage, out, blind_pin=None, blind_version=1):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    extract = run_path(str(HERE.parent / 'source_rank_fusion/real_trace_build.py'))['functions']
    receipt = json.loads((HERE.parents[2] / 'data/references/075-riken-hcd-source-modes-2026-11-29.json').read_bytes())
    native_pin = receipt['audit']['diagnostics']['native_scan_rows_sha256']
    if (receipt['predict'] != NATIVE_REF or not re.fullmatch('[a-f0-9]{64}', native_pin)
            or receipt['result']['diagnostics']['RIKEN619']['native_scan_rows_sha256'] != native_pin):
        raise ValueError('The verified native-energy references disagree')
    blind_ref = f'{OWNER}/{SLUG}-blind/{blind_version}'
    shared = (HERE / 'run.py').read_text().split('def rank(', 1)[0]
    shared = shared.replace('def collect(train, grouped):', 'def collect(train, grouped, exclude_reference):')
    start = shared.index('            if (source in UNKNOWN or')
    end = shared.index('                continue', start)
    shared = shared[:start] + '            if exclude_reference(source, device):\n' + shared[end:]
    historical = (HERE / 'replicate.py').read_text().split('def replication_main():', 1)[0]
    pins = ('STOCK_REF', 'STOCK_FILE', 'STOCK_PIN', 'NATIVE_REF', 'NATIVE_FILE', 'TRAIN_PIN',
            'PRED', 'SEAL', 'SCORE', 'METHOD', 'PEAKS', 'HEAD', 'REFS_PER_ID', 'MASS_TOL', 'ARMS', 'POLICY')
    bindings = dict({name: globals()[name] for name in pins}, NATIVE_PIN=native_pin, BLIND_REF=blind_ref)
    constants = '\n'.join(f'{name}={value!r}' for name, value in bindings.items())
    header = ('import os, re, sys, subprocess\nfrom hashlib import file_digest\n'
              'from pathlib import Path\nINPUTS=Path("/kaggle/input")\ninputs=INPUTS\n'
              'for n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[n]="1"')
    evidence = [STOCK_REF, NATIVE_REF]
    functions = ['checksum', 'pinned_json', 'sealed_json', 'cohort', 'native_settings']
    extra = ''
    if stage == 'blind':
        extra = extract(HERE / 'run.py', ['rank'])
        functions += ['capped', 'simile', 'reference_options', 'donor_index', 'find_donor', 'reorder', 'compare', 'predict']
        entry, output = 'predict()', SEAL
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Expected exact independent blind seal digest')
        evidence.append(blind_ref)
        functions += ['stats', 'grade']
        entry, output = f'grade({blind_pin!r})', SCORE
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], shared, historical, constants, extra,
                             extract(Path(__file__), functions), entry, ''))
    slug = f'{SLUG}-{stage}'
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[COMPETITION],
                kernel_sources=evidence, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    metadata = json.dumps(meta, indent=2) + '\n'
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=blind_ref if stage == 'blind' else meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata.encode()).hexdigest(), output=output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--blind-version', type=int, choices=(1, 2), default=1)
    print(json.dumps(build(**vars(parser.parse_args()))))
