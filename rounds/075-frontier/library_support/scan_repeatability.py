"""Test whether different query scans and different library spectra agree on the head."""

import csv
from math import isfinite


PANELS = {
    'NP234': ('enveda-075-np-cross-source-library', 'cross_source_library_blind.json',
              'd3318bc388da21cf01da6683cffaf0bd7d483a65a14c83498c900ccc720bece8', 234, 831),
    'RIKEN619': ('enveda-075-riken-cross-source-library', 'riken_replication_blind.json',
                 '2d02a5629af2149b89bff947e4e65b1513aaa6d7f317aa8907ecf6959e6c7484', 619, 2293),
}
ARMS = ('stock', 'two_scans', 'wrong_scan')
OUTPUT_NAME = 'library_scan_repeatability_predictions.json'
SEAL_NAME = 'library_scan_repeatability_seal.json'
RESULT_NAME = 'library_scan_repeatability_result.json'
ROWS_NAME = 'library_scan_repeatability_rows.csv'
POLICY = (
    'Keep the exact archived cosine top25 and lock original cosine >=0.90. For each query, fix the '
    'widest pair of distinct documented single-eV scans under one adduct. For each original top-five '
    'candidate within 0.08 of the original leader and cosine >=0.72, maximize the lower cosine of '
    'a one-to-one assignment to two non-copy references. Swap the best candidate with rank one only '
    'if its lower cosine is at least 0.72 and strictly exceeds the original leader support. The '
    'control replaces only the higher-energy scan with one different-identity and generic-scaffold '
    'scan of the same adduct and exact eV, within 10 Da precursor; original candidates, precursor '
    'windows, lower-energy scan, reference eligibility and thresholds are identical.'
)


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected archive checksum for {path.name}')
    return json.loads(raw)


def write(path, value):
    raw = (json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def load_cohort(train, panel):
    if panel == 'NP234':
        grouped, answers, _ = queries(train)
        structures = pq.read_table(train, columns=['normalized_smiles'],
                                   filters=[('ingest_lib', '=', QUERY_LIBRARY)]).column(0).to_pylist()
        families = {sha256(('library-source-support/' + describe(s)[0]).encode()).hexdigest()[:20]: scaffold(s)
                    for s in set(structures) if describe(s)}

        def exclude(source, device):
            return (source in UNKNOWN or 'enveda' in source or 'tims' in device or device in UNKNOWN
                    or 'unknown' in device or 'unspecified' in device)

    else:
        grouped, answers, families, family, _ = replication_queries(train)

        def exclude(source, device):
            return (source in UNKNOWN or source == TARGET_SOURCE or 'enveda' in source
                    or analyzer(device) is None or analyzer(device) == family)

    if (len(grouped), sum(map(len, grouped.values()))) != PANELS[panel][3:] or set(grouped) != set(answers):
        raise ValueError(f'Historical cohort changed: {panel}')
    return grouped, answers, {m: families[m] for m in grouped}, exclude


def energy_scans(train, panel, grouped):
    # The historical exact query deduplication stays unchanged. Recover provenance
    # only by rejoining the selected spectral fingerprint and measured precursor.
    targets = defaultdict(dict)
    for mid, scans in grouped.items():
        for i, (adduct, mass, signal) in enumerate(scans):
            targets[adduct, mass].setdefault(signal[4], []).append((mid, i))
    ev = defaultdict(set)
    lib = QUERY_LIBRARY if panel == 'NP234' else TARGET_SOURCE
    dataset = arrowds.dataset(train, format='parquet')
    own_scans = arrowds.field('ingest_lib') == lib
    for batch in dataset.to_batches(filter=own_scans, columns=[
            *COL, 'collision_energy_orig', 'collision_energy_orig_units', 'collision_energy_ev']):
        for row in batch.to_pylist():
            found = targets.get((row['adduct'], row['precursor_mz']))
            if not found or (norm(row['instrument_type']) != QUERY_INSTRUMENT if panel == 'NP234'
                             else analyzer(row['instrument_type']) != 'FT'):
                continue
            if norm(row['collision_energy_orig_units']) not in {'ev', 'electronvolt', 'electronvolts'}:
                continue
            raw = row['collision_energy_ev'] or []
            try:
                actual = float(row['collision_energy_orig'])
            except (TypeError, ValueError):
                continue
            if len(raw) != 1 or not isfinite(actual) or actual <= 0 or not np.isclose(raw[0], actual, atol=1e-5, rtol=0):
                continue
            signal = peaks(row, True)
            if signal is not None:
                for key in found.get(signal[4], ()):
                    ev[key].add(actual)
    return {k: next(iter(v)) for k, v in ev.items() if len(v) == 1}


def paired_scans(grouped, families, ev):
    donor_index = defaultdict(list)
    for (mid, i), energy in ev.items():
        adduct, mass, peak = grouped[mid][i]
        donor_index[adduct, energy].append((mass, peak[4], mid, i))
    for values in donor_index.values():
        values.sort()
    pairs = {}
    for mid, scans in grouped.items():
        by_adduct = defaultdict(list)
        for i, (adduct, _, signal) in enumerate(scans):
            if (mid, i) in ev:
                by_adduct[adduct].append((ev[mid, i], signal[4], i))
        options = []
        for adduct, values in by_adduct.items():
            first, last = min(values), max(values)
            if last[0] > first[0]:
                options.append((first[0] - last[0], adduct, first, last))
        if not options:
            continue
        neg_span, adduct, first, last = min(options)
        i, j = first[2], last[2]
        _, mass, signal = scans[j]
        targets = donor_index[adduct, last[0]]
        low, high = bisect_left(targets, (mass - 10,)), bisect_left(targets, (mass + 10, '\uffff'))
        donors = sorted((abs(mass - other_mass), token, other, index)
                        for other_mass, token, other, index in targets[low:high]
                        if other != mid and families[other] != families[mid] and token != signal[4])
        other_scan = None
        if donors:
            for delta, _, other, di in donors:
                candidate = grouped[other][di][2]
                if not copy(signal, candidate) and not copy(scans[i][2], candidate):
                    other_scan = (candidate, delta)
                    break
        pairs[mid] = (i, j, -neg_span, other_scan)
    return pairs


def repeat_score(first, second, copy_cache):
    best = (0., 0.)
    second_ordered = sorted(second, key=lambda row: (-row[0], row[1]))
    for a, i, ref in sorted(first, key=lambda row: (-row[0], row[1])):
        if a < max(.72, best[0]):
            break
        for b, j, other in second_ordered:
            pair = (min(a, b), (a + b) / 2)
            if pair[0] < max(.72, best[0]):
                break
            if i == j or pair <= best:
                continue
            key = min(i, j), max(i, j)
            if key not in copy_cache:
                copy_cache[key] = copy(ref, other)
            if not copy_cache[key]:
                best = pair
                break
    return best


def compare(grouped, bank, original, pair_design):
    results = {}
    for mid, spectra in sorted(grouped.items()):
        record = original[mid]
        stock = record['baseline']
        confidence = record['evidence'][stock[0]][0] if stock else None
        lock = bool(confidence is not None and confidence >= .90)
        i, j, energy, donor = pair_design.get(mid, (None, None, None, None))
        can_change = i is not None and len(stock) > 1 and not lock
        observed, used = {}, set()
        comparisons, wrong_calls = 0, 0
        evidence = defaultdict(lambda: ([], [], []))
        for ref_number, (ident, source, _, code, mass, signal) in enumerate(bank[mid]):
            dedup = ident, source_family(source), code, signal[4], round(mass, 4)
            if dedup in used:
                continue
            used.add(dedup)
            compatible = [(k, query) for k, (adduct, mz, query) in enumerate(spectra)
                          if adduct == code and abs(mass - mz) <= mz * 1e-5 + .002]
            if not compatible or any(copy(q, signal) for _, q in compatible):
                continue
            track = can_change and ident in stock[:5]
            for k, query in compatible:
                score, count = dot(query, signal)
                comparisons += 1
                if count >= 4 and score > 0:
                    observed[ident] = max(observed.get(ident, 0.), score)
                    if track and k in (i, j):
                        evidence[ident][int(k == j)].append((score, ref_number, signal))
                if track and k == j and donor is not None:
                    wrong, n = dot(donor[0], signal)
                    wrong_calls += 1
                    if n >= 4:
                        evidence[ident][2].append((wrong, ref_number, signal))
        if (sorted(observed, key=lambda k: (-observed[k], k))[:25] != stock
                or observed.keys() != record['evidence'].keys()
                or any(abs(score - record['evidence'][k][0]) > 5.01e-10 for k, score in observed.items())):
            raise ValueError(f'Exact historical cosine candidates or score changed: {mid}')
        repeats, wrong = stock.copy(), stock.copy()
        support, wrong_support = 0, 0
        if can_change:
            valid = [k for k in stock[:5] if observed[k] >= max(.72, observed[stock[0]] - .08)]
            cache = {}
            for arm, slot in ((repeats, 1), (wrong, 2)):
                values = {k: repeat_score(evidence[k][0], evidence[k][slot], cache) for k in valid}
                chosen = max(valid, key=values.__getitem__, default=stock[0])
                supported = sum(v[0] >= .72 for v in values.values())
                if slot == 1:
                    support = supported
                else:
                    wrong_support = supported
                if chosen != stock[0] and values[chosen][0] >= .72 and values[chosen][0] > values[stock[0]][0]:
                    k = arm.index(chosen)
                    arm[0], arm[k] = arm[k], arm[0]
        results[mid] = dict(stock=stock, two_scans=repeats, wrong_scan=wrong, locked=lock,
                            known_energy_pair=i is not None, eligible=can_change, energy_separation_ev=energy,
                            donor_delta_da=donor[1] if donor else None, support=support, wrong_support=wrong_support,
                            stock_comparisons=comparisons, control_comparisons=wrong_calls)
    return results


def task_train():
    path, = (p for p in inputs.rglob('train.parquet') if COMP in [v.lower() for v in p.parts])
    return path


def predict():
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Contest RDKit required')
    train = task_train()
    collected, stocks, diagnostics = {}, {}, {}
    for panel, (slug, name, pin, _, _) in PANELS.items():
        old, = (p for p in inputs.rglob(name) if slug in p.parts)
        original = checked(old, pin)
        grouped, _, families, exclude = load_cohort(train, panel)
        ev = energy_scans(train, panel, grouped)
        pair_design = paired_scans(grouped, families, ev)
        bank, _, _ = collect(train, grouped, exclude)
        rows = compare(grouped, bank, original, pair_design)
        collected[panel] = rows
        stocks[panel] = pin
        diagnostics[panel] = dict(single_measured_ev_scans=len(ev), exact_stock=len(rows),
                                  known_pairs=len(pair_design), paired_wrong=sum(r[3] is not None for r in pair_design.values()),
                                  eligible_pairs=sum(r['eligible'] for r in rows.values()))
        del bank
        print(panel, diagnostics[panel], flush=True)
    pin = write(WORK / OUTPUT_NAME, collected)
    write(WORK / SEAL_NAME, dict(status='sealed', parents=stocks, diagnostics=diagnostics, prediction_sha256=pin, policy=POLICY))


def grade(parent, pin):
    RDLogger.DisableLog('rdApp.*')
    root, = (p for p in inputs.rglob(SEAL_NAME) if parent.split('/')[1] in p.parts)
    seal = checked(root, pin)
    if seal['status'] != 'sealed' or seal['policy'] != POLICY:
        raise ValueError('Prediction policy changed')
    archive = checked(root.with_name(OUTPUT_NAME), seal['prediction_sha256'])
    train = task_train()
    earlier_scaffolds = set()
    all_rows, score = [], {}
    for panel, records in archive.items():
        _, answers, families, _ = load_cohort(train, panel)
        if answers.keys() != records.keys() or (earlier_scaffolds & set(families.values())):
            raise ValueError(f'Scaffold-independent label roster changed: {panel}')
        earlier_scaffolds.update(families.values())
        per = []
        for mid, case in records.items():
            truth = answers[mid][0]
            values = {}
            for arm in ARMS:
                if set(case[arm]) != set(case['stock']) or (case['locked'] and case[arm] != case['stock']):
                    raise ValueError('Membership or a protected head changed')
                order = case[arm]
                values[arm] = order.index(truth) + 1 if truth in order else 0
            per.append(dict(panel=panel, molecule_id=mid, scaffold=sha256(families[mid].encode()).hexdigest(),
                            **values, swapped=int(case['stock'] != case['two_scans']),
                            wrong_swapped=int(case['stock'] != case['wrong_scan']),
                            **{k: v for k, v in case.items() if k not in ARMS}))
        subsets = {'all': per, 'eligible': [r for r in per if r['eligible']],
                   'matched_control': [r for r in per if r['eligible'] and r['donor_delta_da'] is not None]}
        score[panel] = {name: dict(**{a: summary(rows, a, 'stock') for a in ARMS},
                                   actual_vs_wrong=summary(rows, 'two_scans', 'wrong_scan'),
                                   swapped=sum(r['swapped'] for r in rows), wrong_swapped=sum(r['wrong_swapped'] for r in rows),
                                   has_repeated_support=sum(r['support'] > 0 for r in rows))
                        for name, rows in subsets.items() if rows}
        all_rows.extend(per)
    path = WORK / ROWS_NAME
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    write(WORK / RESULT_NAME, dict(status='scored', prediction_seal_sha256=pin,
                                   diagnostics=seal['diagnostics'], rows_sha256=sha256(path.read_bytes()).hexdigest(),
                                   scores=score, policy=POLICY,
                                   scope='Two non-copy measured spectra, not a verified independent laboratory accession. '
                                         'Known-identity library substage only. Class1 overlaps NP234 and is not independent.'))
