"""Audit the recorded acquisition energy of the frozen RIKEN query scans."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-riken-native-energy-repeatability'
REF = 'jiyujia/enveda-075-riken-cross-source-library/1'
AUDIT = 'riken_native_energy_audit.json'
TRAIN_PIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
PANEL = 'RIKEN619'
POLICY_TEXT = (
    'Retain original noncopy query scans and exact top-25 cosine ranks. Use explicit scalar original '
    'energy in the same native unit, same recorded instrument_type and same adduct; derived eV never '
    'defines a pair. Find the largest span within each stratum; across different strata prefer eV, volts, '
    'explicit relative NCE, then native percentages, without comparing spans in different units. '
    'For the wrong scan keep the same instrument label, adduct, native unit and exact high-energy '
    'setting, within 10 Da, and require different identity, scaffold and noncopy spectrum. '
    'Lock an original cosine >=0.90; use only original top-five candidates within 0.08 of the head '
    'and cosine >=0.72. Require two noncopy reference scans and higher minimum support. '
    'Run ranking only if at least one eligible challenger and matched wrong scan exist.'
)


def unit_tag(value):
    return re.sub(r'\s+', '', str(value or '')).casefold()


def native_value(original, units):
    tags = {
        'ev': 'eV', 'electronvolt': 'eV', 'electronvolts': 'eV',
        'v': 'V', 'volt': 'V', 'volts': 'V',
        'nce': 'NCE', 'normalizedcollisionenergy': 'NCE', '%nce': 'NCE', 'nce%': 'NCE',
        '%': 'percent', 'percent': 'percent', 'percentage': 'percent',
    }
    text = str(original or '').strip()
    original_unit = unit_tag(units)
    if not text or text.casefold() in {'nan', 'none', 'na', 'n/a', 'unknown', 'not specified'}:
        return 'missing_original', None
    number = r'([+]?(?:\d+(?:\.\d*)?|\.\d+))'
    scalar = re.fullmatch(rf'{number}\s*(.*)', text)
    nce = re.fullmatch(rf'nce\s*[:=]?\s*{number}\s*%?', text, flags=re.I)
    if nce:
        value, suffix = float(nce[1]), 'NCE'
    elif scalar and (not scalar[2] or unit_tag(scalar[2]) in tags):
        value, suffix = float(scalar[1]), tags.get(unit_tag(scalar[2]))
    elif len(re.findall(r'\d+(?:\.\d+)?', text)) > 1 and re.search(r'[,;/–—-]|\bto\b', text, re.I):
        return 'stepped_or_range_original', None
    else:
        return 'unparsed_original', None
    labelled = tags.get(original_unit)
    if original_unit not in {'', 'unknown', 'na', 'n/a', 'none', 'nan', 'notprioritized'} and labelled is None:
        return 'unrecognized_unit', None
    if suffix and labelled and suffix != labelled:
        if {suffix, labelled} == {'NCE', 'percent'}:
            labelled = suffix = 'NCE'
        else:
            return 'conflicting_unit', None
    unit = labelled or suffix
    if unit is None:
        return 'scalar_without_explicit_unit', None
    if not isfinite(value) or value <= 0:
        return 'nonpositive_or_invalid_original', None
    return 'native_' + unit, (unit, value)


def audit_energy(train, grouped, answers):
    targets = defaultdict(dict)
    for mid, scans in grouped.items():
        for index, (adduct, mass, signal) in enumerate(scans):
            targets[adduct, mass].setdefault(signal[4], []).append((mid, index))
    joined = defaultdict(set)
    for batch in arrowds.dataset(train, format='parquet').to_batches(
            filter=arrowds.field('ingest_lib') == TARGET_SOURCE,
            columns=[*COL, 'collision_energy_orig', 'collision_energy_orig_units', 'collision_energy_ev']):
        for row in batch.to_pylist():
            wanted = targets.get((row['adduct'], row['precursor_mz']))
            if not wanted or analyzer(row['instrument_type']) != 'FT':
                continue
            signal = peaks(row, True)
            if signal is None or signal[4] not in wanted:
                continue
            structure = describe(row['normalized_smiles'])
            if structure is None:
                continue
            for mid, index in wanted[signal[4]]:
                if structure[0] == answers[mid][0]:
                    device = ' '.join(str(row['instrument_type']).casefold().split())
                    joined[mid, index].add((device, row['collision_energy_orig'], row['collision_energy_orig_units'],
                                           len(row['collision_energy_ev'] or [])))
    expected = sum(map(len, grouped.values()))
    if len(joined) != expected:
        raise ValueError(f'The frozen roster has {expected - len(joined)} unmatched scans')
    values, instruments, table = {}, Counter(), []
    raw_units, original_examples, classes, ev_counts = Counter(), Counter(), Counter(), Counter()
    for (mid, index), records in sorted(joined.items()):
        resolved = set()
        raw_units.update({str(unit) for _, _, unit, _ in records})
        original_examples.update({(str(unit), str(raw)) for _, raw, unit, _ in records})
        ev_counts.update({len_class for _, _, _, len_class in records})
        instruments.update({device for device, _, _, _ in records})
        for device, raw, unit, _ in records:
            kind, pair = native_value(raw, unit)
            resolved.add((kind, device, pair))
        if len(resolved) != 1:
            classes['conflicting_source_records'] += 1
            continue
        kind, device, pair = next(iter(resolved))
        classes[kind] += 1
        if pair is not None:
            values[mid, index] = (device, *pair)
        table.append(dict(molecule_id=mid, scan_index=index, instrument_label=device, mode=kind,
                          original_unit=pair[0] if pair else None, original_energy=pair[1] if pair else None))
    audit = dict(cohort_spectra=expected, raw_units=dict(raw_units), native_class_counts=dict(classes),
                 instrument_labels=dict(instruments), derived_ev_list_sizes=dict(sorted(ev_counts.items())),
                 common_exact_original_values=[dict(unit=unit, value=raw, spectra=n)
                                                for (unit, raw), n in original_examples.most_common(32)],
                 original_columns=['collision_energy_orig', 'collision_energy_orig_units'],
                 derived_ev_is_diagnostic_only=True)
    return values, audit, table


def native_pairs(grouped, families, values):
    precedence = {'eV': 0, 'V': 1, 'NCE': 2, 'percent': 3}
    donors = defaultdict(list)
    for (mid, index), (device, unit, value) in values.items():
        adduct, precursor, spectrum = grouped[mid][index]
        donors[device, adduct, unit, value].append((precursor, spectrum[4], mid, index))
    for rows in donors.values():
        rows.sort()
    result, modes = {}, Counter()
    for mid, scans in sorted(grouped.items()):
        strata = defaultdict(list)
        for index, (adduct, _, signal) in enumerate(scans):
            info = values.get((mid, index))
            if info is not None:
                device, unit, value = info
                strata[device, adduct, unit].append((value, signal[4], index))
        possible = []
        for (device, adduct, unit), entries in strata.items():
            first, last = min(entries), max(entries)
            if last[0] > first[0] and not copy(scans[first[2]][2], scans[last[2]][2]):
                possible.append((precedence[unit], first[0] - last[0], device, adduct, unit, first, last))
        if not possible:
            continue
        _, negative_span, device, adduct, unit, first, last = min(possible)
        i, j = first[2], last[2]
        _, mass, signal = scans[j]
        matching = donors[device, adduct, unit, last[0]]
        low = bisect_left(matching, (mass - 10,))
        high = bisect_right(matching, (mass + 10, '\uffff'))
        ordered = sorted((abs(mass - other_mass), token, other, idx)
                         for other_mass, token, other, idx in matching[low:high]
                         if other != mid and families[other] != families[mid] and token != signal[4])
        wrong = None
        for delta, _, other, index in ordered:
            candidate = grouped[other][index][2]
            if not copy(candidate, signal) and not copy(candidate, scans[i][2]):
                wrong = candidate, delta
                break
        modes[unit] += 1
        result[mid] = (i, j, -negative_span, wrong)
    return result, dict(modes)


def native_predict():
    RDLogger.DisableLog('rdApp.*')
    train = task_train()
    from hashlib import file_digest
    with train.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != TRAIN_PIN:
            raise ValueError('Unexpected training archive version')
    slug, name, pin, _, _ = PANELS[PANEL]
    old, = (p for p in inputs.rglob(name) if slug in p.parts)
    original = checked(old, pin)
    grouped, answers, families, exclude = load_cohort(train, PANEL)
    if set(grouped) != original.keys():
        raise ValueError('Exact archived query identities changed')
    values, audit, table = audit_energy(train, grouped, answers)
    pairs, modes = native_pairs(grouped, families, values)
    eligible, competing, matched = set(), set(), set()
    for mid, case in pairs.items():
        row = original[mid]
        slate = row['baseline']
        if len(slate) < 2:
            continue
        head = row['evidence'][slate[0]][0]
        if head >= .90:
            continue
        eligible.add(mid)
        if any(row['evidence'][key][0] >= max(.72, head - .08) for key in slate[1:5]):
            competing.add(mid)
            if case[3] is not None:
                matched.add(mid)
    scan_pin = write(WORK / 'riken_native_energy_scans.json', table)
    audit.update(query_cases=len(grouped), native_scan_rows_sha256=scan_pin, candidate_archive_sha256=pin,
                 eligible_unlocked_pairs=len(eligible), viable_challenger_pairs=len(competing),
                 matched_viable_wrong_scan_pairs=len(matched), same_native_mode_pairs=len(pairs),
                 selected_pair_modes=modes, wrong_scan_pairs=sum(v[3] is not None for v in pairs.values()))
    if not matched:
        write(WORK / AUDIT, dict(status='coverage_stop', diagnostics=audit, policy=POLICY))
        return
    bank, _, _ = collect(train, grouped, exclude)
    rows = compare(grouped, bank, original, pairs)
    for row in rows.values():
        row['native_energy_span'] = row.pop('energy_separation_ev')
    out_pin = write(WORK / OUTPUT_NAME, {PANEL: rows})
    seal_pin = write(WORK / SEAL_NAME, dict(status='sealed', parents={PANEL: pin}, diagnostics={PANEL: audit},
                                          prediction_sha256=out_pin, policy=POLICY))
    write(WORK / AUDIT, dict(status='ready_for_blind_grade', diagnostics=audit, policy=POLICY, prediction_seal_sha256=seal_pin))


def build(stage, out, parent=None, pin=None):
    common = run_path(str(HERE.parent / 'virtual_np' / 'build.py'))
    extract = run_path(str(HERE.parent / 'source_rank_fusion' / 'real_trace_build.py'))['functions']
    original = (HERE / 'run.py').read_text().split('def rank(', 1)[0]
    original = original.replace('def collect(train, grouped):', 'def collect(train, grouped, exclude_reference):')
    start = original.index('            if (source in UNKNOWN or')
    end = original.index('                continue', start)
    original = original[:start] + '            if exclude_reference(source,device):\n' + original[end:]
    replica = (HERE / 'replicate.py').read_text().split('def replication_main():', 1)[0]
    repeatability = (HERE / 'scan_repeatability.py').read_text().replace(
        'Two non-copy measured spectra, not a verified independent laboratory accession. ',
        'Frozen RIKEN known-identity reference match with native energy and instrument labels. ').replace(
        'Known-identity library substage only. Class1 overlaps NP234 and is not independent.',
        'Exact archived cosines. Original setting is not converted and no leaderboard change is measured.')
    names = ('native_value', 'unit_tag', 'audit_energy', 'native_pairs', 'native_predict')
    header = ('from pathlib import Path\nimport sys,subprocess,re\ninputs=Path("/kaggle/input")')
    defs = '\n'.join(f'{name} = {globals()[name]!r}' for name in ('AUDIT', 'TRAIN_PIN', 'PANEL'))
    if stage == 'grade':
        if not parent or not parent.startswith(f'jiyujia/{SLUG}/') or len(pin or '') != 64:
            raise ValueError('Expected the frozen predictor version and seal')
        entry, sources, suffix = f'grade({parent!r}, {pin!r})', [parent], '-score'
    else:
        entry, sources, suffix = 'native_predict()', [REF], ''
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], original, replica, repeatability, defs,
                           f'POLICY = {POLICY_TEXT!r}', extract(Path(__file__), names),
                           extract(HERE.parent / 'source_rank_fusion' / 'npx_head_protection.py', ['summary']), entry))
    slug = SLUG + suffix
    compile(runtime, slug, 'exec')
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'], dataset_sources=[common['WHEEL']],
                kernel_sources=sources, docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return sha256(runtime.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--parent')
    parser.add_argument('--pin')
    print(build(**vars(parser.parse_args())))
