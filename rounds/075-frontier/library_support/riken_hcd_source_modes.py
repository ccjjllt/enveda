"""Measure the coverage of explicit source NCE/HCD after the strict RIKEN audit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
STRICT = HERE / 'riken_native_energy.py'
STRICT_CODE_PIN = '0755d6ec6a04fb03eaad96d0bf224683ce8413d970a0e838d177ba8fc47fd023'
STRICT_PREDICT = 'jiyujia/enveda-075-riken-native-energy-repeatability/1'
STRICT_SCAN_PIN = '723cdd80cf26bf0dde19592a7c03d6e9859d4d8b5e59e39b49e848af823426cd'
SLUG = 'enveda-075-riken-hcd-source-modes'
AUDIT = 'riken_hcd_source_modes_audit.json'
HCD_MODE = 'NCE/HCD'
MIN_SCAFFOLDS = 5
POLICY = (
    'Post-inventory condition on the frozen RIKEN619 roster. Accept a positive scalar followed '
    'only by HCD with explicit original NCE, retaining a separate NCE/HCD mode. Pair noncopy '
    'spectra at different NCE/HCD settings under the same recorded instrument and adduct. '
    'Copy the strict donor rule with the exact high setting and mode, within 10 Da, with '
    'different identity, generic scaffold and noncopy spectrum. Score only if at least five '
    'generic scaffolds have new paired challenger opportunities with an exact matched donor '
    'and no strict native energy pair. Keep the archived cosine top-25, 0.90 leader lock, '
    'original top-five within 0.08 of the leader and at least 0.72, with the original two '
    'noncopy reference support and matched wrong-scan replay using the same reference budget.'
)


def native_value(original, units):
    match = re.fullmatch(r'([+]?(?:\d+(?:\.\d*)?|\.\d+))\s*HCD', str(original or '').strip(), flags=re.I)
    if match and unit_tag(units) in {'nce', 'normalizedcollisionenergy', '%nce', 'nce%'}:
        value = float(match[1])
        if isfinite(value) and value > 0:
            return 'native_' + HCD_MODE, (HCD_MODE, value)
    return strict_native_value(original, units)


def challenger_coverage(original, pairs):
    unlocked, competing, matched = set(), set(), set()
    for mid, case in pairs.items():
        row = original[mid]
        slate = row['baseline']
        if len(slate) < 2:
            continue
        head = row['evidence'][slate[0]][0]
        if head >= .90:
            continue
        unlocked.add(mid)
        if any(row['evidence'][key][0] >= max(.72, head - .08) for key in slate[1:5]):
            competing.add(mid)
            if case[3] is not None:
                matched.add(mid)
    return unlocked, competing, matched


def hcd_predict():
    RDLogger.DisableLog('rdApp.*')
    train = task_train()
    from hashlib import file_digest
    with train.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != TRAIN_PIN:
            raise ValueError('Unexpected training archive version')
    slug, name, pin, roster_size, scan_size = PANELS[PANEL]
    old, = (p for p in inputs.rglob(name) if slug in p.parts)
    original = checked(old, pin)
    grouped, answers, families, exclude = load_cohort(train, PANEL)
    if len(grouped) != roster_size or grouped.keys() != original.keys():
        raise ValueError('Exact archived query identities changed')

    strict_path, = (p for p in inputs.rglob('riken_native_energy_scans.json')
                    if STRICT_PREDICT.split('/')[1] in p.parts)
    strict_rows = checked(strict_path, STRICT_SCAN_PIN)
    strict_values = {(row['molecule_id'], row['scan_index']):
                     (row['instrument_label'], row['original_unit'], row['original_energy'])
                     for row in strict_rows if row['original_unit'] is not None}
    strict_pairs, _ = native_pairs(grouped, families, strict_values)
    if len(strict_pairs) != 235 or len(challenger_coverage(original, strict_pairs)[2]) != 2:
        raise ValueError('Strict native-energy control coverage changed')

    parsed, audit, table = audit_energy(train, grouped, answers)
    if audit['cohort_spectra'] != scan_size:
        raise ValueError('Incomplete frozen RIKEN spectra')
    hcd_values = {key: value for key, value in parsed.items() if value[1] == HCD_MODE}
    hcd_pairs, modes = native_pairs(grouped, families, hcd_values)
    new_pairs = {mid: case for mid, case in hcd_pairs.items() if mid not in strict_pairs}
    unlocked, competing, matched = challenger_coverage(original, new_pairs)
    all_unlocked, all_competing, all_matched = challenger_coverage(original, hcd_pairs)
    matched_scaffolds = len({families[mid] for mid in matched})
    scan_pin = write(WORK / 'riken_hcd_source_modes_scans.json', table)
    audit.update(query_cases=len(grouped), candidate_archive_sha256=pin, native_scan_rows_sha256=scan_pin,
                 strict_scan_rows_sha256=STRICT_SCAN_PIN, strict_same_native_mode_pairs=len(strict_pairs),
                 hcd_scalar_scans=len(hcd_values), hcd_identities=len({mid for mid, _ in hcd_values}),
                 hcd_exact_settings=dict(sorted(Counter(value for _, _, value in hcd_values.values()).items())),
                 selected_pair_modes=modes, hcd_pairs=len(hcd_pairs), hcd_unlocked_pairs=len(all_unlocked),
                 hcd_wrong_scan_pairs=sum(case[3] is not None for case in hcd_pairs.values()),
                 hcd_challenger_pairs=len(all_competing), hcd_matched_challenger_pairs=len(all_matched),
                 overlap_strict_pairs=len(hcd_pairs.keys() & strict_pairs.keys()), new_hcd_pairs=len(new_pairs),
                 new_hcd_unlocked_pairs=len(unlocked), new_hcd_challenger_pairs=len(competing),
                 new_hcd_matched_challenger_pairs=len(matched), matched_challenger_scaffolds=matched_scaffolds,
                 minimum_matched_scaffolds=MIN_SCAFFOLDS)
    if matched_scaffolds < MIN_SCAFFOLDS:
        write(WORK / AUDIT, dict(status='coverage_stop', diagnostics=audit, policy=POLICY))
        return

    bank, _, _ = collect(train, grouped, exclude)
    rows = compare(grouped, bank, original, {mid: new_pairs[mid] for mid in matched})
    for row in rows.values():
        row['native_energy_span'] = row.pop('energy_separation_ev')
    out_pin = write(WORK / OUTPUT_NAME, {PANEL: rows})
    seal_pin = write(WORK / SEAL_NAME, dict(status='sealed', parents={PANEL: pin}, diagnostics={PANEL: audit},
                                          prediction_sha256=out_pin, policy=POLICY))
    write(WORK / AUDIT, dict(status='ready_for_blind_grade', diagnostics=audit, policy=POLICY,
                             prediction_seal_sha256=seal_pin))


def build(stage, out, parent=None, pin=None):
    if sha256(STRICT.read_bytes()).hexdigest() != STRICT_CODE_PIN:
        raise ValueError('The frozen strict energy implementation changed')
    strict = run_path(str(STRICT))
    extract = run_path(str(HERE.parent / 'source_rank_fusion' / 'real_trace_build.py'))['functions']
    with TemporaryDirectory() as scratch:
        frozen = Path(scratch)
        strict['build']('predict', frozen)
        runtime = (frozen / 'run.py').read_text()
        metadata = json.loads((frozen / 'kernel-metadata.json').read_text())
    if not runtime.endswith('\n\nnative_predict()') or runtime.count("'percent': 3}") != 1:
        raise ValueError('The frozen runtime entry or modes changed')
    runtime = runtime.removesuffix('\n\nnative_predict()').replace("'percent': 3}", f"'percent': 3, {HCD_MODE!r}: 4}}")
    constants = ('AUDIT', 'STRICT_PREDICT', 'STRICT_SCAN_PIN', 'HCD_MODE', 'MIN_SCAFFOLDS', 'POLICY')
    definitions = '\n'.join(f'{name} = {globals()[name]!r}' for name in constants)
    additions = extract(Path(__file__), ('native_value', 'challenger_coverage', 'hcd_predict'))
    if stage == 'grade':
        if not parent or not parent.startswith(f'jiyujia/{SLUG}/') or len(pin or '') != 64:
            raise ValueError('Expected the frozen HCD predictor version and seal')
        entry, sources, slug = f'grade({parent!r}, {pin!r})', [parent], SLUG + '-score'
    else:
        entry, sources, slug = 'hcd_predict()', [strict['REF'], STRICT_PREDICT], SLUG
    runtime = '\n\n'.join((runtime, definitions, 'strict_native_value = native_value', additions, entry))
    compile(runtime, slug, 'exec')
    metadata.update(id=f'jiyujia/{slug}', title=slug, kernel_sources=sources)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sha256(runtime.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--parent')
    parser.add_argument('--pin')
    print(build(**vars(parser.parse_args())))
