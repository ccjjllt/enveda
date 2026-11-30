"""Verify offline SIRIUS fragmentation trees on anonymous E18057 native adducts."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic


SLUG = 'enveda-075-e18057-sirius-native-formula-smoke'
RELEASES = {'6.5.4': 'jiyujia/enveda-075-sirius-654-release', '4.9.3': 'jiyujia/enveda-075-sirius-493-release'}
CURRENT_ASSET_PIN = '9556237eb8306f27dede2b7e3404952e02729a052b87fe942857bd26d20c9d63'
LEGACY_INPUT_PIN = '3d61451cca247a47143cf56a7f907b9f191185655cb08aca7a71b06f80bb0aeb'
QUERY = 'jiyujia/enveda-075-e180-nonprotonated-blind/2'
MANIFEST_PIN = '6e186305b998e7a6fba5b71204730487cfdc9c57919574fc76d8694d1c14f950'
QUERY_PIN = '1bf6570d2684bd6f6c831daa08598503d892d75b3bc8dd6be4347e9c63370235'
RANK = 'jiyujia/enveda-075-e18057-complete-formula-head/1'
RANK_PIN = '9719787771acde3a2960f3dc2c5b91ddbff1bae07ebd577712d3bc2917f87a83'
RANK_ROWS_PIN = '81a263f67241349716b20bb22c1ae9112e4921dbab4d08c3b4e721a1ac010371'
ADDUCTS = {'[M-H2O+H]+', '[M-2H2O+H]+', '[M+NH4]+', '[M-H2O-H]-', '[M+Na]+', '[M+K]+'}
NON_PROTON_CARRIERS = {'[M+Na]+': 'Na', '[M+K]+': 'K'}
SEAL = 'sirius_native_formula_smoke_seal.json'
RESULT = 'sirius_native_formula_smoke_result.json'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def artifact(root, ref, name, pin):
    slug = ref.split('/')[1]
    files = sorted({p.resolve() for p in root.rglob(name) if slug in p.parts and p.is_file()})
    if len(files) != 1 or digest(files[0]) != pin:
        raise ValueError(f'Unexpected input count or SHA-256 for {ref} {name}')
    return files[0]


def write_json(path, document):
    raw = (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def composition(text):
    tokens = re.findall(r'([A-Z][a-z]?)([1-9][0-9]*)?', text)
    if not tokens or ''.join(element + count for element, count in tokens) != text:
        raise ValueError(f'Invalid formula {text!r}')
    out = Counter()
    for element, count in tokens:
        out[element] += int(count or 1)
    return out


def ion_composition(text):
    expression = re.sub(r'\s+', '', text)
    matched = re.fullmatch(r'\[M((?:[+-]\d*[A-Za-z][A-Za-z0-9]*)+)\]([+-])', expression)
    if matched is None:
        raise ValueError(f'Unsupported output adduct {text!r}')
    shift = Counter()
    for sign, multiplier, fragment in re.findall(r'([+-])(\d*)([A-Za-z][A-Za-z0-9]*)', matched[1]):
        factor = int(multiplier or 1) * (1 if sign == '+' else -1)
        for element, count in composition(fragment).items():
            shift[element] += factor * count
    return matched[2], shift


def frozen_selection(inputs):
    import pyarrow.parquet as pq

    manifest = json.loads(artifact(inputs, QUERY, 'blind_manifest.json', MANIFEST_PIN).read_text())
    if (manifest['molecules'], manifest['spectra'], manifest['files']['test.parquet']) != (57, 201, QUERY_PIN):
        raise ValueError('Anonymous E18057 input geometry changed')
    seal = json.loads(artifact(inputs, RANK, 'complete_formula_seal.json', RANK_PIN).read_text())
    if (seal['status'], seal['cases'], seal['candidates'], seal['rankings_sha256']) != ('sealed', 57, 5580, RANK_ROWS_PIN):
        raise ValueError('Frozen bounded formula ranking differs')
    rankings = json.loads(artifact(inputs, RANK, 'complete_formula_predictions.json', RANK_ROWS_PIN).read_text())
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = pq.read_table(artifact(inputs, QUERY, 'test.parquet', QUERY_PIN), columns=columns).to_pylist()
    by_molecule = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_molecule[row['molecule_id']][row['adduct']].append(row)
    if len(rows) != 201 or len(rankings) != 57 or by_molecule.keys() != rankings.keys():
        raise ValueError('The frozen spectra and ranking roster do not match')

    groups = defaultdict(list)
    for mid in rankings:
        adduct = min(by_molecule[mid], key=lambda ion: (-len(by_molecule[mid][ion]), ion))
        if rankings[mid]['adduct'] != adduct:
            raise ValueError(f'Frozen dominant native adduct disagrees for {mid}')
        groups[adduct].append(mid)
    if set(groups) != ADDUCTS:
        raise ValueError(f'Unexpected dominant adducts {sorted(groups)}')

    selected = {}
    for adduct, ids in sorted(groups.items()):
        mid = min(ids, key=lambda item: sha256(f'sirius-e18057-native-smoke-v1|{item}'.encode()).digest())
        arms = rankings[mid]['arms']
        proposals = {arm: arms[arm][:2] for arm in ('fiddle', 'c34', 'formula')}
        formulas = list(dict.fromkeys(formula for choice in proposals.values() for formula in choice))
        if not formulas or not set(formulas) <= set(arms['mass']):
            raise ValueError(f'Shortlist has no feasible frozen formulas for {mid}')
        if len({frozenset(composition(f).items()) for f in formulas}) != len(formulas):
            raise ValueError('Duplicate elemental compositions in the normalized shortlist')
        rows = sorted(by_molecule[mid][adduct], key=lambda row: row['spectrum_id'])
        selected[mid] = dict(adduct=adduct, cohort=len(ids), formulas=formulas, proposals=proposals, scans=rows)
    return selected


def write_ms(path, mid, case):
    scans = case['scans']
    masses = [float(row['precursor_mz']) for row in scans]
    if any(not math.isfinite(x) or x <= 0 for x in masses):
        raise ValueError(f'Invalid observed precursor for {mid}')
    center = median(masses)
    precursor = min(masses, key=lambda value: (abs(value - center), value))
    lines = [f'>compound {mid}', f'>feature_id {mid}', f'>ionization {case["adduct"]}', f'>parentmass {precursor:.15g}']
    for scan in scans:
        peaks = sorted((float(mz), float(intensity)) for mz, intensity in
                       zip(scan['ms2_mzs'], scan['ms2_normalized_intensities'], strict=True)
                       if math.isfinite(mz) and math.isfinite(intensity) and mz > 0 and intensity > 0)
        if not peaks:
            raise ValueError(f'Empty measured scan {scan["spectrum_id"]}')
        lines.extend(('', '>ms2'))
        lines.extend(f'{mz:.17g} {intensity:.17g}' for mz, intensity in peaks)
    path.write_text('\n'.join(lines) + '\n')
    return dict(adduct=case['adduct'], cohort=case['cohort'], candidates=case['formulas'], proposals=case['proposals'],
                precursor_mz=precursor, observed_precursor_mz=masses, ids=[r['spectrum_id'] for r in scans], ms_sha256=digest(path))


def tree_rows(path, mid, case, legacy):
    expected = {frozenset(composition(f).items()): f for f in case['formulas']}
    wanted_charge, wanted_shift = ion_composition(case['adduct'])
    accepted, rejected = [], []
    with path.open(newline='') as stream:
        rows = csv.DictReader(stream, delimiter='\t')
        required = {'molecularFormula', 'adduct', 'precursorFormula', 'TreeScore'}
        if not legacy:
            required.update(('IsotopeScore', 'mappingFeatureId'))
        if not required <= set(rows.fieldnames or []):
            raise ValueError(f'Missing expected SIRIUS columns: {rows.fieldnames}')
        for row in rows:
            raw = {name: row.get(name) for name in sorted(required | {'IsotopeScore'})}
            reasons = []
            try:
                charge, shift = ion_composition(row['adduct'])
                neutral = composition(row['molecularFormula'])
                formula = expected.get(frozenset(neutral.items()))
                precursor = neutral.copy()
                precursor.update(shift)
                if any(value < 0 for value in precursor.values()):
                    reasons.append('negative_ion_composition')
                if charge != wanted_charge or shift != wanted_shift:
                    reasons.append('adduct_identity')
                reported = row['precursorFormula']
                if legacy:
                    # v4 writes the measured neutral formula after removing the charge carrier.
                    # Restore its reported carrier independently of the neutral source shortlist.
                    carrier = NON_PROTON_CARRIERS.get(case['adduct'], 'H')
                    measured = composition(reported)
                    measured[carrier] += 1 if charge == '+' else -1
                else:
                    measured = composition(reported[:-1]) if reported[-1:] == charge else Counter()
                if +precursor != +measured:
                    reasons.append('neutral_formula_round_trip')
                score = float(row['TreeScore'])
                if not math.isfinite(score):
                    reasons.append('nonfinite_tree_score')
                isotope = row.get('IsotopeScore')
                if isotope not in (None, '', 'N/A', 'NA', 'NaN', 'null') and float(isotope) != 0.0:
                    reasons.append('unexpected_isotope_score')
                if formula is None:
                    reasons.append('outside_shortlist')
                if not legacy and row['mappingFeatureId'] != mid:
                    reasons.append('mapping_feature_id')
            except (ValueError, TypeError) as exc:
                reasons.append(str(exc))
            if reasons:
                rejected.append(dict(row=raw, reasons=reasons))
            else:
                accepted.append(dict(formula=formula, tree_score=score, sirius=raw))
    if len({row['formula'] for row in accepted}) != len(accepted):
        raise ValueError('SIRIUS returned duplicate candidates for the native ion')
    returned = {row['formula'] for row in accepted}
    return dict(accepted=accepted, rejected=rejected, missing=[f for f in case['formulas'] if f not in returned],
                raw_summary_sha256=digest(path))


def smoke(inputs, out, release_ref, release_pin, version_label, asset_pin):
    release = json.loads(artifact(inputs, release_ref, 'sirius_release_seal.json', release_pin).read_text())
    if (release['status'], release['version'], release['archive_sha256']) != ('PINNED', version_label, asset_pin):
        raise ValueError('Incorrect frozen official SIRIUS distribution')
    archive = artifact(inputs, release_ref, release['archive'], asset_pin)
    legacy = version_label == '4.9.3'
    selected = frozen_selection(inputs)
    completed = {}
    with TemporaryDirectory(prefix='sirius-native-') as directory:
        work = Path(directory)
        subprocess.run(['unzip', '-q', str(archive), '-d', str(work)], check=True, timeout=180)
        executable = work / release['executable']
        version = subprocess.run([str(executable), '--version'], capture_output=True, text=True, check=True, timeout=50, cwd=work)
        version_text = version.stdout + version.stderr
        if version_label not in version_text:
            raise ValueError(f'Unexpected SIRIUS version: {version_text[-500:]}')

        plan = {mid: write_ms(work / f'{mid}.ms', mid, case) for mid, case in selected.items()}
        plan_pin = write_json(out / 'sirius_native_formula_smoke_inputs.json', plan)
        if legacy and plan_pin != LEGACY_INPUT_PIN:
            raise ValueError('Legacy verification changed a v6 smoke input or candidate shortlist')
        for mid, case in selected.items():
            project = work / f'{mid}-project'
            summary = work / f'{mid}-summary'
            output_arg = '--output' if legacy else '--project'
            command = [str(executable), '--input', str(work / f'{mid}.ms'), output_arg, str(project),
                       'formula' if legacy else 'formulas', '--profile', 'qtof', '--ppm-max', '10', '--ppm-max-ms2', '10',
                       '--no-isotope-filter', '--no-isotope-score', '--tree-timeout', '12', '--compound-timeout', '100',
                       '--candidates', str(len(case['formulas']))]
            if legacy:
                command += ['--database', 'none', '--ions-considered', case['adduct'], '--ions-enforced', case['adduct']]
                for formula in case['formulas']:
                    command.extend(('--formulas', formula))
            else:
                command += ['--bottom-up-search', 'DISABLED', '--adducts-considered', case['adduct'],
                            '--adducts-enforced', case['adduct'], '--formulas', ','.join(case['formulas']),
                            'write-summaries', '--full-summary', '--output', str(summary)]
            start = monotonic()
            log = out / f'sirius_native_{mid}.log'
            with log.open('w') as stream:
                try:
                    code = subprocess.run(command, text=True, stdout=stream, stderr=subprocess.STDOUT, timeout=180, cwd=work).returncode
                except subprocess.TimeoutExpired:
                    code = 'TIMEOUT'
            observed = dict(return_code=code, seconds=round(monotonic() - start, 3), log_sha256=digest(log))
            paths = list(project.rglob('formula_candidates.tsv')) if legacy else list(summary.glob('formula_identifications_all.tsv'))
            if len(paths) == 1:
                raw = out / f'sirius_native_{mid}.tsv'
                raw.write_bytes(paths[0].read_bytes())
                try:
                    observed.update(tree_rows(raw, mid, case, legacy))
                except ValueError as exc:
                    observed['parse_error'] = str(exc)
            else:
                observed.update(missing=case['formulas'], summary_count=len(paths))
                observed['project_paths'] = sorted(str(p.relative_to(project)) for p in project.rglob('*') if p.is_file())[:30]
                terms = ('unmatched argument', 'error', 'exception', 'no candidates')
                observed['cli_diagnostics'] = [line for line in log.read_text(errors='replace').splitlines()
                                               if any(term in line.lower() for term in terms)][:10]
            completed[mid] = observed
            print(mid, case['adduct'], code, len(observed.get('accepted', [])), flush=True)

    valid = {mid for mid, row in completed.items() if row['return_code'] == 0 and row.get('accepted') and not row.get('rejected')}
    result_pin = write_json(out / RESULT, completed)
    write_json(out / SEAL, dict(status='SMOKE_VERIFIED' if len(valid) == len(plan) else 'INCOMPLETE',
                                release=release_ref, release_seal_sha256=release_pin, asset_sha256=asset_pin,
                                sirius_version=version_label,
                                query=QUERY, query_sha256=QUERY_PIN, rank=RANK, rank_rows_sha256=RANK_ROWS_PIN,
                                input_sha256=plan_pin, result_sha256=result_pin, selected=len(plan),
                                verified=sorted(valid), expected_adducts=sorted(ADDUCTS),
                                candidate_slots=sum(len(case['formulas']) for case in selected.values()),
                                valid_tree_rows=sum(len(row.get('accepted', [])) for row in completed.values()),
                                no_truth=True))


def build(out, release_ref, release_pin, version, asset_pin):
    if not re.fullmatch(re.escape(RELEASES[version]) + r'/[1-9]\d*', release_ref) or not re.fullmatch(r'[0-9a-f]{64}', release_pin):
        raise ValueError('Expected an exact release kernel version and seal digest')
    if not re.fullmatch(r'[0-9a-f]{64}', asset_pin) or (version == '6.5.4' and asset_pin != CURRENT_ASSET_PIN):
        raise ValueError('Expected the frozen release archive SHA-256')
    source = Path(__file__).read_text().split('\ndef build(', 1)[0]
    runtime = source + ('\nsmoke(Path("/kaggle/input"), Path("/kaggle/working"), '
                        f'{release_ref!r}, {release_pin!r}, {version!r}, {asset_pin!r})\n')
    compile(runtime, 'run.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    refs = [release_ref, QUERY, RANK]
    slug = f'{SLUG}-493' if version == '4.9.3' else SLUG
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                competition_sources=[], dataset_sources=[], kernel_sources=refs)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), mounts=refs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--release-ref', required=True)
    cli.add_argument('--release-pin', required=True)
    cli.add_argument('--version', choices=sorted(RELEASES), required=True)
    cli.add_argument('--asset-pin', required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
