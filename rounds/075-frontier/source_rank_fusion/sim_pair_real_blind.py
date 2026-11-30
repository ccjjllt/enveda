"""Freeze measured MassBank and CASMI spectra against their original candidate lists."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-sim-pair-real-blind'
REF = f'{OWNER}/{SLUG}/1'
SPECTRA = 'sim_pair_evaluation_spectra.json'
SEAL = 'sim_pair_evaluation_blind_seal.json'
FIELDS = ('molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'precursor_mz',
          'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units',
          'ms2_mzs', 'ms2_normalized_intensities')
POLICY = (
    'Freeze the original v80 MassBank 110 terminal 25 and the measured-metadata CASMI v4 terminal 25. '
    'No labels or fit sources in this phase. Store unchanged measured peaks, literal candidate positions, '
    'same-formula positions of the first five, and the original finite library/observed APEX protection. '
    'A donor is the closest distinct query of the same panel, adduct, instrument, energy profile and scan count. '
    'Prioritize a maximum per-scan precursor gap of 10 ppm. Record a separate 1000 ppm sensitivity control. '
    'Zero control blanks query peaks, and all controls keep the recipient candidate slate.'
)


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Changed input: {path.name}')
    return raw


def file_for(inputs, ref, name):
    hits = {path.resolve() for path in inputs.rglob(name) if ref.split('/')[1] in path.parts}
    path, = hits
    return path


def source_files(inputs, spec):
    path = file_for(inputs, spec['ref'], spec['seal_file'])
    manifest = json.loads(checked(path, spec['seal_sha256']))
    if manifest['status'] != 'sealed':
        raise ValueError('Expected immutable blind predictions')
    return manifest, {name: checked(path.with_name(name), pin) for name, pin in spec['files'].items()}


def original_slates(raw):
    table = csv.DictReader(StringIO(raw.decode()))
    rows = list(table)
    result = {row['molecule_id']: row['smiles'].split(';') for row in rows}
    if (table.fieldnames != ['molecule_id', 'smiles'] or len(result) != len(rows) or '' in result
            or any(not values or len(values) > 25 or not all(values) for values in result.values())):
        raise ValueError('Unexpected original competition candidate slate')
    return result


def payload(inputs, spec, panel):
    archive, files = source_files(inputs, spec)
    if panel == 'mb110':
        if (archive['queries'] != 110 or archive['queries_sha256'] != spec['query_sha256']
                or archive['hashes']['koushik_stock.csv'] != spec['files']['koushik_stock.csv']):
            raise ValueError('MassBank stock and blind spectrum manifest no longer align')
        stock = original_slates(files['koushik_stock.csv'])
        library = json.loads(files['final_top5_c41_provenance.json'])['library']
        apex = json.loads(files['apex_extlib_audit.json'])
        if (apex['status'] != 'excluded by source' or sorted(apex['sources']) != ['gnps', 'massbank']
                or apex['molecules'] != len(stock) or library.keys() != stock.keys()):
            raise ValueError('Original MassBank reference exclusion and protection differ')
        protect = {mid: not isinstance(value, (float, int)) or not isfinite(value) or value >= .825
                   for mid, value in library.items()}
        query = zlib.decompress(base64.b85decode(MB_QUERY))
        changes = None
    else:
        if (archive['cases'] != 177 or archive['no_labels'] is not True or archive['competition_submission']
                or archive['blind_manifest_sha256'] != spec['query_seal_sha256']
                or any(archive['hashes'].get(f) != h for f, h in spec['files'].items())):
            raise ValueError('Expected the CASMI measured metadata prediction seal')
        stock = original_slates(files['casmi2022_v4.csv'])
        view = json.loads(files['casmi2022_v4_predictions.json'])
        if view.keys() != stock.keys() or any(row['v4'] != stock[mid] or type(row['guarded']) is not bool for mid, row in view.items()):
            raise ValueError('CASMI frozen protection or terminal output differs')
        protect = {mid: not row['guarded'] for mid, row in view.items()}
        audit = json.loads(files['casmi2022_native_ce_join.json'])
        if (audit['status'] != 'sealed' or audit['labels_read'] is not False or audit['original_query_sha256'] != spec['query_sha256']
                or audit['query_sha256'] != archive['query_sha256'] or audit['instrument_verified'] != 172
                or audit['recorded_ev'] != 172 or audit['changes'].keys() != stock.keys()):
            raise ValueError('CASMI acquisition overlay no longer describes the original measured peaks')
        changes = audit['changes']
        manifest, query_files = source_files(inputs, dict(ref=spec['query_ref'], seal_file=spec['query_seal'],
                                                          seal_sha256=spec['query_seal_sha256'],
                                                          files={'test.parquet': spec['query_sha256']}))
        if manifest['labels_exported'] or manifest['cases'] != len(stock):
            raise ValueError('CASMI blind input includes an unexpected role or roster')
        query = query_files['test.parquet']
    if sha256(query).hexdigest() != spec['query_sha256']:
        raise ValueError('Peak table is not the original anonymous acquisition')
    scans = pq.read_table(BytesIO(query), columns=list(FIELDS)).to_pylist()
    if len(scans) != spec['scans'] or {r['molecule_id'] for r in scans} != stock.keys() or len({r['spectrum_id'] for r in scans}) != len(scans):
        raise ValueError('Changed anonymous spectra and candidate roster')
    if changes is not None:
        for row in scans:
            measured = changes[row['molecule_id']]
            if measured['instrument']:
                row['instrument_type'] = 'Q Exactive HF'
            if measured['ev'] is not None:
                row.update(collision_energy_ev=measured['ev'], collision_energy_orig=measured['ev'],
                           collision_energy_orig_units='eV')
    return stock, protect, scans


def acquisition(row):
    instrument = (row['instrument_type'] or '').strip().casefold()
    adduct = row['adduct']
    ev, raw = row['collision_energy_ev'], row['collision_energy_orig']
    unit = (row['collision_energy_orig_units'] or '').strip().casefold()
    flags = (('', ev), (unit, raw))
    for name, value in flags:
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        try:
            numbers = tuple(float(v) for v in values)
        except (ValueError, TypeError):
            continue
        if numbers and all(isfinite(v) for v in numbers):
            return instrument, adduct, name or 'ev', numbers
    return instrument, adduct, '', ()


def case_inventory(pins, inputs, out):
    identify = identity_function()
    panels, counts = {}, {}
    for name, spec in pins.items():
        stock, protections, scans = payload(inputs, spec, name)
        if len(stock) != spec['cases']:
            raise ValueError('Unexpected original candidate count')
        grouped = defaultdict(list)
        for row in scans:
            mass = row['precursor_mz']
            mz, intensity = row['ms2_mzs'], row['ms2_normalized_intensities']
            if (not isfinite(mass) or mass <= 0 or len(mz) != len(intensity)
                    or any(not isfinite(m) or m <= 0 or not isfinite(v) or v < 0 for m, v in zip(mz, intensity, strict=True))):
                raise ValueError('Malformed original peak table')
            peaks = [mz, intensity]
            grouped[row['molecule_id']].append(dict(id=row['spectrum_id'], mass=mass, signature=acquisition(row),
                                                    peaks=peaks, peak_sha256=sha256(json.dumps(peaks).encode()).hexdigest()))
        for rows in grouped.values():
            rows.sort(key=lambda r: (r['signature'], r['mass'], r['id']))
        summary = Counter(scans=len(scans), cases=len(stock))
        cases = {}
        for mid, roster in stock.items():
            keys = list(map(identify, roster))
            if None in keys or len(set(keys)) != len(keys):
                raise ValueError('Original slate does not retain unique official identities')
            formulas = [molecular_formula(literal) for literal in roster[:5]]
            cohort = [i for i, formula in enumerate(formulas) if formula == formulas[0]]
            if not formulas[0]:
                raise ValueError('Original leader has no exact molecular formula')
            profile = [r['signature'] for r in grouped[mid]]
            best = None
            if all(p[0] and p[0] not in ('unknown', 'unspecified', 'other') and p[1] and p[-1] for p in profile):
                for other, group in grouped.items():
                    if other == mid or [r['signature'] for r in group] != profile:
                        continue
                    paired = list(zip(grouped[mid], group, strict=True))
                    if any(a['peak_sha256'] == b['peak_sha256'] for a, b in paired):
                        continue
                    gaps = [abs(a['mass'] - b['mass']) * 1e6 / a['mass'] for a, b in paired]
                    witness = (max(gaps), sum(gaps) / len(gaps), other)
                    if witness[0] <= 1000. and (best is None or witness < best):
                        best = witness
            donor = None if best is None else dict(id=best[-1], maximum_ppm=best[0], mean_ppm=best[1], strict=best[0] <= 10.)
            cases[mid] = dict(stock=roster, scans=grouped[mid], same_formula_top_five=cohort,
                              protected=protections[mid], donor=donor)
            summary['protected'] += protections[mid]
            summary['same_formula_challenge'] += len(cohort) > 1
            summary['weak_same_formula_challenge'] += not protections[mid] and len(cohort) > 1
            summary['wrong_within_10ppm'] += bool(donor and donor['strict'])
            summary['wrong_between_10_and_1000ppm'] += bool(donor and not donor['strict'])
        counts[name] = dict(summary)
        panels[name] = cases
    raw = (json.dumps(panels, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / SPECTRA).write_bytes(raw)
    seal = dict(status='sealed', no_labels=True, competition_submission=False, policy=POLICY, inputs=pins,
                counts=counts, new_model_requests=0, output={'file': SPECTRA, 'sha256': sha256(raw).hexdigest(), 'bytes': len(raw)})
    (out / SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(json.dumps(counts), flush=True)


def build(out, mb_queries):
    import base64
    import zlib

    mb = json.loads((REFS / '075-0511-mb110-native-top5-2026-11-28.json').read_bytes())
    casmi = json.loads((REFS / '075-casmi2022-v4-native-ce-2026-11-29.json').read_bytes())
    witness = json.loads((REFS / '075-c45-terminal-witness-2026-11-29.json').read_bytes())
    if (mb['gpu_status'], mb['cpu_status'], casmi['status'], witness['status']) != ('COMPLETE', 'COMPLETE', 'VERIFIED', 'VERIFIED'):
        raise ValueError('Expected original verified real-spectrum control outputs')
    m = witness['prediction']['inputs']['mb110']
    c = casmi['prediction']
    mb_pin = mb['manifest']['output_sha256']['test.parquet']
    raw = checked(mb_queries, mb_pin)
    pins = dict(
        mb110=dict(ref=mb['gpu_notebook'], seal_file='mb110_koushik_seal.json', seal_sha256=m['seal_sha256'],
                   files={'koushik_stock.csv': mb['gpu_receipt']['hashes']['koushik_stock.csv'],
                          'apex_extlib_audit.json': m['apex_sha256'],
                          'final_top5_c41_provenance.json': m['files']['final_top5_c41_provenance.json']},
                   query_sha256=mb_pin, cases=110, scans=170),
        casmi42=dict(ref=casmi['ref'], seal_file='casmi2022_v4_prediction_seal.json',
                     seal_sha256=casmi['prediction_seal_sha256'],
                     files={name: c['hashes'][name] for name in ('casmi2022_native_ce_join.json',
                                                                 'casmi2022_v4_predictions.json', 'casmi2022_v4.csv')},
                     query_ref='jiyujia/enveda-075-casmi2022-holdout-blind/1',
                     query_seal='casmi2022_holdout_blind_manifest.json', query_seal_sha256=c['blind_manifest_sha256'],
                     query_sha256='f4dd0615164b26c8b710e930bf06a50d27f623d2866727c265e178dbc73de804',
                     cases=177, scans=177),
    )
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('FIELDS', 'SPECTRA', 'SEAL', 'POLICY')}
    constants['MB_QUERY'] = base64.b85encode(zlib.compress(raw)).decode('ascii')
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    formula = functions(HERE / 'c45_terminal_witness.py', ('molecular_formula',))
    runtime = '\n\n'.join((
        "import base64,csv,json,subprocess,sys,zlib\nimport pyarrow.parquet as pq\nfrom collections import Counter,defaultdict\n"
        "from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO,StringIO\nfrom math import isfinite\n"
        "from pathlib import Path\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()), identity, formula,
        *(getsource(f) for f in (checked, file_for, source_files, original_slates, payload, acquisition, case_inventory)),
        f'case_inventory({pins!r}, inputs, out)\n',
    ))
    compile(runtime, SLUG, 'exec')
    mounts = [p['ref'] for p in pins.values()] + [pins['casmi42']['query_ref']]
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw_meta = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw_meta)
    return dict(ref=REF, policy=POLICY, inputs=pins, no_labels=True, mounts=mounts, outputs=[SEAL, SPECTRA],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw_meta).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mb-queries', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
