"""Screen MoNA author-standard spectra for new exact matches on four frozen blind panels."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import gnps2_recent_reference_transfer as base
import mona_natural_reference_intake as asset


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-mona-natural-ref'
ASSET_REF = f'{asset.OWNER}/{asset.SLUG}/{asset.VERSION}'
BLIND_SEAL = 'mona_natural_reference_blind.json'
EVIDENCE = 'mona_natural_reference_opaque.json'
RESULT = 'mona_natural_reference_score.json'
POLICY = ('Use exact pinned BMDMS-NP, VF-NPL QTOF and PFP natural-product MoNA JSON collections, '
          'requiring named upstream contributor source and repository-allowed license. Refuse NIST '
          'or CASMI, computed spectra, low-resolution instrument, wrong MS level and ambiguous ion. '
          'The strict standard tier additionally requires a recorded adduct and an explicit measured '
          'precursor to four decimals. A broad exploratory tier allows an ion uniquely inferred from '
          'the recorded precursor and declared polarity. Same ion, 10 ppm + 2 mDa, noncopy, six-fragment '
          '0.80 cosine and measured/shifted/paired-wrong controls are identical to the recent-GNPS2 assay.')
LICENSES = {'cc0', 'cc0-1.0', 'cc0 1.0', 'cc by 4.0', 'cc-by-4.0', 'cc by-nc 4.0', 'cc-by-nc-4.0',
            'https://creativecommons.org/publicdomain/zero/1.0',
            'https://creativecommons.org/licenses/by/4.0', 'https://creativecommons.org/licenses/by-nc/4.0'}
FIELDS = ('experimental precursor m/z', 'observed precursor m/z', 'measured precursor m/z',
          'precursor m/z', 'precursor mz', 'precursor_mz', 'pepmass')


def rows_from_json(stream):
    """Stream a single public export array without holding the expanded archive in memory."""
    decoder = json.JSONDecoder()
    buffer, offset = '', 0

    def fill():
        nonlocal buffer, offset
        piece = stream.read(262144)
        buffer = buffer[offset:] + piece
        offset = 0
        return bool(piece)

    def token():
        nonlocal offset
        while True:
            while offset < len(buffer) and buffer[offset].isspace():
                offset += 1
            if offset < len(buffer):
                return buffer[offset]
            if not fill():
                raise ValueError('Truncated MoNA JSON array')

    if token() != '[':
        raise ValueError('MoNA data are not a JSON array')
    offset += 1
    while token() != ']':
        while True:
            try:
                row, offset = decoder.raw_decode(buffer, offset)
                break
            except json.JSONDecodeError:
                if len(buffer) - offset > 8_000_000 or not fill():
                    raise ValueError('Truncated or oversized MoNA spectrum record') from None
        if not isinstance(row, dict):
            raise ValueError('MoNA array contains a non-spectral record')
        yield row
        separator = token()
        if separator == ']':
            break
        if separator != ',':
            raise ValueError('Unexpected MoNA record boundary')
        offset += 1


def metadata(items):
    grouped = defaultdict(set)
    for item in items or ():
        if item.get('name') and isinstance(item.get('value'), (str, float, int)):
            value = str(item['value']).strip()
            if value.lower() not in ('', 'na', 'n/a', 'unknown', 'none', 'null'):
                grouped[item['name'].strip().casefold()].add(value)
    return {k: next(iter(v)) for k, v in grouped.items() if len(v) == 1}


def parse_mona_spectrum(row, group, windows, counts):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    meta = metadata(row.get('metaData'))
    tags = {tag['text'] for tag in row.get('tags') or () if isinstance(tag.get('text'), str)}
    donor_library = (row.get('library') or {}).get('library', '')
    if group not in tags or not donor_library:
        counts['collection_or_library_unspecified'] += 1
        return None
    provenance = ' '.join(str(meta.get(key, '')) for key in (
        'origin', 'filename', 'instrument', 'data collector', 'sample', 'ion source', 'senior author', 'usi'))
    if re.search(r'\bnist\b|casmi|simulated|predicted|in.silico', provenance + ' ' + ' '.join(tags), re.I):
        counts['disallowed_or_not_measured'] += 1
        return None
    licences = {str(value).strip().casefold().rstrip('/') for key, value in meta.items() if 'licen' in key}
    if licences - LICENSES:
        counts['other_license'] += 1
        return None
    instrument = ' '.join(meta.get(key, '') for key in ('instrument', 'instrument type', 'instrument model'))
    if not re.search(r'orbitrap|q.?exactive|q.?tof|tof|IQ.?X|exploris', instrument, re.I):
        counts['instrument_not_high_resolution'] += 1
        return None
    level = next((meta[key] for key in ('ms level', 'mslevel', 'spectrum type') if key in meta), '')
    if re.sub(r'[\s/^-]+', '', level).upper() not in ('2', 'MS2', 'MSMS'):
        counts['not_explicit_ms2'] += 1
        return None
    mass_field = next((key for key in FIELDS if key in meta), None)
    if mass_field is None:
        counts['no_recognized_precursor'] += 1
        return None
    raw_mass = meta[mass_field].split()[0]
    try:
        mass = float(raw_mass)
    except ValueError:
        counts['bad_precursor'] += 1
        return None
    if not isfinite(mass) or mass <= 40:
        return None
    index = bisect_left(windows, mass)
    if not any(mass_match(mass, val) for val in windows[max(0, index - 1):index + 1]):
        counts['outside_query_mass_windows'] += 1
        return None
    counts['near_mass'] += 1
    compounds = row.get('compound') or ()
    if len(compounds) != 1:
        counts['ambiguous_compound_roster'] += 1
        return None
    compound, = compounds
    chemical = metadata(compound.get('metaData'))
    smile, key = chemical.get('smiles'), compound.get('inchiKey') or chemical.get('inchikey')
    if not isinstance(smile, str) or not isinstance(key, str) or not re.fullmatch(r'[A-Z]{14}-[A-Z]{10}-[A-Z]', key):
        counts['no_structure_or_inchikey'] += 1
        return None
    molecule = Chem.MolFromSmiles(smile)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        counts['invalid_single_component'] += 1
        return None
    mode = meta.get('ionization mode', meta.get('ion mode', '')).lower()
    charge = meta.get('charge state', meta.get('charge', ''))
    polarity = {'positive': '+', 'pos': '+', '+': '+', 'negative': '-', 'neg': '-', '-': '-'}.get(mode)
    if not polarity or charge not in ('', '1', '+1', '-1', '1+', '1-'):
        counts['invalid_or_ambiguous_charge'] += 1
        return None
    literal = next((meta[key] for key in ('precursor type', 'precursortype', 'adduct', 'adduct type') if key in meta), None)
    observed = mona_adduct(literal) or adduct(literal)
    neutral = CalcExactMolWt(molecule)
    compatible = [alias for alias, offset in ADD.items() if alias.endswith(polarity) and mass_match(mass, neutral+offset)]
    if literal is not None:
        if observed not in compatible:
            counts['explicit_adduct_contradiction'] += 1
            return None
    elif len(compatible) == 1:
        observed, = compatible
    else:
        counts['no_unique_compatible_adduct'] += 1
        return None
    spectrum = row.get('spectrum', '')
    if not isinstance(spectrum, str):
        counts['nonliteral_peak_array'] += 1
        return None
    peaks = []
    try:
        for item in spectrum.split():
            m, intensity = map(float, item.split(':'))
            if isfinite(m) and isfinite(intensity) and m > 0 and intensity > 0:
                peaks.append((m, intensity))
    except ValueError:
        counts['nonliteral_peak_array'] += 1
        return None
    accession = row.get('id')
    if len(peaks) < 6 or not isinstance(accession, str) or not accession:
        counts['no_bound_or_fragment_rich_spectrum'] += 1
        return None
    strict = literal is not None and mass_field != 'pepmass' and bool(re.fullmatch(r'\d+\.\d{4,}', raw_mass))
    counts['strict_observed_ion' if strict else 'broader_rounded_or_inferred'] += 1
    return dict(accession=f'{group}/{accession}', library=group, tier='direct_standard', raw_key=key,
                smiles=smile, adduct=observed, precursor=mass, peaks=peaks,
                mass_evidence='explicit_experimental' if strict else 'library_reported_or_inferred')


def releases_from_assets(seal_file, seal, config):
    windows = sorted({scan[1] for rows in input_views(config)[0].values() for scan in rows})
    qualified, source_stats = {}, {}
    for source, spec in seal['sources'].items():
        path = seal_file.with_name(spec['archive'])
        if digest(path) != spec['sha256'] or path.stat().st_size != spec['bytes']:
            raise ValueError('MoNA collection bytes changed')
        stats, seen, banned = Counter(), set(), set()
        with ZipFile(path) as archive, archive.open(spec['json_member']) as raw:
            if archive.getinfo(spec['json_member']).CRC != spec['zip_crc']:
                raise ValueError('MoNA ZIP member differs from the public export')
            for row in rows_from_json(TextIOWrapper(raw, encoding='utf-8')):
                stats['read'] += 1
                item = parse_mona_spectrum(row, source, windows, stats)
                if item is None:
                    continue
                sid = item['accession']
                if sid in banned:
                    continue
                if sid in seen:
                    stats['conflicting_id'] += 1
                    qualified.pop(sid, None)
                    banned.add(sid)
                else:
                    qualified[sid] = item
                    seen.add(sid)
        if stats['read'] != spec['expected_records']:
            raise ValueError(f'Incorrect published spectral roster for {source}')
        source_stats[source] = dict(stats)
    return list(qualified.values()), source_stats


def research_blind_source():
    # Reuse the exact assay from candidate construction onward, replacing only the public source feed.
    old = getsource(base.blind)
    start = old.index("    if (sealed['status']")
    end = old.index('    groups, acquisitions = input_views(config)', start)
    acquire = ("    if sealed['status'] != 'sealed' or sealed['license']['default'] != 'CC-BY-4.0' "
               "or sealed['competition_data'] or set(sealed['sources']) != set(SOURCE):\n"
               "        raise ValueError('MoNA source intake seal is invalid')\n"
               "    releases, source_roster = releases_from_assets(path, sealed, config)\n")
    return (old[:start] + acquire + old[end:]).replace('qualified_references=len(qualified),',
                                                       'input_source_census=source_roster, qualified_references=len(qualified),', 1)


def load_receipt(role, status, pin):
    path = REFS / f'075-mona-natural-ref-{role}-2026-12-01.json'
    record = json.loads(path.read_bytes())
    if record['status'] != status or record['aggregate_sha256'] != pin:
        raise ValueError(f'Expected exact verified MoNA {role} receipt')
    return record


def package(out, role, pin, version=1):
    fusion = FRONTIER / 'source_rank_fusion'
    functions = run_path(str(fusion / 'real_trace_build.py'))['functions']
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    archived = base.archived_components()
    environment = dict(json=json, REFS=REFS)
    exec(archived['configs'], environment)
    config = environment['configs']()
    constants = {name: globals()[name] for name in ('ASSET_REF', 'POLICY', 'BLIND_SEAL', 'RESULT', 'EVIDENCE', 'LICENSES', 'FIELDS')}
    constants.update(ARMS=base.ARMS, TIERS=base.TIERS, ADD=base.ADD)
    helpers = [functions(fusion / 'sim_pair_real_blind.py', ('checked', 'original_slates')),
               functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               getsource(asset.emit), archived['opaque'], archived['file_for']]
    datasets, competitions = [common['WHEEL'] + '/1'], []
    if role == 'blind':
        assert load_receipt('asset', 'VERIFIED_ASSET', pin)['ref'] == ASSET_REF
        audit = ast.parse((HERE / 'zenotof_apex.py').read_text())
        pins, = (ast.literal_eval(node.value) for node in audit.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'PINS' for t in node.targets))
        ref = base.reference
        constants.update(SOURCE=asset.SOURCE, ASSET_SEAL=asset.ASSET_SEAL, APEX=ref.APEX, APEX_PINS=pins,
                         ION_ALIASES=base.asset.ION_ALIASES,
                         COMP=ref.COMP, TRAIN_PIN=ref.TRAIN_PIN, MATCH_PEAKS=ref.MATCH_PEAKS)
        config = {name: {k: v for k, v in spec.items() if k in ('query', 'providers')} for name, spec in config.items()}
        helpers.extend([functions(FRONTIER / 'e180_holdout/curate.py', ('normalize', 'near_peaks', 'near_duplicate')),
                        functions(FRONTIER / 'library_support/run.py', ('dot',)),
                        *(getsource(fn) for fn in (ref.digest, ref.spectrum, ref.mass_match, ref.previous_refs,
                                                    rows_from_json, metadata, parse_mona_spectrum, releases_from_assets)),
                        getsource(base.asset.adduct).replace('def adduct(', 'def mona_adduct(', 1),
                        *(archived[name] for name in ('adduct', 'spectrum_view', 'input_views', 'donor_views', 'limit')),
                        research_blind_source()])
        mounts = [ASSET_REF, *(item['query'][0] for item in config.values())]
        datasets.extend(ref.APEX)
        competitions = [ref.COMP]
        output = BLIND_SEAL
    else:
        blind = load_receipt('blind', 'VERIFIED_BLIND', pin)
        constants['BLIND_REF'] = blind['ref']
        config = {name: {k: v for k, v in spec.items() if k != 'providers'} for name, spec in config.items()}
        mounts = [blind['ref'], *(row[k][0] for row in config.values() for k in ('stock', 'label'))]
        helpers.extend(archived[name] for name in ('grade_truth', 'scaffold_of', 'stock_ranks', 'summarize', 'grade'))
        output = RESULT
    prelude = ('from bisect import bisect_left\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom io import BytesIO, StringIO, TextIOWrapper\n'
               'from math import isfinite\nfrom pathlib import Path\nfrom zipfile import ZipFile\n'
               'import csv, json, re, subprocess, sys\nimport numpy as np\nimport pyarrow.parquet as pq\n'
               'inputs=Path("/kaggle/input")')
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                            '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                            *helpers, f'{role}(Path("/kaggle/working"), {config!r}, {pin!r})', '')).encode()
    slug = f'{SLUG}-{role}'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{asset.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                kernel_sources=mounts, dataset_sources=datasets, competition_sources=competitions)
    output_bytes = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_bytes(runtime)
    (out / 'kernel-metadata.json').write_bytes(output_bytes)
    return dict(ref=f'{asset.OWNER}/{slug}/{version}', runtime_sha256=sha256(runtime).hexdigest(),
                metadata_sha256=sha256(output_bytes).hexdigest(), observer_output=output, private=True,
                internet=False, device='CPU', kernel_sources=mounts, dataset_sources=datasets,
                competition_sources=competitions, truth_mounted=role == 'grade', competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--version', type=int, default=1)
    print(json.dumps(package(**vars(parser.parse_args())), allow_nan=False))
