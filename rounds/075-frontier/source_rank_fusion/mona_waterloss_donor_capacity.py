"""Measure fold-isolated water-loss training supply in three exact public MoNA collections."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import native_multiview_wide as wide


OWNER = 'jiyujia'
SLUG = 'enveda-075-mona-waterloss-donors'
OUTPUT = 'mona_waterloss_donor_capacity.json'
ASSET_NAME = 'mona_natural_reference_seal.json'
LOSSES = {'[M-H2O+H]+': '[M+H]+', '[M-2H2O+H]+': '[M+H]+', '[M-H2O-H]-': '[M-H]-'}
PROTON = 1.007276466621
WATER = 18.010564684
SHIFTS = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M-H2O+H]+': PROTON - WATER,
          '[M-2H2O+H]+': PROTON - 2 * WATER, '[M-H2O-H]-': -PROTON - WATER}
MASS_FIELDS = ('observed precursor m/z', 'experimental precursor m/z', 'measured precursor m/z',
               'precursor m/z', 'precursor mz', 'precursor_mz', 'pepmass')
ENERGY_FIELDS = ('collision energy', 'collision energy ev', 'collision energy (ev)', 'collision_energy',
                 'collision energy value', 'collision energy value (ev)', 'collision energy in ev')
LICENSES = {'cc0', 'cc0-1.0', 'cc0 1.0', 'cc by 4.0', 'cc-by-4.0', 'cc by-nc 4.0', 'cc-by-nc-4.0',
            'https://creativecommons.org/publicdomain/zero/1.0', 'https://creativecommons.org/licenses/by/4.0',
            'https://creativecommons.org/licenses/by-nc/4.0'}


def field_set(items, match):
    return {str(item['value']).strip().casefold().rstrip('/') for item in items
            if match(str(item.get('name', '')).strip().casefold()) and item.get('value') is not None}


def reported_ion(literal):
    value = re.sub(r'\s|[\[\](){}]', '', str(literal).upper().replace('−', '-'))
    if value in {'M+H', 'M-H2O+H', 'M+H-H2O', 'M-2H2O+H', 'M+H-2H2O', 'M-H4O2+H'}:
        value += '+'
    if value in {'M-H', 'M-H2O-H', 'M-H-H2O'}:
        value += '-'
    return {'M+H+': '[M+H]+', 'M-H-': '[M-H]-', 'M+H-H2O+': '[M-H2O+H]+', 'M-H2O+H+': '[M-H2O+H]+',
            'M+H-2H2O+': '[M-2H2O+H]+', 'M-2H2O+H+': '[M-2H2O+H]+', 'M-H4O2+H+': '[M-2H2O+H]+',
            'M-H-H2O-': '[M-H2O-H]-', 'M-H2O-H-': '[M-H2O-H]-'}.get(value)


def collision_energy(items):
    readings = field_set(items, lambda name: name in ENERGY_FIELDS)
    units = field_set(items, lambda name: name in ('collision energy unit', 'collision energy units', 'ce unit'))
    marked = field_set(items, lambda name: 'energy' in name and re.search(r'\bev\b', name))
    normalized = field_set(items, lambda name: 'normalized' in name and 'energy' in name)
    if not readings and not marked:
        return ('normalized_only' if normalized else 'missing'), None
    if normalized:
        return 'reported_eV_alongside_NCE_unresolved', None
    if units - {'ev', 'electronvolt', 'electronvolts', 'electron volt', 'electron volts'}:
        return 'not_eV', None
    scalar = set()
    for raw in readings | marked:
        hit = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(ev)?', raw)
        if not hit:
            return ('not_eV' if '%' in raw or 'nce' in raw else 'range_stepped_or_opaque'), None
        if not (hit[2] or units or raw in marked):
            return 'unit_unspecified', None
        scalar.add(float(hit[1]))
    if len(scalar) == 1 and 0 < min(scalar) <= 150:
        return 'scalar_eV', round(next(iter(scalar)), 3)
    return 'range_stepped_or_opaque', None


def verified_structure(row, identify, standardize):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    compounds = row.get('compound') or ()
    if len(compounds) != 1:
        return None
    compound, = compounds
    fields = metadata(compound.get('metaData'))
    label = compound.get('inchiKey') or fields.get('inchikey')
    smiles = fields.get('smiles')
    if not smiles or not label or not re.fullmatch(r'[A-Z]{14}-[A-Z]{10}-[A-Z]', label):
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1 or Chem.GetFormalCharge(molecule):
        return None
    key = identify(smiles)
    if key is None:
        return None
    Chem.RemoveStereochemistry(molecule)
    raw = Chem.MolToInchiKey(molecule)[:14]
    if label[:14] not in {raw, key[0]}:
        return None
    cores = generic_cores(molecule) | generic_cores(standardize.Canonicalize(molecule))
    return key[0], raw, CalcExactMolWt(molecule), frozenset(cores)


def source_instrument(row, source, fields):
    instrument = ' '.join(fields.get(key, '') for key in ('instrument', 'instrument type', 'instrument model')).strip()
    if source != 'HCD_natural_product_library':
        return instrument, False
    submitter = row.get('submitter') or {}
    library = (row.get('library') or {}).get('library')
    if (library == source and submitter.get('firstName') == 'Fanzhou' and submitter.get('lastName') == 'Kong'
            and fields.get('origin', '').casefold() == 'hcd_lib.msp'):
        return 'Thermo Orbitrap IQ-X, author-fixed HCD 30 NCE', True
    return '', False


def peak_signature(spectrum):
    if not isinstance(spectrum, str):
        return None
    peaks = {}
    try:
        for item in spectrum.split():
            mz, intensity = map(float, item.split(':'))
            if isfinite(mz) and isfinite(intensity) and mz > 0 and intensity > 0:
                mass_bin = round(mz, 5)
                peaks[mass_bin] = max(intensity, peaks.get(mass_bin, 0))
    except ValueError:
        return None
    if len(peaks) < 8:
        return None
    base = max(peaks.values())
    normalized = tuple(sorted((mass, round(abundance / base, 5)) for mass, abundance in peaks.items()))
    return sha256(repr(normalized).encode()).hexdigest()


def qualify(row, source, gates, structure, keys, cores, validation_keys, validation_cores):
    items = row.get('metaData') or ()
    fields = metadata(items)
    literal = field_set(items, lambda name: name in ('precursor type', 'precursortype', 'adduct', 'adduct type'))
    tagged = {reported_ion(value) for value in literal}
    if not literal:
        gates['adduct_missing'] += 1
        return None
    if len(tagged) != 1 or None in tagged:
        gates['other_or_conflicting_adduct'] += 1
        return None
    ion, = tagged
    gates[f'{ion}/literal'] += 1
    fail = ion + '/'
    tags = {tag['text'] for tag in row.get('tags') or () if isinstance(tag.get('text'), str)}
    library = (row.get('library') or {}).get('library', '')
    accession = row.get('id')
    if source not in tags or not isinstance(library, str) or not library.strip() or not isinstance(accession, str):
        gates[fail + 'source_or_accession_missing'] += 1
        return None
    provenance = ' '.join([library, accession, *tags, *(fields.get(key, '') for key in (
        'origin', 'filename', 'instrument', 'data collector', 'sample', 'ion source', 'senior author', 'usi',
        'annotation method', 'source', 'spectrum source', 'splash', 'contributor'))])
    if re.search(r'nist(?:\d|\b)|casmi|simulat|predict|in.silico|propagat|\biimn\b', provenance, re.I):
        gates[fail + 'disallowed_source_or_propagated'] += 1
        return None
    if field_set(items, lambda key: 'licen' in key) - LICENSES:
        gates[fail + 'disallowed_license'] += 1
        return None
    instrument, fixed_nce = source_instrument(row, source, fields)
    if not re.search(r'orbitrap|q.?exactive|q.?tof|tof|IQ.?X|exploris', instrument, re.I):
        gates[fail + 'non_high_resolution'] += 1
        return None
    level = next((fields[name] for name in ('ms level', 'mslevel', 'spectrum type') if name in fields), '')
    if re.sub(r'[\s/^-]+', '', level).upper() not in ('2', 'MS2', 'MSMS'):
        gates[fail + 'not_explicit_ms2'] += 1
        return None
    mode = fields.get('ionization mode', fields.get('ion mode', '')).casefold()
    sign = {'positive': '+', 'pos': '+', '+': '+', 'negative': '-', 'neg': '-', '-': '-'}.get(mode)
    charge = fields.get('charge state', fields.get('charge', '')).lower()
    if sign != ion[-1] or charge not in ('', '1', sign + '1', '1' + sign):
        gates[fail + 'polarity_or_charge_mismatch'] += 1
        return None
    mass_field = next((name for name in MASS_FIELDS if name in fields), None)
    mass = re.fullmatch(r'(\d+\.\d{4,})(?:\s*(?:m/z|Da))?', fields.get(mass_field, ''), re.I)
    if not mass:
        gates[fail + 'precursor_missing_or_rounded'] += 1
        return None
    parts = row.get('compound') or ()
    chem = metadata(parts[0].get('metaData')) if len(parts) == 1 else {}
    values = structure(chem.get('smiles'), parts[0].get('inchiKey') or chem.get('inchikey')) if chem else None
    if values is None:
        gates[fail + 'unbound_structure'] += 1
        return None
    identity, raw, neutral, scaffolds = values
    expected = neutral + SHIFTS[ion]
    if abs(float(mass[1]) - expected) > expected * 1e-5:
        gates[fail + 'precursor_outside_native_10ppm'] += 1
        return None
    signature = peak_signature(row.get('spectrum'))
    if signature is None:
        gates[fail + 'fewer_than_eight_peaks'] += 1
        return None
    bins = {sha256(s.encode()).hexdigest() for s in scaffolds}
    if {identity, raw} & keys or bins & cores:
        gates[fail + 'external_holdout_blocked'] += 1
        return None
    strict_fold = not ({identity, raw} & validation_keys or scaffolds & validation_cores)
    energy_status, energy = collision_energy(items)
    if fixed_nce and energy_status == 'missing':
        energy_status = 'author_protocol_fixed_30_NCE'
    gates[fail + 'energy/' + energy_status] += 1
    normalized_instrument = re.sub(r'\s+', ' ', instrument.strip().casefold())
    return accession, identity, raw, ion, normalized_instrument, library, signature, energy, strict_fold


def measure_counts(spectra, known_keys):
    channels = defaultdict(dict)
    species = defaultdict(set)
    novelty = defaultdict(set)
    rows = Counter()
    for _, identity, raw, ion, instrument, library, signature, energy, strict_fold in spectra:
        rows[ion] += 1
        species[ion].add(identity)
        if not {identity, raw} & known_keys:
            novelty[ion].add(identity)
        channel = channels[(identity, ion, instrument, library)]
        channel.setdefault(signature, set()).add(energy)
    paired = defaultdict(set)
    unspecific = defaultdict(set)
    eV_available = defaultdict(set)
    parent_same_eV = defaultdict(set)
    parent_any = defaultdict(set)
    for (identity, ion, instrument, library), scans in channels.items():
        scalar = [(sig, energy) for sig, values in scans.items() if len(values) == 1
                  for energy in values if energy is not None]
        if len(scans) > 1:
            unspecific[ion].add(identity)
        if scalar:
            eV_available[ion].add(identity)
            low, high = min(scalar, key=lambda pair: pair[1]), max(scalar, key=lambda pair: pair[1])
            if low[0] != high[0] and high[1] - low[1] >= 5:
                paired[ion].add(identity)
        if ion not in LOSSES:
            continue
        parent = channels.get((identity, LOSSES[ion], instrument, library), {})
        if parent and len(scans.keys() | parent.keys()) > 1:
            parent_any[ion].add(identity)
        parent_energy = defaultdict(set)
        for signature, energies in parent.items():
            if len(energies) == 1 and None not in energies:
                parent_energy[next(iter(energies))].add(signature)
        if any(parent_energy.get(energy, set()) - {signature} for signature, energy in scalar):
            parent_same_eV[ion].add(identity)
    return {ion: dict(independent_spectra=rows.get(ion, 0), unique_identities=len(species[ion]),
                      identities_absent_from_CR1_inventory=len(novelty[ion]),
                      single_view_only_identities=len(species[ion] - unspecific[ion]),
                      identities_with_distinct_same_ion_scans=len(unspecific[ion]),
                      identities_with_explicit_scalar_eV=len(eV_available[ion]),
                      same_ion_pairs_at_least_5_eV=len(paired[ion]),
                      parent_loss_pairs_any_energy=len(parent_any[ion]),
                      parent_loss_pairs_same_eV=len(parent_same_eV[ion])) for ion in SHIFTS}


def collect(inputs, out, profiles):
    from pyarrow.parquet import ParquetFile
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    tautomer = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=32768)
    def structure(smiles, key):
        dummy = {'compound': [{'inchiKey': key, 'metaData': [{'name': 'smiles', 'value': smiles}]}]}
        return verified_structure(dummy, identify, tautomer)

    keys, cores, isolation = exclusions(inputs, profiles, identify)
    inventory_path = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inventory = json.loads(inventory_path.read_bytes())
    spec = checked(inventory_path.with_name(INVENTORY_FILE), inventory['files'][INVENTORY_FILE])
    known, validation_keys, validation_cores = set(), set(), set()
    for batch in ParquetFile(spec).iter_batches(columns=['split', 'official_identity', 'raw_connectivities', 'generic_scaffolds']):
        for row in batch.to_pylist():
            group = {row['official_identity'], *row['raw_connectivities']}
            known.update(group)
            if row['split'] == 'validation':
                validation_keys.update(group)
                validation_cores.update(row['generic_scaffolds'])

    seal_file = checked(mounted(inputs, ASSET_REF, ASSET_NAME), ASSET_HASH)
    seal = json.loads(seal_file.read_bytes())
    if seal['status'] != 'sealed' or seal['license']['default'] != 'CC-BY-4.0' or seal['competition_data']:
        raise ValueError('Unexpected public asset policy')
    sources, all_scans = {}, []
    for source, info in sorted(seal['sources'].items()):
        path = checked(seal_file.with_name(info['archive']), info['sha256'])
        if path.stat().st_size != info['bytes']:
            raise ValueError('Public asset size changed')
        gates, seen, banned = Counter(), {}, set()
        with ZipFile(path) as archive, archive.open(info['json_member']) as raw:
            if archive.getinfo(info['json_member']).CRC != info['zip_crc']:
                raise ValueError('Public JSON member changed')
            for row in rows_from_json(TextIOWrapper(raw, encoding='utf-8')):
                gates['read'] += 1
                scan = qualify(row, source, gates, structure, keys, cores, validation_keys, validation_cores)
                if scan is None or scan[0] in banned:
                    continue
                accession = scan[0]
                if accession in seen and seen[accession] != scan:
                    banned.add(accession)
                    del seen[accession]
                else:
                    seen[accession] = scan
        if gates['read'] != info['expected_records']:
            raise ValueError('Public release row count changed')
        independent = unique_spectra(seen.values())
        all_scans.extend(independent)
        sources[source] = dict(sha256=info['sha256'], provenance=info['url'], gates=dict(gates),
                               conflicting_accessions=len(banned), duplicate_peaks_removed=len(seen) - len(independent),
                               after_held_panels=measure_counts(independent, known),
                               after_held_panels_and_CR1_validation=measure_counts((x for x in independent if x[-1]), known))
        print(json.dumps({'processed_source': source, 'gates': dict(gates)}), flush=True)
    deduped = unique_spectra(all_scans)
    result = dict(status='measured', source_seal=ASSET_REF, source_seal_sha256=ASSET_HASH,
                  isolation=isolation, CR1_inventory_sha256=INVENTORY_SEAL, source_results=sources,
                  across_sources_duplicate_peaks_removed=len(all_scans) - len(deduped),
                  combined_after_held_panels=measure_counts(deduped, known),
                  combined_after_held_panels_and_CR1_validation=measure_counts((x for x in deduped if x[-1]), known),
                  scope='Literal adduct and matching declared polarity, explicitly recorded MS2 from high-resolution '
                        'instruments, neutral structure and reported key agreement, reported precursor to four decimals '
                        'and native mass within 10 ppm, eight positive unique peaks, approved individual license or '
                        'documented CC BY 4.0 default. Same-library same-instrument pairs require distinct spectra. '
                        'Only explicit scalar eV without conflicting normalized metadata is used for eV pairs. LibGen HCD '
                        'uses the author-bound fixed 30 NCE method, counted as neither varying eV nor same eV. '
                        'The CR1 census is relative to its pinned inventory.',
                  competition_test_read=False, competition_submission=False, individual_spectra_or_ids_exported=False)
    (out / OUTPUT).write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n')


def unique_spectra(scans):
    records = defaultdict(list)
    for scan in scans:
        records[(scan[1], scan[3], scan[6])].append(scan)
    independent = []
    for copies in records.values():
        explicit = {scan[7] for scan in copies if scan[7] is not None}
        preferred = min(copies, key=lambda scan: (scan[7] is None, scan[0], scan[4], scan[5]))
        if len(explicit) > 1:
            preferred = (*preferred[:7], None, preferred[-1])
        independent.append(preferred)
    return independent


def build(out, np60_archive, asset_receipt=None):
    from real_trace_build import functions

    here = Path(__file__).resolve().parent
    ref_path = asset_receipt or here.parents[2] / 'data/references/075-mona-natural-ref-asset-2026-12-01.json'
    asset = json.loads(ref_path.read_bytes())
    if asset['kaggle_status'] != 'COMPLETE' or asset['result']['competition_data']:
        raise ValueError('Expected a verified public MoNA asset receipt')
    with TemporaryDirectory(prefix='mona-waterloss-base-') as tmp:
        staged = Path(tmp) / 'freeze'
        wide.build(staged, 'train', OWNER, np60_archive)
        runtime = (staged / 'run.py').read_text()
        metadata = json.loads((staged / 'kernel-metadata.json').read_bytes())
    nodes = ast.parse(runtime).body
    frozen = nodes[-1].value
    if not isinstance(frozen, ast.Call) or frozen.func.id != 'write_freeze':
        raise ValueError('The external-isolation freeze shape changed')
    profiles = ast.get_source_segment(runtime, frozen.args[2])
    code = ''.join(runtime.splitlines(keepends=True)[:nodes[-2].lineno - 1])
    constants = dict(OUTPUT=OUTPUT, LOSSES=LOSSES, SHIFTS=SHIFTS, MASS_FIELDS=MASS_FIELDS, ENERGY_FIELDS=ENERGY_FIELDS,
                     LICENSES=LICENSES, ASSET_NAME=ASSET_NAME, ASSET_REF=asset['ref'], ASSET_HASH=asset['aggregate_sha256'])
    code += '\nimport re\nfrom io import TextIOWrapper\nfrom zipfile import ZipFile\n'
    code += '\n'.join(f'{k}={v!r}' for k, v in constants.items()) + '\n'
    code += functions(here.parent / 'reference_delta/mona_natural_reference_transfer.py', ['rows_from_json', 'metadata'])
    code += '\n\n' + '\n\n'.join(getsource(f) for f in (field_set, reported_ion, collision_energy, verified_structure,
                          source_instrument, peak_signature, qualify, measure_counts, unique_spectra, collect))
    code += f'\ncollect(inputs,out,{profiles})\n'
    slug = f'{SLUG}-authors' if asset_receipt else SLUG
    version = 1 if asset_receipt else 2
    compile(code, slug, 'exec')
    metadata.update(id=f'{OWNER}/{slug}', title=slug, competition_sources=[],
                    kernel_sources=[*metadata['kernel_sources'], asset['ref']])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = code.encode()
    config = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(source)
    (out / 'kernel-metadata.json').write_bytes(config)
    return dict(ref=f"{metadata['id']}/{version}", output=OUTPUT, runtime_sha256=sha256(source).hexdigest(),
                metadata_sha256=sha256(config).hexdigest(), mounts=metadata['kernel_sources'],
                source_seal_sha256=asset['aggregate_sha256'], competition_submission=False,
                private=True, internet=False, device='CPU')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--np60-archive', type=Path, default=Path('/private/tmp/enveda-1128-trace-template-np60/run.py'))
    cli.add_argument('--asset-receipt', type=Path)
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
