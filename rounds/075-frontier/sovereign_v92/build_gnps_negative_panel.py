"""Build a scaffold-held deprotonated panel from direct GNPS standards."""

import argparse
import json
from pathlib import Path

from build_e217_paired_scan_cpu import RUNNER as PAIR_RUNNER, pick_functions
from build_msnlib_negative_panel import (
    COMPETITION, LABEL_FILE, MASSBANK, OWNER, QUERY_FILE, RUNNER as MSN, SEAL, TRAIN_SHA, panel_filter_tools,
)
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave30-gnps-negative-panel'
RECORD = 'GNPS2 direct standards'
COLLECTIONS = {
    'CEMBIO_OXYLIPINS': ('https://doi.org/10.5281/zenodo.17176661', 75),
    'TUEBINGEN-NATURAL-PRODUCT-COLLECTION': (
        'https://gnps.ucsd.edu/ProteoSAFe/gnpslibrary.jsp?library=TUEBINGEN-NATURAL-PRODUCT-COLLECTION', 893),
    'BERKELEY-LAB': ('https://jgi.doe.gov/work-with-us/offerings-capabilities/metabolomics', 24_768),
}


RUNNER = r'''
def number(value):
    try:
        result = float(str(value).split()[0])
    except (ValueError, IndexError):
        return None
    return result if isfinite(result) else None


def downloaded(library, output, path):
    url = f'https://library.gnps2.org/api/libraries/{library}/{output}'
    for attempt in range(3):
        try:
            hasher, size = sha256(), 0
            request = Request(url, headers={'User-Agent': 'Enveda-Direct-Experimental-Standards/1'})
            with urlopen(request, timeout=80) as stream, path.open('wb') as output_file:
                while chunk := stream.read(1 << 20):
                    size += len(chunk)
                    if size > 1_000_000_000:
                        raise ValueError(f'Unexpected source size for {library}/{output}')
                    hasher.update(chunk)
                    output_file.write(chunk)
            return dict(url=url, sha256=hasher.hexdigest(), bytes=size)
        except (URLError, TimeoutError) as error:
            if attempt == 2 or isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                raise
            sleep((attempt + 1) * 4)


def objects(path):
    decode = json.JSONDecoder().raw_decode
    with path.open(encoding='utf-8-sig') as handle:
        buffer = handle.read(1 << 18).lstrip()
        if not buffer.startswith('['):
            raise ValueError(f'Expected a JSON array in {path.name}')
        buffer = buffer[1:]
        while True:
            buffer = buffer.lstrip()
            if not buffer:
                buffer = handle.read(1 << 18).lstrip()
            if buffer.startswith(']'):
                if buffer[1:].strip() or handle.read().strip():
                    raise ValueError(f'Trailing bytes in {path.name}')
                break
            if buffer.startswith(','):
                buffer = buffer[1:].lstrip()
            while True:
                try:
                    item, end = decode(buffer)
                    break
                except json.JSONDecodeError:
                    data = handle.read(1 << 18)
                    if not data:
                        raise
                    buffer = (buffer + data).lstrip()
            if not isinstance(item, dict):
                raise ValueError(f'Expected a spectrum record in {path.name}')
            buffer = buffer[end:]
            yield item


def project(library, item, slim, counts, polarity='negative'):
    from rdkit.Chem.Descriptors import ExactMolWt

    meta = {str(key).upper().replace(' ', '_'): value for key, value in item['metadata'].items()}
    raw_adduct = str(meta.get('ADDUCT') or slim.get('adduct') or '').upper().replace(' ', '')
    negative = polarity == 'negative'
    aliases = ('[M-H]-', 'M-H', 'M-H-', '[M-H]1-') if negative else ('[M+H]+', 'M+H', 'M+H+', '[M+H]1+')
    if raw_adduct not in aliases:
        counts['other_or_unknown_ion'] += 1
        return None
    accession = slim.get('spectrum_id') or meta.get('SPECTRUMID')
    if not isinstance(accession, str) or not accession.startswith(('CCMSLIB', 'GNPS2LIB')):
        counts['unresolved_accession'] += 1
        return None
    mode = str(meta.get('IONMODE') or slim.get('ion_mode') or '').lower()
    opposite = ('positive', 'pos', '+') if negative else ('negative', 'neg', '-')
    if mode in opposite or str(meta.get('MSLEVEL') or '2') != '2':
        counts['inconsistent_mode_or_level'] += 1
        return None
    smiles = str(meta.get('SMILES') or slim.get('smiles') or '').strip()
    if not smiles or smiles.upper() in ('N/A', 'NA', 'NONE', 'NULL') or '.' in smiles:
        counts['unresolved_structure'] += 1
        return None
    source = ' '.join(str(meta.get(key, '')) for key in ('COMPOUND_SOURCE', 'DATA_SOURCE', 'LIBRARYNAME', 'LICENSE')).lower()
    if any(tag in source for tag in ('nist', 'propagated', 'predicted', 'synthetic library spectrum')):
        counts['ineligible_record_source'] += 1
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0:
        counts['unresolved_structure'] += 1
        return None
    inchi = Chem.MolToInchiKey(mol)
    stated = str(meta.get('INCHIAUX') or meta.get('INCHIKEY') or slim.get('inchikey') or '')
    if re.match(r'^[A-Z]{14}', stated) and stated[:14] != inchi[:14]:
        counts['conflicting_key'] += 1
        return None
    expected = ExactMolWt(mol) + (-PROTON_MASS if negative else PROTON_MASS)
    mz = number(meta.get('PEPMASS_EXPERIMENTAL') or slim.get('precursor_mz_experimental')
                or meta.get('PRECURSOR_MZ') or meta.get('PEPMASS') or slim.get('precursor_mz'))
    if not mz or not expected or abs(mz - expected) > 1e-5 * expected:
        counts['inconsistent_precursor'] += 1
        return None
    pairs = item.get('peaks') or []
    peaks = sorted((float(m), float(i)) for m, i in pairs if number(m) and number(i) and float(m) > 0 and float(i) > 0)
    if len({m for m, _ in peaks}) < 4:
        counts['fewer_than_four_positive_peaks'] += 1
        return None
    energy = str(meta.get('COLLISION_ENERGY') or '').strip()
    if library == 'CEMBIO_OXYLIPINS' and number(energy) == 20 and energy == '20':
        energy = '20 eV'
    instrument = str(meta.get('INSTRUMENT') or meta.get('INSTRUMENT_TYPE') or slim.get('instrument') or 'unknown')
    record = dict(library=library, smiles=smiles, inchikey=inchi, precursor_mz=mz, collision_energy=energy,
                  raw_file=None, usi=accession, scan=0, instrument=instrument)
    counts['retained'] += 1
    return record, peaks


def run():
    started = monotonic()
    install_rdkit()
    init_chemistry()
    source, acquired, grouped = {}, {}, defaultdict(list)
    with TemporaryDirectory(prefix='gnps-negative-') as directory:
        full_path, slim_path = Path(directory, 'full.json'), Path(directory, 'slim.json')
        for library, (provenance, catalog_count) in FILES.items():
            full = downloaded(library, 'json', full_path)
            index = downloaded(library, 'spectra', slim_path)
            meta = {row['spectrum_index']: row for row in objects(slim_path)}
            counts, accepted, conflicts = Counter(), {}, set()
            n = 0
            for i, item in enumerate(objects(full_path)):
                n += 1
                result = project(library, item, meta[i], counts)
                if not result:
                    continue
                record, _ = result
                identity = record['usi']
                if identity in accepted and accepted[identity] != result:
                    conflicts.add(identity)
                accepted[identity] = result
            if len(meta) != n:
                raise ValueError(f'Full and slim spectrum indexes differ for {library}')
            for key, (record, peaks) in accepted.items():
                if key not in conflicts:
                    grouped[(record['inchikey'][:14], record['smiles'])].append((record, peaks))
            counts['conflicting_accessions'] = len(conflicts)
            source[library] = dict(author=provenance, catalog_snapshot_count=catalog_count,
                                   archive={**full, 'rows': n}, slim={**index, 'rows': len(meta)})
            acquired[library] = dict(counts)
            print('[gnps-negative-panel] downloaded', library, json.dumps(acquired[library]), flush=True)
    seal_panel(started, source, acquired, grouped)


run()
'''


def build(out):
    settings = dict(RECORD=RECORD, FILES=COLLECTIONS, LICENSE='CC0 for direct GNPS reference contributions',
                    MASSBANK=MASSBANK, MASSBANK_MOUNT=MASSBANK.split('/')[1], COMPETITION=COMPETITION,
                    TRAIN_SHA=TRAIN_SHA, QUERY_FILE=QUERY_FILE, LABEL_FILE=LABEL_FILE, SEAL=SEAL)
    header = '\n'.join(f'{key} = {value!r}' for key, value in settings.items())
    digest_source = 'def digest(path):\n    with path.open("rb") as stream:\n        return file_digest(stream, "sha256").hexdigest()'
    shared = pick_functions(MSN, ('scan_rows', 'query_row', 'seal_panel'))
    entry = '\n\n'.join((header, MSN.split('def spectra(', 1)[0], panel_filter_tools(), digest_source,
                          pick_functions(PAIR_RUNNER, ('find_file',)), shared, RUNNER))
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1'], competition_sources=[COMPETITION],
                    kernel_sources=[MASSBANK])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
