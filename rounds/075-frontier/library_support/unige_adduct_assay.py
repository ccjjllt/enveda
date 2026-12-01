"""Freeze the UNIGE full-scan standards assay using only publisher tables and public identity records."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from runpy import run_path
import subprocess
import sys
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import ZipFile


SLUG = 'enveda-075-unige-adduct-assay'
HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
PUB = 'https://static-content.springer.com/esm/art:10.1007%2Fs00216-020-03019-3/MediaObjects/'
SOURCE = {
    'pdf': (PUB + '216_2020_3019_MOESM1_ESM.pdf', 772129,
            '511545ba28f7fdc9819e5c4862cddc03cc7bdd5a94cfbf6a081e0dd129cfa1f2'),
    'xlsx': (PUB + '216_2020_3019_MOESM2_ESM.xlsx', 32109,
             'a820d48654ee5f5ef4dbd127bfb4771f754924d554b8eae1795be588ba4f198d'),
}
PARSER = (
    'https://files.pythonhosted.org/packages/07/ed/adae13756d9dabdddee483fc7712905bb5585fbf6e922b1a19aca3a29cd1/'
    'pypdf-6.1.1-py3-none-any.whl',
    '7781f99493208a37a7d4275601d883e19af24e62a525c25844d22157c2e4cde7',
)
ADDUCTS = ('[M-H2O+H]+', '[M-NH3+H]+', '[M+H]+', '[M+NH4]+', '[M+Na]+')
PUG = 'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/'
SEAL, ASSAY = 'unige_adduct_assay_seal.json', 'unige_adduct_assay.json'


def read_url(url, maximum):
    request = Request(url, headers={'User-Agent': 'Enveda research: UNIGE published assay provenance'})
    with urlopen(request, timeout=25) as response:
        data = response.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError('Unexpected source size')
    return data


def publisher_inputs():
    sources = {}
    for kind, (url, length, pin) in SOURCE.items():
        data = read_url(url, length)
        if (len(data), sha256(data).hexdigest()) != (length, pin):
            raise ValueError(f'Changed publisher bytes: {kind}')
        sources[kind] = data
    return sources


def author_rows(raw):
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with ZipFile(BytesIO(raw)) as book:
        sheets = ElementTree.fromstring(book.read('xl/workbook.xml')).findall('.//s:sheet', ns)
        if [sheet.get('name') for sheet in sheets] != ['FIA-Library', 'LC-Standard Mixture', 'LC-Urine Sample']:
            raise ValueError('Changed author workbook sheet order')
        strings = ElementTree.fromstring(book.read('xl/sharedStrings.xml')).findall('s:si', ns)
        strings = [''.join(t.text or '' for t in node.findall('.//s:t', ns)) for node in strings]
        data = ElementTree.fromstring(book.read('xl/worksheets/sheet2.xml'))
    standards = {}
    for row in data.findall('.//s:row', ns):
        fields = {}
        for cell in row.findall('s:c', ns):
            value = cell.findtext('s:v', namespaces=ns)
            if value is not None:
                column = re.sub(r'\d', '', cell.get('r'))
                fields[column] = strings[int(value)] if cell.get('t') == 's' else value
        key = fields.get('A', '').strip()
        if re.fullmatch(r'M\d+', key):
            if key in standards:
                raise ValueError('Repeated author standard identifier')
            standards[key] = dict(name=' '.join(fields['B'].split()), formula=fields['C'].strip(),
                                  mass=float(fields['D']), concentration_ug_ml=float(fields['E']),
                                  retention_time_min=float(fields['F']))
    if set(standards) != {f'M{index}' for index in range(1, 53)}:
        raise ValueError('Expected 52 author standard identifiers')
    return standards


def annotated_ions(raw):
    from pypdf import PdfReader

    pages = PdfReader(BytesIO(raw)).pages
    matrix = '\n'.join(pages[index].extract_text(extraction_mode='layout') for index in (27, 28))
    if 'Table S16:' not in matrix or 'PeakView' not in matrix:
        raise ValueError('Expected directly annotated full scans from Table S16')
    rows = {}
    for line in matrix.splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r'M\d+', fields[0]):
            continue
        key, *values = fields
        if key in rows or len(values) != 14 or not all(re.fullmatch(r'\d+(?:\.\d+)?', item) for item in values):
            raise ValueError(f'Unexpected Table S16 row: {key}')
        rt, *measurements = map(float, values)
        if not all(0 <= value <= 100 for value in measurements):
            raise ValueError('Unphysical relative intensity')
        rows[key] = rt, dict(zip(ADDUCTS, measurements[:len(ADDUCTS)], strict=True))
    if len(rows) != 52 or any(values['[M+H]+'] <= 0 for _, values in rows.values()):
        raise ValueError('Expected 52 protonated internal opportunities')
    return rows


def registry_json(suffix):
    for retry in range(3):
        try:
            sleep(.35)
            raw = read_url(PUG + suffix, 1000000)
            return json.loads(raw), sha256(raw).hexdigest()
        except HTTPError as error:
            if error.code == 404:
                return {}, None
            if error.code not in (429, 500, 502, 503, 504):
                raise
        except (URLError, TimeoutError):
            pass
        sleep(1 + retry)
    raise RuntimeError('Registry could not be read after retries')


def resolve_identity(row, normalize):
    from rdkit import Chem

    name = quote(row['name'], safe='')
    listing, listing_pin = registry_json(f'name/{name}/cids/JSON?name_type=complete')
    cids = sorted(set(listing.get('IdentifierList', {}).get('CID', [])))
    if not cids:
        return None, 'no_exact_name'
    if len(cids) > 80:
        return None, 'overbroad_name'
    properties, properties_pin = registry_json(
        f'cid/{",".join(map(str, cids))}/property/MolecularFormula,MonoisotopicMass,ConnectivitySMILES,InChIKey/JSON')
    properties = properties.get('PropertyTable', {}).get('Properties', [])
    if {item['CID'] for item in properties} != set(cids):
        return None, 'incomplete_registry_properties'
    matched = defaultdict(list)
    for item in properties:
        if (item['MolecularFormula'] != row['formula']
                or abs(float(item['MonoisotopicMass']) - row['mass']) > .001):
            continue
        molecule = Chem.MolFromSmiles(item['ConnectivitySMILES'])
        if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
            continue
        Chem.RemoveStereochemistry(molecule)
        identity = Chem.MolToInchiKey(normalize.Canonicalize(molecule))[:14]
        if re.fullmatch('[A-Z]{14}', identity):
            matched[identity].append(item)
    if len(matched) != 1:
        return None, 'ambiguous_normalized_connectivity' if matched else 'no_formula_mass_connectivity_match'
    identity, items = next(iter(matched.items()))
    selected = min(items, key=lambda item: item['CID'])
    return dict(key14=identity, smiles=selected['ConnectivitySMILES'], cid=selected['CID'],
                external_inchikey=selected['InChIKey'], all_exact_name_cids=cids,
                expected_formula_cids=sorted(item['CID'] for item in items),
                registry_sha256=dict(cids=listing_pin, properties=properties_pin)), None


def emit(path, payload):
    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def run(out):
    from tempfile import TemporaryDirectory
    from rdkit import rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected exact competition identity chemistry')
    sources = publisher_inputs()
    with TemporaryDirectory() as directory:
        parser_data = read_url(PARSER[0], 2000000)
        if sha256(parser_data).hexdigest() != PARSER[1]:
            raise ValueError('Changed pure-Python PDF parser')
        parser = Path(directory) / 'pypdf-6.1.1-py3-none-any.whl'
        parser.write_bytes(parser_data)
        sys.path.insert(0, str(parser))
        ions = annotated_ions(sources['pdf'])
    standards = author_rows(sources['xlsx'])
    if set(standards) != set(ions) or any(abs(row['retention_time_min'] - ions[key][0]) > .011
                                         for key, row in standards.items()):
        raise ValueError('Publisher compound IDs and retention times did not independently align')
    resolved, unresolved = {}, {}
    normalize = rdMolStandardize.TautomerEnumerator()
    for key, row in standards.items():
        identity, reason = resolve_identity(row, normalize)
        if identity is None:
            unresolved[key] = dict(name=row['name'], reason=reason)
        else:
            resolved[key] = dict(**row, identity=identity, relative_intensity_percent=ions[key][1])

    def counts(rows):
        hits = Counter(ion for row in rows for ion, value in row.items() if value > 0.)
        return {ion: dict(above_report_threshold=hits[ion], below_report_threshold=len(rows) - hits[ion])
                for ion in ADDUCTS}

    keys = Counter(row['identity']['key14'] for row in resolved.values())
    formulas = Counter(row['formula'] for row in resolved.values())
    groups = sum(value > 1 for value in formulas.values())
    protocol = dict(source='UNIGE-LC-MS standards mixture', instrument='TripleTOF 6600, positive SWATH',
                    mobile_phase='5 mM ammonium formate in water, pH 3 (mobile phase A)',
                    manual_annotations_considered='PeakView background-subtracted FWHM, correct retention time',
                    reported_peak_threshold='Above both 1% relative intensity and 500 cps',
                    zero='Left-censored within this positive full-scan opportunity. Absence at this threshold only.',
                    identity='Exact registry name, author formula and 1 mDa rounded mass, unique standardized graph.',
                    train_overlap='Unchecked at intake. Use as a separate assay and exclude matched structures and scaffolds before training.')
    output = dict(status='sealed', paper='https://doi.org/10.1007/s00216-020-03019-3',
                  publisher_supplement_license='CC BY 4.0', attribution='Stricker, Bonner, Lisacek and Hopfgartner',
                  source_tables=SOURCE, protocol=protocol, resolved=resolved, unresolved=unresolved)
    digest = emit(out / ASSAY, output)
    report = dict(status='sealed', assay_sha256=digest, published_standards=len(standards),
                  identity_resolved=len(resolved), normalized_identities=len(keys), unresolved=len(unresolved),
                  unresolved_reasons=dict(Counter(row['reason'] for row in unresolved.values())),
                  repeated_normalized_identity_groups=sum(value > 1 for value in keys.values()),
                  shared_formula_groups=groups,
                  author_assay_counts=counts([row[1] for row in ions.values()]),
                  resolved_assay_counts=counts([row['relative_intensity_percent'] for row in resolved.values()]),
                  competition_data_read=False, raw_scans_downloaded=False, model_evaluated=False)
    emit(out / SEAL, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def package(out, version):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    prefix = Path(__file__).read_text().split('\n\ndef package(', 1)[0]
    worker = '\n\n'.join((prefix, 'inputs = Path("/kaggle/input")', common['METRIC_BOOTSTRAP'],
                          'run(Path("/kaggle/working"))', ''))
    compile(worker, 'run.py', 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[], kernel_sources=[],
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(worker)
    digest = emit(out / 'kernel-metadata.json', meta)
    return dict(ref=f'{meta["id"]}/{version}', runtime_sha256=sha256(worker.encode()).hexdigest(),
                metadata_sha256=digest, outputs=[ASSAY, SEAL], public_sources=SOURCE, private=True,
                device='CPU', internet=True, competition_data_read=False, competition_submission=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--version', type=int, default=1)
    print(json.dumps(package(**vars(cli.parse_args())), allow_nan=False))
