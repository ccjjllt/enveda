"""Freeze the publisher's MESSAR rule table and GNPS training identity inventory."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-messar-rule-assets'
RULES = 'messar_rules.json'
TRAIN = 'messar_gnps_training_identities.json'
SEAL = 'messar_rule_assets.json'
PAPER = 'https://doi.org/10.1371/journal.pone.0226770'
LICENSE = 'https://creativecommons.org/licenses/by/4.0/'
FILES = {
    'rules': ('s011', '8e60fe9c825f10a98eb39a2180b755fcba4340f9253f3470956992683be15e1f', 575029),
    'training': ('s008', '212854406b53e030ded1cd902f7a8df79946b1059773330cf5309afa0b195066', 2526936),
}


def publisher_bytes(suffix, pin, size):
    url = ('https://journals.plos.org/plosone/article/file?id=10.1371%2Fjournal.pone.0226770.' + suffix
           + '&type=supplementary&cachebust=20261129')
    req = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'enveda-messar-audit/1'})
    with urlopen(req, timeout=45) as response:
        raw = response.read(size + 1)
    if len(raw) != size or sha256(raw).hexdigest() != pin:
        raise ValueError(f'Publisher supplement bytes differ for {suffix}')
    return raw


def rule_table(raw):
    from rdkit import Chem

    namespace = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with ZipFile(BytesIO(raw)) as archive:
        shared = ElementTree.fromstring(archive.read('xl/sharedStrings.xml'))
        sheet = ElementTree.fromstring(archive.read('xl/worksheets/sheet1.xml'))
    strings = [''.join(t.text or '' for t in item.findall('.//s:t', namespace)) for item in shared]
    rows = []
    for row in sheet.findall('s:sheetData/s:row', namespace):
        values = {}
        for cell in row:
            item = cell.find('s:v', namespace)
            if item is not None:
                value = strings[int(item.text)] if cell.get('t') == 's' else item.text
                values[cell.attrib['r'].rstrip('0123456789')] = value
        rows.append(values)
    header, *rule_rows = rows
    if ([header[k] for k in 'ABCDEFGH'] != ['RULE_ID', 'SPECTRAL_FEATURE_TYPE', 'SPECTRAL_FEATURE',
                                             'SUBSTRUCTURE', 'SUB.MOL.WEIGHT', 'PRECISION', 'RECALL', 'F1*']
            or len(rule_rows) != 8378):
        raise ValueError('Expected the published workbook headers and all 8378 rows')
    result, ids = [], set()
    for row in rule_rows:
        identifier = int(row['A'])
        types, targets = ast.literal_eval(row['B']), ast.literal_eval(row['C'])
        precision, recall = float(row['F']), float(row['G'])
        if (identifier in ids or not 1 <= len(types) == len(targets) <= 3 or set(types) - {'mass', 'mass_diff'}
                or not all(isinstance(x, (int, float)) and isfinite(x) and x > 0 for x in targets)
                or not 0 <= precision <= 1 or not .20 <= recall <= 1):
            raise ValueError(f'Invalid published MESSAR rule {identifier}')
        ids.add(identifier)
        mol = Chem.MolFromSmiles(row['D'])
        structure = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None
        result.append(dict(id=identifier, features=list(zip(types, targets, strict=True)), original=row['D'],
                           structure=structure, precision=precision, recall=recall))
    return result


def training_inventory(raw):
    from rdkit import Chem

    identify = identity_function()
    with ZipFile(BytesIO(raw)) as archive:
        if sorted(archive.namelist()) != ['fingerprint substructure.txt', 'gnps_decoy.mgf', 'gnps_target.mgf']:
            raise ValueError('Expected the publisher GNPS target, decoy and descriptor archive')
        target = archive.read('gnps_target.mgf').decode('utf-8-sig', errors='replace')
    result, alias, missing, seen = set(), set(), 0, set()
    for block in target.split('BEGIN IONS')[1:]:
        fields = dict(line.split('=', 1) for line in block.splitlines() if '=' in line and not line[0].isdigit())
        identifier = fields['SPECTRUMID']
        if not identifier.startswith('CCMSLIB') or identifier in seen:
            raise ValueError('Expected distinct source spectrum identifiers in the author target MGF')
        seen.add(identifier)
        structures = [fields.get('SMILES')]
        if fields.get('INCHI', '').startswith('InChI='):
            mol = Chem.MolFromInchi(fields['INCHI'])
            if mol is not None:
                structures.append(Chem.MolToSmiles(mol))
        normalized = {key[0] for value in structures if value and (key := identify(value)) is not None}
        if normalized:
            result.update(normalized)
        else:
            missing += 1
        for value in structures:
            mol = Chem.MolFromSmiles(value) if value else None
            if mol is not None:
                key = Chem.MolToInchiKey(mol)[:14]
                if len(key) == 14:
                    alias.add(key)
    if not seen or not result:
        raise ValueError('The author training identity source could not be parsed')
    return dict(spectra=len(seen), source_ids=sorted(seen), identities=sorted(result), aliases=sorted(alias),
                spectra_without_identity=missing)


def feature_present(sorted_values, target):
    tolerance = target * 20e-6
    index = bisect_left(sorted_values, target - tolerance)
    return index < len(sorted_values) and sorted_values[index] <= target + tolerance


def matching_rules(rules, mz, intensity, precursor):
    """Use the paper's mass and pair-difference feature types, with an equal fixed peak budget."""
    peaks = {}
    for mass, weight in zip(mz, intensity, strict=True):
        if isfinite(mass) and isfinite(weight) and 20 <= mass < precursor - 1.5 and weight >= .01:
            peaks[mass] = max(weight, peaks.get(mass, 0.))
    fragments = sorted(mass for mass, _ in sorted(peaks.items(), key=lambda row: (-row[1], row[0]))[:60])
    if len(fragments) < 6:
        return []
    # Include precursor only as an anchor for loss, with no precursor-only rule match.
    with_precursor = fragments + [precursor]
    differences = sorted(y - x for i, x in enumerate(with_precursor) for y in with_precursor[i + 1:] if y - x >= 30)
    values = {'mass': fragments, 'mass_diff': differences}
    return [r for r in rules if r['structure'] is not None
            and all(feature_present(values[kind], mass) for kind, mass in r['features'])]


def write_json(path, data):
    raw = (json.dumps(data, separators=(',', ':'), allow_nan=False, ensure_ascii=False) + '\n').encode()
    path.write_bytes(raw)
    return dict(file=path.name, sha256=sha256(raw).hexdigest(), bytes=len(raw))


def stage(out):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    rules = rule_table(publisher_bytes(*FILES['rules']))
    training = training_inventory(publisher_bytes(*FILES['training']))
    smoke_rules = [dict(id=1, structure='c1ccccc1', features=[('mass_diff', 30.0106)]),
                   dict(id=2, structure='c1ccccc1', features=[('mass', 101.025)])]
    smoke = [r['id'] for r in matching_rules(smoke_rules, [101.025, 104.1, 106.2, 110.3, 114.4, 118.5],
                                            [1.] * 6, 131.0356)]
    parsed = sum(r['structure'] is not None for r in rules)
    high_precision = [r for r in rules if r['precision'] >= .7]
    usable_high_precision = sum(r['structure'] is not None for r in high_precision)
    print(json.dumps(dict(control=smoke, rule_count=len(rules), rdkit_usable_rules=parsed,
                          high_precision_rules=len(high_precision), rdkit_usable_high_precision_rules=usable_high_precision)),
          flush=True)
    if smoke != [1, 2]:
        raise ValueError(f'The exact two-rule matcher diagnostic returned {smoke}')
    if not usable_high_precision:
        raise ValueError('None of the published high-precision motifs parses as an RDKit molecule')
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {name: write_json(out / filename, value) for name, filename, value in (
        ('rules', RULES, rules), ('training_identities', TRAIN, training),
    )}
    result = dict(status='verified', citation=PAPER, license=LICENSE, source_files=FILES,
                  scope='Publisher MESSAR GNPS supplements only; no author code or proprietary spectra loaded',
                  rule_count=len(rules), rdkit_usable_rules=parsed, rdkit=rdBase.rdkitVersion,
                  rdkit_unusable_rules=len(rules) - parsed, high_precision_rules=len(high_precision),
                  rdkit_usable_high_precision_rules=usable_high_precision,
                  training_rows=training['spectra'], training_identities=len(training['identities']),
                  training_aliases=len(training['aliases']), missing_training_identities=training['spectra_without_identity'],
                  control=smoke, artifacts=artifacts, competition_submission=False, held_inputs=0, trained_models=0)
    write_json(out / SEAL, result)
    print(json.dumps(result), flush=True)


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('PAPER', 'LICENSE', 'FILES', 'RULES', 'TRAIN', 'SEAL')
    runtime = '\n\n'.join((
        'import ast, json, subprocess, sys\nfrom bisect import bisect_left\nfrom collections import Counter\n'
        'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO\nfrom math import isfinite\n'
        'from pathlib import Path\nfrom urllib.request import Request, urlopen\nfrom xml.etree import ElementTree\n'
        'from zipfile import ZipFile\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(f) for f in (publisher_bytes, rule_table, training_inventory, feature_present, matching_rules,
                                 write_json, stage)), 'stage(out)',
    )) + '\n'
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[], kernel_sources=[],
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', outputs=[SEAL, RULES, TRAIN], runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out)))
