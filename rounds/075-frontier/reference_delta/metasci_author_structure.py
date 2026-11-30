"""Resolve pinned public MetaSci author labels to PubChem structure candidates."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from urllib.parse import quote

import requests


SOURCE = 'zhuating/enveda-075-metasci-small-author-tables/1'
SLUG = 'zhuating/enveda-075-metasci-author-structure'
RECEIPT = '075-metasci-small-author-tables-2026-11-30.json'
INVENTORY = 'metasci_author_small_tables.json'
LEADS = 'metasci_author_small_tables_leads.json'
INVENTORY_SHA = 'b06eb5b6ec20d990bcd07ff9cb6ae2f1e0e325c225f88447ff3f2d5ac824243b'
LEADS_SHA = 'bc5a6088bf90ea7f4c7b4460673a3daca062a92c578a4f901151418937d5c491'
OUTPUT = 'metasci_author_structure.json'
MATCHES = 'metasci_author_structure_rows.json'
INTERVAL = .27
BODY_CAP = 1_000_000
RUN_CAP = 2100


def pinned_json(path, expected):
    if path.stat().st_size > BODY_CAP:
        raise ValueError('source payload exceeds its byte cap')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError('source payload hash changed')
    return json.loads(raw)


def bind_leads(inputs):
    source_slug = SOURCE.split('/')[1]
    seals = [path for path in inputs.rglob(INVENTORY) if source_slug in path.parts]
    if len(seals) != 1:
        raise ValueError('the exact same-owner MetaSci inventory mount is required')
    inventory = pinned_json(seals[0], INVENTORY_SHA)
    if (inventory['status'], inventory['accession'], inventory['license'], inventory['anchor_verified'],
            inventory['named_blank_supported_rows'], inventory['known_anchor_identities'],
            inventory['additional_identities'], inventory['leads']) != (
            'inventoried', 'MSV000101494', 'CC0-1.0', True, 432, 5, 365, dict(file=LEADS, sha256=LEADS_SHA)):
        raise ValueError('the pinned author inventory differs from the exact receipt')
    leads = pinned_json(seals[0].with_name(LEADS), LEADS_SHA)
    if len(leads) != 432:
        raise ValueError('the pinned public lead row count changed')
    aliases = defaultdict(list)
    anchors = {row['identity_sha256'] for row in leads if row['stem'] == 'CE 7.1 - Pro 2 PASEF Pos'}
    for row in leads:
        alias = row['name'].casefold()
        formula = row['formula']
        digest = sha256(f'{alias}\t{formula}'.encode()).hexdigest()
        table = inventory['tables'][row['stem']]
        values = row['author_mz'], row['author_rt'], row['sample_signal'], row['maximum_blank_signal']
        mz, rt, signal, blank = values
        if (not alias or not formula or digest != row['identity_sha256'] or
                (digest in anchors) != row['in_anchor'] or table['status'] != 'parsed' or
                table['sha256'] != row['csv_sha256'] or not all(map(isfinite, values)) or
                mz <= 0 or rt < 0 or signal <= 0 or blank < 0 or signal < 5 * blank):
            raise ValueError('a public author lead row is not bound to its original quality evidence')
        aliases[alias].append(row)
    if len(anchors) != 5 or len({row['identity_sha256'] for row in leads}) != 370:
        raise ValueError('the pinned author identity counts changed')
    return aliases


def pubchem_lookup(session, name):
    url = pubchem_property_url(name)
    try:
        with session.get(url, params={'name_type': 'complete'}, stream=True, timeout=(6, 15)) as response:
            status = response.status_code
            if status in (429, 503):
                return f'http_{status}', [], True
            if status != 200:
                return f'http_{status}', [], status in (401, 403)
            data = bytearray()
            for chunk in response.iter_content(16_384):
                data.extend(chunk)
                if len(data) > BODY_CAP:
                    return 'response_too_large', [], False
        records = json.loads(data)['PropertyTable']['Properties']
        if not isinstance(records, list) or not records:
            return 'invalid_property_response', [], False
        return 'response_ok', records, False
    except requests.RequestException:
        return 'transport_error', [], False
    except (KeyError, TypeError, ValueError):
        return 'invalid_property_response', [], False


def choose_structure(records, formula, normalizer):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    groups = defaultdict(list)
    malformed = False
    for row in records:
        try:
            match = pubchem_structure_record(row, formula)
        except (KeyError, TypeError, ValueError, AttributeError):
            malformed = True
            continue
        if match is None:
            continue
        raw_key, cid, smiles, molecule = match
        if cid <= 0 or len(raw_key) != 14 or not raw_key.isalpha():
            malformed = True
            continue
        Chem.RemoveStereochemistry(molecule)
        canonical = normalizer.Canonicalize(molecule)
        key = Chem.MolToInchiKey(canonical)[:14]
        if (len(key) != 14 or Chem.GetFormalCharge(canonical) or len(Chem.GetMolFrags(canonical)) != 1
                or CalcMolFormula(canonical) != formula):
            malformed = True
            continue
        groups[key].append((cid, raw_key, smiles, Chem.MolToSmiles(canonical), CalcExactMolWt(canonical)))
    if malformed:
        return 'property_integrity_failure', None
    if len(groups) != 1:
        return ('ambiguous_normalized_structure' if groups else 'formula_or_integrity_mismatch'), None
    key, matches = next(iter(groups.items()))
    cid, raw_key, smiles, canonical_smiles, mass = min(matches)
    if any(item[3] != canonical_smiles or abs(item[4] - mass) > 1e-8 for item in matches):
        return 'canonical_alias_conflict', None
    return 'resolved', dict(inchikey14=key, raw_inchikey14=raw_key, pubchem_cid=cid,
                            cid_aliases=sorted({item[0] for item in matches}),
                            raw_key_aliases=sorted({item[1] for item in matches}),
                            pubchem_connectivity_smiles=smiles, canonical_smiles=canonical_smiles,
                            neutral_exact_mass=mass)


def run(inputs, out):
    from rdkit import RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('unexpected RDKit version')
    RDLogger.DisableLog('rdApp.*')
    aliases = bind_leads(inputs)
    normalizer = rdMolStandardize.TautomerEnumerator()
    start = monotonic()
    ordered = sorted(aliases, key=lambda name: (not any(row['in_anchor'] for row in aliases[name]), name))
    names_status, identity_status, resolved_anchors = Counter(), Counter(), set()
    qualified, attempted_identities = [], 0
    stop_reason = None
    previous_start = None
    with requests.Session() as session:
        for alias in ordered:
            if monotonic() - start >= RUN_CAP:
                stop_reason = 'local_time_budget'
                break
            if previous_start is not None:
                sleep(max(0., INTERVAL - (monotonic() - previous_start)))
            previous_start = monotonic()
            source_rows = aliases[alias]
            name = min(row['name'] for row in source_rows)
            status, records, stop = pubchem_lookup(session, name)
            names_status[status] += 1
            for formula in sorted({row['formula'] for row in source_rows}):
                attempted_identities += 1
                outcome, match = choose_structure(records, formula, normalizer) if records else (status, None)
                identity_status[outcome] += 1
                if match is None:
                    continue
                for row in source_rows:
                    if row['formula'] == formula:
                        qualified.append(dict(row, **match, pubchem_query_name=name))
                        if row['in_anchor']:
                            resolved_anchors.add(row['identity_sha256'])
            if stop:
                stop_reason = status
                break
    resolved = {row['identity_sha256'] for row in qualified}
    unique_structures = {row['inchikey14'] for row in qualified}
    anchor_structures = {row['inchikey14'] for row in qualified if row['in_anchor']}
    out.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(qualified, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    (out / MATCHES).write_bytes(payload)
    report = dict(status='partial' if stop_reason else 'resolved_author_labels', stop_reason=stop_reason,
                  accession='MSV000101494', doi='10.25345/C5C53FF5D', license='CC0-1.0',
                  source_ref=SOURCE, source_inventory_sha256=INVENTORY_SHA, source_leads_sha256=LEADS_SHA,
                  planned_names=len(ordered), attempted_names=sum(names_status.values()), name_status=dict(names_status),
                  planned_identities=370, attempted_identities=attempted_identities, identity_status=dict(identity_status),
                  qualified_author_rows=len(qualified), resolved_author_identities=len(resolved),
                  resolved_anchor_identities=len(resolved_anchors), unique_normalized_structures=len(unique_structures),
                  unique_nonanchor_structures=len(unique_structures - anchor_structures),
                  rows=dict(file=MATCHES, sha256=sha256(payload).hexdigest()),
                  rate=dict(minimum_interval_seconds=INTERVAL, stop_http=[429, 503]), competition_submission=False,
                  scope='Public author names and formulas joined to PubChem candidates. No peak/vendor files or '
                        'competition inputs. Structure candidates still need independent mass and acquisition evidence.')
    (out / OUTPUT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def build(out):
    from inspect import getsource
    from runpy import run_path

    from metasci_precursor import pubchem_property_url, pubchem_structure_record

    here = Path(__file__).resolve().parent
    receipt = json.loads((here.parents[2] / 'data' / 'references' / RECEIPT).read_text())
    if (receipt['ref'], receipt['status'], receipt['kaggle_status'], receipt['aggregate_sha256'],
            receipt['result']['leads']['sha256']) != (SOURCE, 'VERIFIED_INVENTORY', 'COMPLETE', INVENTORY_SHA, LEADS_SHA):
        raise ValueError('expected the verified same-owner inventory receipt')
    metric = run_path(str(here.parent / 'virtual_np' / 'build.py'))
    source = Path(__file__).read_text().split('\ndef build(out):', 1)[0]
    run_source = '\n\n'.join((source,
                              getsource(pubchem_property_url),
                              getsource(pubchem_structure_record),
                              'inputs = Path("/kaggle/input")', metric['METRIC_BOOTSTRAP'],
                              'run(inputs, Path("/kaggle/working"))')) + '\n'
    compile(run_source, 'run.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    runtime, metadata = out / 'run.py', out / 'kernel-metadata.json'
    runtime.write_text(run_source)
    metadata.write_text(json.dumps(dict(id=SLUG, title=SLUG.split('/')[1], code_file='run.py', language='python',
                                        kernel_type='script', is_private=True, enable_gpu=False, enable_internet=True,
                                        kernel_sources=[SOURCE], dataset_sources=[metric['WHEEL'] + '/1'],
                                        competition_sources=[], docker_image=metric['IMAGE']), indent=2) + '\n')
    print(json.dumps(dict(ref=SLUG + '/1', runtime_sha256=sha256(runtime.read_bytes()).hexdigest(),
                          metadata_sha256=sha256(metadata.read_bytes()).hexdigest(), output=OUTPUT), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    build(parser.parse_args().out)
