"""Freeze a new source-held RIKEN FT evaluation panel outside prior scored cohorts."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
from runpy import run_path
import secrets

from native_head_training_roster import TRAIN_SHA
from pc_guard_riken_stage import INPUT_COLUMNS
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions

HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SUPPORT = HERE.parent / 'library_support'
SLUG = 'enveda-075-msg-prospective-riken'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
ADDUCT = '[M+H]+'
SOURCE_MASK = ('riken', 'nist')
PANEL_SEED = 'msg-prospective-riken/2026-11-30/v1'
NP60_ALIAS_SEED = 'casmi26-pilot-retrieval-2026-11-24-v1'
LEARNED_SELECTION_SHA = 'f4a8eb057c79b2edbd515a8dfea12b42d71a68d433ed6b4092ba86407c69fd61'
CASE_LIMIT = 64
PROJECTION_LIMIT = 192
FIELDS = tuple(sorted(INPUT_COLUMNS - {'molecule_id', 'spectrum_id'}))
POLICY = ('Freeze RIKEN FT positive protonated experimental acquisitions outside the prior RIKEN619, '
          'all original sampled learned-library held queries and their matched donors, and the pinned '
          'development and external panels. Draw by a frozen hash of train parquet row order after '
          'identity and generic scaffold exclusion, without any library, candidate or scoring input. '
          'Keep official structural supply and exclude RIKEN, NIST and near copies in spectral references.')


def signature_factory():
    tautomerizer = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=32000)
    def signature(smiles):
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        tautomer = tautomerizer.Canonicalize(mol)
        key = Chem.MolToInchiKey(tautomer)[:14]
        raw = Chem.MolToInchiKey(mol)[:14]
        if len(key) != 14 or len(raw) != 14:
            return None
        heavy = Counter(atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
        identity = key + '|' + ','.join(f'{element}{count}' for element, count in sorted(heavy.items()))
        cores = frozenset(generic_cores(mol) | generic_cores(tautomer))
        return key, raw, identity, cores
    return signature


def structures(inputs, profiles):
    for name, (ref, filename, pin, count, fmt, field) in profiles.items():
        path = checked(mounted(inputs, ref, filename), pin)
        if fmt == 'parquet':
            values = pq.read_table(path, columns=[field]).column(field).to_pylist()
        elif fmt == 'csv':
            values = [row[field] for row in csv.DictReader(StringIO(path.read_text()))]
        else:
            rows = json.loads(path.read_bytes())
            values = [row[field] for row in (rows.values() if isinstance(rows, dict) else rows)]
        if len(values) != count:
            raise ValueError(f'Frozen exclusion cohort count differs for {name}')
        yield name, values


def prior_np60(inputs, spec):
    ref, filename, digest_pin, label_pin, source_counts = spec
    result = json.loads(mounted(inputs, ref, filename).read_bytes())
    rows = sorted((r['molecule_id'], r['source'], r['scaffold']) for r in result['per_query'])
    actual = sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()
    if (actual != digest_pin or result['labels_sha256'] != label_pin or len(rows) != 60
            or dict(Counter(source for _, source, _ in rows)) != source_counts):
        raise ValueError('NP60 exclusion projection differs from the frozen independent score')
    cores = set()
    for _, _, core in rows:
        mol = Chem.MolFromSmiles(core) if core else None
        if mol is None:
            raise ValueError('NP60 provenance lacks a usable generic scaffold')
        cores.update({core} | generic_cores(mol))
    return {alias for alias, _, _ in rows}, source_counts, cores


def prior_class1(train_path, spec, signature):
    count, salt, sample_pin, expected_counts = spec
    grouped, answers, observed = queries(train_path)
    order = sorted(grouped, key=lambda qid: sha256((salt + '/' + qid).encode()).digest())[:count]
    sample = 'molecule_id,smiles\n' + ''.join(f'{qid},CCO\n' for qid in order)
    if (observed != expected_counts or len(order) != count
            or sha256(sample.encode()).hexdigest() != sample_pin):
        raise ValueError('Class1 selection differs from the original source and placeholder')
    selected = {answers[qid][0] for qid in order}
    labels = pq.read_table(train_path, columns=['normalized_smiles'], filters=[('ingest_lib', '=', QUERY_LIBRARY)])
    found, keys, cores = set(), set(), set()
    for value in set(labels.column(0).to_pylist()):
        signature_value = signature(value)
        if signature_value is not None and signature_value[2] in selected:
            found.add(signature_value[2])
            keys.update(signature_value[:2])
            cores.update(signature_value[3])
    if found != selected:
        raise ValueError('Could not recover the normalized Class1 membership')
    return keys, cores


def deny_development(inputs, train, profiles, signature, learned_count, compact):
    keys, cores, counts = set(), set(), {}
    for name, values in structures(inputs, profiles):
        if name == 'e18096':
            ref, filename, pin = compact
            table = pq.read_table(checked(mounted(inputs, ref, filename), pin), columns=['smiles'])
            values = table.take(values).column('smiles').to_pylist()
        counts[name] = len(values)
        for item in set(values):
            found = signature(item)
            if found is None:
                raise ValueError(f'An exclusion structure could not be re-normalized in {name}')
            keys.update(found[:2])
            cores.update(found[3])
    selected, donors, learn_counts = query_roster(train, 'blind', chemistry_factory())
    if len(selected) != learned_count:
        raise ValueError('The original learned-library sampled population differs')
    for item in (*selected.values(), *donors.values()):
        found = signature(item['normalized_smiles'])
        if found is None:
            raise ValueError('A learned-library held query cannot be re-normalized')
        keys.update(found[:2])
        cores.update(found[3])
    counts.update(learned_library_sampled=dict(learn_counts), learned_library_donors=len(donors))
    return keys, cores, counts


def eligible_groups(train, signature, historic_ids, old_keys, old_cores, np60_ids, np60_sources):
    grouped, metadata, matched = defaultdict(list), {}, set()
    census = Counter()
    columns = list(META_COLUMNS) + ['ionization_mode', 'collision_energy_orig', 'collision_energy_orig_units']
    for offset, rows in batches(train, columns, allowed=('riken',)):
        for index, row in rows:
            if analyzer(row['instrument_type']) != 'FT':
                continue
            found = signature(row['normalized_smiles'])
            if found is None:
                census['unresolved_chemistry_scans'] += 1
                continue
            key, raw, identity, cores = found
            alias = code_hash('library-riken-replication/' + identity)[:20]
            if alias in historic_ids:
                if describe(row['normalized_smiles'])[0] != identity:
                    raise ValueError('Candidate and recovered historical RIKEN identity conventions differ')
                matched.add(alias)
                old_keys.update((key, raw, row['inchikey14']))
                old_cores.update(cores)
            mass = row['precursor_mz']
            if (row['adduct'] != ADDUCT or norm(row['ionization_mode']) != 'positive'
                    or mass is None or not isfinite(mass)):
                continue
            census['physical_metadata_scans'] += 1
            at = offset + index
            grouped[key].append((at, row['instrument_type'], str(row['collision_energy_orig']),
                                 str(row['collision_energy_orig_units'])))
            if key not in metadata:
                metadata[key] = [set(), set(), row['normalized_smiles']]
            metadata[key][0].update((key, raw, row['inchikey14']))
            metadata[key][1].update(cores)
    if matched != historic_ids:
        raise ValueError('Official train metadata did not reconstruct every old RIKEN619 identity')
    groups = []
    for key, scans in grouped.items():
        identifiers, cores, truth = metadata[key]
        in_np60 = any('m_' + code_hash(f'{NP60_ALIAS_SEED}/{source}/{value}')[:12] in np60_ids
                      for source in np60_sources for value in identifiers if value)
        if not cores or identifiers & old_keys or cores & old_cores or in_np60:
            census['excluded_identity_or_scaffold'] += 1
            continue
        groups.append((code_hash(f'{PANEL_SEED}/{scans[0][0]}'), sorted(scans), identifiers, cores, truth))
    groups.sort(key=lambda v: v[:2])
    census['remaining_identity_groups'] = len(groups)
    return groups, dict(census)


def pick_distinct(inputs, original_path, groups, secret):
    schema = pq.read_schema(mounted(inputs, COMPETITION, 'test.parquet')).remove_metadata()
    schema = pa.schema([schema.field(name) for name in ('molecule_id', 'spectrum_id', *FIELDS)])
    projected = groups[:PROJECTION_LIMIT]
    offsets = {row[0] for _, scans, _, _, _ in projected for row in scans}
    train = pq.ParquetFile(original_path)
    spectra = read_spectra(train, offsets, [*FIELDS, 'ingest_lib'])
    blind, labels, seen_keys, seen_cores = [], [], set(), set()
    for _, scans, keys, cores, truth in projected:
        if keys & seen_keys or cores & seen_cores:
            continue
        strata = defaultdict(list)
        for offset, instrument, energy, units in scans:
            row = spectra[offset]
            if (row['ingest_lib'] != 'riken' or row['adduct'] != ADDUCT or norm(row['ionization_mode']) != 'positive'
                    or row['instrument_type'] != instrument or str(row['collision_energy_orig']) != energy
                    or str(row['collision_energy_orig_units']) != units):
                raise ValueError('The bound RIKEN acquisition differs from its metadata')
            spectrum = peaks(row, True)
            if spectrum is not None:
                strata[instrument, energy, units].append((offset, spectrum))
        shortlisted = []
        if strata:
            for index in range(max(map(len, strata.values()))):
                for _, candidates in sorted(strata.items()):
                    if len(shortlisted) == 3:
                        break
                    if index < len(candidates):
                        offset, spectrum = candidates[index]
                        if not any(copy(spectrum, earlier) for _, earlier in shortlisted):
                            shortlisted.append((offset, spectrum))
                if len(shortlisted) == 3:
                    break
        if len(shortlisted) < 2:
            continue
        alias = opaque(secret, 'm', scans[0][0])
        for offset, _ in shortlisted:
            blind.append(dict(molecule_id=alias, spectrum_id=opaque(secret, 's', offset),
                              **{field: 'positive' if field == 'ionization_mode' else spectra[offset][field]
                                 for field in FIELDS}))
        labels.append(dict(molecule_id=alias, truth_smiles=truth,
                           scaffold_component=opaque(secret, 'g', '|'.join(sorted(cores)))))
        seen_keys.update(keys)
        seen_cores.update(cores)
        if len(labels) == CASE_LIMIT:
            break
    blind.sort(key=lambda row: (row['molecule_id'], row['spectrum_id']))
    labels.sort(key=lambda row: row['molecule_id'])
    if len({r['spectrum_id'] for r in blind}) != len(blind) or len({r['molecule_id'] for r in labels}) != len(labels):
        raise ValueError('Frozen prospective aliases are not unique')
    return blind, labels, schema


def run(mode, config, secret, inputs, out):
    RDLogger.DisableLog('rdApp.*')
    historic, old80, profiles, compact, learned_count = (config[k] for k in
          ('historic', 'old80', 'profiles', 'compact', 'learned_count'))
    train_path = checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA)
    train = pq.ParquetFile(train_path)
    hist_ref, hist_file, hist_pin = historic
    historic_ids = set(json.loads(checked(mounted(inputs, hist_ref, hist_file), hist_pin).read_bytes()))
    old_ref, old_file, old_pin = old80
    old80_ids = set(json.loads(checked(mounted(inputs, old_ref, old_file), old_pin).read_bytes())['roster'])
    if len(historic_ids) != 619 or len(old80_ids) != 80 or not old80_ids <= historic_ids:
        raise ValueError('Pinned historical RIKEN masks differ or the old80 is outside old619')
    signature = signature_factory()
    old_keys, old_cores, counts = deny_development(inputs, train, profiles, signature, learned_count, compact)
    np60_ids, np60_sources, np60_cores = prior_np60(inputs, config['np60'])
    class1_keys, class1_cores = prior_class1(train_path, config['class1'], signature)
    counts.update(np60=len(np60_ids), class1=config['class1'][0])
    groups, census = eligible_groups(train, signature, historic_ids, old_keys | class1_keys,
                                    old_cores | np60_cores | class1_cores, np60_ids, np60_sources)
    blind, labels, schema = pick_distinct(inputs, train_path, groups, secret) if groups else ([], [], None)
    shape = dict(cases=len(labels), scans=len(blind), paired=len(labels))
    report = dict(status='CAPACITY', policy=POLICY, train_sha256=TRAIN_SHA, old_619=len(historic_ids),
                  old_80=len(old80_ids), exclusions=counts, source_holdout=list(SOURCE_MASK),
                  census=census, projection_limit=PROJECTION_LIMIT, projected_groups=min(len(groups), PROJECTION_LIMIT),
                  **shape, labels_exported=False, competition_submission=False)
    if len(labels) == CASE_LIMIT:
        with TemporaryDirectory(dir=out) as folder:
            work = Path(folder)
            pq.write_table(pa.Table.from_pylist(blind, schema=schema), work / 'test.parquet', compression='zstd')
            with (work / 'sample_submission.csv').open('w', newline='') as handle:
                writer = csv.writer(handle, lineterminator='\n')
                writer.writerow(('molecule_id', 'smiles'))
                writer.writerows((row['molecule_id'], 'CCO') for row in labels)
            hashes = {path.name: digest(path) for path in work.iterdir()}
            report.update(status='BRIDGED', input_fields=schema.names, output_sha256=hashes,
                          roster_sha256=code_hash(''.join(row['molecule_id'] + '\n' for row in labels)),
                          namespace_commitment=sha256(secret).hexdigest())
            if mode == 'blind':
                for path in work.iterdir():
                    path.replace(out / path.name)
            else:
                ref, pin = config['blind']
                sealed = checked(mounted(inputs, ref, 'acquisition_bridge_seal.json'), pin)
                if json.loads(sealed.read_bytes()) != report:
                    raise ValueError('Detached curator did not reproduce the exact anonymous bridge')
                label_path = out / 'prospective_score_labels.json'
                label_path.write_text(json.dumps(labels, ensure_ascii=False, allow_nan=False) + '\n')
                report.update(status='LABELS_SEALED', labels_exported=True, label_sha256=digest(label_path))
    name = 'acquisition_bridge_seal.json' if mode == 'blind' else 'prospective_labels_seal.json'
    (out / name).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def freeze_config():
    def read(name):
        return json.loads((REFS / f'075-{name}.json').read_bytes())

    profiles = {}

    def add(name, ref, filename, pin, rows, fmt, field):
        profiles[name] = (ref, filename, pin, rows, fmt, field)

    mb = read('0511-mb110-native-top5-2026-11-28')
    manifest = mb['manifest']
    if mb['cpu_status'] != 'COMPLETE' or manifest['molecule_count'] != 110:
        raise ValueError('Expected the independently scored MB110 panel receipt')
    add('mb110', manifest['source'], 'labels.parquet', manifest['original_inputs']['labels.parquet'],
        manifest['molecule_count'], 'parquet', 'truth_smiles')
    whuf = read('pure-isolate-whuf0304-2026-11-28')['stages']['source']
    if whuf['status'] != 'COMPLETE' or not whuf['receipt']['full_author_map_available']:
        raise ValueError('Expected the full WHUF author mapping')
    add('whuf', whuf['ref'], 'pure_isolate_bindings.json', whuf['receipt']['bindings_sha256'],
        whuf['receipt']['retained_positive_single_file_scans'], 'json', 'smiles')
    add('e18057', 'jiyujia/enveda-075-e180-nonprotonated-select/2', 'labels.parquet',
        'd6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552', 57, 'parquet', 'truth_smiles')

    np60 = read('0511-np60-native-top5-2026-11-28')
    rows = sorted((r['molecule_id'], r['source'], r['scaffold']) for r in np60['result']['per_query'])
    sources = {source: sum(x[1] == source for x in rows) for source in sorted({x[1] for x in rows})}
    if np60['cpu_status'] != 'COMPLETE' or len(rows) != 60 or len(sources) != 3:
        raise ValueError('Expected the original NP60 independent score projection')
    population = (np60['cpu_notebook'], 'np60_koushik_metrics.json',
                  sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest(),
                  np60['result']['labels_sha256'], sources)
    class1 = read('0511-class1-guard-2026-11-28')['manifest']
    if class1['source'] != 'enveda-np-examples/timsTOF' or class1['molecule_count'] != 48:
        raise ValueError('Expected the original Class1 acquisition manifest')
    class1_spec = (class1['molecule_count'], class1['salt'], class1['output_sha256']['sample_submission.csv'],
                   class1['original_query_counts'])

    e180 = read('e180121-catalog-pool-2026-11-28')
    add('e180121', e180['scorer'], 'e180121_score_only_labels.json',
        e180['label_seal']['label_sha256'], 121, 'json', 'smiles')
    e18096 = read('timstof-np-v2-e18096-2026-11-30')
    filename = 'e180_fresh_d3_panel.parquet'
    e18096_files = e18096['qualification_seal']['audit']['source_hashes']
    add('e18096', 'jiyujia/enveda-075b-e180-d3-fresh-panel/1', filename,
        e18096_files[filename], 96, 'parquet', 'selected_compact_row')

    casmi = read('casmi2022-holdout-assets-2026-11-29')['verified_assets']['labels']
    filename = 'casmi2022_holdout_labels.csv'
    add('casmi2022', casmi['ref'], filename,
        casmi['manifest']['outputs'][filename]['sha256'], 177, 'csv', 'truth_smiles')
    np234 = read('np234-transfer-freeze-2026-11-28')
    add('np234', np234['labels'], 'np234_transfer_labels.json', np234['labels_seal']['labels_sha256'],
        np234['labels_seal']['identities'], 'json', 'smiles')
    native = read('native-head-training-roster-2026-11-29')['verified']['labels']
    filename = 'native_head_training_labels.json'
    add('native_head', native['ref'], filename, native['seal']['outputs'][filename]['sha256'],
        native['seal']['cases'], 'json', 'truth_smiles')

    riken = read('riken-library-replication-2026-11-28')
    old80 = read('riken-pc-guard-identity-audit-2026-11-29')
    learned = read('library-learned-peak-pairs-schema-repair-2026-11-30')['stages']['prep-blind']
    parent = riken['result']
    if len(parent['per_query']) != 619 or old80['audit']['cases'] != 80:
        raise ValueError('Frozen historic RIKEN cohorts have unexpected coverage')
    if (learned['status'] != 'VERIFIED' or learned['output']['coverage']['usable'] != 1335
            or learned['output']['source_sha256'] != TRAIN_SHA):
        raise ValueError('Frozen learned-library holdout receipt differs')
    filename = 'riken_pc_guard_roster.json'
    return dict(historic=(riken['kernel'], 'riken_replication_blind.json', parent['blind_sha256']),
                old80=(old80['kernel'], filename, old80['audit']['output_sha256'][filename]),
                learned_count=learned['output']['coverage']['sampled'], profiles=profiles, np60=population, class1=class1_spec,
                compact=('aryanawasthiteykik/casmi26-e180-not-in-train/2', 'e180_not_in_train.parquet',
                         e180['label_seal']['compact_sha256']))


def build(out, mode, secret_path, pin=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    config = freeze_config()
    if mode == 'blind':
        secret = secrets.token_hex(32)
    else:
        import re
        secret = secret_path.read_text().strip()
        if not re.fullmatch('[a-f0-9]{64}', secret) or not re.fullmatch('[a-f0-9]{64}', pin or ''):
            raise ValueError('Detached label reconstruction requires the original commitment and exact bridge pin')
        config['blind'] = f'jiyujia/{SLUG}-blind/1', pin

    peak_source = SUPPORT / 'learned_peak_pairs.py'
    peak = run_path(str(peak_source))
    peak_constants = ('SEED', 'FIT_QUERY', 'HELD_QUERY', 'MAX_QUERY', 'ADDUCTS', 'META_COLUMNS')
    peak_names = ('code_hash', 'chemistry_factory', 'channel', 'is_ft', 'query_roster', 'batches')
    parts = [functions(SUPPORT / 'run.py', ('norm',)).rstrip('\n'),
             *(functions(peak_source, (name,)).rstrip('\n') for name in peak_names)]
    selection = '\n\n'.join(parts)
    selection_proof = '\n'.join([repr(tuple((key, peak[key]) for key in peak_constants)), *parts])
    if sha256(selection_proof.encode()).hexdigest() != LEARNED_SELECTION_SHA:
        raise ValueError('The learned-library selection no longer matches the exact verified stage')
    historical = ast.parse((SUPPORT / 'run.py').read_text())
    legacy_constants = ('COL', 'NEUTRAL_SHIFT', 'QUERY_INSTRUMENT', 'QUERY_LIBRARY')
    constants = {item.targets[0].id: ast.literal_eval(item.value) for item in historical.body
                 if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
                 and item.targets[0].id in legacy_constants}
    constants.update({key: globals()[key] for key in ('TRAIN_SHA', 'COMPETITION', 'ADDUCT', 'SOURCE_MASK',
                    'CASE_LIMIT', 'PROJECTION_LIMIT', 'FIELDS', 'POLICY', 'PANEL_SEED', 'NP60_ALIAS_SEED')})
    constants.update({key: peak[key] for key in peak_constants})
    header = """import csv,hmac,json,subprocess,sys
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import file_digest,sha256
from io import StringIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')"""
    runtime = '\n\n'.join((
        header, common['METRIC_BOOTSTRAP'], 'from rdkit import Chem,RDLogger\nfrom rdkit.Chem import rdMolDescriptors\n'
        'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
        '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked', 'opaque', 'read_spectra')),
        functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
        functions(SUPPORT / 'run.py', ('describe', 'queries', 'peaks', 'dot', 'copy')),
        functions(SUPPORT / 'replicate.py', ('analyzer',)),
        selection,
        functions(Path(__file__), ('signature_factory', 'structures', 'prior_np60', 'prior_class1', 'deny_development',
                                   'eligible_groups', 'pick_distinct', 'run')),
        f'run({mode!r},{config!r},bytes.fromhex({secret!r}),inputs,out)',
    )) + '\n'
    slug = f'{SLUG}-{mode}'
    compile(runtime, slug, 'exec')
    sources = [config['historic'][0], config['old80'][0], config['np60'][0]]
    sources.extend(spec[0] for spec in config['profiles'].values() if spec[0])
    if mode == 'labels':
        sources.append(config['blind'][0])
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[COMPETITION], kernel_sources=sources,
                dataset_sources=[common['WHEEL'] + '/1', config['compact'][0]], docker_image=common['IMAGE'])
    receipt = write_package(out, meta, runtime.encode(), dict(
        mode=mode, device='CPU', max_cases=CASE_LIMIT, namespace_commitment=sha256(bytes.fromhex(secret)).hexdigest(),
        generation_only=True, archives_ready=False))
    out.chmod(0o700)
    (out / 'run.py').chmod(0o600)
    if mode == 'blind':
        with open(secret_path, 'x', opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            stream.write(secret + '\n')
    return receipt


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--mode', choices=('blind', 'labels'), default='blind')
    cli.add_argument('--secret-path', type=Path, required=True)
    cli.add_argument('--pin')
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
