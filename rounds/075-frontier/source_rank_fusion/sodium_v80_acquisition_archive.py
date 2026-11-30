"""Package anonymous same-source sodium replay through the original masked v80."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys

from pc_guard_riken_stage import INPUT_COLUMNS, INPUT_FILES, prepare_book
from pluskal_v80_acquisition_archive import write_package
from production import BASE_SHA, META_SHA
from production_v80_c32_ce_guard import CUSTODY, pin_mounts
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SUPPORT = HERE.parent / 'library_support'
sys.path.insert(0, str(SUPPORT))
import harmonized_msg_sodium as sodium
import harmonized_msg_peaks as public
import learned_peak_pairs as base


OWNER = 'qingyu1232'
ARCHIVE_OWNERS = (OWNER, 'ccjjllt', 'zhuating')
ADDUCT = '[M+Na]+'
SEAL = 'acquisition_bridge_seal.json'
FIELDS = tuple(sorted(INPUT_COLUMNS - {'molecule_id', 'spectrum_id'}))
GROUPS = {
    'riken': (64, ('riken', 'nist')),
    'pluskal_ms2': (32, ('pluskal',)),
}
TRANSFER_SEED = 'v80-sodium-terminal/2026-11-30/v1'
POLICY = (
    'Run original v80 on the first lexicographically sorted frozen opaque sodium aliases per source. '
    'Use the bank-independent primary acquisition plus at most one same-identity same-device companion '
    'within 10 ppm with usable peaks and independent peak content, favor measured raw energy diversity '
    'then use a fixed row hash. Keep raw mass, device and collision-energy values/units. Keep public '
    'structure supply. Withhold the queried spectral source and copies from all reference paths. '
    'Do not read MSG or ranked outcomes when selecting the roster. No competition submission.'
)


def bridge_slug(source):
    return f'enveda-075-msg-sodium-{source.removesuffix("_ms2")}-bridge'


def archive_slug(source):
    return f'enveda-075-msg-sodium-{source.removesuffix("_ms2")}-v80-archive'


def prep_pin():
    path = REFS / '075-msg-sodium-prep-2026-11-30.json'
    receipt = json.loads(path.read_bytes())
    result = receipt['result']
    if (receipt['ref'] != f'{OWNER}/{sodium.SLUG}-prep/1'
            or receipt['status'] != 'VERIFIED_PROJECTION' or receipt['kaggle_status'] != 'COMPLETE'
            or result['status'] != 'ready' or result['scope'] != sodium.SCOPE
            or result['train_sha256'] != base.TRAIN_SHA or result['label_fields_exported']
            or result['competition_submission']
            or any(result['cohorts'][name]['queries'] < count for name, (count, _) in GROUPS.items())):
        raise ValueError('Expected the verified score-neutral same-account sodium projection')
    return dict(ref=receipt['ref'], sha256=receipt['aggregate_sha256'],
                projection_sha256=result['projection_sha256'])


def chosen_aliases(inputs, spec, source, count):
    queries, _ = projection(inputs, spec)
    selected = {alias: row for alias, row in sorted(queries.items()) if row['source'] == source}
    aliases = dict(list(selected.items())[:count])
    if (len(aliases) != count or len({row['offset'] for row in aliases.values()}) != count
            or any(len(alias) != 24 or alias != code_hash(f"{PANEL_SEED}/query/{row['offset']}")[:24]
                   for alias, row in aliases.items())):
        raise ValueError('Could not reproduce the fixed anonymous sodium anchor roster')
    return aliases


def bridge_spectra(train, aliases, source):
    from math import isfinite

    columns = tuple(dict.fromkeys((*FIELDS, 'ingest_lib', 'inchikey14')))
    rows = fetch(train, {query['offset'] for query in aliases.values()}, columns)
    anchors = {}
    for alias, query in aliases.items():
        row = rows[query['offset']]
        observed = (norm(row['ingest_lib']), norm(row['instrument_type']))
        key, mass = row['inchikey14'], row['precursor_mz']
        spec = peaks(row, True)
        if (row['ingest_lib'] != source or observed != (source, query['device']) or not is_ft(observed[1])
                or 'tims' in observed[1] or not key or row['adduct'] != ADDUCT or norm(row['ionization_mode']) != 'positive'
                or not isfinite(mass) or mass <= 40 or spec is None
                or projected_scan(row, mass) != query['scan']):
            raise ValueError('Exact anchor cannot be recovered from the official acquisition')
        anchors[alias] = (key, row, spec)
    if len({key for key, _, _ in anchors.values()}) != len(aliases):
        raise ValueError('Frozen sodium anchors unexpectedly share raw connectivity')

    energy_fields = ('collision_energy_orig_units', 'collision_energy_orig', 'collision_energy_ev')
    metadata = ('ingest_lib', 'inchikey14', 'instrument_type', 'precursor_mz', 'adduct',
                'ionization_mode', 'num_peaks', *energy_fields)
    by_key = {item[0]: alias for alias, item in anchors.items()}
    companions = defaultdict(list)
    for start, batch in batches(train, metadata, allowed=(source,)):
        for index, row in batch:
            alias = by_key.get(row['inchikey14'])
            if alias is None:
                continue
            offset = start + index
            fixed = anchors[alias][1]
            mass = fixed['precursor_mz']
            if (offset == aliases[alias]['offset'] or norm(row['instrument_type']) != norm(fixed['instrument_type'])
                    or norm(row['ionization_mode']) != 'positive' or abs(row['precursor_mz'] - mass) > mass * 1e-5):
                continue
            diverse = bool(row['collision_energy_orig'] is not None and row['collision_energy_orig_units']
                           and any(row[k] != fixed[k] for k in energy_fields))
            rank = (not diverse, code_hash(f'{TRANSFER_SEED}/companion/{offset}'), offset)
            candidates = companions[alias]
            candidates.append(rank)
            candidates.sort()
            del candidates[16:]

    offsets = {item[2] for values in companions.values() for item in values}
    acquired = fetch(train, offsets, columns) if offsets else {}
    scans = {}
    for alias, (key, anchor, original) in anchors.items():
        primary = aliases[alias]['offset']
        scans[alias] = [(primary, anchor)]
        for _, _, offset in companions[alias]:
            row = acquired[offset]
            spec = peaks(row, True)
            if (row['ingest_lib'] != source or row['inchikey14'] != key or row['adduct'] != ADDUCT
                    or norm(row['ionization_mode']) != 'positive'
                    or norm(row['instrument_type']) != norm(anchor['instrument_type'])
                    or abs(row['precursor_mz'] - anchor['precursor_mz']) > anchor['precursor_mz'] * 1e-5):
                raise ValueError('Companion acquisition metadata changed')
            if spec is not None and not near_replica(original, spec):
                scans[alias].append((offset, row))
                break
    return scans


def make_bridge(inputs, out, spec, source, count, blocked_sources):
    import csv
    import pyarrow as pa

    verify_runtime()
    aliases = chosen_aliases(inputs, spec, source, count)
    train = pq.ParquetFile(source_train(inputs))
    scans = bridge_spectra(train, aliases, source)
    schema = pa.schema([pa.field(name, pa.string()) for name in ('molecule_id', 'spectrum_id')]
                       + [train.schema_arrow.field(name) for name in FIELDS])
    rows, counts = [], Counter()
    for alias, acquisitions in scans.items():
        for offset, row in acquisitions:
            sid = 's_' + code_hash(f'{TRANSFER_SEED}/scan/{offset}')[:24]
            acquisition = {name: row[name] for name in FIELDS}
            acquisition['ionization_mode'] = 'positive'
            rows.append(dict(molecule_id='m_'+alias, spectrum_id=sid, **acquisition))
        counts[str(len(acquisitions))] += 1
    if len({row['spectrum_id'] for row in rows}) != len(rows):
        raise ValueError('Sodium acquisition aliases are not unique')
    test, sample = out / 'test.parquet', out / 'sample_submission.csv'
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), test, compression='zstd')
    with sample.open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('molecule_id', 'smiles'))
        writer.writerows(('m_'+alias, 'CCO') for alias in aliases)
    seal = dict(status='BRIDGED', source=source, adduct=ADDUCT, cases=count, scans=len(rows),
                per_identity_scan_count=dict(counts), source_holdout=list(blocked_sources),
                input_fields=schema.names, labels_exported=False, competition_submission=False,
                identity_audit_sha256=spec['sha256'], audited_queries_sha256=spec['projection_sha256'],
                train_sha256=TRAIN_SHA, policy=POLICY,
                output_sha256={path.name: file_sha(path) for path in (test, sample)})
    digest = emit(out / SEAL, seal)
    print(json.dumps(dict(seal_sha256=digest, **seal)), flush=True)


def runtime_parts():
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(FIELDS=FIELDS, SCANS_COLUMNS=base.SCANS_COLUMNS, ADDUCT=ADDUCT,
                     ADDUCTS=(ADDUCT,), TRANSFER_SEED=TRANSFER_SEED, SEAL=SEAL,
                     POLICY=POLICY, PREP_SEAL=sodium.PREP_SEAL, PREPARED=sodium.PREPARED, SCOPE=sodium.SCOPE,
                     PANEL_SEED=sodium.PANEL_SEED, TRAIN_SHA=base.TRAIN_SHA, COMPETITION=base.COMPETITION)
    code = ('import json, subprocess, sys\nfrom collections import Counter, defaultdict\n'
            'from hashlib import file_digest, sha256\nfrom pathlib import Path\n'
            'import numpy as np\nimport pyarrow.parquet as pq\ninputs = Path("/kaggle/input")\n'
            'out = Path("/kaggle/working")')
    matchers = functions(SUPPORT / 'run.py', ('norm', 'peaks', 'dot'))
    shared = tuple(map(getsource, (base.emit, base.file_sha, base.pin, base.code_hash, base.kernel_file,
                                  base.is_ft, base.fetch, base.source_train, public.verify_runtime,
                                  public.near_replica, sodium.projected_scan, sodium.projection, chosen_aliases)))
    return common, (code, common['METRIC_BOOTSTRAP'],
                    '\n'.join(f'{name} = {value!r}' for name, value in constants.items()), matchers, *shared)


def build_bridge(source, out, bridge_version=1):
    count, masked = GROUPS[source]
    spec = prep_pin()
    common, shared = runtime_parts()
    runtime = '\n\n'.join((*shared, getsource(base.batches), getsource(bridge_spectra), getsource(make_bridge),
                           f'make_bridge(inputs, out, {spec!r}, {source!r}, {count!r}, {masked!r})')) + '\n'
    slug = bridge_slug(source)
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[base.COMPETITION],
                kernel_sources=[spec['ref']], dataset_sources=[common['WHEEL']+'/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', source=source, cases=count,
                         labels_mounted=False, outputs=[SEAL, *sorted(INPUT_FILES)]), version=bridge_version)


def verified_bridge(source, path, expected):
    raw = path.read_bytes()
    seal = json.loads(raw)
    count, blocked = GROUPS[source]
    spec = prep_pin()
    if (sha256(raw).hexdigest() != expected or seal['status'] != 'BRIDGED' or seal['source'] != source
            or seal['adduct'] != ADDUCT or seal['cases'] != count or not count <= seal['scans'] <= 2*count
            or tuple(seal['source_holdout']) != blocked or seal['labels_exported'] or seal['competition_submission']
            or seal['identity_audit_sha256'] != spec['sha256'] or seal['audited_queries_sha256'] != spec['projection_sha256']
            or seal['policy'] != POLICY or seal['train_sha256'] != base.TRAIN_SHA
            or set(seal['output_sha256']) != INPUT_FILES or set(seal['input_fields']) != INPUT_COLUMNS
            or any(not re.fullmatch('[a-f0-9]{64}', pin) for pin in seal['output_sha256'].values())):
        raise ValueError('Unexpected exact sodium bridge seal')
    return seal


def build_archive(source, original, bridge_ref, bridge_seal, bridge_pin, out, owner=OWNER):
    slug = bridge_slug(source)
    if owner not in ARCHIVE_OWNERS or not re.fullmatch(rf'{OWNER}/{slug}/[1-9][0-9]*', bridge_ref):
        raise ValueError('Select an archive account and mount the exact verified sodium bridge')
    seal = verified_bridge(source, bridge_seal, bridge_pin)
    source_bytes = (original/'lb-0-511-casmi-v80.ipynb').read_bytes()
    metadata = (original/'kernel-metadata.json').read_bytes()
    if (sha256(source_bytes).hexdigest(), sha256(metadata).hexdigest()) != (BASE_SHA, META_SHA):
        raise ValueError('Published original v80 or T4 metadata differs')
    book = prepare_book(json.loads(source_bytes), bridge_pin, seal, bridge_slug=slug,
                        blocked_sources=GROUPS[source][1], expected_adduct=ADDUCT)
    payload = (json.dumps(book, ensure_ascii=False, separators=(',', ':'))+'\n').encode()
    meta = json.loads(metadata)
    if len(payload) >= 1_000_000 or meta['machine_shape'] != 'NvidiaTeslaT4' or not meta['enable_gpu'] or meta['enable_internet']:
        raise ValueError('Unexpected original v80 T4 payload')
    pin_mounts(meta, json.loads(CUSTODY.read_bytes())['catalog_observation'])
    meta.pop('id_no')
    slug = archive_slug(source)
    meta.update(id=f'{owner}/{slug}', title=slug, code_file='experiment.ipynb', is_private=True)
    meta['kernel_sources'].append(bridge_ref)
    return write_package(out, meta, payload, dict(device='NvidiaTeslaT4', source=source, cases=seal['cases'],
                         scans=seal['scans'], labels_mounted=False, bridge_ref=bridge_ref,
                         bridge_sha256=bridge_pin, outputs=['pc_guard_blind_seal.json', 'pc_guard_gpu_archive.json']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    for stage in ('bridge', 'archive'):
        parser = stages.add_parser(stage)
        parser.add_argument('--source', choices=GROUPS, required=True)
        parser.add_argument('--out', type=Path, required=True)
        if stage == 'bridge':
            parser.add_argument('--bridge-version', type=int, default=1)
        else:
            parser.add_argument('--owner', choices=ARCHIVE_OWNERS, default=OWNER)
            parser.add_argument('--original', type=Path, required=True)
            parser.add_argument('--bridge-ref', required=True)
            parser.add_argument('--bridge-seal', type=Path, required=True)
            parser.add_argument('--bridge-pin', required=True)
    args = vars(cli.parse_args())
    builder = {'bridge': build_bridge, 'archive': build_archive}[args.pop('stage')]
    print(json.dumps(builder(**args), allow_nan=False))
