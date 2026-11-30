"""Build the isolated Kaggle sodium source-holdout assay for the public MSG bank."""

from argparse import ArgumentParser
from ast import FunctionDef, get_source_segment, parse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import harmonized_msg_peaks as public
import learned_peak_pairs as base


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = 'enveda-075-harmonized-msg-sodium'
ADDUCT = '[M+Na]+'
NEUTRAL_SHIFT = {ADDUCT: -22.989218}
PANEL_SEED = 'msg-sodium/source-held/2026-11-30/v1'
CASE_LIMIT = 480
REFERENCE_BUDGET = 8
PREPARED = 'msg_sodium_projection.json'
PREP_SEAL = 'msg_sodium_projection_seal.json'
PREDICTIONS = 'msg_sodium_predictions.json'
BLIND_SEAL = 'msg_sodium_predictions_seal.json'
SCORE = 'msg_sodium_score.json'
SCOPE = ('Sodium-adduct FT queries held out by source from GNPS, MoNA, MassBank, MSDIAL and Spectraverse. '
         'Deterministic identity-deduplicated source cohorts assigned to the existing generic scaffold '
         'holdout bucket. Old non-FT plus strict FT and MSG expansion share eight references per identity '
         'and 25 candidate identities. The primary real arm is independent of donor selection. The paired '
         'real and wrong views use the same reference pool after near-copy removal from both views. '
         'The old non-FT bank uses its original copy guard. The FT and MSG banks use the stricter core guard. '
         'A donor is a different identity and scaffold from the same source and instrument within 10 ppm. '
         'Chemical identities for grading are recovered only in the official-source CPU scorer.')


def select_groups(train, describe):
    fields = (*META_COLUMNS, 'ionization_mode')
    groups = defaultdict(dict)
    census = Counter()
    for start, rows in batches(train, fields, allowed=HELD_QUERY):
        for index, row in rows:
            observed = channel(row)
            if observed is None or norm(row['ionization_mode']) != 'positive':
                continue
            source, device = observed
            census[source] += 1
            info = describe(row['normalized_smiles'])
            mass = row['precursor_mz']
            if info is None or not info[2] or not neutral_window(info[4], mass):
                continue
            identity, scaffold = info[:2]
            offset = start + index
            order = code_hash(f'{PANEL_SEED}/acquisition/{offset}')
            group = groups[source].setdefault(identity, [])
            group.append((order, offset, mass, device, scaffold, identity))
            group.sort()
            del group[3:]
    return groups, census


def neutral_window(neutral_mass, mz):
    return abs(neutral_mass - mz - NEUTRAL_SHIFT[ADDUCT]) <= max(.003, neutral_mass * 1e-5)


def projected_scan(row, mass):
    mz, intensity = (np.asarray(row[name], dtype=np.float64) for name in SCANS_COLUMNS)
    if mz.ndim != 1 or intensity.shape != mz.shape:
        return {name: [] for name in SCANS_COLUMNS} | dict(precursor_mz=mass, adduct=ADDUCT)
    usable = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    return dict(zip(SCANS_COLUMNS, (mz[usable].tolist(), intensity[usable].tolist()), strict=True),
                precursor_mz=mass, adduct=ADDUCT)


def physical_groups(train, groups):
    offsets = {row[1] for source in groups.values() for group in source.values() for row in group}
    measured = fetch(train, offsets, SCANS_COLUMNS)
    eligible = defaultdict(list)
    for source, identities in groups.items():
        for shortlist in identities.values():
            for record in shortlist:
                _, offset, mass, _, _, _ = record
                scan = projected_scan(measured[offset], mass)
                if peaks(scan, True) is not None:
                    eligible[source].append((record, scan))
                    break
        eligible[source].sort(key=lambda item: item[0])
    return eligible


def select_queries(eligible):
    donors = defaultdict(list)
    for source, entries in eligible.items():
        for record, scan in entries:
            donors[source, record[3]].append((record, scan))
    for candidates in donors.values():
        candidates.sort(key=lambda item: (item[0][2], item[0][1]))
    centers = {group: [record[2] for record, _ in candidates] for group, candidates in donors.items()}

    queries = {}
    for source, entries in eligible.items():
        for (_, offset, mass, device, scaffold, identity), scan in entries[:CASE_LIMIT]:
            group = source, device
            lo = bisect_left(centers[group], mass * (1. - 1e-5))
            hi = bisect_right(centers[group], mass * (1. + 1e-5))
            matched = [(record, other) for record, other in donors[group][lo:hi]
                       if record[4] != scaffold and record[5] != identity]
            matched.sort(key=lambda item: (abs(item[0][2] - mass), item[0][1]))
            donor = next(((record[1], other) for record, other in matched
                          if not near_replica(peaks(scan, True), peaks(other, True))), None)
            alias = code_hash(f'{PANEL_SEED}/query/{offset}')[:24]
            queries[alias] = dict(source=source, device=device, offset=offset, scan=scan, donor=donor)
    return queries


def prepare(inputs, out):
    verify_runtime()
    train = pq.ParquetFile(source_train(inputs))
    describe = chemistry_factory()
    metadata, census = select_groups(train, describe)
    eligible = physical_groups(train, metadata)
    queries = select_queries(eligible)
    summary = {source: dict(ft_sodium_scans=census[source], grouped_identities=len(metadata[source]),
                           usable_identities=len(eligible[source]),
                           queries=sum(query['source'] == source for query in queries.values()),
                           paired=sum(query['source'] == source and query['donor'] is not None
                                      for query in queries.values())) for source in HELD_QUERY}
    row = dict(status='ready' if queries else 'no_usable_queries', scope=SCOPE, cohorts=summary,
               train_sha256=TRAIN_SHA, competition_submission=False, label_fields_exported=False)
    if queries:
        banks = [library_index(train, {key: query['scan'] for key, query in queries.items()},
                               'blind', describe, ft_blind=is_ft_bank) for is_ft_bank in (False, True)]
        masses = {offset: mass for bank, _ in banks for by_id in bank.values() for refs in by_id.values()
                  for _, offset, mass, _, _ in refs}
        measured = fetch(train, set(masses), SCANS_COLUMNS)
        measured = {offset: projected_scan(scan, masses[offset]) for offset, scan in measured.items()}
        for alias, query in queries.items():
            refs = defaultdict(list)
            for (bank, _), lane in zip(banks, ('old_non_ft', 'old_strict_ft'), strict=True):
                for identity, evidence in bank.get(alias, {}).items():
                    refs[identity].extend((f'{lane}/{offset}', measured[offset], lane)
                                          for _, offset, _, _, _ in evidence)
            query['baseline'] = refs
        row['banks'] = {lane: dict(bank[1]) for lane, bank in
                        zip(('old_non_ft', 'old_strict_ft'), banks, strict=True)}
        row['projection_sha256'] = emit(out / PREPARED, queries)
    publish(out, PREP_SEAL, row)


def public_sodium_bank(table, queries):
    ordered = sorted((query['scan']['precursor_mz'], alias) for alias, query in queries.items())
    masses = [row[0] for row in ordered]
    bank = defaultdict(lambda: defaultdict(list))
    describe = chemistry_factory()
    census = Counter()
    for batch in table.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            if row['adduct'] != ADDUCT or row['peak_count'] < 4:
                continue
            mass = row['precursor_mz']
            lo = bisect_left(masses, (mass - .002) / (1. + 1e-5))
            hi = bisect_right(masses, (mass + .002) / (1. - 1e-5))
            if lo == hi:
                continue
            info = describe(row['smiles'])
            scan = peaks(row, False)
            if info is None or not info[2] or scan is None:
                continue
            ref = row['source_id'], scan, 'msg'
            for center, alias in ordered[lo:hi]:
                if neutral_window(info[4], center):
                    bank[alias][info[0]].append(ref)
                    census['mass_eligible_query_reference_pairs'] += 1
    return bank, census


def ranked(scan, old, added):
    identities = []
    for identity in old.keys() | added.keys():
        refs = sorted((*old.get(identity, ()), *added.get(identity, ())), key=lambda row: row[0])[:REFERENCE_BUDGET]
        matches = [dot(scan, reference) for _, reference in refs]
        scores = [score for score, count in matches if count >= 4]
        if scores:
            identities.append((identity, max(scores)))
    return [identity for identity, _ in sorted(identities, key=lambda r: (-r[1], r[0]))[:MAX_ALTERNATIVES]]


def eligible_references(original, public, scans):
    old, added = defaultdict(list), defaultdict(list)
    for bank, result, cap in ((original, old, REFERENCE_BUDGET), (public, added, MAX_REFS)):
        for identity, refs in bank.items():
            seen = [ref for _, ref in old.get(identity, ())]
            ordered = sorted(refs, key=lambda row: code_hash(f'{PANEL_SEED}/reference/{row[0]}'))
            for ref_id, ref, lane in ordered:
                copy_test = copy if lane == 'old_non_ft' else near_replica
                if any(copy_test(query, ref) for query in scans) or any(near_replica(previous, ref) for previous in seen):
                    continue
                seen.append(ref)
                result[identity].append((code_hash(f'{PANEL_SEED}/reference/{ref_id}'), ref))
                if len(result[identity]) == cap:
                    break
    return old, added


def projection(inputs, spec):
    manifest_path = pin(kernel_file(inputs, spec['ref'], PREP_SEAL), spec['sha256'])
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest['status'] != 'ready' or manifest['scope'] != SCOPE or manifest['train_sha256'] != TRAIN_SHA
            or manifest['label_fields_exported'] or manifest['competition_submission']):
        raise ValueError('The sodium query projection was not sealed as label-free')
    queries = json.loads(pin(manifest_path.with_name(PREPARED), manifest['projection_sha256']).read_bytes())
    for source, details in manifest['cohorts'].items():
        rows = [q for q in queries.values() if q['source'] == source]
        if len(rows) != details['queries'] or sum(q['donor'] is not None for q in rows) != details['paired']:
            raise ValueError('The frozen source or paired count changed')
    return queries, manifest['cohorts']


def blind(inputs, out, specs, asset_metadata):
    verify_runtime()
    queries, cohorts = projection(inputs, specs['prep'])
    bank, census = public_sodium_bank(peak_asset(inputs, specs['asset'], asset_metadata), queries)
    orders = {}
    for alias, item in queries.items():
        real = peaks(item['scan'], True)
        if real is None:
            raise ValueError('Prepared sodium query peaks no longer reproduce')
        baseline = {key: [(ref, phen, lane) for ref, record, lane in rows
                          if (phen := peaks(record, False)) is not None]
                    for key, rows in item['baseline'].items()}
        added = bank.get(alias, {})
        primary_old, primary_msg = eligible_references(baseline, added, (real,))
        old = ranked(real, primary_old, {})
        row = dict(old=old, expanded=ranked(real, primary_old, primary_msg), empty_fill=old or ranked(real, {}, primary_msg))
        if item['donor'] is not None:
            wrong = peaks(item['donor'][1], True)
            if wrong is None or near_replica(real, wrong):
                raise ValueError('Prepared wrong sodium query does not meet the frozen match')
            shared_old, shared_msg = eligible_references(baseline, added, (real, wrong))
            row.update(paired_old_real=ranked(real, shared_old, {}), paired_old_wrong=ranked(wrong, shared_old, {}),
                       paired_expanded_real=ranked(real, shared_old, shared_msg),
                       paired_expanded_wrong=ranked(wrong, shared_old, shared_msg))
        orders[alias] = row
    publish(out, BLIND_SEAL, dict(status='sealed', specs=specs, cohorts=cohorts, census=dict(census), scope=SCOPE,
                                 prediction_sha256=emit(out / PREDICTIONS, orders),
                                 label_inputs=False, competition_submission=False))


def paired_increment(rows):
    groups = defaultdict(list)
    for row in rows:
        arms = ('paired_expanded_real', 'paired_old_real', 'paired_expanded_wrong', 'paired_old_wrong')
        real, real_old, wrong, wrong_old = (1. / row[arm] if row[arm] else 0. for arm in arms)
        groups[row['scaffold']].append(real - real_old - wrong + wrong_old)
    if not groups:
        return {'n': 0}
    delta = np.array([sum(group) for group in groups.values()])
    counts = np.array([len(group) for group in groups.values()])
    sample = np.random.default_rng(SEED).integers(0, len(groups), (2000, len(groups)))
    return dict(n=len(rows), delta_mrr25=float(delta.sum() / len(rows)),
                paired_scaffold_ci95=np.quantile(delta[sample].sum(1) / counts[sample].sum(1), (.025, .975)).tolist())


def grade(inputs, out, specs):
    verify_runtime()
    queries, cohorts = projection(inputs, specs['prep'])
    spec = specs['blind']
    path = pin(kernel_file(inputs, spec['ref'], BLIND_SEAL), spec['sha256'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['label_inputs'] or seal['cohorts'] != cohorts or seal['scope'] != SCOPE
            or seal['competition_submission'] or seal['specs'] != {k: v for k, v in specs.items() if k != 'blind'}):
        raise ValueError('Blind sodium score lineage or roles differ from the frozen manifest')
    orders = json.loads(pin(path.with_name(PREDICTIONS), seal['prediction_sha256']).read_bytes())
    if orders.keys() != queries.keys():
        raise ValueError('Predictions do not cover the fixed sodium query roster')
    train = pq.ParquetFile(source_train(inputs))
    offsets = {query['offset'] for query in queries.values()}
    offsets.update(query['donor'][0] for query in queries.values() if query['donor'] is not None)
    truth = fetch(train, offsets, META_COLUMNS)
    describe = chemistry_factory()
    scored = []
    for alias, query in queries.items():
        label = truth[query['offset']]
        info = describe(label['normalized_smiles'])
        source, device = query['source'], query['device']
        mass = query['scan']['precursor_mz']
        if (info is None or not info[2] or label['adduct'] != ADDUCT or channel(label) != (source, device)
                or label['precursor_mz'] != mass or not neutral_window(info[4], mass)
                or alias != code_hash(f"{PANEL_SEED}/query/{query['offset']}")[:24]):
            raise ValueError('Detached truth differs from the frozen sodium acquisition')
        primary = ('old', 'expanded', 'empty_fill')
        paired = ('paired_old_real', 'paired_old_wrong', 'paired_expanded_real', 'paired_expanded_wrong')
        expected = primary
        if query['donor'] is not None:
            donor_offset, donor_scan = query['donor']
            donor = truth[donor_offset]
            other = describe(donor['normalized_smiles'])
            if (other is None or not other[2] or other[0] == info[0] or other[1] == info[1]
                    or channel(donor) != (source, device) or donor['adduct'] != ADDUCT
                    or donor['precursor_mz'] != donor_scan['precursor_mz']
                    or abs(donor['precursor_mz'] - mass) > mass * 1.000001e-5):
                raise ValueError('Detached wrong sodium control differs from its exact acquisition')
            expected += paired
        row = orders[alias]
        if set(row) != set(expected) or any(len(v) > MAX_ALTERNATIVES or len(v) != len(set(v)) for v in row.values()):
            raise ValueError('A sodium rank arm changes the frozen final candidate budget')
        ranks = {arm: values.index(info[0]) + 1 if info[0] in values else 0 for arm, values in row.items()}
        scored.append(dict(source=source, scaffold=info[1], old_empty=not row['old'], **ranks))
    strata = {'all': scored, **{source: [r for r in scored if r['source'] == source] for source in HELD_QUERY}}
    results = {}
    for group, rows in strata.items():
        paired = [r for r in rows if 'paired_old_real' in r]
        results[group] = dict(primary={arm: metrics(rows, arm, 'old') for arm in ('old', 'expanded', 'empty_fill')},
                              primary_old_empty=sum(row['old_empty'] for row in rows),
                              paired=dict(real_gain=metrics(paired, 'paired_expanded_real', 'paired_old_real'),
                                          wrong_gain=metrics(paired, 'paired_expanded_wrong', 'paired_old_wrong'),
                                          expanded_real_vs_wrong=metrics(paired, 'paired_expanded_real', 'paired_expanded_wrong'),
                                          old_real_vs_wrong=metrics(paired, 'paired_old_real', 'paired_old_wrong'),
                                          real_minus_wrong_increment=paired_increment(paired)))
    publish(out, SCORE, dict(status='verified', scope=SCOPE, cohorts=cohorts, results=results,
                             blind_census=seal['census'], individual_rows_exported=False,
                             competition_submission=False))


def build(stage, out, prep_seal=None, blind_seal=None):
    names = {'prep': 'prepare', 'blind': 'blind', 'grade': 'grade'}
    pins = {'prep': (), 'blind': (prep_seal,), 'grade': (prep_seal, blind_seal)}[stage]
    if any(not re.fullmatch('[a-f0-9]{64}', value or '') for value in pins):
        raise ValueError('An exact preceding aggregate seal is required')
    receipt_path = HERE.parents[2] / 'data/references/075-qingyu-harmonized-msg-public-rebuild-2026-11-30.json'
    receipt = json.loads(receipt_path.read_bytes())
    asset = receipt['reference_asset']
    if (receipt['status'] != 'VERIFIED' or receipt['kaggle_status'] != 'COMPLETE'
            or receipt['ref'] != f'{OWNER}/enveda-075-harmonized-msg-peaks-assets/1'
            or asset['license'] != 'CC-BY-4.0' or asset['adducts'][ADDUCT] != 7351
            or asset['includes_gnps_records'] or asset['competition_inputs'] or asset['competition_submission']):
        raise ValueError('Expected the verified same-account public-only sodium peak asset')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    native = (HERE / 'run.py').read_text()
    matcher = [get_source_segment(native, node) for node in parse(native).body
               if isinstance(node, FunctionDef) and node.name in ('norm', 'peaks', 'dot', 'copy')]
    if len(matcher) != 4:
        raise ValueError('The existing spectral matching functions could not be extracted')
    constants = {name: globals()[name] for name in ('ADDUCT', 'NEUTRAL_SHIFT', 'PANEL_SEED', 'CASE_LIMIT',
                 'REFERENCE_BUDGET', 'PREPARED', 'PREP_SEAL', 'PREDICTIONS', 'BLIND_SEAL', 'SCORE', 'SCOPE')}
    constants.update({name: getattr(base, name) for name in ('TRAIN_SHA', 'COMPETITION', 'FIT_QUERY', 'HELD_QUERY',
                     'BANK_SOURCES', 'MAX_REFS', 'MAX_ALTERNATIVES', 'META_COLUMNS', 'SCANS_COLUMNS', 'SEED')})
    constants.update(ADDUCTS=(ADDUCT,), ASSET=public.ASSET, ASSET_SEAL=public.ASSET_SEAL,
                     FIELDS=public.public.FIELDS, RELEASE_SHA=asset['release_sha256'], RELEASE_MD5=asset['release_md5'],
                     SOURCE_COUNTS=asset['sources'], EXPECTED_ADDUCTS=asset['adducts'])
    specs = {'prep': dict(ref=f'{OWNER}/{SLUG}-prep/1', sha256=prep_seal),
             'asset': dict(ref=receipt['ref'], sha256=receipt['verified_seal_sha256'])}
    if stage == 'grade':
        specs['blind'] = dict(ref=f'{OWNER}/{SLUG}-blind/1', sha256=blind_seal)
    mounted_roles = {'prep': (), 'blind': ('prep', 'asset'), 'grade': ('prep', 'blind')}[stage]
    mounts = [specs[name]['ref'] for name in mounted_roles]
    shared = (base.file_sha, base.emit, base.pin, base.code_hash, base.chemistry_factory, base.kernel_file,
              public.verify_runtime, public.publish, public.near_replica, neutral_window)
    specific = {'prep': (base.channel, base.is_ft, base.batches, base.library_index, base.fetch, base.source_train,
                         select_groups, projected_scan, physical_groups, select_queries, prepare),
                'blind': (public.peak_asset, projection, public_sodium_bank, ranked, eligible_references, blind),
                'grade': (base.channel, base.is_ft, base.fetch, base.source_train, base.metrics, projection,
                          paired_increment, grade)}
    startup = ('import json, subprocess, sys\nfrom bisect import bisect_left, bisect_right\n'
               'from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom pathlib import Path\n'
               'import numpy as np\nimport pyarrow.parquet as pq\n'
               "inputs = Path('/kaggle/input')\nout = Path('/kaggle/working')")
    args = {'prep': '', 'blind': f', {specs!r}, {asset["metadata"]!r}', 'grade': f', {specs!r}'}[stage]
    source = '\n\n'.join((startup, common['METRIC_BOOTSTRAP'], 'from rdkit import Chem',
                           '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
                           *matcher, *map(getsource, (*shared, *specific[stage])), f'{names[stage]}(inputs, out{args})')) + '\n'
    slug = f'{SLUG}-{stage}'
    compile(source, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[] if stage == 'blind' else [base.COMPETITION],
                    dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{metadata["id"]}/1', mounts=mounts, stage=stage, packaged_only=True,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prep', 'blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prep-seal')
    cli.add_argument('--blind-seal')
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
