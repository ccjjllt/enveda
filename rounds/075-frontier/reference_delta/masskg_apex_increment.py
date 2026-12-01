"""Audit the MassKG measured standards against both v80 APEX banks and RIKEN64."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import masskg_author_standard_census as author

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'source_rank_fusion'))
import riken64_cross_adduct_reference as panel
from pluskal_v80_acquisition_archive import write_package


SLUG = 'enveda-075-masskg-apex-increment'
BLIND_VERSION = 2
REF = f'{author.OWNER}/{SLUG}/{BLIND_VERSION}'
AUDIT_SEAL = 'masskg_apex_increment_seal.json'
EVIDENCE_FILE = 'masskg_apex_increment_hypotheses.json'
SCORE = 'masskg_apex_increment_score.json'
AUTHOR_REF = f'{author.OWNER}/{author.FETCH}/1'
ARMS = ('real', 'shifted')
GROUPS = ('any_reference', 'outside_stock', 'apex_new_reference', 'outside_both')
METHOD = (
    'Match the author standard spectra to the exact APEX A and B bytes by the RDKit competition identity, '
    'explicit same adduct and polarity, and measured author precursor within 10 ppm. Record compatible rows '
    'with unresolved ion separately. Exclude NIST-tagged and APEX B CASMI subset spectra. Compare exact, '
    'precision, projected and near duplicates after restoring raw intensity for APEX A. Then screen the exact '
    'protonated RIKEN64 roster without labels. Remove author references matching any receiving query in '
    'product or neutral-loss peak space. Compare .72 cosine with four matched fragments for the same '
    'novel-identity pool using real or deterministically shifted query fragments. Keep the original candidate count '
    'and assess replacing only the final slot with the best missing identity in the detached grade. '
    'Absence from these banks and no detected peak copy do not prove independent original vendor frames.'
)


def standards(author_pin, identify):
    seal_file = find(AUTHOR_REF, AUTHOR_RECEIPT, author_pin)
    seal = json.loads(seal_file.read_text())
    if (seal['status'], seal['article'], seal['license'], seal['competition_submission']) != (
        'verified_masskg_author_standards', ARTICLE, LICENSE, False
    ):
        raise ValueError('Unexpected MassKG author seal')
    for name, (size, md5_hash) in ASSETS.items():
        path = seal_file.with_name(name)
        evidence = seal['files'][name]
        if path.stat().st_size != size or evidence['md5'] != md5_hash or digest(path) != evidence['sha256']:
            raise ValueError(f'Changed verified author data {name}')
    records, _, _, stats = author_spectra(seal_file.parent, seal, identify)
    if Counter(row['polarity'] for row in records) != {'positive': 310, 'negative': 312}:
        raise ValueError('Unexpected usable MassKG roster')
    if any(not row['identity'] or not row['adduct'].endswith('+' if row['polarity'] == 'positive' else '-')
           for row in records):
        raise ValueError('Unexpected author identity or polarity')
    return records, {name: data['counts']['records'] for name, data in stats.items()}


def apex_rows(index, identify, records):
    ref, file, smiles_field, meta_pin = LIBRARIES[index]
    path = find(ref, file, meta_pin)
    table = pq.ParquetFile(path)
    schema = set(table.schema_arrow.names)
    source_field = ('source_library', 'source')[index]
    fields = ['precursor_mz', smiles_field, 'adduct', source_field]
    mode_field = next((f for f in ('ion_mode', 'ionization_mode') if f in schema), None)
    if mode_field:
        fields.append(mode_field)
    if index:
        fields.append('is_casmi_subset')
    if not set(fields) <= schema or not table.metadata.num_rows:
        raise ValueError(f'Changed APEX metadata schema: {ref}')

    order = sorted(range(len(records)), key=lambda i: records[i]['precursor'])
    masses = np.array([records[i]['precursor'] for i in order])
    mapping, offset = {}, 0
    counts = Counter(library_rows=table.metadata.num_rows)
    for batch in table.iter_batches(columns=fields, batch_size=8192):
        precursor = np.asarray(batch.column('precursor_mz').to_numpy(zero_copy_only=False), dtype=float)
        lo, hi = windows(precursor, masses)
        selected = np.flatnonzero(np.isfinite(precursor) & (hi > lo))
        for i, row in zip(selected, batch.take(selected).to_pylist(), strict=True):
            if 'nist' in str(row[source_field]).lower() or row.get('is_casmi_subset'):
                counts['excluded_tagged_rows'] += 1
                continue
            ion = adduct(row['adduct'])
            mode = str(row.get(mode_field, '')).strip().lower()
            polarity = 'positive' if mode in ('pos', 'p', '+', 'positive') else (
                'negative' if mode in ('neg', 'n', '-', 'negative') else None
            )
            if ion is None and polarity is None:
                # Keep these rows only as potential blockers, without claiming ion compatibility.
                supports = order[lo[i]:hi[i]]
            else:
                supports = [j for j in order[lo[i]:hi[i]] if (
                    (ion is None or records[j]['adduct'] == ion)
                    and (polarity is None or records[j]['polarity'] == polarity)
                )]
            if not supports or not row[smiles_field]:
                continue
            key = identify(row[smiles_field])
            targets = [j for j in supports if key == records[j]['identity']]
            if targets:
                mapping[offset + int(i)] = (float(precursor[i]), ion, targets)
        offset += len(batch)
    if offset != table.metadata.num_rows:
        raise ValueError(f'Incomplete APEX metadata traversal: {ref}')
    return ref, table, mapping, counts


def apex_overlap(index, identify, records):
    ref, table, mapping, counts = apex_rows(index, identify, records)
    ledger = defaultdict(set)
    for _, ion, targets in mapping.values():
        for j in targets:
            ledger[j].add('explicit_ion' if ion else 'unresolved_ion')
    counts['matched_apex_rows'] = len(mapping)

    if index == 0:
        apex_mz, apex_intensities = [np.load(find(ref, name, ARRAY_PINS[name]), mmap_mode='r')
                                     for name in ('ext_mz.npy', 'ext_in.npy')]
        if apex_mz.shape != apex_intensities.shape or apex_mz.shape != (table.metadata.num_rows, 128):
            raise ValueError('APEX A metadata and sqrt intensity arrays differ')
        projections = ((at, apex_mz[at], np.square(apex_intensities[at])) for at in mapping)
    else:
        def b_peaks():
            begin = 0
            order = np.array(sorted(mapping), dtype=np.int64)
            for group in range(table.num_row_groups):
                end = begin + table.metadata.row_group(group).num_rows
                lo, hi = np.searchsorted(order, (begin, end))
                if hi > lo:
                    selected = order[lo:hi]
                    rows = table.read_row_group(group, columns=['mzs', 'intensities']).take(selected - begin)
                    for at, row in zip(selected, rows.to_pylist(), strict=True):
                        yield int(at), row['mzs'], row['intensities']
                begin = end
        projections = b_peaks()

    observed = 0
    for at, fragment_mz, intensity in projections:
        mass, _, targets = mapping[at]
        pair = normalize(fragment_mz, intensity)
        for j in targets:
            category = match_type(records[j], pair, 'measured', mass)
            counts['peak_pair_' + category] += 1
            if category in COPY_TYPES:
                ledger[j].add('peak_copy')
        observed += 1
    if observed != len(mapping):
        raise ValueError(f'Incomplete APEX peak projection: {ref}')
    return ledger, dict(counts)


def overlap_summary(records, bank_a, bank_b):
    output = {}
    for polarity in ('positive', 'negative'):
        for ion in ['all', *sorted({r['adduct'] for r in records if r['polarity'] == polarity})]:
            ids = [i for i, r in enumerate(records) if r['polarity'] == polarity and ion in ('all', r['adduct'])]
            groups = {'masskg': ids}
            for name, ledger in (('apex_a', bank_a), ('apex_b', bank_b)):
                for flag in ('explicit_ion', 'unresolved_ion', 'peak_copy'):
                    groups[name + '_' + flag] = [i for i in ids if flag in ledger[i]]
            groups['any_apex_window'] = [i for i in ids if bank_a[i] or bank_b[i]]
            groups['no_apex_window'] = [i for i in ids if not (bank_a[i] or bank_b[i])]
            output[f'{polarity}/{ion}'] = {name: dict(spectra=len(group), identities=len({records[i]['identity'] for i in group}))
                                          for name, group in groups.items()}
    return output


def panel_evidence(records, bank_a, bank_b, stock, pre, post, spectra, identify):
    usable = []
    for i, row in enumerate(records):
        if row['adduct'] != H or 'peak_copy' in (bank_a[i] | bank_b[i]):
            continue
        peak = peaks(dict(zip(PEAKS, row['pair'], strict=True), precursor_mz=row['precursor']), False)
        if peak is not None:
            key = sha256(json.dumps(row['identity'], separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            usable.append((key, row['precursor'], peak, not (bank_a[i] or bank_b[i])))
    counts = Counter(usable_nonduplicate_masskg_h=len(usable))
    evidence = {}
    for mid, scans in spectra.items():
        slate = set(map(lambda s: identify_digest(identify, s), stock[mid]))
        archived_apex = set(map(lambda s: identify_digest(identify, s), [*pre[mid], *post[mid]]))
        if None in slate | archived_apex or len(slate) != len(stock[mid]):
            raise ValueError('A pinned ranked slate lacks a unique metric identity')
        flags = {key: set() for key in GROUPS}
        scores = {arm: {} for arm in ARMS}
        shift = .375 if int(sha256(mid.encode()).hexdigest()[-1], 16) % 2 else -.375
        for key, precursor, peak, new in usable:
            nearby = [(mass, spec) for mass, spec in scans if abs(mass - precursor) <= mass * PPM]
            if not nearby:
                continue
            if any(copy_in_either_view(peak, precursor, spec, mass) for mass, spec in nearby):
                counts['case_reference_peak_copy'] += 1
                continue
            flags['any_reference'].add(key)
            outside = key not in slate | archived_apex
            if outside:
                flags['outside_stock'].add(key)
            if new:
                flags['apex_new_reference'].add(key)
            if not (outside and new):
                continue
            flags['outside_both'].add(key)
            for _, spec in nearby:
                shifted = (spec[0] + shift, *spec[1:])
                for arm, view in zip(ARMS, (spec, shifted), strict=True):
                    cosine, matches = dot(view, peak)
                    if matches >= 4 and cosine >= .72:
                        scores[arm][key] = max(scores[arm].get(key, (0., 0)), (min(1., cosine), matches))
        evidence[mid] = dict(groups={group: sorted(values) for group, values in flags.items()},
                             orders={arm: sorted(ranks, key=lambda key: (-ranks[key][0], -ranks[key][1], key))
                                     for arm, ranks in scores.items()})
    counts.update({group + '_hypotheses': sum(len(row['groups'][group]) for row in evidence.values()) for group in GROUPS})
    counts.update({arm + '_cases': sum(bool(row['orders'][arm]) for row in evidence.values()) for arm in ARMS})
    return evidence, dict(counts)


def blind(config, author_pin):
    from rdkit import RDLogger

    verify_runtime()
    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob('prospective_score_labels.json')):
        raise ValueError('Detached labels entered the blind run')
    identify = identity_function()
    records, roster = standards(author_pin, identify)
    (bank_a, a_counts), (bank_b, b_counts) = [apex_overlap(i, identify, records) for i in range(2)]
    overlap = overlap_summary(records, bank_a, bank_b)
    print(json.dumps(dict(author_roster=roster, apex_overlap=overlap), allow_nan=False), flush=True)
    stock, pre, post, routes, stock_pin = frozen_stock(config)
    _, _, spectra = neutral_index(config, stock)
    evidence, panel_counts = panel_evidence(records, bank_a, bank_b, stock, pre, post, spectra, identify)
    result = dict(status='sealed', policy=METHOD, config=config, author_ref=AUTHOR_REF, author_sha256=author_pin,
                  author_roster=roster, exact_apex_assets=LIBRARIES, apex_array_pins=ARRAY_PINS,
                  apex_a_counts=a_counts, apex_b_counts=b_counts, apex_overlap=overlap,
                  cases=CASES, scans=SCANS, stock_sha256=stock_pin, panel_counts=panel_counts,
                  weak_library_without_apex_promotion=sum(route['eligible'] for route in routes.values()),
                  evidence_sha256=dump(out / EVIDENCE_FILE, evidence), no_labels=True,
                  raw_structures_exported=False, peak_arrays_exported=False, competition_submission=False)
    print(json.dumps(dict(seal_sha256=dump(out / AUDIT_SEAL, result), panel_counts=panel_counts), allow_nan=False), flush=True)


def grade(config, expected, blind_pin):
    verify_runtime()
    seal = json.loads(find(REF, AUDIT_SEAL, blind_pin).read_text())
    if (seal['status'], seal['config'], seal['cases'], seal['scans'], seal['no_labels'], seal['competition_submission']) != (
        'sealed', config, CASES, SCANS, True, False
    ):
        raise ValueError('Unexpected blind MassKG archive custody')
    rows = json.loads(find(REF, EVIDENCE_FILE, seal['evidence_sha256']).read_text())
    stock, _, _, routes, stock_pin = frozen_stock(config)
    labels, commitment = recover_source(inputs, read_bridge(inputs))
    proof = json.loads(find(expected['proof_ref'], TRUTH_PROOF, expected['proof_pin']).read_bytes())
    truth = {row['molecule_id']: row['truth_smiles'] for row in labels}
    if (commitment != expected['truth_pin'] or proof['roster_truth_sha256'] != commitment
            or proof['exact_unique_physical_scan_matches'] != SCANS or proof['labels_exported']
            or proof['role'] != 'source' or stock_pin != seal['stock_sha256']):
        raise ValueError('Independent RIKEN64 truth and pinned MassKG rosters differ')
    if rows.keys() != stock.keys() or truth.keys() != stock.keys():
        raise ValueError('Incomplete blind or detached roster')
    identify = identity_function()
    original, counts, reciprocal = [], Counter(), defaultdict(list)
    for mid, literal in truth.items():
        key = identify_digest(identify, literal)
        slate = [identify_digest(identify, item) for item in stock[mid]]
        if not key or None in slate or not 1 <= len(slate) <= 25 or len(set(slate)) != len(slate):
            raise ValueError('Unresolved identity in RIKEN64 detached score')
        rank = slate.index(key) + 1 if key in slate else 0
        original.append(rank)
        row = rows[mid]
        for group, values in row['groups'].items():
            if key in values:
                counts[group + '_truth'] += 1
                counts[group + '_truth_miss'] += not rank
                counts[group + '_weak_truth_miss'] += not rank and routes[mid]['eligible']
        for arm in ARMS:
            order = row['orders'][arm]
            if any(item not in row['groups']['outside_both'] for item in order):
                raise ValueError('A nominated structure is outside the sealed novel identity pool')
            insert = bool(order) and routes[mid]['eligible']
            changed = [*slate[:-1], order[0]] if insert else slate
            new_rank = changed.index(key) + 1 if key in changed else 0
            reciprocal[arm].append(1 / new_rank if new_rank else 0.)
            counts[arm + '_actions'] += insert
            counts[arm + '_top25_gain'] += not rank and bool(new_rank)
            counts[arm + '_top25_loss'] += bool(rank) and not new_rank
    mrr = fsum(1 / rank for rank in original if rank) / CASES
    cutoffs = [sum(0 < rank <= bound for rank in original) for bound in (1, 5, 25)]
    if cutoffs != expected['cutoffs'] or abs(mrr - expected['mrr25']) > 1e-12:
        raise ValueError('Unexpected RIKEN64 stock score in the detached verification')
    result = dict(status='audited', cases=CASES, scans=SCANS, policy=METHOD, blind_sha256=blind_pin,
                  detached_truth_sha256=commitment, stock_mrr25=mrr, stock_cutoffs=cutoffs, counts=dict(counts),
                  evaluated_mrr25={arm: fsum(reciprocal[arm]) / CASES for arm in ARMS},
                  competition_submission=False, individual_label_rows_exported=False)
    print(json.dumps(dict(result, result_sha256=dump(out / SCORE, result)), allow_nan=False), flush=True)


def build(stage, out, blind_pin=None):
    refs = HERE.parents[2] / 'data/references'
    author_report = json.loads((refs / '075-masskg-author-standards-2026-11-30.json').read_text())
    if (author_report['ref'], author_report['status'], author_report['kaggle_status']) != (
        AUTHOR_REF, 'VERIFIED_AUTHOR_STANDARDS', 'COMPLETE'
    ):
        raise ValueError('Missing exact author download receipt')
    with TemporaryDirectory() as folder:
        base = Path(folder) / 'base'
        panel.build(stage, base, blind_pin)
        src = (base / 'run.py').read_text()
        meta = json.loads((base / 'kernel-metadata.json').read_text())
    constants = {name: globals()[name] for name in ('REF', 'AUDIT_SEAL', 'EVIDENCE_FILE', 'SCORE', 'AUTHOR_REF',
                                                    'ARMS', 'GROUPS', 'METHOD')}
    if stage == 'blind':
        src, invocation = src.rsplit('\npreparation(', 1)
        config, = (ast.literal_eval(arg) for arg in ast.parse('preparation(' + invocation).body[0].value.args)
        assignments = ast.parse((HERE / 'zenotof_apex.py').read_text()).body
        pins, = (ast.literal_eval(node.value) for node in assignments if isinstance(node, ast.Assign)
                 and any(isinstance(name, ast.Name) and name.id == 'PINS' for name in node.targets))
        constants['ARRAY_PINS'] = {name: pins[name] for name in ('ext_mz.npy', 'ext_in.npy')}
        constants.update({name: getattr(author, name) for name in ('ARTICLE', 'LICENSE', 'ASSETS', 'AUTHOR_RECEIPT',
                                                                   'MEMBERS', 'COPY_TYPES')})
        src += '\nfrom zipfile import ZipFile\n'
        blocks = ('KEY = ' + repr(author.KEY), 'NUMBER = ' + repr(author.NUMBER),
                  'IONS = ' + repr(panel.IONS | author.IONS),
                  *map(getsource, (author.key_name, author.label_value, author.read_msp, author.structures, author.author_spectra)),
                  panel.functions(HERE.parent / 'e180_holdout/curate.py', ('normalize', 'near_peaks', 'near_duplicate')),
                  panel.functions(HERE.parent / 'library_support/iqamdb_training_peak_delta.py', ('match_type',)),
                  *map(getsource, (standards, apex_rows, apex_overlap, overlap_summary, panel_evidence, blind)),
                  f'blind({config!r}, {author_report["aggregate_sha256"]!r})')
        meta['kernel_sources'] = [config['archive_ref'], config['bridge_ref'], AUTHOR_REF]
        meta['competition_sources'] = []
        outputs, slug = [AUDIT_SEAL, EVIDENCE_FILE], SLUG
    else:
        src, invocation = src.rsplit('\ngrading(', 1)
        config, expected, _ = (ast.literal_eval(arg) for arg in ast.parse('grading(' + invocation).body[0].value.args)
        blocks = (getsource(grade), f'grade({config!r}, {expected!r}, {blind_pin!r})')
        meta['kernel_sources'] = [REF if ref == panel.BLIND_REF else ref for ref in meta['kernel_sources']]
        outputs, slug = [SCORE], SLUG + '-score'
    code = '\n\n'.join((src, '\n'.join(f'{k} = {v!r}' for k, v in constants.items()), *blocks)) + '\n'
    compile(code, 'run.py', 'exec')
    return write_package(out, dict(meta, id=f'{author.OWNER}/{slug}', title=slug), code.encode(),
                         dict(outputs=outputs, device='CPU', detached_truth=stage == 'grade', timeout_seconds=3600),
                         version=BLIND_VERSION if stage == 'blind' else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
