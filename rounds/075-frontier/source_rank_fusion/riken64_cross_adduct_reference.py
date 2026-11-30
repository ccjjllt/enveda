"""Measure the available cross-adduct reference coverage on prospective RIKEN64."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

from harmonized_gnps_direct_coverage import LIBRARIES, adduct, find, number
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken64_v80_c41_route_choice import archive_mounted
import pc_guard_blind_score as original
import riken64_msg_truth_proof as truth
import riken_msg_prospective_v80_archive as prospective
import riken_v80_ft_terminal_transfer as ft


HERE = Path(__file__).resolve().parent
OWNER = 'zhuating'
SLUG = 'enveda-075-riken64-cross-adduct-ref'
BLIND_REF = f'{OWNER}/{SLUG}/1'
SEAL = 'riken64_cross_adduct_ref_seal.json'
EVIDENCE = 'riken64_cross_adduct_ref_blind_digests.json'
RESULT = 'riken64_cross_adduct_ref_coverage.json'
IONS = {'[M+H]+': 1.0072764666, '[M+Na]+': 22.9892207021}
PEAKS = ('ms2_mzs', 'ms2_normalized_intensities')
PPM = 1e-5
OLD = ('official_h', 'official_h_unknown_source', 'official_h_unknown_adduct',
       'msg_h', 'apex_a_h', 'apex_a_possible_h', 'apex_b_h', 'apex_b_possible_h')
ALTERNATE = ('official_na', 'msg_na', 'apex_a_na_metadata', 'apex_b_na_metadata')
QUALIFIERS = ('official_na_copy_or_unusable', 'msg_na_copy_or_unusable',
              'official_na_unknown_source')
UNKNOWN = frozenset(('', 'unknown', 'none', 'na', 'nan', 'n/a', 'other', 'unavailable', 'notspecified'))
POLICY = (
    'Measure count-only H-to-Na reference opportunity on exact prospective RIKEN64. Require pinned files, '
    'explicit H or Na where known, measured neutral masses within 10 ppm of a query scan, and exact normalized '
    'metric identity in the detached grade. RIKEN and NIST official acquisition sources are masked. '
    'Keep same-adduct reference metadata as conservative blockers even when peak or provenance evidence is incomplete. '
    'Each pinned APEX table is checked separately. APEX rows lacking ion metadata inside the protonated precursor '
    'window are possible blockers. Rule out alternate-adduct copies using both product peaks and precursor-relative '
    'peaks with no peak output. Official named alternate sources, published MassSpecGym alternate rows lacking a '
    'per-record study proof, and APEX alternate metadata are separate counts. Strong-library and APEX-guarded '
    'opportunity is shown separately. No retrieval score or submission is produced.'
)


def neutral_index(config, stock):
    query = find(config['bridge_ref'], 'test.parquet', config['query_pin'])
    bridge = json.loads(find(config['bridge_ref'], 'acquisition_bridge_seal.json', config['bridge_pin']).read_bytes())
    if ((bridge['cases'], bridge['scans'], bridge['labels_exported'], tuple(bridge['source_holdout']),
         bridge['output_sha256']['test.parquet']) != (CASES, SCANS, False, SOURCE_MASK, config['query_pin'])):
        raise ValueError('The exact unlabeled acquisition bridge changed')
    fields = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ionization_mode', *PEAKS]
    rows = pq.read_table(query, columns=fields).to_pylist()
    spectra, ids = defaultdict(list), set()
    for row in rows:
        precursor = number(row['precursor_mz'])
        if (precursor is None or row['adduct'] != H or row['ionization_mode'] != 'positive'
                or row['spectrum_id'] in ids or (spectrum := peaks(row, True)) is None):
            raise ValueError('A pinned query scan is no longer usable for the duplicate mask')
        ids.add(row['spectrum_id'])
        spectra[row['molecule_id']].append((precursor, spectrum))
    if len(rows) != SCANS or spectra.keys() != stock.keys() or any(not 2 <= len(v) <= 3 for v in spectra.values()):
        raise ValueError('The frozen query roster differs from stock')
    records = sorted((mass - IONS[H], mid, i) for mid, scans in spectra.items()
                     for i, (mass, _) in enumerate(scans))
    return records, np.array([entry[0] for entry in records]), spectra


def identify_digest(identify, smiles):
    identity = identify(smiles)
    if identity is None:
        return None
    return sha256(json.dumps(identity, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def copy_in_either_view(ref, mass, query, precursor):
    if near_replica(ref, query):
        return True
    relative_ref = (None, None, mass - ref[2][::-1], ref[3][::-1])
    relative_query = (None, None, precursor - query[2][::-1], query[3][::-1])
    value, aligned = dot(relative_ref, relative_query, True)
    return value >= .95 and aligned >= .70 * min(len(ref[2]), len(query[2]))


def windows(mass, query_neutral):
    return (np.searchsorted(query_neutral, mass / (1 + PPM), side='left'),
            np.searchsorted(query_neutral, mass / (1 - PPM), side='right'))


def selected_peaks(table, offsets):
    ordered = np.array(sorted(offsets), dtype=np.int64)
    start = 0
    for group in range(table.num_row_groups):
        stop = start + table.metadata.row_group(group).num_rows
        left, right = np.searchsorted(ordered, (start, stop))
        if left < right:
            selected = ordered[left:right]
            projected = table.read_row_group(group, columns=list(PEAKS)).take(selected - start)
            yield from zip(selected.tolist(), projected.to_pylist(), strict=True)
        start = stop
        if right == len(ordered):
            break


def references(table, library, fields, ions, indices, spectra, query_neutral, ledger, identify, counts):
    is_apex = library.startswith('apex_')
    mass_field, smiles_field, ion_field, source_field = fields
    names = [mass_field, smiles_field]
    names.extend(name for name in (ion_field, source_field) if name is not None)
    peak_checks = {}
    offset = 0
    counts[library + '_total_rows'] = table.metadata.num_rows
    for batch in table.iter_batches(columns=names, batch_size=8192):
        raw_mass = np.asarray(batch.column(mass_field).to_numpy(zero_copy_only=False), dtype=float)
        possible = np.zeros(len(batch), dtype=bool)
        for ion in ions:
            start, end = windows(raw_mass - IONS[ion], query_neutral)
            possible |= start < end
        selected = np.flatnonzero(possible)
        for at, row in zip(selected, batch.take(selected).to_pylist(), strict=True):
            mass = number(row[mass_field])
            if mass is None:
                counts[library + '_invalid_mass'] += 1
                continue
            source = norm(row.get(source_field))
            if library == 'official' and any(value in re.sub(r'[^a-z0-9]', '', source) for value in SOURCE_MASK):
                counts['official_blocked_riken_nist_rows'] += 1
                continue
            ion = adduct(row.get(ion_field))
            if ion not in IONS and ion is not None:
                continue
            low, high = windows(mass - IONS[ion or H], query_neutral)
            hits = indices[low:high]
            if not hits:
                continue
            key = identify_digest(identify, row[smiles_field])
            if key is None:
                counts[library + '_unresolved_identity_rows'] += 1
                continue
            if library == 'official':
                if ion == NA and source in UNKNOWN:
                    category = 'official_na_unknown_source'
                elif ion == H and source in UNKNOWN:
                    category = 'official_h_unknown_source'
                elif ion is None:
                    category = 'official_h_unknown_adduct'
                else:
                    category = 'official_' + ('h' if ion == H else 'na')
            elif is_apex:
                category = library + {H: '_h', NA: '_na_metadata', None: '_possible_h'}[ion]
            else:
                if ion is None:
                    raise ValueError('The pinned MassSpecGym row is not explicitly assigned to H or Na')
                category = 'msg_h' if ion == H else 'msg_na'

            if category in ('msg_na', 'official_na'):
                peak_checks[offset + int(at)] = (mass, hits, key, category)
                continue
            counts[category + '_rows'] += 1
            for _, mid, _ in hits:
                ledger[mid][category].add(key)
        offset += len(batch)
    checked = 0
    for at, row in selected_peaks(table, peak_checks):
        mass, hits, key, category = peak_checks[at]
        measured = peaks(dict(row, precursor_mz=mass), False) if all(isinstance(row[name], list) for name in PEAKS) else None
        if measured is None or any(
            copy_in_either_view(measured, mass, spectra[mid][index][1], spectra[mid][index][0])
            for _, mid, index in hits
        ):
            category += '_copy_or_unusable'
        counts[category + '_rows'] += 1
        for _, mid, _ in hits:
            ledger[mid][category].add(key)
        checked += 1
    if checked != len(peak_checks):
        raise ValueError('An alternate-adduct row did not reach the copy screen')


def preparation(config):
    verify_runtime()
    if any(inputs.rglob('prospective_score_labels.json')):
        raise ValueError('Score-only structures must remain outside the blind notebook')
    stock, _, _, routes, stock_pin = frozen_stock(config)
    indices, query_neutral, spectra = neutral_index(config, stock)
    identify, counts = identity_function(), Counter()
    ledger = {mid: defaultdict(set) for mid in stock}
    train = pq.ParquetFile(find(COMPETITION, 'train.parquet', TRAIN_SHA))
    if train.metadata.num_rows != 2539608:
        raise ValueError('Unexpected official training row count')
    train_fields = ('precursor_mz', 'normalized_smiles', 'adduct', 'ingest_lib')
    references(train, 'official', train_fields, IONS, indices, spectra, query_neutral, ledger, identify, counts)
    asset_path = find(config['msg_ref'], 'msg_public_peaks_seal.json', config['msg_seal'])
    asset = json.loads(asset_path.read_bytes())
    if ((asset['status'], asset['release_sha256'], asset['license'], asset['rows'], asset['adducts'],
         asset['includes_gnps_records'], asset['competition_inputs'], asset['peaks_sha256']) !=
        ('sealed', config['msg_release'], 'CC-BY-4.0', 54345, {H: 46994, NA: 7351},
         False, False, config['msg_peaks'])):
        raise ValueError('Unexpected public MassSpecGym-only asset provenance')
    table = pq.ParquetFile(find(config['msg_ref'], 'msg_public_peaks.parquet', config['msg_peaks']))
    if table.metadata.num_rows != 54345:
        raise ValueError('The MassSpecGym spectrum census differs')
    references(table, 'msg', ('precursor_mz', 'smiles', 'adduct', None), IONS,
               indices, spectra, query_neutral, ledger, identify, counts)
    apex = {}
    for label, (ref, file, smiles, pin) in zip(('apex_a', 'apex_b'), LIBRARIES, strict=True):
        table = pq.ParquetFile(find(ref, file, pin))
        schema = table.schema_arrow.names
        ion = next((name for name in schema if name.lower() in ('adduct', 'precursor_type', 'precursortype')), None)
        if not table.metadata.num_rows:
            raise ValueError('Missing original APEX reference coverage')
        apex[label] = dict(ref=ref, rows=table.metadata.num_rows, adduct_field=ion, peak_coverage_checked=False,
                           sha256=pin)
        references(table, label, ('precursor_mz', smiles, ion, None), IONS if ion else (H,),
                   indices, spectra, query_neutral, ledger, identify, counts)
    evidence = {mid: {field: sorted(values) for field, values in sorted(row.items())} for mid, row in ledger.items()}
    report = dict(status='sealed', policy=POLICY, inputs=config, query_cases=CASES, query_scans=SCANS,
                  stock_sha256=stock_pin, readable_apex=apex, reference_counts=dict(sorted(counts.items())),
                  weak_library_no_apex=sum(route['eligible'] for route in routes.values()),
                  evidence_sha256=dump(out / EVIDENCE, evidence), no_labels=True,
                  raw_structures_exported=False, peak_arrays_exported=False, competition_submission=False,
                  new_model_requests=0)
    print(json.dumps(dict(report, seal_sha256=dump(out / SEAL, report)), allow_nan=False), flush=True)


def describe_opportunity(cases, all_n):
    def rr(rank):
        return 1 / rank if rank else 0.

    results = {}
    for name in (*OLD, *ALTERNATE, *QUALIFIERS, 'same_any',
                 'official_na_without_same', 'msg_na_without_same', 'official_or_msg_na_without_same',
                 'na_without_confirmed_h_but_possible_apex', 'na_without_confirmed_h_but_possible_official'):
        ranks = [rank for rank, flags in cases if name in flags]
        results[name] = dict(
            cases=len(ranks), original_miss=ranks.count(0), original_first=ranks.count(1),
            original_2_to_25=sum(rank > 1 for rank in ranks),
            ideal_delta_mrr25_at_1=fsum(1 - rr(rank) for rank in ranks) / all_n,
            ideal_delta_mrr25_at_2=fsum(max(0., .5 - rr(rank)) for rank in ranks) / all_n,
        )
    return dict(cases=len(cases), denominator_for_ceiling=all_n, groups=results)


def grading(config, expected, blind_pin):
    verify_runtime()
    path = find(BLIND_REF, SEAL, blind_pin)
    report = json.loads(path.read_bytes())
    if ((report['status'], report['inputs'], report['query_cases'], report['query_scans'], report['no_labels'],
         report['competition_submission'], report['peak_arrays_exported'], report['raw_structures_exported']) !=
        ('sealed', config, CASES, SCANS, True, False, False, False)
        or set(report['readable_apex']) != {'apex_a', 'apex_b'}):
        raise ValueError('Expected the complete independently sealed blind reference inventory')
    hashes = json.loads(find(BLIND_REF, EVIDENCE, report['evidence_sha256']).read_bytes())
    stock, _, _, routes, stock_pin = frozen_stock(config)
    labels, commitment = recover_source(inputs, read_bridge(inputs))
    proof = json.loads(find(expected['proof_ref'], TRUTH_PROOF, expected['proof_pin']).read_bytes())
    truth_map = {row['molecule_id']: row['truth_smiles'] for row in labels}
    if (stock_pin != report['stock_sha256'] or not truth_map.keys() == stock.keys() == hashes.keys()
            or commitment != expected['truth_pin'] or proof['roster_truth_sha256'] != commitment
            or proof['cases'] != CASES or proof['scans'] != SCANS or proof['labels_exported']
            or proof['role'] != 'source' or proof['exact_unique_physical_scan_matches'] != SCANS):
        raise ValueError('The exact detached source truth or original terminal bytes differ')
    identify, all_cases, eligible_cases = identity_function(), [], []
    confirmed_h = {'official_h', 'msg_h', 'apex_a_h', 'apex_b_h'}
    for mid, smiles in truth_map.items():
        target = identify_digest(identify, smiles)
        slate = [identify_digest(identify, item) for item in stock[mid]]
        if target is None or None in slate or not 1 <= len(slate) <= 25 or len(slate) != len(set(slate)):
            raise ValueError('A stock structure has no unique canonical metric identity')
        rank = slate.index(target) + 1 if target in slate else 0
        view = hashes[mid]
        if any(flag not in (*OLD, *ALTERNATE, *QUALIFIERS) or values != sorted(set(values))
               or any(not re.fullmatch(r'[a-f0-9]{64}', value) for value in values)
               for flag, values in view.items()):
            raise ValueError('Unexpected blind reference digest format')
        flags = {flag for flag, values in view.items() if target in values}
        alternate = flags & {'official_na', 'msg_na'}
        if flags.intersection(OLD):
            flags.add('same_any')
        if alternate:
            if 'same_any' not in flags:
                flags.add('official_or_msg_na_without_same')
                flags.update(flag + '_without_same' for flag in alternate)
            if not flags.intersection(confirmed_h):
                if flags.intersection(('apex_a_possible_h', 'apex_b_possible_h')):
                    flags.add('na_without_confirmed_h_but_possible_apex')
                if flags.intersection(('official_h_unknown_source', 'official_h_unknown_adduct')):
                    flags.add('na_without_confirmed_h_but_possible_official')
        all_cases.append((rank, flags))
        if routes[mid]['eligible']:
            eligible_cases.append((rank, flags))
    ranks = [rank for rank, flags in all_cases]
    endpoints = [sum(0 < rank <= bound for rank in ranks) for bound in (1, 5, 25)]
    mrr = fsum(1 / rank for rank in ranks if rank) / CASES
    if endpoints != expected['cutoffs'] or abs(mrr - expected['mrr25']) > 1e-12:
        raise ValueError('Independent frozen stock endpoints differ')
    result = dict(status='audited', policy=POLICY, cases=CASES, scans=SCANS,
                  stock_mrr25=mrr, original_cutoffs=dict(zip(('1', '5', '25'), endpoints, strict=True)),
                  blind_seal_sha256=blind_pin, detached_roster_truth_sha256=commitment,
                  readable_apex=report['readable_apex'], all=describe_opportunity(all_cases, CASES),
                  weak_library_plus_no_apex=describe_opportunity(eligible_cases, CASES),
                  individual_rows_exported=False, peak_arrays_exported=False, competition_submission=False,
                  new_model_requests=0)
    print(json.dumps(dict(result, result_sha256=dump(out / RESULT, result)), allow_nan=False), flush=True)


def build(stage, out, blind_pin=None):
    bridge = prospective.verified_bridge()
    ref_path = prospective.REFS
    archive = json.loads((ref_path / '075-msg-prospective-riken-v80-source-held-2026-11-30.json').read_bytes())
    msg = json.loads((ref_path / '075-harmonized-msg-peaks-2026-11-30.json').read_bytes())['stages']['assets']
    if ((archive['status'], archive['kaggle_status'], archive['ref'], archive['competition_submission']) !=
            ('VERIFIED_ARCHIVE', 'COMPLETE', f'{OWNER}/{prospective.ARCHIVE_SLUG}/1', False)
        or (archive['result']['query_sha256'], archive['result']['bridge_sha256']) !=
            (bridge['output_sha256']['test.parquet'], prospective.BRIDGE_PIN)
        or (msg['status'], msg['kaggle_status'], msg['ref'], msg['result']['includes_gnps_records']) !=
            ('VERIFIED', 'COMPLETE', f'{OWNER}/enveda-075-harmonized-msg-peaks-assets/1', False)):
        raise ValueError('The original sealed archive or public peak asset is unavailable')
    config = dict(archive_ref=archive['ref'], archive_pin=archive['aggregate_sha256'],
                  gpu_pin=archive['result']['gpu_archive_sha256'], bridge_ref=prospective.BRIDGE_REF,
                  bridge_pin=prospective.BRIDGE_PIN, query_pin=archive['result']['query_sha256'],
                  msg_ref=msg['ref'], msg_seal=msg['result_sha256'],
                  msg_release=msg['result']['release_sha256'], msg_peaks=msg['result']['peaks_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(POLICY=POLICY, SEAL=SEAL, EVIDENCE=EVIDENCE, RESULT=RESULT, BLIND_REF=BLIND_REF,
                     CASES=prospective.CASE_LIMIT, SCANS=prospective.SCANS, COMPETITION=truth.panel.COMPETITION,
                     SOURCE_MASK=prospective.SOURCE_MASK, TRAIN_SHA=truth.panel.TRAIN_SHA, V80=prospective.BASE_SHA,
                     ARCHIVE_SEAL=original.BLIND_SEAL, ARCHIVE=original.ARCHIVE, STOCK=original.STOCK,
                     PRE=original.PRE_APEX, POST=original.POST_APEX, APEX=original.APEX, ACTIONS=original.ACTIONS,
                     LIBRARY=original.LIBRARY, LIBRARIES=LIBRARIES, H='[M+H]+', NA='[M+Na]+', IONS=IONS, PPM=PPM,
                     PEAKS=PEAKS, OLD=OLD, ALTERNATE=ALTERNATE, QUALIFIERS=QUALIFIERS, TRUTH_PROOF=truth.PROOF,
                     UNKNOWN=UNKNOWN)
    helpers = (functions(HERE / 'npx_head_protection.py', ('payload', 'dump', 'rankings')),
               getsource(archive_mounted),
               getsource(ft.frozen_stock).replace('= mounted(', '= archive_mounted('),
               *map(getsource, (find, identify_digest)))
    mounts = [config['archive_ref'], config['bridge_ref']]
    datasets = [common['WHEEL'] + '/1']
    if stage == 'blind':
        prefix = (
            'import csv,json,math,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
            'from io import BytesIO,StringIO\nfrom math import isfinite\nfrom pathlib import Path\n'
            'import numpy as np\nimport pyarrow.parquet as pq\n'
            'inputs=Path("/kaggle/input");out=Path("/kaggle/working")\n' + common['METRIC_BOOTSTRAP']
        )
        helpers += (functions(HERE / 'native_head_training_roster.py', ('digest',)),
                    functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                    functions(ft.SUPPORT / 'harmonized_msg_peaks.py', ('verify_runtime', 'near_replica')),
                    functions(ft.SUPPORT / 'run.py', ('norm', 'peaks', 'dot')),
                    *map(getsource, (adduct, number, neutral_index, copy_in_either_view, windows, selected_peaks,
                                     references, preparation)),
                    f'preparation({config!r})')
        mounts.append(config['msg_ref'])
        datasets.extend(row[0] for row in LIBRARIES)
        slug, outputs = SLUG, [SEAL, EVIDENCE]
    else:
        if not re.fullmatch(r'[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Use the complete immutable blind seal digest to grade')
        proof = json.loads((ref_path / '075-riken64-msg-truth-source-v2-2026-11-30.json').read_bytes())
        baseline = json.loads((ref_path / '075-riken64-msg-onslate-source-grade-2026-11-30.json').read_bytes())
        if ((proof['status'], proof['kaggle_status'], proof['ref']) !=
                ('VERIFIED_PROOF', 'COMPLETE', f'{OWNER}/{truth.SLUG}-source/2')
            or (baseline['status'], baseline['kaggle_status']) != ('VERIFIED', 'COMPLETE')
            or baseline['result']['truth_proof']['roster_truth_sha256'] != proof['result']['roster_truth_sha256']):
            raise ValueError('Missing verified detached source truth and stock score')
        with TemporaryDirectory() as folder:
            package = Path(folder) / 'truth'
            built = truth.build('source', package, version=2)
            if any(proof[key] != built[key] for key in ('ref', 'runtime_sha256', 'metadata_sha256')):
                raise ValueError('Original official source truth runtime differs')
            prefix, invocation = (package / 'run.py').read_text().rsplit('\nprove(', 1)
            if not invocation.startswith("out, 'source',"):
                raise ValueError('Original official source truth entry point differs')
        prefix += '\nimport csv,math\nfrom io import BytesIO,StringIO\nfrom math import fsum'
        reference = baseline['result']['metrics']['stock']
        expected = dict(truth_pin=proof['result']['roster_truth_sha256'], proof_pin=proof['aggregate_sha256'],
                        proof_ref=proof['ref'], mrr25=reference['mrr25'],
                        cutoffs=[reference['cutoffs'][str(n)]['count'] for n in (1, 5, 25)])
        helpers += (*map(getsource, (describe_opportunity, grading)), f'grading({config!r}, {expected!r}, {blind_pin!r})')
        mounts.extend((BLIND_REF, proof['ref']))
        slug, outputs = SLUG + '-score', [RESULT]

    code = '\n\n'.join((prefix, '\n'.join(f'{key}={value!r}' for key, value in constants.items()), *helpers)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[truth.panel.COMPETITION],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(outputs=outputs, device='CPU', raw_rows_in_package=False,
                         detached_truth=stage == 'grade', timeout_seconds=3600))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
