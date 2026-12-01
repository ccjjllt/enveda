"""Check direct GNPS timsTOF donors for independent spectral-library usefulness."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import masskg_apex_increment as replay
import timstof_gnps_native_ce as source


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken64-gnps-timstof-h'
BLIND_VERSION = 2
REF = f'{source.OWNER}/{SLUG}/{BLIND_VERSION}'
AUTHOR_REF = f'{source.OWNER}/{source.DONOR_SLUG}/1'
AUDIT_SEAL = 'gnps_timstof_reference_blind.json'
EVIDENCE_FILE = 'gnps_timstof_reference_evidence.json'
SCORE = 'gnps_timstof_reference_score.json'
METHOD = ('Read only frozen direct GNPS gold [M+H]+ spectra near the 64 source-held RIKEN queries. '
          'Remove measured/product and neutral-loss near copies, audit exact APEX A/B mass-and-identity coverage, '
          'and test an equal-size final-slot rescue using real and shifted peaks. End with the independent truth. '
          'The source-library methods indicate timsTOF. Per-row energy and raw vendor-frame independence are not established.')


def donors(author_pin, identify, spectra):
    seal_file = find(AUTHOR_REF, DONOR_SEAL, author_pin)
    seal = json.loads(seal_file.read_bytes())
    if (seal['status'] != 'donor_asset' or seal['competition_submission'] or not seal['measured_peaks_exported']
            or not seal['source_only'] or not seal['no_labels_from_competition']
            or {key: item['source_sha256'] for key, item in seal['sources'].items()} != SOURCE_PINS):
        raise ValueError('The direct GNPS donor manifest changed')
    records = json.loads(gzip.decompress(find(AUTHOR_REF, DONOR_ROWS, seal['payload_sha256']).read_bytes()))
    if len(records) != seal['donor_rows'] or len(records) != len({row['id'] for row in records}):
        raise ValueError('The direct GNPS donor membership changed')
    precursor = sorted({mass for scans in spectra.values() for mass, _ in scans})
    retained, accounting, by_source = [], Counter(total=len(records)), Counter()
    for record in records:
        mass = record['precursor']
        if not any(abs(mass - query_mass) <= query_mass * PPM for query_mass in precursor):
            continue
        accounting['within_panel_precursor'] += 1
        identity = identify(record['smiles'])
        if identity is None:
            accounting['missing_metric_identity'] += 1
            continue
        mz, intensity = zip(*record['peaks'], strict=True)
        pair = normalize(mz, intensity)
        if not pair:
            accounting['invalid_peak_pairs'] += 1
            continue
        by_source[record['library']] += 1
        retained.append(dict(identity=identity, precursor=mass, pair=pair, adduct=H, polarity='positive',
                             near={'measured': near_peaks(*pair, mass)}))
    return retained, dict(accounting, library_counts=dict(by_source))


def blind(config, author_pin):
    from rdkit import RDLogger

    verify_runtime()
    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob('prospective_score_labels.json')):
        raise ValueError('Detached labels entered the blind run')
    identify = identity_function()
    stock, pre, post, routes, stock_pin = frozen_stock(config)
    _, _, spectra = neutral_index(config, stock)
    records, roster = donors(author_pin, identify, spectra)
    (bank_a, a_counts), (bank_b, b_counts) = [apex_overlap(i, identify, records) for i in range(2)]
    overlap = overlap_summary(records, bank_a, bank_b)
    evidence, panel_counts = panel_evidence(records, bank_a, bank_b, stock, pre, post, spectra, identify)
    result = dict(status='sealed', policy=METHOD, config=config, author_ref=AUTHOR_REF, author_sha256=author_pin,
                  author_roster=roster, exact_apex_assets=LIBRARIES, apex_array_pins=ARRAY_PINS,
                  apex_a_counts=a_counts, apex_b_counts=b_counts, apex_overlap=overlap,
                  cases=CASES, scans=SCANS, stock_sha256=stock_pin, panel_counts=panel_counts,
                  weak_library_without_apex_promotion=sum(route['eligible'] for route in routes.values()),
                  evidence_sha256=dump(out / EVIDENCE_FILE, evidence), no_labels=True,
                  raw_structures_exported=False, peak_arrays_exported=False, competition_submission=False)
    print(json.dumps(dict(seal_sha256=dump(out / AUDIT_SEAL, result), panel_counts=panel_counts), allow_nan=False), flush=True)


def frozen_donor_pin():
    document = json.loads((REFS / '075-timstof-gnps-h-donors-2026-11-30.json').read_bytes())
    if (document['ref'], document['status'], document['kaggle_status'], document['result']['status']) != (
            AUTHOR_REF, 'VERIFIED_DONORS', 'COMPLETE', 'donor_asset') or document['result']['donor_rows'] <= 0:
        raise ValueError('The exact measured donor asset is unavailable')
    return document['aggregate_sha256']


def build(stage, out, blind_pin=None):
    panel = replay.panel
    with TemporaryDirectory() as folder:
        base = Path(folder) / 'base'
        panel.build(stage, base, blind_pin)
        src = (base / 'run.py').read_text()
        meta = json.loads((base / 'kernel-metadata.json').read_text())
    constants = {name: globals()[name] for name in ('REF', 'METHOD', 'AUTHOR_REF', 'AUDIT_SEAL', 'EVIDENCE_FILE', 'SCORE')}
    constants.update(ARMS=replay.ARMS, GROUPS=replay.GROUPS)
    if stage == 'blind':
        root, invocation = src.rsplit('\npreparation(', 1)
        config, = (ast.literal_eval(arg) for arg in ast.parse('preparation(' + invocation).body[0].value.args)
        pins, = (ast.literal_eval(node.value) for node in ast.parse((HERE / 'zenotof_apex.py').read_text()).body
                 if isinstance(node, ast.Assign) and any(isinstance(name, ast.Name) and name.id == 'PINS'
                                                         for name in node.targets))
        constants.update(DONOR_ROWS=source.DONOR_ROWS, DONOR_SEAL=source.DONOR_SEAL, SOURCE_PINS=source.SOURCE_PINS,
                         COPY_TYPES=replay.author.COPY_TYPES, ARRAY_PINS={name: pins[name] for name in ('ext_mz.npy', 'ext_in.npy')})
        analysis = getsource(replay.overlap_summary).replace("{'masskg': ids}", "{'gnps_timstof': ids}")
        hypotheses = getsource(replay.panel_evidence).replace('usable_nonduplicate_masskg_h', 'usable_nonduplicate_gnps_h')
        blocks = ('import gzip',
                  panel.functions(HERE.parent / 'e180_holdout/curate.py', ('normalize', 'near_peaks', 'near_duplicate')),
                  panel.functions(HERE.parent / 'library_support/iqamdb_training_peak_delta.py', ('match_type',)),
                  *map(getsource, (replay.apex_rows, replay.apex_overlap)), analysis, hypotheses,
                  getsource(donors), getsource(blind), f'blind({config!r}, {frozen_donor_pin()!r})')
        meta['kernel_sources'] = [config['archive_ref'], config['bridge_ref'], AUTHOR_REF]
        meta['competition_sources'] = []
        output, slug = AUDIT_SEAL, SLUG
    else:
        root, invocation = src.rsplit('\ngrading(', 1)
        config, expected, _ = (ast.literal_eval(arg) for arg in ast.parse('grading(' + invocation).body[0].value.args)
        blocks = (getsource(replay.grade).replace('MassKG', 'GNPS timsTOF'),
                  f'grade({config!r}, {expected!r}, {blind_pin!r})')
        meta['kernel_sources'] = [REF if ref == panel.BLIND_REF else ref for ref in meta['kernel_sources']]
        output, slug = SCORE, SLUG + '-score'
    code = '\n\n'.join((root, '\n'.join(f'{name} = {value!r}' for name, value in constants.items()), *blocks)) + '\n'
    compile(code, slug, 'exec')
    meta.update(id=f'{source.OWNER}/{slug}', title=slug)
    return replay.write_package(out, meta, code.encode(), dict(outputs=[output], device='CPU',
                                                                 detached_truth=stage == 'grade', timeout_seconds=2400),
                                version=BLIND_VERSION if stage == 'blind' else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('blind', 'grade'), required=True)
    parser.add_argument('--blind-pin')
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
