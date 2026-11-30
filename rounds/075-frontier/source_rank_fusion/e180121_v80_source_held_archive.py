"""Build the anonymous E180121 bridge and the source-held v80 archive on its owner."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from e18096_v80_source_held_archive import EXTRA_ARTIFACTS
from pc_guard_riken_stage import INPUT_COLUMNS, INPUT_FILES, prepare_book
from pluskal_v80_acquisition_archive import write_package
from production import BASE_SHA, META_SHA
from real_trace_build import functions
import timstof_np_v2_e18096 as e18096


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
BRIDGE = 'enveda-075-e180121-v80-acquisition-bridge'
ARCHIVE = 'enveda-075-e180121-v80-source-held'
GRADE = 'enveda-075-e180121-v80-stage-score'
SEAL = 'acquisition_bridge_seal.json'
RESULT = 'e180121_v80_stage_score.json'
BLIND_REF = f'{OWNER}/enveda-075-e180-full-blind-input/1'
BLIND_SEAL = 'b1cba573bce9b7420ff0c888f245f5f5462aa24aff752789233c231a305211e4'
QUERY_SHA = '6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b'
CASES, SCANS = 121, 299
ENERGIES = {'20.0': 65, '40.0': 120, '60.0': 114}
SOURCE_MASK = ('enveda180',)
# Preserve the first bridge package's bytes across Python hash seeds.
BRIDGE_COLUMNS = ('spectrum_id', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'molecule_id',
                  'collision_energy_orig', 'adduct', 'instrument_type', 'ms2_normalized_intensities',
                  'ionization_mode', 'base_peak_intensity', 'collision_energy_orig_units')
POLICY = (
    'Replay the frozen E180121 roster after excluding any identity or raw connectivity present in the official '
    'train or E18096. Preserve measured timsTOF eV, opaque IDs, original structure supply and official v80 stage '
    'ordering. Mask Enveda-180 reference spectra and near copies using the same path as E18096. '
    'Archive both native physical requests and scores, C34/C41/C45, phase snapshots and the original terminal. '
    'No labels in the GPU replay and no competition submission.'
)


def qualification_pins():
    prior = json.loads((REFERENCES / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
    disjoint = json.loads((REFERENCES / '075-timstof-np-v2-e18096-2026-11-30.json').read_bytes())
    label_seal = prior['result']['score_only_label_seal_sha256']
    qualified = disjoint['qualification_seal']
    if (prior['status'] != 'SCORED' or prior['scorer_status'] != 'COMPLETE'
            or prior['scorer'] != e18096.PRIOR or prior['label_seal']['query_sha256'] != QUERY_SHA
            or prior['label_seal']['cases'] != CASES or label_seal != e18096.PINS['prior']
            or disjoint['status'] != 'VERIFIED' or disjoint['qualification_kernel_status'] != 'COMPLETE'
            or qualified['pins'] != e18096.PINS or qualified['audit']['excluded']
            or not qualified['no_labels'] or qualified['cases'] != 96 or qualified['scans'] != 241):
        raise ValueError('The frozen E180121 truth and independent E18096 qualification disagree')
    return dict(blind_ref=BLIND_REF, blind_seal=BLIND_SEAL, query=QUERY_SHA,
                labels_ref=prior['scorer'], labels_seal=label_seal, labels=prior['label_seal']['label_sha256'],
                other_ref=e18096.PANEL, other_roster=qualified['audit']['source_hashes']['e180_fresh_d3_panel.parquet'],
                other_scans=qualified['audit']['source_hashes']['e180_scan_pipeline_queries_ce.parquet'],
                other_qualification=disjoint['qualification_ref'],
                other_seal=disjoint['qualification_seal_sha256'],
                folds_ref=e18096.FOLDS, folds=e18096.PINS['folds'], train=e18096.PINS['train'],
                compact_ref=e18096.COMPACT, compact=e18096.PINS['compact'])


def read_inputs(inputs, pins):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    blind_path = checked(mounted(inputs, pins['blind_ref'], 'e180_blind_input.json'), pins['blind_seal'])
    blind = json.loads(blind_path.read_bytes())
    if ((blind['molecules'], blind['spectra'], blind['sha256']['test.parquet'], blind['sha256']['train.parquet'])
            != (CASES, SCANS, pins['query'], pins['train'])):
        raise ValueError('The exact anonymous acquisition manifest changed')
    query = checked(blind_path.with_name('test.parquet'), pins['query'])
    sample = checked(blind_path.with_name('sample_submission.csv'), blind['sha256']['sample_submission.csv'])
    label_path = checked(mounted(inputs, pins['labels_ref'], 'e180121_score_only_labels_seal.json'), pins['labels_seal'])
    label_seal = json.loads(label_path.read_bytes())
    if ((label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256'],
         label_seal['compact_sha256']) != ('sealed', CASES, pins['query'], pins['labels'], pins['compact'])):
        raise ValueError('The detached E180121 label lineage changed')
    labels = json.loads(checked(label_path.with_name('e180121_score_only_labels.json'), pins['labels']).read_bytes())
    if len(labels) != CASES:
        raise ValueError('Expected every fixed detached label')

    other_path = checked(mounted(inputs, pins['other_qualification'], 'timstof_np_v2_e18096_qualification_seal.json'),
                         pins['other_seal'])
    other = json.loads(other_path.read_bytes())
    if (other['status'] != 'sealed' or other['cases'] != 96 or other['scans'] != 241
            or other['pins']['prior'] != pins['labels_seal'] or other['pins']['train'] != pins['train']
            or other['audit']['excluded']):
        raise ValueError('Expected the independent E18096 identity qualification')
    part = checked(mounted(inputs, pins['other_ref'], 'e180_fresh_d3_panel.parquet'), pins['other_roster'])
    scans = checked(part.with_name('e180_scan_pipeline_queries_ce.parquet'), pins['other_scans'])
    prior = pq.read_table(part, columns=['query', 'raw_key', 'selected_compact_row']).to_pylist()
    variants = pq.read_table(scans, columns=['molecule_id', 'compact_row']).to_pylist()
    if len(prior) != 96 or len(variants) != 241 or {r['query'] for r in prior} != {r['molecule_id'] for r in variants}:
        raise ValueError('The exact E18096 raw identity roster changed')
    compact = pq.read_table(checked(mounted(inputs, pins['compact_ref'], 'e180_not_in_train.parquet'), pins['compact']),
                            columns=['smiles', 'ik14'])
    prior_keys = {key for item in prior for key in (item['query'], item['raw_key'])}
    prior_keys.update(compact['ik14'][item['compact_row']].as_py() for item in variants)
    prior_scaffolds = set()
    for item in prior:
        profile = describe(compact['smiles'][item['selected_compact_row']].as_py())
        if profile is None or profile[0] != item['query']:
            raise ValueError('Cannot reproduce an E18096 official identity from the public source')
        prior_scaffolds.add(profile[3])
    prior_scaffolds.discard('')

    panel_path = mounted(inputs, pins['folds_ref'], 'panel.parquet')
    train_path = panel_path.with_name('casmi26-identity-disjoint-validation-folds') / 'structures.parquet'
    if json.loads(train_path.with_name('SUMMARY.json').read_bytes())['train_sha256'] != pins['train']:
        raise ValueError('The released official train index is for a different source')
    train = pq.read_table(checked(train_path, pins['folds']), columns=['inchikey14', 'scorer_key', 'scaffold']).to_pydict()
    train_keys = set(train['inchikey14']) | set(train['scorer_key'])
    train_scaffolds = {generic_scaffold(value) for value in set(train['scaffold']) if value}
    if None in train_scaffolds:
        raise ValueError('A released training scaffold cannot be normalized')
    train_scaffolds.discard('')
    certified = {}
    for mid, row in labels.items():
        profile = describe(row['smiles'])
        key, formula = row['official_identity']
        identity = key, tuple(tuple(atom) for atom in formula)
        mol = Chem.MolFromSmiles(row['smiles'])
        if profile is None or identify(row['smiles']) != identity or mol is None:
            raise ValueError('Detached official truth identity cannot be reproduced')
        Chem.RemoveStereochemistry(mol)
        raw = Chem.MolToInchiKey(mol)[:14]
        if raw != row['raw_connectivity'] or profile[0] != identity[0]:
            raise ValueError('Detached raw connectivity cannot be reproduced')
        keys = {key, raw}
        scaffold = profile[3]
        certified[mid] = dict(identity=identity, scaffold=scaffold, train_overlap=bool(keys & train_keys),
                              e18096_overlap=bool(keys & prior_keys),
                              train_scaffold_disjoint=bool(scaffold and scaffold not in train_scaffolds),
                              e18096_scaffold_disjoint=bool(scaffold and scaffold not in prior_scaffolds))
    return query, sample, certified


def project_bridge(inputs, out, pins):
    import csv
    from math import isfinite
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    query, sample, certified = read_inputs(inputs, pins)
    table = pq.read_table(query)
    rows = table.to_pylist()
    with sample.open(newline='') as stream:
        reader = csv.DictReader(stream)
        placeholder = list(reader)
        if reader.fieldnames != ['molecule_id', 'smiles'] or any(r['smiles'] != 'CCO' for r in placeholder):
            raise ValueError('The anonymous placeholder file contains unexpected fields')
    ids = [r['molecule_id'] for r in placeholder]
    if (set(table.column_names) != INPUT_COLUMNS or len(ids) != CASES or ids != sorted(certified)
            or len(rows) != SCANS or len({r['spectrum_id'] for r in rows}) != SCANS
            or {r['molecule_id'] for r in rows} != certified.keys()):
        raise ValueError('The pinned E180121 anonymous query and truth rosters differ')
    eligible = {mid for mid, record in certified.items() if not record['train_overlap'] and not record['e18096_overlap']}
    census, picked = Counter(), Counter()
    for r in rows:
        try:
            native = float(r['collision_energy_orig'])
        except (ValueError, TypeError):
            raise ValueError('The original reported collision energy is not a scalar') from None
        peaks, intensities = r['ms2_mzs'], r['ms2_normalized_intensities']
        if (r['adduct'] != '[M+H]+' or r['ionization_mode'] != 'positive' or r['instrument_type'] != 'timsTOF'
                or r['collision_energy_orig_units'] != 'eV' or r['collision_energy_ev'] != [native]
                or native not in (20., 40., 60.) or not isfinite(r['precursor_mz'])
                or r['precursor_mz'] <= 1.007276466621 or len(peaks) < 4 or len(peaks) != len(intensities)):
            raise ValueError('The frozen spectrum lacks its independently witnessed acquisition metadata')
        census[str(native)] += 1
        if r['molecule_id'] in eligible:
            picked[str(native)] += 1
    if dict(census) != ENERGIES or not eligible:
        raise ValueError('The measured spectrum census changed or there are no train-disjoint cases')

    test, dummy = out / 'test.parquet', out / 'sample_submission.csv'
    if len(eligible) == CASES:
        shutil.copyfile(query, test)
        shutil.copyfile(sample, dummy)
    else:
        pq.write_table(table.filter(pa.array([r['molecule_id'] in eligible for r in rows])), test, compression='zstd')
        with dummy.open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['molecule_id', 'smiles'])
            writer.writerows((mid, 'CCO') for mid in ids if mid in eligible)
    report = dict(status='BRIDGED', policy=POLICY, cases=len(eligible), scans=sum(picked.values()),
                  original_cases=CASES, original_scans=SCANS, original_scan_eV=dict(census), scan_eV=dict(picked),
                  identity_audit=pins['labels_ref'], identity_audit_sha256=pins['labels_seal'],
                  audited_queries_sha256=pins['query'], source_query_sha256=pins['query'], train_sha256=pins['train'],
                  e18096_qualification_sha256=pins['other_seal'], source_holdout=list(SOURCE_MASK),
                  train_identity_excluded=sum(r['train_overlap'] for r in certified.values()),
                  e18096_identity_excluded=sum(r['e18096_overlap'] for r in certified.values()),
                  both_scaffold_disjoint=sum(certified[mid]['train_scaffold_disjoint'] and
                                             certified[mid]['e18096_scaffold_disjoint'] for mid in eligible),
                  input_fields=table.column_names, labels_exported=False, competition_submission=False,
                  output_sha256={path.name: digest(path) for path in (test, dummy)})
    raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / SEAL).write_bytes(raw)
    print(json.dumps(dict(seal_sha256=sha256(raw).hexdigest(), **report)), flush=True)


def qualification_runtime(common, extra_constants=()):
    if set(BRIDGE_COLUMNS) != INPUT_COLUMNS:
        raise ValueError('Frozen competition query columns changed')
    constants = ('SEAL', 'CASES', 'SCANS', 'ENERGIES', 'SOURCE_MASK', 'POLICY')
    declarations = [f'{name} = {globals()[name]!r}' for name in constants]
    declarations.append('INPUT_COLUMNS = {' + ', '.join(map(repr, BRIDGE_COLUMNS)) + '}')
    declarations.extend(f'{name} = {globals()[name]!r}' for name in extra_constants)
    chemistry = ('from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                 'from rdkit.Chem.MolStandardize import rdMolStandardize\n'
                 'TAUT = rdMolStandardize.TautomerEnumerator()')
    return (
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest, sha256\n'
        'import json, subprocess, sys\nfrom pathlib import Path\ninputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], chemistry,
        '\n'.join(declarations),
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE.parent / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe')),
        getsource(read_inputs),
    )


def build_bridge(out, version=1):
    pins = qualification_pins()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    runtime = '\n\n'.join((
        *qualification_runtime(common), getsource(project_bridge),
        f'project_bridge(inputs, Path("/kaggle/working"), {pins!r})',
    )) + '\n'
    compile(runtime, BRIDGE, 'exec')
    meta = dict(id=f'{OWNER}/{BRIDGE}', title=BRIDGE, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[pins[k] for k in ('blind_ref', 'labels_ref', 'other_ref', 'other_qualification')],
                dataset_sources=[common['WHEEL'] + '/1', pins['folds_ref'], pins['compact_ref']],
                docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', labels_exported=False,
                         original_cases=CASES, original_scans=SCANS, outputs=[SEAL, *sorted(INPUT_FILES)]),
                         version=version)


def build_archive(out, original, bridge_seal, bridge_pin, bridge_ref=f'{OWNER}/{BRIDGE}/1'):
    if not re.fullmatch(rf'{OWNER}/{BRIDGE}/[1-9][0-9]*', bridge_ref):
        raise ValueError('Replay only on the original owner with its exact completed private bridge version')
    raw = bridge_seal.read_bytes()
    seal = json.loads(raw)
    pins = qualification_pins()
    files = seal['output_sha256']
    if (sha256(raw).hexdigest() != bridge_pin or seal['status'] != 'BRIDGED' or seal['policy'] != POLICY
            or (seal['original_cases'], seal['original_scans'], seal['original_scan_eV']) != (CASES, SCANS, ENERGIES)
            or not 0 < seal['cases'] <= CASES or seal['cases'] > seal['scans'] or seal['scans'] > SCANS
            or sum(seal['scan_eV'].values()) != seal['scans'] or set(seal['scan_eV']) - ENERGIES.keys()
            or seal['identity_audit'] != pins['labels_ref'] or seal['identity_audit_sha256'] != pins['labels_seal']
            or seal['source_query_sha256'] != pins['query'] or seal['audited_queries_sha256'] != pins['query']
            or seal['train_sha256'] != pins['train'] or seal['e18096_qualification_sha256'] != pins['other_seal']
            or tuple(seal['source_holdout']) != SOURCE_MASK or seal['labels_exported'] or seal['competition_submission']
            or set(seal['input_fields']) != INPUT_COLUMNS or set(files) != INPUT_FILES
            or any(not re.fullmatch('[0-9a-f]{64}', value) for value in files.values())):
        raise ValueError('Expected the externally verified anonymous same-owner E180121 bridge seal')
    source = (original / 'lb-0-511-casmi-v80.ipynb').read_bytes()
    metadata = (original / 'kernel-metadata.json').read_bytes()
    if (sha256(source).hexdigest(), sha256(metadata).hexdigest()) != (BASE_SHA, META_SHA):
        raise ValueError('The exact public v80 authored notebook or original T4 metadata changed')
    book = prepare_book(json.loads(source), bridge_pin, seal, bridge_slug=BRIDGE, blocked_sources=SOURCE_MASK)
    tail = book['cells'][-1]
    code = ''.join(tail['source'])
    marker = "artifacts = ['acquisition_bridge_seal.json',"
    if code.count(marker) != 1:
        raise ValueError('Missing original physical evidence archival point')
    code = code.replace(marker, marker + '\n                 ' + ', '.join(map(repr, EXTRA_ARTIFACTS)) + ',')
    compile(code, ARCHIVE, 'exec')
    tail.update(id='e180121-v80-source-held-archive', source=code.splitlines(keepends=True))
    content = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    meta = json.loads(metadata)
    if len(content) >= 1_000_000 or meta['machine_shape'] != 'NvidiaTeslaT4' or not meta['enable_gpu'] or meta['enable_internet']:
        raise ValueError('Expected the offline native T4 archive within Kaggle notebook size')
    meta.pop('id_no')
    meta.update(id=f'{OWNER}/{ARCHIVE}', title=ARCHIVE, code_file='experiment.ipynb', is_private=True)
    meta['kernel_sources'].append(bridge_ref)
    return write_package(out, meta, content, dict(device='NvidiaTeslaT4', labels_mounted=False,
                         bridge_ref=bridge_ref, bridge_sha256=bridge_pin, query_sha256=files['test.parquet'],
                         cases=seal['cases'], scans=seal['scans'], policy=POLICY,
                         source_sha256=BASE_SHA, source_metadata_sha256=META_SHA,
                         outputs=['pc_guard_blind_seal.json', 'pc_guard_gpu_archive.json', 'koushik_stock.csv',
                                  'e004_candidate_inputs.json', *EXTRA_ARTIFACTS]))


def grade_archive(inputs, out, pins, bridge_ref, bridge_pin, archive_ref, archive_pin):
    bridge_path = checked(mounted(inputs, bridge_ref, SEAL), bridge_pin)
    bridge = json.loads(bridge_path.read_bytes())
    archive_path = checked(mounted(inputs, archive_ref, 'pc_guard_blind_seal.json'), archive_pin)
    seal = json.loads(archive_path.read_bytes())
    gpu = json.loads(checked(archive_path.with_name('pc_guard_gpu_archive.json'), seal['gpu_archive_sha256']).read_bytes())
    expected = bridge['cases'], bridge['scans'], bridge['output_sha256']['test.parquet']
    if (not 0 < bridge['cases'] <= CASES or bridge['status'] != 'BRIDGED' or bridge['policy'] != POLICY
            or bridge['labels_exported'] or bridge['competition_submission']
            or bridge['identity_audit_sha256'] != pins['labels_seal']
            or seal['bridge_sha256'] != bridge_pin or gpu['hashes'][SEAL] != bridge_pin
            or seal['stock_last'] is not True or seal['new_model_requests'] != 0
            or any(a['status'] != 'sealed' or (a['cases'], a['scans'], a['query_sha256']) != expected
                   for a in (seal, gpu))
            or gpu['source_sha256'] != BASE_SHA or 'Tesla T4' not in gpu['device']):
        raise ValueError('Source-held native archive and anonymous E180121 bridge differ')

    _, _, truth = read_inputs(inputs, pins)
    eligible = {mid for mid, proof in truth.items() if not proof['train_overlap'] and not proof['e18096_overlap']}
    if len(eligible) != bridge['cases']:
        raise ValueError('The independent eligibility roster did not reproduce')

    def stage(name):
        return checked(archive_path.parent / name, gpu['hashes'][name])

    before = json.loads(stage('e004_candidate_inputs.json').read_bytes())
    c34 = json.loads(stage('pc_lists.json').read_bytes())
    stages = dict(C34={mid: row['pc'] for mid, row in c34.items()},
                  C41={mid: row['pc'] for mid, row in before['pubchem'].items()}, C43=before['prefusion'])
    csvs = dict(C45='baseline_submission.csv', pre_APEX='submission_pre_apex_extlib.csv',
                post_APEX='pc_guard_post_apex.csv', pre_VT='submission_before_vt.csv', terminal='koushik_stock.csv')
    stages.update({name: pc_guard_rankings(stage(filename), eligible) for name, filename in csvs.items()})
    if any(part.keys() != eligible for part in stages.values()):
        raise ValueError('Archived native stage aliases changed')

    identify = identity_function()
    rows = []
    for mid in sorted(eligible):
        target = truth[mid]
        ranks = {name: next((i for i, candidate in enumerate(part[mid][:25], 1)
                             if identify(candidate) == target['identity']), 0) for name, part in stages.items()}
        rows.append(dict(molecule_id=mid, scaffold=target['scaffold'] or mid,
                         both_disjoint=target['train_scaffold_disjoint'] and target['e18096_scaffold_disjoint'], **ranks))

    def metrics(group, arm, base):
        result = summary(group, arm, base)
        for item in result['cutoffs'].values():
            item.update(gained=len(item['gained']), lost=len(item['lost']))
        return result

    order = tuple(stages)
    transitions = (*zip(order, order[1:]), ('terminal', 'C41'))
    groups = {}
    for name, group in (('all', rows), ('both_scaffold_disjoint', [r for r in rows if r['both_disjoint']])):
        groups[name] = dict(cases=len(group))
        if group:
            groups[name].update(stage_metrics={arm: metrics(group, arm, arm) for arm in order},
                                transitions={f'{a}_to_{b}': metrics(group, b, a) for a, b in transitions})
    if groups['both_scaffold_disjoint']['cases'] != bridge['both_scaffold_disjoint']:
        raise ValueError('Scaffold isolation did not reproduce in the independent scorer')
    result = dict(status='scored', policy=POLICY, cases=expected[0], scans=expected[1], groups=groups,
                  archive_ref=archive_ref, archive_seal_sha256=archive_pin, bridge_sha256=bridge_pin,
                  label_seal_sha256=pins['labels_seal'], source_stage_status=gpu['stage_status'],
                  competition_submission=False, individual_rows_exported=False, new_model_requests=0)
    raw = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), **result)), flush=True)


def build_grade(out, bridge_pin, archive_pin, bridge_ref=f'{OWNER}/{BRIDGE}/1', archive_ref=f'{OWNER}/{ARCHIVE}/1'):
    if (not re.fullmatch(rf'{OWNER}/{BRIDGE}/[1-9][0-9]*', bridge_ref)
            or not re.fullmatch(rf'{OWNER}/{ARCHIVE}/[1-9][0-9]*', archive_ref)
            or any(not re.fullmatch('[0-9a-f]{64}', pin) for pin in (bridge_pin, archive_pin))):
        raise ValueError('Expected exact completed J anonymous bridge and blind GPU archive')
    pins = qualification_pins()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    runtime = '\n\n'.join((
        'from collections import defaultdict', *qualification_runtime(common, ('RESULT', 'BASE_SHA')),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        functions(HERE / 'pc_guard_riken_archive.source', ('pc_guard_rankings',)),
        getsource(grade_archive),
        'grade_archive(inputs, Path("/kaggle/working"), '
        f'{pins!r}, {bridge_ref!r}, {bridge_pin!r}, {archive_ref!r}, {archive_pin!r})',
    )) + '\n'
    compile(runtime, GRADE, 'exec')
    meta = dict(id=f'{OWNER}/{GRADE}', title=GRADE, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[pins[k] for k in ('blind_ref', 'labels_ref', 'other_ref', 'other_qualification')]
                               + [bridge_ref, archive_ref],
                dataset_sources=[common['WHEEL'] + '/1', pins['folds_ref'], pins['compact_ref']],
                docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', outputs=[RESULT], individual_rows_exported=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    bridge = stages.add_parser('bridge')
    bridge.add_argument('--out', required=True, type=Path)
    bridge.add_argument('--version', type=int, default=1)
    archive = stages.add_parser('archive')
    archive.add_argument('--out', required=True, type=Path)
    archive.add_argument('--original', required=True, type=Path)
    archive.add_argument('--bridge-seal', required=True, type=Path)
    archive.add_argument('--bridge-pin', required=True)
    archive.add_argument('--bridge-ref', default=f'{OWNER}/{BRIDGE}/1')
    grade = stages.add_parser('grade')
    grade.add_argument('--out', required=True, type=Path)
    grade.add_argument('--bridge-pin', required=True)
    grade.add_argument('--archive-pin', required=True)
    grade.add_argument('--bridge-ref', default=f'{OWNER}/{BRIDGE}/1')
    grade.add_argument('--archive-ref', default=f'{OWNER}/{ARCHIVE}/1')
    args = vars(parser.parse_args())
    build = {'bridge': build_bridge, 'archive': build_archive, 'grade': build_grade}[args.pop('stage')]
    print(json.dumps(build(**args)))
