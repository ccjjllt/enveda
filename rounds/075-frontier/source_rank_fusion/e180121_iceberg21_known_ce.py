"""Replay the author's known-energy ICEBERG 2.1 on the fixed E180121 same-formula head."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_glacier_diagnostic_peaks as diagnostic
from e180121_v80_bridge_exact_mirror import qualified_bridge
import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as truth_proof
import e180121_v80_split_acquisition as held
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-e180121-iceberg21-known-ce'
BLIND_SEAL = 'e180121_iceberg21_known_ce_seal.json'
POSITIONS = 'e180121_iceberg21_known_ce_positions.json'
GRADE = 'e180121_iceberg21_known_ce_grade.json'
ASSET_RECEIPT = public_grade.REFS / '075-iceberg21-msg-simulation-assets-2026-12-01.json'
ROSTER_RECEIPT = public_grade.REFS / '075-catalog-glacier-training-exposure-2026-11-28.json'
ASSET_SEAL = 'iceberg21_msg_simulation_assets.json'
RUNTIME_SEAL = 'iceberg21_cpu_runtime.json'
GEN = 'iceberg21_msg_simulation_gen.ckpt'
INTEN = 'iceberg21_msg_simulation_inten_contr.ckpt'
SOURCE_ZIP = 'ms_pred_iceberg21_source.zip'
VIEWS = ('real', 'shift', 'paired_real', 'paired_wrong')
ION = '[M+H]+'
INSTRUMENT = 'QTOF'
POLICY = (
    'Frozen E180121 terminal v80 candidates, original APEX and strong-library protection. Only exchange the '
    'first position with one existing same-formula rank 2–5. Invoke the author MSG known-CE generator and '
    'contrastive intensity checkpoints at the exact measured precursor and eV, timsTOF mapped explicitly '
    'to QTOF. Use the existing GLACIER diagnostic peak objectives and decision thresholds unchanged. Compare '
    'measured spectra to a +0.073 Da shift, and to independently selected same-CE real-spectrum donors '
    'with a matched retained-peak budget. Model conditions and candidates are identical across all arms.'
)


def author_forward(generator, intensity, requests_path, reply_path):
    """Run the untouched native predictor in the sealed, separate Python ABI."""
    from importlib.metadata import version
    import json
    from pathlib import Path, PosixPath

    import numpy as np
    from rdkit import Chem
    import torch

    import ms_pred.common as common
    from ms_pred.iceberg.joint_model import JointModel

    torch.set_num_threads(2)
    allowed = ['pathlib.PosixPath']
    unsafe = {name for checkpoint in (generator, intensity)
              for name in torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)}
    if not unsafe <= set(allowed):
        raise ValueError('Unexpected checkpoint metadata class')
    with torch.serialization.safe_globals([PosixPath]):
        model = JointModel.from_checkpoints(generator, intensity).to('cpu').eval()
    rows = json.loads(Path(requests_path).read_bytes())
    prepared = {}
    for index, (literal, precursor, energy) in enumerate(rows):
        mol = Chem.MolFromSmiles(literal)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or any(
                atom.GetSymbol() not in common.VALID_ELEMENTS for atom in mol.GetAtoms()):
            continue
        prepared[index] = (Chem.MolToSmiles(mol), precursor, energy)
    indices = list(prepared)
    result = [None] * len(rows)
    with torch.inference_mode():
        for offset in range(0, len(indices), 8):
            part = indices[offset:offset + 8]
            smiles, precursors, energies = map(list, zip(*(prepared[index] for index in part), strict=True))
            outputs = model.predict_mol(
                smiles, precursor_mz=precursors, collision_eng=energies, adduct=['[M+H]+'] * len(part),
                instrument=['QTOF'] * len(part), threshold=0.0, device='cpu', max_nodes=100,
                adduct_shift=False, canonical_root_smi=True, binned_out=False,
            )['spec']
            for index, value in zip(part, outputs, strict=True):
                peaks = value.detach().cpu().numpy()
                if peaks.ndim != 2 or peaks.shape[1] != 2 or not np.isfinite(peaks).all():
                    raise ValueError('Invalid native ICEBERG prediction array')
                top = np.argsort(peaks[:, 1])[::-1][:100]
                result[index] = peaks[top].T.tolist()
    Path(reply_path).write_text(json.dumps(dict(
        spectra=result, attempted=len(indices), torch=version('torch'), rdkit=version('rdkit'),
        source_module=str(Path(common.__file__).resolve()), allowed_checkpoint_metadata=allowed,
    ), allow_nan=False) + '\n')


def native_predictions(tmp, requests):
    import os
    import subprocess
    import tarfile
    from zipfile import ZipFile

    asset = file_for(inputs, ASSET['ref'], ASSET_SEAL)
    runtime = file_for(inputs, RUNTIME['ref'], RUNTIME_SEAL)
    assets = json.loads(read_bytes_checked(asset, ASSET['seal']))
    environment = json.loads(read_bytes_checked(runtime, RUNTIME['seal']))
    if (assets['source']['commit'], assets['source']['sha256'], assets['checkpoints']) != (
            ASSET['commit'], ASSET['source_pin'], ASSET['checkpoints']):
        raise ValueError('Author code or checkpoints differ from the verified asset seal')
    python_archive, wheels_archive = (runtime.with_name(environment[kind]['filename']) for kind in ('python', 'wheelhouse'))
    for kind, transport in (('python', python_archive), ('wheelhouse', wheels_archive)):
        record = RUNTIME[kind]
        if environment[kind] != record or transport.stat().st_size != record['bytes'] or file_sha256(transport) != record['sha256']:
            raise ValueError(f'Offline {kind} transport differs from the verified seal')
    source_zip = asset.with_name(SOURCE_ZIP)
    checkpoints = [asset.with_name(name) for name in (GEN, INTEN)]
    if file_sha256(source_zip) != ASSET['source_pin'] or any(
            file_sha256(path) != assets['checkpoints'][path.name]['sha256'] for path in checkpoints):
        raise ValueError('Author model or repository bytes changed')

    source = tmp / ('ms-pred-' + ASSET['commit']) / 'src'
    with ZipFile(source_zip) as code:
        prefix = source.parent.name + '/src/ms_pred/'
        for entry in code.infolist():
            if entry.filename.startswith(prefix) and not entry.is_dir():
                if '..' in Path(entry.filename).parts:
                    raise ValueError('Unexpected path in author source archive')
                code.extract(entry, tmp)
    with tarfile.open(python_archive, 'r:*') as archive:
        archive.extractall(tmp, filter='data')
    python = tmp / 'python/bin/python3'
    if not python.resolve().is_relative_to(tmp) or not python.is_file():
        raise ValueError('Expected the relocated author-compatible Python interpreter')
    wheels, site = tmp / 'wheels', tmp / 'site'
    with ZipFile(wheels_archive) as archive:
        members = archive.namelist()
        if set(members) != set(environment['wheels']) or any(Path(name).name != name or not name.endswith('.whl') for name in members):
            raise ValueError('Offline wheel archive inventory differs from its seal')
        archive.extractall(wheels)
    wheel_paths = sorted(wheels.iterdir())
    if any(file_sha256(wheel) != environment['wheels'][wheel.name]['sha256'] for wheel in wheel_paths):
        raise ValueError('An individual wheel differs from the verified runtime')

    request_path, reply_path, forward_path = (tmp / name for name in ('requests.json', 'spectra.json', 'forward.py'))
    request_path.write_text(json.dumps(requests, allow_nan=False) + '\n')
    forward_path.write_text(FORWARD_CODE)
    env = dict(os.environ, PYTHONNOUSERSITE='1', DGLBACKEND='pytorch', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2', PIP_DISABLE_PIP_VERSION_CHECK='1', TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
               MPLBACKEND='Agg', MPLCONFIGDIR=str(tmp / 'matplotlib'), XDG_CACHE_HOME=str(tmp / 'cache'))
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    subprocess.run([str(python), '-m', 'pip', '--isolated', 'install', '--no-index', '--no-deps', '--target', str(site),
                    *map(str, wheel_paths)], env=env, check=True, timeout=1200)
    env['PYTHONPATH'] = os.pathsep.join(map(str, (site, source)))
    subprocess.run([str(python), str(forward_path), *map(str, checkpoints), str(request_path), str(reply_path)],
                   env=env, check=True, timeout=6600, cwd=tmp)
    response = json.loads(reply_path.read_bytes())
    spectra = response.pop('spectra')
    if (len(spectra) != len(requests) or Path(response.pop('source_module')).resolve() != source / 'ms_pred/common/__init__.py'
            or response['torch'] != RUNTIME['torch'] or response['rdkit'] != RUNTIME['rdkit']
            or response['allowed_checkpoint_metadata'] != RUNTIME['allowed_checkpoint_metadata']):
        raise ValueError('Author prediction did not use the sealed code and runtime')
    return dict(zip(requests, spectra, strict=True)), response


def blind(out):
    from tempfile import TemporaryDirectory

    import pyarrow.parquet as pq

    start = monotonic()
    path = file_for(inputs, CONFIG['bridge'], 'acquisition_bridge_seal.json')
    bridge = json.loads(read_bytes_checked(path, CONFIG['bridge_pin']))
    fields = ('molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz',
              'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities')
    table = pq.read_table(BytesIO(read_bytes_checked(path.with_name('test.parquet'), CONFIG['query'])),
                          columns=list(fields)).to_pylist()
    stock, archive, files = frozen_stock()
    scans = defaultdict(list)
    for row in sorted(table, key=lambda row: (row['molecule_id'], row['spectrum_id'])):
        if (row['adduct'], row['ionization_mode'], row['instrument_type']) != (ION, 'positive', 'timsTOF') \
                or row['collision_energy_ev'] not in ([20.], [40.], [60.]) \
                or not isfinite(row['precursor_mz']) or row['precursor_mz'] <= 0:
            raise ValueError('Changed measured acquisition condition')
        scans[row['molecule_id']].append(row)
    if scans.keys() != stock.keys() or (len(scans), len(table), bridge['status']) != (121, 299, 'BRIDGED'):
        raise ValueError('Exact stock and anonymous acquisitions do not align')
    evidence = pq.read_table(BytesIO(read_bytes_checked(archive / 'frozen_candidate_evidence.parquet',
                                                        files['frozen_candidate_evidence.parquet'])),
                             columns=['molecule_id', 'library_max']).to_pandas().groupby('molecule_id').library_max.max()
    apex = json.loads(read_bytes_checked(archive / 'pc_guard_apex_provenance.json',
                                        files['pc_guard_apex_provenance.json']))
    if apex['verified_both_sources'] is not True:
        raise ValueError('The original APEX provenance is incomplete')
    eligible, counts, requests = {}, Counter(), set()
    for mid, slate in stock.items():
        strength = evidence.get(mid)
        if apex['observed'].get(mid) is not False or strength is None or not isfinite(strength) or strength >= .825:
            counts['protected'] += 1
            continue
        distinct = {}
        for row in scans[mid]:
            distinct.setdefault(row['collision_energy_ev'][0], row)
        if len(distinct) < 2:
            counts['one_energy'] += 1
            continue
        composition = formula(slate[0])
        slots = {i: literal for i, literal in enumerate(slate[:5]) if composition and formula(literal) == composition}
        if len(slots) < 2:
            counts['no_same_formula_pair'] += 1
            continue
        eligible[mid] = (distinct, slots)
        requests.update((literal, row['precursor_mz'], energy) for energy, row in distinct.items()
                        for literal in slots.values())

    ordered = sorted(requests)
    with TemporaryDirectory(prefix='iceberg21-known-ce-') as directory:
        predicted, environment = native_predictions(Path(directory), ordered)
    donors = scan_donors(scans)
    records = {}
    for mid, (distinct, slots) in eligible.items():
        estimates = {(literal, ION, INSTRUMENT, energy): predicted[literal, row['precursor_mz'], energy]
                     for energy, row in distinct.items() for literal in slots.values()}
        decisions, energies, pairs = evaluate(list(distinct.values()), slots, estimates, donors)
        counts['scoreable'] += energies >= 2
        counts['paired'] += len(pairs) >= 2
        records[mid] = dict(slots=list(slots), energies=energies, donors=pairs, decisions=decisions)
    positions_pin = emit(out / POSITIONS, records)
    seal = dict(status='sealed', labels_mounted=False, competition_submission=False, policy=POLICY,
                asset_sha256=ASSET['seal'], runtime_sha256=RUNTIME['seal'], stock_sha256=STOCK_PIN,
                cases=len(stock), scans=len(table), counts=dict(counts), guarded_model_pairs=len(eligible),
                conditions=len(ordered), nonempty_conditions=sum(bool(value and any(value[1])) for value in predicted.values()),
                condition_sha256=sha256(json.dumps(ordered, allow_nan=False).encode()).hexdigest(),
                positions_sha256=positions_pin, environment=environment, seconds=round(monotonic() - start, 3))
    emit(out / BLIND_SEAL, seal)
    print(json.dumps(seal, allow_nan=False), flush=True)


def roster_exposure(truth, identify):
    """Calculate a released-roster proxy, conservatively including every known-CE train/validation ion."""
    import pandas as pd

    path = checked(mounted(inputs, ROSTER['ref'], 'MassSpecGym1.5.tsv'), ROSTER['sha256'])
    identities = {row['identity'] for row in truth.values()}
    scaffolds = {row['scaffold'] for row in truth.values()} - {None, ''}
    exposed_identities, exposed_scaffolds, processed = set(), set(), set()
    counts = Counter()
    columns = ['smiles', 'fold', 'simulation_challenge', 'collision_energy']
    for chunk in pd.read_csv(path, sep='\t', usecols=columns, chunksize=12000):
        chunk['collision_energy'] = pd.to_numeric(chunk['collision_energy'], errors='coerce')
        for row in chunk.itertuples(index=False):
            if (str(row.fold).strip().lower() not in ('train', 'val', 'valid', 'validation')
                    or str(row.simulation_challenge).strip().lower() not in ('true', '1', 'yes')
                    or not isfinite(float(row.collision_energy))):
                continue
            counts['selected_scans'] += 1
            if row.smiles in processed:
                continue
            processed.add(row.smiles)
            profile = describe(row.smiles) if isinstance(row.smiles, str) else None
            if profile is None:
                counts['unparseable_literals'] += 1
                continue
            if (identity := identify(row.smiles)) in identities:
                exposed_identities.add(identity)
            if profile[3] in scaffolds:
                exposed_scaffolds.add(profile[3])
    if counts['selected_scans'] == 0:
        raise ValueError('The released known-CE roster is empty')
    return exposed_identities, exposed_scaffolds, dict(counts, unique_literals=len(processed))


def grade(out, ref, pin):
    path = file_for(inputs, ref, BLIND_SEAL)
    seal = json.loads(read_bytes_checked(path, pin))
    if (seal['status'], seal['labels_mounted'], seal['competition_submission'], seal['policy'], seal['stock_sha256'],
            seal['cases'], seal['scans']) != ('sealed', False, False, POLICY, STOCK_PIN, 121, 299):
        raise ValueError('Unexpected blind seal')
    positions = json.loads(read_bytes_checked(path.with_name(POSITIONS), seal['positions_sha256']))
    stock, _, _ = frozen_stock()
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                      TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (truth_pin != TRUTH_SHA or truth.keys() != stock.keys() or not positions.keys() <= stock.keys()
            or len(positions) != seal['guarded_model_pairs'] or binding != dict(
                exact_compact_scan_bindings=299, distinct_peak_signatures=299, ambiguous_scan_signatures=0)):
        raise ValueError('The exact candidate and independent truth rosters differ')
    identify = identity_function()
    identities, scaffolds, roster = roster_exposure(truth, identify)
    groups = {'all': set(stock), 'released_identity_disjoint': {mid for mid, value in truth.items()
                                                               if value['identity'] not in identities}}
    groups['released_scaffold_and_identity_disjoint'] = {mid for mid in groups['released_identity_disjoint']
                                                        if truth[mid]['scaffold'] and truth[mid]['scaffold'] not in scaffolds}
    paired = {mid for mid, case in positions.items() if len(case['donors']) >= 2 and all(
        other != mid and other in truth and truth[mid]['identity'] != truth[other]['identity']
        for other, _ in case['donors'])}
    ranks = {mid: next((i for i, literal in enumerate(slate, 1) if identify(literal) == truth[mid]['identity']), 0)
             for mid, slate in stock.items()}
    result = {}
    for group, ids in groups.items():
        paired_scaffold = {mid for mid in ids & paired if truth[mid]['scaffold'] and all(
            truth[other]['scaffold'] and truth[other]['scaffold'] != truth[mid]['scaffold']
            for other, _ in positions[mid]['donors'])}
        group_summary = dict(cases=len(ids), paired=len(ids & paired), eligible=len(ids & positions.keys()),
                             scoreable_top1=0, scoreable_same_formula_2_to_5=0, metrics={}, comparisons={})
        for mid in ids & positions.keys():
            if positions[mid]['energies'] >= 2:
                group_summary['scoreable_top1'] += ranks[mid] == 1
                group_summary['scoreable_same_formula_2_to_5'] += ranks[mid] > 1 and ranks[mid] - 1 in positions[mid]['slots']
        for objective in OBJECTIVES:
            rows = {}
            for mid in sorted(ids):
                slate, case, before = stock[mid], positions.get(mid), ranks[mid]
                row = dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, stock=before, actions={})
                for view in VIEWS:
                    slot = case['decisions'][view][objective] if case else 0
                    if slot and (not 0 < slot < min(5, len(slate)) or slot not in case['slots']
                                 or formula(slate[0]) != formula(slate[slot])):
                        raise ValueError('A decision escapes the fixed same-formula head')
                    row[view] = slot + 1 if slot and before == 1 else 1 if slot and before == slot + 1 else before
                    row['actions'][view] = bool(slot)
                rows[mid] = row
            for view in VIEWS:
                cohort = [row for mid, row in rows.items() if not view.startswith('paired') or mid in paired]
                if cohort:
                    group_summary['metrics'][f'{view}/{objective}'] = aggregate(cohort, view, 'stock')
            for name, members, arm, control in (
                ('real_shift', ids, 'real', 'shift'),
                ('paired_real_wrong', ids & paired, 'paired_real', 'paired_wrong'),
                ('paired_distinct_scaffold', paired_scaffold, 'paired_real', 'paired_wrong'),
            ):
                if members:
                    group_summary['comparisons'][f'{name}/{objective}'] = aggregate(
                        [rows[mid] for mid in sorted(members)], arm, control)
        result[group] = group_summary
    report = dict(status='scored', blind_ref=ref, blind_sha256=pin, truth_sha256=truth_pin, groups=result,
                  roster=dict(**ROSTER, **roster, checkpoint_specific=False, exact_training_exposure_proven=False),
                  individual_rows_exported=False, competition_submission=False)
    emit(out / GRADE, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def file_sha256(path):
    from hashlib import file_digest

    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def aggregate(rows, arm, baseline):
    report = summary(rows, arm, baseline)
    for cutoff in report['cutoffs'].values():
        cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
    return dict(**report, actions=sum(row['actions'][arm] for row in rows))


def build(stage, out, runtime_receipt, asset_receipt, blind_receipt, version):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    config = held.frozen_config()
    bridge, _ = qualified_bridge()
    if bridge['aggregate_sha256'] != config['bridge_pin']:
        raise ValueError('The jiyujia bridge is not byte-identical to the archived zhuating bridge')
    config['bridge'] = bridge['ref']
    declarations = {name: globals()[name] for name in ('BLIND_SEAL', 'POSITIONS', 'GRADE', 'ASSET_SEAL', 'RUNTIME_SEAL',
                                                       'GEN', 'INTEN', 'SOURCE_ZIP', 'ION', 'INSTRUMENT', 'POLICY',
                                                       'VIEWS')}
    declarations.update(CONFIG=config, STOCK_PIN=diagnostic.STOCK_PIN, NATIVE_FILES=held.NATIVE_FILES,
                        BLIND_VIEWS=diagnostic.BLIND_VIEWS, OBJECTIVES=diagnostic.OBJECTIVES)
    prelude = ['import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import sha256\nfrom pathlib import Path\nfrom math import fsum,isfinite\n'
               'from time import monotonic\nfrom io import BytesIO,StringIO\nimport numpy as np\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")',
               functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
               'read_bytes_checked = checked',
               functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest', 'emit')),
               *map(getsource, (held.archive_manifest, held.split.e180_head.formula, diagnostic.frozen_stock))]
    mounts = [config['archive'], config['bridge']]
    datasets = []
    if stage == 'blind':
        asset = json.loads(asset_receipt.read_bytes())
        runtime = json.loads(runtime_receipt.read_bytes())
        source = asset['result']['source']
        checked_runtime = runtime['result']
        asset_inputs = {SOURCE_ZIP: source['sha256'],
                        **{key: value['sha256'] for key, value in asset['result']['checkpoints'].items()}}
        if ((asset['status'], asset['kaggle_status'], asset['result']['no_checkpoint_deserialization'])
                != ('VERIFIED_ASSET_SEAL', 'COMPLETE', True)
                or asset['result']['training']['supported_adducts'] != [ION]
                or asset['result']['training']['supported_instruments'] != ['Orbitrap', INSTRUMENT]
                or runtime['kaggle_status'] != 'COMPLETE' or checked_runtime['status'] != 'VERIFIED_NATIVE_CPU_RUNTIME'
                or checked_runtime['source_asset_seal_sha256'] != asset['aggregate_sha256']
                or checked_runtime['author_inputs'] != asset_inputs
                or checked_runtime['smoke']['allowed_checkpoint_metadata'] != ['pathlib.PosixPath']
                or checked_runtime['smoke']['checkpoint_weights_only'] is not True):
            raise ValueError('Need exact sealed author weights and a completed compatible offline runtime')
        if any(receipt['ref'].split('/')[0] != OWNER and OWNER not in receipt.get('verified_mount_owners', [])
               for receipt in (asset, runtime)):
            raise ValueError('Author weights and runtime mounts have not been verified for the E180121 archive owner')
        declarations.update(
            ASSET=dict(ref=asset['ref'], seal=asset['aggregate_sha256'], commit=source['commit'],
                       source_pin=source['sha256'], checkpoints=asset['result']['checkpoints']),
            RUNTIME=dict(ref=runtime['ref'], seal=runtime['aggregate_sha256'], python=checked_runtime['python'],
                         wheelhouse=checked_runtime['wheelhouse'], torch=checked_runtime['smoke']['versions']['torch'],
                         rdkit=checked_runtime['smoke']['versions']['rdkit'],
                         allowed_checkpoint_metadata=checked_runtime['smoke']['allowed_checkpoint_metadata']),
            FORWARD_CODE=getsource(author_forward) + '\n\nimport sys\nauthor_forward(*sys.argv[1:])\n',
        )
        mounts.extend((asset['ref'], runtime['ref']))
        datasets = [common['WHEEL'] + '/1']
        prelude.extend((common['METRIC_BOOTSTRAP'],
                        functions(FRONTIER / 'formula_fiddle/catalog_glacier_rank.py', ('clean_peaks', 'cosine')),
                        *map(getsource, (diagnostic.peak_matches, diagnostic.exclusive_signal, diagnostic.limit_peaks,
                                        diagnostic.scan_donors, diagnostic.evaluate, file_sha256, native_predictions, blind))))
        entry, slug, outputs = 'blind(out)', SLUG, [BLIND_SEAL, POSITIONS]
    else:
        receipt = json.loads(blind_receipt.read_bytes())
        truth = public_grade.verified_truth()
        roster = json.loads(ROSTER_RECEIPT.read_bytes())
        if ((receipt['status'], receipt['kaggle_status'], receipt['result']['policy']) != ('VERIFIED_BLIND', 'COMPLETE', POLICY)
                or not re.fullmatch(r'[a-f0-9]{64}', receipt['aggregate_sha256'])
                or (roster['source_status'], roster['source_receipt']['license']) != ('COMPLETE', 'MIT')):
            raise ValueError('Need the completed blind decisions and public roster source')
        declarations.update(TRUTH=truth, TRUTH_SHA=public_grade.TRUTH_SHA,
                            ROSTER=dict(ref=roster['source'], sha256=roster['source_receipt']['sha256'],
                                        revision=roster['source_receipt']['publisher_revision'],
                                        filters='released MSG 1.5; simulation challenge; known eV; train/validation; all ions'))
        prelude.extend((*truth_proof.proof_runtime(common, 'public'),
                        functions(HERE / 'npx_head_protection.py', ('summary',)),
                        *map(getsource, (roster_exposure, aggregate, grade))))
        mounts.extend((receipt['ref'], roster['source']))
        datasets = [common['WHEEL'] + '/1', truth['compact_ref']]
        entry, slug, outputs = f"grade(out, {receipt['ref']!r}, {receipt['aggregate_sha256']!r})", SLUG + '-score', [GRADE]
    constants = '\n'.join(f'{name} = {value!r}' for name, value in declarations.items())
    runtime = '\n\n'.join((*prelude, constants, entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime.encode(), dict(device='CPU', outputs=outputs,
                         labels_mounted=stage == 'grade'), version=version)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--runtime-receipt', type=Path)
    cli.add_argument('--asset-receipt', type=Path, default=ASSET_RECEIPT)
    cli.add_argument('--blind-receipt', type=Path)
    cli.add_argument('--version', type=int, default=1)
    args = cli.parse_args()
    if (args.stage == 'blind' and args.runtime_receipt is None) or (args.stage == 'grade' and args.blind_receipt is None):
        cli.error('the selected stage requires its verified upstream runtime or blind receipt')
    print(json.dumps(build(**vars(args)), allow_nan=False))
