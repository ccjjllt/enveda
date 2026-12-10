"""Repeat the frozen RIKEN64 sodium assay with the author's ICEBERG msg_all weights."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


REFS = Path(__file__).resolve().parents[3] / 'data/references'
SLUG = 'enveda-075-wave17-iceberg-all-riken64-na'
CPU_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
POLICY = ('Replay the 64 RIKEN native sodium cases with the same candidate positions, stock, original guards, '
          'and 0.05 margin as the archived GLACIER assay. Use author ICEBERG msg_all at measured eV and precursor '
          'with FTMS mapped to Orbitrap. Skip unsupported conditions. Compare measured with a +0.073 Da shift '
          'and the archived same-device, within-10-ppm donor when available. Only ranks 2–5 can move.')
OUTPUTS = {'SEAL': 'iceberg_all_sodium_seal.json', 'MOVES': 'iceberg_all_sodium_moves.json',
           'RESULT': 'iceberg_all_sodium_grade.json'}
BLIND_SOURCE_SHA = '3035166fbfaeb37ae26be6f0bd9c74b31e27008469cabfea41860f73c4e9c18a'
GRADE_SOURCE_SHA = '4807e324966c59e4cc447a44862f51791649ca40776c9e903aa5d3a6d54fa380'
ROSTER = 'jiyujia/enveda-075-glacier-exposure-source/1'
ROSTER_PIN = '50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a'


FORWARD = '''
from importlib.metadata import version
import json
from pathlib import Path, PosixPath
import sys

import numpy as np
from rdkit import Chem
import torch
import ms_pred.common as common
from ms_pred.iceberg.joint_model import JointModel

request, output, gen, intensity = map(Path, sys.argv[1:])
torch.set_num_threads(3)
allowed = {'pathlib.PosixPath'}
for checkpoint in (gen, intensity):
    if set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)) - allowed:
        raise ValueError(f'Unexpected checkpoint metadata in {checkpoint.name}')
with torch.serialization.safe_globals([PosixPath]):
    model = JointModel.from_checkpoints(str(gen), str(intensity)).to('cpu').eval()
rows = json.loads(request.read_bytes())
selected = []
predicted = [None] * len(rows)
for i, (smiles, _, _, _) in enumerate(rows):
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None and len(Chem.GetMolFrags(mol)) == 1 and all(a.GetSymbol() in common.VALID_ELEMENTS for a in mol.GetAtoms()):
        selected.append(i)
with torch.inference_mode():
    for start in range(0, len(selected), 8):
        block = selected[start:start + 8]
        smiles, parent, energy, device = map(list, zip(*(rows[i] for i in block), strict=True))
        spectra = model.predict_mol(smiles, precursor_mz=parent, collision_eng=energy,
                                     adduct=['[M+Na]+'] * len(block), instrument=device, threshold=0.,
                                     device='cpu', max_nodes=100, adduct_shift=False,
                                     canonical_root_smi=True, binned_out=False)['spec']
        for i, value in zip(block, spectra, strict=True):
            peaks = value.detach().cpu().numpy()
            if peaks.ndim != 2 or peaks.shape[1] != 2 or not np.isfinite(peaks).all():
                raise ValueError('Invalid author ICEBERG spectrum')
            peak_order = np.argsort(-peaks[:, 1], kind='stable')[:100]
            predicted[i] = peaks[peak_order].T.tolist()
output.write_text(json.dumps(dict(spectra=predicted, torch=version('torch'), rdkit=version('rdkit'),
                                 code=str(Path(common.__file__).resolve())), allow_nan=False))
'''


NATIVE = '''
def condition(scan):
    import re

    values = scan.get('ce_ev') or []
    if len(values) != 1:
        units = norm(scan.get('ce_units'))
        text = str(scan.get('ce_orig') or '').strip()
        values = [float(text)] if units == 'ev' and re.fullmatch(r'[0-9]+(?:[.][0-9]+)?', text) else []
    instrument = norm(scan['instrument'])
    if 'icr' in instrument or not values:
        return None
    energy = float(values[0])
    return (float(scan['prec']), energy, 'Orbitrap') if math.isfinite(energy) and 0 < energy <= 150 else None


def entropy_similarity(measured, prediction, precursor):
    parts = []
    for masses, intensities in (measured, prediction):
        mass, intensity = (np.asarray(column, dtype=float) for column in (masses, intensities))
        keep = np.isfinite(mass) & np.isfinite(intensity) & (mass >= 20.) & (mass < precursor - .5) & (intensity > 0)
        mass, intensity = mass[keep], intensity[keep]
        if not len(mass):
            return None
        order = np.argsort(mass, kind='stable')
        intensity = intensity[order] / intensity.sum()
        entropy = -np.dot(intensity, np.log(intensity))
        if entropy < 3:
            intensity **= .25 + .25 * entropy
            intensity /= intensity.sum()
        parts.append((mass[order], intensity))
    a, x = parts[0]
    b, y = parts[1]
    lo = np.searchsorted(b, a - .015, 'left')
    hi = np.searchsorted(b, a + .015, 'right')
    pairs = sorted((abs(a[i] - b[j]), i, j) for i in range(len(a)) for j in range(lo[i], hi[i]))
    used_a, used_b = set(), set()
    similarity = 0.
    for _, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        total = x[i] + y[j]
        similarity += total * math.log2(total) - x[i] * math.log2(x[i]) - y[j] * math.log2(y[j])
        used_a.add(i)
        used_b.add(j)
    return float(np.clip(similarity / 2., 0., 1.))


def author_spectra(inputs, conditions, *, deadline=None):
    import os
    import tarfile
    from tempfile import TemporaryDirectory
    from time import time
    from zipfile import ZipFile

    runtime = pin(kernel_file(inputs, RUNTIME['ref'], 'iceberg21_cpu_runtime.json'), RUNTIME['seal'])
    asset = pin(kernel_file(inputs, MODEL_REF, 'iceberg21_msg_all_assets.json'), MODEL_SEAL)
    environment = json.loads(runtime.read_bytes())
    python_archive, wheels_archive = [pin(runtime.with_name(environment[k]['filename']), environment[k]['sha256'])
                                      for k in ('python', 'wheelhouse')]
    source_zip = pin(asset.with_name('ms_pred_iceberg21_source.zip'), PINS['source'])
    checkpoints = [pin(asset.with_name(name), PINS[name]) for name in MODEL_FILES]
    with TemporaryDirectory(prefix='iceberg-msg-all-na-') as directory:
        work = Path(directory)
        source = work / f'ms-pred-{MODEL_COMMIT}' / 'src'
        with ZipFile(source_zip) as code:
            prefix = source.parent.name + '/src/ms_pred/'
            for member in code.infolist():
                if member.filename.startswith(prefix) and not member.is_dir():
                    if '..' in Path(member.filename).parts:
                        raise ValueError('Unexpected author source archive path')
                    code.extract(member, work)
        with tarfile.open(python_archive, 'r:*') as archive:
            archive.extractall(work, filter='data')
        python = work / 'python/bin/python3'
        wheels, site = work / 'wheels', work / 'site'
        with ZipFile(wheels_archive) as archive:
            names = archive.namelist()
            if set(names) != set(environment['wheels']) or any(Path(n).name != n for n in names):
                raise ValueError('Unexpected offline wheel inventory')
            archive.extractall(wheels)
        for wheel in wheels.iterdir():
            pin(wheel, environment['wheels'][wheel.name]['sha256'])
        env = dict(os.environ, PYTHONNOUSERSITE='1', DGLBACKEND='pytorch', OMP_NUM_THREADS='3',
                   OPENBLAS_NUM_THREADS='3', MKL_NUM_THREADS='3', TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',
                   MPLBACKEND='Agg', MPLCONFIGDIR=str(work / 'matplotlib'))
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        subprocess.run([str(python), '-m', 'pip', '--isolated', 'install', '--no-index', '--no-deps',
                        '--target', str(site), *map(str, sorted(wheels.iterdir()))], check=True, timeout=600, env=env)
        env['PYTHONPATH'] = os.pathsep.join(map(str, (site, source)))
        request, response, script = [work / name for name in ('requests.json', 'response.json', 'forward.py')]
        request.write_text(json.dumps(conditions, allow_nan=False))
        script.write_text(FORWARD_CODE)
        timeout = 3600 if deadline is None else deadline - time() - 30
        if timeout <= 0:
            raise TimeoutError('No remaining time for author spectrum inference')
        subprocess.run([str(python), str(script), str(request), str(response), *map(str, checkpoints)],
                       check=True, cwd=work, timeout=timeout, env=env)
        report = json.loads(response.read_bytes())
        if (Path(report.pop('code')).resolve() != source / 'ms_pred/common/__init__.py'
                or report['torch'] != RUNTIME['torch'] or report['rdkit'] != RUNTIME['rdkit']):
            raise ValueError('Unexpected ICEBERG code or ABI')
        return dict(zip(conditions, report.pop('spectra'), strict=True)), report


def native_scores(inputs, requests):
    from time import monotonic

    start = monotonic()
    retained = {row['mid']: [(info, scan) for scan in row['spectra'] if (info := condition(scan)) is not None]
                for row in requests}
    conditions = sorted({(smiles, *info) for row in requests for smiles in row['cands']
                         for info, _ in retained[row['mid']]})
    if not conditions:
        raise ValueError('No RIKEN sodium scans have measured supported conditions')
    print('[iceberg-na] measured candidate conditions', len(conditions), flush=True)
    prediction, environment = author_spectra(inputs, conditions)
    outputs = {}
    for row in requests:
        evidence = retained[row['mid']]
        scores = {}
        for smiles in row['cands']:
            values = []
            for info, scan in evidence:
                spectrum = prediction[smiles, *info]
                if spectrum is not None:
                    value = entropy_similarity((scan['mz'], scan['it']), spectrum, scan['prec'])
                    if value is not None:
                        values.append(value)
            scores[smiles] = float(np.mean(values)) if values and len(values) == len(evidence) else None
        outputs[row['mid']] = scores
    model = dict(device='CPU', requests=len(requests), finite=sum(v is not None for s in outputs.values() for v in s.values()),
                 predictions=len(conditions), predicted=sum(value is not None for value in prediction.values()),
                 unsupported_scan_views=sum(len(row['spectra']) - len(retained[row['mid']]) for row in requests),
                 seconds=monotonic() - start, **environment)
    return outputs, model
'''


EXPOSURE = '''
def msg_generic_cores(smiles, tautomer):
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    Chem.RemoveStereochemistry(mol)
    structures = [mol]
    try:
        structures.append(tautomer.Canonicalize(mol))
    except (RuntimeError, ValueError):
        pass
    generic = set()
    for structure in structures:
        try:
            core = MurckoScaffold.GetScaffoldForMol(structure)
            if core.GetNumAtoms():
                generic.add(code_hash('generic-scaffold/' + Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))))
        except (RuntimeError, ValueError):
            continue
    return generic


def msg_released_roster(inputs, identify):
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    if ROSTER_SEAL_PIN:
        seal = pin(kernel_file(inputs, ROSTER, 'msg_public_roster_seal.json'), ROSTER_SEAL_PIN)
        manifest = json.loads(seal.read_bytes())
        compact = pin(seal.with_name('msg_public_roster_smiles.json'), manifest['roster_sha256'])
        literals = set(json.loads(compact.read_bytes()))
        if len(literals) != manifest['unique_smiles']:
            raise ValueError('Released MassSpecGym structure roster differs from its seal')
    else:
        table = pin(kernel_file(inputs, ROSTER, 'MassSpecGym1.5.tsv'), ROSTER_PIN)
        csv.field_size_limit(32 * 1024 * 1024)
        with table.open(encoding='utf-8', newline='') as source:
            reader = csv.DictReader(source, delimiter='\\t')
            if 'smiles' not in reader.fieldnames:
                raise ValueError('Released MassSpecGym roster lacks SMILES')
            literals = {row['smiles'] for row in reader if row['smiles']}
    identities, cores = set(), set()
    tautomer = rdMolStandardize.TautomerEnumerator()
    missing_id, missing_core = 0, 0
    for smiles in literals:
        key = identify(smiles)
        if key is not None:
            identities.add(key)
        else:
            missing_id += 1
        arm = msg_generic_cores(smiles, tautomer)
        cores.update(arm)
        missing_core += not arm
    audit = dict(released_smiles=len(literals), unresolved_identities=missing_id,
                 literals_without_resolved_cyclic_core=missing_core, all_released_folds=True,
                 source=ROSTER, sha256=ROSTER_PIN)
    return identities, cores, audit
'''


def receipt(name):
    return json.loads((REFS / name).read_bytes())


def replace_once(source, previous, replacement):
    if source.count(previous) != 1:
        raise ValueError(f'Expected one pinned replacement of {previous[:100]!r}')
    return source.replace(previous, replacement, 1)


def read_original(path, grade):
    if grade:
        source = path.read_text()
    else:
        source = '\n\n'.join(''.join(cell['source']) for cell in json.loads(path.read_text())['cells']
                             if cell['cell_type'] == 'code')
    wanted = GRADE_SOURCE_SHA if grade else BLIND_SOURCE_SHA
    if sha256(source.encode()).hexdigest() != wanted:
        raise ValueError('The original assay source does not match the pinned Kaggle version')
    return source


def build(role, original, out, owner, blind_seal, blind_version, runtime_bridge, roster_bridge, aggregate_only=False):
    grade = role == 'grade'
    if aggregate_only and not grade:
        raise ValueError('Aggregate-only is available for sealed grading')
    if grade and (not blind_seal or len(blind_seal) != 64):
        raise ValueError('Grade requires a completed blind seal')
    source = read_original(original, grade)
    tree = ast.parse(source)
    call = tree.body[-1]
    config = ast.literal_eval(call.value.args[2])
    source = '\n'.join(source.splitlines()[:call.lineno - 1]) + '\n'
    model = receipt('075-wave15-iceberg-msg-all-tensor-comparison-2026-12-09.json')
    runtime = receipt('075-iceberg21-cpu-runtime-2026-12-01.json')
    model_files = [model['checkpoints'][model['roles'][kind][0]] for kind in ('generator', 'intensity')]
    runt = dict(ref=runtime['ref'], seal=runtime['aggregate_sha256'], torch=runtime['result']['smoke']['versions']['torch'],
                rdkit=runtime['result']['smoke']['versions']['rdkit'])
    pins = {row['output']: row['sha256'] for row in model_files}
    pins.update(source=model['source']['sha256'], wheelhouse=runtime['result']['wheelhouse']['sha256'])
    model_ref, model_seal = model['ref'], model['report_sha256']
    if runtime_bridge is not None:
        bridge_bytes = runtime_bridge.read_bytes()
        bridge = json.loads(bridge_bytes)
        if (bridge['status'] != 'VERIFIED_NATIVE_CPU_RUNTIME' or bridge['competition_inputs']
                or bridge['smoke']['adduct'] != '[M+Na]+' or bridge['smoke']['finite_positive_peaks'] < 1
                or any(bridge['author_inputs'].get(row['output']) != row['sha256'] for row in model_files)
                or bridge['author_inputs']['ms_pred_iceberg21_source.zip'] != pins['source']):
            raise ValueError('Expected exact author weights and successful native sodium bridge smoke')
        model_ref, model_seal = bridge['source_asset'], bridge['source_asset_seal_sha256']
        runt = dict(ref=model_ref, seal=sha256(bridge_bytes).hexdigest(), torch=bridge['smoke']['versions']['torch'],
                    rdkit=bridge['smoke']['versions']['rdkit'])
        pins['wheelhouse'] = bridge['wheelhouse']['sha256']
    roster, roster_seal = ROSTER, None
    if roster_bridge is not None:
        roster_bytes = roster_bridge.read_bytes()
        released = json.loads(roster_bytes)
        if (released['status'] != 'SEALED_PUBLIC_MSG_ROSTER' or released['source']['sha256'] != ROSTER_PIN
                or released['competition_inputs'] or released['unique_smiles'] < 1000):
            raise ValueError('Expected the pinned public MassSpecGym roster export')
        roster, roster_seal = f'{owner}/enveda-075-wave17-msg-public-roster/1', sha256(roster_bytes).hexdigest()
    defs = dict(**OUTPUTS, POLICY=POLICY, PINS=pins, RUNTIME=runt, MODEL_REF=model_ref,
                MODEL_SEAL=model_seal, MODEL_COMMIT=model['source']['commit'],
                MODEL_FILES=[row['output'] for row in model_files], FORWARD_CODE=FORWARD,
                ROSTER=roster, ROSTER_PIN=ROSTER_PIN, ROSTER_SEAL_PIN=roster_seal)
    mounts = [config['archive']['archive_ref'], config['prep']['ref']]
    competition = []
    slug = SLUG + ('-summary' if aggregate_only else '-grade') if grade else SLUG
    if grade:
        config['blind'] = (f'{owner}/{SLUG}/{blind_version}', blind_seal)
        mounts.append(config['blind'][0])
        competition.append('enveda-CASMI26-molecule-id-mass-spectra')
        source = replace_once(source, "arms = {'real'}", "arms = {'real', 'shift'}")
        source = replace_once(source, "paired_real=metrics(paired, 'paired_real', 'stock'),",
                              "shift=metrics(rows, 'shift', 'stock'), paired_real=metrics(paired, 'paired_real', 'stock'),")
    if grade and not aggregate_only:
        mounts.append(roster)
        source = replace_once(source, '    identify, chemistry = identity_function(), chemistry_factory()\n',
                              '    identify, chemistry = identity_function(), chemistry_factory()\n'
                              '    seen_ids, seen_cores, exposure = msg_released_roster(inputs, identify)\n')
        source = replace_once(source, '                   truth_in_scope=stock_rank - 1 in positions)\n',
                              '                   truth_in_scope=stock_rank - 1 in positions,\n'
                              '                   outside_msg_identity=answer not in seen_ids,\n'
                              '                   outside_msg_core=info[1] not in seen_cores)\n')
        source = replace_once(source, "    print(json.dumps(dict(result_sha256=dump(out / RESULT, result), **result), allow_nan=False), flush=True)",
                              "    novel = [row for row in rows if row['outside_msg_identity'] and row['outside_msg_core']]\n"
                              "    result['released_msg_roster'] = exposure\n"
                              "    result['msg_identity_absent'] = metrics([r for r in rows if r['outside_msg_identity']], 'real', 'stock')\n"
                              "    result['msg_identity_and_core_absent'] = {arm: metrics(novel, arm, 'stock') for arm in ('real', 'shift')}\n"
                              "    print(json.dumps(dict(result_sha256=dump(out / RESULT, result), **result), allow_nan=False), flush=True)")
        source += '\n' + EXPOSURE
    if not grade:
        native = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'native_scores')
        source = replace_once(source, ast.get_source_segment(source, native), NATIVE.strip())
        prefix = "    scans = sodium_scans(inputs, config, aliases, stock)\n"
        source = replace_once(source, prefix, prefix + "    for views in scans.values():\n"
                              "        views['shift'] = [dict(scan, mz=[m + .073 for m in scan['mz']]) for scan in views['real']]\n")
        mounts.extend((config['archive']['bridge_ref'], model_ref, runt['ref']))
    constants = '\n'.join(f'{name} = {value!r}' for name, value in defs.items())
    entry = source + '\n' + constants + '\n\n' + f'{role}(inputs, out, {config!r})\n'
    compile(entry, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    competition_sources=competition, dataset_sources=['metric/rdkit-2026-3-3-wheel/1'],
                    kernel_sources=list(dict.fromkeys(mounts)))
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('blind', 'grade'))
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='qingyu1232')
    parser.add_argument('--blind-seal')
    parser.add_argument('--blind-version', type=int, default=1)
    parser.add_argument('--runtime-bridge', type=Path)
    parser.add_argument('--roster-bridge', type=Path)
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    build(args.role, args.original, args.out, args.owner, args.blind_seal, args.blind_version,
          args.runtime_bridge, args.roster_bridge, args.aggregate_only)
