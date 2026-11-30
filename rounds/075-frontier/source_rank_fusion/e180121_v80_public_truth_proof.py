"""Prove public reconstruction of E180121 truth without transferring labels."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e180121_v80_source_held_archive as original
from e180121_v80_bridge_exact_mirror import BRIDGE_PIN, qualified_bridge
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / 'pipeline_candidates/first_formula/score_blind_pair.py'
RESULT = 'e180121_v80_truth_proof.json'
SLUG = 'enveda-075-e180121-v80-truth-proof'
COMPACT_NAME = 'e180_not_in_train.parquet'
LABEL_SEAL_NAME = 'e180121_score_only_labels_seal.json'
LABEL_NAME = 'e180121_score_only_labels.json'
POLICY = (
    'Bind all 299 exact anonymous E180121 acquisitions to public compact spectra copied by the historical '
    'panel builder. Require full float64 precursor and peak-array equality and a unique common normalized '
    'structure per group. Reproduce the earliest identical compact row and historical peak-count anchor. '
    'The whole-roster digest binds the canonical identity, raw connectivity, normalized generic scaffold '
    'and full legacy scan fingerprints, including the original collision energy. Compact data do not provide '
    'collision energy. Only aggregate evidence escapes; no ranking or prior-panel exposure flags are evaluated.'
)


def read_acquisitions(inputs, bridge_ref, bridge_pin):
    from math import isfinite

    import pyarrow.parquet as pq

    path = checked(mounted(inputs, bridge_ref, SEAL), bridge_pin)
    bridge = json.loads(path.read_bytes())
    if (bridge['status'] != 'BRIDGED' or bridge['labels_exported'] or bridge['competition_submission']
            or (bridge['cases'], bridge['scans'], bridge['scan_eV']) != (CASES, SCANS, ENERGIES)
            or bridge['train_identity_excluded'] or bridge['e18096_identity_excluded']
            or bridge['output_sha256']['test.parquet'] != QUERY_SHA):
        raise ValueError('The exact full qualified E180121 bridge is required')
    query = checked(path.with_name('test.parquet'), QUERY_SHA)
    rows = pq.read_table(query, columns=['molecule_id', 'spectrum_id', *SPECTRAL_FIELDS]).to_pylist()
    by_alias, scan_ids, energies = {}, set(), Counter()
    for row in rows:
        mid, sid = row['molecule_id'], row['spectrum_id']
        ce = row['collision_energy_ev']
        mzs, intensities = row['ms2_mzs'], row['ms2_normalized_intensities']
        if (not mid or not sid or sid in scan_ids or row['adduct'] != '[M+H]+'
                or row['ionization_mode'] != 'positive' or row['instrument_type'] != 'timsTOF'
                or row['base_peak_intensity'] != 1.0 or row['collision_energy_orig_units'] != 'eV'
                or not isinstance(row['collision_energy_orig'], str) or not row['collision_energy_orig'].strip()
                or not isfinite(row['precursor_mz']) or not ce or len(ce) != 1 or str(ce[0]) not in ENERGIES
                or len(mzs) != len(intensities) or len(mzs) < 3):
            raise ValueError('Unexpected acquisition fields in the frozen bridge')
        energies[str(ce[0])] += 1
        scan_ids.add(sid)
        by_alias.setdefault(mid, []).append(row)
    if (len(by_alias), len(scan_ids), dict(energies)) != (CASES, SCANS, ENERGIES):
        raise ValueError('The anonymous acquired roster or measured CE counts changed')
    return by_alias


def truth_row(smiles, identify):
    profile = describe(smiles)
    identity = identify(smiles)
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or profile is None or identity is None or profile[0] != identity[0]:
        raise ValueError('The official identity cannot be reproduced')
    Chem.RemoveStereochemistry(molecule)
    raw = Chem.MolToInchiKey(molecule)[:14]
    if len(raw) != 14:
        raise ValueError('The source connectivity cannot be reproduced')
    return dict(identity=identity, scaffold=profile[3], raw_connectivity=raw)


def roster_digest(by_alias, truth):
    if by_alias.keys() != truth.keys() or len({v['identity'] for v in truth.values()}) != CASES:
        raise ValueError('Expected one frozen structure for every anonymous molecule')
    binding = []
    for mid, rows in sorted(by_alias.items()):
        scan_pins = sorted(scan_digest(tuple(row[name] for name in SPECTRAL_FIELDS)) for row in rows)
        label = truth[mid]
        binding.append((mid, label['identity'], label['raw_connectivity'], label['scaffold'], scan_pins))
    raw = json.dumps(binding, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(raw).hexdigest()


def peak_signature(precursor, mzs, intensities):
    from math import isfinite

    import numpy as np

    mzs = np.asarray(mzs, dtype='<f8')
    intensities = np.asarray(intensities, dtype='<f8')
    if (not isfinite(precursor) or precursor <= 0 or mzs.ndim != 1 or mzs.shape != intensities.shape
            or len(mzs) < 3 or not np.isfinite(mzs).all() or not np.isfinite(intensities).all()):
        return None
    digest = sha256(np.asarray(precursor, dtype='<f8').tobytes())
    for array in (mzs, intensities):
        digest.update(array.tobytes())
    return digest.hexdigest()


def read_public_assignment(inputs, bridge_ref, bridge_pin, compact_ref, compact_pin):
    """Reconstruct scoring truth in memory and return a whole-roster commitment."""
    from collections import defaultdict

    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    by_alias = read_acquisitions(inputs, bridge_ref, bridge_pin)
    observed = {mid: [peak_signature(r['precursor_mz'], r['ms2_mzs'], r['ms2_normalized_intensities'])
                      for r in rows] for mid, rows in by_alias.items()}
    requested = {pin for group in observed.values() for pin in group}
    if None in requested or any(len(group) != len(set(group)) for group in observed.values()):
        raise ValueError('Historical deduplicated acquisition groups did not reproduce')
    compact = checked(mounted(inputs, compact_ref, COMPACT_NAME), compact_pin)
    columns = ['adduct', 'mode', 'precursor_mz', 'mzs', 'intensities', 'smiles', 'ik14']
    public = pq.read_table(compact, columns=columns)
    if public.num_rows != 14471:
        raise ValueError('The pinned source compact inventory changed')
    matches = defaultdict(dict)
    identify = identity_function()
    for ordinal, row in enumerate(public.to_pylist()):
        if row['adduct'] != '[M+H]+' or row['mode'] != 'positive':
            continue
        pin = peak_signature(row['precursor_mz'], row['mzs'], row['intensities'])
        if pin not in requested:
            continue
        identity = identify(row['smiles'])
        if identity is None:
            continue
        # The historical preparation deduplicated in source-row order by canonical key and exact peaks.
        matches[pin].setdefault(identity[0], (ordinal, len(row['mzs']), row['smiles'], row['ik14']))
    if set(matches) != requested:
        raise ValueError('Some frozen spectra did not bind to the pinned public compact projection')
    truth = {}
    for mid, pins in observed.items():
        common = set.intersection(*(set(matches[pin]) for pin in pins))
        if len(common) != 1:
            raise ValueError('The complete measured group does not identify exactly one canonical source structure')
        key, = common
        _, _, smiles, raw = min((matches[pin][key] for pin in pins), key=lambda row: (-row[1], row[0]))
        truth[mid] = truth_row(smiles, identify)
        if truth[mid]['raw_connectivity'] != raw:
            raise ValueError('The selected public compact anchor differs from its raw structural record')
    binding = dict(exact_compact_scan_bindings=sum(map(len, observed.values())),
                   distinct_peak_signatures=len(requested),
                   ambiguous_scan_signatures=sum(len(rows) > 1 for rows in matches.values()))
    return truth, binding, roster_digest(by_alias, truth)


def emit_proof(out, role, binding, truth_pin):
    report = dict(status='sealed', role=role, policy=POLICY, cases=CASES, scans=SCANS,
                  scan_eV=ENERGIES, query_sha256=QUERY_SHA, roster_truth_sha256=truth_pin,
                  labels_exported=False, individual_rows_exported=False, competition_submission=False, **binding)
    raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), **report)), flush=True)


def prove_reference(inputs, out, bridge_ref, bridge_pin, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    by_alias = read_acquisitions(inputs, bridge_ref, bridge_pin)
    path = checked(mounted(inputs, pins['labels_ref'], LABEL_SEAL_NAME), pins['labels_seal'])
    seal = json.loads(path.read_bytes())
    if ((seal['status'], seal['cases'], seal['query_sha256'], seal['label_sha256'], seal['compact_sha256'])
            != ('sealed', CASES, QUERY_SHA, pins['labels'], pins['compact'])):
        raise ValueError('The original private detached label lineage changed')
    labels = json.loads(checked(path.with_name(LABEL_NAME), pins['labels']).read_bytes())
    identify = identity_function()
    truth = {}
    for mid, row in labels.items():
        value = truth_row(row['smiles'], identify)
        key, formula = row['official_identity']
        if (value['identity'] != (key, tuple(tuple(atom) for atom in formula))
                or value['raw_connectivity'] != row['raw_connectivity']):
            raise ValueError('The original detached identity no longer reproduces')
        truth[mid] = value
    emit_proof(out, 'reference', dict(bridge_sha256=bridge_pin, original_labels_sha256=pins['labels'],
                                     compact_sha256=pins['compact']), roster_digest(by_alias, truth))


def prove_public(inputs, out, bridge_ref, bridge_pin, pins):
    _, binding, truth_pin = read_public_assignment(inputs, bridge_ref, bridge_pin, pins['compact_ref'], pins['compact'])
    emit_proof(out, 'public', dict(bridge_sha256=bridge_pin, compact_sha256=pins['compact'], **binding), truth_pin)


def proof_runtime(common, role):
    fields, = (ast.literal_eval(node.value) for node in ast.parse(LEGACY.read_text()).body
               if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SPECTRAL_FIELDS'
                                                      for t in node.targets))
    constants = dict(SEAL=original.SEAL, CASES=original.CASES, SCANS=original.SCANS, ENERGIES=original.ENERGIES,
                     QUERY_SHA=original.QUERY_SHA, LABEL_SEAL_NAME=LABEL_SEAL_NAME, LABEL_NAME=LABEL_NAME,
                     COMPACT_NAME=COMPACT_NAME, RESULT=RESULT, POLICY=POLICY, SPECTRAL_FIELDS=fields)
    role_functions = ((prove_reference,) if role == 'reference'
                      else (peak_signature, read_public_assignment, prove_public))
    return (
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest, sha256\n'
        'import json, subprocess, sys\nfrom pathlib import Path\nimport numpy as np\ninputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'],
        'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
        'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT = rdMolStandardize.TautomerEnumerator()',
        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE.parent / 'e180_holdout/select.py', ('generic_mol', 'describe')),
        functions(LEGACY, ('scan_digest',)),
        *map(getsource, (read_acquisitions, truth_row, roster_digest, emit_proof, *role_functions)),
    )


def build(out, role):
    pins = original.qualification_pins()
    receipt, _ = qualified_bridge()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    if role == 'reference':
        owner, bridge_ref = 'jiyujia', receipt['ref']
        kernels, datasets = [bridge_ref, pins['labels_ref']], [common['WHEEL'] + '/1']
    else:
        owner = 'zhuating'
        document = original.REFERENCES / '075-e180121-v80-acquisition-bridge-zhuating-2026-11-30.json'
        mirror = json.loads(document.read_bytes())
        bridge_ref = f'{owner}/{original.BRIDGE}/1'
        if (mirror['ref'] != bridge_ref or mirror['status'] != 'VERIFIED_BRIDGE' or mirror['kaggle_status'] != 'COMPLETE'
                or mirror['aggregate_sha256'] != BRIDGE_PIN or mirror['result'] != receipt['result']
                or mirror['competition_submission']):
            raise ValueError('The public assignment needs the verified same-owner byte-identical bridge')
        kernels, datasets = [bridge_ref], [common['WHEEL'] + '/1', pins['compact_ref']]
    slug = SLUG + '-' + role
    entry = f'prove_{role}(inputs, Path("/kaggle/working"), {bridge_ref!r}, {BRIDGE_PIN!r}, {pins!r})'
    runtime = '\n\n'.join((*proof_runtime(common, role), entry)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=kernels, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', role=role, outputs=[RESULT],
                         labels_exported=False, independent_public_binding=role == 'public'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('reference', 'public'))
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
