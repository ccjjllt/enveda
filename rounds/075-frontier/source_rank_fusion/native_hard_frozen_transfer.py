"""Score earlier reciprocal models on the sealed high-similarity isomer holdout."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import native_hard_isomer_inventory as hard
import native_reciprocal_fragment_likelihood as fragment
import native_reciprocal_kernel as kernel
import native_reciprocal_pair_fit as paired


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-hard-frozen-model-transfer'
RESULT = 'native_hard_frozen_transfer_result.json'
ROWS = 'native_hard_frozen_transfer_rows.json'
SCOPE = ('Evaluate the original frozen fits on measured 40 eV protonated timsTOF pairs, at least .60 in both archived '
         'Morgan and model-fingerprint similarity. The measured held roles exclude prior fit identities, aliases and '
         'generic scaffold closures. The candidates are the two observed structures. No fitting or target tuning.')


def read_role(inputs, spec, role):
    import pyarrow.parquet as pq
    from rdkit import Chem, DataStructs, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    path = mounted(inputs, spec['ref'], DATA_SEAL)
    seal = load_json(path, spec['sha256'])
    n, _, _ = PAIR_COUNTS[role]
    if (role != 'validation' or seal['role'] != role or seal['threshold'] != .6 or seal['held_fold'] != 4
            or seal['status'] != 'sealed' or seal['reciprocal_pairs'] != n or seal['models_trained'] != 0
            or seal['competition_submission'] is not False or tuple(seal['channel']) != ION_CHANNEL
            or set(seal['outputs']) != {STRUCTURES, SCANS, PAIRS}):
        raise ValueError('Measured hard-isomer holdout role changed')
    structs, scans, pairs = (pq.read_table(check_file(path.with_name(name), seal['outputs'][name])).to_pylist()
                             for name in (STRUCTURES, SCANS, PAIRS))
    expected = {r['molecule_id']: r for r in structs}
    if len(pairs) != n or len(expected) != len(structs) or len(structs) != len(scans) or len(structs) != 2 * n:
        raise ValueError('Measured hard-isomer roster size changed')
    supply_pin = seal['source_archive']
    supply = mounted(inputs, supply_pin['ref'], SUPPLY_MANIFEST)
    manifest = load_json(supply, supply_pin['sha256'])
    if manifest['rdkit'] != rdBase.rdkitVersion or manifest['pair_export_count'] != 13450:
        raise ValueError('The released candidate graph inventory changed')
    source = supply.with_name(SUPPLY_ROWS)
    if digest(source) != manifest['pair_export_sha256']:
        raise ValueError('Candidate graph inventory digest differs')
    candidates = {}
    with source.open() as stream:
        for line in stream:
            item = json.loads(line)
            for side in ('left', 'right'):
                record = item[side]
                key = record['key']
                if key in expected:
                    descriptor = {k: record[k] for k in ('smiles', 'formula', 'mass', 'fold')}
                    if candidates.setdefault(key, descriptor) != descriptor:
                        raise ValueError('One held graph has conflicting archived representations')
    if candidates.keys() != expected.keys():
        raise ValueError('Could not recover the graph of every held candidate')
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    for key, archived in candidates.items():
        held = expected[key]
        mol = Chem.MolFromSmiles(archived['smiles'])
        if (mol is None or archived['fold'] != 4 or archived['formula'] != held['neutral_formula']
                or not isclose(archived['mass'], held['neutral_exact_mass_da'], abs_tol=1e-6, rel_tol=0)
                or DataStructs.BitVectToBinaryText(generator.GetFingerprint(mol)) != held['morgan_r2_1024']):
            raise ValueError('The graph and the frozen model fingerprint disagree')
    return seal, structs, scans, pairs, {key: r['smiles'] for key, r in candidates.items()}


def grade(inputs, out, pins):
    import numpy as np

    start = monotonic()
    fit = {}
    for model in ('kernel', 'fragment'):
        spec = pins[model]
        path = mounted(inputs, spec['ref'], KERNEL_MANIFEST if model == 'kernel' else FRAGMENT_MODEL)
        receipt = load_json(path, spec['sha256'])
        if (receipt['status'] != 'sealed' or receipt['scope'] != 'fit_only' or receipt['train'] != pins['original_train']
                or receipt['train_pairs'] != 665 or receipt['competition_submission'] is not False):
            raise ValueError('A frozen fit differs from the original scored model')
        fit[model] = receipt, path
    kernel_fit, kernel_path = fit['kernel']
    fragment_fit, _ = fit['fragment']
    if (kernel_fit['policy'] != KERNEL_POLICY or kernel_fit['ridge'] != RIDGE
            or fragment_fit['policy'] != FRAGMENT_POLICY or fragment_fit['train_formula_count'] != 513):
        raise ValueError('An earlier method or training setting changed')
    seal, pairs, peaks, differences = kernel_features(inputs, pins['held'], 'validation')
    fragment_seal, outcomes = observed_pairs(inputs, pins['held'], 'validation')
    if (seal != fragment_seal or seal['source_audit'] != pins['audit']
            or seal['external_exclusion']['old_fits']['reciprocal'] != dict(ref=pins['original_train']['ref'], identities=1330)
            or len(pairs) != len(outcomes) or len({pair['neutral_formula'] for pair in pairs}) != 50):
        raise ValueError('Hard holdout or prior model isolation differs')
    indexes = np.arange(peaks.shape[0]).reshape(-1, 2)[:, ::-1].ravel()
    with np.load(check_file(kernel_path.with_name(WEIGHTS), kernel_fit['weights']), allow_pickle=False) as weights:
        measured = predict_margins(peaks, differences, weights)
        reversed_peaks = predict_margins(peaks[indexes], differences, weights)
        empty = predict_margins(peaks * 0, differences, weights)
    for arm in KERNEL_ARMS:
        if (not np.isfinite(measured[arm]).all() or np.any(empty[arm])
                or not np.allclose(reversed_peaks[arm], -measured[arm][:, ::-1], atol=1e-12, rtol=0)):
            raise ValueError('Kernel empty or exactly swapped control differs')
    rows = []
    for index, (pair, (other, shared, real, zero)) in enumerate(zip(pairs, outcomes, strict=True)):
        if (pair['pair_id'] != other['pair_id'] or pair['shared_scaffold'] != shared
                or not .6 <= pair['morgan_tanimoto'] < 1. or pair['collision_energy_ev'] != 40):
            raise ValueError('Two scoring paths consumed different measured pairs')
        row = dict(pair_id=pair['pair_id'], formula=pair['neutral_formula'], eV=40, same_scaffold=shared,
                   morgan_tanimoto=pair['morgan_tanimoto'], fragment_supported=bool(real))
        for arm in KERNEL_ARMS:
            row.update({f'kernel_{arm}_{name}': arrays[arm][index].tolist() for name, arrays in
                        zip(VIEWS, (measured, reversed_peaks, empty), strict=True)})
        for arm in FRAGMENT_ARMS:
            model = fragment_fit['fitting']
            control = ((margins(real, model, arm), margins(real[::-1], model, arm), margins((zero, zero), model, arm))
                       if real else ((0., 0.),) * 3)
            if control[2] != (0., 0.) or control[1] != tuple(-x for x in control[0][::-1]):
                raise ValueError('Fragment empty or exactly swapped control differs')
            row.update({f'fragment_{arm}_{name}': value for name, value in zip(VIEWS, control, strict=True)})
        rows.append(row)
    arms = [f'kernel_{arm}' for arm in KERNEL_ARMS] + [f'fragment_{arm}' for arm in FRAGMENT_ARMS]
    metrics = {arm: {view: compare(rows, f'{arm}_{view}', None) for view in VIEWS} for arm in arms}
    supported = [r for r in rows if r['fragment_supported']]
    shared_rows = [r for r in rows if r['same_scaffold']]
    paired_arms = ('kernel_endpoint', 'fragment_bridge_likelihood')
    cohorts = {'all': metrics, 'same_scaffold': {arm: {view: compare(shared_rows, f'{arm}_{view}', None)
                                                     for view in VIEWS} for arm in arms}}
    if supported:
        cohorts['fragment_supported'] = {arm: {view: compare(supported, f'{arm}_{view}', None)
                                              for view in VIEWS} for arm in arms}
    contrasts = {arm: {view: compare(rows, f'{arm}_real', f'{arm}_{view}') for view in ('zero', 'swap')}
                 for arm in paired_arms}
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    table.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False) + '\n')
    receipt = dict(status='scored', scope=SCOPE, held=pins['held'], models={k: pins[k] for k in fit},
                   held_pairs=len(rows), held_formulas=50, same_scaffold_pairs=len(shared_rows),
                   fragment_supported_pairs=len(supported), prior_fit_formula_union_overlap=seal['prior_fit_formula_overlap'],
                   cohorts=cohorts, contrasts=contrasts, rows=artifact(table), models_trained=0,
                   competition_submission=False, seconds=round(monotonic() - start, 3))
    (out / RESULT).write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(json.dumps(receipt, allow_nan=False), flush=True)


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    hard_record = json.loads((REFS / '075-native-hard-pairs-m060-2026-11-29.json').read_bytes())['data']['validation']
    s = hard_record['seal']
    n = s['cohorts']['validation']
    if (hard_record['ref'] != 'jiyujia/enveda-075-native-hard-pairs-m060-validation/1'
            or s['status'] != 'sealed' or s['role'] != 'validation' or s['threshold'] != .6
            or s['competition_submission'] is not False or s['models_trained'] != 0 or s['held_fold'] != 4
            or s['source_archive']['ref'] != 'jiyujia/enveda-075-dual-energy-pair-supply/2'
            or (n['pairs'], n['formulas'], n['same_scaffold_pairs']) != (51, 50, 45)):
        raise ValueError('Expected the exact measured hard holdout')
    receipts = {kind: json.loads((REFS / f'075-{name}-2026-11-29.json').read_bytes()) for kind, name in
                (('kernel', 'native-reciprocal-kernel'), ('fragment', 'native-fragment-likelihood'))}
    model_refs = {'kernel': f'jiyujia/{kernel.FIT_SLUG}/1', 'fragment': f'jiyujia/{fragment.FIT_SLUG}/1'}
    train = receipts['kernel']['fit']['train']
    for kind, r in receipts.items():
        if r['status'] != 'VERIFIED' or r['ref'] != model_refs[kind] or r['fit']['train'] != train:
            raise ValueError('Expected exact independently verified frozen fits')
    pins = dict(held={k: hard_record[k] for k in ('ref', 'sha256')}, audit=s['source_audit'], original_train=train,
                **{kind: dict(ref=r['ref'], sha256=r['fit_sha256']) for kind, r in receipts.items()})
    constants = {k: globals()[k] for k in ('SCOPE', 'RESULT', 'ROWS')}
    constants.update(SUPPLY_ROWS=hard.SUPPLY_ROWS, SUPPLY_MANIFEST=hard.SUPPLY_MANIFEST, KERNEL_MANIFEST=kernel.MANIFEST,
                     KERNEL_POLICY=kernel.PROTOCOL, FRAGMENT_POLICY=fragment.POLICY, FRAGMENT_MODEL=fragment.MODEL,
                     KERNEL_ARMS=kernel.ARMS, FRAGMENT_ARMS=fragment.ARMS, RIDGE=kernel.RIDGE, WEIGHTS=kernel.WEIGHTS,
                     PAIR_COUNTS={'validation': (n['pairs'], n['formulas'], n['same_scaffold_pairs'])})
    constants.update({k: getattr(fragment, k) for k in ('ION_CHANNEL', 'ELEMENT_MASS', 'PROTON', 'MAX_ATOMS', 'MAX_BRIDGES',
                                                       'MAX_RING_PAIRS', 'MAX_MASSES', 'MAX_PEAKS', 'ABSENT',
                                                       'MIN_FRAGMENT', 'MIN_LOSS', 'ABSENT_WEIGHT', 'VIEWS')})
    constants.update({k: getattr(paired, k) for k in ('DATA_SEAL', 'STRUCTURES', 'SCANS', 'PAIRS', 'SOURCE', 'INSTRUMENT', 'ADDUCT')})
    constants.update({k: getattr(paired.base, k) for k in ('PEAKS', 'BINS', 'BIN_WIDTH', 'FINGERPRINT', 'SEED')})
    header = ('import os\nos.environ["OPENBLAS_NUM_THREADS"] = "4"\nos.environ["OMP_NUM_THREADS"] = "4"\n'
              'from bisect import bisect_left, bisect_right\nfrom collections import Counter, defaultdict\n'
              'from hashlib import file_digest\nfrom itertools import combinations\nimport json, subprocess, sys\n'
              'from math import fsum, isclose, isfinite, sqrt\nfrom pathlib import Path\nfrom random import Random\n'
              'from time import monotonic\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    helpers = (paired.base.digest, paired.base.mounted, paired.base.check_file, paired.base.artifact, paired.base.binned,
               paired.load_json, paired.read_pairs, paired.pair_metrics, paired.compare, kernel.kernel_features,
               kernel.predict_margins, read_role, fragment.cut_class, fragment.disconnect, fragment.closed_shell,
               fragment.fragments, fragment.peak_ranks, fragment.measure, fragment.observed_pairs, fragment.score_fragments,
               fragment.margins, grade)
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                           *(getsource(f) for f in helpers), f'grade(inputs, out, {pins!r})')) + '\n'
    compile(runtime, SLUG, 'exec')
    mounts = [hard_record['ref'], s['source_archive']['ref'], *model_refs.values()]
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, outputs=[RESULT, ROWS], pins=pins,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(cli.parse_args().out)))
