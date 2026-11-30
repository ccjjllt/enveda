"""Blind ANN-SoLo and Mol2vec comparison on the exact E180121 terminal shortlist."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import annsolo_mol2vec_numeric_assets as numeric
import annsolo_mol2vec_public_assets as author
import e180121_v80_c41_outsider_recall as outsiders
import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as original
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_split_acquisition_physics as split


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = author.OWNER
SLUG = 'enveda-075-e180121-annsolo-shortlist'
BLIND_REF = f'{OWNER}/{SLUG}-blind/1'
BLIND_SEAL = 'e180121_annsolo_blind_seal.json'
PLAN = 'e180121_annsolo_blind_positions.json'
SCORE = 'e180121_annsolo_score.json'
ARM_NAMES = ('real', 'guarded', 'wrong', 'wrong_guarded')
POLICY = (
    'Use the same frozen E180121 terminal candidates and the same candidate embeddings in all arms. Encode '
    'each observed [M+H]+ spectrum independently with the published 1000-bin ANN-SoLo transform and frozen '
    'MassSpecGym original-fold ANN. Rank by the mean cosine across the original acquisition set. Compare '
    'the original terminal order, unrestrained score order, and a weak-library/no-APEX arm that reorders only '
    'the same-formula candidates at positions two through five. For the matched wrong-spectrum arms require '
    'identical acquisition signatures, scan counts, 10 ppm precursor and distinct peaks. Independent grading '
    'discards same-identity and same-scaffold matched donors. Candidate membership and budget never change.'
)


def frozen_panel():
    root, files = archive_manifest(inputs, CONFIG)
    stock_file = payload_file(root / 'koushik_stock.csv', files['koushik_stock.csv'])
    actions_name = 'pc_guard_blind_actions.json'
    actions = json.loads(payload_file(root / actions_name, files[actions_name]).read_bytes())
    stock = original_slates(stock_file.read_bytes())
    if len(stock) != CASES or stock.keys() != actions.keys() or any(
            type(row['guarded_no_apex_weak']) is not bool for row in actions.values()):
        raise ValueError('The original terminal or protection roster no longer reproduces')
    return stock, {mid: row['guarded_no_apex_weak'] for mid, row in actions.items()}, files['koushik_stock.csv']


def author_features(asset_root, asset_report):
    config_pin = asset_report['author_source']['config.ini']['sha256']
    parameters = configparser.ConfigParser(interpolation=None)
    parameters.read_string(payload_file(asset_root / 'annsolo_author_source/config.ini', config_pin).read_text())
    cfg = parameters['preprocessing']
    if (cfg.getint('resolution'), cfg.getfloat('min_mz'), cfg.getfloat('max_mz'),
        cfg.getboolean('remove_precursor'), cfg.getfloat('min_intensity'), cfg.getint('min_peaks'),
        cfg.getfloat('min_mz_range'), cfg.getint('max_peaks_used'), cfg.get('scaling')) != (
            1, 30., 2000., False, .0001, 0, 0., 1000, 'rank'):
        raise ValueError('Published preprocessor settings do not reproduce')
    verified_source = payload_file(asset_root / 'annsolo_author_source/spectrum.py', SPECTRUM_SHA).read_bytes()
    expected_names = ('get_dim', 'hash_idx', 'spectrum_to_vector')
    tree = ast.parse(verified_source)
    selected = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in expected_names}
    if set(selected) != set(expected_names):
        raise ValueError('The three verified public spectral hashing functions are required')
    from sklearn.utils import murmurhash3_32

    def hash_unsigned(text, seed, signed):
        return murmurhash3_32(text, seed=seed, positive=not signed)

    namespace = dict(np=np, math=math, functools=functools, MsmsSpectrum=SimpleNamespace,
                     mmh3=SimpleNamespace(hash=hash_unsigned))
    module = ast.Module(body=[selected[name] for name in expected_names], type_ignores=[])
    exec(compile(module, 'verified_annsolo_033_spectrum.py', 'exec'), namespace)
    return namespace['spectrum_to_vector']


def spectrum_feature(scan, vectorize):
    mz, intensity = np.asarray(scan['mz'], dtype=np.float64), np.asarray(scan['it'], dtype=np.float32)
    if (mz.ndim != 1 or mz.shape != intensity.shape or not np.isfinite(mz).all()
            or not np.isfinite(intensity).all() or np.any(intensity < 0)):
        raise ValueError('Malformed archived spectrum')
    order = np.argsort(mz)
    mz, intensity = mz[order], intensity[order]
    keep = (mz >= 30.) & (mz <= 2000.)
    if not np.any(keep):
        return None
    mz, intensity = np.round(mz[keep], decimals=1), intensity[keep]
    unique, starts = np.unique(mz, return_index=True)
    if len(unique) != len(mz):
        ends = [*starts[1:], len(mz)]
        intensity = np.asarray([intensity[a:b].sum() for a, b in zip(starts, ends, strict=True)], dtype=np.float32)
    peak_order = np.argsort(intensity)
    selected = peak_order[intensity[peak_order] > .0001 * intensity[peak_order[-1]]][-1000:]
    if not len(selected):
        return None
    selected.sort()
    mz, intensity = unique[selected], intensity[selected]
    ranks = (1000 - np.argsort(np.argsort(intensity)[::-1])).astype(np.float32)
    prepared = SimpleNamespace(mz=mz, intensity=ranks / np.linalg.norm(ranks))
    feature = vectorize(prepared, min_mz=30., max_mz=2000., bin_size=.01, hash_len=1000)
    if feature.shape != (1000,) or not np.isfinite(feature).all():
        raise ValueError('The published single ANN-SoLo vector did not reproduce')
    return feature


def molecule_vector(literal, words, vectors):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(literal)
    if mol is None:
        return None
    info = {}
    AllChem.GetMorganFingerprint(mol, 1, bitInfo=info)
    by_atom_radius = {point: key for key, points in info.items() for point in points}
    indices = [words[str(key)] for _, key in sorted(by_atom_radius.items()) if key and str(key) in words]
    if not indices:
        return None
    vector = vectors[indices].sum(axis=0)
    norm = np.linalg.norm(vector)
    return vector / norm if np.isfinite(norm) and norm > 0 else None


def embeddings(model_path, features):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    state = torch.load(model_path, weights_only=True, map_location='cpu')
    if set(state) != set(SHAPES) or any(tuple(state[key].shape) != shape for key, shape in SHAPES.items()):
        raise ValueError('Published ANN tensor shapes do not reproduce')
    active = [(key, value) for key, value in features.items() if value is not None]
    if not active:
        raise ValueError('No eligible acquired spectra')
    with torch.inference_mode():
        matrix = torch.from_numpy(np.stack([value for _, value in active]))
        for index in (1, 2, 3):
            layer = f'fc{index}'
            matrix = nn.functional.linear(matrix, state[layer + '.weight'], state[layer + '.bias'])
            if index < 3:
                matrix = matrix.relu()
        if not torch.isfinite(matrix).all() or not (matrix.norm(dim=1) > 0).all():
            raise ValueError('Non-finite or empty model output')
        values = nn.functional.normalize(matrix, dim=1).numpy()
    return {key: vector for (key, _), vector in zip(active, values, strict=True)}


def shortlist_positions(scores, slots):
    ordering = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))
    protected = list(range(len(scores)))
    for position, candidate in zip(slots, sorted(slots, key=lambda index: (-float(scores[index]), index)), strict=True):
        protected[position] = candidate
    return ordering, protected


def guarded_positions(slate, enabled):
    head = formula(slate[0]) if enabled else None
    return [index for index in range(1, min(len(slate), 5)) if head and formula(slate[index]) == head]


def predict(asset_pin, numeric_pin):
    author_path = file_for(inputs, AUTHOR_REF, AUTHOR_SEAL)
    author_report = json.loads(payload_file(author_path, asset_pin).read_bytes())
    number_path = file_for(inputs, NUMERIC_REF, NUMERIC_SEAL)
    number_report = json.loads(payload_file(number_path, numeric_pin).read_bytes())
    if (author_report['status'], author_report['checkpoint_validation']['input_dimensions'],
        number_report['status'], number_report['output_numpy_pickle'], number_report['source_seal_sha256'],
        number_report['vocabulary']['missing_token_policy']) != (
            'sealed', 1000, 'sealed', False, asset_pin, 'omit, as in the author target'):
        raise ValueError('Unexpected public-only spectral model or plain numerical vocabulary')
    words = json.loads(payload_file(number_path.with_name(TOKENS), number_report['tokens_sha256']).read_bytes())
    vectors = np.load(payload_file(number_path.with_name(VECTORS), number_report['vectors_sha256']),
                      mmap_mode='r', allow_pickle=False)
    if vectors.shape != (len(words), 300) or vectors.dtype != np.dtype('<f4') or len(set(words)) != len(words):
        raise ValueError('The numeric token and vector assets differ')
    word_index = {word: index for index, word in enumerate(words)}
    stock, allowed, stock_pin = frozen_panel()
    path = file_for(inputs, CONFIG['bridge'], 'acquisition_bridge_seal.json')
    bridge = json.loads(payload_file(path, CONFIG['bridge_pin']).read_bytes())
    scans = bridge_scans(path, bridge)
    if scans.keys() != stock.keys() or sum(map(len, scans.values())) != SCANS:
        raise ValueError('The exact terminal and original blind measured rosters differ')
    vectorize = author_features(author_path.parent, author_report)
    features = {(mid, sid): spectrum_feature(scan, vectorize)
                for mid, records in scans.items() for sid, scan in records}
    model = payload_file(author_path.with_name(WEIGHTS), author_report['checkpoint']['sha256'])
    encoded = embeddings(model, features)
    identify = identity_function()
    plan = {}
    for mid, slate in sorted(stock.items()):
        row_keys = list(map(identify, slate))
        options = list(range(len(slate)))
        row = dict(stock=[identity_digest(key) for key in row_keys], orders={arm: options for arm in ARM_NAMES},
                   supported=False, donor=None)
        plan[mid] = row
        records = scans[mid]
        if (None in row_keys or len(set(row_keys)) != len(row_keys)
                or any((mid, sid) not in encoded for sid, _ in records)):
            continue
        compounds = [molecule_vector(value, word_index, vectors) for value in slate]
        if any(vector is None for vector in compounds):
            continue
        candidates = np.asarray(compounds)
        slots = guarded_positions(slate, allowed[mid])
        scores = (np.asarray([encoded[mid, sid] for sid, _ in records]) @ candidates.T).mean(axis=0)
        row['orders']['real'], row['orders']['guarded'] = shortlist_positions(scores, slots)
        row['supported'] = True
        donor, _ = choose_donor(mid, [scan for _, scan in records], scans)
        if donor is None or any((donor, sid) not in encoded for sid, _ in scans[donor]):
            continue
        scores = (np.asarray([encoded[donor, sid] for sid, _ in scans[donor]]) @ candidates.T).mean(axis=0)
        row['orders']['wrong'], row['orders']['wrong_guarded'] = shortlist_positions(scores, slots)
        row['donor'] = donor
    plan_sha = emit(out / PLAN, plan)
    result = dict(status='sealed', competition_submission=False, no_labels=True, cases=CASES, scans=SCANS,
                  stock_sha256=stock_pin, plan_sha256=plan_sha, policy=POLICY_TEXT, numeric_seal_sha256=numeric_pin,
                  asset_seal_sha256=asset_pin, encoded_scans=len(encoded),
                  supported=sum(row['supported'] for row in plan.values()),
                  paired=sum(row['donor'] is not None for row in plan.values()))
    emit(out / BLIND_SEAL, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def grade(pin):
    path = file_for(inputs, BLIND_REF, BLIND_SEAL)
    seal = json.loads(payload_file(path, pin).read_bytes())
    if (seal['status'], seal['no_labels'], seal['competition_submission'], seal['cases'], seal['scans'],
            seal['policy']) != ('sealed', True, False, CASES, SCANS, POLICY_TEXT):
        raise ValueError('The blind shortlist policy or roster changed')
    plan = json.loads(payload_file(path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    slates, allowed, stock_pin = frozen_panel()
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    prior = json.loads(payload_file(file_for(inputs, C41['ref'], C41['file']), C41['pin']).read_bytes())
    if (plan.keys() != slates.keys() or slates.keys() != truth.keys() or truth_pin != TRUTH_SHA
            or seal['stock_sha256'] != stock_pin or prior['pins']['stock_sha256'] != stock_pin
            or binding['ambiguous_scan_signatures'] or binding['exact_compact_scan_bindings'] != SCANS):
        raise ValueError('Detached truth, sealed plan and original score differ')
    if (sum(row['supported'] for row in plan.values()), sum(row['donor'] is not None for row in plan.values())) != (
            seal['supported'], seal['paired']):
        raise ValueError('Blind missingness counts do not reproduce')
    identify = identity_function()
    rows = []
    for mid, row in sorted(plan.items()):
        stock = [identity_digest(identify(value)) for value in slates[mid]]
        label = truth[mid]
        answer = identity_digest(label['identity'])
        donor = truth.get(row['donor'])
        paired = bool(donor and label['identity'] != donor['identity'] and label['scaffold'] and donor['scaffold']
                      and label['scaffold'] != donor['scaffold'])
        options = list(range(len(stock)))
        slots = guarded_positions(slates[mid], allowed[mid])
        if row['stock'] != stock or set(row['orders']) != set(ARM_NAMES):
            raise ValueError('The original hashed candidate slate or arms differ')
        ranks = dict(molecule_id=mid, scaffold=label['scaffold'] or mid,
                     stock=stock.index(answer) + 1 if answer in stock else 0, paired=paired, supported=row['supported'])
        for arm, order in row['orders'].items():
            if (sorted(order) != options or ('guarded' in arm and any(
                    order[index] != index for index in options if index not in slots))
                    or (not row['supported'] and order != options)
                    or ('wrong' in arm and row['donor'] is None and order != options)):
                raise ValueError('An arm violates its fixed slate, handles absent scores or touches protected positions')
            reordered = [stock[index] for index in order]
            ranks[arm] = reordered.index(answer) + 1 if answer in reordered else 0
        rows.append(ranks)
    stock = comparison(rows, 'stock', 'stock')
    if (abs(stock['mrr25'] - prior['metrics']['all']['stock_mrr25']) > 1e-12
            or stock['cutoffs'][25]['count'] != CASES - 15):
        raise ValueError('Stock truth benchmark does not reproduce')
    supported = [row for row in rows if row['supported']]
    pairs = [row for row in supported if row['paired']]
    result = dict(status='scored', cases=CASES, scans=SCANS, competition_submission=False, blind_seal_sha256=pin,
                  original_rank_parity=CASES, roster_truth_sha256=truth_pin, supported=len(supported),
                  independently_matched=len(pairs), stock=stock,
                  all={name: comparison(rows, name, 'stock') for name in ('real', 'guarded')},
                  supported_only={name: comparison(supported, name, 'stock') for name in ('real', 'guarded')},
                  real_vs_wrong=comparison(pairs, 'real', 'wrong'),
                  guarded_vs_wrong=comparison(pairs, 'guarded', 'wrong_guarded'),
                  labels_exported=False, individual_rows_exported=False)
    emit(out / SCORE, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out, asset_pin=None, numeric_pin=None, numeric_version=3, blind_pin=None):
    cfg = original.frozen_config()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    mounts = [cfg['archive'], cfg['bridge']]
    datasets = [common['WHEEL'] + '/1']
    constants = dict(CONFIG=cfg, NATIVE_FILES=original.NATIVE_FILES, CASES=cfg['cases'], SCANS=cfg['scans'],
                     POLICY_TEXT=POLICY, BLIND_REF=BLIND_REF, BLIND_SEAL=BLIND_SEAL, PLAN=PLAN, SCORE=SCORE,
                     ARM_NAMES=ARM_NAMES)
    common_src = (
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'original_slates')),
        functions(HERE / 'e18096_v80_c41_physical_head.py', ('payload_file',)),
        functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest', 'emit')),
        *map(getsource, (original.archive_manifest, outsiders.identity_digest, split.e180_head.formula,
                         frozen_panel, guarded_positions)),
    )
    if stage == 'blind':
        if not all(re.fullmatch('[a-f0-9]{64}', value or '') for value in (asset_pin, numeric_pin)):
            raise ValueError('Blind inference requires independently verified exact public seals')
        numeric_ref = f'{OWNER}/{numeric.SLUG}/{numeric_version}'
        constants.update(AUTHOR_REF=numeric.AUTHOR_REF, AUTHOR_SEAL=author.SEAL, NUMERIC_REF=numeric_ref,
                         NUMERIC_SEAL=numeric.SEAL, TOKENS=numeric.TOKENS, VECTORS=numeric.VECTORS,
                         WEIGHTS=author.WEIGHTS, SHAPES=author.SHAPES, SPECTRUM_SHA=author.SPECTRUM_SHA)
        mounts.extend((numeric.AUTHOR_REF, numeric_ref))
        prelude = (
            'import ast,configparser,csv,functools,json,math,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\nfrom math import isfinite\n'
            'from pathlib import Path\nfrom types import SimpleNamespace\nimport numpy as np\n'
            'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
            functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        )
        body = (
            functions(HERE / 'e18096_v80_c41_physical_head.py', ('bridge_scans',)),
            *map(getsource, (split.native_key, outsiders.choose_donor, author_features, spectrum_feature,
                             molecule_vector, embeddings, shortlist_positions, predict)),
            f'predict({asset_pin!r}, {numeric_pin!r})',
        )
        outputs = [BLIND_SEAL, PLAN]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Detached scoring requires an independently verified blind seal')
        truth = public_grade.verified_truth()
        c41 = original.verified_c41(cfg, original.DEFAULT_C41)
        if not c41:
            raise ValueError('Need the verified prior stock-only benchmark')
        constants.update(TRUTH=truth, TRUTH_SHA=public_grade.TRUTH_SHA, C41=c41)
        mounts.extend((BLIND_REF, c41['ref']))
        datasets.append(truth['compact_ref'])
        prelude = ('import csv,re\nfrom collections import defaultdict\nfrom io import StringIO',
                   *proof.proof_runtime(common, 'public'), 'out=Path("/kaggle/working")')
        body = (functions(HERE / 'npx_head_protection.py', ('summary',)),
                *map(getsource, (outsiders.comparison, grade)), f'grade({blind_pin!r})')
        outputs = [SCORE]
    code = '\n\n'.join((*prelude, original.declarations(constants), *common_src, *body)) + '\n'
    compile(code, 'run.py', 'exec')
    slug = f'{SLUG}-{stage}' if stage == 'blind' else f'{SLUG}-score'
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade', timeout_seconds=1200))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--asset-pin')
    parser.add_argument('--numeric-pin')
    parser.add_argument('--numeric-version', type=int, choices=(3,), default=3)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
