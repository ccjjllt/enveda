"""Measure mass-preserving FPNet spectral evidence in the complete blind MassBank C34 reservoir."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import los_e18057_fpnet_cache as native
import mb110_maxsim_deep_recall as deep
import production_v80_c34_depth_cpu_parity as assets
import sim_pair_real_blind as blind
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'qingyu1232'
SLUG = 'enveda-075-mb110-c34-spectral-residual'
REF = f'{OWNER}/{SLUG}/1'
SEAL = 'mb110_c34_spectral_residual_seal.json'
PREDICTIONS = 'mb110_c34_spectral_residual.json'
PUBLIC_NOTEBOOK = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
FOLD_REF = native.FOLD + '/5'
SHIFT = .375
TOP, BLOCK = 100, 512
VIEWS = ('c34', 'measured', 'shifted', 'residual', 'residual_rrf')
POLICY = (
    'Use the literal source-exact C34 coarse reservoir only. Score each valid candidate using the recovered author '
    'selected fingerprint bits. The native measured and symmetric shifted arms have identical precursor, adduct, '
    'collision metadata and peak intensities. The shifted control moves each admissible fragment by plus/minus '
    '0.375 Da and averages both FPNet output vectors. Precursor and boundary peaks stay fixed. Compare '
    'length-normalized measured, shifted, and measured-minus-shifted signed support. An equal-weight reciprocal '
    'rank fusion adds the author order to residuals. Score whole-pool recall at 25/100 and a separate single '
    'offer from native ranks greater than 100. All eligible treatments use the same chemistry and slots, '
    'with identical abstentions and locked stock head. A query with no changed spectral embedding retains '
    'the author ranking and makes no offer. No truth or independently scored oracle is mounted.'
)


def spectral_views(case):
    real, plus, minus = [], [], []
    for scan in case['scans'][:16]:
        _, adduct, unit, energy = scan['signature']
        mz, intensity = (np.asarray(v, dtype=np.float64) for v in scan['peaks'])
        precursor = float(scan['mass'])
        if (not isinstance(adduct, str) or not adduct.endswith(('+', '-')) or mz.ndim != 1
                or mz.shape != intensity.shape or not isfinite(precursor) or precursor <= 0
                or not np.all(np.isfinite(mz) & (mz > 0)) or not np.all(np.isfinite(intensity) & (intensity >= 0))):
            raise ValueError('Frozen measured acquisitions are malformed')
        energy = energy if unit == 'ev' else []
        row = dict(mz=mz, it=intensity, mode=1 if adduct.endswith('+') else -1, adduct=adduct,
                   prec=precursor, ce=float(np.mean(energy)) if energy else np.nan, ce_n=len(energy) or 1)
        moving = (mz > SHIFT) & (mz < precursor - 1. - SHIFT) & (intensity > 0)
        real.append(row)
        plus.append(dict(row, mz=mz + SHIFT * moving))
        minus.append(dict(row, mz=mz - SHIFT * moving))
    return real, plus, minus


def mounted_asset(inputs, ref, name, component=None):
    slug = ref.split('/')[1]
    paths = {p.resolve() for p in inputs.rglob(name) if slug in p.parts and (not component or component in p.parts)}
    if len(paths) != 1:
        raise ValueError(f'Expected one exact input path for {ref}/{name}')
    return paths.pop()


def read_fpnet(inputs, source):
    import torch

    model_dir = mounted_asset(inputs, ASSET_REF, 'fpnet_0.pt', 'casmi26-v3-models').parent
    fold = mounted_asset(inputs, FOLD_REF, 'fpnet_fold0.pt')
    checkpoints = [model_dir / 'fpnet_0.pt', model_dir / 'fpnet_1.pt', fold]
    checkpoint_paths = [checked_path(p, CHECKPOINTS[p.name]) for p in checkpoints]
    for name, pin in source['native_chemistry'].items():
        checked_path(model_dir / 'code' / 'casmi' / name, pin)
    sys.path.insert(0, str(model_dir / 'code'))
    from casmi import chem, fpnet

    pool = mounted_asset(inputs, ASSET_REF, 'fp_bits.npy', 'casmi26-v2-pool')
    bits = np.load(checked_path(pool, BIT_PIN), allow_pickle=False)
    if (bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer) or len(np.unique(bits)) != N_BITS
            or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS
            or not np.array_equal(bits, np.load(checked_path(fold.with_name('fp_bits.npy'), BIT_PIN), allow_pickle=False))):
        raise ValueError('The exact author fingerprint coordinates changed')
    torch.set_num_threads(4)
    bank = fpnet.ModelBank(list(map(str, checkpoint_paths)), device='cpu')
    if bank.nbits != N_BITS:
        raise ValueError('The frozen FPNet output width changed')
    return bank, chem, bits


def score_case(smiles, vectors, selected):
    columns = {name: [] for name in ('measured', 'shifted', 'residual')}
    positions = []
    for start in range(0, len(smiles), BLOCK):
        available = [(i, selected(smiles[i])) for i in range(start, min(start + BLOCK, len(smiles)))]
        available = [(i, row) for i, row in available if row is not None]
        if not available:
            continue
        ids, rows = zip(*available, strict=True)
        matrix = np.stack(rows).astype(np.float32)
        scale = np.sqrt(matrix.sum(axis=1))
        values = (matrix @ vectors.T) / scale[:, None]
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite spectral score')
        positions.extend(ids)
        for name, scores in zip(columns, values.T, strict=True):
            columns[name].extend(scores.tolist())
    return positions, columns


def order_candidates(positions, ranks, scores):
    reference = sorted(positions, key=ranks.__getitem__)
    stock_rank = {index: i for i, index in enumerate(reference, 1)}
    orders = {'c34': reference}
    for name, values in scores.items():
        ordered = sorted(zip(positions, values, strict=True), key=lambda item: (-item[1], ranks[item[0]]))
        orders[name] = [index for index, _ in ordered]
    evidence_rank = {index: i for i, index in enumerate(orders['residual'], 1)}
    orders['residual_rrf'] = sorted(
        positions, key=lambda index: (-(1 / (60 + stock_rank[index]) + 1 / (60 + evidence_rank[index])), ranks[index])
    )
    return orders


def run(inputs, out, pins):
    import torch
    from rdkit import RDLogger, rdBase

    elapsed = monotonic()
    require_blind(inputs)
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The official metric RDKit wheel is required')
    pool, table = read_reservoir(inputs, pins['reservoir'], pins['reservoir_seal'])
    path = file_for(inputs, pins['spectra'], BLIND_SEAL)
    seal = json.loads(checked(path, pins['spectra_seal']))
    raw = checked(path.with_name(BLIND_SPECTRA), seal['output']['sha256'])
    original = json.loads(raw)['mb110']
    source, recorded = pool['source']['inputs'], seal['inputs']['mb110']
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or len(raw) != seal['output']['bytes'] or case_digest(original) != pins['case_sha256']
            or seal['output']['file'] != BLIND_SPECTRA or seal['output']['sha256'] != pins['spectra_sha256']
            or len(original) != CASES or sum(len(r['scans']) for r in original.values()) != SCANS
            or set(original) != set(pool['counts']) | set(pool['abstained'])
            or (source['archive_ref'], source['archive_sha256'], source['query_sha256'])
            != (recorded['ref'], recorded['seal_sha256'], recorded['query_sha256'])
            or pool['totals']['normalized'] != pins['candidates']):
        raise ValueError('The blind spectra and normalized reservoir do not share the exact archive')
    model, chem, bits = read_fpnet(inputs, source)
    identify = identity_function()

    @lru_cache(maxsize=8192)
    def selected(smiles):
        raw = chem.raw_fingerprint(smiles)
        if raw is None:
            return None
        if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
            raise ValueError('The exact author fingerprint layout changed')
        result = raw[bits]
        return result if np.any(result) else None

    predictions, counters = {}, Counter()
    for mid, case in original.items():
        normalized = [identify(literal) for literal in case['stock']]
        if (None in normalized or not 1 <= len(normalized) <= 25 or len(set(normalized)) != len(normalized)
                or type(case['protected']) is not bool):
            raise ValueError('The original stock has invalid official identities or frozen protection')
        predictions[mid] = dict(stock=[identity_key(v).hex() for v in normalized], protected=case['protected'],
                                candidate_count=pool['counts'].get(mid, {}).get('normalized', 0), scoreable=0,
                                top100={name: [] for name in VIEWS}, deep={}, members={}, distinct_spectral_control=None)
    expected = {mid: row['normalized'] for mid, row in pool['counts'].items()}
    with torch.inference_mode():
        for mid, data in cases_from_row_groups(table, expected, FIELDS):
            ranks, keys, smiles = (data[name] for name in ('rank', 'identity', 'smiles'))
            if len(set(keys)) != len(keys) or any(len(key) != 16 for key in keys):
                raise ValueError('The candidate pool is no longer deduplicated by official identity')
            real, plus, minus = spectral_views(original[mid])
            if not real:
                raise ValueError('A candidate-bearing query has no frozen acquisitions')
            observed = molecule_logits(model, real)
            null = .5 * (molecule_logits(model, plus) + molecule_logits(model, minus))
            vectors = np.stack((observed, null, observed - null))
            if vectors.shape != (3, N_BITS) or not np.isfinite(vectors).all():
                raise ValueError('The original author helper returned nonfinite or malformed outputs')
            distinct = bool(np.any(observed != null))
            counters['distinct_spectral_controls'] += distinct
            counters['identical_spectral_controls'] += not distinct
            positions, scores = score_case(smiles, vectors, selected)
            arms = order_candidates(positions, ranks, scores) if distinct else dict.fromkeys(VIEWS, positions)
            result = predictions[mid]
            result['distinct_spectral_control'] = distinct
            stock = {bytes.fromhex(key) for key in result['stock']}
            eligible = distinct and not result['protected']
            deep = {i for i in positions if ranks[i] > TOP and keys[i] not in stock} if eligible else set()
            offers = {name: next(i for i in order if i in deep) for name, order in arms.items()} if deep else {}
            kept = set(offers.values()) | {i for order in arms.values() for i in order[:TOP]}
            result.update(scoreable=len(positions), top100={name: [ranks[i] for i in order[:TOP]] for name, order in arms.items()},
                          deep={name: ranks[i] for name, i in offers.items()},
                          members={str(ranks[i]): keys[i].hex() for i in sorted(kept)})
            counters.update(scored_candidates=len(positions), compared_queries=1, eligible_deep=bool(deep))
            if counters['compared_queries'] % 10 == 0:
                print(json.dumps(dict(counters), allow_nan=False), flush=True)
    if not counters['distinct_spectral_controls'] or not counters['eligible_deep']:
        raise ValueError('The shifted view never changed a scored representation or the deep comparison is empty')
    payload = (json.dumps(predictions, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / PREDICTIONS).write_bytes(payload)
    report = dict(status='sealed', no_labels=True, competition_submission=False, policy=POLICY,
                  cases=CASES, scans=SCANS, pins=pins, checkpoints=CHECKPOINTS, output={
                      'file': PREDICTIONS, 'bytes': len(payload), 'sha256': sha256(payload).hexdigest()},
                  counts=dict(counters, protected=sum(r['protected'] for r in predictions.values())),
                  elapsed_seconds=monotonic() - elapsed)
    encoded = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / SEAL).write_bytes(encoded)
    print(json.dumps(dict(report, seal_sha256=sha256(encoded).hexdigest()), allow_nan=False), flush=True)


def build(out, notebook):
    custody = json.loads((REFS / '075-v80-official-input-custody-2026-11-28.json').read_bytes())
    reservoir = json.loads((REFS / '075-mb110-c34-deep-oracle-2026-11-30.json').read_bytes())['stages']['normalized']
    measured = json.loads((REFS / '075-mb110-maxsim-deep-measured-2026-11-30.json').read_bytes())
    candidate_count = reservoir['seal']['totals']['normalized']
    if ((reservoir['status'], measured['status'], reservoir['kernel_status'], measured['kernel_status'])
            != ('VERIFIED', 'VERIFIED', 'COMPLETE', 'COMPLETE')
            or candidate_count != 355534 or any(item['competition_submission'] or not item['no_labels']
                                                 for item in (reservoir['seal'], measured))
            or any(not item['ref'].startswith(OWNER + '/') for item in (reservoir, measured))):
        raise ValueError('Expected two exact, owner-local, previously verified label-free inputs')
    public = notebook.read_bytes()
    if sha256(public).hexdigest() != PUBLIC_NOTEBOOK:
        raise ValueError('Use the frozen publicly released Koushik v80 notebook')
    raw = json.loads(public)
    wrap = native.literals(''.join(raw['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = base64.b64decode(wrap['FROZEN_B64'], validate=True)
    if sha256(inner).hexdigest() != wrap['FROZEN_SHA256']:
        raise ValueError('The authored inner notebook changed')
    cell = ''.join(json.loads(inner)['cells'][34]['source'])
    helper = native.function(native.literals(cell, 'CORE')['CORE'], 'molecule_logits')
    if (sha256(cell.encode()).hexdigest(), sha256(helper.encode()).hexdigest()) != (native.CELL_PIN, native.HELPER_PIN):
        raise ValueError('The author acquisition helper changed')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    datasets = [assets.ASSET, FOLD_REF, assets.WHEEL]
    for ref in datasets:
        name, version = ref.rsplit('/', 1)
        if custody['catalog_observation']['dataset_versions'][name]['version'] != int(version):
            raise ValueError('Use the exact public C34 dataset versions')
    pins = dict(reservoir=reservoir['ref'], reservoir_seal=reservoir['seal_sha256'], spectra=measured['ref'],
                spectra_seal=measured['seal_sha256'], spectra_sha256=measured['output_sha256'],
                case_sha256=measured['case_sha256'], candidates=candidate_count, public_notebook_sha256=PUBLIC_NOTEBOOK,
                author_helper_sha256=native.HELPER_PIN)
    constants = {k: globals()[k] for k in ('TOP', 'BLOCK', 'SHIFT', 'VIEWS', 'SEAL', 'PREDICTIONS', 'POLICY', 'FOLD_REF')}
    constants.update({k: getattr(deep, k) for k in ('PREP_FILE', 'PREP_SEAL', 'LIMIT', 'FIELDS', 'CASES', 'SCANS')},
                     ASSET_REF=assets.ASSET, BLIND_SEAL=blind.SEAL, BLIND_SPECTRA=blind.SPECTRA,
                     N_BITS=native.N_BITS, BIT_PIN=native.BIT_PIN, CHECKPOINTS=native.CHECKPOINTS)
    symbols = [blind.checked, blind.file_for, deep.checked_parquet, deep.cases_from_row_groups, deep.require_blind,
               deep.read_reservoir, deep.identity_key, deep.case_digest, spectral_views, mounted_asset, read_fpnet,
               score_case, order_candidates, run]
    checked_path = getsource(native.checked).replace('def checked(', 'def checked_path(', 1)
    code = '\n\n'.join((
        'import json,os,subprocess,sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
        'from time import monotonic\ninputs = Path("/kaggle/input")\n'
        'for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[name] = "3"',
        common['METRIC_BOOTSTRAP'], 'import numpy as np\nimport pyarrow.parquet as pq',
        '\n'.join(f'{k}={v!r}' for k, v in constants.items()), getsource(native.digest), checked_path,
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)), helper,
        *(getsource(method) for method in symbols), f'run(inputs,Path("/kaggle/working"),{pins!r})\n',
    ))
    compile(code, SLUG, 'exec')
    mounts = [pins['reservoir'], pins['spectra']]
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[], dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=REF, outputs=[SEAL, PREDICTIONS], pins=pins, mounts=mounts, datasets=datasets,
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--notebook', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
