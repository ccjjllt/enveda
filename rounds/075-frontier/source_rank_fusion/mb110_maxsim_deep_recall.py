"""Package label-free C34 reservoir preparation and deep MaxSim retrieval on Kaggle."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_c34_full_reservoir as c34
import sim_pair_real_blind as blind
from real_trace_build import functions
from sim_pair_evaluation_predict import ARMS, FIT_SEAL


HERE = Path(__file__).resolve().parent
OWNERS = ('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating')
PREP_SLUG = 'enveda-075-mb110-c34-normalized-reservoir'
PREDICT_SLUG = 'enveda-075-mb110-maxsim-deep-blind'
BLIND_MIRROR_SLUG = 'enveda-075-mb110-maxsim-deep-measured'
GLACIER_FIT_REF = 'jiyujia/enveda-075-sim-pair-late-fit-glacier/1'
GLACIER_RELAY_REF = 'qingyu1232/enveda-075-maxsim-glacier-checkpoints/1'
DEEP_RELAY_REF = 'zhuating/enveda-075-maxsim-deep-relay/1'
DEEP_RELAY_POOL = (
    f'qingyu1232/{PREP_SLUG}/1',
    'cb33c23fa7101d73235f56df53680772df86ff4b21ead06aaaa1ffbb200c7de7',
)
DEEP_RELAY_BLIND = (
    f'qingyu1232/{BLIND_MIRROR_SLUG}/1',
    'aadf51ecb29631271530d961043d0ae3497df536e0e7c9679d761af66a12148b',
)
GLACIER_FIT_PIN = 'b0d7b93f51790e38b867f288c2b1810ebd6903c207ef91ed9a0094f8e175c53c'
GLACIER_MODEL_PIN = '4386f1e56ced37d0bf9edc9c831dff59aa86108827aee66500f4a4c9ec1df9be'
GLACIER_WEIGHTS = {
    'sim_pair_real_only.pt': {'bytes': 6442973,
                              'sha256': '09b98944abd31d4cc925e95c64575befd2ec563c89b97fd37d46f907cff6cacc'},
    'sim_pair_sim_to_real.pt': {'bytes': 6443095,
                                'sha256': 'd763482f55214933245916617fd94923969df7016189fbb66d049f896f058f7f'},
}
PREP_FILE = 'mb110_c34_normalized_reservoir.parquet'
PREP_SEAL = 'mb110_c34_normalized_reservoir_seal.json'
PREDICTIONS = 'mb110_maxsim_deep_predictions.json'
PREDICTION_SEAL = 'mb110_maxsim_deep_prediction_seal.json'
LIMIT, CASES, SCANS = c34.LIMIT, c34.CASES, c34.SCANS
PREDICT_POLICY = (
    'Rank the complete authentic C34 reservoir after keeping the first author-rank occurrence of each metric '
    'identity. Compare original C34 ordering and both frozen MaxSim encoders on the same scoreable structures, '
    'with original-rank tie breaks. Real and acquisition-matched wrong spectra use the same candidate pool. '
    'Separate strict 10 ppm donors from 10–1000 ppm sensitivity donors. For the guarded one-slot arm, choose '
    'the highest-ranked scoreable candidate whose first original C34 rank exceeds 100 and is absent from '
    'the original terminal 25. Allow the same single insertion at rank 25 or rank six, retaining the original '
    'protected cases and first five. Blind retrieval never mounts labels.'
)
FIELDS = ('molecule_id', 'rank', 'smiles', 'identity', 'c34_score')
TOP = 100
MAX_SCORE_ELEMENTS = 2_097_152
MAX_CANDIDATE_BATCH = 256


def checked_parquet(path, info, basename):
    if path.name != basename or info['file'] != basename or path.stat().st_size != info['bytes']:
        raise ValueError(f'Wrong sealed parquet file {basename}')
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != info['sha256']:
            raise ValueError(f'Changed sealed parquet file {basename}')
    return pq.ParquetFile(path)


def identity_key(value):
    return sha256(json.dumps(value, separators=(',', ':'), ensure_ascii=True).encode()).digest()[:16]


def case_digest(views):
    return sha256(json.dumps(views, separators=(',', ':'), ensure_ascii=True, sort_keys=True,
                             allow_nan=False).encode()).hexdigest()


def cases_from_row_groups(table, expected, columns):
    seen = set()
    for group in range(table.num_row_groups):
        data = table.read_row_group(group, columns=columns).to_pydict()
        mid = data['molecule_id'][0]
        size = len(data['rank'])
        ranks = data['rank']
        if (mid in seen or size != expected.get(mid) or set(data['molecule_id']) != {mid}
                or any(type(rank) is not int or not 1 <= rank <= LIMIT for rank in ranks)
                or any(a >= b for a, b in zip(ranks, ranks[1:]))):
            raise ValueError('Sealed reservoir row groups no longer have one ordered query each')
        seen.add(mid)
        yield mid, data
    if seen != {mid for mid, count in expected.items() if count}:
        raise ValueError('Row groups do not cover the candidate-bearing queries')


def require_blind(inputs):
    if any(any(inputs.rglob(filename)) for filename in ('labels.parquet', 'score_labels.parquet')):
        raise ValueError('Blind reservoir jobs require label-free inputs')


def prepare(inputs, out, source_ref, source_pin):
    from rdkit import RDLogger

    started = monotonic()
    require_blind(inputs)
    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, source_ref, SOURCE_SEAL)
    seal = json.loads(checked(path, source_pin))
    accepted = seal['accepted']
    abstained = seal['abstained']
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or seal['cases'] != CASES or seal['scans'] != SCANS or seal['maximum_original_candidates'] != LIMIT
            or set(accepted) & set(abstained) or len(accepted) + len(abstained) != CASES
            or len(accepted) != seal['exact_gpu_heads'] or seal['candidate_count'] != sum(accepted.values())
            or any(type(n) is not int or not 0 <= n <= LIMIT for n in accepted.values())):
        raise ValueError('Wrong immutable original C34 reservoir')
    original = checked_parquet(path.with_name(SOURCE_FILE), seal['output'], SOURCE_FILE)
    identify = identity_function()
    schema = pa.schema([('molecule_id', pa.string()), ('rank', pa.int32()), ('smiles', pa.string()),
                        ('identity', pa.binary(16)), ('c34_score', pa.float64())])
    files = out / PREP_FILE
    counts = {mid: dict(original=n, normalized=0, invalid=0, aliases=0) for mid, n in accepted.items()}
    with pq.ParquetWriter(files, schema, compression='zstd') as writer:
        cols = ('molecule_id', 'rank', 'smiles', 'author_key', 'c34_score')
        for index, (mid, data) in enumerate(cases_from_row_groups(original, accepted, cols), 1):
            n = accepted[mid]
            scores, ranks, smiles, author_keys = (data[key] for key in ('c34_score', 'rank', 'smiles', 'author_key'))
            if (ranks != list(range(1, n + 1)) or len(set(author_keys)) != n
                    or not all(author_keys) or not all(smiles) or not all(map(isfinite, scores))):
                raise ValueError('C34 author ranks, keys or scores differ from the original export')
            found, output, invalid = {}, [], 0
            for rank, literal, score in zip(ranks, smiles, scores, strict=True):
                identity = identify(literal)
                if identity is None:
                    invalid += 1
                    continue
                key = identity_key(identity)
                if key not in found:
                    found[key] = identity
                    output.append(dict(molecule_id=mid, rank=rank, smiles=literal, identity=key, c34_score=score))
                elif found[key] != identity:
                    raise ValueError('Unexpected collision in the anonymous metric-identity signature')
            counts[mid].update(normalized=len(output), invalid=invalid, aliases=n - len(output) - invalid)
            if output:
                writer.write_table(pa.Table.from_pylist(output, schema=schema))
            if index % 10 == 0:
                print(f'Normalized {index} C34 candidate pools', flush=True)
    with files.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    summary = {k: sum(v[k] for v in counts.values()) for k in ('original', 'normalized', 'invalid', 'aliases')}
    report = dict(status='sealed', no_labels=True, competition_submission=False, cases=CASES, scans=SCANS,
                  source=dict(ref=source_ref, sha256=source_pin, inputs=seal['inputs']), counts=counts,
                  abstained=abstained, totals=summary, elapsed_seconds=monotonic() - started,
                  output={'file': PREP_FILE, 'bytes': files.stat().st_size, 'sha256': digest})
    (out / PREP_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary), flush=True)


def read_reservoir(inputs, ref, pin):
    path = file_for(inputs, ref, PREP_SEAL)
    seal = json.loads(checked(path, pin))
    counts, excluded = seal['counts'], seal['abstained']
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or seal['cases'] != CASES or seal['scans'] != SCANS or len(set(counts) | set(excluded)) != CASES
            or set(counts) & set(excluded) or not seal['totals']['normalized']):
        raise ValueError('Wrong normalized blind reservoir seal')
    for values in counts.values():
        if (set(values) != {'original', 'normalized', 'invalid', 'aliases'}
                or any(type(n) is not int or n < 0 for n in values.values())
                or values['original'] != values['normalized'] + values['invalid'] + values['aliases']
                or values['original'] > LIMIT):
            raise ValueError('Inconsistent normalized reservoir count')
    if any(sum(v[k] for v in counts.values()) != n for k, n in seal['totals'].items()):
        raise ValueError('Aggregate normalized reservoir counts differ')
    table = checked_parquet(path.with_name(PREP_FILE), seal['output'], PREP_FILE)
    if table.metadata.num_rows != seal['totals']['normalized']:
        raise ValueError('Normalized reservoir row count changed')
    return seal, table


def pack_scans(original):
    packed = {}
    for mid, datum in original.items():
        group = []
        for scan in datum['scans']:
            try:
                peak, mask = prepare_peaks(*scan['peaks'])
                group.append((peak, mask) if mask.any() else None)
            except ValueError:
                group.append(None)
        packed[mid] = group
    return packed


def encode_views(models, pair, donor, scan_bank, device):
    keep = [i for i, scan in enumerate(pair) if scan is not None]
    if not keep:
        return {}, None
    views = {'real': [pair[i] for i in keep]}
    if donor:
        others = scan_bank[donor['id']]
        if len(others) != len(pair) or any(others[i] is None for i in keep):
            donor = None
        else:
            views['wrong'] = [others[i] for i in keep]
    encoded = {}
    for view, scans in views.items():
        peaks, mask = (torch.from_numpy(np.stack(array)).to(device) for array in zip(*scans, strict=True))
        for arm, model in models.items():
            encoded[f'{arm}_{view}'] = (model.encode_spectrum(peaks, mask), mask)
    return encoded, donor


def maxsim_scores(smiles, models, encoded, device, atom_tokens):
    if not encoded:
        return [], {}
    scan_count = max(mask.shape[0] for _, mask in encoded.values())
    batch_size = max(1, min(MAX_CANDIDATE_BATCH, MAX_SCORE_ELEMENTS // (scan_count * MAX_PEAKS * MAX_ATOMS)))
    support, scores = [], {name: [] for name in encoded}
    for start in range(0, len(smiles), batch_size):
        indices, matrix = [], []
        for offset, literal in enumerate(smiles[start:start + batch_size], start):
            tokens = atom_tokens(literal)
            if tokens is not None:
                indices.append(offset)
                matrix.append(tokens)
        if not matrix:
            continue
        support.extend(indices)
        atoms, mask = (torch.from_numpy(np.stack(array)).to(device) for array in zip(*matrix, strict=True))
        for arm, model in models.items():
            molecules = model.encode_molecule(atoms, mask)
            for view in ('real', 'wrong'):
                name = f'{arm}_{view}'
                if name not in encoded:
                    continue
                spectra, spectrum_mask = encoded[name]
                values = model.score(spectra, molecules, spectrum_mask, mask).mean(0).cpu().tolist()
                if len(values) != len(indices) or not all(map(isfinite, values)):
                    raise FloatingPointError('Invalid MaxSim similarities from the frozen encoder')
                scores[name].extend(values)
    return support, scores


def frozen_models(inputs, ref, pin, device):
    path = file_for(inputs, ref, FIT_SEAL)
    fit = json.loads(checked(path, pin))
    if (fit['status'] != 'sealed' or fit['model_sha256'] != MODEL_SHA
            or set(fit['outputs']) != {f'sim_pair_{arm}.pt' for arm in ARMS}):
        raise ValueError('Wrong immutable paired MaxSim weights')
    models = {}
    for arm in ARMS:
        name = f'sim_pair_{arm}.pt'
        metadata = fit['outputs'][name]
        weights = checked(path.with_name(name), metadata['sha256'])
        if len(weights) != metadata['bytes']:
            raise ValueError('Wrong immutable MaxSim checkpoint size')
        model = LateInteraction().eval().to(device)
        model.load_state_dict(torch.load(BytesIO(weights), map_location='cpu', weights_only=True), strict=True)
        models[arm] = model
    return models


def retrieve(inputs, out, pool_ref, pool_pin, blind_ref, blind_pin, fit_ref, fit_pin, input_relay_ref=None):
    from rdkit import RDLogger

    started = monotonic()
    require_blind(inputs)
    if not torch.cuda.is_available():
        raise RuntimeError('Deep MaxSim requires the requested Kaggle GPU')
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    pool, table = read_reservoir(inputs, input_relay_ref or pool_ref, pool_pin)
    path = file_for(inputs, input_relay_ref or blind_ref, BLIND_SEAL)
    seal = json.loads(checked(path, blind_pin))
    raw = checked(path.with_name(BLIND_SPECTRA), seal['output']['sha256'])
    original = json.loads(raw)['mb110']
    count = seal['counts']['mb110']
    c34_source, blind_source = pool['source']['inputs'], seal['inputs']['mb110']
    if (seal['status'] != 'sealed' or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or seal['output']['file'] != BLIND_SPECTRA or len(raw) != seal['output']['bytes']
            or (count['cases'], count['scans']) != (CASES, SCANS) or len(original) != CASES
            or set(original) != set(pool['counts']) | set(pool['abstained'])
            or (c34_source['archive_ref'], c34_source['archive_sha256'], c34_source['query_sha256'])
            != (blind_source['ref'], blind_source['seal_sha256'], blind_source['query_sha256'])):
        raise ValueError('Normalized C34 population and original MassBank measured acquisitions differ')
    models = frozen_models(inputs, input_relay_ref or fit_ref, fit_pin, device)
    identify = identity_function()
    scan_bank = pack_scans(original)

    @lru_cache(maxsize=4096)
    def atom_tokens(literal):
        try:
            return prepare_atoms(literal)
        except (ValueError, RuntimeError, TypeError):
            return None

    stock = {}
    for mid, case in original.items():
        keys = [identify(literal) for literal in case['stock']]
        if None in keys or len(set(keys)) != 25 or len(keys) != 25 or type(case['protected']) is not bool:
            raise ValueError('Original MassBank terminal candidate identities differ')
        stock[mid] = [identity_key(key).hex() for key in keys]
    null_orders = {name: [] for name in ('c34_all', 'c34', *(f'{arm}_real' for arm in ARMS))}
    result = {mid: dict(stock=keys, protected=original[mid]['protected'], donor=None, scoreable=0,
                        pool_size=pool['counts'].get(mid, {}).get('normalized', 0),
                        top100=null_orders.copy(), deep={}, members={}) for mid, keys in stock.items()}
    expected = {mid: entry['normalized'] for mid, entry in pool['counts'].items()}
    with torch.inference_mode():
        for mid, data in cases_from_row_groups(table, expected, FIELDS):
            ranks, keys, smiles, fz = (data[key] for key in ('rank', 'identity', 'smiles', 'c34_score'))
            if len(set(keys)) != len(keys) or any(len(key) != 16 for key in keys) or not all(map(isfinite, fz)):
                raise ValueError('The normalized C34 pool lost identity uniqueness or its exact scores')
            case = result[mid]
            encoded, donor = encode_views(models, scan_bank[mid], original[mid]['donor'], scan_bank, device)
            support, scores = maxsim_scores(smiles, models, encoded, device, atom_tokens)
            indices = {'c34_all': list(range(len(smiles))), 'c34': support}
            for name, values in scores.items():
                ordered = sorted(zip(values, support, strict=True), key=lambda pair: (-pair[0], ranks[pair[1]]))
                indices[name] = [index for _, index in ordered]
            indices.update({name: [] for name in null_orders if name not in indices})
            stock_keys = {bytes.fromhex(key) for key in case['stock']}
            selected = {}
            if support and not case['protected']:
                eligible = {i for i in support if ranks[i] > TOP and keys[i] not in stock_keys}
                for name, order in indices.items():
                    if name != 'c34_all':
                        selected[name] = next((i for i in order if i in eligible), None)
            tops = {name: order[:TOP] for name, order in indices.items()}
            kept = {i for order in tops.values() for i in order} | {i for i in selected.values() if i is not None}
            case.update(donor=donor, scoreable=len(support),
                        top100={name: [ranks[i] for i in order] for name, order in tops.items()},
                        deep={name: ranks[i] for name, i in selected.items() if i is not None},
                        members={str(ranks[i]): keys[i].hex() for i in sorted(kept)})

    encoded = (json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / PREDICTIONS).write_bytes(encoded)
    fit = dict(ref=GLACIER_FIT_REF if fit_ref == GLACIER_RELAY_REF else fit_ref, sha256=fit_pin)
    if fit_ref == GLACIER_RELAY_REF:
        fit['mounted_ref'] = fit_ref
    report = dict(status='sealed', no_labels=True, competition_submission=False, policy=PREDICT_POLICY,
                  source=pool['source'], reservoir=dict(ref=pool_ref, sha256=pool_pin, totals=pool['totals']),
                  blind=dict(ref=blind_ref, sha256=blind_pin, case_sha256=case_digest(original),
                             stock_sha256=blind_source['files']['koushik_stock.csv']),
                  fit=fit, cases=CASES, scans=SCANS,
                  counts={'nonempty_pool': sum(bool(r['top100']['c34_all']) for r in result.values()),
                          'scoreable_queries': sum(bool(r['scoreable']) for r in result.values()),
                          'scoreable_candidates': sum(r['scoreable'] for r in result.values()),
                          'strict_wrong': sum(bool(r['donor'] and r['donor']['strict']) for r in result.values()),
                          'broad_wrong': sum(bool(r['donor'] and not r['donor']['strict']) for r in result.values()),
                          'eligible_one_slot': sum(bool(r['deep']) for r in result.values())},
                  elapsed_seconds=monotonic() - started, device=torch.cuda.get_device_name(),
                  max_memory_bytes=torch.cuda.max_memory_allocated(),
                  output={'file': PREDICTIONS, 'sha256': sha256(encoded).hexdigest(), 'bytes': len(encoded)})
    if input_relay_ref:
        for artifact in ('reservoir', 'blind', 'fit'):
            report[artifact]['mounted_ref'] = input_relay_ref
    (out / PREDICTION_SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['counts']), flush=True)


def pinned(ref, slug, pin):
    return (re.fullmatch(rf"(?:{'|'.join(OWNERS)})/{slug}/[1-9][0-9]*", ref or '') is not None
            and re.fullmatch('[a-f0-9]{64}', pin or '') is not None)


def pinned_blind(ref, pin):
    return pinned(ref, blind.SLUG, pin) or pinned(ref, BLIND_MIRROR_SLUG, pin)


def stage_glacier_relay(out, checkpoint_dir):
    """Stage the two owner-supplied checkpoint files and their unchanged fit seal."""
    seal_bytes = blind.checked(checkpoint_dir / FIT_SEAL, GLACIER_FIT_PIN)
    seal = json.loads(seal_bytes)
    if (seal['status'] != 'sealed' or seal['competition_submission'] is not False
            or seal['outputs'] != GLACIER_WEIGHTS):
        raise ValueError('Use the exact completed GLACIER checkpoint pair')
    files = {FIT_SEAL: seal_bytes}
    for name, spec in GLACIER_WEIGHTS.items():
        source = checkpoint_dir / name
        if source.stat().st_size != spec['bytes']:
            raise ValueError(f'Wrong checkpoint size: {name}')
        files[name] = blind.checked(source, spec['sha256'])
    metadata = dict(id=GLACIER_RELAY_REF.rsplit('/', 1)[0], title='Enveda 075 MaxSim GLACIER checkpoints',
                    licenses=[{'name': 'other'}],
                    description=f'Private byte-preserving checkpoint cache for {GLACIER_FIT_REF}.')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, raw in files.items():
        (out / name).write_bytes(raw)
    (out / 'dataset-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=GLACIER_RELAY_REF, source=GLACIER_FIT_REF, private=True, seal_sha256=GLACIER_FIT_PIN,
                outputs=GLACIER_WEIGHTS)


def package(out, owner, slug, mounts, common, runtime, outputs, gpu=False, datasets=()):
    compile(runtime, slug, 'exec')
    filename = 'experiment.ipynb' if gpu else 'run.py'
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file=filename, language='python',
                    kernel_type='notebook' if gpu else 'script',
                    is_private=True, enable_gpu=gpu, enable_internet=False, kernel_sources=list(mounts),
                    competition_sources=[], dataset_sources=[common['WHEEL'] + '/1', *datasets],
                    docker_image=common['IMAGE'])
    if gpu:
        metadata['machine_shape'] = 'NvidiaTeslaT4'
        notebook = dict(nbformat=4, nbformat_minor=5, metadata={
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        }, cells=[dict(id='deep-retrieval', cell_type='code', execution_count=None, metadata={}, outputs=[],
                       source=runtime.splitlines(keepends=True))])
        runtime = json.dumps(notebook, indent=1) + '\n'
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / filename).write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{owner}/{slug}/1', outputs=list(outputs), mounts=list(mounts),
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


def build(out, owner, stage, source_ref, source_pin, blind_ref=None, blind_pin=None, fit_ref=None, fit_pin=None,
          input_relay_ref=None):
    predict = stage == 'predict'
    if input_relay_ref and (not predict or owner != DEEP_RELAY_REF.split('/')[0] or input_relay_ref != DEEP_RELAY_REF
                            or (source_ref, source_pin) != DEEP_RELAY_POOL or (blind_ref, blind_pin) != DEEP_RELAY_BLIND
                            or (fit_ref, fit_pin) != (GLACIER_FIT_REF, GLACIER_FIT_PIN)):
        raise ValueError('The deep input relay requires the exact same-owner dataset and all three original seals')
    source_slug = PREP_SLUG if predict else c34.SLUG
    if not pinned(source_ref, source_slug, source_pin):
        raise ValueError('Use the exact completed source version and its seal hash')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('PREDICT_POLICY', 'PREP_FILE', 'PREP_SEAL', 'PREDICTIONS', 'PREDICTION_SEAL',
                                           'TOP', 'LIMIT', 'FIELDS', 'ARMS', 'FIT_SEAL', 'CASES', 'SCANS',
                                           'MAX_SCORE_ELEMENTS', 'MAX_CANDIDATE_BATCH')}
    constants.update(SOURCE_FILE=c34.RESERVOIR, SOURCE_SEAL=c34.SEAL, BLIND_SEAL=blind.SEAL, BLIND_SPECTRA=blind.SPECTRA)
    model = (HERE / 'sim_pair_encoder.py').read_bytes() if predict else b''
    constants['MODEL_SHA'] = sha256(model).hexdigest()
    helpers = [blind.checked, blind.file_for, checked_parquet, identity_key, cases_from_row_groups, require_blind]
    datasets = ()
    if predict:
        glacier = fit_ref in (GLACIER_FIT_REF, GLACIER_RELAY_REF) and fit_pin == GLACIER_FIT_PIN
        if not pinned_blind(blind_ref, blind_pin) or not (glacier or pinned(fit_ref, 'enveda-075-sim-pair-late-fit', fit_pin)):
            raise ValueError('Use exact measured blind spectra and paired model checkpoints with verified seals')
        if glacier and constants['MODEL_SHA'] != GLACIER_MODEL_PIN:
            raise ValueError('The encoder source differs from the sealed GLACIER training model')
        constants.update(GLACIER_FIT_REF=GLACIER_FIT_REF, GLACIER_RELAY_REF=GLACIER_RELAY_REF)
        mounts = (source_ref, blind_ref)
        if input_relay_ref:
            mounts = ()
            datasets = (input_relay_ref,)
        elif fit_ref == GLACIER_RELAY_REF:
            if owner != GLACIER_RELAY_REF.split('/')[0]:
                raise ValueError('The private checkpoint cache must share the prediction owner')
            datasets = (fit_ref,)
        else:
            mounts += (fit_ref,)
        args = (source_ref, source_pin, blind_ref, blind_pin, fit_ref, fit_pin)
        if input_relay_ref:
            args += (input_relay_ref,)
        helpers.extend((case_digest, read_reservoir, pack_scans, encode_views, maxsim_scores, frozen_models, retrieve))
        slug, outputs = PREDICT_SLUG, (PREDICTION_SEAL, PREDICTIONS)
    else:
        mounts = (source_ref,)
        args = (source_ref, source_pin)
        helpers.append(prepare)
        slug, outputs = PREP_SLUG, (PREP_SEAL, PREP_FILE)
    runtime = '\n\n'.join((
        'import os,json,subprocess,sys\nimport pyarrow as pa\nimport pyarrow.parquet as pq\n'
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'from io import BytesIO\nfrom math import isfinite\nfrom pathlib import Path\nfrom time import monotonic\n'
        "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()), model.decode(),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(helper) for helper in helpers), f'{helpers[-1].__name__}(inputs,out,*{args!r})\n',
    ))
    return package(out, owner, slug, mounts, common, runtime, outputs, gpu=predict, datasets=datasets)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'predict', 'stage-glacier-relay'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--owner', choices=OWNERS, default='qingyu1232')
    cli.add_argument('--checkpoint-dir', type=Path)
    for key in ('source-ref', 'source-pin', 'blind-ref', 'blind-pin', 'fit-ref', 'fit-pin', 'input-relay-ref'):
        cli.add_argument(f'--{key}')
    args = vars(cli.parse_args())
    checkpoint_dir = args.pop('checkpoint_dir')
    if args['stage'] == 'stage-glacier-relay':
        if checkpoint_dir is None or args['owner'] != GLACIER_RELAY_REF.split('/')[0] or args['input_relay_ref']:
            cli.error('GLACIER relay requires --checkpoint-dir and the qingyu1232 owner')
        report = stage_glacier_relay(args['out'], checkpoint_dir)
    else:
        if checkpoint_dir is not None or not (args['source_ref'] and args['source_pin']):
            cli.error('Research packages require --source-ref and --source-pin')
        report = build(**args)
    print(json.dumps(report))
