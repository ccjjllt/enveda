"""Replay the C32 fingerprint channel under deterministic partial collision-energy loss."""

import argparse
import ast
from base64 import b64decode
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_public_grade as public
import e180121_v80_public_truth_proof as proof
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'zhuating'
SLUG = 'enveda-075-e180121-fpnet-partial-ce'
STEM = 'e180121_fpnet_partial_ce'
ASSETS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
COMPETITION = 'enveda-casmi26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
MASK_SEED = 'enveda075/c32_partial_ce/2026-11-30/'
ARMS = ('archived', 'complete', 'unrepaired', 'fallback25', 'query_median')
CPU_BUDGET = 2400
POLICY = (
    'Use the original C32 fingerprint inference and fixed archived top-40 Engine2 candidate sets. '
    'Recompute the native 6930-bit candidate fingerprints and rank by the native raw fingerprint dot product only. '
    'On groups with at least two scans, remove the collision energy from exactly one scan chosen by a fixed '
    'digest of the opaque scan ID. Compare the recorded eV, original nonfinite encoding, per-missing-scan '
    '25 eV fallback and median of the other scans. Unscoreable output abstains to the archived Engine2 order. '
    'The primary subset has at least two distinct recorded energies remaining after the mask. '
    'Only the detached score reads the independently checked public truth. This measures conditional '
    'fingerprint ranking, without replaying C32 learned fusion or the competition terminal.'
)


def engine_lists(inputs, pins):
    location = checked(mounted(inputs, pins['archive_ref'], 'pc_guard_blind_seal.json'), pins['archive_sha256'])
    seal = json.loads(location.read_bytes())
    manifest = json.loads(checked(location.with_name('pc_guard_gpu_archive.json'),
                                  pins['gpu_archive_sha256']).read_bytes())
    if ((seal['status'], seal['cases'], seal['scans'], seal['query_sha256'], seal['bridge_sha256'],
         seal['gpu_archive_sha256'], seal['stock_last'], seal['new_model_requests'])
            != ('sealed', CASES, SCANS, QUERY_SHA, pins['bridge_sha256'], pins['gpu_archive_sha256'], True, 0)
            or manifest['source_sha256'] != pins['source_sha256'] or manifest['query_sha256'] != QUERY_SHA):
        raise ValueError('Expected the exact frozen E180121 original GPU archive')
    name = 'four_source_lists.json'
    payload = json.loads(checked(location.with_name(name), manifest['hashes'][name]).read_bytes())
    lists = {mid: row['engine2'] for mid, row in payload.items()}
    if len(lists) != CASES or any(not 1 <= len(slate) <= 40 or not all(isinstance(s, str) and s for s in slate)
                                 for slate in lists.values()):
        raise ValueError('Expected the original Engine2 candidate roster')
    return lists


def sampled_energy(scans):
    ids = [row['spectrum_id'] for row in scans]
    values = [parse_ce(row['collision_energy_ev']) for row in scans]
    if not all(np.isfinite(values)):
        raise ValueError('The unmodified comparison requires finite measured CE')
    if len(ids) < 2:
        return values, None, []
    removed = min(range(len(ids)), key=lambda i: sha256((MASK_SEED + ids[i]).encode()).digest())
    return values, removed, [value for i, value in enumerate(values) if i != removed]


def load_bank(inputs):
    import torch

    asset_slug = ASSETS.split('/')[1]
    checkpoint_dir = sorted({path.parent for path in inputs.rglob('fp_*.pt')
                             if 'casmi26-fp-models-v2' in path.parts and asset_slug in path.parts})
    if len(checkpoint_dir) != 1:
        raise ValueError('Expected the pinned original C32 checkpoint directory')
    paths = sorted(checkpoint_dir[0].glob('fp_*.pt'))
    if not paths:
        raise ValueError('No original C32 checkpoint files')
    coco = mounted(inputs, ASSETS, 'coco_fp.npy')
    bits = np.load(coco.with_name('fp_bits.npy'), allow_pickle=False)
    if bits.shape != (6930,) or bits.min() < 0 or bits.max() >= 10407 or len(set(bits)) != 6930:
        raise ValueError('The original C32 ordered fingerprint bit map differs')
    _g['bits'] = bits
    from rdkit.Chem import rdFingerprintGenerator
    _g['m2'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _g['m3'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _g['rk'] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    torch.set_num_threads(4)
    single, merged, bits_count = load_fp_models(paths, 'cpu')
    if not single or bits_count != 6930:
        raise ValueError('Original C32 model layout changed')
    return (single, merged, 'cpu'), dict(paths={p.name: digest(p) for p in paths},
                                          bits_sha256=digest(coco.with_name('fp_bits.npy')),
                                          single=len(single), merged=len(merged))


def fingerprint_order(slates, bank, scans, ce, removed, remaining):
    import statistics

    prepared = []
    for scan in scans:
        mzs = np.asarray(scan['ms2_mzs'], np.float32)
        intensities = np.asarray(scan['ms2_normalized_intensities'], np.float32)
        keep = mzs <= float(scan['precursor_mz']) + 2.
        mzs, intensities = mzs[keep], intensities[keep]
        prepared.append((mzs, intensities / intensities.max()
                         if len(intensities) and intensities.max() > 0 else intensities))
    mass = np.asarray([scan['precursor_mz'] for scan in scans], dtype=np.float32)
    adduct = [scan['adduct'] for scan in scans]
    instrument = [scan['instrument_type'] for scan in scans]
    mode = np.asarray([1. if scan['ionization_mode'] == 'positive' else -1. for scan in scans])
    encodings = {arm: ce.copy() for arm in ARMS if arm != 'archived'}
    if removed is not None:
        encodings['unrepaired'][removed] = parse_ce(None)
        encodings['fallback25'][removed] = 25.
        encodings['query_median'][removed] = statistics.median(remaining)

    stock = list(range(len(slates)))
    arrays = [cached_fp(literal) for literal in slates]
    slots = [i for i, array in enumerate(arrays) if array is not None]
    matrix = (np.asarray([arrays[i] for i in slots], dtype=np.float32) if slots else None)
    quality, orders, cached = {}, {'archived': stock}, {}
    for arm, values in encodings.items():
        energy = np.asarray(values, np.float32)
        signature = energy.tobytes()
        if signature not in cached:
            cached[signature] = molecule_logits(bank, prepared, mass, adduct, instrument, energy, mode)
        logits = cached[signature]
        finite = logits is not None and logits.shape == (6930,) and bool(np.isfinite(logits).all())
        quality[arm] = finite
        order = stock.copy()
        if matrix is not None and finite:
            scores = matrix @ logits.astype(np.float32)
            for slot, source in zip(slots, np.argsort(-scores, kind='stable'), strict=True):
                order[slot] = slots[int(source)]
        orders[arm] = order
    return orders, quality, len(slots)


def cached_fp(literal):
    result = fp_and_mass(literal)
    return np.unpackbits(result[0])[:6930] if result else None


def official_inventory(inputs):
    import pyarrow.parquet as pq

    train = checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA)
    counts = defaultdict(Counter)
    fields = ['inchikey14', 'ingest_lib', 'instrument_type', 'collision_energy_ev']
    missing_identity = 0
    for batch in pq.ParquetFile(train).iter_batches(columns=fields):
        for row in batch.to_pylist():
            values = row['collision_energy_ev']
            known = bool(values) and all(np.isfinite(float(v)) for v in values if v is not None)
            known &= bool(values) and all(v is not None for v in values)
            mol = row['inchikey14']
            if not mol:
                missing_identity += 1
                continue
            source, instru = row['ingest_lib'] or '(missing)', row['instrument_type'] or '(missing)'
            flag = 1 if known else 2
            counts[(source, instru)][mol] |= flag
            counts[('(all)', '(all)')][mol] |= flag
    result = []
    for (source, instrument), keyed in sorted(counts.items()):
        groups = Counter(keyed.values())
        result.append(dict(source=source, instrument=instrument, molecules=len(keyed),
                           all_measured=groups[1], all_missing=groups[2], partial_missing=groups[3]))
    return dict(train_sha256=TRAIN_SHA, scanned=pq.ParquetFile(train).metadata.num_rows,
                identity_field='inchikey14', scans_without_identity=missing_identity,
                scope='Official training structures within acquisition strata', groups=result)


def encode(out, name, content):
    raw = (json.dumps(content, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / name).write_bytes(raw)
    return sha256(raw).hexdigest()


def blind(inputs, out, pins):
    from time import monotonic

    start = monotonic()
    bank, models = load_bank(inputs)
    groups = read_acquisitions(inputs, pins['bridge_ref'], pins['bridge_sha256'])
    slates = engine_lists(inputs, pins)
    if groups.keys() != slates.keys():
        raise ValueError('Original acquisition and Engine2 rosters differ')
    records = {}
    for mid, scans in sorted(groups.items()):
        if monotonic() - start > CPU_BUDGET:
            raise TimeoutError('The predeclared C32 blind budget expired')
        values, removed, remaining = sampled_energy(scans)
        orders, finite, coverage = fingerprint_order(slates[mid], bank, scans, values, removed, remaining)
        records[mid] = dict(masked_scan=removed, retained_distinct=len(set(remaining)), scoreable=coverage,
                            arms=orders, finite=finite)
    coverage = official_inventory(inputs) if pins['training_inventory'] else None
    data_sha = encode(out, STEM + '_orders.json', records)
    report = dict(status='sealed', pins=pins, cases=CASES, scans=SCANS, arms=list(ARMS),
                  masked_cases=sum(row['masked_scan'] is not None for row in records.values()),
                  primary_cases=sum(row['retained_distinct'] >= 2 for row in records.values()),
                  finite=dict(Counter(arm for row in records.values() for arm, good in row['finite'].items() if good)),
                  orders_sha256=data_sha, model_files=models, training_coverage=coverage, labels_mounted=False,
                  competition_submission=False, policy=POLICY, elapsed_seconds=monotonic() - start)
    report_sha = encode(out, STEM + '_seal.json', report)
    print(json.dumps(dict(seal_sha256=report_sha, **report)), flush=True)


def grade(inputs, out, pins, blind_ref, blind_pin, truth_pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = checked(mounted(inputs, blind_ref, STEM + '_seal.json'), blind_pin)
    seal = json.loads(path.read_bytes())
    expected = ('sealed', pins, CASES, SCANS, list(ARMS), False, False, POLICY)
    if tuple(seal[key] for key in ('status','pins','cases','scans','arms','labels_mounted',
                                   'competition_submission','policy')) != expected:
        raise ValueError('Expected independently sealed C32 partial-CE predictions')
    records = json.loads(checked(path.with_name(STEM + '_orders.json'), seal['orders_sha256']).read_bytes())
    groups = read_acquisitions(inputs, pins['bridge_ref'], pins['bridge_sha256'])
    slates = engine_lists(inputs, pins)
    truth, binding, truth_sha = read_public_assignment(inputs, pins['bridge_ref'], pins['bridge_sha256'],
                                                       truth_pins['compact_ref'], truth_pins['compact_sha256'])
    if (truth_sha != TRUTH_SHA or binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                                                   ambiguous_scan_signatures=0)
            or records.keys() != groups.keys() or records.keys() != slates.keys() or records.keys() != truth.keys()):
        raise ValueError('The frozen candidate, prediction and independent truth rosters differ')
    identify = identity_function()
    rows = []
    for mid, record in sorted(records.items()):
        _, removed, remaining = sampled_energy(groups[mid])
        lite = slates[mid]
        slots = list(range(len(lite)))
        orders = record['arms']
        if (record['masked_scan'] != removed or record['retained_distinct'] != len(set(remaining))
                or not 0 <= record['scoreable'] <= len(lite) or set(orders) != set(ARMS) or orders['archived'] != slots
                or any(sorted(orders[arm]) != slots for arm in ARMS)
                or any(orders[arm] != slots for arm in ARMS[1:] if not record['finite'][arm])
                or removed is None and any(orders[arm] != orders['complete'] for arm in ARMS[1:])):
            raise ValueError('The original masks, abstention or frozen candidate identities changed')
        target = truth[mid]['identity']
        candidates = list(map(identify, lite))
        ranks = {arm: next((i for i, slot in enumerate(order[:25], 1) if candidates[slot] == target), 0)
                 for arm, order in orders.items()}
        rows.append(dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, masked=removed is not None,
                         primary=len(set(remaining)) >= 2, finite=record['finite'], **ranks))
    cohorts = dict(all=rows, masked=[row for row in rows if row['masked']],
                   primary=[row for row in rows if row['primary']])
    if not cohorts['primary'] or len(cohorts['primary']) != seal['primary_cases']:
        raise ValueError('Primary group coverage differs from the blind receipt')
    pairs = [('query_median', 'fallback25'), ('fallback25', 'unrepaired'), ('query_median', 'unrepaired'),
             ('query_median', 'complete'), ('fallback25', 'complete'), ('complete', 'archived')]

    def compare(group):
        metrics = {}
        for arm, baseline in pairs:
            result = summary(group, arm, baseline)
            for cutoff in result['cutoffs'].values():
                cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
            metrics[f'{arm}_vs_{baseline}'] = result
        return metrics

    report = dict(status='scored', cases=CASES, scans=SCANS, policy=POLICY, pins=pins, blind_ref=blind_ref,
                  blind_seal_sha256=blind_pin, truth_sha256=truth_sha, primary='primary/query_median_vs_fallback25',
                  groups={name: dict(cases=len(group), comparison=compare(group)) for name, group in cohorts.items()},
                  individual_rows_exported=False, competition_submission=False)
    report_sha = encode(out, STEM + '_score.json', report)
    print(json.dumps(dict(result_sha256=report_sha, **report)), flush=True)


def native_modules(author, pins):
    def literal(source, name):
        (node,) = (node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == name for t in node.targets))
        return ast.literal_eval(node.value)

    raw = author.read_bytes()
    if sha256(raw).hexdigest() != pins['notebook_sha256']:
        raise ValueError('Expected exact Koushik v1 notebook')
    source = ''.join(json.loads(raw)['cells'][4]['source'])
    inner = b64decode(literal(source, 'FROZEN_B64'), validate=True)
    if sha256(inner).hexdigest() != pins['inner_sha256']:
        raise ValueError('Expected exact archived inner notebook')
    cell = ''.join(json.loads(inner)['cells'][32]['source'])
    modules = literal(cell, 'ENG_FILES')
    values = {'casmi_engine.py': pins['c32_casmi_engine_sha256'], 'pv_fp.py': pins['c32_pv_fp_sha256']}
    if any(sha256(modules[name].encode()).hexdigest() != pin for name, pin in values.items()):
        raise ValueError('The original C32 model or raw feature source differs')
    engine = modules['casmi_engine.py']
    helpers = [ast.get_source_segment(engine, node) for node in ast.parse(engine).body
               if isinstance(node, ast.FunctionDef) and node.name in ('parse_ce', 'fp_and_mass')]
    if len(helpers) != 2:
        raise ValueError('Expected both native C32 feature definitions')
    return modules['pv_fp.py'], *helpers


def build(stage, out, author, blind_seal=None, training_inventory=True, blind_version=1):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    archive = json.loads((REFS / '075-e180121-v80-source-held-zhuating-2026-11-30.json').read_bytes())
    bridge = json.loads((REFS / '075-e180121-v80-acquisition-bridge-zhuating-2026-11-30.json').read_bytes())
    lineage = json.loads((REFS / '075-v80-c32-ce-finiteness-audit-2026-11-30.json').read_bytes())['author_source']
    if (archive['kaggle_status'] != 'COMPLETE' or bridge['status'] != 'VERIFIED_BRIDGE'
            or archive['result']['bridge_sha256'] != bridge['aggregate_sha256']):
        raise ValueError('Expected the native E180121 qualified input/output custody')
    pins = dict(bridge_ref=bridge['ref'], bridge_sha256=bridge['aggregate_sha256'], archive_ref=archive['ref'],
                archive_sha256=archive['aggregate_sha256'], gpu_archive_sha256=archive['result']['gpu_archive_sha256'],
                source_sha256=lineage['notebook_sha256'], pv_fp_sha256=lineage['c32_pv_fp_sha256'],
                model_assets=ASSETS, training_inventory=training_inventory)
    names = dict(ARMS=ARMS, STEM=STEM, MASK_SEED=MASK_SEED, ASSETS=ASSETS, COMPETITION=COMPETITION, TRAIN_SHA=TRAIN_SHA,
                 CPU_BUDGET=CPU_BUDGET, POLICY=POLICY, TRUTH_SHA=public.TRUTH_SHA)
    runtime = [*proof.proof_runtime(common, 'public' if stage == 'grade' else 'reference'),
               'from collections import defaultdict', '\n'.join(f'{key} = {value!r}' for key, value in names.items()),
               *map(getsource, (engine_lists, sampled_energy, encode))]
    modules = native_modules(author, lineage)
    kernels = [archive['ref'], bridge['ref']]
    datasets = [common['WHEEL'] + '/1']
    competition = []
    if stage == 'blind':
        slug = SLUG
        datasets += [ASSETS]
        competition = [COMPETITION] if training_inventory else []
        runtime.extend((*modules, '_g = {}\n@lru_cache(maxsize=4096)\n' + getsource(cached_fp),
                        *map(getsource, (load_bank, fingerprint_order, official_inventory, blind)),
                        f'blind(inputs, Path("/kaggle/working"), {pins!r})'))
        outputs = [STEM + '_seal.json', STEM + '_orders.json']
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_seal or ''):
            raise ValueError('Supply the exact completed blind seal SHA-256')
        slug = SLUG + '-score'
        truth = public.verified_truth()
        blind_ref = f'{OWNER}/{SLUG}/{blind_version}'
        kernels += [blind_ref]
        datasets += [truth['compact_ref']]
        runtime.extend((modules[-1], functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade),
                        f'grade(inputs, Path("/kaggle/working"), {pins!r}, {blind_ref!r}, {blind_seal!r}, {truth!r})'))
        outputs = [STEM + '_score.json']
    code = '\n\n'.join(runtime) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competition,
                kernel_sources=kernels, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(device='CPU', outputs=outputs, pins=pins))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--author', type=Path, default=Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb'))
    cli.add_argument('--blind-seal')
    cli.add_argument('--blind-version', type=int, choices=(1, 2), default=1)
    cli.add_argument('--no-training-inventory', action='store_false', dest='training_inventory')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
