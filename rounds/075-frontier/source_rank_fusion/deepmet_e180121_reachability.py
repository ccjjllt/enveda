"""Freeze DeepMet candidate retrieval on E180121 and score it independently on Kaggle CPU."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import deepmet_public_catalog as catalog


HERE = Path(__file__).resolve().parent
OWNER = catalog.OWNER
SLUG = 'enveda-075-deepmet-e180121-reach'
ASSET = f'{OWNER}/{catalog.SLUG}/1'
ASSET_FILE, ASSET_SEAL = catalog.FILE, catalog.RESULT
ASSET_MD5, ASSET_RECORD = catalog.MD5, catalog.RECORD
ASSET_SHA = '3530198e5ea8b9be02b4fad29a92c480db98410c10f60f99534b39776bec27ea'
ASSET_COLUMNS = ['SMILES', 'InChIKey', 'Mass', 'Formula', 'Frequency', 'HMDB ID', 'Status', 'In ChEMBL?']
ASSET_ROWS = 2_406_258
QUERY = f'{OWNER}/enveda-075-e180-full-blind-input/1'
BASE = f'{OWNER}/enveda-075-first-formula-baseline-e180/2'
COCONUT = f'{OWNER}/enveda-075-e180121-catalog-pool/1'
INDEX = f'{OWNER}/enveda-075-coconut-formula-index/1'
LABELS = f'{OWNER}/enveda-075-e180121-catalog-pool-score/1'
QUERY_SHA = '6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b'
C34_SHA = 'f9404c9276c1208e82c4dda93329f3fffd8096c8cedf98338feb76776765422f'
C41_SHA = '7fc3f74d2f88c9952e11b931ef6624e3fd51c374203d1828b691bed94e1a39c7'
COCONUT_SEAL_SHA = '95a18c6d6dd1752205e423bf3c9a6869990fc4597e4c26ced27fcbc4f7fb15df'
COCONUT_POOL_SHA = 'f6b5c7d36e9ef7bda7a7a0c861373162b0f19baa41972de8a757820e0ecb4b21'
INDEX_SHA = 'f68932a6f675999ac58eb92d4616ba8297fbcbc6a3c47da77602590585832965'
INDEX_FILE = 'coconut_formula_index.parquet'
LABEL_FILE = 'e180121_score_only_labels.json'
LABEL_SEAL = 'e180121_score_only_labels_seal.json'
LABEL_SHA = '10f64f7caaefc607e13644cb566c803adf31f6fa7e48db36a6cde78c382686e6'
LABEL_SEAL_SHA = '5bc8d3f093d28f8dd2bb24e0a545c83b081f3ab5301417d00177c2d28e17c16e'
PREDICTIONS = 'deepmet_e180121_candidates.json'
SEAL = 'deepmet_e180121_blind.json'
RESULT = 'deepmet_e180121_score.json'
CASES, SCANS, BUDGET = 121, 299, 25
PROTON, PPM = 1.007276466621, 10.
SOURCE_MASS_PADDING_DA = 5e-4
POLICY = (
    'For each originally selected measured E180121 scan, take neutral connected DeepMet identities '
    'within 10 ppm of precursor minus proton mass. Rank each official identity by its best '
    'published sampling frequency, absolute ppm, and literal SMILES. Compare mass-only and '
    'the same candidates also satisfying the frozen first C34 formula, each capped at 25 for ranking. '
    'Check overlap with original C41 and canonical COCONUT at the same eligible formula and mass. '
    'Report all-pool reachability and top-25 reachability separately. No final slate changes.'
)


def checked(path, pin):
    with path.open('rb') as stream:
        actual = file_digest(stream, 'sha256').hexdigest()
    if actual != pin:
        raise ValueError(f'{path.name} differs from its known digest')
    return path


def mounted(inputs, ref, name):
    slug = ref.split('/')[1]
    path, = {p.resolve() for p in inputs.rglob(name) if slug in p.parts}
    return path


def read_json(path, pin):
    return json.loads(checked(path, pin).read_bytes())


def emit(path, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def normalized_literal(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    return hill(CalcMolFormula(mol)), CalcExactMolWt(mol)


def panel(inputs):
    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    queries = checked(mounted(inputs, QUERY, 'test.parquet'), QUERY_SHA)
    stock = read_json(mounted(inputs, BASE, 'e004_candidate_inputs.json'), C41_SHA)['pubchem']
    c34 = read_json(mounted(inputs, BASE, 'pc_lists.json'), C34_SHA)
    path = mounted(inputs, COCONUT, 'e180121_catalog_pool_seal.json')
    pool_seal = read_json(path, COCONUT_SEAL_SHA)
    pool = read_json(path.with_name('e180121_catalog_pool.json'), COCONUT_POOL_SHA)
    if (pool_seal['status'], pool_seal['query_sha256'], pool_seal['prediction_sha256'],
            pool_seal['c34_candidates_sha256']) != ('sealed', QUERY_SHA, COCONUT_POOL_SHA, C34_SHA):
        raise ValueError('The established COCONUT lineage differs')
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'precursor_mz',
               'collision_energy_ev', 'collision_energy_orig_units']
    groups, scans = defaultdict(list), set()
    for row in pq.read_table(queries, columns=columns).to_pylist():
        energy, = row['collision_energy_ev']
        if (row['adduct'] != '[M+H]+' or row['instrument_type'] != 'timsTOF' or not PROTON < row['precursor_mz'] < 2000
                or row['collision_energy_orig_units'] != 'eV' or energy not in (20., 40., 60.)
                or row['spectrum_id'] in scans):
            raise ValueError('Unexpected measured E180121 record')
        scans.add(row['spectrum_id'])
        groups[row['molecule_id']].append(row)
    if not (len(groups) == CASES and len(scans) == SCANS
            and groups.keys() == stock.keys() == c34.keys() == pool['queries'].keys() == pool['selections'].keys()):
        raise ValueError('E180121 query, C34, C41 and catalogue rosters differ')
    fixed = {}
    for mid, group in sorted(groups.items()):
        scan = min(group, key=lambda r: (abs(r['collision_energy_ev'][0] - 40.), r['spectrum_id']))
        selected = dict(spectrum_id=scan['spectrum_id'], recorded_single_ev=scan['collision_energy_ev'][0],
                        instrument=scan['instrument_type'], precursor_mz=scan['precursor_mz'], adduct=scan['adduct'])
        formula, = pool['queries'][mid]['catalog']
        original = c34[mid]['pc']
        if len(original) != BUDGET or len(stock[mid]['pc']) != BUDGET:
            raise ValueError('The exact original shortlist width differs')
        order = [hill(CalcMolFormula(Chem.MolFromSmiles(literal))) for literal in original]
        first = next((value for value in order if value), None)
        if (first != formula or selected != pool['selections'][mid]
                or formula != pool['queries'][mid]['c34_formulas'][0]):
            raise ValueError('The measured scan or first distinct C34 formula differs')
        fixed[mid] = dict(target=scan['precursor_mz'] - PROTON, spectrum_id=scan['spectrum_id'], formula=formula)
    return fixed, stock


def ranking(candidate):
    return -candidate[1], abs(candidate[2]), candidate[0]


def candidates(path, fixed, identify):
    centers = sorted((r['target'], mid) for mid, r in fixed.items())
    masses = [value for value, _ in centers]
    tolerance = PPM / 1e6
    pool = {mid: {} for mid in fixed}
    counts = Counter()
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ASSET_COLUMNS:
            raise ValueError(f'The publisher CSV schema differs: {reader.fieldnames!r}')
        for row in reader:
            counts['csv_rows'] += 1
            source_mass = float(row['Mass'])
            if not isfinite(source_mass) or source_mass <= 0:
                raise ValueError('The source catalogue has malformed exact mass')
            # The author reports rounded masses. Recompute the literal mass near the actual window.
            lo = bisect_left(masses, (source_mass - SOURCE_MASS_PADDING_DA) / (1 + tolerance))
            hi = bisect_right(masses, (source_mass + SOURCE_MASS_PADDING_DA) / (1 - tolerance))
            near = centers[lo:hi]
            if not near:
                continue
            counts['source_window_rows'] += 1
            smiles = row['SMILES']
            properties = normalized_literal(smiles)
            key = identify(smiles) if properties is not None and properties[0] else None
            if key is None:
                counts['excluded_metric_or_structure'] += 1
                continue
            formula, mass = properties
            # Formula policy and mass are always rederived in the competition RDKit runtime.
            if abs(source_mass - mass) > SOURCE_MASS_PADDING_DA:
                counts['source_mass_beyond_padding'] += 1
            count = float(row['Frequency'])
            if not isfinite(count) or count <= 0:
                raise ValueError('The source catalogue has malformed sampling frequency')
            for target, mid in near:
                error = 1e6 * (mass - target) / target
                if abs(error) > PPM:
                    continue
                original = pool[mid].get(key)
                candidate = [smiles, count, error, formula]
                if original is None or ranking(candidate) < ranking(original):
                    pool[mid][key] = candidate
    if counts['csv_rows'] != ASSET_ROWS:
        raise ValueError('The complete publisher catalogue failed its record-count or window check')
    counts.setdefault('source_mass_beyond_padding', 0)
    return {mid: sorted(values.values(), key=ranking) for mid, values in pool.items()}, dict(counts)


def predict(inputs, out, asset_pin):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob(LABEL_FILE)) or any(inputs.rglob(LABEL_SEAL)):
        raise ValueError('Detached labels are present in the blind retrieval inputs')
    fixed, _ = panel(inputs)
    path = mounted(inputs, ASSET, ASSET_SEAL)
    info = read_json(path, asset_pin)
    if (info['status'], info['publisher_md5'], info['file'], info['source'], info['license'],
            info['compressed_bytes'], info['columns'], info['records'], info['sha256'],
            info['hmdb_excluded_by_publisher'], info['competition_inputs']) != (
            'sealed', ASSET_MD5, ASSET_FILE, ASSET_RECORD, 'CC-BY-4.0', 76_132_690, ASSET_COLUMNS,
            ASSET_ROWS, ASSET_SHA, True, False):
        raise ValueError('Unexpected pinned no-HMDB DeepMet catalogue')
    path = checked(path.with_name(ASSET_FILE), ASSET_SHA)
    pool, counts = candidates(path, fixed, identity_function())
    prediction_sha = emit(out / PREDICTIONS, {mid: dict(fixed[mid], candidates=pool[mid]) for mid in fixed})
    receipt = dict(status='sealed', competition_submission=False, labels_mounted=False, cases=CASES,
                   scans=SCANS, budget=BUDGET, policy=POLICY, asset_ref=ASSET, asset_seal_sha256=asset_pin,
                   asset_sha256=info['sha256'], query_sha256=QUERY_SHA, c34_sha256=C34_SHA, c41_sha256=C41_SHA,
                   original_pool_sha256=COCONUT_POOL_SHA, prediction_sha256=prediction_sha,
                   source_mass_padding_da=SOURCE_MASS_PADDING_DA, csv=counts, candidates=sum(map(len, pool.values())))
    emit(out / SEAL, receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)


def coconut_keys(inputs, wanted, identify):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    path = checked(mounted(inputs, INDEX, INDEX_FILE), INDEX_SHA)
    table = pq.read_table(path, columns=['formula', 'canonical_smiles'])
    relevant = table.filter(pc.is_in(table['formula'], value_set=pa.array(sorted(wanted), type=pa.string())))
    out = defaultdict(lambda: defaultdict(set))
    for row in relevant.to_pylist():
        literal, source_formula = row['canonical_smiles'], row['formula']
        properties = normalized_literal(literal)
        if properties is None or properties[0] != source_formula:
            continue
        key = identify(literal)
        if key is not None:
            out[source_formula][key].add(properties[1])
    return out


def ranks(pool, truth, formula, target, identify):
    if pool != sorted(pool, key=ranking):
        raise ValueError('The frozen frequency ordering changed')
    unrestricted, gated = [], []
    seen = set()
    for literal, frequency, error, observed_formula in pool:
        checked_formula, mass = normalized_literal(literal)
        key = identify(literal)
        if (key is None or key in seen or not isfinite(frequency) or frequency <= 0 or not isfinite(error)
                or checked_formula != observed_formula or abs(error) > PPM
                or abs(1e6 * (mass - target) / target - error) > 1e-8):
            raise ValueError('An ineligible or duplicated DeepMet identity passed the frozen retrieval')
        seen.add(key)
        unrestricted.append(key)
        if observed_formula == formula:
            gated.append(key)
    return {name: dict(rank=order.index(truth) + 1 if truth in order else 0, candidates=len(order))
            for name, order in (('mass_only', unrestricted), ('c34_first_formula', gated))}


def grade(inputs, out, blind_pin):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    fixed, stock = panel(inputs)
    path = mounted(inputs, f'{OWNER}/{SLUG}/1', SEAL)
    seal = read_json(path, blind_pin)
    if (seal['status'], seal['policy'], seal['labels_mounted'], seal['competition_submission'], seal['cases'],
            seal['scans'], seal['budget'], seal['query_sha256'], seal['c34_sha256'], seal['c41_sha256'],
            seal['original_pool_sha256'], seal['asset_sha256'], seal['source_mass_padding_da']) != (
            'sealed', POLICY, False, False, CASES, SCANS, BUDGET, QUERY_SHA, C34_SHA, C41_SHA, COCONUT_POOL_SHA,
            ASSET_SHA, SOURCE_MASS_PADDING_DA):
        raise ValueError('Detached labels require the exact completed blind receipt')
    result = read_json(path.with_name(PREDICTIONS), seal['prediction_sha256'])
    label_path = mounted(inputs, LABELS, LABEL_SEAL)
    label_seal = read_json(label_path, LABEL_SEAL_SHA)
    labels = read_json(label_path.with_name(LABEL_FILE), LABEL_SHA)
    if (label_seal['status'] != 'sealed' or label_seal['label_sha256'] != LABEL_SHA or label_seal['query_sha256'] != QUERY_SHA
            or label_seal['pool_seal_sha256'] != COCONUT_SEAL_SHA or label_seal['cases'] != CASES
            or not fixed.keys() == labels.keys() == result.keys()
            or sum(len(v['candidates']) for v in result.values()) != seal['candidates']):
        raise ValueError('Scoring truth and the blind E180121 lineage do not reconcile')
    identify = identity_function()
    truth_properties = {mid: normalized_literal(label['smiles']) for mid, label in labels.items()}
    truth_keys = {mid: identify(label['smiles']) for mid, label in labels.items()}
    if None in truth_properties.values() or None in truth_keys.values() or len(set(truth_keys.values())) != CASES:
        raise ValueError('Expected 121 unique neutral normalized truth structures')
    # Score-only lookup measures original COCONUT reachability for every true formula, including C34 misses.
    coconut = coconut_keys(inputs, {prop[0] for prop in truth_properties.values()}, identify)
    rows = []
    for mid, item in result.items():
        if {name: item[name] for name in fixed[mid]} != fixed[mid]:
            raise ValueError('A frozen query or formula was altered before detached grading')
        label, key = labels[mid], truth_keys[mid]
        registered = label['official_identity']
        if key != (registered[0], tuple(tuple(part) for part in registered[1])):
            raise ValueError('Normalized truth differs from the sealed competition identity')
        order = [identify(literal) for literal in stock[mid]['pc']]
        if None in order:
            raise ValueError('An original C41 candidate cannot be normalized')
        original_rank = order.index(key) + 1 if key in order else 0
        formula, _ = truth_properties[mid]
        target = item['target']
        known = any(abs(1e6 * (mass - target) / target) <= PPM for mass in coconut[formula].get(key, ()))
        rows.append(dict(stock=original_rank, coconut=known, first_formula=formula == item['formula'],
                         scaffold_disjoint=label['scaffold_disjoint'], **ranks(item['candidates'], key,
                             item['formula'], target, identify)))
    if (sum(row['stock'] > 0 for row in rows), sum(row['first_formula'] for row in rows),
            sum(row['scaffold_disjoint'] for row in rows)) != (108, 116, 115):
        raise ValueError('Independent scoring did not reproduce exact historical C41, C34 and scaffold counts')
    stock_mrr = fsum(1. / row['stock'] for row in rows if row['stock']) / CASES
    if abs(stock_mrr - .7615172706081796) > 1e-12:
        raise ValueError('Independent scoring did not reproduce historical C41 MRR@25')
    scopes = dict(all=rows, stock_miss=[row for row in rows if not row['stock']],
                  stock_miss_scaffold_disjoint=[row for row in rows if not row['stock'] and row['scaffold_disjoint']])
    metrics = {}
    for scope, selected in scopes.items():
        metrics[scope] = {'cases': len(selected), 'stock_hits': sum(bool(r['stock']) for r in selected),
                          'coconut_hits_when_stock_absent': sum(r['coconut'] and not r['stock'] for r in selected)}
        for arm in ('mass_only', 'c34_first_formula'):
            metrics[scope][arm] = dict(candidate_slots=sum(min(r[arm]['candidates'], BUDGET) for r in selected),
                full_pool_hits=sum(r[arm]['rank'] > 0 for r in selected),
                top25_hits=sum(0 < r[arm]['rank'] <= BUDGET for r in selected),
                top25_stock_overlap=sum(0 < r[arm]['rank'] <= BUDGET and r['stock'] > 0 for r in selected),
                top25_coconut_overlap=sum(0 < r[arm]['rank'] <= BUDGET and r['coconut'] for r in selected),
                full_pool_absent_from_both=sum(r[arm]['rank'] > 0 and not (r['coconut'] or r['stock']) for r in selected),
                top25_absent_from_both=sum(0 < r[arm]['rank'] <= BUDGET and not (r['coconut'] or r['stock'])
                                         for r in selected))
    report = dict(status='scored', blind_seal_sha256=blind_pin, prediction_sha256=seal['prediction_sha256'],
                  asset_sha256=seal['asset_sha256'], label_sha256=LABEL_SHA, coconut_index_sha256=INDEX_SHA,
                  original_c41_mrr25=stock_mrr, competition_submission=False, policy=POLICY, metrics=metrics)
    emit(out / RESULT, report)
    print(json.dumps(report, sort_keys=True), flush=True)


def build(args):
    import re

    if not re.fullmatch('[0-9a-f]{64}', args.pin):
        raise ValueError('Supply the exact SHA-256 of the preceding sealed phase')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    extract = run_path(str(HERE / 'real_trace_build.py'))['functions']
    identity_source = extract(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    hill_source = extract(HERE.parent / 'formula_fiddle/catalog_prior.py', ('hill',))
    constants = {key: value for key, value in globals().items() if key.isupper() and key != 'HERE'}
    imports = ('import csv, gzip, json, re, subprocess, sys\nfrom bisect import bisect_left, bisect_right\n'
               'from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom math import fsum, isfinite\nfrom pathlib import Path\n'
               'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")')
    shared = (checked, mounted, read_json, emit, normalized_literal, panel, ranking)
    kernels = [QUERY, BASE, COCONUT]
    slug, output = SLUG, SEAL
    if args.phase == 'blind':
        sections, launch = (candidates, predict), f'predict(inputs, out, {args.pin!r})'
        kernels.append(ASSET)
    else:
        slug, output = SLUG + '-score', RESULT
        sections, launch = (coconut_keys, ranks, grade), f'grade(inputs, out, {args.pin!r})'
        kernels.extend([f'{OWNER}/{SLUG}/1', INDEX, LABELS])
    runtime = '\n\n'.join([imports, '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
                            hill_source, identity_source,
                            *(getsource(fn) for fn in (*shared, *sections)), common['METRIC_BOOTSTRAP'], launch]) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, language='python', code_file='run.py', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False,
                dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=kernels,
                competition_sources=[], docker_image=common['IMAGE'])
    metadata = json.dumps(meta, indent=2) + '\n'
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run.py').write_text(runtime)
    (args.out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=f'{OWNER}/{slug}/1', output=output, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('blind', 'score'))
    parser.add_argument('--pin', required=True)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args())))
