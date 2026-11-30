"""Package an independent CASMI 2022 fixed-slate ANN-SoLo diagnostic."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import annsolo_mol2vec_numeric_assets as numeric
import annsolo_mol2vec_public_assets as author
import casmi2022_holdout_exposure as exposure
import casmi2022_v4_blind_adapter as blind
import casmi2022_v4_native_ce as measured
import e180121_annsolo_shortlist as ann
import e180121_v80_c41_outsider_recall as outsiders
from e18096_v80_c41_physical_head import formula, payload_file
from e18096_v80_native_stage_grade import identity_digest
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from v80_split_acquisition_physics import native_key


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'jiyujia'
AUTHOR_REF = f'{OWNER}/{author.SLUG}/1'
NUMERIC_REF = f'{OWNER}/{numeric.SLUG}/1'
SLUG = 'enveda-075-casmi2022-annsolo-shortlist'
PLAN_REF = f'{OWNER}/{SLUG}-blind/1'
PLAN_SEAL = 'casmi2022_annsolo_shortlist_blind_seal.json'
PLAN = 'casmi2022_annsolo_shortlist_positions.json'
SCORE = 'casmi2022_annsolo_shortlist_score.json'
STOCK = 'casmi2022_v4.csv'
HELD = 42
ARMS = ('real', 'guarded', 'wrong', 'wrong_guarded')
POLICY = (
    'Use the exact CASMI 2022 measured-acquisition v4 terminal candidates. Keep terminal rank one and '
    'candidate identities fixed everywhere. Compare original order, ANN-SoLo reranking from rank two, '
    'and a weak-library/no-APEX arm limited to same-formula positions two through five. Use the same '
    'frozen publisher checkpoint and candidate vectors for the measured and wrong spectra. Wrong donors '
    'must share measured instrument, adduct, energy and polarity, be within 10 ppm and have distinct '
    'peaks. Detached grading excludes wrong donors with the same identity or overlapping generic scaffold '
    'and uses only the 42 independently audited held identities. No new candidate insertions or tuning.'
)


def terminal():
    path = file_for(inputs, PINS['native_ref'], STOCK_SEAL)
    seal = json.loads(payload_file(path, PINS['native_seal']).read_bytes())
    if (seal['status'], seal['cases'], seal['scans'], seal['no_labels'], seal['competition_submission'],
        seal['roster_sha256'], seal['blind_manifest_sha256'], seal['hashes'][STOCK],
        seal['hashes'][PREDICTIONS], seal['hashes'][JOIN]) != (
            'sealed', CASES, CASES, True, False, ROSTER_PIN, BLIND_PIN,
            PINS['stock_sha256'], PINS['lists_sha256'], PINS['join_sha256']):
        raise ValueError('The exact label-free measured terminal archive is required')
    slates = original_slates(payload_file(path.with_name(STOCK), PINS['stock_sha256']).read_bytes())
    scores = json.loads(payload_file(path.with_name(PREDICTIONS), PINS['lists_sha256']).read_bytes())
    if (len(slates) != CASES or list(slates) != list(scores)
            or sha256(''.join(mid + '\n' for mid in slates).encode()).hexdigest() != ROSTER_PIN
            or any(row['v4'] != slates[mid] or type(row['guarded']) is not bool for mid, row in scores.items())):
        raise ValueError('The terminal slate or its original gate differs')
    return slates, {mid: row['guarded'] for mid, row in scores.items()}, path


def read_scans(path):
    import pyarrow.parquet as pq

    source = file_for(inputs, BLIND_REF, BLIND_FILE)
    seal = json.loads(payload_file(source, BLIND_PIN).read_bytes())
    join = json.loads(payload_file(path.with_name(JOIN), PINS['join_sha256']).read_bytes())
    if (seal['status'], seal['mode'], seal['cases'], seal['scans'], seal['labels_exported'],
        seal['cohort_roster_sha256'], seal['outputs']['test.parquet']['sha256']) != (
            'sealed', 'blind', CASES, CASES, False, ROSTER_PIN, QUERY_PIN) or (
        join['status'], join['cases'], join['roster_sha256'], join['original_query_sha256'],
        join['query_sha256'], join['labels_read'], join['competition_submission']) != (
            'sealed', CASES, ROSTER_PIN, QUERY_PIN, PINS['measured_query_sha256'], False, False):
        raise ValueError('CASMI blind spectra or measured metadata do not bind the original roster')
    table = pq.read_table(payload_file(source.with_name('test.parquet'), QUERY_PIN), columns=[
        'molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'precursor_mz',
        'ms2_mzs', 'ms2_normalized_intensities']).to_pylist()
    if (len(table) != CASES or len({row['spectrum_id'] for row in table}) != CASES
            or [row['molecule_id'] for row in table] != sorted(join['changes'])):
        raise ValueError('The measured CASMI scan roster changed')
    by_case = {}
    for row in table:
        mid = row['molecule_id']
        meta = join['changes'][mid]
        units = 'eV' if meta['ev'] is not None else 'NCE' if meta['nce'] is not None else ''
        value = meta['ev'] if units == 'eV' else meta['nce']
        precursor = row['precursor_mz']
        if (row['adduct'] != '[M+H]+' or row['ionization_mode'] != 'positive'
                or not isfinite(precursor) or precursor <= 0):
            raise ValueError('Unexpected CASMI polarity, adduct or precursor')
        scan = dict(mz=row['ms2_mzs'], it=row['ms2_normalized_intensities'], prec=precursor,
                    adduct=row['adduct'], mode=row['ionization_mode'],
                    instrument='Orbitrap' if meta['instrument'] else '', ce_units=units, ce_orig=value)
        by_case[mid] = [(row['spectrum_id'], scan)]
    return by_case


def predict(asset_pin, numeric_pin):
    if any(inputs.rglob(LABEL_FILE)) or any(inputs.rglob(EXPOSURE_FILE)):
        raise ValueError('The blind CASMI phase requires no detached grading assets')
    root = file_for(inputs, AUTHOR_REF, AUTHOR_SEAL)
    numeric = file_for(inputs, NUMERIC_REF, NUMERIC_SEAL)
    asset = json.loads(payload_file(root, asset_pin).read_bytes())
    dictionary = json.loads(payload_file(numeric, numeric_pin).read_bytes())
    if (asset['status'], asset['public_assets_only'], asset['research_inputs'],
        asset['checkpoint']['sha256'], asset['upstream']['spectrum_sha256'],
        dictionary['status'], dictionary['source_ref'], dictionary['source_seal_sha256'],
        dictionary['output_numpy_pickle'], dictionary['tokens_sha256'], dictionary['vectors_sha256']) != (
            'sealed', True, False, PINS['expected_checkpoint'], SPECTRUM_SHA,
            'sealed', AUTHOR_REF, asset_pin, False, PINS['expected_tokens'], PINS['expected_vectors']):
        raise ValueError('Public assets differ from the independently verified publisher bytes')
    words = json.loads(payload_file(numeric.with_name(TOKENS), dictionary['tokens_sha256']).read_bytes())
    vectors = np.load(payload_file(numeric.with_name(VECTORS), dictionary['vectors_sha256']),
                      mmap_mode='r', allow_pickle=False)
    if vectors.shape != (len(words), 300) or vectors.dtype != np.dtype('<f4') or len(set(words)) != len(words):
        raise ValueError('The numerical Mol2vec vocabulary differs')
    word_index = {word: i for i, word in enumerate(words)}
    slates, gates, archive = terminal()
    scans = read_scans(archive)
    if list(slates) != list(scans):
        raise ValueError('The archived slates and original measured query order differ')
    vectorize = author_features(root.parent, asset)
    features = {mid: spectrum_feature(records[0][1], vectorize) for mid, records in scans.items()}
    model = payload_file(root.with_name(WEIGHTS), asset['checkpoint']['sha256'])
    encoded = embeddings(model, features)
    identify = identity_function()
    plan = {}
    for mid, slate in slates.items():
        stock_keys = [identity_digest(identify(value)) for value in slate]
        original = list(range(len(slate)))
        row = dict(stock=stock_keys, orders={arm: original for arm in ARMS}, supported=False, donor=None)
        plan[mid] = row
        if mid not in encoded:
            continue
        candidates = [molecule_vector(value, word_index, vectors) for value in slate]
        if any(vector is None for vector in candidates):
            continue
        matrix = np.asarray(candidates)
        slots = guarded_positions(slate, gates[mid])
        for arm, query in (('real', mid), ('wrong', choose_donor(mid, [scans[mid][0][1]], scans)[0])):
            if query not in encoded:
                continue
            similarities = matrix @ encoded[query]
            _, row['orders'][arm] = shortlist_positions(similarities, original[1:])
            protected_arm = 'guarded' if arm == 'real' else 'wrong_guarded'
            _, row['orders'][protected_arm] = shortlist_positions(similarities, slots)
            if arm == 'real':
                row['supported'] = True
            else:
                row['donor'] = query
    plan_pin = emit(out / PLAN, plan)
    result = dict(status='sealed', cases=CASES, scans=CASES, plan_sha256=plan_pin, policy=POLICY,
                  asset_seal_sha256=asset_pin, numeric_seal_sha256=numeric_pin, stock_sha256=PINS['stock_sha256'],
                  supported=sum(row['supported'] for row in plan.values()),
                  paired=sum(row['donor'] is not None for row in plan.values()),
                  encoded_scans=len(encoded), no_labels=True, competition_submission=False)
    emit(out / PLAN_SEAL, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def score(pin):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, PLAN_REF, PLAN_SEAL)
    seal = json.loads(payload_file(path, pin).read_bytes())
    if (seal['status'], seal['cases'], seal['no_labels'], seal['competition_submission'], seal['policy'],
        seal['stock_sha256']) != ('sealed', CASES, True, False, POLICY, PINS['stock_sha256']):
        raise ValueError('Unexpected sealed CASMI prediction')
    plan = json.loads(payload_file(path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    slates, gates, _ = terminal()
    if plan.keys() != slates.keys() or (seal['supported'], seal['paired']) != (
            sum(row['supported'] for row in plan.values()), sum(row['donor'] is not None for row in plan.values())):
        raise ValueError('Blind plan coverage differs')
    detached = file_for(inputs, PINS['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(payload_file(detached, PINS['exposure_seal']).read_bytes())
    roster = audit['eligible_ids']
    if (audit['status'], audit['blind_roster_sha256'], roster['sha256'], audit['assets']['labels']) != (
        'AUDITED', ROSTER_PIN, PINS['held_sha256'], dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)):
        raise ValueError('The independent identity/scaffold holdout differs')
    held = json.loads(payload_file(detached.with_name(roster['file']), PINS['held_sha256']).read_bytes())
    labels_root = file_for(inputs, LABEL_REF, LABEL_MANIFEST)
    manifest = json.loads(payload_file(labels_root, LABEL_MANIFEST_PIN).read_bytes())
    if (manifest['mode'], manifest['status'], manifest['labels_exported'], manifest['cohort_roster_sha256'],
        manifest['outputs'][LABEL_FILE]['sha256']) != ('labels', 'sealed', True, ROSTER_PIN, LABEL_PIN):
        raise ValueError('The independently sealed CASMI labels differ')
    raw = payload_file(labels_root.with_name(LABEL_FILE), LABEL_PIN).read_text()
    labels = {row['molecule_id']: row['truth_smiles'] for row in csv.DictReader(StringIO(raw))}
    rank_path = file_for(inputs, PINS['stock_grade_ref'], PAIRED)
    stock_grade = payload_file(rank_path, PINS['stock_ranks_sha256']).read_text()
    ranks_by_id = {row['molecule_id']: int(row['measured_v4']) for row in csv.DictReader(StringIO(stock_grade))}
    if labels.keys() != slates.keys() or len(held) != HELD or set(held) != ranks_by_id.keys():
        raise ValueError('The detached and historical CASMI grading populations differ')
    identify = identity_function()
    rows = []
    for mid in held:
        row, slate = plan[mid], slates[mid]
        keys = [identity_digest(identify(value)) for value in slate]
        truth = identify(labels[mid])
        answer = identity_digest(truth)
        rank = keys.index(answer) + 1 if answer in keys else 0
        expected = list(range(len(slate)))
        protected = set(guarded_positions(slate, gates[mid]))
        cores = generic_cores(Chem.MolFromSmiles(labels[mid]))
        if row['stock'] != keys or rank != ranks_by_id[mid] or set(row['orders']) != set(ARMS) or not cores:
            raise ValueError('The archived CASMI stock rank, scaffold or decision plan failed parity')
        donor = row['donor']
        paired = False
        if donor is not None:
            if not row['supported'] or donor not in labels or mid == donor:
                raise ValueError('An unmatched blind donor was declared')
            other = generic_cores(Chem.MolFromSmiles(labels[donor]))
            paired = bool(other and not cores.intersection(other) and truth != identify(labels[donor]))
        record = dict(molecule_id=mid, scaffold=min(cores), stock=rank, supported=row['supported'], paired=paired)
        for arm, order in row['orders'].items():
            if (sorted(order) != expected or order[0] != 0 or ('guarded' in arm and any(
                    order[index] != index for index in expected if index not in protected))
                    or (not row['supported'] and order != expected)
                    or (arm.startswith('wrong') and donor is None and order != expected)):
                raise ValueError('A diagnostic exceeded the frozen slate protection')
            record[arm] = order.index(rank - 1) + 1 if rank else 0
        rows.append(record)
    pairs = [row for row in rows if row['paired']]
    result = dict(status='scored', cases=HELD, input_cases=CASES,
                  original_rank_parity=HELD, blind_seal_sha256=pin, competition_submission=False,
                  labels_exported=False, individual_rows_exported=False, stock=comparison(rows, 'stock', 'stock'),
                  all={arm: comparison(rows, arm, 'stock') for arm in ('real', 'guarded')},
                  held_supported=sum(row['supported'] for row in rows), independently_matched=len(pairs),
                  held_declared_donors=sum(plan[mid]['donor'] is not None for mid in held),
                  real_vs_wrong=comparison(pairs, 'real', 'wrong'),
                  guarded_vs_wrong=comparison(pairs, 'guarded', 'wrong_guarded'))
    emit(out / SCORE, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def verified_pins():
    refs = HERE.parents[2] / 'data/references'
    native = json.loads((refs / '075-casmi2022-v4-native-ce-2026-11-29.json').read_bytes())
    audit = json.loads((refs / '075-casmi2022-holdout-exposure-2026-11-29.json').read_bytes())
    public = json.loads((refs / '075-annsolo-mol2vec-public-assets-2026-11-30.json').read_bytes())
    vector = json.loads((refs / '075-annsolo-mol2vec-numeric-v3-2026-11-30.json').read_bytes())
    if ((native['status'], audit['status'], public['status'], vector['status']) !=
        ('VERIFIED', 'VERIFIED', 'VERIFIED_ASSETS', 'VERIFIED_ASSETS')
            or native['result']['cases'] != HELD or audit['result']['case_counts_by_first_exclusion']['eligible'] != HELD
            or any(not ref.startswith(f'{OWNER}/') for ref in (native['ref'], audit['ref'], blind.BLIND_REF,
                                                               blind.LABEL_REF, native['score_package']['ref']))):
        raise ValueError('Missing verified CASMI terminal, independent truth or publisher asset evidence')
    prediction = native['prediction']
    return dict(native_ref=native['ref'], native_seal=native['prediction_seal_sha256'],
                measured_query_sha256=prediction['query_sha256'], join_sha256=prediction['hashes'][measured.JOIN],
                stock_sha256=prediction['hashes'][STOCK], lists_sha256=prediction['hashes'][blind.PREDICTIONS],
                exposure_ref=audit['ref'], exposure_seal=audit['result_sha256'], held_sha256=audit['eligible_ids_sha256'],
                stock_grade_ref=native['score_package']['ref'], stock_ranks_sha256=native['result']['paired_sha256'],
                expected_checkpoint=public['result']['checkpoint']['sha256'],
                expected_tokens=vector['result']['tokens_sha256'], expected_vectors=vector['result']['vectors_sha256'])


def build(stage, out, asset_pin=None, numeric_pin=None, blind_pin=None):
    pins = verified_pins()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in (
        'PLAN_REF', 'PLAN_SEAL', 'PLAN', 'SCORE', 'STOCK', 'HELD', 'ARMS', 'POLICY', 'AUTHOR_REF', 'NUMERIC_REF')}
    constants.update({name: getattr(blind, name) for name in (
        'BLIND_REF', 'BLIND_PIN', 'BLIND_FILE', 'QUERY_PIN', 'CASES', 'ROSTER_PIN', 'PREDICTIONS', 'EXPOSURE_FILE',
        'LABEL_REF', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN')})
    constants.update(PINS=pins, STOCK_SEAL=blind.BLIND_SEAL, JOIN=measured.JOIN, PAIRED=measured.PAIRED)
    mounts = [pins['native_ref']]
    helpers = (functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'original_slates')),
               functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest', 'emit')),
               functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               *map(getsource, (payload_file, identity_digest, formula, ann.guarded_positions, terminal)))
    if stage == 'blind':
        if not all(re.fullmatch('[a-f0-9]{64}', pin or '') for pin in (asset_pin, numeric_pin)) or blind_pin:
            raise ValueError('Blind prediction requires the actual new public and numeric seal hashes')
        mounts.extend((blind.BLIND_REF, AUTHOR_REF, NUMERIC_REF))
        constants.update(AUTHOR_SEAL=author.SEAL, WEIGHTS=author.WEIGHTS, SHAPES=author.SHAPES,
                         SPECTRUM_SHA=author.SPECTRUM_SHA, NUMERIC_SEAL=numeric.SEAL,
                         TOKENS=numeric.TOKENS, VECTORS=numeric.VECTORS)
        body = (*map(getsource, (native_key, outsiders.choose_donor, ann.author_features, ann.spectrum_feature,
                                 ann.molecule_vector, ann.embeddings, ann.shortlist_positions, read_scans, predict)),
                f'predict({asset_pin!r}, {numeric_pin!r})')
        slug, outputs = f'{SLUG}-blind', [PLAN_SEAL, PLAN]
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or '') or asset_pin or numeric_pin:
            raise ValueError('Detached grading requires only the actual blind seal hash')
        mounts.extend((PLAN_REF, pins['exposure_ref'], blind.LABEL_REF, pins['stock_grade_ref']))
        body = (functions(HERE / 'npx_head_protection.py', ('summary',)),
                *map(getsource, (exposure.generic_cores, outsiders.comparison, score)), f'score({blind_pin!r})')
        slug, outputs = f'{SLUG}-score', [SCORE]
    runtime = '\n\n'.join((
        'import ast,configparser,csv,functools,json,math,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
        'from math import isfinite\nfrom pathlib import Path\nfrom types import SimpleNamespace\nimport numpy as np\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()), *helpers, *body)) + '\n'
    compile(runtime, 'run.py', 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                                                           timeout_seconds=1200))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--asset-pin')
    parser.add_argument('--numeric-pin')
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
