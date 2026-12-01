"""Freeze equal-budget same-formula challenger decks before attaching truth."""

import argparse
from base64 import b64encode
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from zlib import compress

import e180121_glacier_diagnostic_peaks as glacier
import e180121_iceberg21_known_ce as calibrated
import exclusive_agreement_external_scope as acquisition
import mb110_exclusive_model_agreement as massbank
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-v80-same-formula-depth-budget'
SEAL, DECK, CENSUS = ('v80_same_formula_depth_' + name + '.json' for name in ('seal', 'deck', 'census'))
POLICY = (
    'Use the original weak-library and no-APEX guard, two distinct measured protonated eV settings '
    'on one supported instrument, and exact equal formula with the incumbent. Original shallows are '
    'same-formula positions 1–5. In the depth arm replace at most two last shallows with the first '
    'canonical same-formula terminal rank 6–25 nominee from C41, then from C34, if distinct. Require '
    'at least one challenger and retain the first position in both arms. No model is executed in the '
    'deck or census; report the logical structure–energy request count and the oracle meaning separately.'
)


def e180_inputs():
    import pyarrow.parquet as pq

    stock, archive, files = frozen_stock()
    early = json.loads(read_bytes_checked(archive / CONFIG['early'], files[CONFIG['early']]))['pubchem']
    c34 = json.loads(read_bytes_checked(archive / 'pc_lists.json', files['pc_lists.json']))
    query = file_for(inputs, CONFIG['bridge'], 'acquisition_bridge_seal.json').with_name('test.parquet')
    data = pq.read_table(BytesIO(read_bytes_checked(query, CONFIG['query']))).to_pylist()
    scans = defaultdict(list)
    for row in sorted(data, key=lambda row: (row['molecule_id'], row['spectrum_id'])):
        if (row['adduct'], row['ionization_mode'], row['instrument_type']) != (ION, 'positive', 'timsTOF'):
            raise ValueError('E180 source acquisition changed')
        if row['collision_energy_ev'] not in ([20.], [40.], [60.]):
            raise ValueError('Expected original measured eV')
        scans[row['molecule_id']].append(row)
    if len(stock) != 121 or len(data) != 299 or scans.keys() != stock.keys():
        raise ValueError('Frozen E180121 case or acquisition roster changed')
    evidence = pq.read_table(BytesIO(read_bytes_checked(archive / 'frozen_candidate_evidence.parquet',
                                                       files['frozen_candidate_evidence.parquet'])),
                             columns=['molecule_id', 'library_max']).to_pandas().groupby('molecule_id').library_max.max()
    apex = json.loads(read_bytes_checked(archive / 'pc_guard_apex_provenance.json', files['pc_guard_apex_provenance.json']))
    if apex['verified_both_sources'] is not True:
        raise ValueError('The frozen E180121 APEX decision provenance changed')
    library = {mid: evidence.get(mid) if apex['observed'].get(mid) is False else None for mid in stock}
    return stock, scans, library, {mid: row['pc'] for mid, row in early.items()}, {mid: row['pc'] for mid, row in c34.items()}


def mb_inputs():
    stock, library = archived()
    raw = decompress(b64decode(MB_ORDERS))
    if sha256(raw).hexdigest() != MB_ORDERS_PIN:
        raise ValueError('The verified MB110 candidate orders changed')
    c41, c34 = json.loads(raw)
    if not stock.keys() == c41.keys() == c34.keys():
        raise ValueError('Frozen MB110 upstream or terminal rosters differ')
    return stock, measured(), library, c41, c34


def select_depth(stock, scans, library, c41, c34, identify):
    plans, counts = {}, Counter()
    for mid, slate in stock.items():
        strength = library.get(mid)
        if strength is None or not isfinite(strength) or strength >= .825:
            counts['protected'] += 1
            continue
        energies = sorted({row['collision_energy_ev'][0] for row in scans.get(mid, ())})
        if len(energies) < 2:
            counts['insufficient_ev'] += 1
            continue
        keys = [identify(literal) for literal in slate]
        if not keys or None in keys or len(set(keys)) != len(keys):
            raise ValueError('Unexpected/duplicate original terminal metric keys')
        composition = formula(slate[0])
        same = [i for i, s in enumerate(slate) if composition and formula(s) == composition]
        shallow = [i for i in same if i < 5]
        deep = {keys[i]: i for i in same if i >= 5}
        if len(shallow) < 2:
            counts['no_shallow_challenger_budget'] += 1
            continue
        nominations = []
        for order in (c41.get(mid, ()), c34.get(mid, ())):
            slot = next((deep[key] for literal in order if (key := identify(literal)) in deep
                         and deep[key] not in nominations), None)
            if slot is not None and len(nominations) < len(shallow) - 1:
                nominations.append(slot)
        extended = sorted(shallow[:len(shallow)-len(nominations)] + nominations)
        if not 2 <= len(shallow) == len(extended) <= 5 or extended[0] != 0:
            raise ValueError('Depth allocation escaped the equal forward-model budget')
        counts['eligible'] += 1
        counts['deep_geometry'] += bool(deep)
        counts['nominated_deep'] += bool(nominations)
        counts['replaced_slots'] += len(nominations)
        counts['per_arm_conditions'] += len(shallow) * len(energies)
        plans[mid] = dict(shallow=shallow, extended=extended, deep=sorted(deep.values()), ev=energies)
    return plans, dict(counts)


def freeze():
    identify = identity_function()
    panels, counts = {}, {}
    for name, load in (('e180121', e180_inputs), ('mb110', mb_inputs)):
        panels[name], counts[name] = select_depth(*load(), identify)
    seal = dict(status='sealed', policy=DEPTH_POLICY, panels=counts, deck_sha256=emit(out / DECK, panels),
                labels_mounted=False, competition_submission=False, actual_model_requests=0)
    emit(out / DEPTH_SEAL, seal)
    print(json.dumps(seal, allow_nan=False), flush=True)


def scope_summary(rows):
    answers = Counter()
    oracle, deck = 0., 0.
    for rank, choice in rows:
        answers['cases'] += 1
        answers['truth_first'] += rank == 1
        answers['truth_top5'] += 0 < rank <= 5
        answers['truth_6_to_25'] += rank > 5
        if choice is None:
            continue
        slot = rank - 1
        answers['eligible'] += 1
        answers['eligible_truth_head'] += rank == 1
        answers['eligible_truth_inside_shallow'] += slot in choice['shallow']
        answers['eligible_truth_inside_extended'] += slot in choice['extended']
        deep = slot in choice['deep']
        selected = deep and slot in choice['extended']
        answers['eligible_same_formula_truth_6_to_25'] += deep
        answers['selected_deep_truth'] += selected
        answers['removed_shallow_truth'] += slot in choice['shallow'] and slot not in choice['extended']
        if deep:
            oracle += .5 - 1. / rank
        if selected:
            deck += .5 - 1. / rank
    return dict(**answers, same_formula_deep_second_rank_oracle_gain=oracle / len(rows) if rows else 0.,
                selected_deep_second_rank_oracle_gain=deck / len(rows) if rows else 0.)


def read_deck(ref, pin):
    path = file_for(inputs, ref, DEPTH_SEAL)
    seal = json.loads(read_bytes_checked(path, pin))
    if (seal['status'], seal['policy'], seal['labels_mounted'], seal['actual_model_requests']) != (
            'sealed', DEPTH_POLICY, False, 0):
        raise ValueError('Only the exact frozen label-free deck may be assessed')
    return json.loads(read_bytes_checked(path.with_name(DECK), seal['deck_sha256'])), seal


def read_truth(identify):
    e180_truth, bindings, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                            TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if truth_pin != EXPECTED_TRUTH or bindings['exact_compact_scan_bindings'] != 299:
        raise ValueError('Frozen E180121 detached truth proof changed')
    mb_truth = {row['molecule_id']: dict(identity=identify(row['truth_smiles']), scaffold=row['scaffold'])
                for row in label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent, read_bytes=read_bytes_checked)}
    return e180_truth, mb_truth, truth_pin


def grade_census(ref, pin):
    frozen, _ = read_deck(ref, pin)
    identify = identity_function()
    e180_truth, mb_truth, truth_pin = read_truth(identify)
    results = {}
    for panel, load, truth, baseline in (('e180121', e180_inputs, e180_truth, None),
                                        ('mb110', mb_inputs, mb_truth, MB_RANK)):
        source = load()
        stock = source[0]
        if stock.keys() != truth.keys():
            raise ValueError('Detached truth and original candidate rosters differ')
        results[panel] = {}
        expected, _ = select_depth(*source, identify)
        if expected != frozen[panel]:
            raise ValueError('Detached deck rule did not reproduce')
        rows = {}
        for mid, slate in stock.items():
            rank = next((i for i, literal in enumerate(slate, 1) if identify(literal) == truth[mid]['identity']), 0)
            if baseline is not None and rank != baseline[mid]:
                raise ValueError('MB110 exact original score did not reproduce')
            rows[mid] = rank, expected.get(mid)
        results[panel] = scope_summary(list(rows.values()))
    report = dict(status='scored', scope='terminal same-formula label-side capacity census', panels=results,
                  blind_ref=ref, blind_sha256=pin, e180_truth_sha256=truth_pin,
                  individual_rows_exported=False, competition_submission=False)
    emit(out / CENSUS, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def prepare_mb(relay_dir):
    archive = json.loads((REFS / '075-mb110-v80-c43-restore-blind-2026-11-30.json').read_bytes())['result']['config']['archive']
    pins = {name: archive['files'][name] for name in ('apex_extlib_audit.json', 'final_top5_c41_provenance.json',
                                                    'e004_candidate_inputs.json', 'pc_lists.json')}
    pins.update({'koushik_stock.csv': massbank.stock.BASE_STOCK_PIN, 'mb110_koushik_seal.json': archive['seal']})
    payload = {name: (relay_dir / name).read_bytes() for name in pins}
    if any(sha256(raw).hexdigest() != pins[name] for name, raw in payload.items()):
        raise ValueError('Require exact anonymous original MassBank candidates')
    sides = [json.loads(payload.pop('e004_candidate_inputs.json'))['pubchem'],
             json.loads(payload.pop('pc_lists.json'))]
    orders = json.dumps([{mid: row['pc'] for mid, row in group.items()} for group in sides],
                        separators=(',', ':')).encode()
    return dict(ARCHIVE=massbank.ARCHIVE, ARCHIVE_FILES=pins, QUERY=acquisition.frozen()['mb110'],
                RELAY={name: b64encode(compress(raw)).decode() for name, raw in payload.items()},
                MB_ORDERS_PIN=sha256(orders).hexdigest(), MB_ORDERS=b64encode(compress(orders)).decode())


def runtime_setup(relay_dir):
    config = glacier.held.frozen_config()
    bridge, _ = calibrated.qualified_bridge()
    if bridge['aggregate_sha256'] != config['bridge_pin']:
        raise ValueError('Cross-owner bridge does not match source bytes')
    config['bridge'] = bridge['ref']
    names = dict(CONFIG=config, STOCK_PIN=glacier.STOCK_PIN, NATIVE_FILES=glacier.held.NATIVE_FILES,
                 DEPTH_SEAL=SEAL, DECK=DECK, CENSUS=CENSUS, DEPTH_POLICY=POLICY, ION=calibrated.ION,
                 **prepare_mb(relay_dir))
    code = ['import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n'
            'from math import isclose,isfinite\nfrom io import BytesIO,StringIO\n'
            'from base64 import b64decode\nfrom zlib import decompress\n'
            'inputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
            'read_bytes_checked=checked',
            functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('digest', 'emit')),
            *map(getsource, (glacier.held.archive_manifest, glacier.held.split.e180_head.formula, glacier.frozen_stock,
                             acquisition.exact_ev, massbank.archived, massbank.measured, e180_inputs, mb_inputs, select_depth))]
    mounts = [config['archive'], config['bridge'], names['QUERY']['ref']]
    return names, code, mounts


def scoring_setup(common, names, code, mounts, datasets):
    truth = glacier.public_grade.verified_truth()
    stock = massbank.stock
    names.update(TRUTH=truth, EXPECTED_TRUTH=glacier.public_grade.TRUTH_SHA, LABEL_REF=stock.LABEL_REF,
                 LABEL_PIN=stock.LABEL_PIN, QUERIES_PIN=stock.QUERIES_PIN, SOURCES=stock.SOURCES, MB_CASES=stock.CASES,
                 MB_RANK={mid: rank for mid, (rank, _, _) in stock.frozen_control().items()})
    # The E180121 truth package owns its CASES constant. Scope the MB110 loader's expected size separately.
    mb_labels = getsource(stock.label_data).replace('CASES', 'MB_CASES')
    code.extend((*glacier.proof.proof_runtime(common, 'public'), mb_labels, getsource(read_truth), getsource(scope_summary)))
    mounts.append(stock.LABEL_REF)
    datasets.append(truth['compact_ref'])


def build(role, out, relay_dir, blind_pin, version):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    names, code, mounts = runtime_setup(relay_dir)
    datasets = [common['WHEEL'] + '/1']
    if role == 'deck':
        code.extend((common['METRIC_BOOTSTRAP'], functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                     getsource(freeze)))
        slug, outputs, entry = SLUG, [SEAL, DECK], 'freeze()'
    else:
        if not blind_pin or len(blind_pin) != 64:
            raise ValueError('The verified completed anonymous deck must precede the census')
        scoring_setup(common, names, code, mounts, datasets)
        code.extend((getsource(read_deck), getsource(grade_census)))
        ref = f'{OWNER}/{SLUG}/1'
        mounts.append(ref)
        slug, outputs, entry = SLUG + '-census', [CENSUS], f'grade_census({ref!r}, {blind_pin!r})'
    code.extend(('\n'.join(f'{name}={value!r}' for name, value in names.items()), entry, ''))
    runtime = '\n\n'.join(code).encode()
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    return write_package(out, metadata, runtime, dict(outputs=outputs, labels_mounted=role != 'deck', device='CPU'),
                         version=version)


if __name__ == '__main__':
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument('role', choices=('deck', 'census'))
    command.add_argument('--out', required=True, type=Path)
    command.add_argument('--relay-dir', required=True, type=Path)
    command.add_argument('--blind-pin')
    command.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(command.parse_args())), allow_nan=False))
