"""Replay both frozen retrieval models on masked authored Main C41 slates."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-native-objective-main'
REF = f'{OWNER}/{SLUG}/1'
MAIN_REF = 'jiyujia/enveda-075-native-head-main-c41/1'
FIT_REF = 'jiyujia/enveda-075-native-retrieval-objective-fit/1'
CARRIER_REF = 'jiyujia/enveda-075-native-contrast-colab-weights/1'
TRAIN_REF = 'jiyujia/enveda-075-native-candidate-objective-train/2'
MAIN_SEAL = 'native_head_main_c41_seal.json'
MAIN_ROWS = 'native_head_main_c41_rows.json'
BLIND_SEAL = 'native_head_training_blind_seal.json'
SEAL = 'native_objective_main_seal.json'
PREDICTIONS = 'native_objective_main_predictions.json'
RESULT = 'native_objective_main_result.json'
ROWS = 'native_objective_main_rows.csv'
CASES, SCANS, BUDGET = 512, 988, 25
VIEWS = ('real', 'wrong', 'zero')
ARMS = ('protected', 'raw')
MATCH_PPM, STRONG, HEAD_MARGIN = 10., .825, .01
PROFILES = {
    ('internal', 'enveda-180', 'timsTOF'): 128,
    ('external', 'gnps', 'Orbitrap'): 64,
    ('external', 'pluskal_ms2', 'Orbitrap'): 64,
}
LABEL_FILES = ('native_head_training_labels.json', 'native_head_fit_labels.json',
               'native_head_validation_labels.json')
POLICY = (
    'Use the exact masked Main C41 candidate literals without truth injection. Mean cosine by measured scan '
    'after the exact v2 training bin transform and tautomer-canonical Morgan R2/1024. Primary reorders only '
    'scoreable positions 2–5 sharing the incumbent formula and preserves first. Raw independently reorders '
    'scoreable slots. The diagnostic consensus may swap rank 1 with the same candidate supported by both '
    'models by at least 0.01 cosine, only with finite library similarity below 0.825 and unique identities. '
    'Wrong donors match instrument, adduct, exact recorded collision-energy profile and scan count, and '
    'all precursors within 10 ppm. Select the closest by maximum delta, then mean delta, then opaque id. '
    'Identical paired peak arrays are excluded and donor peaks use recipient precursors. Zero has no peaks. '
    'Main export omits APEX, PubChem fusion and subsequent v4 stages.'
)


def pinned_json(path, pin):
    return json.loads(checked(path, pin).read_bytes())


def read_main(inputs, pins):
    blind = pins['blind']
    path = mounted(inputs, MAIN_SEAL, MAIN_REF.split('/')[1])
    seal = pinned_json(path, pins['main_sha256'])
    expected = dict(ref=blind['ref'], seal_sha256=blind['seal_sha256'],
                    roster_sha256=blind['seal']['roster_sha256'], scans_sha256=blind['seal']['scans_sha256'],
                    query_sha256=blind['seal']['outputs']['test.parquet']['sha256'])
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (CASES, SCANS)
            or seal['labels_exported'] is not False or seal['label_mounts'] != []
            or seal['competition_submission'] is not False or seal['blind'] != expected):
        raise ValueError('Main candidates are not bound to the exact blind measured roster')
    row_pin = seal['artifacts'][MAIN_ROWS]
    data = pinned_json(path.with_name(MAIN_ROWS), row_pin)
    if len(data) != CASES or ids_hash(sorted(data)) != seal['blind']['roster_sha256']:
        raise ValueError('Main candidate rows do not cover the exact anonymous roster')
    return data, row_pin


def energy_key(row):
    value, unit = row['collision_energy_orig'], row['collision_energy_orig_units']
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(number) or not isinstance(unit, str) or not unit.strip() or unit.lower() in ('unknown', 'none'):
        return None
    return [unit, number]


def read_spectra(inputs, pin):
    import pyarrow.parquet as pq

    path = mounted(inputs, BLIND_SEAL, pin['ref'].split('/')[1])
    seal = pinned_json(path, pin['seal_sha256'])
    if (seal != pin['seal'] or seal['status'] != 'sealed' or seal['mode'] != 'blind'
            or (seal['cases'], seal['scans']) != (CASES, SCANS) or seal['labels_exported'] is not False
            or seal['new_model_requests'] != 0 or seal['competition_submission'] is not False):
        raise ValueError('The anonymous measured asset seal differs')
    test = checked(path.with_name('test.parquet'), seal['outputs']['test.parquet']['sha256'])
    if test.stat().st_size != seal['outputs']['test.parquet']['bytes']:
        raise ValueError('Anonymous measured parquet size differs')
    fields = ['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz',
              'collision_energy_orig', 'collision_energy_orig_units', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = pq.read_table(test, columns=fields).to_pylist()
    scans, metadata = defaultdict(list), defaultdict(list)
    for row in rows:
        if (row['adduct'] != '[M+H]+' or row['ionization_mode'] != 'positive'
                or row['instrument_type'] not in ('timsTOF', 'Orbitrap')
                or not isfinite(row['precursor_mz']) or row['precursor_mz'] <= 0):
            raise ValueError('Unexpected anonymous acquisition metadata')
        mid, sid = row['molecule_id'], row['spectrum_id']
        peaks = [row['ms2_mzs'], row['ms2_normalized_intensities']]
        meta = dict(id=sid, instrument=row['instrument_type'], adduct=row['adduct'], mass=row['precursor_mz'],
                    energy=energy_key(row), peaks_sha256=sha256(json.dumps(peaks).encode()).hexdigest())
        scans[mid].append((meta, row))
    if (len(rows) != SCANS or len(scans) != CASES or len({r['spectrum_id'] for r in rows}) != SCANS
            or ids_hash(sorted(scans)) != seal['roster_sha256']
            or ids_hash(f"{r['molecule_id']}/{r['spectrum_id']}" for r in rows) != seal['scans_sha256']):
        raise ValueError('Wrong anonymous query or scan population')
    for mid, pair in scans.items():
        pair.sort(key=lambda x: (x[0]['energy'] is None, x[0]['energy'] or [], x[0]['mass'], x[0]['id']))
        metadata[mid], scans[mid] = zip(*pair, strict=True)
        metadata[mid] = list(metadata[mid])
    return dict(scans), dict(metadata)


def matching_donors(metadata):
    groups = defaultdict(list)
    for mid, profile in metadata.items():
        if all(r['energy'] is not None for r in profile):
            signature = tuple((r['instrument'], r['adduct'], *r['energy']) for r in profile)
            groups[signature].append(mid)
    donors = {}
    for population in groups.values():
        for mid in population:
            options = []
            for other in population:
                if other == mid:
                    continue
                paired = list(zip(metadata[mid], metadata[other], strict=True))
                if any(recipient['peaks_sha256'] == donor['peaks_sha256'] for recipient, donor in paired):
                    continue
                deltas = [1e6 * abs(recipient['mass'] - donor['mass']) / recipient['mass']
                          for recipient, donor in paired]
                if max(deltas) <= MATCH_PPM:
                    options.append((max(deltas), sum(deltas) / len(deltas), other))
            if options:
                worst, mean, other = min(options)
                donors[mid] = dict(id=other, max_gap_ppm=worst, mean_gap_ppm=mean)
    return donors


def load_models(inputs, pins):
    import torch

    path = mounted(inputs, FIT_SEAL, pins['fit_ref'].split('/')[1])
    seal = pinned_json(path, pins['fit_sha256'])
    if (seal['status'] != 'sealed' or seal['scope'] != 'fit_only' or seal['data_ref'] != TRAIN_REF
            or seal['data_seal_sha256'] != pins['train_sha256'] or seal['objectives'] != list(OBJECTIVES)
            or seal['seed'] != SEED or seal['epochs'] != EPOCHS or seal['competition_submission'] is not False
            or set(seal['outputs']) != {f'{objective}.pt' for objective in OBJECTIVES}):
        raise ValueError('The two fit-only model artifacts do not match the protected-roster training seal')
    for objective in OBJECTIVES:
        name = f'{objective}.pt'
        record = seal['outputs'][name]
        model_path = checked(path.with_name(name), record['sha256'])
        if model_path.stat().st_size != record['bytes']:
            raise ValueError('Model weight byte count differs')
        model = network()
        model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True), strict=True)
        yield objective, model.eval(), record['sha256']


def prepare_slates(rows):
    import numpy as np
    from rdkit import DataStructs, RDLogger
    import torch
    from torch.nn.functional import normalize

    RDLogger.DisableLog('rdApp.*')
    describe, bank, result = nature(), {}, {}
    for mid, row in rows.items():
        stock, candidates = row['main'], row['candidates']
        if (not isinstance(stock, list) or len(stock) > BUDGET or len(set(stock)) != len(stock)
                or [r['smiles'] for r in candidates] != stock):
            raise ValueError(f'Unexpected Main stock candidate order at {mid}')
        for literal, candidate in zip(stock, candidates, strict=True):
            if literal not in bank:
                entry = describe(literal)
                if entry is None:
                    bank[literal] = None
                    continue
                binary = DataStructs.BitVectToBinaryText(entry[-1])
                bits = np.unpackbits(np.frombuffer(binary, dtype=np.uint8), bitorder='little')
                if len(bits) != FINGERPRINT:
                    raise ValueError('Candidate fingerprint no longer has the training width')
                key = normalize(torch.from_numpy(bits).float(), dim=0)
                bank[literal] = entry[3], key
            if bank[literal] is not None and bank[literal][0] != candidate['formula']:
                raise ValueError(f'Archived Main formula differs from approved fingerprint chemistry at {mid}')
        slots = [i for i, literal in enumerate(stock) if bank[literal] is not None]
        result[mid] = dict(stock=stock, library_similarity=row['library_similarity'],
                           keys=torch.stack([bank[stock[i]][1] for i in slots]) if slots else None,
                           scoreable=slots)
    return result


def verified_orders(case, identify, describe):
    stock, scores, donor = case['stock'], case['scores'], case['donor']
    if (not isinstance(stock, list) or len(stock) > BUDGET or len(set(stock)) != len(stock)
            or set(scores) != set(OBJECTIVES)):
        raise ValueError('Malformed Main stock or missing objective')
    forms = [entry[3] if (entry := describe(literal)) else None for literal in stock]
    support = [i for i, formula in enumerate(forms) if formula is not None]
    head_formula = forms[0] if forms else None
    same = [i for i in support if 0 < i < 5 and forms[i] == head_formula]
    if case['scoreable'] != support:
        raise ValueError('The frozen scoring support differs from approved fingerprints')
    orders = {'stock': list(range(len(stock)))}
    for objective in OBJECTIVES:
        if set(scores[objective]) != set(VIEWS):
            raise ValueError('Missing real, wrong or zero control')
        for view in VIEWS:
            values = scores[objective][view]
            paired = view != 'wrong' or donor is not None
            if paired and (not isinstance(values, list) or len(values) != len(stock)
                           or [i for i, value in enumerate(values) if value is not None] != support
                           or any(not isfinite(values[i]) or not -1.00001 <= values[i] <= 1.00001 for i in support)):
                raise ValueError('Malformed measured cosine scores')
            if not paired and values is not None:
                raise ValueError('An unpaired profile has wrong-spectrum cosine scores')
            for arm, slots in (('protected', same), ('raw', support)):
                order = orders['stock'].copy()
                if paired:
                    for dest, origin in zip(slots, sorted(slots, key=lambda i: (-values[i], i)), strict=True):
                        order[dest] = origin
                orders[f'{objective}_{view}_{arm}'] = order
    similarity = case['library_similarity']
    protected_head = similarity is None or not isfinite(similarity) or similarity >= STRONG
    keys = list(map(identify, stock)) if same and not protected_head else []
    counts = Counter(keys)
    for view in VIEWS:
        order = orders['stock'].copy()
        if keys and counts[keys[0]] == 1 and keys[0] is not None and (view != 'wrong' or donor is not None):
            choices = [i for i in same if keys[i] is not None and counts[keys[i]] == 1]
            best = [max(choices, key=lambda i: (scores[obj][view][i], -i), default=None) for obj in OBJECTIVES]
            if best[0] is not None and len(set(best)) == 1:
                slot = best[0]
                if all(scores[obj][view][slot] - scores[obj][view][0] >= HEAD_MARGIN for obj in OBJECTIVES):
                    order[0], order[slot] = order[slot], order[0]
        orders[f'consensus_{view}'] = order
    return orders, same, protected_head


def predict(inputs, out, pins):
    import torch
    from rdkit import RDLogger
    from torch.nn.functional import normalize

    if any(any(inputs.rglob(name)) for name in (*LABEL_FILES, ROLE_SEAL)):
        raise ValueError('The Main transfer predictor cannot mount answer-bearing labels')
    torch.set_num_threads(4)
    native, native_rows_sha256 = read_main(inputs, pins)
    scans, metadata = read_spectra(inputs, pins['blind'])
    if native.keys() != scans.keys():
        raise ValueError('Anonymous Main candidates and measured spectra differ')
    donors = matching_donors(metadata)
    ids, weights, wire = token_batches(scans, donors)
    slates = prepare_slates(native)
    predictions = {mid: dict(stock=case['stock'], library_similarity=case['library_similarity'],
                             scoreable=case['scoreable'], scans=metadata[mid], donor=donors.get(mid), scores={})
                   for mid, case in slates.items()}
    members = {}
    with torch.inference_mode():
        for objective, model, pin in load_models(inputs, pins):
            members[objective] = pin
            encoded = torch.cat([normalize(model(a, b).sigmoid(), dim=1)
                                 for a, b in zip(ids.split(BATCH), weights.split(BATCH), strict=True)])
            if (not torch.isfinite(encoded).all()
                    or torch.equal(encoded[1:], encoded[0:1].expand_as(encoded[1:]))):
                raise ValueError('An objective returned invalid or spectrum-invariant features')
            for mid, case in slates.items():
                pred = predictions[mid]['scores'][objective] = {}
                for view, indices in wire[mid].items():
                    pred[view] = None
                    if indices:
                        values = [None] * len(case['stock'])
                        if case['scoreable']:
                            cosines = (encoded[indices] @ case['keys'].T).mean(0).tolist()
                            for i, value in zip(case['scoreable'], cosines, strict=True):
                                values[i] = value
                        pred[view] = values
    RDLogger.DisableLog('rdApp.*')
    identify, describe = identity_function(), nature()
    for row in predictions.values():
        row['orders'], row['same_formula_slots'], row['head_guarded'] = verified_orders(row, identify, describe)
    out.mkdir(parents=True, exist_ok=True)
    pred_pin = write_json(out / PREDICTIONS, predictions)
    write_json(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, budget=BUDGET,
                               inputs=pins, main_rows_sha256=native_rows_sha256, prediction_sha256=pred_pin,
                               model_sha256=members, objectives=list(OBJECTIVES), policy=POLICY, no_labels=True,
                               competition_submission=False, device='cpu', torch=torch.__version__,
                               paired_donors=len(donors), guard=sum(r['head_guarded'] for r in predictions.values()),
                               protected_eligible=sum(len(r['same_formula_slots']) >= 2 for r in predictions.values())))


def group_report(rows):
    paired = [r for r in rows if r['donor']]
    all_metrics, paired_metrics, contrasts = {}, {}, {}
    for objective in OBJECTIVES:
        for arm in ARMS:
            real = f'{objective}_real_{arm}'
            zero = f'{objective}_zero_{arm}'
            wrong = f'{objective}_wrong_{arm}'
            for name in (real, zero):
                all_metrics[name] = summary(rows, name, 'stock')
            contrasts[f'{real}_vs_zero'] = summary(rows, real, zero)
            if paired:
                paired_metrics[wrong] = summary(paired, wrong, 'stock')
                contrasts[f'{real}_vs_wrong'] = summary(paired, real, wrong)
    for view in ('real', 'zero'):
        all_metrics[f'consensus_{view}'] = summary(rows, f'consensus_{view}', 'stock')
    if paired:
        paired_metrics['consensus_wrong'] = summary(paired, 'consensus_wrong', 'stock')
        contrasts['consensus_real_vs_wrong'] = summary(paired, 'consensus_real', 'consensus_wrong')
    first, second = OBJECTIVES
    for arm in ARMS:
        contrasts[f'candidate_vs_bce_{arm}'] = summary(rows, f'{second}_real_{arm}', f'{first}_real_{arm}')
    return dict(cases=len(rows), paired=len(paired), stock=summary(rows, 'stock', 'stock'),
                coverage=dict(eligible=sum(r['protected_eligible'] for r in rows),
                              scoreable=sum(r['scoreable_slots'] > 0 for r in rows),
                              true_present=sum(r['truth_present'] for r in rows)),
                metrics=all_metrics, paired_metrics=paired_metrics, contrasts=contrasts)


def grade(inputs, out, pins, prediction_pin, partition):
    import csv
    from rdkit import RDLogger

    if any(any(inputs.rglob(name)) for name in (*LABEL_FILES[:2], MAIN_ROWS, FIT_SEAL, BLIND_SEAL)):
        raise ValueError('Independent Main grading can mount only frozen predictions and validation labels')
    path = mounted(inputs, SEAL, SLUG)
    seal = pinned_json(path, prediction_pin)
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans'], seal['budget']) != (CASES, SCANS, BUDGET)
            or seal['inputs'] != pins or seal['no_labels'] is not True or seal['device'] != 'cpu'
            or seal['competition_submission'] is not False or seal['policy'] != POLICY
            or seal['objectives'] != list(OBJECTIVES) or set(seal['model_sha256']) != set(OBJECTIVES)):
        raise ValueError('Main transfer prediction seal differs from the exact custody')
    data = pinned_json(path.with_name(PREDICTIONS), seal['prediction_sha256'])
    meta = {mid: case['scans'] for mid, case in data.items()}
    all_scans = [r['id'] for m in meta.values() for r in m]
    scan_ids = (f'{mid}/{r["id"]}' for mid, m in sorted(meta.items()) for r in sorted(m, key=lambda r: r['id']))
    if (len(data) != CASES or len(all_scans) != SCANS or len(set(all_scans)) != SCANS
            or ids_hash(sorted(data)) != pins['blind']['seal']['roster_sha256']
            or ids_hash(scan_ids) != pins['blind']['seal']['scans_sha256']):
        raise ValueError('Frozen predictions do not exhaust the exact Main measured query roster')
    donors = matching_donors(meta)
    if len(donors) != seal['paired_donors'] or any(case['donor'] != donors.get(mid) for mid, case in data.items()):
        raise ValueError('Frozen wrong-spectrum assignments do not replay')
    RDLogger.DisableLog('rdApp.*')
    identify, describe = identity_function(), nature()
    labels = role_labels(inputs, partition, 'validation', identify)
    if Counter((row['split'], row['source'], row['instrument']) for row in labels.values()) != PROFILES:
        raise ValueError('Validation source-by-instrument populations differ')
    rows, groups = [], defaultdict(list)
    for mid, label in labels.items():
        case = data[mid]
        orders, same, guarded = verified_orders(case, identify, describe)
        if (orders != case['orders'] or same != case['same_formula_slots'] or guarded != case['head_guarded']
                or {r['instrument'] for r in case['scans']} != {label['instrument']}):
            raise ValueError(f'Frozen rankings or instrument do not replay at {mid}')
        truth = identify(label['truth_smiles'])
        keys = list(map(identify, case['stock']))
        donor = donors.get(mid)
        ranks = {name: next((rank for rank, origin in enumerate(order, 1) if keys[origin] == truth), 0)
                 for name, order in orders.items()}
        row = dict(molecule_id=mid, split=label['split'], source=label['source'], instrument=label['instrument'],
                   scaffold=label['scaffold_component'], scans=len(case['scans']), donor=donor['id'] if donor else None,
                   head_guarded=guarded, scoreable_slots=len(case['scoreable']), protected_eligible=len(same) >= 2,
                   truth_present=truth in keys, **ranks)
        rows.append(row)
        groups[(label['split'], label['source'], label['instrument'])].append(row)
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=len(rows), prediction_ref=REF,
                                 prediction_seal_sha256=prediction_pin, label_ref=partition['ref'],
                                 label_seal_sha256=partition['seal_sha256'], inputs=pins, policy=POLICY,
                                 competition_submission=False, rows_sha256=digest(table),
                                 groups={'/'.join(key): group_report(value) for key, value in sorted(groups.items())}))


def build(role, main_seal, fit_ref, fit_seal, out, prediction_seal=None):
    import cr1_official_train_inventory as inventory
    import native_candidate_objective_fit as fit

    def valid_pin(value):
        return bool(re.fullmatch('[a-f0-9]{64}', value or ''))

    grading = role == 'score'
    if (fit_ref not in (FIT_REF, CARRIER_REF) or not all(map(valid_pin, (main_seal, fit_seal)))
            or grading != valid_pin(prediction_seal)):
        raise ValueError('Supply exact Main and fit archive seals, and a prediction seal only for scoring')
    roster = json.loads((REFERENCES / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    split = json.loads((REFERENCES / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    objective = json.loads((REFERENCES / '075-native-candidate-objective-2026-11-29.json').read_bytes())
    blind, labels = (roster['verified'][key] for key in ('blind', 'labels'))
    partition = split['partitions']['validation']
    train = objective['input_seals']['train']
    fit_source = sha256(Path(fit.__file__).read_bytes()).hexdigest()
    protected = train['seal']['protected_head']
    roster_pin = blind['seal']['roster_sha256']
    if (roster['status'] != 'VERIFIED' or split['status'] != 'VERIFIED' or train['ref'] != TRAIN_REF
            or train['seal']['role'] != 'train' or train['seal']['status'] != 'sealed'
            or train['seal']['channel'] != ['enveda-180', 'timsTOF', '[M+H]+']
            or train['seal']['isolation']['protected_head_components'] != CASES
            or protected != dict(ref=labels['ref'], seal_sha256=labels['seal_sha256'], roster_sha256=roster_pin)
            or partition['seal']['source_roster_sha256'] != roster_pin
            or fit_source != objective['objective_source_sha256']):
        raise ValueError('The training set does not establish the exact 512-identity/scaffold exclusion')
    pins = dict(main_ref=MAIN_REF, main_sha256=main_seal, blind=blind, fit_ref=fit_ref,
                fit_sha256=fit_seal, train_ref=TRAIN_REF, train_sha256=train['seal_sha256'],
                fit_source_sha256=fit_source, protected_head=protected)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('SLUG', 'REF', 'MAIN_REF', 'TRAIN_REF', 'MAIN_SEAL', 'MAIN_ROWS', 'BLIND_SEAL', 'SEAL',
                 'PREDICTIONS', 'RESULT', 'ROWS', 'LABEL_FILES', 'CASES', 'SCANS', 'BUDGET', 'VIEWS', 'ARMS',
                 'MATCH_PPM', 'STRONG', 'HEAD_MARGIN', 'PROFILES', 'POLICY')
    values = {name: globals()[name] for name in constants}
    values.update({name: getattr(fit, name) for name in ('FIT_SEAL', 'OBJECTIVES', 'PEAKS', 'BINS', 'BIN_WIDTH',
                                                       'WIDTH', 'FINGERPRINT', 'BATCH', 'EPOCHS', 'SEED')})
    values.update(PILOT=inventory.PILOT, ROLE_SEAL='native_head_partition_seal.json')
    helpers = ['pinned_json', 'matching_donors', 'verified_orders']
    grade_helpers = functions(HERE / 'npx_head_protection.py', ('summary',))
    model_helpers = '\n\n'.join((
        functions(Path(fit.__file__), ('binned', 'network')),
        functions(HERE / 'native_candidate_objective_e180121.py', ('token_batches',)),
    ))
    mounts = [REF, partition['ref']] if grading else [MAIN_REF, blind['ref']]
    datasets = [common['WHEEL'] + '/1']
    if not grading:
        (datasets if fit_ref == CARRIER_REF else mounts).append(fit_ref)
    slug = SLUG + '-score' if grading else SLUG
    call = (f'grade(inputs, out, {pins!r}, {prediction_seal!r}, {partition!r})' if grading
            else f'predict(inputs, out, {pins!r})')
    helpers += (['group_report', 'grade'] if grading else
                ['read_main', 'energy_key', 'read_spectra', 'load_models', 'prepare_slates', 'predict'])
    runtime = '\n\n'.join((
        'import json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom math import isfinite\n'
        'from pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={value!r}' for name, value in values.items()),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE / 'native_head_listwise.py', ('ids_hash', 'role_labels') if grading else ('ids_hash',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        functions(Path(inventory.__file__), ('nature',)),
        grade_helpers if grading else model_helpers,
        functions(Path(__file__), helpers),
        call,
    )) + '\n'
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=fit.IMAGE)
    raw = json.dumps(meta, indent=2) + '\n'
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), mounts=mounts, dataset_mounts=datasets,
                outputs=[RESULT, ROWS] if grading else [SEAL, PREDICTIONS], train_sha256=train['seal_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('predict', 'score'))
    parser.add_argument('--main-seal', required=True)
    parser.add_argument('--fit-ref', choices=(FIT_REF, CARRIER_REF), required=True)
    parser.add_argument('--fit-seal', required=True)
    parser.add_argument('--prediction-seal')
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
