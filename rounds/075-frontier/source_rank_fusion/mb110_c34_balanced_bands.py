"""Compare equally sized near and deep C34 nominations using archived native MB110 spectra."""

import argparse
import base64
import csv
from hashlib import sha256
from inspect import getsource
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from runpy import run_path
import zlib


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-mb110-c34-balanced-bands'
STEM = 'mb110_c34_balanced_bands'
JOINT = 'jiyujia/enveda-075-npx-vt-c41-joint/1'
DEPTH = 'jiyujia/enveda-075b-massbank-pubchem-depth/2'
ASSETS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
ARCHIVE = 'ccjjllt/enveda-075-0511-mb110-native-top5/1'
MODELS = ('ice', 'gl')
BANDS = {'near': (26, 50), 'deep': (51, 100)}
CAP = 4
SLOTS = (5, 25)
CASES = 110
LIBRARY = .825
SOURCE = Path('/private/tmp/enveda-075-koushik-fr-interfaces')
TRACE = Path('/private/tmp/enveda-v4-shadow-parity-inputs-1129ak/real_stage_predictions.json')
POLICY = (
    'Freeze the original v4 order and physical C41 archive. Use C34 ranks 26–50 and 51–100, '
    'excluding all original candidate identities. The first archived C41 candidate for each exact '
    'formula may anchor that formula, regardless of its position. Round-robin by C41 formula order, '
    'then C34 rank, and use the same at-most-four nominees per band within each query. Score the '
    'shared union of the nominees and their anchors on the identical accepted ICE and GL spectra. '
    'Pick the first candidate in each band with a strictly positive physical margin over its anchor '
    'in both models. Compare the first nominated candidate without the physical gate at the same '
    'slot budget. Reserve at most one slot at rank 5 or 25. No tuning, donor spectrum, label input, or '
    'intervention on protected, strong-library, or proxy-GL queries.'
)


def digest(raw):
    return sha256(raw).hexdigest()


def checked(path, pin):
    raw = path.read_bytes()
    if digest(raw) != pin:
        raise ValueError(f'Changed pinned input: {path.name}')
    return raw


def mounted(inputs, ref, name):
    slug = ref.split('/')[1]
    path, = (p for p in inputs.rglob(name) if slug in p.parts)
    return path


def joint_rows(inputs, pins):
    path = mounted(inputs, JOINT, 'npx_vt_c41_joint_seal.json')
    seal = json.loads(checked(path, pins['joint']))
    mb = seal['source_pins']['mb110']
    if (seal['status'] != 'sealed' or seal['prediction_sha256'] != pins['joint_orders']
            or mb['gpu_ref'] != ARCHIVE or mb['gpu_seal'] != pins['archive']
            or mb['source_trace_sha256'] != pins['trace'] or seal['cases']['mb110'] != CASES):
        raise ValueError('v4 does not bind the original MB110 archive')
    orders = json.loads(checked(path.with_name('npx_vt_c41_joint_predictions.json'), pins['joint_orders']))
    return [orders[key]['mb110'] for key in ('predictions', 'actions')]


def nominations(depth, row, v4, identify, formula):
    anchors = {}
    for text in row['c41']:
        f = formula(text)
        if f and f not in anchors and identify(text) is not None:
            anchors[f] = text
    occupied = {identify(s) for s in [*row['known'], *v4]}
    by_band = {}
    for name, (start, stop) in BANDS.items():
        seen = set(occupied)
        groups = {f: [] for f in anchors}
        for rank in range(start, stop + 1):
            text = depth[rank - 1]
            key = identify(text)
            f = formula(text)
            if key is not None and key not in seen and f in anchors:
                groups[f].append(dict(rank=rank, smiles=text, anchor=anchors[f]))
                seen.add(key)
        by_band[name] = [group[i] for i in range(CAP) for group in groups.values()
                         if i < len(group)][:CAP]
        occupied.update(identify(c['smiles']) for c in by_band[name])
    count = min(map(len, by_band.values()))
    return {band: rows[:count] for band, rows in by_band.items()}


def changes(lanes, values):
    selected = {}
    for band, rows in lanes.items():
        selected[band] = dict(rank_only=None if not rows else rows[0]['smiles'], dual=None, jointly_finite=0)
        for row in rows:
            text, anchor = row['smiles'], row['anchor']
            pair, base = values.get(text), values.get(anchor)
            if pair is None or base is None:
                continue
            selected[band]['jointly_finite'] += 1
            if selected[band]['dual'] is None and all(a > b for a, b in zip(pair, base, strict=True)):
                selected[band]['dual'] = text
    return selected


def reserve(v4, nominee, slot):
    return v4[:slot - 1] + [nominee] + v4[slot - 1:-1] if nominee is not None else v4


def predict_run(inputs, out, pins, transport, ledger_path):
    from functools import partial

    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    spectra_bytes = partial(spectral_array_bytes, allow_empty=True)
    archive = json.loads(transport)
    joint, actions = joint_rows(inputs, pins)
    depth = json.loads(checked(mounted(inputs, DEPTH, 'pc_depth.json'), pins['depth']))
    if archive.keys() != joint.keys() or archive.keys() != actions.keys() or archive.keys() != depth.keys():
        raise ValueError('Original native requests, v4 and C34 depth rosters disagree')
    ledger = {}
    columns = ['molecule_id', 'library_max', 'processed', 'proxy_gl']
    for row in pq.read_table(BytesIO(checked(ledger_path, pins['ledger'])), columns=columns).to_pylist():
        key = row['molecule_id']
        value = (row['library_max'], row['proxy_gl'])
        if row['processed'] is not True or ledger.setdefault(key, value) != value:
            raise ValueError(f'Conflicting native ledger at {key}')
    if ledger.keys() != archive.keys():
        raise ValueError('Native proxy/library ledger has a different roster')
    identify = identity_function()
    cases, query_plan, wire_rows = {}, {}, []
    for mid, row in sorted(archive.items()):
        v4, guard = joint[mid]['joint_unrestricted'], actions[mid]['protected']
        strength, proxy = ledger[mid]
        if (type(guard) is not bool or row['stock'] != joint[mid]['stock'] or len(v4) != 25
                or not isfinite(strength) or abs(strength - row['library']) > 1e-6 or type(proxy) is not bool
                or len(depth[mid]['pc']) != 100 or abs(depth[mid]['target'] - row['target']) > 1e-8
                or set(map(identify, depth[mid]['pc'][:25])) != set(map(identify, row['raw_pc']))
                or len(set(map(identify, v4))) != 25 or None in set(map(identify, v4))):
            raise ValueError(f'Frozen source or candidate parity changed at {mid}')
        reason = ('protected' if guard else 'library' if strength >= LIBRARY else 'proxy_gl' if proxy
                  else 'no_common_spectra' if not json.loads(row['spectra']) else None)
        bands = nominations(depth[mid]['pc'], row, v4, identify, formula) if not reason else {b: [] for b in BANDS}
        cases[mid] = dict(bands=bands, reason=reason or ('no_common_budget' if not bands['near'] else None),
                          protected=guard)
        if not bands['near']:
            continue
        rows = [r for values in bands.values() for r in values]
        anchors = {r['anchor']: None for r in rows}
        cands = [*anchors, *(r['smiles'] for r in rows)]
        if len(set(cands)) != len(cands):
            raise ValueError(f'Non-disjoint nomination arms at {mid}')
        signature = digest(row['spectra'].encode())
        cases[mid]['spectra_sha256'] = signature
        cases[mid]['scan_count'] = len(json.loads(row['spectra']))
        query_plan[mid] = dict(spectra_sha256=signature, anchors=anchors, candidates=rows)
        wire_rows.append(dict(mid=mid, cands=cands, spectra=json.loads(row['spectra'])))
    plan = dict(queries=query_plan, request_bytes=json.dumps(wire_rows).encode())
    scores, model_meta, budget, wire_pin = forward(plan, inputs, out, spectra_bytes)
    for mid, case in cases.items():
        a, b = (scores[model].get(mid, {}) for model in MODELS)
        values = {text: (x, b[text]) for text, x in a.items() if x is not None and b.get(text) is not None}
        case['choices'] = changes(case['bands'], values)
    payload = write_json(out / f'{STEM}_predictions.json', cases)
    seal = dict(status='sealed', cases=CASES, policy=POLICY, payload_sha256=payload, pins=pins, device='cpu',
                request_sha256=wire_pin, model_metadata=model_meta, budget=budget, no_labels=True,
                competition_submission=False, query_count=len(query_plan),
                equal_nominee_spectra_per_band=sum(len(r['bands']['near']) * r.get('scan_count', 0)
                                                  for r in cases.values()),
                reasons=dict(Counter(row['reason'] or 'scored' for row in cases.values())))
    write_json(out / f'{STEM}_seal.json', seal)
    print(json.dumps(seal), flush=True)


def grade(inputs, out, pins, ref, pin, label_raw, label_pin, controls):
    import pyarrow.parquet as pq

    seal_path = mounted(inputs, ref, f'{STEM}_seal.json')
    seal = json.loads(checked(seal_path, pin))
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['policy'] != POLICY
            or seal['pins'] != pins or seal['no_labels'] is not True or digest(label_raw) != label_pin):
        raise ValueError('Frozen prediction or score labels changed')
    predicted = json.loads(checked(seal_path.with_name(f'{STEM}_predictions.json'), seal['payload_sha256']))
    joint, actions = joint_rows(inputs, pins)
    labels = pq.read_table(BytesIO(label_raw), columns=['molecule_id', 'truth_key', 'truth_smiles',
                                                       'source', 'scaffold']).to_pylist()
    if (len(labels) != CASES or controls.keys() != predicted.keys() or predicted.keys() != joint.keys()
            or predicted.keys() != {r['molecule_id'] for r in labels}):
        raise ValueError('Independent score roster changed')
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label['molecule_id']
        case = predicted[mid]
        base = joint[mid]['joint_unrestricted']
        target = identify(label['truth_smiles'])
        if target is None or target[0] != label['truth_key'] or case['protected'] is not actions[mid]['protected']:
            raise ValueError(f'Unexpected label or v4 protection at {mid}')
        rank = lambda seq: next((i for i, s in enumerate(seq, 1) if identify(s) == target), 0)
        record = dict(molecule_id=mid, source=label['source'], scaffold=label['scaffold'] or target[0], v4=rank(base))
        near, deep = [[identify(r['smiles']) for r in case['bands'][b]] for b in BANDS]
        if record['v4'] != controls[mid] or len(near) != len(deep) or set(near) & set(deep):
            raise ValueError(f'Changed v4 rank or unequal paired budget at {mid}')
        for band, (start, stop) in BANDS.items():
            band_rows = case['bands'][band]
            names = [r['smiles'] for r in band_rows]
            keys = [identify(s) for s in names]
            if (len(keys) > CAP or len(set(keys)) != len(keys) or None in keys
                    or set(keys) & set(map(identify, base))
                    or any(not start <= r['rank'] <= stop or formula(r['smiles']) != formula(r['anchor'])
                           for r in band_rows)
                    or (case['protected'] and names)):
                raise ValueError(f'Nomination policy violation at {mid}/{band}')
            record[f'{band}_truth_nominated'] = target in keys
            choice = case['choices'][band]
            if choice['rank_only'] != (names[0] if names else None) or not 0 <= choice['jointly_finite'] <= len(names):
                raise ValueError(f'Invalid rank-only control or physical score count at {mid}/{band}')
            record[f'{band}_finite'] = choice['jointly_finite']
            for arm in ('dual', 'rank_only'):
                if choice[arm] is not None and choice[arm] not in names:
                    raise ValueError(f'New nominee from outside the blind plan at {mid}/{band}')
                for slot in SLOTS:
                    record[f'{band}_{arm}_at{slot}'] = rank(reserve(base, choice[arm], slot))
        rows.append(record)
    arms = [f'{band}_{selector}_at{slot}' for band in BANDS
            for selector in ('dual', 'rank_only') for slot in SLOTS]
    path = out / f'{STEM}_rows.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', cases=CASES, prediction_seal_sha256=pin, rows_sha256=digest(path.read_bytes()),
                  label_sha256=label_pin,
                  budget=seal['budget'], no_labels_in_predict=True,
                  metrics={a: summary(rows, a, 'v4') for a in ['v4', *arms]},
                  equal_budget_contrasts={str(s): summary(rows, f'deep_dual_at{s}', f'near_dual_at{s}') for s in SLOTS},
                  miss_truth_nominated={b: sum(not r['v4'] and r[f'{b}_truth_nominated'] for r in rows) for b in BANDS})
    write_json(out / f'{STEM}_result.json', result)
    print(json.dumps(result), flush=True)


def package(out, archive, trace, prediction_ref=None, prediction_pin=None):
    from np60_c34_reserve_transfer import IMAGE, forward, site_source
    from real_trace_build import CFG, functions
    from mb110_v80_deep_c34_transfer import V80_SEAL, v80_inputs

    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    joint = json.loads((REFS / '075-npx-vt-c41-joint-2026-11-28.json').read_bytes())
    prior = json.loads((REFS / '075-mb110-v80-deep-c34-transfer-2026-11-29.json').read_bytes())['predict']
    sources = joint['prediction_seal']['source_pins']['mb110']
    pins = dict(joint=joint['prediction_seal_sha256'], joint_orders=joint['prediction_seal']['prediction_sha256'],
                archive=V80_SEAL, trace=sources['source_trace_sha256'], depth=prior['historical_depth_sha256'],
                ledger=prior['input_hashes']['frozen_candidate_evidence.parquet'])
    if (joint['predict'] != JOINT or prior['historical_depth_ref'] != DEPTH or sources['gpu_ref'] != ARCHIVE
            or sources['gpu_seal'] != pins['archive']):
        raise ValueError('Pinned original version or depth custody changed')
    body = ['import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO\n'
            'from math import isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
            'inputs=Path("/kaggle/input"); out=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
            'from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula',
            '\n'.join(f'{k}={globals()[k]!r}' for k in ('STEM', 'JOINT', 'DEPTH', 'ARCHIVE', 'MODELS', 'BANDS',
                                                          'CAP', 'SLOTS', 'CASES', 'LIBRARY', 'POLICY')),
            functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
            functions(FRONTIER / 'virtual_np/final_native_top5.py', ('formula',)),
            *(getsource(f) for f in (digest, checked, mounted, joint_rows))]
    datasets = [common['WHEEL'] + '/1']
    if prediction_ref or prediction_pin:
        if (not re.fullmatch(rf'jiyujia/{SLUG}/[1-9][0-9]*', prediction_ref or '')
                or not re.fullmatch('[0-9a-f]{64}', prediction_pin or '')):
            raise ValueError('Need the completed exact private prediction ref and seal for grading')
        label_pin, label_path = CFG['mb110'][1:3]
        raw = checked(label_path, label_pin)
        controls = list(csv.DictReader(StringIO(checked(REFS / '075-npx-vt-c41-joint-2026-11-28.csv',
                                                         joint['result']['rows_sha256']).decode())))
        controls = {r['molecule_id']: int(r['joint_unrestricted']) for r in controls if r['panel'] == 'mb110'}
        body += [functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(reserve), getsource(grade),
                 f'grade(inputs,out,{pins!r},{prediction_ref!r},{prediction_pin!r},'
                 f'zlib.decompress(base64.b64decode({common["pack"](raw)[0]!r})),{label_pin!r},{controls!r})']
        slug, mounts = SLUG + '-score', [prediction_ref, JOINT]
        artifacts = [f'{STEM}_result.json', f'{STEM}_rows.csv']
    else:
        spectral_source = functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py',
                                    ('spectral_array_bytes',))
        scope = {'json': json}
        exec(compile(spectral_source, 'spectral_array_bytes', 'exec'), scope)
        spectral = scope['spectral_array_bytes']
        packed, packed_ledger, _ = v80_inputs(archive, spectral, common['pack'])
        snapshot = json.loads(zlib.decompress(base64.b64decode(packed[0])))
        trace_rows = json.loads(checked(trace, pins['trace']))
        native = archive / 'ice_work/ice_in.json'
        arrays = spectral(native)
        if not (trace_rows.keys() == snapshot['stock'].keys() == arrays.keys() and len(arrays) == CASES
                and packed_ledger[1] == pins['ledger']):
            raise ValueError('Insufficient original C41 request or trace custody')
        reduced = {}
        for mid, item in trace_rows.items():
            s = item['slates']
            if s['stock'] != snapshot['stock'][mid] or s['raw_pc'] != snapshot['pc'][mid]['pc']:
                raise ValueError(f'Original C41/raw C34 or stock bytes do not bind each other at {mid}')
            if (digest(arrays[mid]) != snapshot['spectra_sha256'][mid]
                    or json.dumps(json.loads(arrays[mid])).encode() != arrays[mid]):
                raise ValueError(f'Original simulator spectrum changed at {mid}')
            reduced[mid] = dict(c41=s['pc'], raw_pc=s['raw_pc'], stock=s['stock'], library=item['library'],
                                target=snapshot['pc'][mid]['target'], spectra=arrays[mid].decode(),
                                known=list(dict.fromkeys([*snapshot['known'][mid], *s['pc']])))
        trace_bundle = json.dumps(reduced, separators=(',', ':'), allow_nan=False).encode()
        resources = site_source()
        resources['c39_request_cache.py'] = 'import math\n' + functions(FRONTIER / 'virtual_np/c39_request_cache.py',
                                                                         ('checked_scores',))
        resources['v80_depth_apply.py'] = 'from math import isfinite\n\n' + functions(
            HERE / 'v80_depth_apply.py', ('finite_score',))
        resources['v80_depth_forward.py'] = (HERE / 'v80_depth_forward.py').read_text()
        for name, source in resources.items():
            compile(source, name, 'exec')
        bundle = {n: common['pack'](s.encode()) for n, s in resources.items()}
        bundle.update({'transport.json': common['pack'](trace_bundle), 'features.parquet': packed_ledger})
        body += [spectral_source, *(getsource(f) for f in
                 (nominations, changes, forward, predict_run))]
        body += [f'''with TemporaryDirectory(prefix='mb110-c34-bands-') as scratch:
    work = Path(scratch)
    for name, (encoded, pin) in {bundle!r}.items():
        raw = zlib.decompress(base64.b64decode(encoded))
        if digest(raw) != pin:
            raise ValueError(f'Changed bundled blind file: {{name}}')
        (work / name).write_bytes(raw)
    sys.path.insert(0, scratch)
    predict_run(inputs, out, {pins!r}, (work / 'transport.json').read_bytes(), work / 'features.parquet')''']
        slug, mounts = SLUG, [JOINT, DEPTH]
        datasets.append(ASSETS)
        artifacts = [f'{STEM}_predictions.json', f'{STEM}_seal.json']
    program = '\n\n'.join(body) + '\n'
    if len(program.encode()) >= 1_000_000:
        raise ValueError('Blind transport exceeds the Kaggle source limit')
    compile(program, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=IMAGE)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=digest(program.encode()), bytes=len(program.encode()), mounts=mounts,
                artifacts=artifacts, pins=pins)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--archive', type=Path, default=SOURCE)
    cli.add_argument('--trace', type=Path, default=TRACE)
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-pin')
    print(json.dumps(package(**vars(cli.parse_args()))))
