"""Package a CPU comparison of the staged production choice and frozen 170-query arms."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import production_v80_dual_margin as production


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = 'enveda-075-production-v80-dual-margin-parity'
LANE_SUFFIXES = ('_in.json', '_out.json', '_out.json.meta.json')
UNAVAILABLE = ('Per-literal NPX probabilities and natural-table flags were not persisted by the original GPU jobs. '
               'Historical native-choice rankings can be replayed, while the actual stock reconstruction, '
               'receipt checks and atomic publication are exercised on tagged synthetic inputs.')


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected archived bytes for {path.name}')
    return raw


def mount(ref, name):
    slug = ref.split('/')[1]
    path, = (p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
    return path


def unpack_archived(ref, name, seal_pin, key, prediction_name, prediction_pin):
    path = mount(ref, name)
    seal = json.loads(checked(path, seal_pin))
    if seal['status'] != 'sealed' or seal[key] != prediction_pin or seal['new_model_requests'] != 0:
        raise ValueError(f'Invalid frozen prediction parent {ref}')
    return seal, json.loads(checked(path.with_name(prediction_name), prediction_pin))


def archived_cases(mb_payload, config):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    joint_seal, joint = unpack_archived(*config['joint'])
    prior_seal, prior = unpack_archived(*config['prior'])
    expected_seal, expected = unpack_archived(*config['expected'])
    if (joint_seal['cases'] != config['counts'] or prior_seal['panels'] != config['counts']
            or expected_seal['panels'] != config['counts'] or expected_seal['cases'] != sum(config['counts'].values())):
        raise ValueError('Wrong historical panel scope')
    identify = identity_function()
    summaries, rows = {}, {}
    with TemporaryDirectory(prefix='dual-margin-archived-') as scratch:
        archive = Path(scratch)
        for filename, raw in mb_payload.items():
            path = archive / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        for panel, count in config['counts'].items():
            inputs = config[panel]
            root = archive if panel == 'mb110' else mount(inputs['ref'], inputs['seal_name']).parent
            seal = json.loads(checked(root / inputs['seal_name'], inputs['seal_pin']))
            if seal['status'] != 'sealed' or seal['queries'] != count:
                raise ValueError('Wrong native archive cohort')
            _, stocks = _dual_margin_read_slate(root / 'koushik_stock.csv')
            checked(root / 'koushik_stock.csv', seal['hashes']['koushik_stock.csv'])
            native = json.loads(checked(root / 'final_top5_c41_provenance.json', inputs['provenance_pin']))
            pc = json.loads(checked(root / 'e004_candidate_inputs.json', inputs['pc_pin']))['pubchem']
            requests, scores, statuses = {}, {}, {}
            transport = inputs.get('transport_lane_pins', native['file_sha256'])
            for lane in MODELS:
                paths = {f'{lane}_work/{lane}{suffix}' for suffix in LANE_SUFFIXES}
                if {p: native['file_sha256'][p] for p in paths} != expected_seal['lane_pins'][panel][lane]:
                    raise ValueError('Original requests and scores do not match the replay pins')
                requests[lane], scores[lane], statuses[lane] = load_native_lane(root, lane, transport)
            locked, before, observed = joint['predictions'][panel], prior[panel], expected[panel]
            subset = inputs.get('transported_queries')
            if subset is not None and set(subset) != {k for k, v in before.items() if v['slots'][2]}:
                raise ValueError('Historical MB110 native subset differs from the sealed prior actions')
            if isinstance(observed, list):
                if len(observed) != 2 or observed[1] != expected_seal['decisions'][panel]:
                    raise ValueError('Unexpected historical prediction envelope')
                observed = observed[0]
            if (len(stocks) != count or not stocks.keys() == locked.keys() == before.keys() == observed.keys()
                    == pc.keys() == native['library'].keys()):
                raise ValueError('Candidate and native roster changed')
            reasons, panel_rows = Counter(), {}
            for mid, stock in stocks.items():
                a, b, c = locked[mid], before[mid], observed[mid]
                if stock != a['stock'] or a['joint_unrestricted'] != b['joint'] or b['joint'] != c['joint']:
                    raise ValueError(f'Original or v4 control slate changed at {panel}/{mid}')
                if b['protected']:
                    actual, reason = b['joint'], 'archived_protection'
                else:
                    actual, reason = _dual_margin_choice(mid, stock, b['joint'], pc[mid].get('pc', []),
                                                        requests, scores, native['library'][mid], identify)
                if subset is not None and mid not in subset and reason == 'missing_common_scans':
                    raise ValueError(f'Production needs native evidence outside the sealed transport at {mid}')
                if actual != c['normalized_margin'] or (reason == 'swapped') != bool(c['normalized_margin_slot']):
                    raise ValueError(f'Actual production choice differed at {panel}/{mid}: {reason}')
                reasons[reason] += 1
                panel_rows[mid] = dict(stock=digest(packed_json(stock)), joint=digest(packed_json(c['joint'])),
                                       result=digest(packed_json(actual)), normalized_slot=c['normalized_margin_slot'],
                                       reason=reason)
            if reasons['swapped'] != expected_seal['decisions'][panel]['normalized_margin']:
                raise ValueError('Expected normalized action count changed')
            summaries[panel] = dict(exact_stock_slates=count, exact_joint_slates=count,
                                    exact_final_slates=count, native_query_subset=subset,
                                    actions=dict(reasons), native_status=statuses)
            rows[panel] = panel_rows
    return summaries, rows


def synthetic_tail():
    base = ['C' * n for n in range(2, 27)]
    tower = base[:4] + base[5:] + base[4:5]
    pc, mid = [base[1]], 'synthetic'
    original = ('molecule_id,smiles\r\nsynthetic,"' + ';'.join(tower) + '"\r\n').encode()
    swapped = tower[:]
    swapped[0], swapped[1] = swapped[1], swapped[0]
    publish = ('molecule_id,smiles\nsynthetic,' + ';'.join(swapped) + '\n').encode()
    expected_stock = tower[:2] + ['CCO'] + tower[2:-1]
    spectrum = [{'ce_ev': 20, 'ce_orig': 20, 'ce_units': 'eV', 'peaks': [[40.0, 1.0]], 'adduct': '[M+H]+'}]
    record = dict(smiles=['CCO'], keys=['CCO'], s=[0.10], tower_keys=tower,
                  tower_fz=[0.0] * len(tower), fz_sd=1.0, fz_mean=0.0)
    globals().update(_dual_margin_npx={mid: (base, [.5] * len(base), [False] * len(base))},
                     _dual_margin_e180x={mid: (base, base, set(), {base[4]}, True)},
                     _dual_margin_vt=({mid: record}, set(), {mid: .1}, {mid: 'CN'}, {}, {mid: True}, set(),
                                      DUAL_MARGIN_VT_RULE, merge), _v4_guarded={mid})
    result = {}
    expected = {
        'valid_swap': ('applied', 'swapped', publish),
        'same_ce_required': ('applied', 'missing_common_scans', original),
        'margin_required': ('applied', 'margin_abstained', original),
        'finite_pair_required': ('applied', 'missing_finite_literal_pair', original),
        'missing_stage_keeps_v4': ('kept_v4', None, original),
        'missing_runtime_keeps_v4': ('kept_v4', None, original),
        'corrupt_native_keeps_v4': ('kept_v4', None, original),
        'wrong_baseline_digest_keeps_v4': ('kept_v4', None, original),
    }
    for scenario, (status, action, want) in expected.items():
        with TemporaryDirectory(prefix='dual-margin-synthetic-') as scratch:
            root = Path(scratch)
            path = root / 'submission.csv'
            path.write_bytes(original)
            (root / 'submission_before_vt.csv').write_bytes(original)

            def emit(name, value):
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                raw = packed_json(value)
                p.write_bytes(raw)
                return digest(raw)

            hashes = {}
            for lane in MODELS:
                scan = [{**spectrum[0], 'ce_ev': 30}] if lane == 'gl' and scenario == 'same_ce_required' else spectrum
                scores = {s: float(n) for n, s in enumerate(base[:5])}
                if scenario == 'margin_required':
                    scores[pc[0]] = .01
                if scenario == 'finite_pair_required' and lane == 'gl':
                    scores[pc[0]] = None
                prefix = f'{lane}_work/{lane}'
                for suffix, value in zip(LANE_SUFFIXES, ([dict(mid=mid, spectra=scan, cands=base[:5])],
                                         {mid: scores}, dict(status='ok', device='cuda:0')), strict=True):
                    hashes[prefix + suffix] = emit(prefix + suffix, value)
            emit('final_top5_c41_provenance.json', dict(library={mid: .1}, file_sha256=hashes))
            emit('e004_candidate_inputs.json', dict(pubchem={mid: dict(pc=pc)}))
            emit('v43_execution_receipt.json', dict(processed_ids=[mid]))
            emit('v80_nofill_c41_production_receipt.json', dict(status='applied', processed=1, rows=1,
                 output_sha256='0' * 64 if scenario == 'wrong_baseline_digest_keeps_v4' else digest(original)))
            if scenario == 'corrupt_native_keeps_v4':
                (root / 'gl_work/gl_out.json').write_text('{}')
            globals()['NB_T0'] = None if scenario == 'missing_runtime_keeps_v4' else time() - 1
            saved = globals()['_dual_margin_e180x']
            if scenario == 'missing_stage_keeps_v4':
                globals()['_dual_margin_e180x'] = None
            apply_v80_dual_margin(root)
            globals()['_dual_margin_e180x'] = saved
            receipt = json.loads((root / 'v80_dual_margin_receipt.json').read_bytes())
            if (path.read_bytes() != want or receipt['status'] != status or receipt['new_model_requests'] != 0
                    or receipt['submission_sha256'] != digest(want)
                    or (action is not None and receipt['actions'] != {action: 1})
                    or (status == 'applied' and receipt['stock_shadow_sha256_by_query'] != {mid: digest(packed_json(expected_stock))})
                    or any(root.glob('.v4-dual-margin-*'))):
                raise ValueError(f'Production synthetic replay differed at {scenario}: {receipt}')
            result[scenario] = dict(status=status, action=action, preserved_v4_bytes=want == original)
    return result


def run(out, mb_payload, config):
    panels, rows = archived_cases(mb_payload, config)
    synthetic = synthetic_tail()
    ranked = packed_json(rows)
    (out / 'v80_dual_margin_parity_rows.json').write_bytes(ranked)
    report = dict(status='verified', cases=sum(config['counts'].values()), stage_hook_full_real_parity=False,
                  new_model_requests=0, promotion_scope='no leaderboard submission', real_archive=panels,
                  synthetic_tail=synthetic, unavailable=UNAVAILABLE, inputs=config, rankings_sha256=digest(ranked))
    (out / 'v80_dual_margin_parity_result.json').write_bytes(packed_json(report))
    print(json.dumps(dict(real_archive=panels, synthetic_tail=synthetic), sort_keys=True), flush=True)


def definition(source, name):
    node, = (n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(source, node)


def build(out, candidate, mb_archive, mb_scores, mb_pc, prior_predictions):
    refs = ROOT / 'data/references'
    def read(stem, date='29'):
        return json.loads((refs / f'075-{stem}-2026-11-{date}.json').read_bytes())

    candidate_loaded = read('v80-v4-dual-margin-production')
    old = read('npx-pc-head-interaction')
    target = read('v4-pc-dual-margin')
    joint = read('npx-vt-c41-joint', '28')
    raw = checked(candidate / 'experiment.ipynb', candidate_loaded['notebook_sha256'])
    checked(candidate / 'kernel-metadata.json', candidate_loaded['metadata_sha256'])
    cells = [''.join(cell['source']) for cell in json.loads(raw)['cells']]
    production_source, suffix = cells[-1].rsplit("apply_v80_dual_margin(Path('/kaggle/working'))", 1)
    if suffix.strip() or cells[-1] != production.tail_source():
        raise ValueError('Candidate tail no longer matches the packaged production source')
    config = dict(counts={'np60': 60, 'mb110': 110}, production_sha256=candidate_loaded['notebook_sha256'],
                  tail_sha256=sha256(cells[-1].encode()).hexdigest(),
                  joint=(joint['predict'], 'npx_vt_c41_joint_seal.json', joint['prediction_seal_sha256'],
                         'prediction_sha256', 'npx_vt_c41_joint_predictions.json', joint['prediction_seal']['prediction_sha256']),
                  prior=(old['predict'], 'npx_pc_head_interaction_seal.json', old['prediction_seal_sha256'],
                         'prediction_sha256', 'npx_pc_head_interaction_predictions.json', old['prediction_seal']['prediction_sha256']),
                  expected=(target['predict_ref'], 'v4_pc_dual_margin_seal.json', target['prediction_seal_sha256'],
                            'predictions_sha256', 'v4_pc_dual_margin_predictions.json', target['prediction']['predictions_sha256']))
    for panel in config['counts']:
        archive = target['prediction']['inputs'][panel]
        trace = read(f'{panel}-real-stage-replay', '28')['result']['blind']
        if trace['gpu_sha256'] != archive['seal_pin']:
            raise ValueError('Historical C41 and native artifacts come from different exact versions')
        config[panel] = {**archive, 'pc_pin': trace['source_files']['e004_candidate_inputs.json']}

    m = config['mb110']
    seal_raw = checked(mb_archive / m['seal_name'], m['seal_pin'])
    native_raw = checked(mb_archive / 'final_top5_c41_provenance.json', m['provenance_pin'])
    bundle = {m['seal_name']: seal_raw, 'final_top5_c41_provenance.json': native_raw,
              'e004_candidate_inputs.json': checked(mb_pc, m['pc_pin']), 'koushik_stock.csv': checked(
                  mb_archive / 'koushik_stock.csv', json.loads(seal_raw)['hashes']['koushik_stock.csv'])}
    frozen = json.loads(checked(prior_predictions, config['prior'][-1]))['mb110']
    subset = {k for k, v in frozen.items() if v['slots'][2]}
    if len(subset) != 28:
        raise ValueError('Unexpected historical MB110 action count')
    m['transported_queries'], m['transport_lane_pins'] = sorted(subset), {}
    for lane in production.MODELS:
        for suffix in LANE_SUFFIXES:
            name = f'{lane}_work/{lane}{suffix}'
            pin = json.loads(native_raw)['file_sha256'][name]
            raw = checked((mb_archive if suffix == '_in.json' else mb_scores) / name, pin)
            if suffix == '_in.json':
                raw = json.dumps([row for row in json.loads(raw) if str(row['mid']) in subset],
                                 separators=(',', ':'), allow_nan=False).encode()
            elif suffix == '_out.json':
                raw = json.dumps({k: v for k, v in json.loads(raw).items() if k in subset},
                                 separators=(',', ':'), allow_nan=False).encode()
            bundle[name] = raw
            m['transport_lane_pins'][name] = sha256(raw).hexdigest()
    # Both historical lanes share the MB110 input bytes. Transport each exact blob once.
    paths = {k: sha256(raw).hexdigest() for k, raw in bundle.items()}
    packed = {paths[k]: base64.b64encode(zlib.compress(raw, 9)).decode()
              for k, raw in bundle.items()}
    npx_constants = '\n'.join(ast.get_source_segment(cells[21], n) for n in ast.parse(cells[21]).body
                             if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Constant, ast.List, ast.Tuple))
                             and any(isinstance(target, ast.Name) and target.id.startswith('_NPX_')
                                     for group in n.targets for target in ast.walk(group)))
    vt_bundle, = (n for n in ast.parse(cells[23]).body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == '_VT_FILES' for t in n.targets))
    vt = base64.b64decode(ast.literal_eval(vt_bundle.value)['vt_core.py']).decode()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    program = '\n\n'.join((
        "import base64,sys,subprocess,zlib\nfrom tempfile import TemporaryDirectory\nfrom functools import lru_cache\n"
        "from pathlib import Path\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], production_source, npx_constants, definition(cells[21], 'npx_reorder'),
        definition(cells[22], 'ex_reorder'), definition(cells[24], 'identity_function'),
        definition(cells[24], 'consensus_allocation'), definition(vt, 'merge'), f'LANE_SUFFIXES={LANE_SUFFIXES!r}',
        f'UNAVAILABLE={UNAVAILABLE!r}', *(getsource(f) for f in (checked, mount, unpack_archived, archived_cases, synthetic_tail, run)),
        f"packed={packed!r}\nraw={{k:zlib.decompress(base64.b64decode(v)) for k,v in packed.items()}}"
        f"\nmb={{name:raw[pin] for name,pin in {paths!r}.items()}}"
        f"\nrun(out,mb,{config!r})")) + '\n'
    compile(program, SLUG, 'exec')
    if len(program.encode()) >= 1_000_000:
        raise ValueError('Pinned historical input transport exceeds the Kaggle source limit')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    metadata = dict(id='jiyujia/' + SLUG, title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=[config[k][0] for k in ('joint', 'prior', 'expected')] + [config['np60']['ref']],
                    dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=metadata['id'], runtime_sha256=sha256(program.encode()).hexdigest(), bytes=len(program.encode()),
                sources=metadata['kernel_sources'], new_model_requests=0)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--candidate', type=Path, default=ROOT / 'artifacts/075-frontier/production-v80-v4-dual-margin')
    cli.add_argument('--mb-archive', type=Path, required=True)
    cli.add_argument('--mb-scores', type=Path, required=True)
    cli.add_argument('--mb-pc', type=Path, required=True)
    cli.add_argument('--prior-predictions', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
