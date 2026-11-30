"""Execute the production C45 and FT cells on the sealed RIKEN stage archive."""

import argparse
import ast
from base64 import b64decode
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import production_v80_c45_ft_terminal as production
import riken_c45_terminal_witness as c45
import riken_v80_ft_terminal_transfer as ft
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = 'enveda-075-v80-c45-ft-production-parity'
VERSION = 2
RESULT = 'c45_ft_production_parity.json'


def replay(inputs, out, pins, program, vt_program):
    from math import isfinite
    from tempfile import TemporaryDirectory
    from time import monotonic
    from types import ModuleType

    import pandas as pd
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    vt = ModuleType('vt_core')
    exec(compile(vt_program, '<author vt_core>', 'exec'), vt.__dict__)
    sys.modules['vt_core'] = vt
    c45_scope, ft_scope = {}, {}
    exec(compile(program['c45'], '<production C45 cell>', 'exec'), c45_scope)
    exec(compile(program['ft'], '<production FT cell>', 'exec'), ft_scope)
    ft_scope = ft_scope['_c45_ft_scope']
    identify = ft_scope['identity_function']()
    names = pins['names']

    archive_ref, archive_pin, gpu_pin, bridge_ref, bridge_pin, query_pin = pins['archive']
    root = mounted(archive_ref.split('/')[1], names['archive_seal'])
    archive = json.loads(payload(root, archive_pin))
    gpu = json.loads(payload(root.with_name(names['archive']), gpu_pin))
    bridge = mounted(bridge_ref.split('/')[1], 'acquisition_bridge_seal.json')
    bridge_seal = json.loads(payload(bridge, bridge_pin))
    query = bridge.with_name('test.parquet')
    payload(query, query_pin)
    if (archive['gpu_archive_sha256'] != gpu_pin or archive['bridge_sha256'] != bridge_pin
            or archive['query_sha256'] != query_pin or gpu['query_sha256'] != query_pin
            or bridge_seal['output_sha256']['test.parquet'] != query_pin or archive['status'] != 'sealed'
            or (archive['cases'], archive['scans']) != (80, 212) or archive['new_model_requests']
            or gpu['source_sha256'] != pins['stock_source_sha256']):
        raise ValueError('Original RIKEN archive does not match the measured-query bridge')

    def original(name):
        return payload(root.with_name(name), gpu['hashes'][name])

    def blind(ref, name, pin, output, stock_pin):
        path = mounted(ref.split('/')[1], name)
        seal = json.loads(payload(path, pin))
        if (seal['status'] != 'sealed' or not seal['no_labels'] or seal['stock_sha256'] != stock_pin
                or (seal['cases'], seal['scans']) != (80, 212) or seal['new_model_requests']):
            raise ValueError('Frozen independent C45 or FT decisions are on a different archive')
        return json.loads(payload(path.with_name(output), seal['predictions_sha256']))

    stock = original(names['stock'])
    stock_lists = rankings(stock)
    stock_pin = sha256(stock).hexdigest()
    c45_reference, ft_reference = (blind(*pins[name], stock_pin) for name in ('c45_blind', 'ft_blind'))
    apex = json.loads(original(names['apex']))
    if (len(stock_lists) != 80 or not stock_lists.keys() == c45_reference.keys() == ft_reference.keys()
            or not apex['verified_both_sources'] or not apex['observed'].keys() <= stock_lists.keys()):
        raise ValueError('Production replay is missing sealed stage observations')
    train, = {p.resolve() for p in inputs.rglob('train.parquet')
              if ft_scope['COMPETITION'].lower() in {parent.name.lower() for parent in p.parents}}
    started = monotonic()
    with TemporaryDirectory(prefix='c45-ft-parity-', dir=out) as directory:
        work = Path(directory)
        (work / 'submission.csv').write_bytes(stock)
        artifacts = ('v43_execution_receipt.json', 'npx_audit.json', 'e180x_audit.json', 'apex_extlib_audit.json',
                     'submission_before_vt.csv', 'submission_pre_apex_extlib.csv', 'vt_lists.json', names['library'])
        if gpu['used_author_pre_uniq']:
            artifacts += ('submission_pre_uniq.csv',)
        for name in artifacts:
            (work / name).write_bytes(original(name))
        for name, pin in pins['early'].items():
            (work / name).write_bytes(payload(root.with_name(name), pin))
        evidence = pd.read_parquet(work / names['library'], columns=['molecule_id', 'library_max'])
        maxima = evidence.groupby(evidence.molecule_id.astype(str)).library_max.max().dropna().to_dict()
        maxima = {mid: value for mid, value in maxima.items() if isfinite(value)}
        (work / c45_scope['CAPTURE']).write_text(json.dumps(maxima, allow_nan=False))
        comp = work / ft_scope['COMPETITION']
        comp.mkdir()
        (comp / 'test.parquet').symlink_to(query)
        (comp / 'train.parquet').symlink_to(train)

        c45_scope['finish_c45'](work, started, apex['observed'], True)
        c45_note = json.loads((work / c45_scope['RESULT']).read_bytes())
        expected_swaps = {mid: row['slot'] for mid, row in c45_reference.items() if row['slot']}
        if c45_note['status'] != 'applied' or c45_note['changes'] != expected_swaps:
            raise ValueError(f'Production C45 transpositions differ: {c45_note}')
        c45_raw = (work / 'submission.csv').read_bytes()
        c45_slates = rankings(c45_raw)
        expected = {}
        for mid, before in stock_lists.items():
            original = before.copy()
            slot = expected_swaps.get(mid)
            ft_case = ft_reference[mid]
            if slot is None:
                expected[mid] = ft_case['terminal']
            else:
                original[0], original[slot - 1] = original[slot - 1], original[0]
                expected[mid] = original
                target = ft_case['target']
                if target:
                    nominee = ft_case['ft'][0]['smiles']
                    key = identify(nominee)
                    if key not in [identify(value) for value in original[:target]]:
                        spelling = next((s for s in original if identify(s) == key), nominee)
                        expected[mid] = [s for s in original if identify(s) != key]
                        expected[mid].insert(target - 1, spelling)
                        expected[mid] = expected[mid][:len(original)]
            if c45_slates.get(mid) != original:
                raise ValueError('Original C45-stage candidate list changed')

        ft_scope['finish_ft'](work, comp, started, apex['observed'], True, gpu['original_vt_rule'])
        ft_note = json.loads((work / ft_scope['RESULT']).read_bytes())
        final = (work / 'submission.csv').read_bytes()
        observed = rankings(final)
        differences = [mid for mid in stock_lists if observed.get(mid) != expected[mid]]
        eligible = sum(row['eligible'] for row in ft_reference.values())
        expected_moves = {mid for mid in stock_lists if expected[mid] != c45_slates[mid]}
        expected_changes = len(expected_moves)
        if (len(expected_swaps), expected_changes) != tuple(pins['independent_combo_actions']):
            raise ValueError('The frozen slates disagree with the independently verified combined action totals')
        report = dict(status='verified' if not differences and ft_note['status'] == 'applied'
                      and ft_note['changes'] == expected_changes and ft_note['eligible_ft'] == eligible
                      and observed.keys() == expected.keys() else 'parity_mismatch',
                      cases=len(stock_lists), archived_scans=archive['scans'], matching_final=len(stock_lists)-len(differences),
                      mismatched_ids=differences, expected_c45_changes=len(expected_swaps),
                      expected_ft_changes=expected_changes, expected_eligible=eligible, c45_runtime=c45_note,
                      ft_runtime=ft_note, output_sha256=sha256(final).hexdigest(), pins=pins,
                      bridged_library_zero=sum(value == 0 for value in maxima.values()),
                      bridged_library_zero_on_expected_changes=sum(maxima.get(mid) == 0 for mid in expected_moves),
                      bridged_library='Frozen library_max per molecule used to supply the later production capture field.',
                      competition_submission=False, labels_used=False, new_model_requests=0)
    (out / RESULT).write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    print({key: report[key] for key in ('status', 'cases', 'matching_final', 'expected_ft_changes', 'ft_runtime')}, flush=True)


def build(source, metadata, out):
    archive = json.loads((c45.REFS / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    bridge = json.loads((c45.REFS / '075-riken-pc-guard-acquisition-bridge-2026-11-29.json').read_bytes())
    witness = json.loads((c45.REFS / '075-riken-c45-terminal-witness-qingyu-2026-11-30.json').read_bytes())
    external = json.loads((c45.REFS / '075-riken-v80-ft-terminal-transfer-2026-11-30.json').read_bytes())
    joint = json.loads((c45.REFS / '075-riken-v80-c45-ft-combination-2026-11-30.json').read_bytes())
    frozen = external['stages']['blind']
    if (archive['status'] != 'SCORED' or bridge['status'] != 'BRIDGED' or witness['status'] != 'VERIFIED'
            or external['status'] != 'VERIFIED' or joint['status'] != 'VERIFIED' or bridge['kernel'] != archive['bridge']
            or witness['prediction']['stock_sha256'] != frozen['seal']['stock_sha256']
            or frozen['seal']['config']['archive_ref'] != archive['gpu_ref']):
        raise ValueError('The independent RIKEN measurements do not share the exact stock')
    pins = dict(archive=(archive['gpu_ref'], archive['blind_seal_sha256'], archive['blind_seal']['gpu_archive_sha256'],
                         bridge['kernel'], bridge['seal_sha256'], archive['query_sha256']),
                c45_blind=(witness['ref'], c45.SEAL, witness['prediction_seal_sha256'], c45.PREDICTIONS),
                ft_blind=(frozen['ref'], ft.SEAL, frozen['prediction_seal_sha256'], ft.PREDICTIONS),
                early={c45.BASELINE: c45.BASELINE_PIN, c45.C45_AUDIT: c45.C45_AUDIT_PIN},
                names=dict(archive_seal=c45.ARCHIVE_SEAL, archive=c45.ARCHIVE, stock=c45.STOCK, apex=c45.APEX,
                           library=c45.LIBRARY), stock_source_sha256=c45.V80,
                independent_combo_sha256=joint['stages']['combo']['result_sha256'],
                independent_combo_actions=[joint['stages']['combo']['result']['actions'][name]
                                           for name in ('c45_changed', 'combined_ft_changed')])
    with TemporaryDirectory() as directory:
        stage = Path(directory) / 'production'
        candidate = production.build(source, metadata, stage, OWNER)
        notebook = json.loads((stage / 'experiment.ipynb').read_bytes())
    programs = {}
    for key, cell, call in (('c45', notebook['cells'][-2], 'finish_c45'),
                            ('ft', notebook['cells'][-1], '_c45_ft_scope')):
        text = ''.join(cell['source'])
        tree = ast.parse(text)
        final = tree.body[-1]
        if not isinstance(final, ast.Expr) or not isinstance(final.value, ast.Call) or not ast.unparse(final).startswith(call):
            raise ValueError('Unexpected production caller')
        programs[key] = '\n'.join(text.splitlines()[:final.lineno - 1]) + '\n'
    cell = ''.join(json.loads(source.read_bytes())['cells'][23]['source'])
    bundle = next(node for node in ast.parse(cell).body if isinstance(node, ast.Assign)
                  and any(isinstance(v, ast.Name) and v.id == '_VT_FILES' for v in node.targets))
    vt_program = b64decode(ast.literal_eval(bundle.value)['vt_core.py']).decode()
    pins['production_notebook_sha256'] = candidate['notebook_sha256']
    pins['production_cells_sha256'] = {key: sha256(value.encode()).hexdigest() for key, value in programs.items()}
    pins['native_vt_core_sha256'] = sha256(vt_program.encode()).hexdigest()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    kernel_sources = [archive['gpu_ref'], bridge['kernel'], witness['ref'], frozen['ref']]
    runtime = '\n\n'.join((
        'import csv,json,subprocess,sys\nfrom hashlib import sha256\nfrom io import StringIO\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input");out=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
        'RESULT=' + repr(RESULT), functions(HERE / 'npx_head_protection.py', ('mounted', 'payload', 'rankings')),
        getsource(replay), f'replay(inputs,out,{pins!r},{programs!r},{vt_program!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, language='python', kernel_type='script', code_file='run.py',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=kernel_sources,
                competition_sources=[run_path(str(ft.SUPPORT / 'learned_peak_pairs.py'))['COMPETITION']],
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    raw = json.dumps(meta, indent=2) + '\n'
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{OWNER}/{SLUG}/{VERSION}', output=RESULT, pins=pins, mounts=kernel_sources,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'metadata', 'out'):
        cli.add_argument('--' + name, required=True, type=Path)
    print(json.dumps(build(**vars(cli.parse_args()))))
