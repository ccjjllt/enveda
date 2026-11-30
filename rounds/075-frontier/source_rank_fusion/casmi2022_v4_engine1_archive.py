"""Archive the authentic C39 scores of the isolated CASMI2022 v4 pipeline."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from math import isfinite
from pathlib import Path
from time import monotonic
import zlib

from casmi2022_v4_blind_adapter import BLIND_FILE, BLIND_PIN, BLIND_REF, BLIND_SEAL, CASES, QUERY_PIN, ROSTER_PIN, SAMPLE_PIN
from production_npx import replace_once
from production_v80_c34_depth import archived_literal, serialize


SLUG = 'enveda-075-casmi2022-v4-engine1-archive'
CPU_SLUG = SLUG + '-cpu'
PARENT_REF = 'jiyujia/enveda-075-casmi2022-v4-missing-ce/1'
PARENT_SOURCE_PIN = '51fc50e4bf83e6d1fa5d2b92a9ffcdd789d162eea13df23745f8072909aa6d21'
PARENT_META_PIN = 'a928549ebb73003c5cb22f012f17aefd216427afccaaba964b20033a8fda9ece'
INNER_PIN = 'b1e3081ea757023b1049a7f0cd39e0a5f54f785cbd160143df032b3ba29d461e'
LAST_CELL = 39
SKIP_CELLS = (32, 34)
ROWS_FILE = 'casmi2022_v4_engine1_rows.json'
SEAL_FILE = 'casmi2022_v4_engine1_seal.json'
E004_FILE = 'e004_candidate_inputs.json'
INVENTORY_FILE = 'v43_mounted_input_hashes.json'


def file_record(path, quick=False):
    path = Path(path).resolve(strict=True)
    size = path.stat().st_size
    h = sha256()
    record = dict(path=str(path), bytes=size)
    with path.open('rb') as stream:
        if quick and size > 32 << 20:
            edge = 4 << 20
            h.update(stream.read(edge))
            stream.seek(size - edge)
            h.update(stream.read(edge))
            return dict(record, full=False, sha256_head_tail=h.hexdigest())
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return dict(record, sha256=h.hexdigest(), **({'full': True} if quick else {}))


def checked_json(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected bytes for {path.name}')
    return json.loads(raw)


def roster_pin(ids):
    return sha256(''.join(mid + '\n' for mid in sorted(ids)).encode()).hexdigest()


def commit_json(path, value):
    raw = (json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n').encode()
    temporary = path.with_suffix('.json.tmp')
    temporary.write_bytes(raw)
    temporary.replace(path)
    return sha256(raw).hexdigest()


def export_scores(scope, root, started):
    # The exact C39 scope still owns scores aligned with the complete pre-C41 branch.
    base = scope['BASE']
    preflight = scope['E004_PREFLIGHT']
    comp = Path(scope['COMP'])
    blind = checked_json(root / BLIND_FILE, BLIND_PIN)
    query = file_record(comp / 'test.parquet')
    sample = file_record(comp / 'sample_submission.csv')
    reference = json.loads((root / 'four_reference_audit.json').read_bytes())
    inner_reference = json.loads((root / 'four_inner_reference.json').read_bytes())
    device_ok = (scope['dev'] == 'cpu' and preflight['gpu'] == 'none' if ARCHIVE_DEVICE == 'cpu'
                 else scope['dev'] == 'cuda' and 'Tesla T4' in preflight['gpu'])
    if (not scope['IS_RERUN'] or scope['n_err'] or not device_ok or scope['TOPN'] != 60
            or scope['POOLPOP_MU'] != .15
            or preflight['rdkit'] != '2026.03.3' or preflight['input_ids'] != sorted(base)
            or Path(preflight['runtime_input_path']) != comp.resolve()
            or len(base) != CASES or roster_pin(base) != ROSTER_PIN
            or query['sha256'] != QUERY_PIN or sample['sha256'] != SAMPLE_PIN
            or blind['labels_exported'] is not False or reference.get('retained', 0) <= 0
            or inner_reference['error'] is not None or (root / 'submission.csv').exists()):
        raise ValueError('C39 must complete the same isolated CASMI panel on the author runtime')

    def score(value):
        return float(value) if isfinite(value) else None

    rows = {}
    for mid, (smiles, keys, strength, scores, forms) in sorted(base.items()):
        if (not len(smiles) == len(keys) == len(scores) == len(forms) <= scope['TOPN']
                or any(not isinstance(s, str) or not s for s in smiles)
                or scope['BASE_TAIL_CANDIDATES'][mid] != smiles):
            raise ValueError(f'Unaligned Engine1 rows at {mid}')
        c45_keys = [scope['chem'].score_key(s) or s for s in smiles]
        if any(not isinstance(key, str) or not key for key in c45_keys):
            raise ValueError(f'Invalid source-fusion key at {mid}')
        rows[mid] = dict(smiles=smiles, scores=[score(value) for value in scores], c45_score_keys=c45_keys,
                         library_similarity=score(strength))

    model_dir = Path(scope['V4MOD'])
    pool_dir = Path(scope['POOL_DIR'])
    pool_files = ('pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy',
                  'fp_bits.npy', 'train_structs.parquet', 'train_fp_sel.npy')
    fpnet = Path(scope['_FULL'][0]) if scope['_FULL'] else model_dir / 'fpnet_0.pt'
    assets = [fpnet, *(pool_dir / name for name in pool_files),
              *(model_dir / model['file'] for model in scope['MAN']['fe_models']),
              *(Path(scope['find'](name)) for name in ('pool_lsid.npy', 'pool_lpmid.npy'))]
    seal = dict(status='sealed', parent_ref=PARENT_REF, parent_notebook_sha256=PARENT_SOURCE_PIN,
                inner_sha256=INNER_PIN, last_cell=LAST_CELL, skipped_cells=list(SKIP_CELLS),
                device=ARCHIVE_DEVICE, cpu_preflight_sha256=CPU_PREFLIGHT_PIN,
                cases=CASES, roster_sha256=ROSTER_PIN, blind_manifest_sha256=BLIND_PIN, query=query, sample=sample,
                train=file_record(comp / 'train.parquet'), source_manifest=file_record(model_dir / 'MANIFEST.json'),
                assets=[file_record(path, quick=True) for path in assets], determinism=scope['V43_DETERMINISM'],
                reference_sha256=file_record(root / 'four_reference_audit.json')['sha256'],
                inner_reference=inner_reference, gpu=preflight['gpu'], python=preflight['python'], rdkit=preflight['rdkit'],
                main_errors=0, nonempty=sum(bool(row['smiles']) for row in rows.values()),
                finite_scores=sum(value is not None for row in rows.values() for value in row['scores']),
                no_labels=True, competition_submission=False, forwarded=['engine1'],
                elapsed_s=round(monotonic() - started, 2))
    seal['rows_sha256'] = commit_json(root / ROWS_FILE, rows)
    pin = commit_json(root / SEAL_FILE, seal)
    print(json.dumps(dict(status='sealed', cases=CASES, nonempty=seal['nonempty'], seal_sha256=pin)), flush=True)


def build(base, out, device='gpu'):
    if device not in ('cpu', 'gpu'):
        raise ValueError('Engine1 archive device must be cpu or gpu')
    parent_raw = (base / 'experiment.ipynb').read_bytes()
    meta_raw = (base / 'kernel-metadata.json').read_bytes()
    if (sha256(parent_raw).hexdigest(), sha256(meta_raw).hexdigest()) != (PARENT_SOURCE_PIN, PARENT_META_PIN):
        raise ValueError('Use the exact staged CASMI2022 v4/1 notebook and metadata')
    book, meta = json.loads(parent_raw), json.loads(meta_raw)
    bundle = ''.join(book['cells'][4]['source'])
    inner = zlib.decompress(base64.b64decode(archived_literal(bundle, 'FROZEN_B64')[1], validate=True))
    if sha256(inner).hexdigest() != INNER_PIN or archived_literal(bundle, 'FROZEN_SHA256')[1] != INNER_PIN:
        raise ValueError('The same-run inner CASMI pipeline differs')

    for node in ast.parse(bundle).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript)
                and getattr(node.targets[0].value, 'id', None) == 'MODULES'
                and ast.literal_eval(node.targets[0].slice) == 'runner.py'):
            break
    else:
        raise ValueError('The original runner source could not be located')
    runner = ast.literal_eval(node.value)
    runner = replace_once(runner, "    scope={'__name__':'__main__','display':display}\n",
                          "    started = monotonic()\n    scope={'__name__':'__main__','display':display}\n")
    runner = replace_once(runner, "enumerate(json.loads(source.read_text())['cells'])",
                          "enumerate(json.loads(source.read_text())['cells'][:LAST_CELL + 1])")
    runner = replace_once(runner, "if c['cell_type']!='code': continue",
                          "if c['cell_type']!='code' or i in SKIP_CELLS: continue")
    runner = runner[:runner.index("    assert 'candidate_promotion_evidence'")] + '    export_scores(scope, root, started)\n'
    cpu_preflight = ''
    if device == 'cpu':
        source_cell = ''.join(json.loads(inner)['cells'][28]['source'])
        gpu_check = ("    # Do not initialize a parent CUDA context before the source's Engine2 subprocess.\n"
                     "    gpu = subprocess.check_output(\n"
                     "        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()\n"
                     "    assert gpu and gpu.strip(), gpu\n")
        cpu_preflight = replace_once(source_cell, gpu_check, "    import torch\n"
                                     "    assert not torch.cuda.is_available(), 'Expected Kaggle CPU'\n"
                                     "    torch.set_num_threads(min(4, os.cpu_count() or 1))\n"
                                     "    gpu = 'none'\n")
        runner = replace_once(runner, "exec(compile(''.join(c['source']),f'pipeline_cell_{i}','exec'),scope)",
                              "exec(compile(CPU_PREFLIGHT if i == 28 else ''.join(c['source']),"
                              "f'pipeline_cell_{i}','exec'),scope)")
    cpu_pin = sha256(cpu_preflight.encode()).hexdigest() if cpu_preflight else None
    constants = ('PARENT_REF', 'PARENT_SOURCE_PIN', 'INNER_PIN', 'LAST_CELL', 'SKIP_CELLS', 'ROWS_FILE', 'SEAL_FILE',
                 'BLIND_FILE', 'BLIND_PIN', 'CASES', 'QUERY_PIN', 'ROSTER_PIN', 'SAMPLE_PIN')
    runtime = '\n\n'.join((
        'from hashlib import sha256\nimport json\nfrom math import isfinite\nfrom pathlib import Path\nfrom time import monotonic',
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        f'ARCHIVE_DEVICE = {device!r}\nCPU_PREFLIGHT = {cpu_preflight!r}\nCPU_PREFLIGHT_PIN = {cpu_pin!r}',
        *(getsource(fn) for fn in (file_record, checked_json, roster_pin, commit_json, export_scores)), runner,
    ))
    digest = sha256(runtime.encode()).hexdigest()
    cell = (f"MODULES['runner.py'] = {runtime!r}\nMODULE_SHA256['runner.py'] = {digest!r}\n"
            'materialise_sources()\n'
            'run_stage([sys.executable, CODE / "runner.py", FROZEN, FROZEN_SHA256, ROOT],\n'
            '          ROOT / "casmi2022_v4_engine1.log", "CASMI2022 Engine1 through C39")\n')
    compile(runtime, 'casmi2022-engine1-runner.py', 'exec')
    compile(cell, 'casmi2022-engine1-driver', 'exec')
    book['cells'] = book['cells'][:6] + [dict(id='casmi2022-v4-engine1', cell_type='code', execution_count=None,
                                             metadata={}, outputs=[], source=cell.splitlines(keepends=True))]
    notebook = serialize(book)
    if len(notebook) >= 1_000_000:
        raise ValueError('Kaggle notebook exceeds the source byte limit')
    slug = CPU_SLUG if device == 'cpu' else SLUG
    meta.update(id=f'jiyujia/{slug}', title=slug, enable_gpu=device == 'gpu')
    if device == 'cpu':
        meta.pop('machine_shape')
        meta['keywords'] = [kw for kw in meta['keywords'] if kw != 'gpu']
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    package = dict(status='packaged', candidate=meta['id'], parent_ref=PARENT_REF, parent_notebook_sha256=PARENT_SOURCE_PIN,
                   inner_sha256=INNER_PIN, notebook_sha256=sha256(notebook).hexdigest(), notebook_bytes=len(notebook),
                   metadata_sha256=sha256(metadata).hexdigest(), runner_sha256=digest, blind_ref=BLIND_REF,
                   last_cell=LAST_CELL, skipped_cells=list(SKIP_CELLS), results=[ROWS_FILE, SEAL_FILE],
                   device=device, cpu_preflight_sha256=cpu_pin,
                   competition_submission=False, no_labels=True, forwarded=['engine1'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(notebook)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    commit_json(out / 'candidate_seal.json', package)
    return package


def audit(archive, archive_pin, parent, parent_pin, e004_pin):
    def reference_content(record):
        content = dict(record)
        stage = Path(content.pop('path'))
        if stage.parent != Path('/kaggle/working') or not stage.name.startswith('external_reference_'):
            raise ValueError('Unexpected transient reference path in Engine1 source evidence')
        return content

    captured = checked_json(archive / SEAL_FILE, archive_pin)
    original = checked_json(parent / BLIND_SEAL, parent_pin)
    e004 = checked_json(parent / E004_FILE, e004_pin)
    rows = checked_json(archive / ROWS_FILE, captured['rows_sha256'])
    files = original['hashes']
    execution = checked_json(parent / 'execution_receipt.json', files['execution_receipt.json'])
    engine = checked_json(parent / 'v43_execution_receipt.json', files['v43_execution_receipt.json'])
    reference = checked_json(parent / 'four_inner_reference.json', files['four_inner_reference.json'])
    inventory = checked_json(parent / INVENTORY_FILE, engine['mounted_input_inventory']['sha256'])
    known_assets = {item['path']: item for item in inventory}
    expected = (CASES, ROSTER_PIN, BLIND_PIN)
    roster = (original['cases'], original['roster_sha256'], original['blind_manifest_sha256'])
    captured_roster = (captured['cases'], captured['roster_sha256'], captured['blind_manifest_sha256'])
    if (original['status'] != 'sealed' or original['no_labels'] is not True or original['competition_submission']
            or captured['status'] != 'sealed' or captured['no_labels'] is not True or captured['competition_submission']
            or captured['parent_ref'] != PARENT_REF or captured['parent_notebook_sha256'] != PARENT_SOURCE_PIN
            or captured['inner_sha256'] != INNER_PIN or execution['source_sha256'] != INNER_PIN
            or captured['last_cell'] != LAST_CELL or captured['skipped_cells'] != list(SKIP_CELLS)
            or captured['forwarded'] != ['engine1'] or roster != expected or captured_roster != expected
            or len(rows) != CASES or roster_pin(rows) != ROSTER_PIN or sorted(rows) != engine['processed_ids']
            or not execution['is_full_run'] or not engine['scoring_rerun'] or engine['main_errors']
            or captured['main_errors'] or captured['rdkit'] != engine['rdkit']
            or captured['query']['sha256'] != QUERY_PIN or engine['processed_test']['sha256'] != QUERY_PIN
            or captured['sample']['sha256'] != SAMPLE_PIN or captured['train']['sha256'] != engine['train']['sha256']
            or captured['source_manifest']['sha256'] != engine['source_manifest']['sha256']
            or reference_content(captured['inner_reference']) != reference_content(reference)
            or captured['reference_sha256'] != files['four_reference_audit.json']
            or captured['determinism'] != engine['determinism']
            or any(known_assets.get(item['path']) != item for item in captured['assets'])):
        raise ValueError('The C39 archive and frozen CASMI2022 v4 do not share the recorded roster, engine and inputs')
    if rows.keys() != e004['base_tail'].keys() or rows.keys() != e004['engine2'].keys():
        raise ValueError('Engine1 and Engine2 candidate rosters differ')
    device = captured['device']
    if (device not in ('cpu', 'gpu') or (device == 'cpu') != bool(captured['cpu_preflight_sha256'])
            or (captured['gpu'] == 'none') != (device == 'cpu')):
        raise ValueError('Unexpected accelerator provenance')
    order_mismatches = []
    for mid, row in rows.items():
        if (not len(row['scores']) == len(row['smiles']) == len(row['c45_score_keys'])
                or any(not isinstance(key, str) or not key for key in row['c45_score_keys'])
                or any(value is not None and (type(value) not in (int, float) or not isfinite(value))
                       for value in [*row['scores'], row['library_similarity']])):
            raise ValueError(f'Engine1 score or fusion-key alignment differs at {mid}')
        if row['smiles'] != e004['base_tail'][mid]:
            order_mismatches.append(mid)
    if order_mismatches and device == 'gpu':
        raise ValueError('The repeated GPU run did not reproduce the full parent Engine1 literal order')
    return dict(status='verified_literal_order', cases=CASES, parent_ref=PARENT_REF, parent_seal_sha256=parent_pin,
                archive_seal_sha256=archive_pin, e004_sha256=e004_pin, rows_sha256=captured['rows_sha256'],
                device=device, exact_order_cases=CASES - len(order_mismatches), order_mismatches=sorted(order_mismatches),
                scores='authored C39 rerun', parent_raw_scores_available=False, new_forwards_in_audit=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='command', required=True)
    predictor = command.add_parser('build')
    for name in ('base', 'out'):
        predictor.add_argument('--' + name, type=Path, required=True)
    predictor.add_argument('--device', choices=('cpu', 'gpu'), default='gpu')
    verifier = command.add_parser('audit')
    for name in ('archive', 'parent'):
        verifier.add_argument('--' + name, type=Path, required=True)
    for name in ('archive-pin', 'parent-pin', 'e004-pin'):
        verifier.add_argument('--' + name, required=True)
    args = vars(parser.parse_args())
    print(json.dumps((build if args.pop('command') == 'build' else audit)(**args)))
