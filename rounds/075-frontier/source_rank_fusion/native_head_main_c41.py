"""Export masked authored Main candidate lists and measured native C41 head scores."""

import argparse
import ast
import base64
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path

from native_head_c34_c41 import BASE, CASES, INNER_SHA, ROSTER, SCANS
from production_v80_c34_depth import V4_META_SHA, V4_SOURCE_SHA, archived_literal
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = 'enveda-075-native-head-main-c41'
CURATED = ROOT / 'data/references/075-native-head-training-references-2026-11-29.json'
CURATED_REF = 'jiyujia/enveda-075-native-head-training-references/1'
ROWS = 'native_head_main_c41_rows.json'
SEAL = 'native_head_main_c41_seal.json'
PHYSICAL_DIR = 'native_head_main_c41_native'
BLIND_SEAL = 'native_head_training_blind_seal.json'
SELECTED = (2, 5, 26, 27, 32, 36, 37, 39, 41, 45)
DATASETS = ('dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
            'dmitriigluzdov/casmi26-pubchem-popularity-prior/13',
            'dmitriigluzdov/casmi26-fold-safe-fpnet/5', 'metric/rdkit-2026-3-3-wheel/1')
POOL_FILES = {'pool_meta.parquet': '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0',
              'train_structs.parquet': 'f20aa1cac23af42e430a6633707fda34e48dea97114bdc3e443897f692df3656'}
STUDY = ('Fixed masked Engine1 and Engine2, followed by the authored C45 reciprocal-rank fusion on '
         'Engine1 first 25 and Engine2 first 40. Native measured ICEBERG and GLACIER scores are '
         'supplemental features for the first five fused literals and do not change Main order. '
         'PubChem, APEX, historical external reference deltas, C45 physical reordering, and later v4 stages '
         'are not part of this study. Authored assets may have prior exposure to structures from official data.')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def retrieve(input_root, basename, source):
    slug = source.split('/')[1]
    path, = {p.resolve() for p in input_root.rglob(basename) if slug in p.parts}
    return path


def verify_file(path, record):
    if path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
        raise ValueError(f'Unexpected sealed input bytes for {path.name}')
    return path


def bind_inputs(input_root, scratch, blind, curated):
    import csv

    import pyarrow.parquet as pq

    path = retrieve(input_root, BLIND_SEAL, blind['ref'])
    b = json.loads(path.read_bytes())
    if (digest(path) != blind['seal_sha256'] or b['status'] != 'sealed' or b['mode'] != 'blind'
            or b['labels_exported'] is not False or b['competition_submission'] is not False
            or b['new_model_requests'] != 0 or (b['cases'], b['scans']) != (CASES, SCANS)
            or any(b[key] != blind[key] for key in ('roster_sha256', 'scans_sha256', 'outputs'))
            or set(b['outputs']) != {'test.parquet', 'sample_submission.csv'}):
        raise ValueError('The original anonymous measured-panel seal differs')
    test, sample = (verify_file(path.with_name(name), b['outputs'][name])
                    for name in ('test.parquet', 'sample_submission.csv'))
    with sample.open(newline='') as stream:
        reader = csv.DictReader(stream)
        placeholders = list(reader)
        if reader.fieldnames != ['molecule_id', 'smiles'] or any(row['smiles'] != 'CCO' for row in placeholders):
            raise ValueError('No labels can be present in the source sample')
    ids = [row['molecule_id'] for row in placeholders]
    table = pq.read_table(test, columns=['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode'])
    mids, sids = (table[name].to_pylist() for name in ('molecule_id', 'spectrum_id'))
    if (len(ids) != CASES or ids != sorted(set(mids)) or len(mids) != SCANS or len(set(sids)) != SCANS
            or sha256(''.join(mid + '\n' for mid in ids).encode()).hexdigest() != b['roster_sha256']
            or sha256(''.join(f'{mid}/{sid}\n' for mid, sid in zip(mids, sids, strict=True)).encode()).hexdigest()
            != b['scans_sha256'] or set(table['adduct'].to_pylist()) != {'[M+H]+'}
            or set(table['ionization_mode'].to_pylist()) != {'positive'}):
        raise ValueError('Expected the exact protonated 512/988 measured roster')

    path = retrieve(input_root, 'curation_manifest.json', curated['ref'])
    c = json.loads(path.read_bytes())
    if (digest(path) != curated['seal_sha256'] or c['status'] != 'sealed' or c['labels_exported'] is not False
            or c['competition_submission'] is not False or c['blind_ref'] != blind['ref']
            or c['blind_seal_sha256'] != blind['seal_sha256'] or (c['cases'], c['scans']) != (CASES, SCANS)
            or c['roster_sha256'] != b['roster_sha256'] or c['scans_sha256'] != b['scans_sha256']):
        raise ValueError('The curated reference bank must be bound to the exact blind panel')
    train, structures = (verify_file(path.with_name(name), c['files'][name])
                         for name in ('train.parquet', 'structure_candidates.parquet'))
    blocked = ('native_head_training_labels.json', 'native_head_fit_labels.json', 'native_head_validation_labels.json')
    if ({p.resolve() for p in input_root.rglob('train.parquet')} != {train.resolve()}
            or any(any(input_root.rglob(name)) for name in blocked)):
        raise ValueError('Only the curator spectral parquet can be mounted as training data')
    if pq.read_schema(structures).names != ['inchikey14', 'normalized_smiles']:
        raise ValueError('The Engine2 structure catalogue must have no acquisition or query mapping')
    panel = scratch / 'panel'
    panel.mkdir()
    for source in (train, test, sample):
        (panel / source.name).symlink_to(source)
    return panel, structures, ids, c


def collect(scope, ids):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    base, second = scope['BASE'], scope['ENG']
    if scope['n_err'] or set(base) != set(ids) or not second or not set(second) <= set(ids):
        raise ValueError('Authored Main engine failed or returned the wrong query population')
    rows, requests = {}, {}
    for mid in ids:
        smi, _, lib, scs, _ = base[mid]
        other = second.get(mid, {'smiles': [], 'keys': []})
        if len(smi) != len(scs) or len(other['smiles']) != len(other['keys']):
            raise ValueError(f'Main branch score/ordering count differs for {mid}')
        first = [s for s in smi[:25] if s and s != 'CCO']
        fused, keys, rrf = scope['fuse2'](first, other['smiles'], other['keys'])
        order = fused[:25]
        scores1 = dict(zip(smi, scs, strict=True))
        ranks1 = {s: i for i, s in enumerate(smi, 1)}
        ranks2 = {s: i for i, s in enumerate(other['smiles'], 1)}
        candidates = []
        for s, key, rs in zip(order, keys[:25], rrf[:25], strict=True):
            mol = Chem.MolFromSmiles(s)
            score = scores1.get(s)
            if mol is None or not isfinite(rs):
                raise ValueError(f'The source fusion yielded an invalid candidate for {mid}')
            candidates.append(dict(smiles=s, formula=CalcMolFormula(mol), key=key, rrf_score=rs,
                                   engine1_rank=ranks1.get(s), engine2_rank=ranks2.get(s),
                                   engine1_score=float(score) if score is not None and isfinite(score) else None,
                                   physical_requested=False, ice=None, gl=None))
        if len(set(order)) != len(order):
            raise ValueError(f'Duplicate literal from exact source fusion for {mid}')
        rows[mid] = dict(main=order, engine1=list(smi), engine2=list(other['smiles']),
                         library_similarity=float(lib) if isfinite(lib) else None,
                         candidates=candidates, requested=False, measured_scans_accepted=0,
                         accepted_spectra_sha256=None, accepted_request_row_sha256=None)
        if order:
            requests[mid] = order[:5]
    return rows, requests


def capture_main(scratch, panel, structures, ids, blocks):
    import os

    scope = dict(__name__='__main__', COMP=str(panel))
    os.environ['NATIVE_HEAD_MAIN_PANEL'] = str(panel)
    os.environ['NATIVE_HEAD_STRUCTURE_CATALOGUE'] = str(structures)
    for index, source in blocks:
        stage_started = monotonic()
        print(f'Native Main authored cell {index} start', flush=True)
        os.chdir(scratch)
        exec(compile(source, f'native-main-authored-{index}', 'exec'), scope)
        if index == 26:
            pool = Path(scope['POOL_DIR'])
            if {name: digest(pool / name) for name in POOL_FILES} != POOL_FILES:
                raise ValueError('The exact authored Engine1 pool and SID alignment changed')
        if index == 32 and not scope['ENG']:
            raise ValueError('Authored Engine2 failed on the curated reference source')
        print(f'Native Main authored cell {index} in {monotonic() - stage_started:.1f}s', flush=True)
    rows, requests = collect(scope, ids)
    return scope, rows, requests


def run(inputs, out, blind, curated, blocks, provenance, seconds):
    import gc
    import os
    from tempfile import TemporaryDirectory

    out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    with TemporaryDirectory(prefix='native-head-main-') as folder:
        scratch = Path(folder)
        panel, structs, ids, manifest = bind_inputs(inputs, scratch, blind, curated)
        scope, rows, requests = capture_main(scratch, panel, structs, ids, blocks)
        for key in ('V', 'E', 'L', 'P', 'tfp', 'bank', 'RK', 'RK_B'):
            scope.pop(key, None)
        gc.collect()
        scope['torch'].cuda.empty_cache()
        test = panel / 'test.parquet'
        packages = mounted_models(inputs)
        ice = original_helper(packages['ice'], 'ice')
        plan, accepted, scans = request_rows(test, requests, ice, scratch)
        if not accepted:
            raise ValueError('The native protonated spectra produced no accepted physical request')
        scope['_claw_preseed_site'](str(packages['ice']), str(scratch / 'ice_site'))
        scores, models = run_depth_models(plan, work=scratch, inputs=inputs, deadline=start + seconds,
                                          spectral_array_bytes=spectral_array_bytes)
        for mid, item in accepted.items():
            targets = set(item['cands'])
            row = rows[mid]
            row.update(requested=True, measured_scans_accepted=len(item['spectra']), accepted_spectra_sha256=scans[mid],
                       accepted_request_row_sha256=sha256(json.dumps(item).encode()).hexdigest())
            for candidate in row['candidates']:
                s = candidate['smiles']
                if s in targets:
                    candidate.update(physical_requested=True, ice=scores['ice'][mid][s], gl=scores['gl'][mid][s])
        os.chdir(out)
        native = out / PHYSICAL_DIR
        native.mkdir()
        artifacts = {}
        for kind in ('ice', 'gl'):
            for suffix in ('_in.json', '_out.json', '_out.json.meta.json'):
                name = kind + suffix
                src = scratch / 'c34_depth_forward' / f'{kind}_work' / name
                relative = f'{PHYSICAL_DIR}/{name}'
                shutil.copyfile(src, out / relative)
                artifacts[relative] = digest(out / relative)
        write_json(out / ROWS, rows)
        artifacts[ROWS] = digest(out / ROWS)
    coverage = dict(engine1=sum(bool(row['engine1']) for row in rows.values()),
                    engine2=sum(bool(row['engine2']) for row in rows.values()),
                    fused=sum(bool(row['main']) for row in rows.values()), requested=len(accepted),
                    matched_head_pairs=sum(sum(c['ice'] is not None and c['gl'] is not None
                                               for c in row['candidates']) for row in rows.values()))
    seal = dict(status='sealed', cases=CASES, scans=SCANS, competition_submission=False,
                labels_exported=False, label_mounts=[], scope=STUDY,
                blind={k: v for k, v in blind.items() if k != 'outputs'}, curated=curated,
                curated_files={key: manifest['files'][key] for key in ('train.parquet', 'structure_candidates.parquet')},
                artifacts=artifacts, coverage=coverage, models=models,
                provenance=provenance, duration_s=round(monotonic() - start, 2))
    write_json(out / SEAL, seal)
    print(json.dumps(dict(status='sealed', coverage=coverage, duration_s=seal['duration_s'])), flush=True)


def exact(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'Unexpected authored block at {before[:75]}')
    return source.replace(before, after, 1)


def definition(source, name):
    node, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    return ast.get_source_segment(source, node)


def authored(base):
    source, meta = ((base / name).read_bytes() for name in ('experiment.ipynb', 'kernel-metadata.json'))
    if (sha256(source).hexdigest(), sha256(meta).hexdigest()) != (V4_SOURCE_SHA, V4_META_SHA):
        raise ValueError('Expected the exact sealed v4 source')
    bundle = ''.join(json.loads(source)['cells'][4]['source'])
    archived = base64.b64decode(archived_literal(bundle, 'FROZEN_B64')[1], validate=True)
    if sha256(archived).hexdigest() != INNER_SHA or archived_literal(bundle, 'FROZEN_SHA256')[1] != INNER_SHA:
        raise ValueError('The bundled native engine changed')
    cells = json.loads(archived)['cells']
    s = {i: ''.join(cells[i]['source']) for i in SELECTED}
    pins = {i: sha256(code.encode()).hexdigest() for i, code in s.items()}
    s[26] = exact(s[26], "COMP = os.path.dirname(find('test.parquet'))", "COMP = os.environ['NATIVE_HEAD_MAIN_PANEL']")
    s[27] = exact(s[27], "'/kaggle/working/v43_v4code'", "str(Path('v43_v4code').resolve())")
    lines = s[32].splitlines(keepends=True)
    node, = [n for n in ast.parse(s[32]).body if isinstance(n, ast.Assign) and
             isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'ENG_FILES']
    parts = ast.literal_eval(node.value)
    parts['casmi_engine.py'] = exact(parts['casmi_engine.py'], '    POOL = build_pool(L, workers)', '''
    structure_table = pq.read_table(os.environ['NATIVE_HEAD_STRUCTURE_CATALOGUE'],
                                    columns=['inchikey14', 'normalized_smiles'])
    POOL = build_pool({'ik': structure_table['inchikey14'].to_pylist(),
                       'smi': structure_table['normalized_smiles'].to_pylist()}, workers)
    del structure_table'''.lstrip('\n'))
    for name, value in parts.items():
        compile(value, name, 'exec')
    lines[node.lineno - 1:node.end_lineno] = [f'ENG_FILES = {parts!r}\n']
    s[32] = exact(''.join(lines), "ENG_DIR = '/kaggle/working/eng'", "ENG_DIR = os.path.abspath('eng')")
    target = "'/kaggle/working/eng_lists.json'"
    if s[32].count(target) != 2:
        raise ValueError('The original Engine2 output path changed')
    s[32] = s[32].replace(target, "os.path.abspath('eng_lists.json')")
    setup = s[36].split('"""Notebook-embedded, trained-SID-only extension.', 1)[0]
    setup += '\n\n'.join(definition(s[36], name) for name in ('_external_reference_library', '_external_reference_engine'))
    s[36] = setup + "\n_EXTERNAL_REFERENCE_STATE = dict(path=None, error='Only curated spectral references')\n"
    s[36] += "\nimport casmi\nsys.path.insert(1, os.path.join(V4CODE, 'fe_v4'))\n"
    s[41] = definition(s[41], '_claw_preseed_site')
    weights = s[45].splitlines()[0]
    if weights != 'ALPHA, KRR = 0.6, 3.0':
        raise ValueError('Original C45 fusion weights changed')
    s[45] = weights + '\n\n' + definition(s[45], 'fuse2')
    blocks = [(i, s[i]) for i in SELECTED]
    for index, code in blocks:
        compile(code, f'authored-main-{index}', 'exec')
    return blocks, json.loads(meta), dict(v4_source_sha256=V4_SOURCE_SHA, inner_sha256=INNER_SHA,
                                        original_cells_sha256=pins,
                                        staged_cells_sha256={i: sha256(code.encode()).hexdigest() for i, code in blocks})


def build(out, receipt_path=CURATED, base=BASE):
    from v80_depth_forward import MODEL_PINS

    roster = json.loads(ROSTER.read_bytes())
    if roster['status'] != 'VERIFIED':
        raise ValueError('The anonymous roster receipt has not been verified')
    b = roster['verified']['blind']
    blind = dict(ref=b['ref'], seal_sha256=b['seal_sha256'],
                 **{key: b['seal'][key] for key in ('roster_sha256', 'scans_sha256', 'outputs')},
                 query_sha256=b['seal']['outputs']['test.parquet']['sha256'])
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt['status'] != 'VERIFIED' or receipt['ref'] != CURATED_REF
            or not isinstance(receipt.get('result_sha256'), str) or len(receipt['result_sha256']) != 64
            or receipt['result']['labels_exported'] is not False
            or receipt['result']['roster_sha256'] != blind['roster_sha256']
            or receipt['result']['scans_sha256'] != blind['scans_sha256']):
        raise ValueError('A verified exact-version safe reference curator receipt is required')
    curated = dict(ref=receipt['ref'], seal_sha256=receipt['result_sha256'])
    blocks, metadata, provenance = authored(base)
    provenance.update(datasets=DATASETS, native_models=MODEL_PINS)
    worker = exact((HERE / 'v80_depth_forward.py').read_text(),
                   'from v80_depth_apply import finite_score',
                   'from math import isfinite\n\n\ndef finite_score(value):\n'
                   '    return type(value) in (int, float) and isfinite(value)')
    compile(worker, 'native_main_worker.py', 'exec')
    own = Path(__file__)
    definitions = ('digest', 'retrieve', 'verify_file', 'bind_inputs', 'collect', 'capture_main', 'run')
    declarations = ('CASES', 'SCANS', 'ROWS', 'SEAL', 'PHYSICAL_DIR', 'BLIND_SEAL', 'POOL_FILES', 'STUDY')
    body = '\n\n'.join((
        'import json, shutil, sys\nfrom hashlib import file_digest, sha256\nfrom math import isfinite\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic',
        '\n'.join(f'{name} = {globals()[name]!r}' for name in declarations),
        functions(own, definitions),
        functions(HERE / 'native_head_c34_c41.py', ('request_rows',)),
        functions(HERE.parent / 'virtual_np' / 'c39_request_cache.py', ('write_json',)),
        functions(HERE.parent / 'virtual_np' / 'build_mb110_fr_rank5_run.py', ('original_helper',)),
        functions(HERE.parent / 'virtual_np' / 'build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
        'with TemporaryDirectory(prefix="native-main-worker-") as directory:\n'
        f'    Path(directory, "native_main_worker.py").write_text({worker!r})\n'
        '    sys.path.insert(0, directory)\n'
        '    from native_main_worker import mounted_models, run_depth_models\n'
        f'    run(Path("/kaggle/input"), Path("/kaggle/working"), {blind!r}, {curated!r}, '
        f'{blocks!r}, {provenance!r}, {8 * 3600})\n',
    ))
    compile(body, SLUG, 'exec')
    if len(body.encode()) >= 1_000_000:
        raise ValueError('The staged script exceeds the Kaggle source size limit')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(body)
    options = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                   is_private=True, enable_gpu=True, enable_internet=False, enable_tpu=False,
                   dataset_sources=list(DATASETS), competition_sources=[], kernel_sources=[blind['ref'], curated['ref']],
                   model_sources=[], machine_shape='NvidiaTeslaT4', docker_image=metadata['docker_image'])
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(options, indent=2) + '\n')
    return dict(ref=options['id'] + '/1', kernel_sources=options['kernel_sources'], manifests=[blind, curated],
                runtime_sha256=digest(out / 'run.py'), metadata_sha256=digest(meta), outputs=[ROWS, SEAL, PHYSICAL_DIR])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--receipt-path', type=Path, default=CURATED)
    cli.add_argument('--base', type=Path, default=BASE)
    print(json.dumps(build(**vars(cli.parse_args()))))
