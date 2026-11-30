"""Build private NP60 UNIQ replay and independent scoring workers."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib

from npx_cascade_build import extract_author
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
TEMP = Path('/private/tmp')
SLUG = 'enveda-075-np60-uniq-cascade'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'


def parse_cells(book, wanted, nodes):
    source = ''.join(book['cells'][wanted]['source'])
    refs = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in nodes:
            refs[node.name] = ast.get_source_segment(source, node)
        elif isinstance(node, ast.Assign):
            for t in (n for target in node.targets for n in ast.walk(target)):
                if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store) and t.id in nodes:
                    refs[t.id] = ast.get_source_segment(source, node)
    return refs


def digest(data):
    return sha256(data).hexdigest()


def read(stem):
    return json.loads((REFS / f'075-{stem}-2026-11-28.json').read_bytes())


def source_assets(gpu):
    p = TEMP / 'enveda-075-0511-np60-native-top5/experiment.ipynb'
    data = p.read_bytes()
    if digest(data) != gpu['gpu_notebook_sha256']:
        raise ValueError('The actual frozen NP60 pipeline code is different')
    book = json.loads(data)
    b = parse_cells(book, 1, {'_four_blobs'})['_four_blobs']
    blobs = ast.literal_eval(ast.parse(b).body[0].value)
    files = {}
    for name in ('test.parquet', 'mask.json', 'four_reference_mask.py'):
        text, pin = blobs[name]
        materialized = zlib.decompress(base64.b85decode(text))
        if digest(materialized) != pin:
            raise ValueError('Anonymous panel and reference mask bytes differ')
        files[name] = materialized
    raw = files['four_reference_mask.py']
    old = b"PANEL = Path('/tmp/four_arm_comp')"
    if raw.count(old) != 1:
        raise ValueError('Original holdout mask path assignment changed')
    files['four_reference_mask.py'] = raw.replace(old, b'PANEL = Path(__file__).parent')
    uniq_names = {'_uniq_vec','_uniq_cos','_uniq_keys','_uniq_queries','_uniq_references','_uniq_evidence','uniq_resolve',
                  '_UNIQ_TAU_OWN','_UNIQ_DELTA','_UNIQ_SINK','_UNIQ_TAU_SINK','_UNIQ_DELTA_SINK','_UNIQ_ROUNDS','_UNIQ_DELTA_FP'}
    npx_names = {'npx_featurizer','npx_reorder','_NPX_LAM','_NPX_RANK1','_NPX_LEAD_MAX'}
    uniq, npx = parse_cells(book, 20, uniq_names), parse_cells(book, 21, npx_names)
    if set(uniq) != uniq_names or set(npx) != npx_names or ast.literal_eval(ast.parse(uniq['_UNIQ_DELTA_FP']).body[0].value) != 0.0:
        raise ValueError('Original published UNIQ/NPX rules changed')
    files['author_uniq.py'] = '\n\n'.join([*uniq.values(), *npx.values()]).encode()
    return files


def build(out, seal_sha=None, prediction_version=1):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    gpu = read('0511-np60-native-top5')
    trace = read('np60-real-stage-replay')['result']['blind']
    cascade = read('np60-npx-cascade')['blind']
    label_sha = gpu['result']['labels_sha256']
    labels = TEMP / 'enveda-075-retrieval-pilot-panel/private/labels.parquet'
    pins = {**gpu['gpu_receipt']['hashes'], **trace['source_files'], **cascade['input_sha256'],
            'np60_koushik_seal.json': gpu['result']['seal_sha256'],
            'uniq_audit.json': '3e9dd8c3342ada02bcdde87945ee319d89fa67430e3d0411c610bdd93932d4b1',
            'uniq_fp_out.json': 'f4956ab63bdbfc03f5989a0481deea354f87c385dc85963743ddf0191a74fea2',
            'uniq_fp_request.json': '40324a85c721ec6302a4ecf499802f19f8f989296bbdc7d84f3eec71186aee1c',
            'npx_audit.json': 'cf4cbf2e042af94b43742dab7f88b15f89049dd16445dbf278d474748c80123a'}
    required = ('submission_pre_uniq.csv','submission_pre_npx.csv','submission_pre_e180x.csv','submission_before_vt.csv',
                'koushik_stock.csv','submission_pre_apex_extlib.csv','e180x_audit.json','vt_lists.json',
                'frozen_candidate_evidence.parquet','pc_lists.json','e004_candidate_inputs.json')
    if gpu['gpu_status'] != 'COMPLETE' or any(len(pins.get(n, '')) != 64 for n in required):
        raise ValueError('The frozen input roster lacks an original cascade stage')
    pins = {name: pins[name] for name in (*required, 'np60_koushik_seal.json', 'uniq_audit.json', 'uniq_fp_out.json',
                                         'uniq_fp_request.json', 'npx_audit.json')}
    h = functions(HERE / 'npx_head_protection.py', ['dump', 'mounted', 'payload', 'rankings', 'summary'])
    parts = {'npx_helpers.py': ('from collections import defaultdict\nfrom hashlib import sha256\nfrom pathlib import Path\n'
                               'from io import StringIO\nimport csv,json\n' + h).encode(),
             'c39_request_cache.py': (FRONTIER / 'virtual_np/c39_request_cache.py').read_bytes(),
             'uniq_cascade.py': (HERE / 'uniq_cascade.py').read_bytes()}
    sources = [f'jiyujia/{SLUG}/{prediction_version}'] if seal_sha else [gpu['gpu_notebook'], 'jiyujia/enveda-075-np-recall-reseal/2']
    datasets = [common['WHEEL']]
    competition = []
    if seal_sha:
        raw_labels = labels.read_bytes()
        if digest(raw_labels) != label_sha:
            raise ValueError('Separate NP60 score labels changed')
        parts.update({'labels.parquet': raw_labels,
                      'controls.json': json.dumps({r['molecule_id']: r['stock'] for r in gpu['result']['per_query']}).encode()})
        import_line = 'from uniq_cascade import grade'
        call = f'grade(tmp,{SLUG!r},{seal_sha!r},{label_sha!r})'
        slug = SLUG + '-score'
    else:
        assets = source_assets(gpu)
        query_sha = gpu['gpu_receipt']['queries_sha256']
        if digest(assets['test.parquet']) != query_sha:
            raise ValueError('Wrong anonymous query spectra')
        author = TEMP / 'enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb'
        parts.update(assets)
        parts['author_cascade.py'] = extract_author(author)
        parts['npx_cascade.py'] = (HERE / 'npx_cascade.py').read_bytes()
        datasets += ['dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
                     'dmitriigluzdov/casmi26-natural-product-knowledge-table/10',
                     'dmitriigluzdov/casmi26-natural-product-panel-benchmark']
        competition.append(COMP)
        source = dict(upstream_gpu=gpu['gpu_notebook'], upstream_gpu_code_sha256=gpu['gpu_notebook_sha256'], query_sha256=query_sha,
                      score_policy='Disable only the no-usable-library fingerprint branch (zero published margin) or skip all UNIQ. No labels or new model fits.')
        import_line = 'from uniq_cascade import predict'
        call = f'predict(tmp,{pins!r},{source!r})'
        slug = SLUG
    for name, contents in parts.items():
        if name.endswith('.py'):
            compile(contents, name, 'exec')
    blobs = {n: common['pack'](raw) for n, raw in parts.items()}
    program = f'''import base64,hashlib,subprocess,sys,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='np60-uniq-cascade-') as directory:
    tmp=Path(directory)
    for name,(text,pin) in {blobs!r}.items():
        raw=zlib.decompress(base64.b64decode(text))
        if hashlib.sha256(raw).hexdigest()!=pin: raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
    {import_line}
    {call}
'''
    compile(program, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(program)
    opts = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                enable_gpu=False, enable_internet=False, is_private=True, docker_image=common['IMAGE'],
                kernel_sources=sources, dataset_sources=datasets, competition_sources=competition)
    (out / 'kernel-metadata.json').write_text(json.dumps(opts, indent=2) + '\n')
    return digest(program.encode())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--seal-sha')
    cli.add_argument('--prediction-version', type=int, default=1)
    print(build(**vars(cli.parse_args())))
