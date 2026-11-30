"""Package the three-scan extension or an independently sealed Kaggle CPU grade."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = ROOT / 'artifacts/075-frontier/whuf-four'
OWNER = 'zhuating'
SMOKE_SLUG = 'enveda-075-msflow-whuf-cpu'
EXT_SLUG = 'enveda-075-msflow-whuf-extension-cpu'
SMOKE_QUERY = 'q_7679605232a8f83b722113e5'
LABEL_SHA = '231c41f225a92d7b48ffdd214e97e043f7210c7059b308fe59aaf66cd79bad14'
MARLIN_GPU_SEAL = '8f2077d0cb7aee531966f88ba1dbf3d0fd458f1cc786f57e402a45527c7ffbae'
V4_SOURCE = 'a9f6f30fc46d024c3b6e85273823e3ba64d3f698120e2e10db98468a17f71742'
BLIND_PINS = {
    'spectra_sha256': 'e35f07323544e2432fb9ca3af69ff060d3b820a862f813d881a8c3196818bf30',
    'formula_ranks_sha256': 'e468042df75bb9567dbdcc3006309ba7e2cc6838aa7990c4142aebf56cca85e2',
    'formula_seal_sha256': 'c322aa7d7852c81669b9102e2e802244113071e67f1833289294f828b4ebf29e',
}
SMOKE_PINS = {
    'readiness.json': 'bfafc16d4c7060c9861b084d4ea0c0e7fb8acf78028a3e15210dbfb3f2ecdda6',
    'blind_input.json': 'f74d7e4e845b494a341eff13aef274d811d211b0f9644fcca44e21c35a3eb922',
    'blind_predictions.json': '3eb8231c71f1d71d1a8219e996ea261f378b9d0fc1c8220f03137fa55eab3745',
}


def verified(path, pin):
    content = path.read_bytes()
    if sha256(content).hexdigest() != pin:
        raise ValueError(f'Unexpected content for {path.name}')
    return content


def prepare_blind():
    blind = ARTIFACTS / 'blind'
    spectra = json.loads(verified(blind / 'anonymous_spectra.json', BLIND_PINS['spectra_sha256']))
    ranks = json.loads(verified(blind / 'formula_ranks.json', BLIND_PINS['formula_ranks_sha256']))
    seal = json.loads(verified(blind / 'formula_seal.json', BLIND_PINS['formula_seal_sha256']))
    if len(spectra) != 4 or set(ranks) != {scan['query_id'] for scan in spectra}:
        raise ValueError('Changed spectrum roster')
    if (seal['input_sha256'] != BLIND_PINS['spectra_sha256'] or seal['ranks_sha256'] != BLIND_PINS['formula_ranks_sha256'] or
            min(spectra, key=lambda scan: (len(scan['peaks']), scan['query_id']))['query_id'] != SMOKE_QUERY):
        raise ValueError('Changed original smoke selection or formula parent')
    cases = []
    for scan in sorted(spectra, key=lambda row: row['query_id']):
        query = scan['query_id']
        if query == SMOKE_QUERY:
            continue
        if scan['ion_type'] != '[M+H]+' or len(seal['scan_counts'][query]) != 1 or seal['scan_counts'][query][0]['scan_id'] != scan['scan_id']:
            raise ValueError('Expected one protonated MS/MS spectrum per anonymous query')
        formula, = (row['formula'] for row in ranks[query] if row['rank'] == 1)
        cases.append(dict(spectrum=scan, formula_rank=1, formula=formula))
    return dict(source=dict(**BLIND_PINS, smoke_query_excluded=SMOKE_QUERY, v4_driver_sha256=V4_SOURCE), cases=cases)


def comparisons_for(labels):
    official = json.loads(verified(ARTIFACTS / 'blind/whuf_gpu_seal.json', MARLIN_GPU_SEAL))
    attached = json.loads((ROOT / 'data/references/075-whuf-marlin-four-paired-2026-11-28.json').read_bytes())
    comparators = {}
    for row in attached['receipt']['per_query']:
        q = row['query_id']
        prior = official['cases'][q]
        if (attached['status'] == 'SCORED' and row['arm'] == 'baseline' and
                labels[q]['anonymous_scan'] == prior['scan_id'] and labels[q]['source_scan'] == row['source_scan']):
            comparators[q] = [dict(method='MARLIN', arm='baseline', scan=prior['scan_id'],
                                   blind_formula=prior['blind_formula'], candidates=row['unique_accepted'],
                                   score_arm=attached['ref'], rank=row['rank'], draws=prior['draws'],
                                   mass_tolerance_ppm=10)]
    if set(comparators) != labels.keys():
        raise ValueError('Matched MARLIN comparator is incomplete')
    return comparators


def score_source(extension_pin):
    # Labels enter only the scorer. The source of the contest identity function is preserved exactly.
    label_text = verified(ARTIFACTS / 'scoring/separate_scoring_labels.json', LABEL_SHA).decode()
    labels = json.loads(label_text)
    identity = (HERE.parent / 'virtual_np/c39_request_cache.py').read_text()
    node, = (item for item in ast.parse(identity).body if isinstance(item, ast.FunctionDef) and item.name == 'identity_function')
    constants = dict(LABEL_SHA=LABEL_SHA, SMOKE_SLUG=SMOKE_SLUG, EXT_SLUG=EXT_SLUG, SMOKE_QUERY=SMOKE_QUERY,
                     BLIND_PINS=BLIND_PINS, SMOKE_PINS=SMOKE_PINS)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    local = (HERE / 'score_whuf_cpu.py').read_text()
    runtime = ('\nimport subprocess,sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
               "inputs=Path('/kaggle/input')\n" + common['METRIC_BOOTSTRAP'] + '\n' + ast.get_source_segment(identity, node) + '\n')
    inline = '\n'.join(f'{key}={val!r}' for key, val in constants.items())
    source = local + runtime + inline + f'\nmain({label_text!r}, {comparisons_for(labels)!r}, {extension_pin!r})\n'
    return source, common


def build(stage, out, extension_pin=None, extension_version=1):
    if stage == 'predict':
        driver = verified(HERE / 'run_whuf_cpu.py', V4_SOURCE).decode()
        source = driver + '\n' + (HERE / 'run_whuf_extensions.py').read_text()
        compressed = base64.b64encode(zlib.compress(json.dumps(prepare_blind(), separators=(',', ':')).encode(), 9)).decode()
        source += f'\nimport base64,zlib\nrun_extensions(json.loads(zlib.decompress(base64.b64decode({compressed!r}))))\n'
        name, parents, image, datasets = EXT_SLUG, [], {}, []
    else:
        combined = stage == 'cohort-score'
        if combined and (not extension_pin or len(extension_pin) != 64):
            raise ValueError('Pin the successful anonymous extension seal before combining')
        source, common = score_source(extension_pin if combined else None)
        name = EXT_SLUG + '-score' if combined else SMOKE_SLUG + '-score'
        parents = [f'{OWNER}/{SMOKE_SLUG}/4']
        if combined:
            parents.append(f'{OWNER}/{EXT_SLUG}/{extension_version}')
        image, datasets = dict(docker_image=common['IMAGE']), [common['WHEEL'] + '/1']
    compile(source, name, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'{OWNER}/{name}', title=name, language='python', code_file='run.py', kernel_type='script',
                    is_private=True, enable_internet=stage == 'predict', enable_gpu=False, competition_sources=[],
                    dataset_sources=datasets, kernel_sources=parents, **image)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(name, sha256(source.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'smoke-score', 'cohort-score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--extension-pin')
    cli.add_argument('--extension-version', type=int, default=1)
    build(**vars(cli.parse_args()))
