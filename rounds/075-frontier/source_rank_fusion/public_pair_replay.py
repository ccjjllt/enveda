"""Compare two archived public-pipeline slates on the same external queries."""

import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
TEMP = Path('/private/tmp')
SLUG = 'enveda-075-public-pair-replay'
SEAL = 'public_pair_blind_seal.json'
PREDICTIONS = 'public_pair_predictions.json'
RESULT = 'public_pair_result.json'
ROWS = 'public_pair_rows.csv'
ARMS = ('koushik', 'comparison', 'protected_tail', 'protected_top5_rrf')
NP_REFERENCE = 'jiyujia/enveda-075-np-recall-reseal/2'
NP_ARCHIVE = '05509b32cfb9bcbe8ab563244f91c97e89f878eba3cc40263e3f48fd4a1f372d'
NP_QUERIES = '2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4'
MB_REFERENCE = 'jiyujia/enveda-075b-massbank-pipeline/1'
MB_BASE = 'a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1'
MB_SOURCE = 'bfcaed3c16beab294215fac37f50754ce1187f4e64cec1da634bb3dbe9b75c0c'
SCOPE = {
    'NP60': 'Same 98 spectra, source and scaffold masked native reference. Pablo v29-derived base with a repaired NPX/E180X tail replay.',
    'MB110': 'Historical 110-ID pipeline stock paired with Koushik stock. Upstream implementation and reference masks may differ, so this is a sensitivity cohort.',
}


def source_audit():
    from base64 import b64decode

    paths = (TEMP / 'enveda-public-0506-pablo-v29/source.ipynb',
             TEMP / 'enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb')
    keys = {'FROZEN_SHA256', 'FROZEN_B64', 'MODEL_PINS', 'MODULE_SHA256'}
    expected = ('a183882abe0b131581109455e1b704ec6d93f27fb99e7b5c2f07d40063e9c5af',
                '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e')
    records = []
    for path, cell, pin in zip(paths, (10, 4), expected, strict=True):
        data = path.read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError('The exact public notebook source changed')
        code = ''.join(json.loads(data)['cells'][cell]['source'])
        extracted = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(code).body
                     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in keys}
        if sha256(b64decode(extracted.pop('FROZEN_B64'))).hexdigest() != extracted['FROZEN_SHA256']:
            raise ValueError('The embedded upstream notebook differs from its declared digest')
        records.append(extracted)
    if records[0] != records[1]:
        raise ValueError('The two public notebooks have different core sources or model pins')
    return dict(author_notebooks=['pablodiegoo/enveda-casmi26-starter-notebook/29', 'koushikrudra/lb-0-511-casmi-v80/1'],
                author_source_sha256=list(expected), shared_core_sha256=records[0]['FROZEN_SHA256'],
                shared_modules=records[0]['MODULE_SHA256'], shared_model_files=records[0]['MODEL_PINS'])


def pinned(raw, expected):
    if sha256(raw).hexdigest() != expected:
        raise ValueError('Unexpected frozen source hash')
    return raw


def read_slate(raw):
    from io import StringIO

    reader = csv.DictReader(StringIO(raw.decode()))
    if reader.fieldnames != ['molecule_id', 'smiles']:
        raise ValueError('Unexpected slate columns')
    pairs = [(r['molecule_id'], [s.strip() for s in r['smiles'].split(';') if s.strip()]) for r in reader]
    slate = dict(pairs)
    if len(slate) != len(pairs) or any(not 1 <= len(order) <= 25 for order in slate.values()):
        raise ValueError('Unexpected candidate budget or repeated query')
    return slate


def metric_key(identity, smiles):
    key = identity(smiles)
    if key is None:
        raise ValueError('The frozen slate contains an invalid competition identity')
    return json.dumps(key, separators=(',', ':'))


def replay(tmp, out, pins, source):
    from zipfile import ZipFile
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    archive = mounted(NP_REFERENCE.split('/')[1], 'baseline.zip')
    if digest(archive) != NP_ARCHIVE:
        raise ValueError('Pablo-derived NP60 baseline archive changed')
    with ZipFile(archive) as z:
        p = json.loads(z.read('pilot_arm_receipt.json'))
        if (p['source'], p['queries_sha256'], p['molecules'], p['spectra'], p['candidate_slots'], p['arm']) != (
                source['author_notebooks'][0], NP_QUERIES, 60, 98, 25, 'baseline'):
            raise ValueError('Pablo-derived replay has different model provenance or query input')
        p_slate = pinned(z.read('submission.csv'), p['hashes']['submission.csv'])
        p_mask = json.loads(pinned(z.read('four_reference_audit.json'), p['hashes']['four_reference_audit.json']))
    np_ref = pins['NP60']['ref']
    np_seal = mounted(np_ref.split('/')[1], 'np60_koushik_seal.json')
    nk = json.loads(pinned(np_seal.read_bytes(), pins['NP60']['seal']))
    if (nk['status'], nk['queries'], nk['queries_sha256'], nk['reference']) != ('sealed', 60, NP_QUERIES, p_mask):
        raise ValueError('Two NP60 executions differ in blind query input or reference mask')
    nk_slate = pinned(np_seal.with_name('koushik_stock.csv').read_bytes(), nk['hashes']['koushik_stock.csv'])
    mb_k_seal = json.loads(pinned((tmp / 'mb_k_seal.json').read_bytes(), pins['MB110']['seal']))
    if mb_k_seal['status'] != 'sealed' or mb_k_seal['queries'] != 110 or mb_k_seal['queries_sha256'] != pins['MB110']['query']:
        raise ValueError('Koushik MB110 archive changed')
    mb_k_slate = pinned((tmp / 'mb_k_stock.csv').read_bytes(), mb_k_seal['hashes']['koushik_stock.csv'])
    mb_path = mounted(MB_REFERENCE.split('/')[1], 'execution_receipt.json')
    mb_old = json.loads(mb_path.read_bytes())
    if mb_old['source_sha256'] != MB_SOURCE or not mb_old['is_full_run'] or mb_old['processed_molecules'] != 110:
        raise ValueError('Historical blind MB110 execution does not match its receipt')
    mb_old_slate = pinned(mb_path.with_name('submission.csv').read_bytes(), MB_BASE)

    result = {}
    for panel, pair in {'NP60': (nk_slate, p_slate), 'MB110': (mb_k_slate, mb_old_slate)}.items():
        left, right = map(read_slate, pair)
        if left.keys() != right.keys() or len(left) != pins[panel]['cases']:
            raise ValueError('Paired predictions contain different query populations')
        cases = result[panel] = {}
        for q, stock in left.items():
            a = [metric_key(identify, s) for s in stock]
            b = [metric_key(identify, s) for s in right[q]]
            if len(set(a)) != len(a) or len(set(b)) != len(b):
                raise ValueError('Duplicate official identity in a frozen parent slate')
            order = propose(a, b, dict(enumerate(a, 1)), dict(enumerate(b, 1)))
            cases[q] = dict(koushik=a, comparison=b, protected_tail=order['last_five_new'],
                            protected_top5_rrf=order['first_five_locked_rrf'])
    pred = emit(out / PREDICTIONS, result)
    seal = dict(status='sealed', pins=pins, source_provenance=source, scope=SCOPE, prediction_sha256=pred,
                cases={p: len(rows) for p, rows in result.items()}, candidate_cap=25, new_predictor_requests=0,
                np60_same_query_sha256=NP_QUERIES, np60_same_reference_mask=p_mask,
                input_slate_sha256={p: [sha256(raw).hexdigest() for raw in pair] for p, pair in {
                    'NP60': (nk_slate, p_slate), 'MB110': (mb_k_slate, mb_old_slate)}.items()},
                policy='Primary protected_tail preserves Koushik ranks 1–20 and spends at most five existing slots on fresh comparison identities. The exploratory equal k=2 RRF keeps ranks 1–5; both reuse one shared upstream model family.')
    emit(out / SEAL, seal)


def summary(rows):
    sizes = len(rows)
    if not sizes:
        return {}
    metrics = {}
    for arm in ARMS:
        entry = dict(mrr25=sum(1 / r[arm] for r in rows if r[arm]) / sizes,
                     delta_mrr25=sum(r[arm + '_delta_rr'] for r in rows) / sizes,
                     interval=paired_scaffold_interval(rows, arm),
                     same_order=sum(not r[arm + '_changed'] for r in rows))
        for k in (1, 5, 25):
            old = {r['molecule_id'] for r in rows if 0 < r['koushik'] <= k}
            new = {r['molecule_id'] for r in rows if 0 < r[arm] <= k}
            entry[f'top{k}'] = dict(count=len(new), gained=len(new - old), lost=len(old - new))
        metrics[arm] = entry
    return dict(cases=sizes, arms=metrics, same_head=sum(r['same_head'] for r in rows),
                same_members=sum(r['same_members'] for r in rows),
                mean_shared_candidates=sum(r['shared'] for r in rows)/sizes,
                union_top25=sum(bool(r['koushik'] or r['comparison']) for r in rows),
                oracle_mrr25=sum(max(1/r['koushik'] if r['koushik'] else 0.,
                                       1/r['comparison'] if r['comparison'] else 0.) for r in rows)/sizes)


def grade(tmp, out, parent, seal_sha, hashes):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    seal_path = mounted(parent.split('/')[1], SEAL)
    seal = json.loads(pinned(seal_path.read_bytes(), seal_sha))
    if seal['status'] != 'sealed' or seal['cases'] != {'NP60': 60, 'MB110': 110}:
        raise ValueError('Prediction did not seal both full panels')
    data = json.loads(pinned(seal_path.with_name(PREDICTIONS).read_bytes(), seal['prediction_sha256']))
    controls = json.loads(pinned((tmp / 'controls.json').read_bytes(), hashes['controls']))
    rows, panels, scaffolds, keys = [], {}, {}, {}
    for panel, cases in data.items():
        labels_path = tmp / (panel + '.parquet')
        if digest(labels_path) != hashes[panel]:
            raise ValueError('Unexpected held-out label archive')
        y = pq.read_table(labels_path, columns=['molecule_id','truth_key','truth_smiles','source','scaffold']).to_pylist()
        if len(y) != len(cases) or {r['molecule_id'] for r in y} != cases.keys():
            raise ValueError('Blind query roster differs from score roster')
        cohort = []
        scaffolds[panel] = {r['scaffold'] for r in y if r['scaffold']}
        keys[panel] = {r['truth_key'] for r in y}
        for label in y:
            q = label['molecule_id']
            truth = metric_key(identify, label['truth_smiles'])
            if json.loads(truth)[0] != label['truth_key']:
                raise ValueError('Official normalized label differs from its recorded key')
            by_arm = cases[q]
            a, b = by_arm['koushik'], by_arm['comparison']
            row = dict(panel=panel, molecule_id=q, source=label['source'], scaffold=label['scaffold'] or '__acyclic__',
                       same_head=a[0] == b[0], same_members=set(a) == set(b), shared=len(set(a) & set(b)),
                       koushik_slots=len(a), comparison_slots=len(b))
            rank = {arm: order.index(truth) + 1 if truth in order else 0 for arm, order in by_arm.items()}
            if [rank['koushik'], rank['comparison']] != controls[panel][q]:
                raise ValueError('Baseline true rank does not reproduce the independent prior score: ' + q)
            row.update(rank)
            for arm, order in by_arm.items():
                row[arm + '_delta_rr'] = (1 / rank[arm] if rank[arm] else 0.) - (1 / rank['koushik'] if rank['koushik'] else 0.)
                row[arm + '_changed'] = order != a
            cohort.append(row)
        rows.extend(cohort)
        panels[panel] = dict(overall=summary(cohort),
                             by_source={s: summary([r for r in cohort if r['source'] == s]) for s in sorted({r['source'] for r in cohort})},
                             on_disagreeing_heads=summary([r for r in cohort if not r['same_head']]),
                             scope=SCOPE[panel])
    p = out / ROWS
    with p.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(status='scored', panels=panels, prediction_seal_sha256=seal_sha,
                            prediction_sha256=seal['prediction_sha256'], rows_sha256=digest(p),
                            label_sha256=hashes, primary_cohort='NP60', primary_arm='protected_tail',
                            overlapping_nonempty_scaffolds=len(scaffolds['NP60'] & scaffolds['MB110']),
                            overlapping_label_keys=len(keys['NP60'] & keys['MB110']),
                            model_exposure='Source and scaffold masks concern the historical run and newly fitted components. Pretraining and the virtual prior may include some evaluation identities.'))


def read_receipt(name):
    return json.loads((REFS / name).read_bytes())


def build(out, seal_sha=None, prediction_version=1):
    helper = run_path(str(HERE.parent / 'virtual_np/build.py'))
    np = read_receipt('075-0511-np60-native-top5-2026-11-28.json')
    mb = read_receipt('075-0511-mb110-native-top5-2026-11-28.json')
    npr = np['result']
    mbr = mb['result']
    if (npr['sealed_gpu']['queries_sha256'], np['gpu_status'], mb['gpu_status']) != (NP_QUERIES, 'COMPLETE', 'COMPLETE'):
        raise ValueError('Original paired predictions must be complete')
    if seal_sha:
        history = read_receipt('075-np-recall-results-2026-11-25.json')
        mb_score = REFS / '075-mb110-real-stage-replay-2026-11-28.csv'
        mb_expected = read_receipt('075-mb110-real-stage-replay-2026-11-28.json')['result']['per_query_sha256']
        pinned(mb_score.read_bytes(), mb_expected)
        old = {r['id']: r['arms']['baseline']['rank'] or 0 for r in history['per_query']}
        controls = {'NP60': {r['molecule_id']: [r['stock'], old[r['molecule_id']]] for r in npr['per_query']}}
        with mb_score.open(newline='') as f:
            controls['MB110'] = {r['molecule_id']: [int(r['stock']), int(r['historical_stock'])] for r in csv.DictReader(f)}
        blobs = {'NP60.parquet': pinned((TEMP / 'enveda-075-retrieval-pilot-panel/private/labels.parquet').read_bytes(), npr['labels_sha256']),
                 'MB110.parquet': pinned((TEMP / 'enveda-koushik-mb110-blind-staging/private/score_labels.parquet').read_bytes(), mbr['labels_sha256']),
                 'controls.json': json.dumps(controls).encode()}
        parent = f'jiyujia/{SLUG}/{prediction_version}'
        refs = [parent]
        hashes = {key.removesuffix('.parquet').removesuffix('.json'): sha256(raw).hexdigest() for key, raw in blobs.items()}
        action = f'grade(tmp,out,{parent!r},{seal_sha!r},{hashes!r})'
        slug = SLUG + '-score'
        bodies = (summary, grade)
        extra = functions(HERE.parent / 'four_arm/retrieval_pilot_score.py', ['paired_scaffold_interval'])
    else:
        mb_dir = TEMP / 'enveda-075-koushik-fr-interfaces'
        blobs = {'mb_k_seal.json': pinned((mb_dir / 'mb110_koushik_seal.json').read_bytes(), mbr['seal_sha256']),
                 'mb_k_stock.csv': pinned((mb_dir / 'koushik_stock.csv').read_bytes(), mbr['sealed_gpu']['hashes']['koushik_stock.csv'])}
        pins = {'NP60': dict(cases=60, ref=np['gpu_notebook'], seal=npr['seal_sha256']),
                'MB110': dict(cases=110, ref=mb['gpu_notebook'], seal=mbr['seal_sha256'], query=mbr['sealed_gpu']['queries_sha256'])}
        refs = [NP_REFERENCE, np['gpu_notebook'], MB_REFERENCE]
        action = f'replay(tmp,out,{pins!r},{source_audit()!r})'
        slug = SLUG
        bodies = (read_slate, replay)
        extra = functions(HERE / 'protected_tail.py', ['last_five_new', 'propose'])
    from inspect import getsource

    constants = '\n'.join(f'{v}={globals()[v]!r}' for v in ('NP_REFERENCE','NP_ARCHIVE','NP_QUERIES','MB_REFERENCE','MB_BASE','MB_SOURCE',
                                                           'ARMS','SEAL','PREDICTIONS','RESULT','ROWS','SCOPE'))
    mount = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ['digest','mounted','emit'])
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function'])
    data = {name: helper['pack'](raw) for name, raw in blobs.items()}
    prelude = '''import csv,json,random,subprocess,sys,tempfile,zlib,base64
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import file_digest,sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')'''
    final = f'''with tempfile.TemporaryDirectory() as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {data!r}.items():
        (tmp/name).write_bytes(pinned(zlib.decompress(base64.b64decode(blob)),pin))
    {action}'''
    code = '\n\n'.join((prelude, helper['METRIC_BOOTSTRAP'], constants, mount, identity, extra,
                        *(getsource(fn) for fn in (pinned, metric_key, *bodies)), final))
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(code)
    meta = dict(id=f'jiyujia/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
                is_private=True,enable_gpu=False,enable_internet=False,competition_sources=[],kernel_sources=refs,
                dataset_sources=[helper['WHEEL']],docker_image=helper['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return sha256(code.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seal-sha')
    parser.add_argument('--prediction-version', type=int, default=1)
    print(build(**vars(parser.parse_args())))
