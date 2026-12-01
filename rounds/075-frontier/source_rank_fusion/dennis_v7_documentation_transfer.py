"""Transfer the unchanged Dennis v7 guard to Pluskal64 and MassBank110."""

import argparse
from inspect import getsource
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

import dennis_v7_documentation_guard as frozen
import mb110_v80_deep_c34_score as mb110
import pluskal_v80_c45_ft_replication as pluskal_score
import pluskal_v80_vt_score_only as pluskal


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
FRONTIER = HERE.parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-dennis-v7-doc-guard-transfer'
SEAL, PLAN, RESULT, ARMS, POLICY = frozen.SEAL, frozen.PLAN, frozen.RESULT, frozen.ARMS, frozen.POLICY


def read_receipt(name):
    return json.loads((REFS / f'075-{name}.json').read_bytes())


def pins():
    spec, control = pluskal.verified_inputs()
    bridge = read_receipt('pluskal-v80-source-held-2026-11-30')['stages']['bridge']
    pluskal_panel = dict(ref=spec['ref'], seal=spec['seal_sha256'], gpu=spec['gpu_archive_sha256'],
                         bridge=bridge['ref'], bridge_pin=bridge['seal_sha256'],
                         cases=spec['cases'], scans=spec['scans'], query=spec['query_sha256'])
    archive = read_receipt('0511-mb110-native-top5-2026-11-28')
    measured = read_receipt('mb110-native-ce-query-transport-retry-2026-11-30')
    evidence = read_receipt('mb110-candidate-source-ceiling-score-2026-11-30')
    source = measured['result']
    gpu = archive['result']['sealed_gpu']
    if (archive['gpu_notebook'] != mb110.BASE_REF or archive['gpu_status'] != 'COMPLETE'
            or gpu['hashes']['koushik_stock.csv'] != mb110.BASE_STOCK_PIN
            or measured['status'] != 'VERIFIED_BRIDGE' or measured['kaggle_status'] != 'COMPLETE'
            or source['labels_read'] or source['labels_exported'] or source['competition_submission']
            or source['source']['sha256'] != mb110.QUERIES_PIN
            or source['output']['sha256'] != gpu['queries_sha256']
            or evidence['status'] != 'VERIFIED_SCORE' or evidence['result']['original_rank_parity'] != mb110.CASES):
        raise ValueError('Expected previously verified MassBank stock and paired acquisition')
    massbank_panel = dict(ref=mb110.BASE_REF, seal=archive['result']['seal_sha256'],
                          bridge=measured['ref'], bridge_pin=measured['aggregate_sha256'],
                          cases=source['cases'], scans=source['scans'], query=source['output']['sha256'])
    earlier = read_receipt('dennis-v7-doc-guard-2026-12-01')['blind']['result']
    return dict(pluskal64=pluskal_panel, massbank110=massbank_panel), dict(
        control=control, assets=earlier['assets'],
        stocks=dict(pluskal64=spec['stock_sha256'], massbank110=mb110.BASE_STOCK_PIN),
        mb110_metrics=evidence['result']['results']['all']['metrics']['stock'],
        mb110_rank_proof=stock_rank_digest(mb110.frozen_control()))


def stock_rank_digest(rows):
    return sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def archived(panel):
    if panel['cases'] != CASES:
        return archived_v80(panel)

    import pandas as pd

    path = checked(mounted(inputs, panel['ref'], 'mb110_koushik_seal.json'), panel['seal'])
    seal = json.loads(path.read_bytes())
    bridge_path = checked(mounted(inputs, panel['bridge'], 'mb110_native_ce_query_seal.json'), panel['bridge_pin'])
    bridge = json.loads(bridge_path.read_bytes())
    if ((seal['status'], seal['queries'], seal['queries_sha256'], seal['hashes']['koushik_stock.csv']) !=
            ('sealed', panel['cases'], panel['query'], STOCK_PIN)
            or (bridge['status'], bridge['cases'], bridge['scans'], bridge['output']['sha256']) !=
            ('sealed', panel['cases'], panel['scans'], panel['query'])
            or bridge['labels_read'] or bridge['labels_exported'] or bridge['competition_submission']):
        raise ValueError('The MassBank terminal and acquisition archives disagree')
    stock = rankings(checked(path.with_name('koushik_stock.csv'), STOCK_PIN).read_bytes())
    spectra = pd.read_parquet(checked(bridge_path.with_name('test.parquet'), panel['query']),
                              columns=['molecule_id', 'adduct', 'precursor_mz'])
    if len(spectra) != panel['scans'] or len(stock) != panel['cases'] or set(spectra.molecule_id) != stock.keys():
        raise ValueError('The MassBank terminal and acquisition rosters disagree')
    return stock, STOCK_PIN, spectra


def pluskal_ranks(control):
    path = checked(mounted(inputs, PRIOR_REF, PRIOR_RESULT), control['result_pin'])
    prior = json.loads(path.read_bytes())
    if ((prior['status'], prior['cases'], prior['scans']) != ('scored', 64, 128)
            or prior['input_pins'] != control['pins'] or prior['labels_seal_sha256'] != control['labels_pin']
            or prior['competition_submission'] or prior['new_model_requests']
            or prior['rows_sha256'] != control['rows_pin']):
        raise ValueError('Pluskal independent stock rank proof changed')
    with checked(path.with_name(PRIOR_ROWS), control['rows_pin']).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    return rows, prior['metrics']['stock']


def massbank_ranks():
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    labels = label_data(mounted(inputs, LABEL_REF, 'labels.parquet').parent,
                        read_bytes=lambda path, pin: checked(path, pin).read_bytes())
    stock = rankings(checked(mounted(inputs, STOCK_REF, 'koushik_stock.csv'), STOCK_PIN).read_bytes())
    if {label['molecule_id'] for label in labels} != stock.keys():
        raise ValueError('MassBank labels do not match the frozen candidate population')
    for label in labels:
        truth = identify(label['truth_smiles'])
        if truth is None or truth[0] != label['candidate_id']:
            raise ValueError('RDKit official identity differs from the verified MassBank labels')
        slate = stock[label['molecule_id']]
        label['stock'] = next((i for i, smiles in enumerate(slate, 1) if identify(smiles) == truth), 0)
    return labels


def grade(panels, expected, blind_pin):
    path = checked(mounted(inputs, BLIND_REF, SEAL), blind_pin)
    seal = json.loads(path.read_bytes())
    if ((seal['status'], seal['policy'], seal['panels'], seal['labels_mounted'], seal['competition_submission']) !=
            ('sealed', POLICY, panels, False, False)
            or seal['assets'] != expected['assets'] or seal['stocks'] != expected['stocks']):
        raise ValueError('Detached orders do not match the frozen model inputs')
    orders = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    if orders.keys() != panels.keys():
        raise ValueError('Unexpected panel in the frozen orders')
    pluskal, prior = pluskal_ranks(expected['control'])
    massbank = massbank_ranks()
    ranked = {row['molecule_id']: (row['stock'], row['source'], row['scaffold']) for row in massbank}
    if stock_rank_digest(ranked) != expected['mb110_rank_proof']:
        raise ValueError('MassBank independent per-query stock ranks or scaffold partition differ')
    rows = dict(pluskal64=pluskal, massbank110=massbank)
    metrics = {}
    for name, labels in rows.items():
        slate = orders[name]
        if len(labels) != len(slate) or len(labels) != panels[name]['cases'] or {r['molecule_id'] for r in labels} != slate.keys():
            raise ValueError('The detached grade roster differs from the frozen orders')
        cohorts = defaultdict(list)
        for label in labels:
            mid, rank = label['molecule_id'], int(label['stock'])
            arms = slate[mid]
            stock = list(range(len(arms['stock'])))
            if (arms.keys() != set(ARMS) or arms['stock'] != stock or not 0 <= rank <= len(stock)
                    or any(sorted(a) != stock for a in arms.values())):
                raise ValueError('An arm changed the candidate slate')
            row = dict(molecule_id=mid, scaffold=label['scaffold'],
                       **{arm: order.index(rank - 1) + 1 if rank else 0 for arm, order in arms.items()})
            cohorts['all'].append(row)
            if arms['head'][0] != 0:
                cohorts['author_head_changed'].append(row)
            if 'source' in label:
                cohorts[label['source']].append(row)
        pairs = [(arm, arm, 'stock') for arm in ARMS] + [('head_vs_permuted', 'head', 'permuted_metadata_head'),
                                                        ('head_vs_citation_off', 'head', 'citation_off_head')]
        metrics[name] = {cohort: {key: summary(values, arm, base) for key, arm, base in pairs}
                         for cohort, values in cohorts.items()}
        for group in metrics[name].values():
            for entry in group.values():
                for cutoff in entry['cutoffs'].values():
                    cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
    pluskal = metrics['pluskal64']['all']['stock']
    massbank = metrics['massbank110']['all']['stock']
    control = expected['mb110_metrics']
    if (abs(pluskal['mrr25'] - prior['mrr25']) > 1e-12
            or any(v['count'] != prior['cutoffs'][str(k)]['count'] for k, v in pluskal['cutoffs'].items())
            or abs(massbank['mrr25'] - control['mrr25']) > 1e-12
            or any(massbank['cutoffs'][k]['count'] != control[f'top{k}'] for k in (1, 25))):
        raise ValueError('Independent stock aggregation did not reproduce')
    result = dict(status='scored', source=seal['source'], source_cell_sha256=seal['source_cell_sha256'],
                  policy=POLICY, blind_sha256=blind_pin, metrics=metrics, coverage=seal['coverage'],
                  provenance_scope={'pluskal64': 'source-held official validation development panel',
                                    'massbank110': 'external development panel with prior model exposure unresolved'},
                  stock_rank_parity=True, individual_rows_exported=False, competition_submission=False,
                  runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / RESULT, result))), flush=True)


def build(role, out, blind_pin=None):
    panels, expected = pins()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in ('SEAL', 'PLAN', 'RESULT', 'ARMS', 'POLICY')}
    constants.update(CASES=mb110.CASES, STOCK_PIN=mb110.BASE_STOCK_PIN)
    extract = frozen.functions
    code = ['import csv,json,math,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
            'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            extract(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
            extract(HERE / 'npx_head_protection.py', ('rankings',)), common['METRIC_BOOTSTRAP'],
            getsource(frozen.panels_base.write_json)]
    sets = [common['WHEEL'] + '/1']
    if role == 'blind':
        constants.update(ARCHIVE_SEAL=frozen.stage.ARCHIVE_SEAL, GPU_MANIFEST=frozen.stage.GPU_MANIFEST,
                         BRIDGE_SEAL=frozen.riken.base.BRIDGE_SEAL)
        constants.update({k: getattr(frozen, k) for k in ('SOURCE', 'SOURCE_CELL_SHA256', 'POOL', 'POOL_SHA256',
                                                        'POPULARITY', 'FIELDS', 'FALLBACK', 'MASS')})
        code.extend((getsource(frozen.archived).replace('def archived(', 'def archived_v80(', 1), getsource(archived),
                     *map(getsource, (frozen.scoped, frozen.annotation_rows, frozen.score_row, frozen.head_swap, frozen.blind))))
        mounts = [panel[key] for panel in panels.values() for key in ('ref', 'bridge')]
        sets += [frozen.POOL, frozen.POPULARITY]
        outputs, entry = [SEAL, PLAN], f'blind({panels!r})'
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Require the exact label-free remote order seal')
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/1', PRIOR_REF=pluskal.PRIOR_REF,
                         PRIOR_RESULT=pluskal_score.RESULT, PRIOR_ROWS=pluskal_score.ROWS,
                         LABEL_REF=mb110.LABEL_REF, LABEL_PIN=mb110.LABEL_PIN, QUERIES_PIN=mb110.QUERIES_PIN,
                         SOURCES=mb110.SOURCES, STOCK_REF=mb110.BASE_REF)
        code.extend((extract(HERE / 'npx_head_protection.py', ('summary',)),
                     extract(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                     *map(getsource, (mb110.label_data, stock_rank_digest, pluskal_ranks, massbank_ranks, grade))))
        mounts = [constants['BLIND_REF'], pluskal.PRIOR_REF, mb110.LABEL_REF, mb110.BASE_REF]
        outputs, entry = [RESULT], f'grade({panels!r}, {expected!r}, {blind_pin!r})'
    slug = SLUG + '-' + role
    runtime = '\n\n'.join((*code, '\n'.join(f'{key}={value!r}' for key, value in constants.items()), entry)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=sets, docker_image=common['IMAGE'])
    return frozen.write_package(out, metadata, runtime.encode(), dict(stage=role, device='CPU', outputs=outputs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
