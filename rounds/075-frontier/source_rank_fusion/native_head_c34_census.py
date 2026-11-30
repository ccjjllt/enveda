"""Audit the native C34 main-pool veto or independently score sealed C34/C41 heads."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

import native_head_c34_c41 as prediction
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-native-head-c34-census'
RESULT = 'native_head_c34_census_result.json'
RANKS = 'native_head_c34_census_rows.csv'
LABELS = 'native_head_training_labels.json'
LABEL_SEAL = 'native_head_training_labels_seal.json'


def read_rank_lists(inputs, config, label_seal):
    path = checked(mounted(inputs, PRED_SEAL, config['ref'].split('/')[1]), config['pin'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['cases'] != 512 or seal['scans'] != 988
            or seal['labels_exported'] is not False or seal['label_mounts'] != []
            or seal['competition_submission'] is not False
            or seal['release']['blind_ref'] != config['blind_ref']
            or seal['release']['blind_seal_sha256'] != config['blind_pin']
            or seal['release']['roster_sha256'] != label_seal['roster_sha256']
            or seal['release']['scans_sha256'] != label_seal['scans_sha256']):
        raise ValueError('Prediction custodies differ from the exact blinded label roster')
    rows = checked(path.with_name(PRED_ROWS), seal['artifacts'][PRED_ROWS])
    return json.loads(rows.read_bytes()), digest(rows)


def count_metrics(rows):
    n = len(rows)
    result = dict(cases=n, native_key_resolved=sum(row['native_key_resolved'] for row in rows),
                  known_static_pool_exclusions=sum(row['main_pool_key'] for row in rows))
    if rows and 'c34_rank' in rows[0]:
        for arm in ('c34', 'c41'):
            ranks = [r[f'{arm}_rank'] for r in rows]
            result[arm] = dict(mrr25=fsum(1 / r for r in ranks if r) / n,
                               top1=sum(r == 1 for r in ranks), top5=sum(1 <= r <= 5 for r in ranks),
                               top25=sum(bool(r) for r in ranks))
        result.update(recovered_even_with_native_main_pool_key=sum(r['main_pool_key'] and r['c34_rank'] > 0 for r in rows),
                      truth_c41_head_both_finite=sum(r['truth_c41_head_both_finite'] for r in rows))
    return result


def audit(inputs, out, label, config):
    from rdkit import RDLogger
    import pyarrow.parquet as pq

    RDLogger.DisableLog('rdApp.*')
    identifier = identity_function()
    path = checked(mounted(inputs, LABEL_SEAL, label['ref'].split('/')[1]), label['seal_sha256'])
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['mode'] != 'labels' or seal['labels_exported'] is not True
            or seal['competition_submission'] is not False or seal['new_model_requests'] != 0
            or (seal['cases'], seal['scans']) != (512, 988)):
        raise ValueError('Expected the independently sealed 512-case label roster')
    label_path = checked(path.with_name(LABELS), seal['outputs'][LABELS]['sha256'])
    labels = json.loads(label_path.read_bytes())
    mids = [r['molecule_id'] for r in labels]
    if (len(mids) != 512 or len(set(mids)) != 512 or mids != sorted(mids)
            or sha256(''.join(mid + '\n' for mid in mids).encode()).hexdigest() != seal['roster_sha256']
            or Counter(r['split'] for r in labels) != {'fit': 256, 'internal': 128, 'external': 128}):
        raise ValueError('Unexpected verified split or opaque identifier ledger')
    pool = checked(mounted(inputs, 'pool_meta.parquet', ASSET.split('/')[1], 'casmi26-v2-pool'), POOL_SHA)
    pool_keys = set(pq.read_table(pool, columns=['key']).column('key').to_pylist())
    if not pool_keys:
        raise ValueError('No static main-pool keys in the native C34 input')
    chem_file = checked(mounted(inputs, 'chem.py', ASSET.split('/')[1], 'casmi26-v3-models', 'casmi'), CHEM_SHA)
    sys.path.insert(0, str(chem_file.parent.parent))
    from casmi.chem import score_key

    predictions, prediction_sha = read_rank_lists(inputs, config, seal) if config else ({}, None)
    if config and set(mids) != predictions.keys():
        raise ValueError('Prediction and label rosters differ')
    rows = []
    for record in labels:
        mid, smiles = record['molecule_id'], record['truth_smiles']
        truth = identifier(smiles)
        if truth is None or truth[0] != record['official_identity'][0]:
            raise ValueError('Original truth does not reproduce its independent official identity')
        key = score_key(smiles)
        row = dict(molecule_id=mid, split=record['split'], source=record['source'], native_key_resolved=key is not None,
                   main_pool_key=key in pool_keys)
        if config:
            item = predictions[mid]
            c34, c41 = item['c34'], item['c41']
            details = item['candidates']
            if (len(c34) != len(set(c34)) or set(c34) != set(c41) or len(c41) != len(c34)
                    or [x['smiles'] for x in details] != c34 or any(x['key'] in pool_keys for x in details)):
                raise ValueError(f'C34/C41 violated slate conservation or native exclusion at {mid}')
            matches = {s for s in c34 if identifier(s) == truth}
            row.update({arm + '_rank': next((i for i, s in enumerate(item[arm], 1) if s in matches), 0)
                        for arm in ('c34', 'c41')})
            row['truth_c41_head_both_finite'] = any(
                x['smiles'] in matches and x['c41_rank'] <= 5 and x['ice'] is not None and x['gl'] is not None
                for x in details)
        rows.append(row)
    groups = {'all': rows}
    for field in ('split', 'source'):
        for key in sorted(set(row[field] for row in rows)):
            groups[f'{field}/{key}'] = [row for row in rows if row[field] == key]
    ranks = out / RANKS
    with ranks.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored' if config else 'audited', cases=512, mode='prescreen' if not config else 'rank_census',
                  labels_ref=label['ref'], label_seal_sha256=label['seal_sha256'], label_payload_sha256=digest(label_path),
                  pool_native_keys=len(pool_keys), exact_main_pool_sha256=POOL_SHA, native_chem_sha256=CHEM_SHA,
                  groups={g: count_metrics(subset) for g, subset in groups.items()}, rows_sha256=digest(ranks),
                  competition_submission=False, new_model_requests=0, prediction_ref=config['ref'] if config else None,
                  prediction_seal_sha256=config['pin'] if config else None, predictions_sha256=prediction_sha,
                  scope='Independent exact native main-pool key audit. Existing C34 rejects these keys before '
                        'making its PubChem-only shortlist. Coverage of the curated main branch is not measured here.')
    write_json(out / RESULT, result)
    print(json.dumps(result['groups']['all']), flush=True)


def build(out, prediction_ref=None, prediction_seal=None):
    roster = json.loads(prediction.ROSTER.read_bytes())
    if roster['status'] != 'VERIFIED':
        raise ValueError('The train and validation roster must be independently sealed')
    verified = roster['verified']
    label = {key: verified['labels'][key] for key in ('ref', 'seal_sha256')}
    mounts = [label['ref']]
    config = None
    if prediction_ref or prediction_seal:
        if (not re.fullmatch(r'jiyujia/' + prediction.SLUG + r'/[1-9]\d*', prediction_ref or '')
                or not re.fullmatch('[a-f0-9]{64}', prediction_seal or '')):
            raise ValueError('Bind the exact completed prediction version and its seal hash')
        config = dict(ref=prediction_ref, pin=prediction_seal, blind_ref=verified['blind']['ref'],
                      blind_pin=verified['blind']['seal_sha256'])
        mounts.append(prediction_ref)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    slug = SLUG if config is None else SLUG + '-score'
    constants = {key: globals()[key] for key in ('RESULT', 'RANKS', 'LABELS', 'LABEL_SEAL')}
    constants.update(ASSET=prediction.parity.ASSET, POOL_SHA=prediction.parity.POOL_SHA,
                     PRED_SEAL=prediction.SEAL, PRED_ROWS=prediction.ROWS,
                     CHEM_SHA=common['ASSET_HASHES']['chem.py'])
    runtime = '\n\n'.join((
        'import csv, json, subprocess, sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
        'from hashlib import file_digest, sha256\nfrom math import fsum\nfrom pathlib import Path\n'
        'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        functions(Path(__file__), ('read_rank_lists', 'count_metrics', 'audit')),
        f'audit(inputs, out, {label!r}, {config!r})\n',
    ))
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[constants['ASSET'], common['WHEEL'] + '/1'], kernel_sources=mounts,
                docker_image=common['IMAGE'])
    meta_path = out / 'kernel-metadata.json'
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta_path.read_bytes()).hexdigest(), mounts=mounts, outputs=[RESULT, RANKS])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--prediction-ref')
    parser.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(parser.parse_args()))))
