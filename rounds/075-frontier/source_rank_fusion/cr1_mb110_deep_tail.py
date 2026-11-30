"""Compare CR1 and C34 on identical archived MassBank110 reserve candidates."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

from cr1_e180121 import ASSET, INFERENCE, WEIGHTS
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-cr1-mb110-deep-tail'
DEEP = 'jiyujia/enveda-075-mb110-deep-c34-pareto/1'
DEEP_PIN = 'd73f35b5e599c459c168a37c39554688404ff8586e73523d63ac16c532f1111b'
BASE = 'jiyujia/enveda-075b-massbank-pipeline/1'
STOCK_PIN = 'a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1'
LABELS = 'jiyujia/enveda-075b-external-massbank-202611/1'
LABEL_PIN = '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
QUERIES_PIN = '74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5'
MATCH_DA = 10.0
PREDICTIONS = 'cr1_mb110_deep_tail_predictions.json'
SEAL = 'cr1_mb110_deep_tail_seal.json'
RESULT = 'cr1_mb110_deep_tail_result.json'
ROWS = 'cr1_mb110_deep_tail_rows.csv'
ARMS = ('stock', 'c34', 'cr1', 'wrong_cr1')
POLICY = ('Keep the exact historical top 20. Both candidate arms rank the same eligible archived C34 '
          'ranks 26-100 after previous all-source identity exclusions; use at most five missing identities. '
          'Raw CR1 similarities use the original measured spectra and frozen author weights; C34 uses its '
          'native order. Wrong-spectrum controls substitute only the MS2 peaks, paired by the exact '
          'instrument, adduct, polarity and recorded eV pattern, with at most 10 Da gap per scan. '
          'No donor means no scored wrong-spectrum comparison.')


def original_scans(local):
    line, = (line for line in local.read_text().splitlines() if
             line.startswith("(raw/'pipeline_queries.parquet').write_bytes("))
    call = ast.parse(line).body[0].value
    compressed = ast.literal_eval(call.args[0].args[0].args[0])
    raw = zlib.decompress(base64.b64decode(compressed, validate=True))
    if sha256(raw).hexdigest() != QUERIES_PIN:
        raise ValueError('The anonymous historical spectra are not the original source bytes')
    return raw


def acquisition(row):
    unit = row['collision_energy_orig_units']
    energy = tuple(row['collision_energy_ev'] or []) if unit == 'eV' else ()
    return row['instrument_type'], row['adduct'], row['ionization_mode'], unit, energy


def scans(path):
    import pyarrow.parquet as pq

    columns = ('molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'precursor_mz',
               'instrument_type', 'collision_energy_ev', 'collision_energy_orig_units',
               'ms2_mzs', 'ms2_normalized_intensities')
    rows = pq.read_table(path, columns=list(columns)).to_pylist()
    groups = defaultdict(list)
    for row in rows:
        peaks, intensities = row['ms2_mzs'], row['ms2_normalized_intensities']
        if (row['adduct'] != '[M+H]+' or row['ionization_mode'] != 'positive'
                or not isfinite(row['precursor_mz']) or row['precursor_mz'] <= 0
                or len(peaks) != len(intensities) or len(peaks) < 3
                or not all(map(isfinite, peaks)) or not all(map(isfinite, intensities))):
            raise ValueError('Changed MassBank scan acquisition or peaks')
        groups[row['molecule_id']].append(row)
    if len(rows) != 170 or len(groups) != 110 or len({r['spectrum_id'] for r in rows}) != len(rows):
        raise ValueError('Changed MassBank acquisition roster')
    return {mid: sorted(group, key=lambda row: (acquisition(row), row['precursor_mz'], row['spectrum_id']))
            for mid, group in sorted(groups.items())}


def match_spectra(groups):
    by_signature = defaultdict(list)
    for mid, scans in groups.items():
        by_signature[tuple(map(acquisition, scans))].append(mid)
    matches = {}
    for mids in by_signature.values():
        for mid in mids:
            options = []
            for other in mids:
                if other == mid:
                    continue
                gaps = [abs(a['precursor_mz'] - b['precursor_mz'])
                        for a, b in zip(groups[mid], groups[other], strict=True)]
                if max(gaps) <= MATCH_DA:
                    options.append((max(gaps), sum(gaps) / len(gaps), other))
            if options:
                max_gap, mean_gap, other = min(options)
                matches[mid] = dict(id=other, max_gap_da=max_gap, mean_gap_da=mean_gap)
    return matches


def source_pool():
    archive = mounted(DEEP.split('/')[1], 'deep_c34_seal.json')
    seal = checked(archive, DEEP_PIN)
    if (seal['status'] != 'sealed' or seal['baseline'] != BASE or seal['pairs'] != 110
            or seal['candidate_slots'] != 2750 or seal['independent_label_dependency'] is not False
            or seal['baseline_and_depth_files']['submission.csv'] != STOCK_PIN):
        raise ValueError('Deep archive does not bind the exact historical baseline')
    cases = checked(archive.with_name('deep_c34_predictions.json'), seal['prediction_sha256'])
    targets = {}
    for mid, case in cases.items():
        stock = case['orders']['historical']
        additions = case['c34_outsiders']
        ranks = [row['depth'] for row in additions]
        pool = [row['smiles'] for row in additions]
        if (len(stock) != 25 or len(set(stock)) != 25 or ranks != sorted(set(ranks))
                or any(not 26 <= rank <= 100 for rank in ranks) or len(pool) != len(set(pool))
                or set(stock) & set(pool) or type(case['eligible']) is not bool):
            raise ValueError(f'Invalid preserved deep-archive candidates for {mid}')
        targets[mid] = dict(stock=stock, pool=pool if case['eligible'] else [])
    if len(targets) != 110 or sum(len(case['pool']) for case in targets.values()) != 8093:
        raise ValueError('Changed archived eligible-candidate census')
    return targets, seal['prediction_sha256']


def decisions(case, measured, wrong):
    stock, pool = case['stock'], case['pool']
    quota = min(5, len(pool))
    if len(measured) != len(pool) or (wrong is not None and len(wrong) != len(pool)):
        raise ValueError('Every archived candidate must have one score per selected arm')
    if any(not isfinite(s) for vector in (measured, wrong or []) for s in vector):
        raise ValueError('Invalid CR1 score in the fixed candidate set')

    def select(scores):
        return [pool[i] for i in sorted(range(len(pool)), key=lambda i: (-scores[i], i))[:quota]]

    def retain(chosen):
        return stock[:20] + chosen + stock[20:25 - quota]

    return {'stock': stock, 'c34': retain(pool[:quota]), 'cr1': retain(select(measured)),
            'wrong_cr1': retain(select(wrong)) if wrong is not None else None}


def predict(out, query_path):
    import importlib.util
    from time import monotonic
    import torch
    from rdkit import RDLogger, rdBase

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Changed official metric RDKit')
    torch.set_num_threads(2)
    slug = ASSET.split('/')[1]
    weights, inference = mounted(slug, 'weights.pt'), mounted(slug, 'inference.py')
    if (weights.stat().st_size, digest(weights), digest(inference)) != (17656931, WEIGHTS, INFERENCE):
        raise ValueError('Public CR1 assets differ from the source verified earlier')
    module = importlib.util.spec_from_file_location('published_cr1', inference)
    library = importlib.util.module_from_spec(module)
    module.loader.exec_module(library)
    scorer = library.CR1Scorer(str(weights), device='cpu')
    cases, deep_data = source_pool()
    groups = scans(query_path)
    donors = match_spectra(groups)
    if groups.keys() != cases.keys():
        raise ValueError('The archived candidate source and historical measured queries differ')
    output = {}
    for mid, group in groups.items():
        case = cases[mid]
        pool = case['pool']
        measured = scorer.score(group, pool).tolist() if pool else []
        donor = donors.get(mid)
        wrong = None
        if donor:
            controls = [dict(origin, ms2_mzs=other['ms2_mzs'],
                             ms2_normalized_intensities=other['ms2_normalized_intensities'])
                        for origin, other in zip(group, groups[donor['id']], strict=True)]
            wrong = scorer.score(controls, pool).tolist() if pool else []
        orders = decisions(case, measured, wrong)
        output[mid] = dict(donor=donor, measured=measured, wrong=wrong, orders=orders,
                           scan_count=len(group))
    prediction_sha = emit(out / PREDICTIONS, output)
    emit(out / SEAL, dict(status='sealed', query_sha256=QUERIES_PIN, deep=DEEP, deep_sha256=DEEP_PIN,
                          deep_prediction_sha256=deep_data, stock_sha256=STOCK_PIN,
                          weights_sha256=WEIGHTS, inference_sha256=INFERENCE,
                          cases=110, scans=170, donor_cases=len(donors), candidates=8093,
                          protected_head=20, output_budget=25, policy=POLICY,
                          prediction_sha256=prediction_sha, seconds=monotonic() - started))


def grade(out, query_path, prediction, prediction_pin):
    import csv
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from c39_request_cache import identity_function

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    parent = mounted(prediction.split('/')[1], SEAL)
    seal = checked(parent, prediction_pin)
    cases, deep_data = source_pool()
    groups = scans(query_path)
    donors = match_spectra(groups)
    if (seal['status'] != 'sealed' or seal['query_sha256'] != QUERIES_PIN or seal['deep_sha256'] != DEEP_PIN
            or seal['deep_prediction_sha256'] != deep_data or seal['stock_sha256'] != STOCK_PIN
            or seal['policy'] != POLICY or seal['weights_sha256'] != WEIGHTS or seal['inference_sha256'] != INFERENCE
            or (seal['cases'], seal['scans'], seal['candidates'], seal['protected_head'], seal['output_budget'])
            != (110, 170, 8093, 20, 25) or seal['donor_cases'] != len(donors)):
        raise ValueError('Independent scorer did not receive the intended blind seal')
    output = checked(parent.with_name(PREDICTIONS), seal['prediction_sha256'])
    label = mounted(LABELS.split('/')[1], 'labels.parquet')
    if digest(label) != LABEL_PIN:
        raise ValueError('Changed score-only official-identity labels')
    labels = pq.read_table(label, columns=['molecule_id', 'candidate_id', 'truth_smiles']).to_pylist()
    truth = {row['molecule_id']: identify(row['truth_smiles']) for row in labels}
    if (len(labels) != 110 or len(set(truth.values())) != 110 or None in truth.values()
            or any(truth[r['molecule_id']][0] != r['candidate_id'] for r in labels)
            or truth.keys() != groups.keys() or truth.keys() != cases.keys() or truth.keys() != output.keys()):
        raise ValueError('Changed acquisition, candidate or independently verified official-identity roster')
    rows = []
    for label in sorted(labels, key=lambda row: row['molecule_id']):
        mid = label['molecule_id']
        item, case, donor = output[mid], cases[mid], donors.get(mid)
        if (item['donor'] != donor or item['scan_count'] != len(groups[mid])
                or (item['wrong'] is None) != (donor is None)):
            raise ValueError('Matched wrong spectrum was not reproducible')
        orders = decisions(case, item['measured'], item['wrong'])
        if item['orders'] != orders:
            raise ValueError('Sealed selection does not reproduce its raw similarities')
        head = case['stock'][:20]
        pool = {identify(s) for s in case['pool']}
        stock = {identify(s) for s in case['stock']}
        if None in pool | stock or pool & stock or len(pool) != len(case['pool']) or len(stock) != 25:
            raise ValueError('Invalid or previously present deep tail identities')
        mol = Chem.MolFromSmiles(label['truth_smiles'])
        core = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else ''
        row = dict(molecule_id=mid, scaffold=scaffold or 'acyclic:' + truth[mid][0],
                   out_of_stock_reachable=truth[mid] in pool, donor=donor['id'] if donor else '',
                   donor_max_gap_da=donor['max_gap_da'] if donor else None,
                   insertions=min(5, len(pool)), pool=len(pool))
        for name, order in orders.items():
            if order is None:
                row[name] = None
                continue
            identities = [identify(s) for s in order]
            if order[:20] != head or len(identities) != 25 or len(set(identities)) != 25:
                raise ValueError('Any ranked arm must preserve the first 20 and total 25 unique identities')
            row[name] = next((i for i, k in enumerate(identities, 1) if k == truth[mid]), 0)
        rows.append(row)
    paired = [r for r in rows if r['donor']]
    all_metrics = {arm: summary(rows, arm, 'stock') for arm in ARMS[:-1]}
    stock = all_metrics['stock']
    if ((stock['cutoffs'][1]['count'], stock['cutoffs'][5]['count'], stock['cutoffs'][25]['count'])
            != (33, 41, 58) or abs(stock['mrr25'] - 0.3368516738288762) > 1e-12):
        raise ValueError('Independent historical baseline does not match the prior deep study')
    report = dict(status='scored', prediction_seal_sha256=prediction_pin, labels_sha256=LABEL_PIN,
                  cases=110, donor_cases=len(paired), out_of_stock_truth_in_pool=sum(r['out_of_stock_reachable'] for r in rows),
                  overall=all_metrics, cr1_vs_c34=summary(rows, 'cr1', 'c34'),
                  matched={arm: summary(paired, arm, 'stock') for arm in ARMS} if paired else {},
                  measured_vs_wrong=summary(paired, 'cr1', 'wrong_cr1') if paired else None,
                  scope='Previously frozen historical MassBank110, same raw 170 positive scans; private CR1 research only.')
    file = out / ROWS
    with file.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(report, rows_sha256=digest(file)))


def build(stage, out, source, prediction=None, pin=None):
    assets = run_path(str(HERE.parent / 'virtual_np/build.py'))
    image = run_path(str(HERE.parent / 'marlin/build.py'))['IMAGE']
    archive = HERE.parent / 'formula_fiddle/catalog_prior.py'
    support = functions(archive, ('checked', 'digest', 'emit', 'mounted'))
    methods = (acquisition, scans, match_spectra, source_pool, decisions)
    constants = ('ASSET', 'INFERENCE', 'WEIGHTS', 'DEEP', 'DEEP_PIN', 'BASE', 'STOCK_PIN',
                 'LABELS', 'LABEL_PIN', 'QUERIES_PIN', 'MATCH_DA', 'PREDICTIONS', 'SEAL',
                 'RESULT', 'ROWS', 'ARMS', 'POLICY')
    config = '\n'.join(f'{name}={globals()[name]!r}' for name in constants)
    blobs = {'queries.parquet': assets['pack'](original_scans(source))}
    dependencies = [DEEP]
    datasets = [assets['WHEEL'] + '/1']
    slug = SLUG
    if stage == 'predict':
        datasets.append(ASSET)
        methods += (predict,)
        command = "predict(out,tmp/'queries.parquet')"
    else:
        if (not prediction or not prediction.startswith(f'jiyujia/{SLUG}/') or not pin or len(pin) != 64):
            raise ValueError('Scoring requires the exact independently sealed prediction')
        dependencies.extend((prediction, LABELS))
        slug += '-score'
        blobs['c39_request_cache.py'] = assets['pack']((HERE.parent / 'virtual_np/c39_request_cache.py').read_bytes())
        support += '\n\n' + functions(HERE / 'npx_head_protection.py', ('summary',))
        methods += (grade,)
        command = f"grade(out,tmp/'queries.parquet',{prediction!r},{pin!r})"
    header = '''import base64,json,os,subprocess,sys,tempfile,zlib
from collections import defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
'''
    launch = f'''with tempfile.TemporaryDirectory(prefix='cr1-mb110-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {blobs!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:
            raise ValueError(f'Changed pasted archive input: {{name}}')
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
    {command}
'''
    runtime = '\n\n'.join((header, assets['METRIC_BOOTSTRAP'], config, support,
                            *(getsource(method) for method in methods), launch))
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, docker_image=image,
                competition_sources=[], dataset_sources=datasets, kernel_sources=dependencies)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(), kernel_sources=dependencies, dataset_sources=datasets)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'score'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prediction')
    parser.add_argument('--pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
