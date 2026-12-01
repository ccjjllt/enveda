"""Fit candidate-relative mass feasibility on MB110 and score it on held NP60."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import mb110_v80_deep_c34_score as mb
import native_reciprocal_fragment_likelihood as graph
import np60_c41_cross_formula_transfer as np60
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = 'enveda-075-v80-mass-feasibility-transfer'
SEAL, ORDERS, SCORE = (f'v80_mass_feasibility_{kind}.json' for kind in ('seal', 'orders', 'score'))
ARMS = ('stock', 'mass_rank', 'coverage', 'feasibility', 'shifted_feasibility')
ADDUCT = {'[M+H]+': 1.007276466621, '[M+Na]+': 22.9892207021}
POLICY = (
    'Inspired by arXiv:2611.28096; not a reproduction of the paper model. Learn one pairwise L2 ranker '
    'per feature arm with unit regularization and query-balanced comparisons, using the original MB110 '
    'first five and at least 12 reachable calibration truths. The stock first position must remain eligible. '
    'Eligible competitors are connected graphs <=60 heavy atoms matching every supported same-adduct '
    'recorded precursor within 10 ppm. Retain only measured positive proton or sodium spectra. '
    'Match bridge and two-edge ring proposals to direct ions or precursor-referenced losses at 20 ppm. '
    'Compare original rank with matched mass/rank, aggregate and minority coverage, and detailed relative '
    'feasibility. A deterministic +/-35 mDa control recomputes only the held spectral features. Swap at '
    'most one candidate with stock position 1. Score independently on NP60, excluding Eawag and '
    'overlapping calibration identity or nonempty generic scaffold in the primary result. No new model '
    'requests or competition submission.'
)


def grouping_digest(smiles, identity):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    tautomer = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    scaffold = MurckoScaffold.GetScaffoldForMol(tautomer)
    scaffold_id = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else ''
    return sha256(repr(identity).encode()).hexdigest(), sha256(scaffold_id.encode()).hexdigest() if scaffold_id else ''


def candidate_graph(literal):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mol = Chem.MolFromSmiles(literal)
    if (mol is None or mol.GetNumHeavyAtoms() > 60 or len(Chem.GetMolFrags(mol)) != 1
            or any(a.GetIsotope() or a.GetFormalCharge() or a.GetNumRadicalElectrons()
                   or a.GetSymbol() not in ELEMENT_MASS or a.GetSymbol() == 'H' for a in mol.GetAtoms())):
        return None
    mass = CalcExactMolWt(mol)
    cuts = fragments(literal, CalcMolFormula(mol), mass)
    return mass, mol.GetNumHeavyAtoms(), len(mol.GetRingInfo().AtomRings()), tuple(mz - PROTON for mz, _ in cuts)


def peak_features(graphs, adduct, parent, peaks, shift):
    import numpy as np

    mz, intensity = np.asarray(peaks, dtype=float).T
    mz = mz + shift
    weight = np.sqrt(intensity)
    weight /= weight.sum()
    losses = parent - mz
    counts = []
    for neutral, _, _, cuts in graphs:
        proposals = np.asarray(cuts, dtype=float)
        direct = proposals + adduct
        complement = neutral - proposals
        direct_ok = np.abs(mz[:, None] - direct) <= direct * 20e-6
        loss_ok = np.abs(losses[:, None] - complement) <= complement * 20e-6
        counts.append((direct_ok | loss_ok).sum(axis=1))
    edges = np.asarray(counts)
    hit = edges > 0
    support = hit.sum(axis=0)
    exclusive = hit & (support == 1)
    number = hit.sum(axis=1).clip(min=1)
    region = mz / parent
    details = np.column_stack((hit.mean(axis=1), np.log1p(edges.sum(axis=1)), edges.sum(axis=1) / number,
                               (edges == 1).sum(axis=1) / number, exclusive @ weight, exclusive.mean(axis=1),
                               (hit @ region) / number,
                               *(hit @ (weight * band) for band in (region < 1/3, (region >= 1/3) & (region < 2/3),
                                                                    region >= 2/3, region >= .9))))
    coverage = np.column_stack((hit @ weight, (hit & (support <= len(graphs) // 2)) @ weight))
    return coverage, details


def measured_cases(scans, orders):
    import numpy as np

    for mid, stock in sorted(orders.items()):
        ions = defaultdict(list)
        valid = set()
        for scan in scans[mid]:
            ion = str(scan['adduct']).replace(']1+', ']+')
            if ion not in ADDUCT or not str(scan['mode']).lower().startswith('pos'):
                continue
            valid.add(ion)
            if not isfinite(scan['prec']) or scan['prec'] <= ADDUCT[ion]:
                continue
            mass = float(scan['prec'])
            peaks = tuple(sorted(((float(m), float(i)) for m, i in zip(scan['mz'], scan['it'], strict=True)
                                  if isfinite(m) and isfinite(i) and 35 <= m <= mass - 15 and i > 0),
                                 key=lambda row: (-row[1], row[0]))[:64])
            if len(peaks) >= 6 and (mass, peaks) not in ions[ion]:
                ions[ion].append((mass, peaks))
        if len(valid) != 1 or not ions:
            continue
        ion, series = next(iter(ions.items()))
        adduct = ADDUCT[ion]
        neutral = np.array([parent - adduct for parent, _ in series])
        ppm = lambda mass: np.abs(neutral - mass) / neutral * 1e6
        graphs = [(slot, item) for slot, literal in enumerate(stock[:5])
                  if (item := candidate_graph(literal)) is not None and ppm(item[0]).max() <= 10]
        if len(graphs) < 2 or graphs[0][0] != 0:
            continue
        slots, structures = zip(*graphs)
        base = np.array([(1 / (slot + 1), np.median(ppm(item[0])), item[1], item[2], len(item[3]))
                         for slot, item in graphs])
        direction = (1 if sha256(mid.encode()).digest()[0] & 1 else -1) * .035
        views = {}
        for name, offset in (('real', 0.), ('shift', direction)):
            components = [peak_features(structures, adduct, parent, peaks, offset) for parent, peaks in series]
            coverage, details = (np.mean(group, axis=0) for group in zip(*components, strict=True))
            views[name] = (base, np.column_stack((base, coverage)), np.column_stack((base, coverage, details)))
        yield mid, slots, views, ion


def stock_input(cfg):
    path = mounted(cfg['ref'].split('/')[1], cfg['manifest'])
    seal = json.loads(payload(path, cfg['manifest_pin']))
    if (seal['status'], seal['queries'], seal['queries_sha256'], seal['hashes']['koushik_stock.csv']) != (
            'sealed', cfg['cases'], cfg['query_pin'], cfg['stock_pin']):
        raise ValueError('The sealed v80 terminal roster changed')
    stock = rankings(payload(path.with_name('koushik_stock.csv'), cfg['stock_pin']))
    if len(stock) != cfg['cases'] or any(not 1 <= len(slate) <= 25 for slate in stock.values()):
        raise ValueError('Unexpected terminal candidate width')
    return path, stock


def fit_and_predict(cfg, output_directory=None):
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase
    from sklearn.linear_model import LogisticRegression

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Unexpected metric runtime')
    label_path = mounted(MB_LABEL_REF.split('/')[1], 'labels.parquet')
    label_rows = pq.read_table(BytesIO(payload(label_path, MB_LABEL_PIN)), columns=['molecule_id', 'truth_smiles']).to_pylist()
    measured_mb = BytesIO(payload(label_path.with_name('pipeline_queries.parquet'), MB_QUERY_PIN))
    _, train_orders = stock_input(cfg['mb110'])
    test_path, test_orders = stock_input(cfg['np60'])
    label = {r['molecule_id']: r['truth_smiles'] for r in label_rows}
    if len(label_rows) != len(label) or label.keys() != train_orders.keys() or label.keys() & test_orders.keys():
        raise ValueError('Calibration labels must refer only to the disjoint MB110 ID roster')
    test_bytes = payload(test_path.with_name('effective_query_spectra.parquet'), cfg['np60']['effective'])
    test = scan_rows(BytesIO(test_bytes), test_orders, 98)
    train = scan_rows(measured_mb, train_orders, 170)
    identify = identity_function()
    fit = []
    for mid, slots, views, ion in measured_cases(train, train_orders):
        truth = identify(label[mid])
        candidates = [identify(train_orders[mid][slot]) for slot in slots]
        if truth is not None and truth in candidates:
            fit.append((mid, views['real'], candidates.index(truth), ion))
    contrasts = [[], [], []]
    sample_weights = []
    groups = [grouping_digest(text, identify(text)) for text in label.values()]
    for _, views, correct, _ in fit:
        comparisons = [index for index in range(len(views[0])) if index != correct]
        sample_weights.extend([1 / len(comparisons)] * len(comparisons))
        for arm, features in enumerate(views):
            contrasts[arm].extend(features[correct] - features[comparisons])
    models = []
    if len(fit) >= 12:
        for samples in contrasts:
            x = np.asarray(samples)
            scale = np.sqrt(np.mean(x * x, axis=0)).clip(min=1e-3)
            x /= scale
            weights = np.asarray(sample_weights)
            model = LogisticRegression(C=1., solver='lbfgs', fit_intercept=False, max_iter=400)
            model.fit(np.concatenate((x, -x)), [1] * len(x) + [0] * len(x), sample_weight=np.tile(weights, 2))
            models.append(model.coef_[0] / scale)
    result = project_orders(test, test_orders, models)
    target = out if output_directory is None else output_directory
    signal = dict(status='sealed', policy=POLICY, cases=len(result), fit_cases=len(fit),
                  fit_adducts=dict(Counter(row[-1] for row in fit)), held_labels_mounted=False,
                  eligible=sum(row['eligible'] for row in result.values()), competition_submission=False,
                  actions={arm: sum(bool(row['swaps'][arm]) for row in result.values()) for arm in ARMS},
                  config=cfg, orders_sha256=dump(target / ORDERS, dict(rows=result, fit_groups=groups)))
    print(json.dumps(dict(aggregate_sha256=dump(target / SEAL, signal), fit_cases=len(fit), eligible=signal['eligible'])), flush=True)
    return models, groups


def project_orders(scans, orders, models):
    import numpy as np

    result = {mid: dict(stock=stock, swaps=dict.fromkeys(ARMS, 0), adduct='', eligible=False)
              for mid, stock in orders.items()}
    for mid, slots, views, ion in measured_cases(scans, orders):
        target = result[mid]
        target.update(adduct=ion, eligible=True)
        if models:
            for key, vector, weights in zip(ARMS[1:], (*views['real'], views['shift'][-1]), (*models, models[-1]), strict=True):
                winner = int(np.argmax(vector @ weights))
                target['swaps'][key] = slots[winner] + 1 if slots[winner] else 0
    return result


def scan_rows(path, orders, expected):
    import pyarrow.parquet as pq

    data = pq.read_table(path, columns=['molecule_id', 'spectrum_id', *FIELDS.values()]).to_pylist()
    scans = defaultdict(list)
    for row in data:
        scans[row['molecule_id']].append({key: row[field] for key, field in FIELDS.items()})
    if len(data) != expected or len({r['spectrum_id'] for r in data}) != expected or scans.keys() != orders.keys():
        raise ValueError('Unexpected measured acquisition roster')
    return scans


def grade(fit_pin, labels, controls):
    import pyarrow.parquet as pq

    path = mounted(SLUG, SEAL)
    seal = json.loads(payload(path, fit_pin))
    if (seal['status'], seal['policy'], seal['cases'], seal['held_labels_mounted'], seal['competition_submission'],
        sha256(labels).hexdigest(), sha256(controls).hexdigest()) != ('sealed', POLICY, 60, False, False, NP_LABEL_PIN, NP_CONTROL_PIN):
        raise ValueError('Detached score lineage or exact labels changed')
    payload_data = json.loads(payload(path.with_name(ORDERS), seal['orders_sha256']))
    snapshots, fit_groups = payload_data['rows'], payload_data['fit_groups']
    key_fit, scaffold_fit = (set(col) - {''} for col in zip(*fit_groups, strict=True))
    expected = {r['molecule_id']: (int(r['stock']), r['source'], r['scaffold'])
                for r in csv.DictReader(StringIO(controls.decode()))}
    gold = pq.read_table(BytesIO(labels), columns=['molecule_id', 'truth_smiles', 'truth_key', 'source', 'scaffold']).to_pylist()
    if len(gold) != 60 or snapshots.keys() != expected.keys() or {r['molecule_id'] for r in gold} != expected.keys():
        raise ValueError('The exact NP60 roster changed')
    identify = identity_function()
    rows = []
    for record in gold:
        mid = record['molecule_id']
        truth = identify(record['truth_smiles'])
        stock, slots = (snapshots[mid][key] for key in ('stock', 'swaps'))
        if truth is None or truth[0] != record['truth_key'] or set(slots) != set(ARMS):
            raise ValueError('Metric identity or fixed ranker arms changed')
        dig_key, dig_scaffold = grouping_digest(record['truth_smiles'], truth)
        ranks = {}
        for arm, slot in slots.items():
            if slot and (not snapshots[mid]['eligible'] or not 2 <= slot <= min(5, len(stock))):
                raise ValueError('A held action broke the original first-five width')
            slate = stock.copy()
            if slot:
                slate[0], slate[slot - 1] = slate[slot - 1], slate[0]
            ranks[arm] = next((i for i, literal in enumerate(slate, 1) if identify(literal) == truth), 0)
        if (ranks['stock'], record['source'], record['scaffold']) != expected[mid]:
            raise ValueError('Frozen NP60 stock failed independent per-query parity')
        rows.append(dict(ranks, molecule_id=mid, source=record['source'], scaffold=record['scaffold'] or mid,
                         eligible=snapshots[mid]['eligible'], adduct=snapshots[mid]['adduct'], slots=slots,
                         disjoint=dig_key not in key_fit and dig_scaffold not in scaffold_fit))
    non_eawag = [r for r in rows if 'eawag' not in r['source'].casefold()]
    if len(non_eawag) != 47:
        raise ValueError('The exact source-held roster must contain 47 non-Eawag cases')
    strata = {'primary_non_eawag_disjoint': [r for r in non_eawag if r['disjoint']], 'non_eawag_descriptive': non_eawag,
              'all_descriptive': rows, 'eligible_descriptive': [r for r in rows if r['eligible']]}
    metrics = {}
    for group, items in strata.items():
        if not items:
            continue
        metrics[group] = dict(cases=len(items), actions={a: sum(bool(r['slots'][a]) for r in items) for a in ARMS}, scores={})
        comparisons = [(arm, 'stock') for arm in ARMS[1:]]
        comparisons.extend((('feasibility', 'coverage'), ('feasibility', 'shifted_feasibility')))
        for arm, ref in comparisons:
            stats = summary(items, arm, ref)
            for counts in stats['cutoffs'].values():
                counts.update(gained=len(counts['gained']), lost=len(counts['lost']))
            metrics[group]['scores'][f'{arm}_vs_{ref}'] = stats
    signal = dict(status='scored', fit_pin=fit_pin, cases=len(rows), stock_rank_parity=len(rows),
                  source_counts=dict(Counter(row['source'] for row in rows)), non_eawag_cases=len(non_eawag),
                  eligible=seal['eligible'], fit_cases=seal['fit_cases'], policy=POLICY, metrics=metrics,
                  competition_submission=False, no_individual_rows=True, labels_exported=False)
    print(json.dumps(dict(result_sha256=dump(out / SCORE, signal))), flush=True)


def build(stage, out, fit_pin=None, version=1):
    if version != 1 and stage != 'grade':
        raise ValueError('Only detached scoring has a replacement version')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    mb_receipt = json.loads((np60.REFS / mb.BASE_RECEIPT).read_bytes())
    np_receipt = json.loads((np60.REFS / '075-np60-c41-cross-formula-transfer-blind-2026-11-30.json').read_bytes())
    archive = np_receipt['result']['pins']
    cfg = {'mb110': dict(ref=mb.BASE_REF, cases=110, manifest='mb110_koushik_seal.json',
                         manifest_pin=mb_receipt['result']['seal_sha256'],
                         query_pin=mb_receipt['manifest']['output_sha256']['test.parquet'], stock_pin=mb.BASE_STOCK_PIN),
           'np60': dict(ref=np60.ARCHIVE, cases=60, manifest=np60.ARCHIVE_SEAL, manifest_pin=archive['archive'],
                        query_pin=archive['query'], stock_pin=archive['files']['koushik_stock.csv'], effective=archive['effective'])}
    fields = dict(mz='ms2_mzs', it='ms2_normalized_intensities', prec='precursor_mz', adduct='adduct', mode='ionization_mode')
    constants = {key: globals()[key] for key in ('SLUG', 'SEAL', 'ORDERS', 'SCORE', 'ARMS', 'ADDUCT', 'POLICY')}
    constants.update(FIELDS=fields, MB_LABEL_REF=mb.LABEL_REF, MB_LABEL_PIN=mb.LABEL_PIN, MB_QUERY_PIN=mb.QUERIES_PIN,
                     NP_LABEL_PIN=np60.LABEL_PIN)
    root = np60.REFS / '075-np60-real-stage-replay-2026-11-28.csv'
    constants['NP_CONTROL_PIN'] = json.loads(root.with_suffix('.json').read_bytes())['result']['per_query_sha256']
    constants.update({key: getattr(graph, key) for key in ('ELEMENT_MASS', 'PROTON', 'MAX_ATOMS', 'MAX_BRIDGES',
                                                           'MAX_RING_PAIRS', 'MAX_MASSES', 'MIN_FRAGMENT', 'MIN_LOSS')})
    parts = ['import base64,csv,json,re,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
             'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO,StringIO\n'
             'from itertools import combinations\nfrom math import fsum,isclose,isfinite\nfrom pathlib import Path\n'
             'inputs=Path("/kaggle/input");out=Path("/kaggle/working")', common['METRIC_BOOTSTRAP'],
             '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
             functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'dump', 'rankings', 'summary')),
             functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)), getsource(grouping_digest)]
    if stage == 'fit':
        if np_receipt['status'] != 'VERIFIED_BLIND' or np_receipt['result']['counts']['peak_parity'] != 60:
            raise ValueError('Need independently verified exact measured parity for NP60')
        parts += [getsource(fn) for fn in (graph.cut_class, graph.disconnect, graph.closed_shell, graph.fragments,
                                          candidate_graph, peak_features, measured_cases, stock_input, scan_rows,
                                          fit_and_predict, project_orders)]
        parts.append(f'fit_and_predict({cfg!r})')
        mounts, slug, output = [mb.BASE_REF, np60.ARCHIVE, mb.LABEL_REF], SLUG, SEAL
    else:
        if not re.fullmatch('[0-9a-f]{64}', fit_pin or ''):
            raise ValueError('Require the independently verified predictions seal before scoring')
        label_path = CFG['np60'][2]
        labels = np60.label_bytes(label_path if label_path.is_file() else np60.LABEL_SOURCE)
        data = [common['pack'](value)[0] for value in (labels, root.read_bytes())]
        parts += [getsource(grade), f'grade({fit_pin!r}, zlib.decompress(base64.b64decode({data[0]!r})), '
                                   f'zlib.decompress(base64.b64decode({data[1]!r})))']
        mounts, slug, output = [f'{OWNER}/{SLUG}/1'], SLUG + '-score', SCORE
    code = ('\n\n'.join(parts) + '\n').encode()
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code, dict(observer_output=output, calibration_labels_mounted=stage == 'fit',
                                               held_labels_in_runtime=stage == 'grade', timeout_seconds=1200), version=version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fit-pin')
    parser.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
