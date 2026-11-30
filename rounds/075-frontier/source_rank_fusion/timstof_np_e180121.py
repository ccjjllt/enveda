"""Package separate blind inference and grading of the TimsTOF-NP dual encoder."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from cr1_e180121 import read_scans
from los_e18057_fpnet_cache import literals
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-timstof-np-e180121'
ASSET = 'srinath2495/casmi26-timstof-np-model-weights/3'
FOLDS = 'dmitriigluzdov/casmi26-identity-disjoint-validation-folds/3'
NP_PANEL = 'dmitriigluzdov/casmi26-natural-product-panel-benchmark/10'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
ASSET_PINS = {
    'best_model.pt': 'c0aa5f6b27d8fb31af7821bb5686fb00ac2962d50125da1cf964503a2e2dcc85',
    'config_used.json': 'a9f65709637b3f0cc8cd7974e54bf2c81df7135d03ac047a201140f940f9bc41',
    'model.py': 'da369ea86fad554f7faa61a8ccad1280342695a4bcf6a25c80d57488c1340179',
    'features.py': 'a97ad9b3ab3711517864d56e497e1672cb29bb05683c72b52db9f9b0a17b1455',
}
STEM = 'timstof_np_e180121'
LABELS = 'e180121_score_only_labels.json'
VIEWS = ('training', 'exp352')
AGGREGATIONS = ('max', 'mean')
POLICY = (
    'Freeze 121 E180121 queries, measured protonated timsTOF scans, and literal C41 PubChem rank slots. '
    'Compare the training-cache preprocessing with Exp352 preprocessing under the same strictly loaded weights. '
    'For each feature convention, aggregate scan-to-candidate cosines by maximum and arithmetic mean. '
    'Select the closest other query with an identical adduct/energy multiset and every scan within 10 Da. '
    'Transplant only its peak lists, preserving recipient precursor, energy and all other metadata. '
    'Report the tight 10 ppm sensitivity subset and distinct scaffold pairs separately. '
    'Full orders rank all slots. Protected orders change only ranks 2–5 having the C34 first formula. '
    'Use original C41 order for ties. No fitting or competition submission.'
)
EXPOSURE = (
    'Published training source starts from random weights and constructs cache spectra from official train only. '
    'The public run stops before a checkpoint was emitted, so the published checkpoint lacks a byte-identical '
    'lineage to that run. The fit-roster audit uses the published fold table and both raw and official truth keys. '
    'The C41 candidate inventory is fixed and was originally selected using the measured query.'
)


def matching_donors(groups):
    signatures = {q: tuple((r['adduct'], r['collision_energy_ev'][0]) for r in g) for q, g in groups.items()}
    matches = {}
    for q, group in groups.items():
        options = []
        for donor, scans in groups.items():
            if donor == q or signatures[donor] != signatures[q]:
                continue
            gaps = [abs(r['precursor_mz'] - s['precursor_mz']) for r, s in zip(group, scans, strict=True)]
            if max(gaps) <= 10.:
                ppm = max(gap / r['precursor_mz'] * 1e6 for gap, r in zip(gaps, group, strict=True))
                options.append((ppm, max(gaps), donor))
        if options:
            ppm, gap, donor = min(options)
            matches[q] = dict(id=donor, max_gap_ppm=ppm, max_gap_da=gap)
    return matches


def training_peaks(row, limit, minimum):
    import numpy as np

    mz = np.asarray(row['ms2_mzs'], dtype=np.float32)
    intensity = np.asarray(row['ms2_normalized_intensities'], dtype=np.float32)
    if len(mz) < minimum or len(mz) != len(intensity):
        raise ValueError('Unexpected scan in the author training-cache convention')
    order = np.argpartition(-intensity, limit)[:limit] if len(mz) > limit else np.arange(len(mz))
    order = order[np.argsort(-intensity[order])]
    mz = mz[order]
    intensity = np.clip(intensity[order], 0., 1.)
    precursor = max(float(np.float32(row['precursor_mz'])), 1.)
    peaks = np.zeros((limit, 4), dtype=np.float16)
    peaks[:len(order)] = np.stack((np.clip(mz, 0., 2000.), np.sqrt(intensity),
                                   np.log1p(100. * intensity) / log(101.), np.clip(mz / precursor, 0., 2.)), axis=1)
    meta = np.asarray((log1p(precursor), np.float32(row['collision_energy_ev'][0]) / 100., 1., 1.), dtype=np.float32)
    return peaks.astype(np.float32), len(order), meta, 0


def rank_orders(scores, positions):
    stock = list(range(BUDGET))
    orders = {'c41': stock}
    for name, values in scores.items():
        if len(values) != BUDGET or any(v is not None and not isfinite(v) for v in values):
            raise ValueError('Invalid fixed-slot model scores')
        valid = [i for i in stock if values[i] is not None]
        for suffix, slots in (('full', valid), ('protected', [i for i in valid if 0 < i < 5 and i in positions])):
            order = stock.copy()
            for dest, source in zip(slots, sorted(slots, key=lambda i: (-values[i], i)), strict=True):
                order[dest] = source
            orders[f'{name}_{suffix}'] = order
    return orders


def predict(device):
    import importlib.util
    from time import monotonic

    import numpy as np
    import torch
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize

    started = monotonic()
    if (rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABELS))
            or any(inputs.rglob('e180_fresh_d3_panel.parquet'))):
        raise ValueError('The blind model requires the metric runtime and anonymous inputs only')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('This package requested a CUDA runtime')
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(4)
    root = mounted(ASSET.split('/')[1], 'model.py').parent
    for name, checksum in ASSET_PINS.items():
        if digest(root / name) != checksum:
            raise ValueError(f'Changed public TimsTOF v3 asset {name}')
    cfg = json.loads((root / 'config_used.json').read_bytes())
    modules = {}
    for name in ('model', 'features'):
        spec = importlib.util.spec_from_file_location(f'timstof_author_{name}', root / f'{name}.py')
        modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modules[name])
    model = modules['model'].SpectrumCandidateModel(cfg)
    checkpoint = torch.load(root / 'best_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint, strict=True)
    model.to(device).eval()
    features = modules['features']
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=cfg['fp_bits'])
    tautomer = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=8192)
    def fingerprint(smiles, view):
        molecule = Chem.MolFromSmiles(smiles)
        if view == 'training':
            return gen.GetCountFingerprintAsNumPy(molecule).astype(np.float32)
        Chem.RemoveStereochemistry(molecule)
        return gen.GetFingerprintAsNumPy(tautomer.Canonicalize(molecule)).astype(np.float32)

    def tensor(value):
        return torch.as_tensor(value, device=device)

    def spectrum_embedding(scans, view):
        valid, columns = [], []
        for row in scans:
            if view == 'training':
                peak, length, meta, adduct = training_peaks(row, cfg['max_peaks'], cfg['min_peaks'])
            else:
                try:
                    peak, length = features.peaks(row['ms2_mzs'], row['ms2_normalized_intensities'],
                                                  row['precursor_mz'], cfg['max_peaks'])
                except ValueError:
                    continue
                meta, adduct = features.metadata(row['precursor_mz'], row['adduct'], row['ionization_mode'],
                                                  row['collision_energy_ev'])
            if length >= cfg['min_peaks']:
                valid.append(row['spectrum_id'])
                columns.append((peak, length, meta, adduct))
        if not columns:
            return valid, None
        values = model.encode_spectra(*(tensor(np.stack(c)) for c in zip(*columns, strict=True)))[0]
        if not torch.isfinite(values).all():
            raise ValueError('Non-finite spectrum embedding')
        return valid, values

    groups = read_scans()
    slate = first_formula_slots(groups)
    donors = matching_donors(groups)
    predictions = {}
    with torch.inference_mode():
        for q, case in slate.items():
            group = groups[q]
            scans = {'real': group}
            donor = donors.get(q)
            if donor:
                scans['wrong'] = [dict(row, ms2_mzs=wrong['ms2_mzs'],
                                       ms2_normalized_intensities=wrong['ms2_normalized_intensities'])
                                  for row, wrong in zip(group, groups[donor['id']], strict=True)]
            scores, valid = {}, {}
            for view in VIEWS:
                structures = model.encode_molecules(tensor(np.stack([fingerprint(s, view) for s in case['c41']])))
                for source, spectra in scans.items():
                    valid[f'{view}_{source}'], encoded = spectrum_embedding(spectra, view)
                    if encoded is None:
                        scores.update({f'{view}_{source}_{agg}': [None] * BUDGET for agg in AGGREGATIONS})
                        continue
                    cosine = encoded @ structures.T
                    scores[f'{view}_{source}_max'] = cosine.amax(dim=0).cpu().tolist()
                    scores[f'{view}_{source}_mean'] = cosine.mean(dim=0).cpu().tolist()
            predictions[q] = dict(donor=donor, valid=valid, scores=scores,
                                  orders=rank_orders(scores, case['positions']))
    payload = emit(out / f'{STEM}_predictions.json', predictions)
    seal = dict(status='sealed', policy=POLICY, pins=PINS, cases=CASES, scans=SCANS, paired=len(donors),
                device=device, torch=torch.__version__, rdkit=rdBase.rdkitVersion, no_labels=True,
                competition_submission=False, predictions_sha256=payload, seconds=monotonic() - started)
    emit(out / f'{STEM}_seal.json', seal)
    print(json.dumps(seal), flush=True)


def grade(prediction, seal_sha, labels, snapshot=None):
    import csv

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    if snapshot is None:
        path = mounted(prediction.split('/')[1], f'{STEM}_seal.json')
        seal = checked(path, seal_sha)
        outputs = checked(path.with_name(f'{STEM}_predictions.json'), seal['predictions_sha256'])
    else:
        echoed = tuple(zlib.decompress(b64decode(blob, validate=True)) for blob in snapshot)
        if sha256(echoed[0]).hexdigest() != seal_sha:
            raise ValueError('Transferred blind seal did not match its exact original')
        seal = json.loads(echoed[0])
        if sha256(echoed[1]).hexdigest() != seal['predictions_sha256']:
            raise ValueError('Transferred predictions did not match the original sealed hash')
        outputs = json.loads(echoed[1])
    if (seal['status'], seal['policy'], seal['pins'], seal['cases'], seal['scans'], seal['no_labels'],
            seal['competition_submission']) != ('sealed', POLICY, PINS, CASES, SCANS, True, False):
        raise ValueError('Expected blind fixed-protocol predictions')
    path = mounted(labels['ref'].split('/')[1], 'e180121_score_only_labels_seal.json')
    label_seal = checked(path, labels['seal_sha256'])
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', CASES, QUERY, labels['label_sha256']):
        raise ValueError('Score-only label custody differed')
    truth = checked(path.with_name(LABELS), labels['label_sha256'])
    groups = read_scans()
    slate = first_formula_slots(groups)
    donors = matching_donors(groups)
    if outputs.keys() != truth.keys() or outputs.keys() != slate.keys() or len(donors) != seal['paired']:
        raise ValueError('Blind score roster changed')
    panel = mounted(NP_PANEL.split('/')[1], 'panel.parquet')
    # The panel bundles a copy of the folds, so a recursive lookup by folds slug alone is ambiguous.
    roster = panel.with_name(FOLDS.split('/')[1]) / 'structures.parquet'
    if digest(roster) != '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8':
        raise ValueError('The panel-bundled identity-fold table changed')
    if json.loads(roster.with_name('SUMMARY.json').read_bytes())['train_sha256'] != TRAIN_SHA:
        raise ValueError('Author identity-fold source changed')
    folds = pq.read_table(roster, columns=['inchikey14', 'fold_identity']).to_pydict()
    fit = {k for k, fold in zip(folds['inchikey14'], folds['fold_identity'], strict=True) if fold != 0}
    excluded = set(pq.read_table(panel, columns=['molecule'])['molecule'].to_pylist())
    fit.difference_update(excluded)
    if (len(fit), len(excluded)) != (220455, 250):
        raise ValueError('The publicly reported fit and panel counts did not reproduce')
    identify = identity_function()
    rows = []
    for q, outcome in outputs.items():
        label = truth[q]
        target = identify(label['smiles'])
        key, atoms = label['official_identity']
        if target != (key, tuple(tuple(atom) for atom in atoms)) or label['identity_disjoint'] is not True:
            raise ValueError('Truth identity failed its independent custody')
        donor = donors.get(q)
        expected = {f'{view}_{source}_{agg}' for view in VIEWS for agg in AGGREGATIONS
                    for source in (('real', 'wrong') if donor else ('real',))}
        order = rank_orders(outcome['scores'], slate[q]['positions'])
        if expected != outcome['scores'].keys() or outcome['orders'] != order or outcome['donor'] != donor:
            raise ValueError('Independent ranking found altered candidate slots or control')
        identities = list(map(identify, slate[q]['c41']))
        ranks = {name: next((rank for rank, i in enumerate(indices, 1) if identities[i] == target), 0)
                 for name, indices in order.items()}
        molecule = Chem.MolFromSmiles(label['smiles'])
        raw_key = Chem.MolToInchiKey(molecule)[:14]
        if not raw_key or any(bool(rank) != bool(ranks['c41']) for rank in ranks.values()):
            raise ValueError('The score changed truth membership or could not normalize the exposure key')
        scaffold = label['generic_scaffold']
        ranks.update({k: None for k in (f'{v}_wrong_{a}_{s}' for v in VIEWS for a in AGGREGATIONS
                                        for s in ('full', 'protected')) if k not in ranks})
        rows.append(dict(molecule_id=q, scaffold=scaffold or f'acyclic:{key}', in_author_fit_roster=key in fit or raw_key in fit,
                         donor=donor['id'] if donor else None, gap_ppm=donor['max_gap_ppm'] if donor else None,
                         donor_same_scaffold=bool(donor and scaffold and truth[donor['id']]['generic_scaffold'] == scaffold),
                         **ranks))
    if (sum(r['c41'] == 1 for r in rows), sum(0 < r['c41'] <= 5 for r in rows),
            sum(r['c41'] > 0 for r in rows)) != (85, 105, 108):
        raise ValueError('The fixed stock baseline changed')
    pairs = [(f'{view}_real_{agg}_{scope}', f'{view}_wrong_{agg}_{scope}')
             for view in VIEWS for agg in AGGREGATIONS for scope in ('full', 'protected')]
    cohorts = {
        'all': rows,
        'outside_declared_fit_keys': [r for r in rows if not r['in_author_fit_roster']],
        'paired': [r for r in rows if r['donor']],
        'paired_distinct_scaffold': [r for r in rows if r['donor'] and not r['donor_same_scaffold']],
        'paired_at_10ppm': [r for r in rows if r['donor'] and r['gap_ppm'] <= 10.],
    }
    metrics = {}
    for name, group in cohorts.items():
        selected = [('c41', 'c41'), *((arm, 'c41') for arm, _ in pairs)]
        if name.startswith('paired'):
            selected += pairs + [(wrong, 'c41') for _, wrong in pairs]
        metrics[name] = dict(cases=len(group), comparisons={f'{a}_vs_{b}': summary(group, a, b)
                                                          for a, b in selected} if group else {})
    table = out / f'{STEM}_rows.csv'
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / f'{STEM}_result.json', dict(status='scored', seal_sha256=seal_sha, prediction=prediction,
                                          rows_sha256=digest(table), metrics=metrics, exposure=EXPOSURE,
                                          competition_submission=False))


def build(out, *, owner='jiyujia', device='cpu', capsule=None, prediction=None, seal=None, snapshot=None, variant=None):
    import base64
    import zlib
    from sys import path

    path.insert(0, str(FRONTIER / 'formula_fiddle'))
    import catalog_e180121_pubchem as prior

    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    inventory = json.loads((REFS / '075-native-hard-anchor-e180121-2026-11-29.json').read_bytes())
    candidate_pin = inventory['prediction']['candidate_sha256']
    archived = capsule or Path(inventory['package']['path']) / 'run.py'
    raw = archived.read_bytes()
    if sha256(raw).hexdigest() != inventory['package']['runtime_sha256']:
        raise ValueError('The historical candidate source changed')
    candidate_blob = literals(raw.decode(), 'CANDIDATE_PAYLOAD')['CANDIDATE_PAYLOAD']
    if sha256(zlib.decompress(base64.b64decode(candidate_blob, validate=True))).hexdigest() != candidate_pin:
        raise ValueError('Wrong frozen C34/C41 candidate payload')

    variant = variant or {}
    slug = variant.get('slug', SLUG)
    mounts, datasets = [prior.BLIND], [common['WHEEL'] + '/1']
    constants = {name: getattr(prior, name) for name in
                 ('BUDGET', 'BLIND', 'CASES', 'ENERGY_COUNTS', 'ION', 'MANIFEST', 'QUERY', 'SCANS')}
    constants.update({name: globals()[name] for name in
                      ('ASSET', 'FOLDS', 'NP_PANEL', 'TRAIN_SHA', 'ASSET_PINS', 'STEM', 'LABELS', 'VIEWS',
                       'AGGREGATIONS', 'POLICY', 'EXPOSURE')})
    constants.update(variant.get('constants', {}))
    constants.update(CANDIDATE_PAYLOAD=candidate_blob, CANDIDATE_PIN=candidate_pin,
                     PINS=dict(asset=constants['ASSET'], assets=constants['ASSET_PINS'], query=prior.QUERY, c34=prior.C34,
                               c41=prior.C41, candidates=candidate_pin))
    utility = [getsource(getattr(prior, name)) for name in ('checked', 'digest', 'emit', 'hill', 'mounted', 'blind_query')]
    utility.extend((functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                    functions(FRONTIER / 'metgenx/external_blind.py', ('first_formula_slots',)).replace(
                        '    from c39_request_cache import identity_function\n', ''),
                    *(getsource(fn) for fn in (read_scans, matching_donors, rank_orders))))
    if prediction or seal or snapshot:
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]+/' + slug + r'/[1-9][0-9]*', prediction or '') or not re.fullmatch(
                r'[0-9a-f]{64}', seal or ''):
            raise ValueError('Scoring requires the exact blind run and its seal SHA-256')
        receipt = json.loads((REFS / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
        if receipt['scorer_status'] != 'COMPLETE' or receipt['label_seal']['query_sha256'] != prior.QUERY:
            raise ValueError('Independent truth is unavailable')
        labels = dict(ref=receipt['scorer'], seal_sha256=receipt['result']['score_only_label_seal_sha256'],
                      label_sha256=receipt['label_seal']['label_sha256'])
        slug += '-score'
        stock = None
        if snapshot is None:
            mounts += [prediction]
        else:
            stem = constants['STEM']
            seal_bytes = (snapshot / f'{stem}_seal.json').read_bytes()
            scores_bytes = (snapshot / f'{stem}_predictions.json').read_bytes()
            original = json.loads(seal_bytes)
            if (sha256(seal_bytes).hexdigest() != seal or original['pins'] != constants['PINS']
                    or original['policy'] != constants['POLICY'] or original['no_labels'] is not True
                    or sha256(scores_bytes).hexdigest() != original['predictions_sha256']):
                raise ValueError('The same-team anonymous assessment transfer did not match the exact sealed output')
            stock = tuple(common['pack'](blob)[0] for blob in (seal_bytes, scores_bytes))
        mounts += [labels['ref']]
        datasets.extend((FOLDS, NP_PANEL))
        device = 'cpu'
        body = [functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade),
                f'grade({prediction!r}, {seal!r}, {labels!r}, {stock!r})']
    else:
        destination = mounts if variant.get('notebook_asset') else datasets
        destination.append(constants['ASSET'])
        body = [*(getsource(fn) for fn in variant.get('predict_functions', (training_peaks, predict))),
                f'predict({device!r})']
    header = ('from base64 import b64decode\nfrom collections import Counter, defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nimport json\n'
              'from math import isfinite, log, log1p\nfrom pathlib import Path\nimport re, subprocess, sys, zlib\n'
              'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")')
    program = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                             '\n'.join(f'{k} = {v!r}' for k, v in constants.items()), *utility, *body)) + '\n'
    compile(program, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=device == 'cuda', enable_internet=False,
                competition_sources=[], dataset_sources=datasets, kernel_sources=mounts,
                docker_image=run_path(str(FRONTIER / 'marlin/build.py'))['IMAGE'])
    if device == 'cuda':
        meta['machine_shape'] = 'NvidiaTeslaT4'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], device=device, mounts=mounts, datasets=datasets,
                runtime_sha256=sha256(program.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--capsule', type=Path)
    parser.add_argument('--prediction')
    parser.add_argument('--seal')
    parser.add_argument('--snapshot', type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
