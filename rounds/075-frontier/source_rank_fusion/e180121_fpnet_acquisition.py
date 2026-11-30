"""Build label-free native eV counterfactuals on the archived E180121 C41 slate."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_native_glycan_ce as cohort
import los_e18057_fpnet_cache as release
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e180121-fpnet-acquisition'
STEM = 'e180121_fpnet_acquisition'
VIEWS = ('native', 'missing', 'permuted')
SLOTS = ('full', 'protected')
ENERGY_COUNTS = {20.: 65, 40.: 120, 60.: 114}
BUDGET = 25
CPU_BUDGET_SECONDS = 20 * 60
ASSETS = f'{release.ASSETS}/9'
FOLD = f'{release.FOLD}/5'
LABELS = 'e180121_score_only_labels.json'
POLICY = (
    'The exact archived C41 PubChem branch supplies the same literal 25 candidates and stock control for every query. '
    'Freeze the published C34 A/B plus half Fold0 checkpoints, ordered bits, raw fingerprint dot product and '
    'per-scan and merged-spectrum helper. Only change the FPNet input derived from collision_energy_ev. '
    'Use measured eV, native missing encoding, and a deterministic permutation of recorded eV within each query. '
    'The permutation keeps the per-query energy multiset and merged-view mean. All arms use identical measured '
    'peaks, mass, adduct, instrument, scan order, merged count, and literal candidates. Full ranks all scoreable '
    'slots. Protected ranks only scoreable slots within original ranks 2–5 sharing the first neutral C34 formula. '
    'Use original C41 order for tied scores and unscoreable slots. The primary comparison is full native vs missing; '
    'native vs permuted on variable-energy queries checks per-scan alignment. No weight fitting or calibration.'
)
EXPOSURE = (
    'Published E180121 acquisitions are independent of the CASMI2022 Orbitrap panel. Existing score-only labels '
    'check E180121 identity and scaffold overlap with NP234 and WHUF. This check does not audit pretraining '
    'exposure to E180121 in the inherited A, B or Fold0 checkpoints. C41 is the archived PubChem branch of '
    'the .511 pipeline. Its candidate supply was selected using the original spectrum metadata, so measured '
    'scores can benefit from that selection. The experiment measures conditional ranking inside this branch.'
)


def scan_groups(inputs):
    import pyarrow.parquet as pq

    path = mounted(inputs, 'e180_blind_input.json', BLIND.split('/')[1])
    seal = json.loads(checked(path, QUERY_SEAL).read_bytes())
    query = checked(path.with_name('test.parquet'), QUERY_SHA)
    if (seal['molecules'], seal['spectra'], seal['sha256']['test.parquet']) != (CASES, SCANS, QUERY_SHA):
        raise ValueError('Expected the published anonymous E180121 inventory')
    fields = ('molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'ionization_mode', 'precursor_mz',
              'collision_energy_orig', 'collision_energy_orig_units', 'collision_energy_ev',
              'ms2_mzs', 'ms2_normalized_intensities')
    groups, energies, scan_ids = defaultdict(list), Counter(), set()
    for row in pq.read_table(query, columns=list(fields)).to_pylist():
        energy = float(row['collision_energy_orig'])
        if (row['spectrum_id'] in scan_ids or row['instrument_type'] != 'timsTOF'
                or row['adduct'] != '[M+H]+' or row['ionization_mode'] != 'positive'
                or row['collision_energy_orig_units'] != 'eV' or energy not in ENERGY_COUNTS
                or row['collision_energy_ev'] != [energy] or not 0 < row['precursor_mz'] < 10000
                or not row['ms2_mzs'] or len(row['ms2_mzs']) != len(row['ms2_normalized_intensities'])):
            raise ValueError('Changed measured single-eV timsTOF spectrum')
        groups[row['molecule_id']].append(row)
        scan_ids.add(row['spectrum_id'])
        energies[energy] += 1
    if len(groups) != CASES or len(scan_ids) != SCANS or energies != ENERGY_COUNTS or max(map(len, groups.values())) > 16:
        raise ValueError('Unexpected measured scan census or C34 scan limit')
    return groups


def permute(ids, energies):
    order = sorted(range(len(ids)), key=lambda i: (energies[i], ids[i]))
    shift = max(Counter(energies).values())
    mapped = list(energies)
    for target, source in zip(order, order[shift:] + order[:shift], strict=True):
        mapped[target] = energies[source]
    return mapped


def slot_orders(scores, eligible):
    if set(scores) != set(VIEWS) or any(len(values) != BUDGET for values in scores.values()):
        raise ValueError('Unexpected score vector extent')
    indices = [i for i, value in enumerate(scores['native']) if value is not None]
    stock = list(range(BUDGET))
    result = {'c41': stock}
    for view in VIEWS:
        values = scores[view]
        if ([i for i, value in enumerate(values) if value is not None] != indices
                or any(not isfinite(values[i]) for i in indices)):
            raise ValueError('The scoreable candidate slots changed between eV arms')
        for arm, slots in zip(SLOTS, (indices, [i for i in indices if i in eligible]), strict=True):
            order = stock.copy()
            for position, source in zip(slots, sorted(slots, key=lambda i: (-values[i], i)), strict=True):
                order[position] = source
            result[f'{arm}_{view}'] = order
    return result


def predict(inputs, out, pins):
    from time import monotonic

    import numpy as np
    import torch
    from rdkit import RDLogger

    started = monotonic()
    if any(inputs.rglob(LABELS)) or any(inputs.rglob('e180_fresh_d3_panel.parquet')):
        raise ValueError('The blind predictor must not mount answer-bearing E180121 inputs')
    model_dir = mounted(inputs, 'fpnet_0.pt', ASSETS.split('/')[1], 'casmi26-v3-models').parent
    fold = mounted(inputs, 'fpnet_fold0.pt', FOLD.split('/')[1])
    checkpoints = [model_dir / 'fpnet_0.pt', model_dir / 'fpnet_1.pt', fold]
    for path in checkpoints:
        checked(path, CHECKPOINTS[path.name])
    source = model_dir / 'code'
    for name, pin in V3_HASHES.items():
        checked(source / 'casmi' / name, pin)
    sys.path.insert(0, str(source))
    from casmi import chem, fpnet

    bits_path = mounted(inputs, 'fp_bits.npy', ASSETS.split('/')[1], 'casmi26-v2-pool')
    bits = np.load(checked(bits_path, BIT_PIN), allow_pickle=False)
    if (bits.shape != (N_BITS,) or not np.issubdtype(bits.dtype, np.integer)
            or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS or len(np.unique(bits)) != N_BITS
            or not np.array_equal(bits, np.load(checked(fold.with_name('fp_bits.npy'), BIT_PIN), allow_pickle=False))):
        raise ValueError('Original C34 ordered raw bits differed')
    torch.set_num_threads(4)
    RDLogger.DisableLog('rdApp.*')
    bank = fpnet.ModelBank([str(path) for path in checkpoints], device='cpu')
    if bank.nbits != N_BITS or any(model.nbits != N_BITS for model in bank.models):
        raise ValueError('Original checkpoint bit width differed')
    groups = scan_groups(inputs)
    slate = first_formula_slots(groups)

    @lru_cache(maxsize=4096)
    def fingerprint(smiles):
        raw = chem.raw_fingerprint(smiles)
        return np.asarray(raw[bits], dtype=np.float32) if raw is not None else None

    records = {}
    for q, case in slate.items():
        if monotonic() - started > CPU_BUDGET_SECONDS:
            raise TimeoutError(f'CPU time budget reached after {len(records)}/{CASES} full queries')
        scans = groups[q]
        ids = [row['spectrum_id'] for row in scans]
        native = [row['collision_energy_ev'][0] for row in scans]
        permuted = permute(ids, native)
        spectra = [dict(mz=np.asarray(r['ms2_mzs'], np.float64), it=np.asarray(r['ms2_normalized_intensities'], np.float64),
                        mode=1, adduct=r['adduct'], prec=float(r['precursor_mz']), ce=ce, ce_n=1)
                   for r, ce in zip(scans, native, strict=True)]
        vector = molecule_logits(bank, spectra)
        absent = molecule_logits(bank, [dict(scan, ce=np.nan) for scan in spectra])
        shuffled = (molecule_logits(bank, [dict(scan, ce=ce) for scan, ce in zip(spectra, permuted, strict=True)])
                    if permuted != native else vector)
        variants = list(zip(VIEWS, (vector, absent, shuffled), strict=True))
        if any(v.shape != (N_BITS,) or not np.isfinite(v).all() for _, v in variants):
            raise ValueError('Unexpected C34 feature vector')
        bank_bits = [fingerprint(smiles) for smiles in case['c41']]
        eligible = [i for i in case['positions'] if 0 < i < 5]
        scores = {arm: [float(f @ v) if f is not None else None for f in bank_bits] for arm, v in variants}
        records[q] = dict(scan_ids=ids, measured_ev=native, permuted_ev=permuted, eligible=eligible, scores=scores,
                          orders=slot_orders(scores, eligible),
                          max_logit_deltas=dict(missing=float(np.max(np.abs(vector - absent))),
                                                permuted=float(np.max(np.abs(vector - shuffled)))))
        if len(records) % 25 == 0:
            print(f'{len(records)}/{CASES} queries after {monotonic() - started:.1f}s', flush=True)
    prediction_pin = emit(out / f'{STEM}_predictions.json', records)
    seal = dict(status='sealed', pins=pins, policy=POLICY, cases=CASES, scans=SCANS, no_labels=True, device='CPU',
                competition_submission=False, predictions_sha256=prediction_pin, elapsed_seconds=monotonic() - started)
    emit(out / f'{STEM}_seal.json', seal)
    print(json.dumps(seal), flush=True)


def grade(inputs, out, pins, prediction_ref, prediction_pin, labels):
    import csv

    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = mounted(inputs, f'{STEM}_seal.json', prediction_ref.split('/')[1])
    seal = json.loads(checked(path, prediction_pin).read_bytes())
    if (seal['status'] != 'sealed' or seal['pins'] != pins or seal['policy'] != POLICY or seal['device'] != 'CPU'
            or (seal['cases'], seal['scans']) != (CASES, SCANS) or seal['no_labels'] is not True
            or seal['competition_submission'] is not False):
        raise ValueError('Expected independent, fixed-protocol CPU predictions')
    predictions = json.loads(checked(path.with_name(f'{STEM}_predictions.json'), seal['predictions_sha256']).read_bytes())
    path = mounted(inputs, 'e180121_score_only_labels_seal.json', labels['ref'].split('/')[1])
    label_seal = json.loads(checked(path, labels['seal_sha256']).read_bytes())
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', CASES, QUERY_SHA, labels['label_sha256']):
        raise ValueError('Score-only label custody differed')
    truth = json.loads(checked(path.with_name(LABELS), labels['label_sha256']).read_bytes())
    groups = scan_groups(inputs)
    slate = first_formula_slots(groups)
    if slate.keys() != predictions.keys() or slate.keys() != truth.keys():
        raise ValueError('Fixed E180121 rosters differed')
    identify = identity_function()
    rows = []
    for q, case in slate.items():
        record = predictions[q]
        scan_ids = [row['spectrum_id'] for row in groups[q]]
        energy = [row['collision_energy_ev'][0] for row in groups[q]]
        alternate = permute(scan_ids, energy)
        eligible = [i for i in case['positions'] if 0 < i < 5]
        orders = slot_orders(record['scores'], eligible)
        if (record['scan_ids'], record['measured_ev'], record['permuted_ev'], record['eligible'], record['orders']) != (
                scan_ids, energy, alternate, eligible, orders):
            raise ValueError('Independent replay found changed scan, energy or candidate slots')
        if alternate == energy and (record['scores']['native'] != record['scores']['permuted']
                                     or record['max_logit_deltas']['permuted'] != 0.):
            raise ValueError('An identical input changed the corresponding prediction')
        label = truth[q]
        key, atoms = label['official_identity']
        target = (key, tuple(tuple(atom) for atom in atoms))
        if identify(label['smiles']) != target or label['identity_disjoint'] is not True:
            raise ValueError('Official truth identity and panel isolation proof differed')
        identities = list(map(identify, case['c41']))
        ranks = {name: next((j for j, i in enumerate(seq, 1) if identities[i] == target), 0)
                 for name, seq in orders.items()}
        if any(bool(rank) != bool(ranks['c41']) for rank in ranks.values()):
            raise ValueError('A frozen order changed truth coverage')
        rows.append(dict(molecule_id=q, scaffold=label['generic_scaffold'] or f'acyclic:{key}',
                         scaffold_disjoint=label['scaffold_disjoint'], scan_count=len(scan_ids),
                         replaced_evs=sum(a != b for a, b in zip(energy, alternate, strict=True)),
                         scoreable_slots=sum(s is not None for s in record['scores']['native']),
                         protected_slots=sum(record['scores']['native'][i] is not None for i in eligible),
                         max_missing_logit_delta=record['max_logit_deltas']['missing'],
                         max_permuted_logit_delta=record['max_logit_deltas']['permuted'], **ranks))
    stock_cutoffs = [sum(0 < row['c41'] <= k for row in rows) for k in (1, 5, 25)]
    stock_mrr = fsum(1 / row['c41'] for row in rows if row['c41']) / CASES
    if stock_cutoffs != [85, 105, 108] or abs(stock_mrr - .7615172706081796) > 1e-12:
        raise ValueError('Exact archived C41 baseline did not reproduce')
    comparisons = [(f'{slot}_{left}', f'{slot}_{right}') for slot in SLOTS
                   for left, right in (('native', 'missing'), ('native', 'permuted'), ('missing', 'permuted'))]
    comparisons.extend((f'{slot}_{view}', 'c41') for slot in SLOTS for view in VIEWS)
    cohorts = dict(all=rows, variable_energy=[r for r in rows if r['replaced_evs']],
                   cross_panel_scaffold_disjoint=[r for r in rows if r['scaffold_disjoint']],
                   protected_support=[r for r in rows if r['protected_slots'] > 1])
    metrics = {k: {f'{a}_vs_{b}': summary(group, a, b) for a, b in comparisons} if group else {}
               for k, group in cohorts.items()}
    table = out / f'{STEM}_rows.csv'
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / f'{STEM}_result.json', dict(status='scored', pins=pins, prediction_ref=prediction_ref,
                                          prediction_seal_sha256=prediction_pin, labels=labels, cases=CASES, scans=SCANS,
                                          competition_submission=False, policy=POLICY, exposure=EXPOSURE,
                                          primary='all/full_native_vs_full_missing', metrics=metrics,
                                          rows_sha256=digest(table),
                                          elapsed_prediction_seconds=seal['elapsed_seconds']))


def build(out, donor, owner='jiyujia', candidate_dir=None, capsule=None, prediction_ref=None, prediction_seal=None):
    import base64
    import zlib

    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    archive = json.loads((REFS / '075-native-hard-anchor-e180121-2026-11-29.json').read_bytes())
    inventory = archive['prediction']
    candidate_pin = inventory['candidate_sha256']
    if candidate_dir:
        tables = []
        for file, key in (('pc_lists.json', 'c34_sha256'), ('e004_candidate_inputs.json', 'c41_sha256')):
            raw = json.loads(release.checked(candidate_dir / file, inventory['pins'][key]).read_bytes())
            tables.append({q: row['pc'] for q, row in (raw if key == 'c34_sha256' else raw['pubchem']).items()})
        candidate_payload, digest = common['pack'](json.dumps(tables, sort_keys=True, separators=(',', ':')).encode())
        if digest != candidate_pin:
            raise ValueError('The exact historical C34/C41 candidate payload did not reproduce')
    else:
        path = capsule or Path(archive['package']['path']) / 'run.py'
        raw = release.checked(path, archive['package']['runtime_sha256']).read_text()
        candidate_payload = release.literals(raw, 'CANDIDATE_PAYLOAD')['CANDIDATE_PAYLOAD']
        if sha256(zlib.decompress(base64.b64decode(candidate_payload, validate=True))).hexdigest() != candidate_pin:
            raise ValueError('Previously sealed candidate-only payload differs')

    reference = json.loads((REFS / '075-e18057-c34-query-cache-2026-11-28.json').read_bytes())
    released = reference['seal']['source']
    if released['runtime_source_sha256'] != release.literals((FRONTIER / 'virtual_np/score.py').read_text(),
                                                            'V3_HASHES')['V3_HASHES']:
        raise ValueError('Previously verified CPU source fingerprint differed')
    book = json.loads(release.checked(donor, release.DONOR_PIN).read_bytes())
    wrapper = release.literals(''.join(book['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = zlib.decompress(base64.b64decode(wrapper['FROZEN_B64'], validate=True))
    if sha256(inner).hexdigest() != wrapper['FROZEN_SHA256']:
        raise ValueError('The native C34 source was not extracted intact')
    cell = ''.join(json.loads(inner)['cells'][34]['source'])
    helper = release.function(release.literals(cell, 'CORE')['CORE'], 'molecule_logits')
    if sha256(cell.encode()).hexdigest() != release.CELL_PIN or sha256(helper.encode()).hexdigest() != release.HELPER_PIN:
        raise ValueError('Original C34 helper differs from the verified CPU implementation')

    constants = {k: globals()[k] for k in ('STEM', 'VIEWS', 'SLOTS', 'ENERGY_COUNTS', 'BUDGET', 'ASSETS', 'FOLD',
                                          'LABELS', 'POLICY', 'EXPOSURE', 'CPU_BUDGET_SECONDS')}
    constants.update({k: getattr(cohort, k) for k in ('BLIND', 'QUERY_SEAL', 'QUERY_SHA', 'CASES', 'SCANS')})
    constants.update({k: getattr(release, k) for k in ('BIT_PIN', 'N_BITS', 'CHECKPOINTS')})
    constants.update(V3_HASHES=released['runtime_source_sha256'], CANDIDATE_PAYLOAD=candidate_payload,
                     CANDIDATE_PIN=candidate_pin)
    pins = dict(blind=cohort.BLIND, blind_seal_sha256=cohort.QUERY_SEAL, query_sha256=cohort.QUERY_SHA,
                archive=cohort.C41_REF, candidate_payload_sha256=candidate_pin, c41_sha256=inventory['pins']['c41_sha256'],
                c34_sha256=inventory['pins']['c34_sha256'], model_assets=ASSETS, fold_assets=FOLD,
                donor_sha256=release.DONOR_PIN, helper_sha256=release.HELPER_PIN, bits_sha256=release.BIT_PIN,
                checkpoint_sha256=release.CHECKPOINTS, source_sha256=released['runtime_source_sha256'])
    if pins['c41_sha256'] != cohort.C41_SHA or inventory['query_sha256'] != cohort.QUERY_SHA:
        raise ValueError('Candidate archive was not the intended E180121 C41 source')
    util = run_path(str(FRONTIER / 'formula_fiddle/catalog_prior.py'))
    code = [getsource(fn) for fn in (release.digest, release.checked, release.mounted, util['emit'], util['hill'])]
    code.append(functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)))
    code.append(functions(FRONTIER / 'metgenx/external_blind.py', ('first_formula_slots',)).replace(
        '    from c39_request_cache import identity_function\n', ''))
    code.extend(getsource(fn) for fn in (scan_groups, permute, slot_orders))
    slug, mounts, datasets = SLUG, [cohort.BLIND], [common['WHEEL'] + '/1']
    if prediction_ref or prediction_seal:
        if (not re.fullmatch(r'[a-z0-9][a-z0-9_-]+/' + SLUG + r'/[1-9][0-9]*', prediction_ref or '')
                or not re.fullmatch('[a-f0-9]{64}', prediction_seal or '')):
            raise ValueError('Pass an exact blind prediction ref and seal checksum together')
        receipt = json.loads((REFS / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
        if receipt['scorer_status'] != 'COMPLETE' or receipt['label_seal']['query_sha256'] != cohort.QUERY_SHA:
            raise ValueError('Independent grade reference is unavailable')
        labels = dict(ref=receipt['scorer'], seal_sha256=receipt['result']['score_only_label_seal_sha256'],
                      label_sha256=receipt['label_seal']['label_sha256'])
        slug += '-score'
        mounts += [prediction_ref, labels['ref']]
        code.extend((functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade),
                     f'grade(inputs, out, {pins!r}, {prediction_ref!r}, {prediction_seal!r}, {labels!r})'))
        artifacts = [f'{STEM}_result.json', f'{STEM}_rows.csv']
    else:
        datasets += [ASSETS, FOLD]
        code.extend(('import numpy as np', helper, getsource(predict), f'predict(inputs, out, {pins!r})'))
        artifacts = [f'{STEM}_predictions.json', f'{STEM}_seal.json']
    header = ('from base64 import b64decode\nfrom collections import Counter, defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest, sha256\n'
              'import json\nfrom math import fsum, isfinite\nfrom pathlib import Path\n'
              'import re, subprocess, sys, zlib\ninputs = Path("/kaggle/input")\nout = Path("/kaggle/working")')
    program = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{key} = {value!r}' for key, value in constants.items()), *code)) + '\n'
    compile(program, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=datasets,
                kernel_sources=mounts, competition_sources=[], docker_image=common['IMAGE'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=meta['id'], status='packaged', device='CPU', push_performed=False, competition_submission=False,
                cpu_budget_seconds=CPU_BUDGET_SECONDS, mounts=mounts, datasets=datasets, artifacts=artifacts,
                runtime_sha256=sha256(program.encode()).hexdigest(), metadata_sha256=sha256(metadata).hexdigest(),
                pins=pins, policy=POLICY, exposure=EXPOSURE)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--donor', type=Path, default=Path('/private/tmp/enveda-1128-e18057-confirm/gpu/experiment.ipynb'))
    cli.add_argument('--owner', default='jiyujia')
    cli.add_argument('--candidate-dir', type=Path)
    cli.add_argument('--capsule', type=Path)
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
