"""Package frozen v80 native sodium scoring and a separate Kaggle grade."""

import argparse
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re

import sodium_v80_acquisition_archive as acquisition
import sodium_v80_terminal_transfer as terminal
from real_trace_build import functions
from sim_to_real_glacier_throughput import GLACIER, IMAGE, PINS, WHEELS


HERE = Path(__file__).resolve().parent
OWNER = acquisition.OWNER
SLUG = 'enveda-075-riken64-native-sodium-glacier'
ANCHORS, SCANS, PAIRS = 64, 112, 4
BUDGET_SECONDS, MARGIN = 420, .05
SEAL = 'sodium_native_glacier_seal.json'
MOVES = 'sodium_native_glacier_moves.json'
RESULT = 'sodium_native_glacier_grade.json'
ENERGY_COLUMNS = ('collision_energy_orig', 'collision_energy_orig_units', 'collision_energy_ev')
POLICY = (
    'Use the frozen v80 GLACIER runner and weights to score measured native [M+Na]+ under original FT '
    'precursor, instrument and CE with original entropy scoring and mean of covered scans. Primary comparison '
    'is exact v80 stock versus all measured real scans for all 64 fixed cases. Hold the head, slate membership '
    'and every position outside original same-formula positions 2–5 fixed. Only act on the archived complete '
    'no-APEX weak-library route and require finite scores for every movable candidate. Move at most one '
    'winner to the first movable position when its GLACIER score leads the runner-up by at least .05. '
    'The frozen 10 ppm same-device other-scaffold control substitutes only donor peak arrays for the '
    'anchor peak arrays, so both arms use identical model conditioning. No candidate supply or submission.'
)


@lru_cache(maxsize=512)
def neutral_formula(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    return CalcMolFormula(mol)


def movable_positions(slate, eligible):
    formula = neutral_formula(slate[0]) if eligible else None
    if formula is None:
        return []
    positions = [i for i, smi in enumerate(slate[1:5], 1) if neutral_formula(smi) == formula]
    return positions if len(positions) >= 2 else []


def raw_scan(row):
    if (row['ionization_mode'] != 'positive' or row['adduct'] != ADDUCT or not is_ft(norm(row['instrument_type']))
            or not math.isfinite(row['precursor_mz']) or row['precursor_mz'] <= 40 or peaks(row, True) is None):
        raise ValueError('Native GLACIER expects a usable positive FT sodium scan')
    mz, intensity = (row[key] for key in SCANS_COLUMNS)
    if len(mz) != len(intensity):
        raise ValueError('Malformed frozen peak arrays')
    return dict(mode=1, adduct=row['adduct'], instrument=row['instrument_type'], prec=row['precursor_mz'],
                ce_orig=row[ENERGY_COLUMNS[0]], ce_units=row[ENERGY_COLUMNS[1]], ce_ev=row[ENERGY_COLUMNS[2]],
                mz=mz, it=intensity)


def sodium_scans(inputs, config, aliases, stock):
    archive = config['archive']
    bridge_path = pin(kernel_file(inputs, archive['bridge_ref'], BRIDGE_SEAL), archive['bridge_pin'])
    bridge = json.loads(bridge_path.read_bytes())
    if (bridge != config['bridge'] or bridge['output_sha256']['test.parquet'] != archive['query_pin']
            or {f'm_{alias}' for alias in aliases} != stock.keys()):
        raise ValueError('Masked v80 stock and anonymous measured bridge differ')
    columns = ['molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
               *ENERGY_COLUMNS, *SCANS_COLUMNS]
    scans = pq.read_table(pin(bridge_path.with_name('test.parquet'), archive['query_pin']), columns=columns)
    if scans.num_rows != SCANS:
        raise ValueError('Unexpected anonymous measured scan count')
    grouped = defaultdict(dict)
    for record in scans.to_pylist():
        mid, sid = record['molecule_id'], record['spectrum_id']
        if mid not in stock or sid in grouped[mid]:
            raise ValueError('Unexpected anonymous scan identity')
        grouped[mid][sid] = record
    result = {}
    for alias, query in aliases.items():
        mid = f'm_{alias}'
        rows = grouped[mid]
        sid = 's_' + code_hash(f"{TRANSFER_SEED}/scan/{query['offset']}")[:24]
        if (sid not in rows or len(rows) not in (1, 2)
                or any(norm(row['instrument_type']) != query['device'] for row in rows.values())):
            raise ValueError('The original sodium anchor or companion changed')
        anchor = rows[sid]
        if projected_scan(anchor, anchor['precursor_mz']) != query['scan']:
            raise ValueError('Bridge anchor and the label-free matching projection differ')
        result[mid] = {'real': [raw_scan(row) for row in rows.values()]}
        if query['donor'] is not None:
            donor = query['donor'][1]
            mass = anchor['precursor_mz']
            wrong = peaks(donor, True)
            if (donor['adduct'] != ADDUCT or abs(donor['precursor_mz'] - mass) > mass * 1.000001e-5
                    or wrong is None or near_replica(peaks(anchor, True), wrong)):
                raise ValueError('Original paired donor no longer has distinct peaks within 10 ppm')
            prior = raw_scan(anchor)
            result[mid].update(paired_real=[prior], paired_wrong=[dict(prior, mz=donor[SCANS_COLUMNS[0]],
                                                                       it=donor[SCANS_COLUMNS[1]])])
    if sum('paired_wrong' in row for row in result.values()) != PAIRS:
        raise ValueError('The fixed near-mass matched cohort changed')
    return result


def native_scores(inputs, requests):
    import os
    from tempfile import TemporaryDirectory
    import torch

    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('The predeclared sodium assay requires a Kaggle Tesla T4')
    device = str(torch.cuda.get_device_name(0))
    runner = kernel_file(inputs, GLACIER, 'gl_runner.py')
    wheel_root = kernel_file(inputs, WHEELS, 'ice_runner.py').parent / 'wheels'
    for name, digest in PINS.items():
        pin(runner.parent / name, digest)
    if not requests:
        return {}, dict(device=device, requests=0, finite=0)
    with TemporaryDirectory(prefix='sodium-native-glacier-') as scratch:
        scratch = Path(scratch)
        source, target = scratch / 'request.json', scratch / 'scores.json'
        source.write_text(json.dumps(requests))
        command = [sys.executable, str(runner), str(runner.parent), str(source), str(target), '--device', 'cuda',
                   '--threads', '2', '--bs', '24', '--budget', str(BUDGET_SECONDS), '--quiet', '--site',
                   str(scratch / 'site'), '--wheels', str(wheel_root)]
        environment = dict(os.environ, NUMBA_CACHE_DIR=str(scratch / 'numba'))
        subprocess.run(command, check=True, cwd=scratch, env=environment, timeout=BUDGET_SECONDS + 30,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        meta = json.loads(target.with_suffix('.json.meta.json').read_bytes())
        scores = json.loads(target.read_bytes())
    expected = {row['mid']: set(row['cands']) for row in requests}
    if (meta['status'] != 'ok' or meta['device'] != 'cuda' or meta['rdkit'] != '2025.03.6'
            or meta['n_mols_covered'] != len(expected) or set(scores) != set(expected)
            or any(set(scores[mid]) != cands for mid, cands in expected.items())):
        raise ValueError('Incomplete Kaggle native sodium assay')
    finite = 0
    for entries in scores.values():
        for score in entries.values():
            if score is not None and (type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1):
                raise ValueError('Unexpected native entropy score')
            finite += score is not None
    if finite != meta['n_scored'] or not finite:
        raise ValueError('Native sodium predictions have no reproducible finite scores')
    return scores, dict(device=device, requests=len(expected), candidates=sum(map(len, expected.values())), finite=finite,
                        rdkit=meta['rdkit'], torch=meta['torch'], predictions=meta['n_pred'], seconds=meta['seconds'])


def winner(slate, positions, scores):
    candidates = [slate[i] for i in positions]
    if len(candidates) < 2 or any(scores.get(smi) is None for smi in candidates):
        return None
    ranked = sorted(positions, key=lambda i: (-scores[slate[i]], i))
    return (ranked[0] if scores[slate[ranked[0]]] - scores[slate[ranked[1]]] >= MARGIN
            and ranked[0] != positions[0] else None)


def blind(inputs, out, config):
    verify_runtime()
    stock, _, _, routes, stock_pin = frozen_stock(config['archive'])
    aliases = chosen_aliases(inputs, config['prep'], 'riken', CASES)
    scans = sodium_scans(inputs, config, aliases, stock)
    positions = {mid: movable_positions(slate, routes[mid]['eligible']) for mid, slate in stock.items()}
    requests = [dict(mid=f'{mid}/{arm}', cands=[stock[mid][i] for i in positions[mid]], spectra=records)
                for mid, arms in scans.items() if positions[mid] for arm, records in arms.items()]
    scores, model = native_scores(inputs, requests)
    moves = {mid: {arm: winner(stock[mid], positions[mid], scores.get(f'{mid}/{arm}', {})) for arm in arms}
             for mid, arms in scans.items()}
    actions = Counter(arm for arms in moves.values() for arm, move in arms.items() if move is not None)
    complete = Counter(arm for mid, arms in moves.items() for arm in arms if positions[mid]
                       and all(scores[f'{mid}/{arm}'][stock[mid][i]] is not None for i in positions[mid]))
    seal = dict(status='sealed', policy=POLICY, archive=config['archive'], prep=config['prep'], stock_sha256=stock_pin,
                cases=CASES, scans=SCANS, paired=PAIRS, opportunities=sum(map(bool, positions.values())),
                complete=dict(complete), actions=dict(actions), model=model, model_pins=PINS, labels_mounted=False,
                competition_submission=False, moves_sha256=dump(out / MOVES, moves))
    print(json.dumps(dict(seal_sha256=dump(out / SEAL, seal), **seal), allow_nan=False), flush=True)


def apply_move(slate, positions, pick):
    if pick is None:
        return slate
    if type(pick) is not int or pick not in positions[1:]:
        raise ValueError('Prediction moved a protected stock position')
    ordered = [slate[pick], *(slate[i] for i in positions if i != pick)]
    result = list(slate)
    for i, smi in zip(positions, ordered, strict=True):
        result[i] = smi
    return result


def grade(inputs, out, config):
    verify_runtime()
    ref, digest = config['blind']
    path = pin(kernel_file(inputs, ref, SEAL), digest)
    seal = json.loads(path.read_bytes())
    stock, _, _, routes, stock_pin = frozen_stock(config['archive'])
    if (seal['status'] != 'sealed' or seal['stock_sha256'] != stock_pin or seal['archive'] != config['archive']
            or seal['prep'] != config['prep'] or seal['policy'] != POLICY or seal['labels_mounted'] is not False
            or seal['competition_submission'] is not False or seal['model_pins'] != PINS
            or (seal['cases'], seal['scans'], seal['paired']) != (CASES, SCANS, PAIRS)):
        raise ValueError('Prediction does not bind the exact blind sodium assay')
    moves = json.loads(pin(path.with_name(MOVES), seal['moves_sha256']).read_bytes())
    aliases = chosen_aliases(inputs, config['prep'], 'riken', CASES)
    if moves.keys() != stock.keys() or moves.keys() != {f'm_{alias}' for alias in aliases}:
        raise ValueError('Detached grade case coverage differs')
    offsets = {case['offset'] for case in aliases.values()}
    offsets.update(case['donor'][0] for case in aliases.values() if case['donor'] is not None)
    truth = fetch(pq.ParquetFile(source_train(inputs)), offsets, (*META_COLUMNS, 'ionization_mode'))
    identify, chemistry = identity_function(), chemistry_factory()
    rows, all_ids = [], set()
    for alias, case in aliases.items():
        mid = f'm_{alias}'
        label = truth[case['offset']]
        answer = identify(label['normalized_smiles'])
        info = chemistry(label['normalized_smiles'])
        if (answer is None or answer in all_ids or info is None or not info[2] or label['adduct'] != ADDUCT
                or channel(label) != ('riken', case['device']) or norm(label['ionization_mode']) != 'positive'
                or label['precursor_mz'] != case['scan']['precursor_mz']):
            raise ValueError('Measured source-held sodium truth differs')
        all_ids.add(answer)
        arms = {'real'}
        if case['donor'] is not None:
            donor = truth[case['donor'][0]]
            description = chemistry(donor['normalized_smiles'])
            if (description is None or not description[2] or description[0] == info[0] or description[1] == info[1]
                    or channel(donor) != ('riken', case['device']) or donor['adduct'] != ADDUCT):
                raise ValueError('Detached near-mass donor is not a different scaffold on the same device')
            arms.update(('paired_real', 'paired_wrong'))
        if moves[mid].keys() != arms:
            raise ValueError('Paired control coverage differs')
        slate = stock[mid]
        positions = movable_positions(slate, routes[mid]['eligible'])
        original = list(map(identify, slate))
        if None in original or len(set(original)) != len(original):
            raise ValueError('Original stock failed metric identity verification')
        stock_rank = original.index(answer) + 1 if answer in original else 0
        row = dict(scaffold=info[1], stock=stock_rank, opportunity=bool(positions),
                   truth_in_scope=stock_rank - 1 in positions)
        for arm in sorted(arms):
            order = list(map(identify, apply_move(slate, positions, moves[mid][arm])))
            row[arm] = order.index(answer) + 1 if answer in order else 0
        rows.append(row)
    stock_metrics = metrics(rows, 'stock', 'stock')
    expected = config['previous_stock']
    if (stock_pin != config['stock_sha256'] or seal['opportunities'] != sum(row['opportunity'] for row in rows)
            or any(stock_metrics[k] != expected[k] for k in ('n', 'top1', 'top25'))
            or not math.isclose(stock_metrics['mrr25'], expected['mrr25'], rel_tol=0, abs_tol=1e-12)):
        raise ValueError('Independent detached stock baseline no longer agrees')
    paired = [row for row in rows if 'paired_real' in row]
    result = dict(status='verified', policy=POLICY, stock=stock_metrics, stock_sha256=stock_pin,
                  blind_seal_sha256=digest, primary=metrics(rows, 'real', 'stock'),
                  scoreable=metrics([row for row in rows if row['opportunity']], 'real', 'stock'),
                  answer_in_movable_positions=sum(row['truth_in_scope'] for row in rows),
                  paired_real=metrics(paired, 'paired_real', 'stock'), paired_wrong=metrics(paired, 'paired_wrong', 'stock'),
                  paired_real_vs_wrong=metrics(paired, 'paired_real', 'paired_wrong'), actions=seal['actions'],
                  individual_rows_exported=False, competition_submission=False)
    print(json.dumps(dict(result_sha256=dump(out / RESULT, result), **result), allow_nan=False), flush=True)


def exact_inputs():
    def receipt(name, expected_status):
        value = json.loads((acquisition.REFS / f'075-msg-sodium-riken-{name}-2026-11-30.json').read_bytes())
        if (value['status'] != expected_status or value['kaggle_status'] != 'COMPLETE' or value['competition_submission']
                or value['internet'] or not value['private']):
            raise ValueError(f'Expected verified exact RIKEN sodium {name}')
        return value

    bridge = receipt('bridge-v2', 'VERIFIED_BRIDGE')
    archive = receipt('v80-source-held', 'VERIFIED_ARCHIVE')
    scorer = receipt('terminal-score', 'VERIFIED')
    source = archive['result']
    score = scorer['result']
    if (bridge['ref'] != f'{OWNER}/{acquisition.bridge_slug("riken")}/2'
            or archive['ref'] != f'ccjjllt/{acquisition.archive_slug("riken")}/1'
            or scorer['ref'] != f'{OWNER}/{terminal.shadow_slug("riken").removesuffix("-shadow")}-score/1'
            or source['bridge_sha256'] != bridge['aggregate_sha256']
            or source['query_sha256'] != bridge['result']['output_sha256']['test.parquet']
            or (source['cases'], source['scans'], score['paired']['stock']['n']) != (ANCHORS, SCANS, PAIRS)
            or bridge['result']['labels_exported'] or score['individual_rows_exported']):
        raise ValueError('Exact stock, bridge, and detached reference do not agree')
    lineage = dict(archive_ref=archive['ref'], archive_pin=archive['aggregate_sha256'], gpu_pin=source['gpu_archive_sha256'],
                   query_pin=source['query_sha256'], bridge_ref=bridge['ref'], bridge_pin=source['bridge_sha256'])
    return dict(archive=lineage, bridge=bridge['result'], prep=acquisition.prep_pin(),
                previous_stock=score['all']['stock'], stock_sha256=score['stock_sha256'])


def build(stage, out, blind_ref=None, blind_pin=None):
    config = exact_inputs()
    common, shared = acquisition.runtime_parts()
    base, original = acquisition.base, terminal.original
    names = ('SCANS', 'PAIRS', 'BUDGET_SECONDS', 'MARGIN', 'ENERGY_COLUMNS', 'GLACIER', 'WHEELS', 'PINS',
             'POLICY', 'SEAL', 'MOVES', 'RESULT')
    constants = {name: globals()[name] for name in names}
    constants.update(CASES=ANCHORS, V80=acquisition.BASE_SHA, MAX_ALTERNATIVES=base.MAX_ALTERNATIVES, SEED=base.SEED,
                     META_COLUMNS=base.META_COLUMNS, FIT_QUERY=base.FIT_QUERY, HELD_QUERY=base.HELD_QUERY,
                     BRIDGE_SEAL=acquisition.SEAL, ARCHIVE_SEAL=original.BLIND_SEAL, ARCHIVE=original.ARCHIVE,
                     STOCK=original.STOCK, PRE=original.PRE_APEX, POST=original.POST_APEX, APEX=original.APEX,
                     ACTIONS=original.ACTIONS, LIBRARY=original.LIBRARY)
    helper = (functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'rankings', 'dump')),
              getsource(terminal.frozen_stock), getsource(neutral_formula), getsource(movable_positions))
    mounts = [config['archive']['archive_ref'], config['prep']['ref']]
    datasets = [common['WHEEL'] + '/1']
    competitions = []
    if stage == 'blind':
        if blind_ref or blind_pin:
            raise ValueError('Blind assay accepts no prior predictions')
        slug = SLUG
        mounts.append(config['archive']['bridge_ref'])
        datasets.extend((GLACIER, WHEELS))
        pieces = (raw_scan, sodium_scans, native_scores, winner, blind)
        outputs = [SEAL, MOVES]
    else:
        if not re.fullmatch(rf'{OWNER}/{SLUG}/[1-9][0-9]*', blind_ref or '') or not re.fullmatch(r'[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Grade requires a pinned completed same-account blind run')
        slug = f'{SLUG}-grade'
        config['blind'] = blind_ref, blind_pin
        mounts.append(blind_ref)
        competitions.append(base.COMPETITION)
        helper += ('from rdkit import Chem', functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   getsource(base.chemistry_factory))
        pieces = (base.channel, base.metrics, apply_move, grade)
        outputs = [RESULT]
    code = '\n\n'.join(('import csv, math\nfrom functools import lru_cache\nfrom io import BytesIO, StringIO',
                        *shared, '\n'.join(f'{k} = {v!r}' for k, v in constants.items()), *helper,
                        *map(getsource, pieces), f'{stage}(inputs, out, {config!r})')) + '\n'
    compile(code, slug, 'exec')
    gpu = stage == 'blind'
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='experiment.ipynb' if gpu else 'run.py', language='python',
                kernel_type='notebook' if gpu else 'script', is_private=True, enable_gpu=gpu,
                enable_internet=False, competition_sources=competitions,
                kernel_sources=mounts, dataset_sources=datasets, docker_image=IMAGE if stage == 'blind' else common['IMAGE'])
    artifact = code.encode()
    if gpu:
        meta['machine_shape'] = 'NvidiaTeslaT4'
        kernelspec = dict(name='python3', display_name='Python 3', language='python')
        cell = dict(cell_type='code', id='native-sodium-glacier', metadata={}, outputs=[], execution_count=None,
                    source=code.splitlines(keepends=True))
        artifact = (json.dumps(dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=kernelspec), cells=[cell]))
                    + '\n').encode()
    return terminal.write_package(out, meta, artifact, dict(device='Tesla T4' if gpu else 'CPU', outputs=outputs,
                                  cases=ANCHORS, scans=SCANS, detached_truth=not gpu,
                                  runtime_python_sha256=sha256(code.encode()).hexdigest(),
                                  requested_gpu_seconds=600 if gpu else 0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-ref')
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
