"""Audit same-formula terminal swaps backed by the original C45 leader."""

import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions

HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-c45-terminal-witness'
SEAL = 'c45_terminal_witness_seal.json'
PREDICTIONS = 'c45_terminal_witness_predictions.json'
RESULT = 'c45_terminal_witness_result.json'
ROWS = 'c45_terminal_witness_rows.csv'
CASES = {'np60': 60, 'mb110': 110, 'class1': 48, 'e18057': 57, 'casmi42': 177}
ARMS = ('early_only', 'early_two_top3', 'early_two_first')
BRANCHES = ('main', 'pc', 'engine2')
LOCK = .825
POLICY = (
    'Fixed C45 lead admitted only if already at terminal ranks 2–5 with exactly the same RDKit molecular formula '
    'under weak library and verified zero APEX promotion. Test an early-only control and agreement where Engine2 and '
    'the relevant other branch (main or physical PubChem) have both put the early incumbent in their top three or both first. '
    'Top-three agreement also requires both to prefer the C45 lead over the final leader. C45 is constructed from these '
    'branches, so their rank votes are not evidence of statistical independence. One literal transposition, no new models; '
    'full v80 development cohorts and the detached strict 42 CASMI v4 partition are reported separately.'
)


def ranks(slate, identify):
    result = {}
    for slot, smiles in enumerate(slate, 1):
        key = identify(smiles)
        if key is not None:
            result.setdefault(key, slot)
    return result


@lru_cache(maxsize=10000)
def molecular_formula(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else None


def nominate(stock, early, branches, protected, identify):
    keys = [identify(smiles) for smiles in stock]
    if not 1 <= len(keys) <= 25 or None in keys or len(keys) != len(set(keys)):
        raise ValueError('Invalid frozen terminal slate')
    if not early or (candidate := identify(early[0])) is None:
        raise ValueError('Missing valid C45 incumbent')
    slots = dict.fromkeys(ARMS, 0)
    final = keys[0]
    if candidate == final:
        return dict(reason='same_head', slots=slots)
    slot = keys.index(candidate) + 1 if candidate in keys else 0
    if protected:
        return dict(reason='protected', slots=slots, early_slot=slot)
    if not 2 <= slot <= 5:
        return dict(reason='not_in_terminal_top5', slots=slots, early_slot=slot)
    old_formula, new_formula = map(molecular_formula, (stock[0], stock[slot - 1]))
    if old_formula is None or old_formula != new_formula:
        return dict(reason='different_formula', slots=slots, early_slot=slot)
    positions = {name: ranks(branches[name], identify) for name in BRANCHES}
    preference = {name: positions[name].get(candidate, 26) < positions[name].get(final, 26) for name in BRANCHES}
    witnessed = {name: positions[name].get(candidate, 26) for name in BRANCHES}
    arms = dict(early_only=slot, early_two_top3=0, early_two_first=0)
    if preference['engine2'] and witnessed['engine2'] <= 3 and any(
            preference[name] and witnessed[name] <= 3 for name in ('main', 'pc')):
        arms['early_two_top3'] = slot
    if witnessed['engine2'] == 1 and any(witnessed[name] == 1 for name in ('main', 'pc')):
        arms['early_two_first'] = slot
    return dict(reason='eligible', slots=arms, early_slot=slot,
                branch_positions={k: 0 if value == 26 else value for k, value in witnessed.items()})


def artifact(root, name, pin):
    return payload(root / name, pin)


def source_view(path, config, panel, identify):
    root = path.parent
    raw = json.loads(payload(path, config['seal_sha256']))
    if panel == 'casmi42':
        pinned = raw['hashes'][config['orders_file']]
        predicted = json.loads(artifact(root, config['orders_file'], pinned))
        if (raw['status'] != 'sealed' or raw['cases'] != CASES[panel] or raw['no_labels'] is not True
                or raw['competition_submission'] or raw['roster_sha256'] != config['roster_sha256']
                or len(predicted) != CASES[panel] or any(type(r['guarded']) is not bool for r in predicted.values())):
            raise ValueError('CASMI predecessor guard or complete query roster differs')
        stock = {mid: row['v4'] for mid, row in predicted.items()}
        guard = {mid: not row['guarded'] for mid, row in predicted.items()}
    else:
        n = raw.get('queries', raw.get('molecules'))
        if raw['status'] != 'sealed' or n != CASES[panel]:
            raise ValueError('The original GPU run is not the exact cohort')
        stock = rankings(artifact(root, 'koushik_stock.csv', config['files']['koushik_stock.csv']))
        native = json.loads(artifact(root, 'final_top5_c41_provenance.json',
                                     config['files']['final_top5_c41_provenance.json']))
        library = native['library']
        if library.keys() != stock.keys():
            raise ValueError('The same-run finite-library roster differs')
        if panel == 'class1':
            apex = config['apex']
            apex_path = mounted(apex['ref'].split('/')[1], apex['file'])
            verify = json.loads(payload(apex_path, apex['seal_sha256']))
            observed = json.loads(payload(apex_path.with_name('class1_v4_apex_observed.json'),
                                          verify['observed_sha256']))
            if (verify['status'] != 'sealed' or verify['gpu_seal_sha256'] != config['seal_sha256']
                    or verify['matched_original_heads'] != CASES[panel] or not verify['both_sources_verified']
                    or observed['both_sources_verified'] is not True or not set(observed['observed']) <= stock.keys()):
                raise ValueError('Class1 measured-reference protection differs')
            promoted = observed['observed']
        else:
            audit = json.loads(artifact(root, 'apex_extlib_audit.json', config['apex_sha256']))
            if audit['molecules'] != CASES[panel]:
                raise ValueError('APEX completion does not cover the entire cohort')
            if panel in ('np60', 'mb110'):
                if audit.get('status') != 'excluded by source' or sorted(audit.get('sources', [])) != ['gnps', 'massbank']:
                    raise ValueError('The prior source-mask audit differs')
            elif audit.get('promoted') != 0:
                raise ValueError('Unknown promotion disposition')
            promoted = dict.fromkeys(stock, False)
        guard = {mid: (promoted.get(mid) is not False or not isinstance(value, (int, float))
                       or not math.isfinite(value) or value >= LOCK) for mid, value in library.items()}
    evidence = json.loads(artifact(root, 'e004_candidate_inputs.json', config['files']['e004_candidate_inputs.json']))
    origins = ({} if panel == 'e18057' else json.loads(artifact(
        root, 'four_source_lists.json', config['files']['four_source_lists.json'])))
    early = rankings(artifact(root, 'baseline_submission.csv', config['files']['baseline_submission.csv']))
    if (len(stock) != CASES[panel] or not stock.keys() == early.keys() == guard.keys()
            or (origins.keys() != stock.keys() and (panel != 'e18057' or origins))
            or evidence['pubchem'].keys() != stock.keys() or not evidence['engine2'].keys() <= stock.keys()):
        raise ValueError(f'Unmatched upstream and terminal archive rosters in {panel}')
    rows = {}
    for mid, slate in stock.items():
        main = origins.get(mid, {}).get('main', [])
        pc = evidence['pubchem'][mid]['pc']
        engine2 = evidence['engine2'].get(mid, {}).get('smiles', [])
        if not all(isinstance(branch, list) for branch in (main, pc, engine2)):
            raise ValueError('Unexpected archived branch schema')
        actions = nominate(slate, early[mid], dict(main=main, pc=pc, engine2=engine2), guard[mid], identify)
        if any(actions['slots'].values()) and guard[mid]:
            raise ValueError('A protected terminal ranking was changed')
        rows[mid] = dict(**actions, protected=guard[mid], slate_size=len(slate))
    return rows


def predict(out, configs):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    decisions, counts = {}, {}
    for panel, config in configs.items():
        path = mounted(config['ref'].split('/')[1], config['seal_file'])
        rows = source_view(path, config, panel, identify)
        counts[panel] = dict(reasons=Counter(r['reason'] for r in rows.values()),
                             actions={a: sum(bool(r['slots'][a]) for r in rows.values()) for a in ARMS})
        decisions[panel] = rows
    pin = dump(out / PREDICTIONS, decisions)
    dump(out / SEAL, dict(status='sealed', policy=POLICY, cases=CASES, counts=counts, inputs=configs,
                          prediction_sha256=pin, no_labels=True, new_model_requests=0,
                          competition_submission=False))
    print(json.dumps(counts), flush=True)


def controls_rows(raw):
    return list(csv.DictReader(raw.decode().splitlines()))


def score(out, seal_pin, controls, expected):
    path = mounted(SLUG, SEAL)
    seal = json.loads(payload(path, seal_pin))
    decisions = json.loads(payload(path.with_name(PREDICTIONS), seal['prediction_sha256']))
    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or seal['cases'] != CASES or seal['no_labels'] is not True
            or seal['new_model_requests'] or seal['competition_submission'] or seal['inputs'] != expected):
        raise ValueError('Wrong anonymous witness experiment')
    combined, result = [], {}
    for panel, gold in controls.items():
        predicted = decisions[panel]
        ids = {r['molecule_id'] for r in gold}
        if (len(ids) != len(gold) or (panel == 'casmi42' and (len(ids) != 42 or not ids <= predicted.keys()))
                or (panel != 'casmi42' and ids != predicted.keys())):
            raise ValueError('Independent scorer does not cover the frozen cohort')
        rows = []
        for row in gold:
            mid, rank = row['molecule_id'], int(row['stock'])
            choice = predicted[mid]
            if not 0 <= rank <= choice['slate_size'] or set(choice['slots']) != set(ARMS):
                raise ValueError(f'Invalid original truth rank or witness action: {panel}/{mid}')
            new = dict(panel=panel, molecule_id=mid, source=row['source'], scaffold=row['scaffold'], stock=rank,
                       reason=choice['reason'])
            for arm, slot in choice['slots'].items():
                if slot and (not 2 <= slot <= min(choice['slate_size'], 5) or choice['protected'] or slot != choice['early_slot']):
                    raise ValueError('Anonymous operation does not preserve the exact guarded budget')
                new[arm] = 1 if slot and rank == slot else slot if slot and rank == 1 else rank
                new[f'{arm}_acted'] = bool(slot)
            rows.append(new)
        arms = {arm: {**summary(rows, arm, 'stock'), 'actions': sum(r[f'{arm}_acted'] for r in rows)} for arm in ARMS}
        result[panel] = dict(stock=summary(rows, 'stock', 'stock'), arms=arms)
        combined.extend(rows)
    file = out / ROWS
    with file.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    dump(out / RESULT, dict(status='scored', policy=POLICY, prediction_seal_sha256=seal_pin,
                            rows_sha256=sha256(file.read_bytes()).hexdigest(), results=result,
                            competition_submission=False, new_model_requests=0))
    print(json.dumps({p: {a: (v['actions'], v['mrr25']) for a, v in r['arms'].items()}
                      for p, r in result.items()}), flush=True)


def receipt(name, date):
    return json.loads((REFS / f'075-{name}-{date}.json').read_bytes())


def bound_file(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Independent rank bytes changed: {path.name}')
    return raw


def configs_and_ranks(scoring):
    from casmi2022_v4_blind_adapter import BLIND_SEAL, PREDICTIONS as CASMI_ORDERS, ROSTER_PIN

    configs, controls = {}, {}
    for panel in ('np60', 'mb110', 'class1', 'e18057'):
        archive = receipt(panel + '-real-stage-replay', '2026-11-28')
        blind = archive['result']['blind']
        files = blind['source_files']
        required = {'baseline_submission.csv', 'e004_candidate_inputs.json',
                    'koushik_stock.csv', 'final_top5_c41_provenance.json'}
        if panel != 'e18057':
            required.add('four_source_lists.json')
        if archive['status'] != 'SCORED' or not required <= files.keys():
            raise ValueError(f'No exact original v80 stage receipt: {panel}')
        if panel == 'class1':
            old = receipt('class1-v4-joint-replay', '2026-11-29')
            ref = old['parent_gpu']
            extras = dict(apex=dict(ref=old['apex_ref'], file='class1_v4_apex_seal.json',
                                    seal_sha256=old['apex_sha256']))
            if not old['apex']['both_sources_verified'] or old['gpu_seal_sha256'] != blind['gpu_sha256']:
                raise ValueError('Class1 protection is unverified')
        else:
            old = receipt(panel + '-vt-apex-route', '2026-11-28')
            ref = old['parent']
            ap = old['prediction_seal']
            if ap['original_gpu_seal_sha256'] != blind['gpu_sha256'] or ap['independently_audited_promotions'] != 0:
                raise ValueError(f'No verified zero APEX proof for {panel}')
            extras = dict(apex_sha256=ap['input_sha256']['apex_extlib_audit.json'])
        configs[panel] = dict(ref=ref, seal_file='e180_confirm_seal.json' if panel == 'e18057' else panel + '_koushik_seal.json',
                              seal_sha256=blind['gpu_sha256'], files=files, **extras)
        if scoring:
            raw = bound_file(REFS / archive['per_query'], archive['result']['per_query_sha256'])
            controls[panel] = [{k: r[k] for k in ('molecule_id', 'stock', 'source', 'scaffold')}
                               for r in controls_rows(raw)]
    casmi = receipt('casmi2022-v4-missing-ce', '2026-11-29')
    tail = receipt('casmi2022-v4-fpnet-tail', '2026-11-29')
    if casmi['status'] != tail['status'] or casmi['status'] != 'VERIFIED' or tail['head_seal_sha256'] != casmi['prediction_seal_sha256']:
        raise ValueError('The CASMI candidate sources do not belong to the same official run')
    files = tail['prediction']['source_artifacts_sha256']
    configs['casmi42'] = dict(ref=casmi['predict_ref'], seal_file=BLIND_SEAL, seal_sha256=casmi['prediction_seal_sha256'],
                              roster_sha256=ROSTER_PIN, orders_file=CASMI_ORDERS,
                              files={'baseline_submission.csv': 'b60c5e76687adecf9129dda41218dc582201a998bfa81c0c64424fc850451123',
                                     **{k: files[k] for k in ('four_source_lists.json', 'e004_candidate_inputs.json')}})
    if scoring:
        native = receipt('casmi2022-v4-rank2-concordance', '2026-11-29')
        if native['status'] != 'VERIFIED':
            raise ValueError('CASMI per-query scaffold/group proofs not verified')
        a = controls_rows(bound_file(REFS / casmi['rows'], casmi['result']['ranks_sha256']))
        b = controls_rows(bound_file(REFS / native['rows'], native['result']['rows_sha256']))
        by_id = {r['molecule_id']: r for r in b}
        if len(a) != len(by_id) or len(a) != 42 or {r['molecule_id'] for r in a} != by_id.keys():
            raise ValueError('CASMI independent original ranks and group roster disagree')
        controls['casmi42'] = []
        for row in a:
            other = by_id[row['molecule_id']]
            if other['v4'] != row['v4']:
                raise ValueError('CASMI independent first score could not be reproduced')
            controls['casmi42'].append(dict(molecule_id=row['molecule_id'], stock=row['v4'],
                                          source='CASMI2022', scaffold=other['scaffold']))
    return configs, controls


def build(stage, out, pin=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    configs, controls = configs_and_ranks(scoring=stage == 'score')
    constants = {k: globals()[k] for k in ('SLUG', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'CASES', 'ARMS',
                                          'BRANCHES', 'LOCK', 'POLICY')}
    common_defs = functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'dump', 'rankings'))
    if stage == 'predict':
        helpers = [ranks, molecular_formula, nominate, artifact, source_view, predict]
        extra = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
        call = f'predict(Path("/kaggle/working"), {configs!r})'
        mounts = [v['ref'] for v in configs.values()] + [configs['class1']['apex']['ref']]
        datasets = [common['WHEEL'] + '/1']
        slug, outputs = SLUG, (PREDICTIONS, SEAL)
    elif re.fullmatch('[a-f0-9]{64}', pin or ''):
        helpers = [score]
        extra = functions(HERE / 'npx_head_protection.py', ('summary',))
        call = f'score(Path("/kaggle/working"), {pin!r}, {controls!r}, {configs!r})'
        mounts, datasets = [f'{OWNER}/{SLUG}/1'], []
        slug, outputs = SLUG + '-score', (RESULT, ROWS)
    else:
        raise ValueError('Independent grading requires the actual anonymous prediction SHA256')
    code = '\n\n'.join(('import csv, json, math, subprocess, sys\nfrom collections import Counter, defaultdict\n'
                        'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
                        'from pathlib import Path\ninputs=Path("/kaggle/input")',
                        common['METRIC_BOOTSTRAP'] if datasets else '',
                        '\n'.join(f'{k}={v!r}' for k, v in constants.items()), common_defs, extra,
                        *(getsource(fn) for fn in helpers), call + '\n'))
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{OWNER}/{slug}/1', mounts=mounts, outputs=outputs,
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('stage', choices=('predict', 'score'))
    arg.add_argument('--out', type=Path, required=True)
    arg.add_argument('--prediction-pin')
    args = arg.parse_args()
    print(json.dumps(build(args.stage, args.out, args.prediction_pin)))
