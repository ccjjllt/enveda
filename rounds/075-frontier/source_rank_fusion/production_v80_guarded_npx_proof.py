"""Prove the packaged v4 decision path on the already scored blind archives."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from production import definition
from production_npx import replace_once


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-v80-guarded-npx-v4-proof'
RESULT = 'v80_guarded_npx_v4_proof.json'


def prove_v4(tmp, out, cfg, tier, evidence, candidate, mb_library):
    import pandas as pd

    scored = mounted(evidence['ref'].split('/')[1], 'npx_vt_c41_joint_seal.json')
    fitted = checked(scored, evidence['seal'])
    expected = checked(scored.with_name('npx_vt_c41_joint_predictions.json'), fitted['prediction_sha256'])
    if fitted['status'] != 'sealed' or fitted['cases'] != CASES or fitted['prediction_sha256'] != evidence['pred']:
        raise ValueError('Different original scored joint treatment')
    tiers_a, tiers_b, e180 = e180_sets(tmp, tier['counts'])
    if e180['tables'] != tier['tables']:
        raise ValueError('Different original E180X tier data')
    keyer = ex_keyer()
    no_fill = {k: v for k, v in RULE.items() if k != 'fill'}
    panels = {}
    for panel, size in CASES.items():
        trace, vt, signals = read_panel(panel, cfg[panel], tmp)
        evidence_cfg = evidence['panels'][panel]
        ids = list(trace)
        if len(ids) != size or any(set(ids) != set(v) for v in (vt, signals, expected['predictions'][panel])):
            raise ValueError('Historical maps do not share a roster')
        if evidence_cfg['verified_actual_promotions'] != 0 or any(signals[mid]['actual_signal'] is not False for mid in ids):
            raise ValueError('Historical trace does not independently attest zero actual promotions')
        if panel == 'np60':
            parent = mounted(cfg[panel]['gpu_ref'].split('/')[1], 'frozen_candidate_evidence.parquet')
            if digest(parent) != evidence_cfg['library_sha256']:
                raise ValueError('Frozen NP60 library confidence differs from independent APEX route audit')
            ref = pd.read_parquet(parent, columns=['molecule_id', 'library_max'])
            library = ref.groupby(ref.molecule_id.astype(str)).library_max.max().to_dict()
        else:
            library = mb_library
        if not set(ids) <= set(library) or any((library[mid] >= .825) != signals[mid]['strong_library'] for mid in ids):
            raise ValueError('Original archive does not independently establish the library scores of all queries')
        stage = tmp / panel
        stage.mkdir()
        (stage / 'v43_execution_receipt.json').write_text(json.dumps(dict(processed_ids=ids, scoring_rerun=True)))
        (stage / 'e004_candidate_inputs.json').write_text(json.dumps(dict(pubchem={mid: {'pc': trace[mid]['pc']} for mid in ids})))
        def write_library(overrides):
            scores = {mid: library[mid] for mid in ids}
            scores.update(overrides)
            pd.DataFrame(dict(molecule_id=list(scores), library_max=list(scores.values()))).to_parquet(
                stage / 'frozen_candidate_evidence.parquet', index=False)

        def replay(guarded):
            global _v4_guarded
            _v4_guarded = guarded
            vt_rows = []
            routes = {}
            for mid, row in trace.items():
                raw = v4_npx_order(mid, row['pre_npx'], guarded, lambda cands: row['pre_e180x'])
                use = ex_reorder(raw, list(map(keyer, raw)), tiers_a, tiers_b)
                # Exact original stratum, with the genuine pre-UNIQ snapshot where present.
                # No protected-veto signal is used to select VT eligibility.
                current = row['pre_uniq'] if not cfg[panel]['pre_uniq_missing'] else use
                d = align_overlay(vt[mid], row['pre_vt'], use)
                strong = signals[mid]['strong_library']
                row_vt = dict(molecule_id=mid, smiles=';'.join(use))
                old = {mid: ';'.join(row['pre_apex'])}
                pre = {} if cfg[panel]['pre_uniq_missing'] else {mid: ';'.join(current)}
                route = v4_native_route(row_vt, {mid: library[mid]}, old, pre, {mid: not signals[mid]['has_nonpositive']})
                if route != (strong or signals[mid]['has_nonpositive'] or row['pre_apex'][0] != current[0]):
                    raise ValueError('Production VT routing diverges from archived branch formula')
                routes[mid] = route
                vt_rows.append((mid, ';'.join(merge(use, d, v4_vt_rule(mid, no_fill, guarded)) if route else use)))
            destination = stage / 'submission.csv'
            with destination.open('w', newline='') as stream:
                writer = csv.writer(stream, lineterminator='\n')
                writer.writerow(('molecule_id', 'smiles'))
                writer.writerows(vt_rows)
            source = destination.read_bytes()
            apply_v80_fixed_c41(stage)
            with destination.open(newline='') as stream:
                result = {r['molecule_id']: r['smiles'].split(';') for r in csv.DictReader(stream)}
            return result, routes, (source == destination.read_bytes())

        original_apex = {mid: signals[mid]['actual_signal'] for mid in ids}
        verified = verified_v4_apex(ids, original_apex, {'A', 'B'}, 0)
        write_library({})
        selected = v4_guard_from_work(stage, trace, verified)
        if selected != frozenset(ids):
            raise ValueError('At least one previously scored weak case lacks valid current guard evidence')
        changed, routes, _ = replay(selected)
        frozen = expected['predictions'][panel]
        if any(changed[mid] != frozen[mid]['joint_unrestricted'] for mid in ids):
            raise ValueError(f'Exact v4 C41 or VT differs on {panel}')
        untouched, _, stable = replay(frozenset())
        if not stable or any(untouched[mid] != frozen[mid]['stock'] for mid in ids):
            raise ValueError('The fully protected production branch must reproduce original byte output')

        blocked = ids[:4]
        case = dict(original_apex)
        case[blocked[0]] = True
        case.pop(blocked[1])
        marked = verified_v4_apex(ids, case, {'A', 'B'}, 1)
        write_library({blocked[2]: .825, blocked[3]: float('nan')})
        selected = v4_guard_from_work(stage, trace, marked)
        if selected != frozenset(ids[4:]):
            raise ValueError('Actual APEX, missing row, strong library and non-finite library were not protected')
        mixed, _, _ = replay(selected)
        if list(mixed) != ids or any(mixed[mid] != frozen[mid]['stock' if mid in blocked else 'joint_unrestricted'] for mid in ids):
            raise ValueError('Protected and eligible rows were not isolated across all three stages')
        if any(v4_guard_from_work(stage, trace, value) for value in (
                None, verified_v4_apex(ids, case, {'A'}, 1), verified_v4_apex(ids, case, {'A', 'B'}, 0))):
            raise ValueError('Missing or conflicting APEX data must disable the new treatment')
        (stage / 'frozen_candidate_evidence.parquet').unlink()
        if v4_guard_from_work(stage, trace, marked):
            raise ValueError('Missing library evidence must disable the new treatment')
        panels[panel] = dict(count=size, unrestricted_joint_exact=size, stock_exact=size,
                             protected_c41_bytes_unchanged=stable, mixed_exact=size, protected_cases=len(blocked),
                             unrestricted_vt_active=sum(routes.values()))
    if {p: r['unrestricted_vt_active'] for p, r in panels.items()} != {
            p: v['bypass_vt_active'] for p, v in fitted['counts'].items()}:
        raise ValueError('Native VT routes differ from the original scored replay')
    emit(out / RESULT, dict(status='verified', candidate=candidate, evidence=evidence, panels=panels,
         class1='awaits the original runtime archive',
         scope='Frozen stage lists, numeric library confidence and independent historical APEX audit. No new models or GPU; live APEX execution not exercised.'))


def build(candidate, report, raw_trace, out):
    receipt = json.loads((REFS / '075-npx-vt-c41-joint-2026-11-28.json').read_bytes())
    raw = report.read_bytes()
    if receipt['status'] != 'SCORED' or sha256(raw).hexdigest() != receipt['prediction_runtime_sha256']:
        raise ValueError('Expected the exact previous accepted predictor')
    mb_bytes = raw_trace.read_bytes()
    if sha256(mb_bytes).hexdigest() != receipt['prediction_seal']['source_pins']['mb110']['source_trace_sha256']:
        raise ValueError('The original frozen MB110 trace changed')
    mb_library = {m: r['library'] for m, r in json.loads(mb_bytes).items()}
    sealed = json.loads((candidate / 'candidate_seal.json').read_bytes())
    notebook = (candidate / 'experiment.ipynb').read_bytes()
    if sha256(notebook).hexdigest() != sealed['notebook_sha256']:
        raise ValueError('The v4 proof input notebook differs')
    cells = [''.join(c['source']) for c in json.loads(notebook)['cells']]
    defs = []
    for i, names in ((15, ('verified_v4_apex',)), (21, ('v4_eligible', 'v4_guard_from_work', 'v4_npx_order')),
                     (23, ('v4_vt_rule',))):
        tree = ast.parse(cells[i])
        defs.extend(ast.get_source_segment(cells[i], n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names)
    defs.append(cells[24].rsplit('apply_v80_fixed_c41(Path', 1)[0])
    # Extract the precise predicate expression from the packaged runtime rather than hand-reimplement it.
    m = next(line for line in cells[23].splitlines() if 'strat = {str(m) for m, x' in line)
    expr = m.strip().split(' if ', 1)[1].rsplit('}', 1)[0]
    old_same = next(line for line in cells[23].splitlines() if '_same = (lambda a, b:' in line).split('#', 1)[0].strip()
    defs.append(f'def v4_native_route(row, lm, pr, cur, po):\n'
                f'    m, x = row["molecule_id"], row["smiles"]\n'
                f'    VT_RULE = {{"cmp1": True}}\n    {old_same}\n    return not ({expr})')
    defs.append(definition(Path(__file__), 'prove_v4'))
    source = raw.decode()
    tree = ast.parse(source)
    with_ = tree.body[-1]
    prior_call = with_.body[-1].value
    cfg, _, _, tier, _ = (ast.literal_eval(a) for a in prior_call.args[2:])
    evidence = dict(ref=receipt['predict'], seal=receipt['prediction_seal_sha256'],
                    pred=receipt['prediction_seal']['prediction_sha256'], panels={})
    for panel in cfg:
        route = json.loads((REFS / f'075-{panel}-vt-apex-route-2026-11-28.json').read_bytes())
        if sha256((json.dumps(route['prediction_seal'], separators=(',', ':'), allow_nan=False) + '\n').encode()).hexdigest() != cfg[panel]['route_seal']:
            raise ValueError('Route panel proof differs from the scored predictor')
        evidence['panels'][panel] = dict(verified_actual_promotions=route['prediction_seal']['independently_audited_promotions'],
                                         library_sha256=route['prediction_seal']['input_sha256']['frozen_candidate_evidence.parquet'])
    line = ast.get_source_segment(source, prior_call)
    source = replace_once(source, line, f'prove_v4(tmp,out,{cfg!r},{tier!r},{evidence!r},{sealed!r},{mb_library!r})')
    # Keep old frozen helper functions and original mounts, with no separate truth data.
    launch = with_.lineno - 1
    lines = source.splitlines(keepends=True)
    full = (''.join(lines[:launch]) + f'\nRESULT = {RESULT!r}\n' + '\n\n'.join(defs) + '\n\n' + ''.join(lines[launch:]))
    compile(full, SLUG, 'exec')
    if len(full.encode()) >= 1_000_000:
        raise ValueError('Proof source exceeds Kaggle notebook limit')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                dataset_sources=['metric/rdkit-2026-3-3-wheel', 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9',
                                 'dmitriigluzdov/casmi26-natural-product-knowledge-table/10'],
                kernel_sources=[receipt['predict'], 'jiyujia/enveda-075-v80-vt-c41-factorial/1', cfg['np60']['gpu_ref'], cfg['np60']['route_ref']],
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(full)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return sha256(full.encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('candidate', 'report', 'raw-trace', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(build(args.candidate, args.report, args.raw_trace, args.out))
