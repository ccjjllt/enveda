"""Grade the frozen E180121 C41 plan on independently verified public truth."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_physical_head as head
import e180121_v80_public_truth_proof as proof
from e18096_v80_c41_physical_head import apply_slot
from e18096_v80_native_stage_grade import identity_digest
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = head.source.REFERENCES
SLUG = 'enveda-075-e180121-v80-c41-public-grade'
SCORE = 'e180121_v80_c41_public_grade.json'
DEFAULT_BLIND = REFS / '075-e180121-v80-c41-physical-head-blind-2026-11-30.json'
TRUTH_SHA = 'cf0d59f2ea11ea0202eb7d811b8bfd58b2f9723b3ceb5268318cf8659a98a886'


def grade(inputs, out, pins):
    archive = checked(mounted(inputs, pins['archive_ref'], 'pc_guard_blind_seal.json'),
                      pins['archive_sha256'])
    native = json.loads(archive.read_bytes())
    if ((native['status'], native['cases'], native['scans'], native['query_sha256'],
         native['bridge_sha256'], native['new_model_requests'], native['stock_last'])
            != ('sealed', CASES, SCANS, QUERY_SHA, pins['bridge_sha256'], 0, True)):
        raise ValueError('The supplied v80 archive is not the qualified terminal baseline')
    gpu = json.loads(checked(archive.with_name('pc_guard_gpu_archive.json'),
                             native['gpu_archive_sha256']).read_bytes())
    if (gpu['source_sha256'] != SOURCE_SHA or 'Tesla T4' not in gpu['device']
            or gpu['query_sha256'] != QUERY_SHA
            or gpu['hashes']['koushik_stock.csv'] != pins['stock_sha256']):
        raise ValueError('The native terminal stock provenance changed')

    blind_path = checked(mounted(inputs, pins['prediction_ref'], HEAD_SEAL), pins['prediction_sha256'])
    blind = json.loads(blind_path.read_bytes())
    if ((blind['status'], blind['cases'], blind['scans'], blind['labels_mounted'],
         blind['new_model_requests'], blind['competition_submission'], blind['individual_literals_exported'],
         blind['policy'], blind['frozen_rule_sha256'], blind['decision_sha256'], blind['stock_csv_sha256'])
            != ('sealed', CASES, SCANS, False, 0, False, False, HEAD_POLICY, RULE_SHA,
                pins['decision_sha256'], pins['stock_sha256'])
            or blind['pins'] != {key: pins[key] for key in (
                'archive_ref', 'archive_sha256', 'bridge_ref', 'bridge_sha256')}
            or blind['stage_status'] != gpu['stage_status']):
        raise ValueError('The registered frozen head plan changed')
    plan = json.loads(checked(blind_path.with_name(HEAD_PLAN), pins['decision_sha256']).read_bytes())

    truth, binding, truth_pin = read_public_assignment(inputs, pins['bridge_ref'], pins['bridge_sha256'],
                                                       pins['compact_ref'], pins['compact_sha256'])
    if (truth_pin != TRUTH_SHA or binding != dict(exact_compact_scan_bindings=SCANS,
                                                 distinct_peak_signatures=SCANS, ambiguous_scan_signatures=0)
            or len(plan) != CASES or plan.keys() != truth.keys()):
        raise ValueError('Public reconstruction did not reproduce the independent full truth roster')
    stock_path = checked(archive.with_name('koushik_stock.csv'), pins['stock_sha256'])
    terminal = pc_guard_rankings(stock_path, truth.keys())
    identify = identity_function()
    rows = []
    for mid, decision in sorted(plan.items()):
        stock, slot = decision['stock'], decision['slot']
        native_ids = list(map(identify, terminal[mid]))
        if (type(slot) is not int or not 1 <= len(stock) <= 25 or len(stock) != len(set(stock))
                or stock != list(map(identity_digest, native_ids))):
            raise ValueError('A frozen stock order did not reproduce its exact archived candidates')
        variant = apply_slot(stock, slot)
        answer = identity_digest(truth[mid]['identity'])
        ranks = [slate.index(answer) + 1 if answer in slate else 0 for slate in (stock, variant)]
        rows.append(dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid,
                         stock=ranks[0], edited=ranks[1], action=bool(slot)))

    actions = sum(row['action'] for row in rows)
    if actions != blind['counts'].get('swap', 0):
        raise ValueError('Frozen swap count did not reproduce')
    metrics = summary(rows, 'edited', 'stock')
    for values in metrics['cutoffs'].values():
        values.update(gained=len(values['gained']), lost=len(values['lost']))
    metrics.update(actions=actions, stock_mrr25=sum(1. / row['stock'] for row in rows if row['stock']) / CASES)
    result = dict(status='scored', scope='full qualified E180121 cohort', cases=CASES, scans=SCANS,
                  policy=HEAD_POLICY, pins=pins, frozen_rule_sha256=RULE_SHA, roster_truth_sha256=truth_pin,
                  matched_stock_orders=len(rows), metrics={'all': metrics},
                  strict_e18096_scaffold_verified=False, new_model_requests=0, competition_submission=False,
                  labels_exported=False, individual_rows_exported=False)
    result_sha = emit(out / SCORE, result)
    print(json.dumps(dict(result_sha256=result_sha, metrics=result['metrics'])), flush=True)


def verified_truth():
    comparison = json.loads((REFS / '075-e180121-truth-proof-comparison-2026-11-30.json').read_bytes())
    if ((comparison['status'], comparison['identical'], comparison['cases'], comparison['scans'],
         comparison['query_sha256'], comparison['reference_sha256'], comparison['public_sha256'])
            != ('VERIFIED', True, head.source.CASES, head.source.SCANS, head.source.QUERY_SHA, TRUTH_SHA, TRUTH_SHA)
            or comparison['competition_submission'] is not False):
        raise ValueError('Independent private and public truth commitments must agree')
    qualified = head.source.qualification_pins()
    proof_pins = {}
    for role, owner in (('reference', head.source.OWNER), ('public', head.OWNER)):
        document = json.loads((REFS / f'075-e180121-truth-proof-{role}-2026-11-30.json').read_bytes())
        result = document['result']
        aggregate = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
        expected = f'{owner}/{proof.SLUG}-{role}/1'
        if (document['ref'] != expected or comparison[role] != expected
                or (document['status'], document['kaggle_status']) != ('VERIFIED_PROOF', 'COMPLETE')
                or sha256(aggregate).hexdigest() != document['aggregate_sha256']
                or (result['status'], result['role'], result['roster_truth_sha256'], result['query_sha256'],
                    result['compact_sha256'], result['bridge_sha256'], result['cases'], result['scans'])
                != ('sealed', role, TRUTH_SHA, head.source.QUERY_SHA, qualified['compact'],
                    head.mirror.BRIDGE_PIN, head.source.CASES, head.source.SCANS)
                or result['scan_eV'] != head.source.ENERGIES
                or any(result[key] is not False for key in ('labels_exported', 'individual_rows_exported',
                                                           'competition_submission'))):
            raise ValueError('The qualified whole-cohort truth proof changed')
        if role == 'reference' and result['original_labels_sha256'] != qualified['labels']:
            raise ValueError('The reference proof is not from the original detached labels')
        if role == 'public' and (result['exact_compact_scan_bindings'], result['distinct_peak_signatures'],
                                 result['ambiguous_scan_signatures']) != (299, 299, 0):
            raise ValueError('Every public scan must have the independently verified unique binding')
        proof_pins[role] = dict(ref=expected, sha256=document['aggregate_sha256'])
    return dict(compact_ref=qualified['compact_ref'], compact_sha256=qualified['compact'], truth_proofs=proof_pins)


def verified_inputs(blind_receipt):
    inputs = head.build_inputs()
    receipt = json.loads(blind_receipt.read_bytes())
    prediction = receipt['result']
    pins = (receipt['aggregate_sha256'], prediction['decision_sha256'], prediction['stock_csv_sha256'])
    marker = json.dumps(prediction, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
    if (not re.fullmatch(rf'{head.OWNER}/{head.SLUG}-blind/[1-9][0-9]*', receipt['ref'])
            or (receipt['status'], receipt['kaggle_status']) != ('VERIFIED_BLIND', 'COMPLETE')
            or any(not re.fullmatch('[a-f0-9]{64}', pin) for pin in pins)
            or sha256(marker.encode()).hexdigest() != pins[0]
            or (prediction['status'], prediction['cases'], prediction['scans'], prediction['policy'],
                prediction['frozen_rule_sha256'], prediction['labels_mounted'], prediction['new_model_requests'],
                prediction['competition_submission'], prediction['individual_literals_exported'])
            != ('sealed', head.source.CASES, head.source.SCANS, head.POLICY, head.RULE_SHA, False, 0, False, False)
            or prediction['pins'] != inputs):
        raise ValueError('The terminal-verified Z blind plan must match the exact frozen head experiment')
    return dict(**inputs, prediction_ref=receipt['ref'], prediction_sha256=pins[0],
                decision_sha256=pins[1], stock_sha256=pins[2], **verified_truth())


def grade_runtime(common, pins):
    declarations = dict(HEAD_SEAL=head.SEAL, HEAD_PLAN=head.PLAN, SCORE=SCORE, HEAD_POLICY=head.POLICY,
                        RULE_SHA=head.RULE_SHA, TRUTH_SHA=TRUTH_SHA, SOURCE_SHA=head.source.BASE_SHA)
    return '\n\n'.join((
        'import re\nfrom collections import defaultdict', *proof.proof_runtime(common, 'public'),
        '\n'.join(f'{name} = {value!r}' for name, value in declarations.items()),
        functions(HERE / 'pc_guard_riken_archive.source', ('pc_guard_rankings',)),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        functions(head.FRONTIER / 'formula_fiddle/catalog_prior.py', ('emit',)),
        *map(getsource, (identity_digest, apply_slot, grade)),
        f'grade(inputs, Path("/kaggle/working"), {pins!r})',
    )) + '\n'


def build(out, blind_receipt):
    pins = verified_inputs(blind_receipt)
    common = run_path(str(head.FRONTIER / 'virtual_np/build.py'))
    runtime = grade_runtime(common, pins)
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{head.OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[pins['prediction_ref'], pins['archive_ref'], pins['bridge_ref']],
                dataset_sources=[common['WHEEL'] + '/1', pins['compact_ref']], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(
        device='CPU', outputs=[SCORE], pins=pins, roster_truth_sha256=TRUTH_SHA,
        frozen_rule_sha256=head.RULE_SHA, strict_e18096_scaffold_verified=False, individual_rows_exported=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-receipt', type=Path, default=DEFAULT_BLIND)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
