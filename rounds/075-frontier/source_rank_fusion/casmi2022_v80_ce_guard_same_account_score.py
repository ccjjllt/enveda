"""Grade the exact Qingyu C32 finite-CE trial with reconstructed public labels."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_c34_formula_reachability as reach
import casmi2022_c34_msbuddy_same_account_score as public
import casmi2022_holdout_assets as acquisition
import casmi2022_native_ce_stage_trace as trace
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c34_formula_supply as supply
import casmi2022_v80_ce_guard as candidate
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = candidate.SLUG + '-score'
REF = f'{public.OWNER}/{candidate.SLUG}/2'
ARMS = ('stock', 'guarded')


def grade(inputs, out, pins):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, C32_REF, C32_SEAL)
    seal = json.loads(checked(path, pins['trial_seal']))
    rows = json.loads(checked(path.with_name(C32_ORDERS), seal['report_sha256']))
    if (rdBase.rdkitVersion != '2026.03.3' or seal['status'] != 'sealed' or seal['query_sha256'] != QUERY_PIN
            or seal['roster_sha256'] != ROSTER_PIN or seal['stock_prediction_sha256'] != pins['stock_seal']
            or seal['stock_source_sha256'] != pins['stock_source'] or seal['stock_parity'] is not True
            or seal['no_labels'] is not True or seal['competition_submission'] is not False
            or len(rows) != CASES or seal['cases'] != CASES or roster(rows) != ROSTER_PIN):
        raise ValueError('The guarded C32 prediction did not reproduce its exact original missing-CE archive')
    computed = (sum(row['finite_logits'] is not None for row in rows.values()),
                sum(row['finite_logits'] == [False, True] for row in rows.values()),
                sum(row['stock'] != row['guarded'] for row in rows.values()))
    if computed != (seal['recomputed'], seal['recovered'], seal['changed_orders']):
        raise ValueError('The blinded candidate rows do not reproduce the C32 online counts')

    exposure = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, pins['exposure']))
    witness = audit['eligible_ids']
    eligible = json.loads(checked(exposure.with_name(witness['file']), pins['eligible']))
    if (audit['status'] != 'AUDITED' or audit['cases'] != CASES or audit['blind_roster_sha256'] != ROSTER_PIN
            or witness['sha256'] != pins['eligible'] or len(eligible) != 42 or len(set(eligible)) != 42
            or audit['assets']['blind'] != dict(ref=ORIGINAL_BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)):
        raise ValueError('Expected the original, independently defined 42 eligible CASMI queries')
    labels = reproduce_labels(inputs, pins['public_release'])
    if labels.keys() != rows.keys() or not set(eligible) <= rows.keys():
        raise ValueError('Public labels do not reproduce the frozen prediction roster')
    identify = identity_function()
    losses = []
    for mid in eligible:
        truth = identify(labels[mid])
        if truth is None:
            raise ValueError('Invalid detached label identity')
        row = rows[mid]
        ranks = {}
        for arm in ARMS:
            if not isinstance(row[arm], list) or len(row[arm]) > 80:
                raise ValueError('C32 candidate budget differs from the archived replay')
            ranks[arm + '_c32'] = next((k for k, smi in enumerate(row[arm], 1) if identify(smi) == truth), 0)
        losses.append(dict(**ranks, recovered=row['finite_logits'] == [False, True]))
    scopes = {'all': losses, 'finite_recovered': [row for row in losses if row['recovered']]}
    scores = {name: dict(cases=len(values), scores=score_stage(values, 'c32') if values else None)
              for name, values in scopes.items()}
    result = dict(status='scored', scope='C32 only. Exact missing collision energy and same original candidate pool.',
                  prediction_ref=C32_REF, prediction_sha256=pins['trial_seal'], eligible_sha256=pins['eligible'],
                  blind_cases=CASES, graded_cases=len(losses), recomputed=computed[0], recovered=computed[1],
                  changed_orders=computed[2], paired=scores, competition_submission=False, individual_rows_exported=False)
    digest = write_json(out / RESULT, result)
    print(json.dumps(dict(result_sha256=digest, **result), allow_nan=False), flush=True)


def build(out, pin):
    if not re.fullmatch('[a-f0-9]{64}', pin):
        raise ValueError('The exact Qingyu /2 JSON output hash is required')
    source = json.loads((supply.REFS / '075-casmi2022-msbuddy-public-grade-asset-2026-11-30.json').read_bytes())
    released = json.loads((supply.REFS / '075-casmi2022-holdout-assets-2026-11-29.json').read_bytes())
    stock = json.loads((supply.REFS / '075-casmi2022-v80-c32-ce-guard-qingyu-2026-11-30.json').read_bytes())
    known = trace.input_pins()
    archive = released['verified_assets']['labels']['manifest']['archive']
    if (source['status'] != 'VERIFIED' or source['ref'] != public.PUBLIC_REF or released['status'] != 'VERIFIED'
            or archive != released['verified_assets']['blind']['manifest']['archive']
            or stock['active_ref'] != REF or stock['mirror_ref'] != supply.MIRROR
            or stock['immutable_stock_ref'] != known['missing']['ref']
            or stock['immutable_stock_seal_sha256'] != known['missing']['seal']):
        raise ValueError('The original public source and same-account C32 archive are not verified')
    pins = {name: known[name] for name in ('exposure_ref', 'exposure', 'eligible')}
    pins.update(trial_seal=pin, public_release=archive, stock_seal=known['missing']['seal'],
                stock_source=known['missing']['files'][candidate.SOURCES])
    values = {key: getattr(panel, key) for key in ('CASES','QUERY_PIN','ROSTER_PIN','BLIND_FILE','BLIND_PIN',
                                                  'LABEL_REF','LABEL_FILE','LABEL_MANIFEST','LABEL_PIN',
                                                  'LABEL_MANIFEST_PIN','EXPOSURE_FILE')}
    values.update(C32_REF=REF, C32_SEAL=candidate.SEAL, C32_ORDERS=candidate.REPORT, RESULT=candidate.RESULT,
                  PUBLIC_REF=public.PUBLIC_REF, PUBLIC_SEAL=public.PUBLIC_SEAL, ORIGINAL_BLIND_REF=panel.BLIND_REF,
                  MIRROR=supply.MIRROR, ARMS=ARMS)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    parser = Path(acquisition.__file__).read_text().split('\ndef package(destination):', 1)[0]
    startup = ('import subprocess,sys\nfrom functools import lru_cache\nfrom math import fsum\n'
               'inputs=Path("/kaggle/input"); out=Path("/kaggle/working")')
    stage = getsource(trace.score_stage).replace('missing', 'stock').replace('measured', 'guarded')
    runtime = '\n\n'.join((parser, 'public_roster=roster', startup, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k}={v!r}' for k, v in values.items()),
                           functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                           *(getsource(f) for f in (reach.checked,reach.file_for,supply.roster,supply.write_json,
                                                    public.acquisition_key,public.reproduce_labels,grade)),
                           stage, f'grade(inputs,out,{pins!r})'))
    compile(runtime, SLUG, 'exec')
    mounts = [REF, public.PUBLIC_REF, supply.MIRROR, pins['exposure_ref']]
    meta = dict(id=f'{public.OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=mounts, docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, prediction_sha256=pin, output=candidate.RESULT,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--pin', required=True)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
