"""Rescore frozen CASMI first-formula offers on the original measured ICE/GL scan."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import zlib

import casmi2022_native_ce_stage_trace as trace
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c34_formula_supply as supply
import mb110_v80_first_formula_physics as forward
from real_trace_build import functions
from v80_depth_forward import MODEL_PINS


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v80-c34-formula-physics'
GPU_OWNER, SCORE_OWNER = supply.OWNER, supply.SCORE_OWNER
SEAL = 'casmi2022_v80_c34_formula_physics_seal.json'
LEDGER = 'casmi2022_v80_c34_formula_physics_ledger.zlib'
RESULT = 'casmi2022_v80_c34_formula_physics_grade.json'
CASES, BUDGET, SLOT, LIBRARY = 177, 25, 6, .825
POLICY = (
    'Replay original measured CASMI C41 first. For all available anonymous offers keep the original '
    'eligibility guard, the C41 head and the non-first-formula slots. Rescore shared union and anchors '
    'on byte-identical original ICEBERG and GLACIER requests. Require both finite scores on every '
    'candidate shared by the evaluation. Protect the first five of the original terminal list, using '
    'the fixed slot-six supplement only if both scores beat a same-formula top-five anchor. '
    'A nominal candidate must be absent from the original candidate sources and terminal list. '
    'No labels in prediction and no competition submission.'
)


def archived(inputs, pins):
    path = file_for(inputs, ARCHIVE, BLIND_SEAL)
    seal = json.loads(checked(path, pins['seal']))
    if (seal['status'], seal['cases'], seal['scans'], seal['query_sha256'], seal['roster_sha256'],
            seal['no_labels'], seal['competition_submission']) != ('sealed', CASES, CASES, pins['query'],
                                                                    ROSTER_PIN, True, False):
        raise ValueError('Unexpected native measured CASMI seal')

    def raw(name):
        return checked(path.with_name(name), pins['files'][name])

    start = json.loads(raw('pc_lists.json'))
    source = json.loads(raw('four_source_lists.json'))
    c41 = json.loads(raw('e004_candidate_inputs.json'))['pubchem']
    stock = original_slates(raw('casmi2022_v4.csv'))
    frozen = json.loads(raw('casmi2022_v4_predictions.json'))
    provenance = json.loads(raw('final_top5_c41_provenance.json'))
    library = provenance['library']
    if (roster(stock) != ROSTER_PIN or any(v.keys() != stock.keys() for v in (start, source, c41, frozen))
            or not library.keys() <= stock.keys()
            or any(not finite_score(val) for val in library.values())
            or sum(r['guarded'] for r in frozen.values()) != seal['actions']['guarded']
            or any(type(r['guarded']) is not bool or r['v4'] != stock[mid] for mid, r in frozen.items())):
        raise ValueError('Original CASMI C41, terminal, or protection rosters differ')
    requests, scores, spectra, runtime, wires = {}, {}, {}, {}, {}
    for model in MODELS:
        folder = path.parent / f'{model}_work'
        for name in ('in.json', 'out.json', 'out.json.meta.json'):
            relative = f'{model}_work/{model}_{name}'
            if provenance['file_sha256'][relative] != pins['files'][relative]:
                raise ValueError('Measured model artifact differs from the stage-trace digest')
            checked(folder / f'{model}_{name}', pins['files'][relative])
        request, scores[model], runtime[model] = read_native(model, folder)
        wires[model] = request.read_bytes()
        spectra[model] = spectral_array_bytes(request)
        requests[model] = {r['mid']: r for r in json.loads(wires[model])}
    if (wires['ice'] != wires['gl'] or spectra['ice'] != spectra['gl']
            or not requests['ice'].keys() <= stock.keys() or len(requests['ice']) != 176):
        raise ValueError('The two physical lanes must share the original measured 176-query requests')
    return dict(stock=stock, start=start, source=source, c41=c41, library=library, frozen=frozen,
                requests=requests, scores=scores, spectra=spectra['ice'], runtime=runtime)


def plan(offers, archive, helpers, identify):
    results, pending, skipped, requests = {}, {}, {}, []
    for mid, stock in sorted(archive['stock'].items()):
        start, actual = archive['start'][mid], archive['c41'][mid]
        branch, library = archive['source'][mid], archive['library'].get(mid, 1.)
        literals, keys, fz = (start[name] for name in ('pc', 'pc_keys', 'pc_fz'))
        forms = [formula(s) for s in literals]
        prior = actual['pc']
        results[mid] = dict(c41=dict.fromkeys(ARMS, prior), terminal=dict.fromkeys(ARMS, stock),
                            c41_paired=False, nominees=dict.fromkeys(OFFER_ARMS))
        if (not len(literals) == len(keys) == len(fz) == len(set(literals)) == len(set(keys)) <= BUDGET
                or library < .9 and None in forms or not all(map(finite_score, fz))):
            raise ValueError('Original candidate identities or C41 branch order differ')
        original = [archive['scores'][model].get(mid, {}) for model in MODELS]
        order = c41_permutation((literals, keys, fz, forms if library < .9 else []), original, helpers)
        if ([literals[i] for i in order] != prior or [keys[i] for i in order] != actual['pc_keys']
                or fz[:1] + [fz[i] for i in order][1:] != actual['pc_fz']):
            raise ValueError('Original measured C41 did not reproduce exactly')
        if mid not in offers:
            skipped[mid] = 'no_offers'
            continue
        if not archive['frozen'][mid]['guarded'] or library >= LIBRARY:
            skipped[mid] = 'original_guard'
            continue
        scan = archive['requests']['ice'].get(mid, {}).get('spectra', [])
        if (len(scan) != 1 or scan[0]['adduct'] != '[M+H]+' or scan[0]['mode'] != 'positive'
                or not finite_score(scan[0]['prec']) or scan[0]['prec'] <= 0 or not scan[0]['mz']
                or len(scan[0]['mz']) != len(scan[0]['it'])):
            skipped[mid] = 'no_supported_measured_request'
            continue
        if not forms or forms.count(forms[0]) < 2:
            skipped[mid] = 'no_mutable_first_formula_slot'
            continue
        first = forms[0]
        native_ids = {identify(s) for s in literals}
        if None in native_ids:
            skipped[mid] = 'unresolved_original_identity'
            continue
        tails = offer_rows(offers[mid], first, native_ids, set(keys), identify, formula)
        positions = [i for i, value in enumerate(forms) if value == first]
        group = [row for row in zip(literals, keys, fz, forms, strict=True) if row[3] == first]
        anchors = [s for s in stock[:SLOT - 1] if len(stock) == BUDGET and formula(s) == first]
        required = list(dict.fromkeys([*(r[0] for r in group), *(r[0] for a in OFFER_ARMS for r in tails[a]), *anchors]))
        reused = {s for s in required if all(finite_score(row.get(s)) for row in original)}
        new = [s for s in required if s not in reused]
        if new:
            requests.append(dict(mid=mid, spectra=scan, cands=new))
        blocked = {identify(s) for slate in (stock, branch['main'], prior, branch['engine2']) for s in slate}
        pending[mid] = dict(positions=positions, group=group, tails=tails, anchors=anchors, blocked=blocked,
                            required=required, reused=reused, scan_n=1)
    return results, pending, skipped, requests


def sealed_json(inputs, ref, seal_name, rows_name, pin, hash_name):
    path = file_for(inputs, ref, seal_name)
    seal = json.loads(checked(path, pin))
    return seal, json.loads(checked(path.with_name(rows_name), seal[hash_name]))


def blind(inputs, out, pins, offer_pin):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(any(inputs.rglob(n)) for n in (LABEL_FILE, LABEL_MANIFEST,
                                                                               EXPOSURE_FILE, STAGE_ROWS)):
        raise ValueError('Physical prediction must run without score-side artifacts')
    RDLogger.DisableLog('rdApp.*')
    seal, offers = sealed_json(inputs, OFFER_REF, OFFER_SEAL, OFFERS, offer_pin, 'offers_sha256')
    if (seal['status'], seal['role'], seal['cases'], seal['scans'], seal['policy'], seal['no_labels'],
            seal['competition_submission']) != ('sealed', 'blind_offer_selection', CASES, CASES, OFFER_POLICY, True, False):
        raise ValueError('Invalid label-free supply seal')
    archive = archived(inputs, pins)
    if (seal['inputs']['archive_seal'] != pins['seal'] or seal['inputs']['measured_query'] != pins['query']
            or not offers.keys() <= archive['stock'].keys() or len(offers) != seal['active']
            or sum(len(row['control']) for row in offers.values()) != seal['equal_budget']
            or any(not 1 <= len(row['control']) == len(row['expanded']) <= BUDGET for row in offers.values())):
        raise ValueError('The measured offer archives or equal per-query budgets differ')
    packages = mounted_models(inputs)
    helpers = {k: original_helper(v, k) for k, v in packages.items()}
    identify = identity_function()
    results, pending, skipped, requests = plan(offers, archive, helpers, identify)
    with TemporaryDirectory(prefix='casmi-first-formula-physics-', dir=out) as directory:
        scored, runtime = run_forward(requests, archive['spectra'], packages, helpers, archive['runtime'], Path(directory))
    for mid, design in pending.items():
        if not rerank_pair(results[mid], design, [archive['scores'][m][mid] for m in MODELS],
                           [scored[m].get(mid, {}) for m in MODELS], helpers['gl'], identify):
            skipped[mid] = 'incomplete_common_physical_support'
    ledger = {}
    for mid, row in results.items():
        entry = {'c41_paired': row['c41_paired']}
        for stage in ('c41', 'terminal'):
            original = row[stage]['stock']
            arms = row[stage]
            if stage == 'c41':
                original_forms = list(map(formula, original))
                if any(values[:1] != original[:1] or list(map(formula, values)) != original_forms
                       for values in arms.values()):
                    raise ValueError('C41 changed a protected head or formula position')
            elif any(values[:SLOT - 1] != original[:SLOT - 1] or len(values) != len(original)
                     or None in map(identify, values) or len(set(map(identify, values))) != len(original)
                     for values in arms.values()):
                raise ValueError('Terminal output changed a protected head or candidate width')
            entry[stage] = {arm: [identity_pin(key) if key else None for key in map(identify, values)]
                            for arm, values in arms.items()}
        ledger[mid] = entry
    raw = json.dumps(ledger, separators=(',', ':'), allow_nan=False).encode()
    compressed = zlib.compress(raw, 9)
    (out / LEDGER).write_bytes(compressed)
    counts = dict(active=len(offers), planned=len(pending), common_support=sum(r['c41_paired'] for r in results.values()),
                  logical_offers_per_arm=sum(len(r['tails']['control']) for r in pending.values()),
                  actual_unique_requests=sum(len(r['cands']) for r in requests), skips=dict(Counter(skipped.values())),
                  terminal_insertions={a: sum(r['nominees'][a] is not None for r in results.values()) for a in OFFER_ARMS})
    report = dict(status='sealed', role='physical_candidate_identity_ledger', policy=POLICY,
                  no_labels=True, competition_submission=False, cases=CASES,
                  archive=pins, offer_pin=offer_pin, arms=list(ARMS), counts=counts, model_runs=runtime,
                  ledger_sha256=sha256(raw).hexdigest(), compressed_ledger_sha256=sha256(compressed).hexdigest())
    write_json(out / SEAL, report)
    print(json.dumps(counts), flush=True)


def pair_metrics(rows, stage, arm, control):
    ranks = [(row[stage][control], row[stage][arm]) for row in rows]
    diffs = [(1 / b if b else 0.) - (1 / a if a else 0.) for a, b in ranks]
    return dict(cases=len(rows), before_mrr25=fsum(1 / a for a, _ in ranks if a) / len(rows),
                after_mrr25=fsum(1 / b for _, b in ranks if b) / len(rows), delta_mrr25=fsum(diffs) / len(rows),
                gained_top25=sum(a == 0 and b > 0 for a, b in ranks), lost_top25=sum(a > 0 and b == 0 for a, b in ranks),
                gained_top1=sum(a != 1 and b == 1 for a, b in ranks), lost_top1=sum(a == 1 and b != 1 for a, b in ranks))


def grade(inputs, out, pins, held_pins, offer_pin, prediction_ref, blind_pin, relay):
    if relay:
        seal_raw, compressed = (base64.b85decode(part) for part in relay)
    else:
        path = file_for(inputs, prediction_ref, SEAL)
        seal_raw = checked(path, blind_pin)
        compressed = path.with_name(LEDGER).read_bytes()
    seal = json.loads(seal_raw)
    if (sha256(seal_raw).hexdigest() != blind_pin or seal['status'] != 'sealed' or seal['policy'] != POLICY
            or seal['role'] != 'physical_candidate_identity_ledger'
            or seal['archive'] != pins or seal['offer_pin'] != offer_pin or seal['cases'] != CASES
            or seal['arms'] != list(ARMS) or not seal['no_labels'] or seal['competition_submission']
            or sha256(compressed).hexdigest() != seal['compressed_ledger_sha256']):
        raise ValueError('Physical grade must use the exact same sealed stage and offer scope')
    raw = zlib.decompress(compressed)
    ledger = json.loads(raw)
    if sha256(raw).hexdigest() != seal['ledger_sha256'] or roster(ledger) != ROSTER_PIN or len(ledger) != CASES:
        raise ValueError('Invalid relayed physical stage ledger')
    exposure_path = file_for(inputs, held_pins['exposure_ref'], EXPOSURE_FILE)
    exposure = json.loads(checked(exposure_path, held_pins['exposure']))
    held = json.loads(checked(exposure_path.with_name(exposure['eligible_ids']['file']), held_pins['eligible']))
    label_path = file_for(inputs, LABEL_REF, LABEL_FILE)
    manifest = json.loads(checked(label_path.with_name(LABEL_MANIFEST), LABEL_MANIFEST_PIN))
    labels = {r['molecule_id']: r['truth_smiles'] for r in csv.DictReader(StringIO(checked(label_path, LABEL_PIN).decode()))}
    prior_path = file_for(inputs, held_pins['stage_grade_ref'], STAGE_ROWS)
    prior = {r['molecule_id']: r for r in csv.DictReader(StringIO(checked(prior_path, held_pins['stage_rows']).decode()))}
    if (exposure['status'] != 'AUDITED' or exposure['eligible_ids']['sha256'] != held_pins['eligible']
            or exposure['blind_roster_sha256'] != ROSTER_PIN or len(held) != 42 or len(set(held)) != 42
            or set(held) != prior.keys() or not set(held) <= ledger.keys() or labels.keys() != ledger.keys()
            or manifest['status'] != 'sealed' or manifest['mode'] != 'labels' or not manifest['labels_exported']
            or manifest['cohort_roster_sha256'] != ROSTER_PIN or manifest['cases'] != CASES):
        raise ValueError('CASMI independent frozen 42 or prior stage grades changed')
    for row in ledger.values():
        if type(row['c41_paired']) is not bool:
            raise ValueError('Invalid blinded score feasibility flag')
        for stage in ('c41', 'terminal'):
            choices = row[stage]
            base = choices['stock']
            head = SLOT - 1 if stage == 'terminal' else 1
            if (set(choices) != set(ARMS) or len(base) > BUDGET
                    or any(len(ids) != len(base) or ids[:head] != base[:head]
                           or any(key is not None and not re.fullmatch('[a-f0-9]{64}', key) for key in ids)
                           for ids in choices.values())):
                raise ValueError('The hashed physical ledger changed a protected rank or identity scope')
    identify = identity_function()
    rows = {}
    for mid in held:
        identity = identify(labels[mid])
        if identity is None:
            raise ValueError('A sealed CASMI label could not be normalized')
        truth = identity_pin(identity)
        entry = ledger[mid]
        row = {'c41_paired': entry['c41_paired']}
        for stage, key in (('c41', 'measured_c41_pubchem'), ('terminal', 'measured_v4')):
            row[stage] = {a: next((i for i, value in enumerate(values, 1) if value == truth), 0)
                          for a, values in entry[stage].items()}
            if row[stage]['stock'] != int(prior[mid][key]):
                raise ValueError('Detached original C41 or terminal rank failed exact parity')
        rows[mid] = row
    comparisons = [(a, 'stock') for a in OFFER_ARMS]
    if OFFER_ARMS == ('control', 'expanded'):
        comparisons.append(('expanded', 'control'))
    report = dict(status='scored', cases=len(rows), competition_submission=False, policy=POLICY,
                  physical_ref=prediction_ref, physical_seal_sha256=blind_pin, offer_pin=offer_pin,
                  counts=seal['counts'], comparison={stage: {f'{a}_vs_{b}': pair_metrics(list(rows.values()), stage, a, b)
                                                            for a, b in comparisons} for stage in ('c41', 'terminal')}, rows=rows)
    write_json(out / RESULT, report)
    print(json.dumps(report['comparison']), flush=True)


def certified_supply(path, comparison):
    receipt = json.loads(path.read_bytes())
    graded = receipt.get('stages', {}).get('grade', {})
    if receipt.get('status') != 'VERIFIED' or graded.get('status') != 'VERIFIED':
        raise ValueError('Actual independent C34 coverage grade is required')
    result = graded['result']
    pin = result['prediction_seal_sha256']
    if (graded['ref'], result['status'], result['coverage_only'], result['prediction_ref'], result['cases'],
            result['competition_submission'], result['policy']) != (
                supply.SCORE_REF, 'scored', True, supply.BLIND_REF, 42, False, supply.POLICY):
        raise ValueError('Actual independent C34 coverage grade is required')
    gained = (result['expanded_only_outside_full_source_union'] if comparison == 'expanded'
              else result['arm_hits']['control']['outside_full_source_union'])
    if type(gained) is not int or gained < 1 or not re.fullmatch('[a-f0-9]{64}', pin):
        raise ValueError('A real held terminal miss outside the original source union must have been offered')
    return pin


def source_pins():
    receipt = json.loads((REFS / '075-casmi2022-v4-acquisition-stages-2026-11-30.json').read_bytes())
    records = receipt['prediction']
    scopes = trace.input_pins()
    archived = records['sources']['measured']
    if receipt['status'] != 'VERIFIED' or archived['source_ref'] != supply.ARCHIVE \
            or records['origins']['measured'] != scopes['measured']['seal']:
        raise ValueError('Measured physical archive is not the independently witnessed source')
    known = json.loads((REFS / '075-casmi2022-c34-formula-reachability-2026-11-30.json').read_bytes())['result']['refs']
    held_pins = {k: known[k] for k in ('exposure_ref', 'exposure', 'eligible', 'stage_grade_ref', 'stage_rows')}
    return dict(seal=scopes['measured']['seal'], query=scopes['measured']['query'], files=archived['files']), held_pins


def build(stage, out, receipt, comparison, physical_ref=None, physical_pin=None, relay_dir=None):
    offer_pin = certified_supply(receipt, comparison)
    pins, held_pins = source_pins()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    arms = ('control', 'expanded') if comparison == 'expanded' else ('control',)
    constants = {k: globals()[k] for k in ('SEAL', 'LEDGER', 'RESULT', 'CASES', 'BUDGET', 'SLOT', 'LIBRARY', 'POLICY')}
    constants.update({k: getattr(panel, k) for k in ('BLIND_SEAL', 'ROSTER_PIN', 'LABEL_FILE', 'LABEL_REF',
                                                     'LABEL_PIN', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'EXPOSURE_FILE')})
    constants.update(ARCHIVE=supply.ARCHIVE, STAGE_ROWS=trace.ROWS, MODELS=('ice', 'gl'),
                     ARMS=('stock', *arms), OFFER_ARMS=arms, OFFER_REF=supply.BLIND_REF, OFFER_SEAL=supply.SEAL,
                     OFFERS=supply.OFFERS, OFFER_POLICY=supply.POLICY, RELAY=False)
    header = ('import base64,csv,glob,json,os,re,subprocess,sys,zlib\nfrom collections import Counter\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
              'from math import fsum,isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
              'inputs=Path("/kaggle/input"); out=Path("/kaggle/working")')
    readers = functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked', 'original_slates'))
    identity = functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',))
    shared = (readers, identity, getsource(supply.roster), getsource(supply.identity_pin), getsource(trace.write_json))
    if stage == 'blind':
        constants['MODEL_PINS'] = MODEL_PINS
        chemistry = ('from rdkit import Chem\nfrom rdkit.Chem.rdMolDescriptors import CalcMolFormula\n'
                     + functions(FRONTIER / 'virtual_np/final_native_top5.py', ('formula',)))
        specific = [chemistry, forward.installer(),
                    functions(FRONTIER / 'virtual_np/build_mb110_fr_rank5_run.py', ('original_helper',)),
                    functions(FRONTIER / 'virtual_np/build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
                    functions(HERE / 'casmi2022_c41_acquisition_cross.py', ('c41_permutation',)),
                    functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
                    functions(HERE / 'v80_depth_forward.py', ('mounted_models', 'read_native')),
                    *(getsource(fn) for fn in (forward.offer_rows, forward.run_forward, forward.rerank_pair,
                                               archived, plan, sealed_json, blind)), f'blind(inputs,out,{pins!r},{offer_pin!r})']
        owner, name, outputs, image = GPU_OWNER, SLUG, [SEAL, LEDGER], forward.GPU_IMAGE
        mounts, datasets = [supply.ARCHIVE, supply.BLIND_REF], [forward.ASSET, common['WHEEL'] + '/1']
    else:
        if not re.fullmatch(rf'{GPU_OWNER}/{SLUG}/[1-9][0-9]*', physical_ref or '') \
                or not re.fullmatch('[a-f0-9]{64}', physical_pin or ''):
            raise ValueError('Exact sealed physical prediction is required')
        relay = ()
        owner, name, outputs, image = SCORE_OWNER, SLUG + '-score', [RESULT], common['IMAGE']
        mounts, datasets = [held_pins['exposure_ref'], panel.LABEL_REF, held_pins['stage_grade_ref']], [common['WHEEL'] + '/1']
        if relay_dir:
            seal_raw, compressed = (relay_dir / SEAL).read_bytes(), (relay_dir / LEDGER).read_bytes()
            payload = json.loads(seal_raw)
            if (sha256(seal_raw).hexdigest() != physical_pin or payload['role'] != 'physical_candidate_identity_ledger'
                    or not payload['no_labels'] or sha256(compressed).hexdigest() != payload['compressed_ledger_sha256']):
                raise ValueError('Relay only the selected exact label-free outputs')
            relay = tuple(base64.b85encode(part).decode('ascii') for part in (seal_raw, compressed))
        else:
            mounts.append(physical_ref)
        specific = [getsource(pair_metrics), getsource(grade),
                    f'grade(inputs,out,{pins!r},{held_pins!r},{offer_pin!r},{physical_ref!r},{physical_pin!r},{relay!r})']
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                            *shared, *specific)) + '\n'
    if len(runtime.encode()) > 900_000:
        raise ValueError('The anonymous scoring relay exceeds the safe notebook source size')
    compile(runtime, name, 'exec')
    metadata = dict(id=f'{owner}/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=stage == 'blind', enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=datasets, docker_image=image)
    if stage == 'blind':
        metadata['machine_shape'] = 'NvidiaTeslaT4'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{owner}/{name}/1', inputs=mounts, outputs=outputs, comparison=comparison, offer_pin=offer_pin,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, default=REFS / '075-casmi2022-v80-c34-formula-supply-2026-11-30.json')
    parser.add_argument('--comparison', choices=('expanded', 'control'), required=True)
    parser.add_argument('--physical-ref')
    parser.add_argument('--physical-pin')
    parser.add_argument('--relay-dir', type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
