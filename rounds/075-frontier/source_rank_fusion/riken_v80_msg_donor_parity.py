"""Package an independent no-label audit of wrong-donor vetoes in primary MSG ranking."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import riken_v80_msg_terminal as shadow


REFERENCE = '075-riken-v80-msg-terminal-2026-11-30.json'
SLUG = 'enveda-075-riken-v80-msg-donor-parity'
RESULT = 'riken_v80_msg_donor_parity.json'


def audit_donor(out, cfg, sealed):
    path = mounted(sealed['ref'].split('/')[1], SEAL)
    expected_seal = json.loads(payload(path, sealed['seal_sha256']))
    expected_bytes = payload(path.with_name(PREDICTIONS), sealed['predictions_sha256'])
    if (expected_seal['input'] != cfg or expected_seal['policy'] != POLICY
            or expected_seal['predictions_sha256'] != sealed['predictions_sha256']
            or expected_seal['status'] != 'sealed' or expected_seal['no_labels'] is not True
            or expected_seal['competition_submission'] or expected_seal['new_model_requests']
            or (expected_seal['cases'], expected_seal['scans']) != (CASES, SCANS)):
        raise ValueError('Exact original source-held blind shadow seal required')
    expected = json.loads(expected_bytes)
    counters, alternatives = Counter(donor_only_veto_before_identity_cap=0), {}
    identify = identity_function()

    def observe(mid, case, real, wrong, bank, legacy, frozen, real_candidates):
        if mid in alternatives:
            raise ValueError('Duplicate case in donor audit')
        if real_candidates != expected[mid]['real'] or case['combined'] != expected[mid]['combined']:
            raise ValueError('The frozen real shortlist or C45-plus-FT slate changed')
        counters['eligible'] += case['eligible']
        counters['cases_with_donor'] += wrong is not None
        counters['eligible_with_donor'] += case['eligible'] and wrong is not None
        alt_bank = frozen
        if case['eligible'] and wrong is not None:
            alt_bank = selected_references(real, None, bank, legacy, Counter())
            for key, refs in bank.items():
                old = legacy.get(key)
                for _, _, _, spec, _ in refs:
                    if (any(near_replica(donor, spec) for _, donor in wrong)
                            and not any(near_replica(view, spec) for _, view in real)
                            and (old is None or not near_replica(old, spec))):
                        counters['donor_only_veto_before_identity_cap'] += 1
        frozen_refs, alt_refs = ({(key, ref[0]) for key, refs in choices.items() for ref in refs}
                                 for choices in (frozen, alt_bank))
        counters['frozen_references'] += len(frozen_refs)
        counters['without_donor_references'] += len(alt_refs)
        counters['references_added_without_donor'] += len(alt_refs - frozen_refs)
        counters['references_displaced_without_donor'] += len(frozen_refs - alt_refs)
        counters['cases_with_changed_reference_pool'] += frozen_refs != alt_refs
        counters['cases_with_changed_identity_pool'] += frozen.keys() != alt_bank.keys()
        alt_candidates = aligned_candidates(real, alt_bank) if alt_bank is not frozen else real_candidates
        as_literal = lambda hits: [item['smiles'] for item in hits]
        frozen_literals, alt_literals = map(as_literal, (real_candidates, alt_candidates))
        counters['cases_with_changed_shortlist_literals'] += frozen_literals != alt_literals
        counters['cases_with_changed_shortlist_evidence'] += real_candidates != alt_candidates
        counters['cases_with_changed_top_identity'] += (
            list(map(identify, frozen_literals[:1])) != list(map(identify, alt_literals[:1])))
        alternatives[mid] = proposals(case['combined'], alt_candidates, case['preserve_head'], identify)

    global observer
    observer = observe
    began = monotonic()
    with TemporaryDirectory(prefix='msg-donor-parity-', dir=out) as folder:
        trial = Path(folder)
        predict_msg(trial, cfg)
        if ((trial / SEAL).read_bytes() != path.read_bytes()
                or (trial / PREDICTIONS).read_bytes() != expected_bytes or alternatives.keys() != expected.keys()):
            raise ValueError('Extra observation failed to reproduce original blind bytes')
    result = {}
    stock = {mid: row['combined'] for mid, row in expected.items()}
    for slot in SLOTS:
        arm = f'rank{slot}'
        frozen = {mid: row['proposed_real'][arm] for mid, row in expected.items()}
        alternative = {mid: options[arm] for mid, options in alternatives.items()}
        changed = sum(frozen[mid] != alternative[mid] for mid in stock)
        result[arm] = dict(
            matches=CASES - changed,
            changed_literals=changed,
            changed_official_order=sum(list(map(identify, frozen[mid])) != list(map(identify, alternative[mid]))
                                       for mid in stock),
            frozen_actions=sum(stock[mid] != frozen[mid] for mid in stock),
            without_donor_actions=sum(stock[mid] != alternative[mid] for mid in stock),
            frozen_sha256=sha256(json.dumps(frozen, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            without_donor_sha256=sha256(json.dumps(alternative, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        )
    result = dict(status='verified', exact_shadow=sealed, cases=CASES, scans=SCANS,
                  frozen_shadow_byte_match=True, counters=dict(counters), arms=result,
                  seconds=round(monotonic() - began, 3), competition_submission=False, labels_used=False)
    digest = dump(out / RESULT, result)
    print(json.dumps(dict(result_sha256=digest, **result), allow_nan=False), flush=True)


def extend_runtime(original, sealed):
    tree = ast.parse(original)
    last = tree.body[-1]
    if (not isinstance(last, ast.Expr) or not isinstance(last.value, ast.Call)
            or not isinstance(last.value.func, ast.Name) or last.value.func.id != 'predict_msg'):
        raise ValueError('Missing the exact blind entry point')
    cfg = ast.literal_eval(last.value.args[1])
    runtime = '\n'.join(original.splitlines()[:last.lineno - 1]) + '\n'
    marker = '        real_candidates = aligned_candidates(real, pairs)\n'
    if runtime.count(marker) != 1:
        raise ValueError('Exact real shortlist observation point changed')
    runtime = runtime.replace(marker, marker + (
        '        observer(mid, case, real, wrong, bank[mid], legacy, pairs, real_candidates)\n'))
    return ('from time import monotonic\n' + runtime + '\n\n' + getsource(audit_donor)
            + f'\nRESULT={RESULT!r}\naudit_donor(Path("/kaggle/working"), {cfg!r}, {sealed!r})\n')


def build(out):
    row = json.loads((shadow.prior.REFS / REFERENCE).read_bytes())['stages']['blind']
    if row['status'] != 'VERIFIED' or row['ref'] != f'{shadow.OWNER}/{shadow.SLUG}/1':
        raise ValueError('Wait for an independently verified exact blind terminal run')
    sealed = dict(ref=row['ref'], seal_sha256=row['seal_sha256'],
                  predictions_sha256=row['aggregate']['predictions_sha256'])
    with TemporaryDirectory() as work:
        source = Path(work) / 'original'
        receipt = shadow.package(source)
        if receipt != row['package']:
            raise ValueError('The local original blind package differs from the exact admitted package')
        raw = (source / 'run.py').read_bytes()
        meta = json.loads((source / 'kernel-metadata.json').read_bytes())
    if sha256(raw).hexdigest() != receipt['runtime_sha256']:
        raise ValueError('The reconstructed original blind runtime changed')
    runtime = extend_runtime(raw.decode(), sealed)
    compile(runtime, SLUG, 'exec')
    meta.update(id=f'{shadow.OWNER}/{SLUG}', title=SLUG)
    meta['kernel_sources'].append(row['ref'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=f'{shadow.OWNER}/{SLUG}/1', mounts=meta['kernel_sources'], sealed=sealed,
                outputs=[RESULT], runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
