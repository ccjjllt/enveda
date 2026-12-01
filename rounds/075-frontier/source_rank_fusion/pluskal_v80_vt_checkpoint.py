"""Replicate the fixed VT checkpoint fallback on the sealed Pluskal64 archive."""

import argparse
from inspect import getsource
import json
from pathlib import Path

import pluskal_v80_vt_score_only as baseline
from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
import v80_vt_checkpoint_fallback as checkpoint


OWNER = 'jiyujia'
SLUG = 'enveda-075-pluskal-vt-checkpoint'
BLIND_REF = f'{OWNER}/{SLUG}/1'
SEAL = 'pluskal_vt_checkpoint_seal.json'
ORDERS = 'pluskal_vt_checkpoint_orders.json'
RESULT = 'pluskal_vt_checkpoint_grade.json'
POLICY = checkpoint.POLICY.replace(
    'Both archives contain only positive protonated cases.',
    'The external archive contains 64 source-held Pluskal Orbitrap identities and 128 measured spectra.',
)


def compare_ablation(inputs, orders):
    prior = json.loads(checked(mounted(inputs, PREVIOUS_BLIND_REF, PREVIOUS_ORDERS), PREVIOUS_ORDERS_PIN).read_bytes())['orders']
    if prior.keys() != orders.keys() or any(row['stock'] != prior[mid]['stock'] for mid, row in orders.items()):
        raise ValueError('The earlier VT ablations used another stock slate')
    return {
        arm: {
            previous: sum(row[arm] != prior[mid][previous] for mid, row in orders.items())
            for previous in ('score_only', 'pre_vt')
        }
        for arm in ARMS if arm != 'stock'
    }


def render(stage, blind_pin=None):
    spec, _ = baseline.verified_inputs()
    receipt = json.loads((checkpoint.REFS / '075-pluskal-v80-vt-score-only-jiyujia-blind-2026-11-30.json').read_text())
    old = receipt['result']
    if (receipt['status'] != 'VERIFIED_BLIND' or old['no_labels'] is not True
            or old['panels']['pluskal64']['stock_sha256'] != spec['stock_sha256']
            or not old['panels']['pluskal64']['strata']['active']):
        raise ValueError('The exact prospective Pluskal archive has no verified VT-active rows')
    meta, raw, evidence = baseline.render(stage, blind_pin, blind_owner=OWNER)
    source = raw.decode()
    constants = dict(ARMS=checkpoint.ARMS, SEAL=SEAL, ORDERS=ORDERS, RESULT=RESULT, POLICY=POLICY)
    for key, value in constants.items():
        source = replace_once(source, f'{key}={getattr(baseline, key)!r}', f'{key}={value!r}')
    if stage == 'blind':
        entry = f'blind(out,{spec!r})'
        definition = getsource(checkpoint.diagnose_panel)
        source = replace_once(source, getsource(baseline.diagnostic.diagnose_panel), definition)
        source = replace_once(source, entry, f'CHECKPOINTS={checkpoint.CHECKPOINTS!r}\n\n{entry}')
        outputs = [SEAL, ORDERS]
        slug = SLUG
    else:
        source = replace_once(source, f"BLIND_REF={receipt['ref']!r}", f'BLIND_REF={BLIND_REF!r}')
        source = replace_once(source, getsource(baseline.detached.summarize_panel), getsource(checkpoint.summarize_panel))
        source = replace_once(
            source,
            "    report = summarize_panel(orders, truth, panel, set(), raw_pre_vt)\n"
            "    report['pre_vt_replay_parity'] = report.pop('pre_vt_rank_parity')\n"
            "    baseline = report['groups']['all']['stock']",
            "    report = summarize_panel(orders, truth, panel, set())\n"
            "    report['orders_differing_from_older_ablations'] = compare_ablation(inputs, orders)\n"
            "    baseline = report['groups']['all']['metrics']['stock']",
        )
        comparison = dict(PREVIOUS_BLIND_REF=receipt['ref'], PREVIOUS_ORDERS=baseline.ORDERS,
                          PREVIOUS_ORDERS_PIN=old['orders_sha256'])
        code = '\n'.join(f'{key}={value!r}' for key, value in comparison.items())
        anchor = 'def grade(inputs, out, spec, control, blind_pin):'
        source = replace_once(source, anchor, f'{code}\n\n{getsource(compare_ablation)}\n\n{anchor}')
        meta['kernel_sources'].append(BLIND_REF)
        outputs = [RESULT]
        slug = SLUG + '-grade'
    compile(source, slug, 'exec')
    meta.update(id=f'{OWNER}/{slug}', title=slug)
    evidence.update(outputs=outputs, known_original_vt_active=old['panels']['pluskal64']['strata']['active'])
    return meta, source.encode(), evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seal-sha256')
    args = parser.parse_args()
    print(json.dumps(write_package(args.out, *render(args.stage, args.seal_sha256)), allow_nan=False))
