"""Replay a stock top-five promotion with pre-forward main and physical consensus."""

from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

from apex_recovery import actual_apex
from c39_request_cache import identity_function
from native import load_native_lane
from npx_head_protection import dump, mounted, payload, physical_pair, rankings, restore_first, summary


SEAL = 'main_head_consensus_seal.json'
PREDICTIONS = 'main_head_consensus_predictions.json'
ARMS = {
    'stock': 'stock',
    'native': 'stock',
    'main_agreement': 'stock',
    'main_physical': 'stock',
    'main_physical_engine2': 'stock',
    'main_physical_on_native': 'native',
}
PROTOCOL = (
    'Nominate the common first official identity of the C39 pre-forward main list and '
    'the C41 post-forward main list if it ranks 2–5 in Koushik stock. Require '
    'finite native library_max < 0.90 and no independently reconstructed APEX promotion. '
    'Primary moves the nominee to rank 1 only if the exact incumbent and nominee SMILES '
    'have strict positive margins for both ICE and GL from the same nonempty archived '
    'experimental spectra. The agreement-only control uses the same nomination and locks. '
    'The nested arm also requires the raw C32 Engine2 first identity to agree. The native '
    'overlay applies only where native left the stock leader in place. All moves preserve '
    'positions 6–25, top-five membership and relative order of the other candidates. '
    'The NP60 and MB110 outcomes of individual original branches were already seen. '
    'Class1 is the pre-specified transfer panel. No threshold will be fitted on these panels.'
)


def predict(out, cohort, parent_slug, count, seal_sha, pins):
    seal_path = mounted(parent_slug, cohort + '_koushik_seal.json')
    seal = json.loads(payload(seal_path, seal_sha))
    if seal['status'] != 'sealed' or seal['queries'] != count:
        raise ValueError('Incomplete stock run')
    parent = seal_path.parent
    hashes = {seal_path.name: seal_sha}

    def read(name, pin=None):
        known = pins.get(name) or seal['hashes'].get(name)
        if known and pin and known != pin:
            raise ValueError(f'Conflicting recorded hashes for {name}')
        raw = payload(parent / name, pin or known)
        hashes[name] = sha256(raw).hexdigest()
        return raw

    stock = rankings(read('koushik_stock.csv'))
    native_ranks = rankings(read('submission.csv'))
    before_vt = rankings(read('submission_before_vt.csv'))
    c41 = json.loads(read('final_top5_c41_provenance.json', seal['native']['provenance_sha256']))
    inner = json.loads(read('e004_verification.json'))
    if not inner['is_full_run'] or inner['base_errors'] or set(inner['processed_ids']) != stock.keys():
        raise ValueError('Incomplete inner source lists')
    candidates = json.loads(read('e004_candidate_inputs.json', inner['hashes']['e004_candidate_inputs.json']))
    post_main = json.loads(read('four_source_lists.json'))
    if len(stock) != count or any(table.keys() != stock.keys() for table in (
        native_ranks, before_vt, c41['library'], candidates['base_tail'], candidates['engine2'], post_main,
    )):
        raise ValueError('Mismatched source population')

    apex, apex_source, apex_count = actual_apex(
        read, lambda name: (parent / name).is_file(),
        rankings(read('submission_pre_apex_extlib.csv')), before_vt, cohort,
    )
    request, scores = {}, {}
    for model in ('ice', 'gl'):
        request[model], scores[model], _ = load_native_lane(parent, model, c41['file_sha256'])
        hashes.update({name: pin for name, pin in c41['file_sha256'].items()
                       if name.startswith(model + '_work/')})

    identify = identity_function()

    def head(order):
        return identify(order[0]) if order else None

    decisions = {}
    slates = {}
    for mid, order in stock.items():
        original = [identify(s) for s in order]
        native = native_ranks[mid]
        if (None in original or len(set(original)) != len(original)
                or Counter(order[:5]) != Counter(native[:5]) or order[5:] != native[5:]):
            raise ValueError(f'Invalid archived top five for {mid}')
        after_main = post_main[mid]['main']
        engine2 = candidates['engine2'][mid].get('smiles', [])
        if engine2 != post_main[mid]['engine2']:
            raise ValueError(f'Raw engine list disagrees with the four-source archive for {mid}')
        prior_head = head(candidates['base_tail'][mid])
        main_head = head(after_main)
        needs_change = main_head is not None and main_head in original[1:5]
        agrees = prior_head == main_head and needs_change
        strength = c41['library'][mid]
        if type(strength) not in (int, float) or not math.isfinite(strength):
            raise ValueError(f'Invalid main library maximum for {mid}')
        strong = strength >= .9
        paired = None
        staged = physical = independent = order
        native_overlay = native
        if agrees and not strong and mid not in apex:
            i = original.index(main_head)
            staged, _ = restore_first(order, main_head, identify)
            paired = physical_pair(mid, order[0], order[i], request, scores)
            if paired.get('preference') == 'promoted':
                physical = staged
                if head(engine2) == main_head:
                    independent = staged
                if head(native) == original[0]:
                    native_overlay, _ = restore_first(native, main_head, identify)
        lists = dict(zip(ARMS, (order, native, staged, physical, independent, native_overlay), strict=True))
        if any(item[5:] != order[5:] or Counter(item[:5]) != Counter(order[:5]) for item in lists.values()):
            raise ValueError(f'Protected positions changed for {mid}')
        decisions[mid] = dict(
            main_in_stock_top_five=needs_change, pre_post_main_agreement=agrees, strong_library=strong,
            apex_promotion=mid in apex, engine2_agrees=main_head is not None and head(engine2) == main_head,
            physical_status=paired['reason'] if paired else 'not_requested', physical_preference=(
                paired.get('preference') if paired else None),
            actions={a: head(value) != head(lists[ARMS[a]]) for a, value in lists.items()},
            same_primary_native_head=head(physical) == head(native),
        )
        slates[mid] = lists
    file_sha = dump(out / PREDICTIONS, dict(candidates=slates, decisions=decisions))
    dump(out / SEAL, dict(status='sealed', cohort=cohort, queries=count, parent_slug=parent_slug,
                         protocol=PROTOCOL, source_sha256=hashes, apex_recovery=apex_source,
                         apex_promotions=apex_count, prediction_sha256=file_sha,
                         code_sha256=sha256(Path(__file__).read_bytes()).hexdigest()))


def score(out, prediction_slug, blind_sha, labels_path, label_sha):
    import pyarrow.parquet as pq

    seal = mounted(prediction_slug, SEAL)
    blind = json.loads(payload(seal, blind_sha))
    if blind['status'] != 'sealed' or blind['protocol'] != PROTOCOL:
        raise ValueError('Unexpected frozen prediction')
    frozen = json.loads(payload(seal.parent / PREDICTIONS, blind['prediction_sha256']))
    labels = pq.read_table(BytesIO(payload(labels_path, label_sha)), columns=[
        'molecule_id', 'truth_smiles', 'truth_key', 'source', 'scaffold',
    ]).to_pylist()
    if len(labels) != blind['queries'] or frozen['candidates'].keys() != {r['molecule_id'] for r in labels}:
        raise ValueError('Anonymized labels and frozen predictions disagree')
    identify = identity_function()
    rows = []
    for row in labels:
        mid = row['molecule_id']
        truth = identify(row['truth_smiles'])
        if not truth or truth[0] != row['truth_key']:
            raise ValueError(f'Label identity disagrees for {mid}')
        slates, decision = frozen['candidates'][mid], frozen['decisions'][mid]
        ranks = {arm: next((i for i, s in enumerate(slate, 1) if identify(s) == truth), 0)
                 for arm, slate in slates.items()}
        rows.append(dict(molecule_id=mid, source=row['source'], scaffold=row['scaffold'], **ranks,
                         **{k: v for k, v in decision.items() if k != 'actions'},
                         **{'fired_' + k: v for k, v in decision['actions'].items()}))
    result = {}
    for group in ['all', *sorted({r['source'] for r in rows})]:
        subset = rows if group == 'all' else [r for r in rows if r['source'] == group]
        result[group] = dict(metrics={arm: summary(subset, arm, base) for arm, base in ARMS.items()},
                             actions={arm: sum(r['fired_' + arm] for r in subset) for arm in ARMS},
                             primary_native_different_heads=sum(not r['same_primary_native_head'] for r in subset),
                             physical_status=dict(Counter(r['physical_status'] for r in subset)))
    path = out / 'main_head_consensus_rows.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out / 'main_head_consensus_result.json', dict(
        status='scored', blind=blind, blind_sha256=blind_sha, label_sha256=label_sha,
        per_query_sha256=sha256(path.read_bytes()).hexdigest(), groups=result,
    ))
