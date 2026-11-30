"""Replay the frozen NPX protection rule using archived lists; run no predictors."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path

from c39_request_cache import identity_function
from native import load_native_lane


SEAL = 'npx_head_protection_seal.json'
PREDICTIONS = 'npx_head_protection_predictions.json'
RANKINGS = ('pre_npx', 'post_npx', 'stage_guard', 'stock', 'terminal_guard', 'all_flips_guard')


def payload(path, expected=None):
    content = path.read_bytes()
    if expected is not None and sha256(content).hexdigest() != expected:
        raise ValueError(f'Unexpected content in {path.name}')
    return content


def mounted(slug, name):
    path, = [p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    return path


def dump(path, value):
    data = (json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n').encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def rankings(content):
    reader = csv.DictReader(StringIO(content.decode()))
    if reader.fieldnames != ['molecule_id', 'smiles']:
        raise ValueError('Unexpected slate columns')
    rows = list(reader)
    lists = {r['molecule_id']: r['smiles'].split(';') for r in rows}
    if len(rows) != len(lists) or any(len(v) > 25 or not all(v) for v in lists.values()):
        raise ValueError('Unexpected slate population or budget')
    return lists


def restore_first(order, key, identify):
    index = next((i for i, smiles in enumerate(order) if identify(smiles) == key), None)
    if index is None:
        return order, False
    return [order[index], *order[:index], *order[index + 1:]], index != 0


def physical_pair(mid, old, new, request, scores):
    scans = [request[m].get(mid, {}).get('spectra') for m in ('ice', 'gl')]
    if not all(scans) or scans[0] != scans[1]:
        return dict(reason='missing_common_scans')
    values = {}
    for model in ('ice', 'gl'):
        pair = [scores[model].get(mid, {}).get(s) for s in (old, new)]
        values[model] = pair
    if any(type(s) not in (int, float) or not math.isfinite(s)
           for pair in values.values() for s in pair):
        return dict(reason='missing_literal_pair', spectra=len(scans[0]))
    preference = 'disagreement_or_tie'
    if all(a > b for a, b in values.values()):
        preference = 'original'
    elif all(b > a for a, b in values.values()):
        preference = 'promoted'
    return dict(reason='paired', preference=preference, values=values, spectra=len(scans[0]))


def predict(out, cohort, parent_slug, count, seal_sha, protocol_sha, pins):
    protocol = Path(__file__).with_name('npx_head_protection_protocol.json')
    payload(protocol, protocol_sha)
    seal_name = cohort + '_koushik_seal.json'
    seal_path = mounted(parent_slug, seal_name)
    parent = seal_path.parent
    seal = json.loads(payload(seal_path, seal_sha))
    if seal['status'] != 'sealed' or seal['queries'] != count:
        raise ValueError('Incorrect GPU run seal')
    input_hashes = {seal_name: seal_sha}

    def read(name):
        expected = pins.get(name) or seal['hashes'].get(name)
        if name == 'final_top5_c41_provenance.json':
            expected = seal['native']['provenance_sha256']
        data = payload(parent / name, expected)
        input_hashes[name] = sha256(data).hexdigest()
        return data

    stock = rankings(read('koushik_stock.csv'))
    npx_audit = json.loads(read('npx_audit.json'))
    if npx_audit['status'] != 'applied':
        raise ValueError('NPX did not apply: ' + npx_audit['status'])
    e180x_path = parent / 'submission_pre_e180x.csv'
    if e180x_path.is_file():
        post_npx = rankings(read(e180x_path.name))
    else:
        e180x_audit = json.loads(read('e180x_audit.json'))
        if e180x_audit['status'] != 'applied' or e180x_audit['changed_lists'] != 0:
            raise ValueError('Cannot establish the post-NPX list without an E180X snapshot')
        post_npx = rankings(read('submission_before_vt.csv'))
    if npx_audit['changed_lists']:
        pre_npx = rankings(read('submission_pre_npx.csv'))
    else:
        if (parent / 'submission_pre_npx.csv').exists():
            raise ValueError('Unexpected NPX backup when the archive reports zero changes')
        pre_npx = post_npx
    raw = json.loads(read('pc_lists.json'))
    reranked = json.loads(read('e004_candidate_inputs.json'))['pubchem']
    if len(stock) != count or any(q.keys() != stock.keys()
                                  for q in (pre_npx, post_npx, raw, reranked)):
        raise ValueError('The archive inputs do not cover the same molecule cohort')
    if any(Counter(pre_npx[m]) != Counter(post_npx[m]) for m in stock):
        raise ValueError('NPX changed phase-input candidate membership')
    changed = sum(pre_npx[m] != post_npx[m] for m in stock)
    literal_flips = sum(pre_npx[m][0] != post_npx[m][0] for m in stock)
    if changed != npx_audit['changed_lists'] or literal_flips != npx_audit['top1_changed']:
        raise ValueError('The snapshots do not reproduce the NPX audit')

    native = json.loads(read('final_top5_c41_provenance.json'))
    request, scores = {}, {}
    for model in ('ice', 'gl'):
        request[model], scores[model], _ = load_native_lane(parent, model, native['file_sha256'])
    identify = identity_function()
    decisions = {}
    candidates = {}
    for mid, stock_order in stock.items():
        before, after = pre_npx[mid], post_npx[mid]
        old, new, final = map(identify, (before[0], after[0], stock_order[0]))
        if not all((old, new, final)):
            raise ValueError(f'Uninterpretable pipeline leader: {mid}')
        c34, c41 = (table[mid].get('pc', []) for table in (raw, reranked))
        pc_heads = [identify(order[0]) if order else None for order in (c34, c41)]
        eligible = old != new and all(k == old for k in pc_heads)
        at_terminal = old != new and final == new
        stage_guard = after
        if eligible:
            stage_guard, applicable = restore_first(after, old, identify)
            if not applicable:
                raise ValueError('NPX replaced the original head within its input permutation')
        full_guard, displayable = restore_first(stock_order, old, identify) if at_terminal else (stock_order, False)
        terminal_guard = full_guard if eligible else stock_order
        candidates[mid] = dict(zip(RANKINGS, (before, after, stage_guard, stock_order, terminal_guard, full_guard)))
        decisions[mid] = dict(literal_flip=before[0] != after[0], official_flip=old != new,
                              c34_support=pc_heads[0] == old, c41_support=pc_heads[1] == old,
                              c34_missing=pc_heads[0] is None, c41_missing=pc_heads[1] is None,
                              stage_action=eligible, np_choice_still_first=at_terminal,
                              terminal_action=eligible and displayable, control_action=displayable,
                              physical=physical_pair(mid, before[0], after[0], request, scores)
                              if old != new else None)
        if any(Counter(stock_order) != Counter(candidates[mid][a])
               for a in ('terminal_guard', 'all_flips_guard')):
            raise ValueError('Terminal guard changed the list membership')
    digest = dump(out / PREDICTIONS, dict(candidates=candidates, decisions=decisions))
    dump(out / SEAL, dict(status='sealed', cohort=cohort, queries=count, parent_slug=parent_slug,
                         protocol_sha256=protocol_sha, source_sha256=input_hashes,
                         code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                         prediction_sha256=digest, npx_changes=changed, literal_flips=literal_flips))


def summary(rows, arm, baseline):
    import numpy as np

    def rr(rank):
        return 1. / rank if rank else 0.

    differences = [rr(r[arm])-rr(r[baseline]) for r in rows]
    groups = defaultdict(list)
    for row, difference in zip(rows, differences):
        groups[row['scaffold']].append(difference)
    sums = np.array([sum(items) for items in groups.values()])
    sizes = np.array([len(items) for items in groups.values()])
    draw = np.random.default_rng(20261128).integers(0, len(groups), (4000, len(groups)))
    return dict(queries=len(rows), mrr25=sum(rr(r[arm]) for r in rows)/len(rows),
                delta_mrr25=sum(differences)/len(rows), paired_scaffold_ci95=np.quantile(
                    sums[draw].sum(1)/sizes[draw].sum(1), [.025, .975]).tolist(),
                cutoffs={k: dict(count=sum(0 < r[arm] <= k for r in rows),
                                 gained=[r['molecule_id'] for r in rows if 0 < r[arm] <= k and not 0 < r[baseline] <= k],
                                 lost=[r['molecule_id'] for r in rows if 0 < r[baseline] <= k and not 0 < r[arm] <= k])
                         for k in (1, 5, 25)})


def score(out, prediction_slug, blind_sha, labels, label_sha, protocol_sha):
    import pyarrow.parquet as pq

    seal_path = mounted(prediction_slug, SEAL)
    blind = json.loads(payload(seal_path, blind_sha))
    if blind['status'] != 'sealed' or blind['protocol_sha256'] != protocol_sha:
        raise ValueError('Wrong frozen predictions')
    frozen = json.loads(payload(seal_path.parent / PREDICTIONS, blind['prediction_sha256']))
    labels = pq.read_table(BytesIO(payload(labels, label_sha)), columns=[
        'molecule_id', 'truth_smiles', 'truth_key', 'source', 'scaffold']).to_pylist()
    if len(labels) != blind['queries'] or set(frozen['candidates']) != {r['molecule_id'] for r in labels}:
        raise ValueError('Scored panel does not match the frozen population')
    identify = identity_function()
    rows = []
    actions = ['literal_flip', 'official_flip', 'stage_action', 'np_choice_still_first',
               'terminal_action', 'control_action', 'c34_missing', 'c41_missing']
    flips = []
    for row in labels:
        mid = row['molecule_id']
        truth = identify(row['truth_smiles'])
        if not truth or truth[0] != row['truth_key']:
            raise ValueError('Label key does not match official normalization')
        slates, decision = frozen['candidates'][mid], frozen['decisions'][mid]
        ranks = {k: next((i for i, s in enumerate(slate, 1) if identify(s) == truth), 0)
                 for k, slate in slates.items()}
        row = dict(molecule_id=mid, source=row['source'], scaffold=row['scaffold'], **ranks)
        rows.append(dict(row, **{k: decision[k] for k in actions}))
        if decision['official_flip']:
            outcome = ('incumbent_correct' if ranks['pre_npx'] == 1 else
                       'promotion_correct' if ranks['post_npx'] == 1 else 'both_wrong')
            flips.append(dict(row, **decision, outcome=outcome))
    result = {}
    base = dict(pre_npx='pre_npx', post_npx='pre_npx', stage_guard='post_npx', stock='stock',
                terminal_guard='stock', all_flips_guard='stock')
    for source in ['all', *sorted({r['source'] for r in rows})]:
        subset = rows if source == 'all' else [r for r in rows if r['source'] == source]
        changes = flips if source == 'all' else [r for r in flips if r['source'] == source]
        result[source] = dict(actions={k: sum(r[k] for r in subset) for k in actions},
                              metrics={a: summary(subset, a, b) for a, b in base.items()},
                              flip_outcomes={k: dict(Counter(r['outcome'] for r in changes if r[k]))
                                             for k in ('official_flip', 'stage_action', 'terminal_action', 'control_action')})
    path = out / 'npx_head_protection_rows.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out / 'npx_head_protection_result.json', dict(status='scored', blind=blind,
         blind_sha256=blind_sha, label_sha256=label_sha, per_query_sha256=sha256(path.read_bytes()).hexdigest(),
         groups=result, flips=flips))
