"""Measure complementary same-formula first choices already present on the frozen lists."""

import argparse
import json
from pathlib import Path

from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave37-top5-model-complement'

RUNNER = r'''
from collections import Counter

STAGE = 'vtchk_v90s2_e1'
SOURCES = ('stock_head', 'exp355_head', 'ice', 'glacier')
ARMS = (*SOURCES, 'older_agree', 'forward_agree', 'cross_agree')
candidate_identity = lru_cache(maxsize=12000)(candidate_identity)


def predictions(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def physical_score_map(keys, resolved, available):
    scores = {}
    for idx, (text, _) in enumerate(resolved):
        value = available.get(text)
        if value is not None and math.isfinite(float(value)):
            scores[keys[idx]] = float(value)
    # Score files can contain a different literal for the same normalized structure.
    if len(scores) < len(keys):
        for text, value in available.items():
            if value is None or not math.isfinite(float(value)):
                continue
            try:
                item = candidate_identity(text)
            except (RuntimeError, ValueError):
                continue
            if item is not None and item[0] in keys:
                scores.setdefault(item[0], float(value))
    return scores


def physical_vote(keys, resolved, available):
    scores = physical_score_map(keys, resolved, available)
    if len(scores) < 2 or keys[0] not in scores:
        return None
    order = sorted(scores, key=lambda key: (-scores[key], keys.index(key)))
    # Checkpoints with a tied top score provide no unique nomination.
    return order[0] if scores[order[0]] - scores[order[1]] > 1e-6 else None


def agree(*votes):
    return votes[0] if votes[0] is not None and all(vote == votes[0] for vote in votes) else None


def seal(archive):
    records = []
    for panel, mount in PANEL_MOUNTS.items():
        root = find_file(mount, 'koushik_stock.csv').parent
        stock = read_csv_rankings(root / 'koushik_stock.csv')
        before = read_csv_rankings(root / 'submission_before_vt.csv')
        virtual = predictions(root / 'vt_lists.json')
        ice = predictions(root / 'ice_work/ice_out.json')
        glacier = predictions(root / 'gl_work/gl_out.json')
        for mid, entry in archive[panel].items():
            slate = entry['slates'][STAGE]
            prefix = slate[:5]
            props = resolve(prefix, (stock[mid], before[mid], (virtual.get(mid) or {}).get('smiles', ())))
            formula = props[0][1] if props else ''
            same = [i for i, (_, value) in enumerate(props) if value and value == formula]
            library = entry['meta']['library_max']
            guarded = entry['meta']['apex_hit'] or library is None or library >= .825
            votes = dict.fromkeys(ARMS)
            if not guarded and len(same) >= 2:
                keys = [prefix[i] for i in same]
                chosen = [props[i] for i in same]
                for label, stage in (('stock_head', 'stock'), ('exp355_head', 'vtchk_exp355')):
                    prior = entry['slates'][stage][:1]
                    if prior and prior[0] in keys:
                        votes[label] = prior[0]
                votes['ice'] = physical_vote(keys, chosen, ice.get(mid, {}))
                votes['glacier'] = physical_vote(keys, chosen, glacier.get(mid, {}))
                votes['older_agree'] = agree(votes['stock_head'], votes['exp355_head'])
                votes['forward_agree'] = agree(votes['ice'], votes['glacier'])
                cross = {x for x in (votes['ice'], votes['glacier']) if x} & {
                    y for y in (votes['stock_head'], votes['exp355_head']) if y}
                if len(cross) == 1:
                    votes['cross_agree'] = next(iter(cross))
            records.append(dict(panel=panel, mid=mid, slate=slate, votes=votes, guarded=bool(guarded),
                                eligible=[prefix[i] for i in same]))
    if len(records) != 391:
        raise ValueError('Incomplete frozen evaluation')
    blob = json.dumps(records, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'top5_model_complement_blind.json').write_bytes(blob)
    return records, hashlib.sha256(blob).hexdigest()


def rank(slate, key):
    return slate.index(key) + 1 if key in slate else 0


def swaps(row, arm):
    slate, key = row['slate'], row['truth']
    nominated = row['votes'][arm]
    old = rank(slate, key)
    if nominated is None or nominated == slate[0]:
        return old, False
    if nominated == key:
        return 1, True
    if old == 1:
        return rank(slate, nominated), True
    return old, True


def summarize(rows):
    baseline = np.asarray([rank(r['slate'], r['truth']) for r in rows])
    base_rr = np.asarray([rr(slot) for slot in baseline])
    groups = np.unique([r['scaffold'] for r in rows], return_inverse=True)[1]
    sizes = np.bincount(groups)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denom = sizes[draws].sum(axis=1)
    arms = {}
    for arm in ARMS:
        slots, changed = zip(*(swaps(row, arm) for row in rows), strict=True)
        delta = np.asarray([rr(slot) for slot in slots]) - base_rr
        samples = np.bincount(groups, weights=delta)[draws].sum(axis=1) / denom
        arms[arm] = dict(delta=float(delta.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                         nominations=sum(row['votes'][arm] is not None for row in rows), changed=sum(changed),
                         fixed=int(((baseline != 1) & (np.asarray(slots) == 1)).sum()),
                         broken=int(((baseline == 1) & (np.asarray(slots) != 1)).sum()))
    possible = Counter()
    may_fix = 0.
    for row, pos in zip(rows, baseline, strict=True):
        if pos < 2 or row['truth'] not in row['eligible'] or row['guarded']:
            continue
        supporting = [arm for arm in SOURCES if row['votes'][arm] == row['truth']]
        possible['headroom'] += 1
        if supporting:
            possible['available'] += 1
            possible['|'.join(supporting)] += 1
            may_fix += 1. - rr(pos)
    return dict(n=len(rows), stock_mrr25=float(base_rr.mean()), arms=arms, headroom=dict(possible),
                available_oracle_delta=float(may_fix / len(rows)))


rows, digest = seal(read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA))
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
for row in rows:
    row['truth'], row['scaffold'] = truths[row['panel']][row['mid']]
groups = dict(all=rows, enveda=[r for r in rows if r['panel'].startswith('e180')],
              external=[r for r in rows if not r['panel'].startswith('e180')])
groups.update({panel: [r for r in rows if r['panel'] == panel] for panel in PANEL_MOUNTS})
report = dict(status='SCORED', competition_submission=False, stock_sha256=REBASE_SHA, vote_sha256=digest,
              results={name: summarize(group) for name, group in groups.items()}, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'top5_model_complement_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[top5-complement] Enveda', json.dumps(report['results']['enveda']), flush=True)
'''


def build(out):
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    shared = '\n'.join((pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings', 'resolve')),
                        pick_functions(ATTRITION, ('read_pin',))))
    source = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + shared + '\n' + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[REBASE, *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    build(parser.parse_args().out)
