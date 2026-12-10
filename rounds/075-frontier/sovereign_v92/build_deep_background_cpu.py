"""Measure candidate-specific v90 score correction on frozen deep reservoirs."""

import argparse
import ast
import json
from pathlib import Path

from build_deep_fragment_retrieval_cpu import DEEP_SOURCE, RUNNER as DEEP_RUNNER
from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, HERE, PANEL_SOURCES, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave28-deep-background-cpu'
RESERVOIR_SHA = '248fec3424b9a34fab715b7144508494243e7405e3c437b59a2d45bf9b1cb5c8'


RUNNER = r'''
pool_identity = lru_cache(60000)(mol_info)
FRACTIONS = (.25, 1.)
ARMS = ('raw', 'background', 'permuted', 'wrong_only', 'retrieval_prior')
DEPTHS = (1, 5, 20)


def merge_pool(primary, supplied):
    candidates = {}
    for items, from_c34 in ((primary['cands'], False), (supplied.get('cands', ()), True)):
        for smiles, stock, depth, _, real, wrong, formula, _ in items:
            if depth is None:
                continue
            resolved = pool_identity(smiles)
            if resolved is None or not math.isfinite(real) or not math.isfinite(wrong):
                continue
            key = resolved[0]
            row = candidates.setdefault(key, dict(key=key, smiles=smiles, stock=stock, depth=depth, formula=formula,
                                                  real=float(real), wrong=float(wrong), c34=None))
            if from_c34:
                row['c34'] = depth
                row['depth'] = min(row['depth'], depth)
    return list(candidates.values())


def scaled(values, base):
    lo, hi = np.quantile(values[base], [.1, .9])
    return (values - np.median(values[base])) / max(hi - lo, 1.)


def proposals(panel, mid, case, extra, positive_only):
    pool = merge_pool(case, extra)
    stock = sorted((row for row in pool if row['stock'] is not None), key=lambda row: row['stock'])
    outside = [row for row in pool if row['stock'] is None]
    row = dict(panel=panel, mid=mid, stock=[r['key'] for r in stock], positive_only=positive_only,
               outside={r['key']: r['depth'] for r in outside}, can_compare=False, candidates=[],
               shortlists={arm: [] for arm in ARMS}, priority=None)
    library = case['library_max']
    if not positive_only or library is None or not math.isfinite(library) or library >= .825 or len(stock) < 5 or not outside:
        return row

    pool = stock + outside
    base = slice(0, len(stock))
    actual = scaled(np.asarray([c['real'] for c in pool]), base)
    background = scaled(np.asarray([c['wrong'] for c in pool]), base)
    ids = [c['key'] for c in outside]
    raw_outside = actual[len(stock):]
    penalty = .5 * np.clip(background[len(stock):], 0., 2.)
    seed = int(hashlib.sha256(f'{panel}/{mid}'.encode()).hexdigest()[:16], 16)
    permuted = np.random.default_rng(seed).permutation(penalty)
    scores = {'raw': raw_outside, 'background': raw_outside - penalty, 'permuted': raw_outside - permuted,
              'wrong_only': background[len(stock):], 'retrieval_prior': [-c['depth'] for c in outside]}
    for arm, values in scores.items():
        order = sorted(range(len(outside)), key=lambda i: (-values[i], outside[i]['depth'], ids[i]))[:max(DEPTHS)]
        row['shortlists'][arm] = [ids[i] for i in order]
    row.update(can_compare=True, candidates=ids, priority=float(raw_outside.max() - actual[:5].max()))
    return row


def predict():
    path = find_file(RESERVOIR_MOUNT, 'b2_deep_v90_raw_scores.json')
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RESERVOIR_SHA
    pools = json.loads(raw)
    rows = []
    for panel, mount in PANEL_MOUNTS.items():
        query = find_file(mount, 'effective_query_spectra.parquet', optional=True)
        scans = pd.read_parquet(query) if query else _read_ice_queries(find_file(mount, 'ice_in.json'))
        signs = {str(mid): bool(len(group) and group.astype(str).str.strip().str.endswith('+').all())
                 for mid, group in scans.groupby('molecule_id').adduct}
        domain = pools['regime1'][panel]
        if signs.keys() != domain.keys():
            raise ValueError(f'{panel} archived spectra and deep candidate rosters differ')
        for mid, case in domain.items():
            added = pools['regime2_mb110'].get(mid, {}) if panel == 'mb110' else {}
            rows.append(proposals(panel, mid, case, added, signs[mid]))
    assert len(rows) == 391
    payload = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'deep_background_predictions.json').write_bytes(payload)
    pin = hashlib.sha256(payload).hexdigest()
    print('[deep-background] sealed', pin, flush=True)
    return rows, pin


def grade(rows):
    global SLOT
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    truths = {name: bind_e180_truth(mount, compact) for name, mount in PANEL_MOUNTS.items() if name.startswith('e180')}
    truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
    for row in rows:
        truth, scaffold = truths[row['panel']][row['mid']]
        position = row['stock'].index(truth) + 1 if truth in row['stock'] else 0
        row.update(truth=truth, scaffold=scaffold, rank=position)

    cohorts = {'all': rows, 'positive_only': [r for r in rows if r['positive_only']],
               'enveda': [r for r in rows if r['panel'].startswith('e180')],
               'external': [r for r in rows if not r['panel'].startswith('e180')]}
    cohorts.update({p: [r for r in rows if r['panel'] == p] for p in PANEL_MOUNTS})
    selected = {}
    for panel in PANEL_MOUNTS:
        available = sorted((r for r in rows if r['panel'] == panel and r['can_compare']),
                           key=lambda r: (-r['priority'], r['mid']))
        selected[panel] = {f: {r['mid'] for r in available[:math.ceil(f * len(available))]} for f in FRACTIONS}
    for row in rows:
        row['moves'] = {}
        for fraction in FRACTIONS:
            active = row['mid'] in selected[row['panel']][fraction]
            for arm in ARMS:
                row['moves'][f'{arm}_{fraction:g}'] = row['shortlists'][arm][0] if active else None

    reports = {}
    for name, cohort in cohorts.items():
        if not cohort:
            continue
        score = dict()
        for slot in (1, 3, 5):
            SLOT = slot
            score[str(slot)] = evaluate(cohort)
            if slot == 1:
                for arm, values in score[str(slot)]['arms'].items():
                    values['fixed_head'] = sum(r['moves'][arm] == r['truth'] for r in cohort)
                    values['broken_head'] = sum(r['moves'][arm] is not None and r['rank'] == 1 for r in cohort)
        candidates = [r for r in cohort if r['can_compare']]
        reports[name] = dict(n=len(cohort), eligible=len(candidates), placement=score, shortlist={
            arm: {str(k): sum(r['truth'] in r['shortlists'][arm][:k] for r in candidates) for k in DEPTHS} for arm in ARMS})
    return reports


rows, sealed = predict()
report = dict(status='SCORED', competition_submission=False, reservoir_sha256=RESERVOIR_SHA,
              predictions_sha256=sealed, n=len(rows), fractions=FRACTIONS,
              policy='Penalize only positive archive-wrong score deviations, clipped to two query-relative scales. All arms use the same placement budget and no labels for selection.',
              control='The archive paired each query with the next sorted query in its panel; donors were not mass matched.',
              results=grade(rows), elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'deep_background_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
for group in ('all', 'enveda', 'external'):
    info = report['results'][group]
    print('[deep-background]', group, json.dumps(dict(eligible=info['eligible'], shortlist=info['shortlist'],
             deltas={slot: {arm: value['delta'] for arm, value in data['arms'].items()}
                     for slot, data in info['placement'].items()})), flush=True)
'''


def panel_bundle():
    b2 = HERE.parent / 'phase6_breakthrough' / 'build_b2_deep_v90.py'
    deep_source = next(ast.literal_eval(node.value) for node in ast.parse(b2.read_text()).body
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RUNNER'
                                                               for t in node.targets))
    graph_source = (HERE.parent / 'scorer_v92_graph' / 'eval_5panel_v92.py').read_text()
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)), pick_functions(graph_source, ('_read_ice_queries',)),
                           pick_functions(deep_source, ('mol_info',)), pick_functions(DEEP_RUNNER, ('rr', 'evaluate')),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                                           'bind_pluskal_truth', 'bind_mb110_truth'))))
    panels = {**PANEL_SOURCES, **EXTERNAL_PANELS}
    return helpers, {key: ref.split('/')[1] for key, ref in panels.items()}, [DEEP_SOURCE, *panels.values(), *EXTERNAL_LABELS]


def build(out):
    helpers, mounts, kernel_sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, RESERVOIR_MOUNT=DEEP_SOURCE.split('/')[1], RESERVOIR_SHA=RESERVOIR_SHA)
    preamble = DEEP_RUNNER.split('exec(FRAGMENT_MODULE', 1)[0]
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble + RUNNER
    compile(helpers, 'deep_background_helpers', 'exec')
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=kernel_sources)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
