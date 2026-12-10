"""Replay the prespecified Wave-42 budget on a separate protonated panel."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import HERE, pick_functions
from build_native_forward_residual_cpu import RUNNER as RESIDUAL, SLUG as RESIDUAL_SLUG
from build_native_forward_top5_cpu import NATIVE, RUNNER as FORWARD, model_settings
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave43-native-forward-replication'

RUNNER = r'''
from collections import Counter
from hashlib import file_digest


def prepare_riken():
    archive = pin(find_file(RIKEN['ref'].split('/')[1], 'pc_guard_gpu_archive.json'), RIKEN['gpu'])
    manifest = json.loads(archive.read_bytes())
    archive_root = archive.parent
    stock = read_csv_rankings(pin(archive_root / 'koushik_stock.csv', STOCK_PIN))
    action_name = 'pc_guard_blind_actions.json'
    actions = json.loads(pin(archive_root / action_name, manifest['hashes'][action_name]).read_bytes())
    apex_name = 'pc_guard_apex_provenance.json'
    apex = json.loads(pin(archive_root / apex_name, manifest['hashes'][apex_name]).read_bytes())
    bridge = pin(find_file(RIKEN['bridge'].split('/')[1], 'acquisition_bridge_seal.json'), RIKEN['bridge_pin'])
    frame = pd.read_parquet(pin(bridge.with_name('test.parquet'), RIKEN['query']))
    if (set(frame['molecule_id'].astype(str)) != stock.keys() or actions.keys() != stock.keys()
            or len(stock) != RIKEN['cases'] or len(frame) != RIKEN['scans'] or not apex['verified_both_sources']):
        raise ValueError('The RIKEN acquisition, slate or protection evidence differs from the frozen roster')
    scans, donors = measured_scans(frame)
    jobs, conditions = [], {}
    for mid, slate in sorted(stock.items()):
        ids = [candidate_identity(smiles) for smiles in slate]
        if any(record is None for record in ids) or len({record[0] for record in ids}) != len(slate):
            raise ValueError(f'Invalid or duplicate normalized stock identities for {mid}')
        selected = diverse_scans(scans.get(mid, []))
        action = actions[mid]
        maximum = action['library_max']
        rivals, events = [], []
        if selected and maximum is not None and maximum < .825 and not action['apex_promotion']:
            rivals = [i for i, (_, formula) in enumerate(ids[:5]) if formula == ids[0][1]]
            if len(rivals) >= 2:
                for scan in selected:
                    _, device, precursor, energy, _ = scan
                    keys = [(slate[i], precursor, energy, device) for i in rivals]
                    conditions.update(dict.fromkeys(keys))
                    events.append((scan, wrong_scan(mid, scan, donors), keys))
        jobs.append(('riken80', mid, [record[0] for record in ids], rivals, events,
                     selected[0][0] if selected else None))
    return jobs, list(conditions), stock, len(scans)


def bind_riken(rows, literals):
    score = pin(find_file(RIKEN['score'].split('/')[1], RIKEN['rank_name']), RIKEN['rank_pin'])
    prior = pd.read_csv(score, dtype={'molecule_id': str}, keep_default_na=False).set_index('molecule_id')
    if not prior.index.is_unique or set(prior.index) != literals.keys():
        raise ValueError('The detached stock grades do not describe the pinned candidate file')
    for row in rows:
        mid = row['mid']
        rank = int(prior.at[mid, 'stock'])
        slate = row['stock']
        if not 0 <= rank <= len(slate):
            raise ValueError(f'Archived truth rank is outside the stock file for {mid}')
        target = slate[rank - 1] if rank else None
        scaffold = str(prior.at[mid, 'scaffold'])
        if rank:
            resolved, scaffold = official_digest_and_scaf(literals[mid][rank - 1])
            if resolved != target:
                raise ValueError(f'Candidate and metric identities differ for {mid}')
        row.update(target=target, scaffold=scaffold, before=rank)


def grade_fixed(rows, selected):
    if not rows:
        return dict(n=0)
    _, clusters = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(clusters)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    totals = sizes[draws].sum(axis=1)
    arms, scores = {}, {}
    for arm in ARMS[:-1]:
        active = {row['mid'] for row in rows} & selected[arm]
        delta, fixed, broken = zip(*(effect(row, arm, row['mid'] in active) for row in rows), strict=True)
        values = np.asarray(delta)
        scores[arm] = values
        arms[arm] = dict(delta=float(values.mean()), ci95=interval(values, clusters, draws, totals),
                         changes=len(active), fixed=sum(fixed), broken=sum(broken))
    gap = scores['raw'] - scores['wrong']
    return dict(n=len(rows), stock_mrr25=float(np.mean([rr(row['before']) for row in rows])),
                paired=sum(row['paired'] > 0 for row in rows), arms=arms,
                paired_gap=dict(delta=float(gap.mean()), ci95=interval(gap, clusters, draws, totals)))


jobs, conditions, literals, scans = prepare_riken()
print('[native-forward-replication] RIKEN scans/candidates', scans, len(conditions), flush=True)
predictions, runtime = author_spectra(INPUT, conditions) if conditions else ({}, {})
riken_rows = score_jobs(jobs, predictions)
riken_pin = freeze(riken_rows)
dev_file = pin(find_file(DEVELOPMENT_MOUNT, 'native_forward_residual_proposals.json'), DEVELOPMENT_PIN)
dev_rows = [row for row in json.loads(dev_file.read_bytes()) if row['panel'].startswith('e180')]
if len(dev_rows) != 217:
    raise ValueError('Incomplete Enveda development proposals')
panels = dict(riken=riken_rows, development=dev_rows)
selected = {panel: {arm: {rows[i]['mid'] for i in indices}
                    for arm, indices in locate_budget(rows, .10).items()}
            for panel, rows in panels.items()}
for picks in selected.values():
    for arm in ARMS[:-1]:
        picks.setdefault(arm, set())
decision_file = OUT / 'native_forward_replication_decisions.json'
decision_file.write_text(json.dumps({panel: {arm: sorted(ids) for arm, ids in picks.items()}
                                     for panel, picks in selected.items()}, sort_keys=True))

# Keep the selected IDs fixed while checking both training-roster and development-panel exposure.
bind_riken(riken_rows, literals)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truth = {panel: bind_e180_truth(mount, compact) for panel, mount in PANEL_MOUNTS.items() if panel.startswith('e180')}
for row in dev_rows:
    target, scaffold = truth[row['panel']][row['mid']]
    row.update(target=target, scaffold=scaffold, before=position(row['stock'], target))
seen_ids, seen_scaffolds, roster_count = exposure_roster()
dev_ids = {row['target'] for row in dev_rows}
dev_scaffolds = {row['scaffold'] for row in dev_rows}
unseen = lambda row: (row['target'] is not None and row['target'] not in seen_ids
                      and row['scaffold'] not in seen_scaffolds and not row['scaffold'].startswith('ACYCLIC:'))
independent = [row for row in riken_rows if unseen(row) and row['target'] not in dev_ids
               and row['scaffold'] not in dev_scaffolds]
report = dict(status='SCORED', competition_submission=False, stock_pin=STOCK_PIN, budget=.10,
              riken_prediction_sha256=riken_pin, development_prediction_sha256=DEVELOPMENT_PIN,
              decision_sha256=hashlib.sha256(decision_file.read_bytes()).hexdigest(),
              roster_count=roster_count, riken_native_query_count=scans, requests=len(conditions), runtime=runtime,
              riken_known_truth=sum(row['target'] is not None for row in riken_rows),
              results=dict(riken=grade_fixed(riken_rows, selected['riken']),
                           riken_unseen=grade_fixed(independent, selected['riken']),
                           enveda=grade_fixed(dev_rows, selected['development']),
                           enveda_roster_unseen=grade_fixed([r for r in dev_rows if unseen(r)], selected['development'])),
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'native_forward_replication_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[native-forward-replication] result', json.dumps(report['results']), flush=True)
'''


def build(out, runtime_bridge):
    refs = HERE.parents[2] / 'data/references'
    historical = json.loads((refs / '075-riken80-exp355-terminal-fresh-2026-12-01.json').read_bytes())
    wave42 = json.loads((refs / '075-wave42-native-forward-residual-2026-12-10.json').read_bytes())
    riken = historical['blind']['result']['panel']
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, RIKEN=riken,
                    STOCK_PIN=historical['blind']['result']['stock_sha256'],
                    DEVELOPMENT_MOUNT=RESIDUAL_SLUG, DEVELOPMENT_PIN=wave42['predictions_sha256'],
                    ARMS=('raw', 'wrong', 'half', 'subtract', 'clipped', 'two_conditions'),
                    VIEWS=('real', 'shift', 'paired_real', 'wrong'), **model_settings(runtime_bridge))
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    code = '\n'.join((pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings')),
                      pick_functions(NATIVE.split('\ndef native_scores(', 1)[0], ('author_spectra', 'entropy_similarity')),
                      pick_functions(FORWARD, ('pin', 'kernel_file', 'scan_condition', 'measured_scans', 'diverse_scans',
                                               'wrong_scan', 'score_jobs', 'exposure_roster', 'interval')),
                      pick_functions(RESIDUAL, ('proposal', 'freeze', 'position', 'effect', 'locate_budget'))))
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble + code + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[wave42['ref'], settings['MODEL_REF'], settings['ROSTER'],
                                riken['ref'], riken['bridge'], riken['score'], *sources[1:3]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runtime-bridge', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.runtime_bridge)
