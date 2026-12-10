"""Compare the December COCONUT release to the older public catalogue on E217."""

import argparse
import json
from pathlib import Path

from build_coconut_release_cpu import SLUG as ASSETS_SLUG, URL
from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_e217_paired_scan_cpu import PANEL_SOURCES, SCORER_SOURCE, pick_functions
from build_negative_ion_odds_cpu import RUNNER as ODDS
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave41-coconut-delta-grade'
ASSETS = f'qingyu1232/{ASSETS_SLUG}/1'
LEGACY = 'prvsiyan/coconut-casmi26-candidates/3'

RUNNER = r'''
from collections import Counter
import importlib.util

STAGE = 'vtchk_v90s2_e1'
PROTON = 1.007276466621
LIMIT = 100
ARMS = ('old_v90', 'dec_v90', 'new_v90', 'new_citation', 'paired_real', 'paired_wrong')


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_catalogues():
    manifest = json.loads(find_file(ASSET_MOUNT, 'coconut_dec2026_manifest.json').read_bytes())
    if manifest['status'] != 'MATERIALIZED' or manifest['source'] != RELEASE_URL or manifest['competition_inputs']:
        raise ValueError('Unexpected COCONUT release source')
    fresh = find_file(ASSET_MOUNT, manifest['output'])
    if digest(fresh) != manifest['output_sha256']:
        raise ValueError('Published index differs from its materialization receipt')
    old = pd.read_parquet(find_file(LEGACY_MOUNT, 'coco_candidates.parquet'), columns=['smiles', 'monoisotopic_mass'])
    old = old.rename(columns={'monoisotopic_mass': 'mass'}).assign(dois=0)
    dec = pd.read_parquet(fresh, columns=['smiles', 'mass', 'dois'])
    return [data.dropna().sort_values('mass', kind='stable', ignore_index=True) for data in (old, dec)], manifest


@lru_cache(maxsize=50000)
def known(smi):
    try:
        return official_digest_and_scaf(smi)[0]
    except (AssertionError, RuntimeError, ValueError):
        return None


def shortlist(table, sorted_mass, parent, exclude):
    radius = parent * 1e-5
    lo, hi = np.searchsorted(sorted_mass, [parent - radius, parent + radius])
    subset = table.iloc[lo:hi].copy()
    subset['error'] = (subset.mass - parent).abs()
    records = {}
    for row in subset.sort_values('error', kind='stable').itertuples():
        identity = known(row.smiles)
        if identity is not None and identity not in exclude:
            records.setdefault(identity, (row.smiles, int(row.dois), float(row.error)))
    return records


def neural_order(scorer, scans, records):
    ids = list(records)[:LIMIT]
    if not scans or not ids:
        return []
    values = scorer.score_candidates(scans, [records[key][0] for key in ids])
    return [ids[i] for i in np.argsort(-values, kind='stable') if np.isfinite(values[i])]


def freeze(catalogue, scorer, archive):
    frozen = []
    for panel, mount in PANEL_MOUNTS.items():
        frame = pd.read_parquet(find_file(mount, 'effective_query_spectra.parquet'))
        queries, donor_index = pair_queries(frame)
        for mid, entry in archive[panel].items():
            measurements = [scan for scan in queries[mid] if scan[0] in ('[M+H]+', '[M+H]1+')]
            slate = entry['slates'][STAGE]
            library = entry['meta']['library_max']
            guard = entry['meta']['apex_hit'] or library is None or library >= .825
            row = dict(panel=panel, mid=mid, slate=slate, guard=bool(guard), ordered=dict.fromkeys(ARMS, []),
                       old=[], dec=[], new=[], paired=0)
            if measurements:
                parent = float(np.median([scan[2] - PROTON for scan in measurements]))
                if parent > 0:
                    old, dec = [shortlist(table, mass, parent, set(slate)) for table, mass in catalogue]
                    new = {key: value for key, value in dec.items() if key not in old}
                    scans = [item[-1] for item in measurements[:6]]
                    row.update(old=list(old), dec=list(dec), new=list(new))
                    row['ordered'].update(old_v90=neural_order(scorer, scans, old), dec_v90=neural_order(scorer, scans, dec),
                                          new_v90=neural_order(scorer, scans, new),
                                          new_citation=sorted(new, key=lambda k: (-new[k][1], new[k][2], k))[:LIMIT])
                    if new and not guard:
                        real, wrong = matched(mid, measurements[:6], donor_index)
                        row['ordered'].update(paired_real=neural_order(scorer, real, new),
                                              paired_wrong=neural_order(scorer, wrong, new))
                        row['paired'] = len(wrong)
            frozen.append(row)
        print('[coconut-delta] sealed', panel, len(archive[panel]), flush=True)
    assert len(frozen) == 217
    raw = json.dumps(frozen, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'coconut_delta_blind.json').write_bytes(raw)
    return frozen, hashlib.sha256(raw).hexdigest()


def rr(slate, key):
    return 1. / (slate.index(key) + 1) if key in slate else 0.


def grade(rows):
    if not rows:
        return dict(n=0)
    stock = np.asarray([rr(row['slate'], row['truth']) for row in rows])
    cluster = np.unique([row['scaffold'] for row in rows], return_inverse=True)[1]
    counts = np.bincount(cluster)
    draws = np.random.default_rng(20261210).integers(len(counts), size=(4000, len(counts)))
    denom = counts[draws].sum(axis=1)

    def interval(delta):
        sums = np.bincount(cluster, weights=delta)
        return np.quantile(sums[draws].sum(axis=1) / denom, [.025, .975]).tolist()

    results, changes = {}, {}
    for arm in ARMS:
        values, hits = [], Counter()
        for row in rows:
            old, truth, selected = row['slate'], row['truth'], row['ordered'][arm]
            for k in (1, 5, 25, 100):
                hits[f'top{k}'] += truth in selected[:k]
            if selected and not row['guard'] and len(old) >= 5:
                old = old[:4] + selected[:1] + old[4:24]
            values.append(rr(old, truth))
        delta = np.asarray(values) - stock
        changes[arm] = delta
        results[arm] = dict(recall=dict(hits), delta=float(delta.mean()), ci95=interval(delta),
                            newly_recalled=int(((stock == 0) & (np.asarray(values) > 0)).sum()))
    available = {key: sum(row['truth'] in row[key] for row in rows) for key in ('old', 'dec', 'new')}
    count = {key: sum(bool(row[key]) for row in rows) for key in ('old', 'dec', 'new')}
    paired = changes['paired_real'] - changes['paired_wrong']
    return dict(n=len(rows), available=available, n_with_candidates=count, paired=sum(bool(r['paired']) for r in rows),
                arms=results, matched_gap=dict(delta=float(paired.mean()), ci95=interval(paired)))


tables, manifest = load_catalogues()
idx = [(table, table.mass.to_numpy()) for table in tables]
frozen = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
v90 = find_file(V90_MOUNT, 'best_validation_model.pt')
if digest(v90) != V90_SHA:
    raise ValueError('Frozen v90 checkpoint changed')
module_dir = Path('/tmp/coconut_v90_runtime')
module_dir.mkdir(exist_ok=True)
for name, source in V90_MODULES.items():
    (module_dir / name).write_text(source)
sys.path.insert(0, str(module_dir))
from inference_v90 import ScorerV90
torch.set_num_threads(4)
scorer = ScorerV90(v90.parent, checkpoint=v90.name, device='cpu')
rows, seal = freeze(idx, scorer, frozen)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
table = {panel: bind_e180_truth(mount, compact) for panel, mount in PANEL_MOUNTS.items()}
for row in rows:
    row['truth'], row['scaffold'] = table[row['panel']][row['mid']]
subgroups = dict(all=rows, absent=[row for row in rows if row['truth'] not in row['slate']],
                 paired=[row for row in rows if row['paired']])
subgroups.update({panel: [row for row in rows if row['panel'] == panel] for panel in PANEL_MOUNTS})
report = dict(status='SCORED', competition_submission=False, source=manifest['source'], source_sha256=manifest['archive']['sha256'],
              old_dataset=LEGACY, new_index_sha256=manifest['output_sha256'], candidates_sha256=seal,
              stock_sha256=REBASE_SHA, v90_checkpoint_sha256=V90_SHA,
              results={name: grade(section) for name, section in subgroups.items()}, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'coconut_delta_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[coconut-delta] scored', report['results']['all']['available'], flush=True)
'''


def build(out):
    import sys
    from build_e217_paired_scan_cpu import HERE, RUNNER as PAIR

    sys.path.insert(0, str(HERE.parent / 'scorer_v92_graph'))
    from pack_terminal_eval_kaggle_v92 import RUNNER as TERMINAL, V90_SHA

    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth'))))
    shared = '\n'.join((pick_functions(ATTRITION, ('read_pin',)), pick_functions(TERMINAL, ('energy', 'pair_queries', 'matched'))))
    preamble = ODDS.split('exec(HELPERS, globals())', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    mounts = {panel: ref.split('/')[1] for panel, ref in PANEL_SOURCES.items()}
    modules = {f'{name}_v90.py': (HERE.parent / 'scorer_v90' / f'{name}_v90.py').read_text()
               for name in ('features', 'model', 'inference')}
    conf = dict(PANEL_MOUNTS=mounts, REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA,
                ASSET_MOUNT=ASSETS_SLUG, LEGACY=LEGACY, LEGACY_MOUNT=LEGACY.split('/')[1], RELEASE_URL=URL,
                V90_MOUNT=SCORER_SOURCE.split('/')[1], V90_SHA=V90_SHA, V90_MODULES=modules)
    source = '\n'.join(f'{key} = {value!r}' for key, value in conf.items()) + '\n' + preamble + helpers + '\n' + shared
    source += '\n' + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2', LEGACY],
                kernel_sources=[ASSETS, REBASE, SCORER_SOURCE, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
