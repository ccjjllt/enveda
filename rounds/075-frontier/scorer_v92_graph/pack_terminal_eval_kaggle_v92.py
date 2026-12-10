"""Evaluate each GraphSpec checkpoint against the strongest frozen 391 candidate lists."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

from pack_stock_eval_kaggle_v92 import HERE, ODDS_RUNNER, RUNNER as STOCK, SCORER_SOURCE, V90_SHA
from build_deep_attrition_cpu import REBASE_SHA
from build_deep_background_cpu import panel_bundle
from build_e217_paired_scan_cpu import pick_functions
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE


STAGE = 'vtchk_v90s2_e1'

RUNNER = r'''
import base64
from collections import Counter
import importlib.util
import zlib

torch.set_num_threads(4)
ARMS = ('stock', 'v90', 'graph', 'mixed', 'both', 'paired_real', 'paired_wrong')
candidate_identity = lru_cache(maxsize=16000)(candidate_identity)


def energy(row):
    values = np.asarray(row.get('collision_energy_ev'), dtype=float).ravel()
    values = values[np.isfinite(values) & (values > 0)]
    return float(values.mean()) if len(values) else None


def pair_queries(frame):
    queries, index = defaultdict(list), defaultdict(list)
    for row in frame.to_dict('records'):
        mid = str(row['molecule_id'])
        adduct = str(row.get('adduct', '')).strip()
        mode = str(row.get('instrument_type', '')).strip().casefold()
        precursor = float(row['precursor_mz'])
        if not math.isfinite(precursor) or precursor <= 0 or not adduct:
            continue
        item = (adduct, mode, precursor, energy(row), row)
        queries[mid].append(item)
        if mode not in ('', 'none', 'nan', 'unknown'):
            index[(adduct, mode)].append((mid, len(queries[mid]), item))
    return queries, index


def matched(mid, scans, index):
    real, wrong = [], []
    for adduct, mode, parent, ce, row in scans:
        found = []
        for donor_id, offset, (_, _, mass, other_ce, donor) in index[(adduct, mode)]:
            mass_gap = abs(mass - parent)
            if donor_id == mid or not .05 <= mass_gap <= 12. or (ce is None) != (other_ce is None):
                continue
            energy_gap = abs(other_ce - ce) if ce is not None else 0.
            if energy_gap <= 10.:
                found.append((mass_gap, energy_gap, donor_id, offset, donor))
        for _, _, _, _, donor in sorted(found, key=lambda r: r[:4]):
            mz = np.asarray(donor['ms2_mzs'], dtype=float)
            intensity = np.asarray(donor['ms2_normalized_intensities'], dtype=float)
            if mz.ndim != 1 or mz.shape != intensity.shape:
                continue
            keep = np.isfinite(mz) & np.isfinite(intensity) & (mz >= 20.) & (mz < parent - .5) & (intensity > 0)
            if keep.sum() >= 4:
                real.append(row)
                wrong.append(dict(row, ms2_mzs=mz[keep], ms2_normalized_intensities=intensity[keep]))
                break
    return real, wrong


def scaled(values, eligible):
    if not np.isfinite(values[eligible]).all():
        return None
    finite = values[np.isfinite(values)]
    lo, hi = np.quantile(finite, [.1, .9])
    return (values[eligible] - values[0]) / max(1e-6, hi - lo)


def promote(slate, eligible, values, floor=.04):
    if values is None or len(values) < 2:
        return slate
    best = int(values.argmax())
    if not best or values[best] <= floor:
        return slate
    order = slate.copy()
    index = eligible[best]
    order[0], order[index] = order[index], order[0]
    return order


def mix(a, b):
    return (a + b) * .5 if a is not None and b is not None else None


def freeze(archive, v90, graph):
    results = []
    for panel, mount in PANEL_MOUNTS.items():
        root = find_file(mount, 'koushik_stock.csv').parent
        stocks = read_csv_rankings(root / 'koushik_stock.csv')
        before = read_csv_rankings(root / 'submission_before_vt.csv')
        virtual = json.loads((root / 'vt_lists.json').read_bytes()) if (root / 'vt_lists.json').is_file() else {}
        query = root / 'effective_query_spectra.parquet'
        frame = pd.read_parquet(query) if query.is_file() else _read_ice_queries(root / 'ice_work/ice_in.json')
        queries, index = pair_queries(frame)
        for mid, entry in archive[panel].items():
            slate = entry['slate']
            library = entry['meta']['library_max']
            guarded = entry['meta']['apex_hit'] or library is None or library >= .825
            lookup = resolve(slate, (stocks[mid], before[mid], (virtual.get(mid) or {}).get('smiles', ())))
            formula = lookup[0][1] if lookup else ''
            eligible = [i for i, (_, same) in enumerate(lookup[:5]) if same and same == formula]
            scans = queries.get(mid, [])[:6]
            views = dict.fromkeys(ARMS, slate)
            margins = {}
            paired = 0
            if len(eligible) >= 2 and scans and not guarded:
                resolved = [i for i, (smi, _) in enumerate(lookup) if smi]
                texts = [lookup[i][0] for i in resolved]
                index_of = {pointer: i for i, pointer in enumerate(resolved)}
                subset = [index_of[i] for i in eligible]
                real = [row for _, _, _, _, row in scans]
                base = scaled(v90.score_candidates(real, texts), subset)
                alt = scaled(graph.score_candidates(real, texts), subset)
                margins.update(v90=base.tolist() if base is not None else None,
                               graph=alt.tolist() if alt is not None else None)
                views['v90'] = promote(slate, eligible, base)
                views['graph'] = promote(slate, eligible, alt)
                votes = mix(base, alt)
                views['mixed'] = promote(slate, eligible, votes)
                if votes is not None:
                    views['both'] = promote(slate, eligible, np.where((base > 0) & (alt > 0), votes, 0.))
                paired_real, paired_wrong = matched(mid, scans, index)
                paired = len(paired_wrong)
                if paired:
                    same = scaled(v90.score_candidates(paired_real, texts), subset)
                    true = scaled(graph.score_candidates(paired_real, texts), subset)
                    wrong = scaled(graph.score_candidates(paired_wrong, texts), subset)
                    if same is not None and true is not None and wrong is not None:
                        margins.update(paired_v90=same.tolist(), paired_graph=true.tolist(), paired_wrong=wrong.tolist())
                        views['paired_real'] = promote(slate, eligible, mix(same, true))
                        views['paired_wrong'] = promote(slate, eligible, mix(same, wrong))
                    else:
                        paired = 0
            results.append(dict(panel=panel, mid=mid, slates=views, eligible=eligible, guarded=bool(guarded), paired=paired,
                                margins=margins))
        print('[graph-terminal] sealed panel', panel, len(archive[panel]), flush=True)
    return results


def score(rows):
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
    truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
    for row in rows:
        key, row['scaffold'] = truths[row['panel']][row['mid']]
        row['ranks'] = {arm: slate.index(key) + 1 if key in slate else 0 for arm, slate in row['slates'].items()}
        position = row['ranks']['stock']
        row['head_same_formula'] = position >= 2 and position - 1 in row['eligible']
    groups = dict(all=rows, enveda=[r for r in rows if r['panel'].startswith('e180')],
                  external=[r for r in rows if not r['panel'].startswith('e180')],
                  paired=[r for r in rows if r['paired']])
    groups.update({panel: [r for r in rows if r['panel'] == panel] for panel in PANEL_MOUNTS})
    return {name: describe(group) for name, group in groups.items()}


def describe(group):
    report = summarize(group)
    if not group:
        return report
    clusters = np.unique([r['scaffold'] for r in group], return_inverse=True)[1]
    sizes = np.bincount(clusters)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denominator = sizes[draws].sum(axis=1)
    values = {arm: np.asarray([rr(r['ranks'][arm]) for r in group]) for arm in ARMS}
    report['paired_rows'] = sum(bool(r['paired']) for r in group)
    for arm, score in values.items():
        sums = np.bincount(clusters, weights=score - values['stock'])
        report['arms'][arm]['ci95_vs_stock'] = np.quantile(sums[draws].sum(axis=1) / denominator, [.025, .975]).tolist()
    delta = values['paired_real'] - values['paired_wrong']
    sums = np.bincount(clusters, weights=delta)
    report['paired_real_vs_wrong'] = dict(delta=float(delta.mean()),
                                         ci95=np.quantile(sums[draws].sum(axis=1) / denominator, [.025, .975]).tolist())
    return report


archive = zlib.decompress(base64.b64decode(TERMINAL))
if hashlib.sha256(archive).hexdigest() != TERMINAL_SHA:
    raise ValueError('The Wave-20 terminal anchor changed')
v90, graph, checkpoint = load_models()
rows = freeze(json.loads(archive), v90, graph)
if len(rows) != 391:
    raise ValueError(f'Unexpected held-out panel size: {len(rows)}')
blind = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'graph_terminal_blind.json').write_bytes(blind)
report = dict(status='SCORED', competition_submission=False, trainer=TRAINER, checkpoint_sha256=checkpoint,
              stock_sha256=REBASE_SHA, terminal_subset_sha256=TERMINAL_SHA,
              frozen_sha256=hashlib.sha256(blind).hexdigest(),
              results=score(rows), elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'graph_terminal_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[graph-terminal] scored', len(rows), flush=True)
'''


def build(out, trainer, slug, terminal):
    graph_eval = (HERE / 'eval_5panel_v92.py').read_text()
    helpers, mounts, sources = panel_bundle()
    raw = terminal.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REBASE_SHA:
        raise ValueError('Need the pinned Wave-20 terminal candidate artifact')
    snapshot = {panel: {mid: dict(slate=entry['slates'][STAGE], meta=entry['meta'])
                        for mid, entry in cases.items()}
                for panel, cases in json.loads(raw).items()}
    packed = json.dumps(snapshot, separators=(',', ':'), allow_nan=False).encode()
    owner = trainer.split('/')[0]
    baselines = ('features_v90.py', 'model_v90.py', 'inference_v90.py')
    modules = {name: (HERE.parent / 'scorer_v90' / name).read_text() for name in baselines}
    preamble = ODDS_RUNNER.split('exec(HELPERS, globals())', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    settings = dict(PANEL_MOUNTS=mounts, HELPERS=helpers, TRAINER=trainer, TRAINER_MOUNT=trainer.split('/')[1],
                    V90_MOUNT=SCORER_SOURCE.split('/')[1], V90_SHA=V90_SHA, V90_MODULES=modules,
                    REBASE_SHA=REBASE_SHA, TERMINAL_SHA=hashlib.sha256(packed).hexdigest(),
                    TERMINAL=base64.b64encode(zlib.compress(packed)).decode())
    shared = '\n'.join((pick_functions(graph_eval, ('_load_v90_scorer',)),
                        pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings', 'resolve')),
                        pick_functions(STOCK, ('load_models', 'summarize'))))
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble
    entry += '\nexec(HELPERS, globals())\n' + shared + '\n' + RUNNER
    compile(entry, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[*sources[1:], SCORER_SOURCE, trainer])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trainer', required=True)
    parser.add_argument('--slug', required=True)
    parser.add_argument('--terminal', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    build(args.out, args.trainer, args.slug, args.terminal)
