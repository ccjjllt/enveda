"""Compare pure-negative rank fusion on the independent MassBank scaffold panel."""

import argparse
import json
from pathlib import Path

from build_0531_negative_rrf_replay import (
    CHECKPOINT, POOL, WIDE_PRIOR, RUNNER as REPLAY, runtime_source,
)
from build_e217_paired_scan_cpu import pick_functions
from build_negative_c34_complement_cpu import RUNNER as C34, native_c34_bundle
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave91-negative-scaffold-fusion'
PANEL = 'zhuating/enveda-075-wave90-negative-scaffold-panel/1'
PANEL_SHA = '2b14dc3bdff768be59e661fd6a4923b0137499537b239211f04a15d2169143f6'
WIDE_REPORT_SHA = '525ed486d0430fd172f8c9c544d8e06db03ee059d7696b60860bf5322f40e0ff'
C34_TOP100_SHA = '2b03841afcd1fd68385e7e9bb7bd0900e151a0e00b508cfa085ef87ef5a45dbc'

RUN = r'''
from hashlib import file_digest, sha256
from tempfile import TemporaryDirectory

PANEL_MOUNT = 'enveda-075-wave90-negative-scaffold-panel'


def pinned_file(path, expected):
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Panel file digest differs: {path.name}')
    return path


def paired_wrong(groups, parents, mid):
    scans = groups[mid]
    neighbors = sorted((abs(parent - parents[mid]), other) for other, parent in parents.items()
                       if other != mid and abs(parent - parents[mid]) <= .04 * parents[mid])
    for _, other in neighbors:
        candidates = defaultdict(list)
        for scan in groups[other]:
            candidates[scan['instrument_type']].append(scan)
        matched = []
        for anchor in scans:
            available = candidates[anchor['instrument_type']]
            if not available:
                break
            donor = available.pop(0)
            matched.append(dict(anchor, ms2_mzs=donor['ms2_mzs'],
                                ms2_normalized_intensities=donor['ms2_normalized_intensities']))
        if len(matched) == len(scans):
            return matched
    return []


def choose_orders(base, neural, compact, wrong):
    c34 = [key for key in base if key not in compact]
    wide = rrf(c34, neural, 25)
    wide = append_unique(wide, base, 25)
    same_pool = append_unique([key for key in wide if key in base], base, 25)
    tail = append_unique(base[:5], append_unique(wide, base, 25), 25)
    head = base.copy()
    fused = fuse(c34, neural)
    _, winner = choose_action(dict.fromkeys(base), c34, neural, fused, 0.)
    if winner in base[:5]:
        k = base.index(winner)
        head[0], head[k] = head[k], head[0]
    result = dict(c34=base, head5=head, same_pool=same_pool, protected_tail=tail, wide=wide)
    if wrong is not None:
        result['wide_wrong'] = append_unique(rrf(c34, wrong, 25), base, 25)
    return result


def reciprocal(order, key):
    return 1. / (order.index(key) + 1) if key in order else 0.


def bootstrap(delta, seed=912026):
    indices = np.random.default_rng(seed).integers(len(delta), size=(4000, len(delta)))
    return dict(delta=float(delta.mean()), ci95=np.quantile(delta[indices].mean(axis=1), [.025,.975]).tolist())


def score(rows, truth):
    base, report = [], {}
    for row in rows:
        base.append(reciprocal(row['arms']['c34'], truth[row['mid']]))
    base = np.asarray(base)
    for name in rows[0]['arms']:
        keys = [truth[row['mid']] for row in rows]
        old_lists = [row['arms']['c34'] for row in rows]
        lists = [row['arms'][name] for row in rows]
        values = np.asarray([reciprocal(order, key) for order, key in zip(lists, keys, strict=True)])
        report[name] = dict(**bootstrap(values-base), mrr25=float(values.mean()),
                            head_fixes=sum(old[:1] != [key] and order[:1] == [key]
                                           for old, order, key in zip(old_lists, lists, keys, strict=True)),
                            head_losses=sum(old[:1] == [key] and order[:1] != [key]
                                            for old, order, key in zip(old_lists, lists, keys, strict=True)),
                            top25=sum(key in order for order, key in zip(lists,keys,strict=True)))
    comparisons = [('wide','head5'), ('wide','same_pool'), ('wide','protected_tail')]
    if 'wide_wrong' in report:
        comparisons.append(('wide','wide_wrong'))
    for left,right in comparisons:
        values = np.asarray([reciprocal(row['arms'][left],truth[row['mid']])
                             - reciprocal(row['arms'][right],truth[row['mid']]) for row in rows])
        report[f'{left}_vs_{right}'] = bootstrap(values)
    return dict(n=len(rows), results=report)


panel_path = find_file(PANEL_MOUNT, 'negative_scaffold_panel.json')
panel_raw = panel_path.read_bytes()
panel = json.loads(panel_raw)
pins = panel['output_sha256']
query_path = pinned_file(panel_path.with_name('pipeline_queries.parquet'), pins['pipeline_queries.parquet'])
columns = ('molecule_id','spectrum_id','precursor_mz','adduct','ionization_mode','instrument_type',
           'collision_energy_orig','collision_energy_orig_units','collision_energy_ev','ms2_mzs','ms2_normalized_intensities')
queries = pd.read_parquet(query_path, columns=list(columns))
if set(queries['adduct']) != {'[M-H]-'} or not queries['spectrum_id'].is_unique:
    raise ValueError('Unexpected held-out native deprotonated spectrum roster.')
groups = {str(mid): frame.to_dict('records') for mid, frame in queries.groupby('molecule_id', sort=True)}
if len(groups) != panel['selected_structures']:
    raise ValueError('Panel roster differs from the acquisition receipt.')
parents = {}
for mid, scans in groups.items():
    masses = [neutral_mass_from_adduct(scan['precursor_mz'], scan['adduct']) for scan in scans]
    parents[mid] = float(np.median([m for m in masses if m is not None and math.isfinite(m)]))
if not all(math.isfinite(parent) for parent in parents.values()):
    raise ValueError('Panel contains an unsupported neutral mass.')
provenance = {}
with TemporaryDirectory(prefix='negative-scaffold-c34-') as directory:
    _, authored = c34(INPUT, OUT, Path(directory), query_path, AUTHORED, provenance)
if not set(authored) <= set(groups):
    raise ValueError('C34 generated predictions for molecules outside the frozen panel.')

compact, full = grab_pool(), open_pubchem()
predictions, paired = [], []
for i, (mid, scans) in enumerate(groups.items(), 1):
    anchor = c34_digests((authored.get(mid) or {}).get('pc', [])[:25])
    real, existing, width = retrieve(scans, parents[mid], compact, full)
    donor = paired_wrong(groups, parents, mid)
    if donor:
        control, same_existing, same_width = retrieve(donor, parents[mid], compact, full)
        if same_existing != existing or same_width != width:
            raise ValueError('Wrong-spectrum pool differs from real-spectrum pool.')
        wrong = list(control.get('15', {}))
    else:
        wrong = None
    scorer._mol_cache.clear()
    arms = choose_orders(anchor, list(real.get('15', {})), existing, wrong)
    row = dict(mid=mid, arms=arms, window_rows=width)
    predictions.append(row)
    if wrong is not None:
        paired.append(row)
    if i == 1 or i % 20 == 0:
        print('[negative-scaffold-fusion] scored', i, len(groups), 'paired', len(paired), flush=True)

sealed = json.dumps(predictions, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT/'negative_scaffold_fusion_blind.json').write_bytes(sealed)
sealed_sha = hashlib.sha256(sealed).hexdigest()
print('[negative-scaffold-fusion] sealed', sealed_sha, flush=True)
labels = pd.read_parquet(pinned_file(panel_path.with_name('labels.parquet'), pins['labels.parquet']))
truth = {str(r.molecule_id): official_digest_and_scaf(r.truth_smiles)[0] for r in labels.itertuples(index=False)}
if set(truth) != set(groups):
    raise ValueError('Truth roster differs from frozen predictions.')
all_arms = [dict(row, arms={k: v for k,v in row['arms'].items() if k != 'wide_wrong'}) for row in predictions]
report = dict(status='SCORED', competition_submission=False, scored=len(predictions), c34_assets=provenance,
              panel_sha256=hashlib.sha256(panel_raw).hexdigest(), predictions_sha256=sealed_sha,
              all=score(all_arms, truth), paired=score(paired, truth) if paired else None,
              elapsed_s=round(time.monotonic()-START,3))
data = json.dumps(report, indent=2, allow_nan=False).encode()
(OUT/'negative_scaffold_fusion_report.json').write_bytes(data)
print('[negative-scaffold-fusion] complete', hashlib.sha256(data).hexdigest(), flush=True)
'''


def build(out, control):
    settings, c34_helpers = native_c34_bundle(control)
    header = '\n'.join(f'{k} = {v!r}' for k,v in settings.items() if k != 'HELPERS')
    helper_sources = (pick_functions(REPLAY, ('retrieve','fuse','choose_action')),
                      pick_functions(C34, ('c34_digests','rrf','append_unique')))
    entry = '\n'.join((runtime_source(), header, c34_helpers, *helper_sources, RUN))
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out/'run.py').write_text(entry)
    inputs = list(dict.fromkeys((settings['WHEEL'], settings['ASSET'], settings['POPULARITY'], settings['FOLD'],
                                POOL, WIDE_PRIOR)))
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    competition_sources=[], dataset_sources=inputs, kernel_sources=[PANEL, CHECKPOINT])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.control)
