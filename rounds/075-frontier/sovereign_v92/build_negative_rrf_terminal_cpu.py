"""Replay the exact negative-ion head swap on source-held MassBank rankings."""

import argparse
import json
from pathlib import Path

from build_0531_negative_rrf_notebook import V90_SHA
from build_0531_negative_rrf_replay import CHECKPOINT, RUNNER as REPLAY, runtime_source
from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, pick_functions
from build_native_forward_utility_cpu import RUNNER as UTILITY
from build_negative_ion_odds_cpu import POOL, WIDE_PRIOR
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave64-negative-rrf-terminal'
MB_ARCHIVE = EXTERNAL_PANELS['mb110']
MB_QUERIES = EXTERNAL_LABELS[1]
PINS = {
    'submission.csv': '8a8d6745015052d7b9b48273326471716b799e2304cf644cb635827f72fe7a52',
    'pc_lists.json': 'b703af6bcf2e477ec2aa95bd3902d11b97b8f03c1fa127e9f20eabac02f996bb',
    'pipeline_queries.parquet': '74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5',
    'ice_work/ice_out.json': '40ce2d5cf5dab85469151ce2bb17016741adf8585bf060f75fd3819588dc97af',
    'gl_work/gl_out.json': 'adcdacaa050d0e6e63b025e67097b007af035001037877e5f9051f246182d387',
}

RUNNER = r'''
from collections import Counter
from hashlib import file_digest
import io


def checked(path, expected):
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected source-held archive input: {path.name}')
    return path


def forward_covered(root):
    active = set()
    for name in ('ice_work/ice_out.json', 'gl_work/gl_out.json'):
        output = json.loads(checked(root / name, PINS[name]).read_bytes())
        active.update(str(mid) for mid, scores in output.items()
                      if any(value is not None and math.isfinite(float(value)) for value in (scores or {}).values()))
    return active


def nomination(stock, c34, neural, library):
    status, winner = choose_action(stock, c34, neural, fuse(c34, neural), library)
    if winner is None:
        return status, None
    prefix = list(stock)[:5]
    return (status, prefix.index(winner)) if winner in prefix else ('winner_outside_original_prefix', None)


checked(find_file(SCORER_MOUNT, CKPT), V90_SHA)
archive = find_file(MB_MOUNT, 'koushik_stock.csv').parent
baseline = read_pin(BASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)['mb110']
root_stock = pd.read_csv(io.BytesIO(checked(archive / 'submission.csv', PINS['submission.csv']).read_bytes()),
                         dtype=str, keep_default_na=False).set_index('molecule_id', verify_integrity=True)['smiles']
queries = pd.read_parquet(checked(find_file(QUERY_MOUNT, 'pipeline_queries.parquet'), PINS['pipeline_queries.parquet']))
c34_lists = json.loads(checked(archive / 'pc_lists.json', PINS['pc_lists.json']).read_bytes())
forward = forward_covered(archive)
if len(root_stock) != 110 or set(root_stock.index) != set(baseline) or set(root_stock.index) != set(queries.molecule_id.astype(str)):
    raise ValueError('The source-held MassBank molecule roster changed')

counts, details, pure_negative = Counter(), [], set()
plans = dict(terminal={}, terminal_permuted={}, without_physics_guard={})
compact = full = None
for mid, group in queries.groupby('molecule_id', sort=True):
    mid = str(mid)
    scans = group.to_dict('records')
    observed = {canon_adduct(scan['adduct']) for scan in scans}
    if not observed or not all(adduct.endswith('-') for adduct in observed):
        continue
    pure_negative.add(mid)
    counts['pure_negative'] += 1
    record = baseline[mid]['meta']
    library = record['library_max']
    stock = metric_slates(root_stock[mid].split(';'))
    c34 = metric_slates((c34_lists.get(mid) or {}).get('pc', []))
    if record['apex_hit'] or library is None or library >= .825:
        counts['library_or_apex'] += 1
        continue
    if len(stock) != len(root_stock[mid].split(';')) or next(iter(stock), None) not in c34:
        counts['non_c34_or_ambiguous_head'] += 1
        continue
    usable = [scan for scan in scans if canon_adduct(scan['adduct']) in VERIFIED_NEG_PHYSCHEM_WEIGHTS]
    inferred = [neutral_mass_from_adduct(scan['precursor_mz'], scan['adduct']) for scan in usable]
    masses = [mass for mass in inferred if mass is not None and math.isfinite(mass) and mass > 0]
    if not masses:
        counts['unsupported'] += 1
        continue
    if compact is None:
        compact, full = grab_pool(), open_pubchem()
    shortlists, compact_keys, width = retrieve(usable, float(np.median(masses)), compact, full)
    scorer._mol_cache.clear()
    c34 = {key: literal for key, literal in c34.items() if key not in compact_keys}
    neural = shortlists.get('15', {})
    status, slot = nomination(stock, c34, neural, library)
    protected = mid in forward
    if protected:
        counts['forward_protected'] += 1
    if slot is not None:
        plans['without_physics_guard'][mid] = slot
    if not protected:
        if slot is not None:
            plans['terminal'][mid] = slot
        seed = int(hashlib.sha256(mid.encode()).hexdigest()[:16], 16)
        shuffled = np.random.default_rng(seed).permutation(list(neural)).tolist()
        _, shuffled_slot = nomination(stock, c34, shuffled, library)
        if shuffled_slot is not None:
            plans['terminal_permuted'][mid] = shuffled_slot
    details.append(dict(mid=mid, status=status, forward_protected=protected, window_rows=width))
    print('[negative-terminal] case', mid, status, protected, flush=True)

sealed = json.dumps(plans, sort_keys=True, separators=(',', ':')).encode()
(OUT / 'negative_rrf_terminal_moves.json').write_bytes(sealed)
truth = bind_mb110_truth()
grade_rows = []
for mid, ranks in root_stock.items():
    identities = [record[0] if record else None for record in map(pool_identity, ranks.split(';'))]
    key, scaffold = truth[mid]
    grade_rows.append(dict(mid=mid, scaffold=scaffold, before=identities.index(key) + 1 if key in identities else 0))
comparisons = dict(terminal_vs_permuted=('terminal', 'terminal_permuted'),
                   physics_protection=('terminal', 'without_physics_guard'))
report = dict(status='SCORED', competition_submission=False, inputs=PINS, baseline_sha256=REBASE_SHA,
              prediction_sha256=hashlib.sha256(sealed).hexdigest(), counts=dict(counts), details=details,
              results=grade(grade_rows, plans, comparisons), elapsed_s=round(time.monotonic() - START, 3))
if pure_negative:
    report['pure_negative'] = grade([row for row in grade_rows if row['mid'] in pure_negative], plans, comparisons)
(OUT / 'negative_rrf_terminal_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[negative-terminal] complete', json.dumps(report['results']), flush=True)
'''


def build(out):
    settings = dict(MB_MOUNT=MB_ARCHIVE.split('/')[1], QUERY_MOUNT=MB_QUERIES.split('/')[1],
                    BASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA, V90_SHA=V90_SHA, PINS=PINS)
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items())
    shared = '\n\n'.join((pick_functions(REPLAY, ('metric_slates', 'retrieve', 'fuse', 'choose_action')),
                            pick_functions(ATTRITION, ('read_pin',)), pick_functions(UTILITY, ('grade',)),
                            pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'bind_mb110_truth'))))
    program = '\n'.join((entry, runtime_source(), shared, RUNNER))
    compile(program, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', POOL, WIDE_PRIOR],
                kernel_sources=[MB_ARCHIVE, MB_QUERIES, REBASE, CHECKPOINT])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta['id'], len(program), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
