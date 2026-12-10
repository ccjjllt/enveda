"""Replay C34/v90 negative-ion rank fusion on the pinned visible 0.531 workspace."""

import argparse
import ast
import base64
import json
import zlib
from pathlib import Path

from build_0531_deep_transfer import CONTROL, CONTROL_SHA, CHECKPOINT
from build_e217_paired_scan_cpu import HERE, RUNNER as PAIR_RUNNER, pick_functions
from build_negative_ion_odds_cpu import POOL, WIDE_PRIOR, RUNNER as ODDS_RUNNER
from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave25-0531-negative-rrf-replay'


RUNNER = r'''
import csv
import io
from collections import Counter


def metric_slates(values):
    output = {}
    for smiles in values:
        record = pool_identity(smiles)
        if record:
            output.setdefault(record[0], smiles)
    return output


def retrieve(scans, parent, compact, full):
    tolerance = parent * 15e-6
    smis, prior, mass, index = compact
    lo, hi = np.searchsorted(mass, [parent - tolerance, parent + tolerance])
    from_compact = [(str(smis[i]), float(prior[i])) for i in index[lo:hi]]
    from_pubchem, raw_width = candidate_window(full, parent, tolerance)
    choices, compact_keys = {}, set()
    for tier, entries in (('compact', from_compact), ('pubchem', from_pubchem)):
        for smiles, support in entries:
            add_candidate(choices, compact_keys, tier, smiles, support, parent, tolerance)
    keys = list(choices)
    if not keys:
        return {}, compact_keys, raw_width
    values = list(choices.values())
    logits = scorer.score_candidates(scans, [row[0] for row in values])
    order = np.flatnonzero(np.isfinite(logits))
    if not len(order):
        return {}, compact_keys, raw_width
    support = np.asarray([values[i][2] for i in order])
    mass_error = np.asarray([abs(values[i][3] - parent) / tolerance for i in order])
    combined = zscore(logits[order]) + .35 * zscore(support) - .20 * mass_error
    ranked = [int(order[i]) for i in np.argsort(-combined, kind='stable') if keys[order[i]] not in compact_keys]
    shortlist = {}
    for ppm in (10, 15):
        within = [i for i in ranked if abs(values[i][3] - parent) <= parent * ppm * 1e-6][:25]
        shortlist[str(ppm)] = {keys[i]: values[i][0] for i in within}
    return shortlist, compact_keys, raw_width


def fuse(c34, neural):
    score = defaultdict(float)
    for channel in (c34, neural):
        for rank, key in enumerate(channel, 1):
            score[key] += 1 / (10 + rank)
    return sorted(score, key=lambda key: (-score[key], key))[:25]


def choose_action(stock, c34, neural, fused, library):
    head = next(iter(stock), None)
    if not math.isfinite(library) or library >= .825:
        return 'library_protected', None
    if head not in c34:
        return 'head_not_c34', None
    if not fused or fused[0] == head:
        return 'unchanged', None
    candidate = fused[0]
    if candidate in c34 and candidate in neural:
        return 'consensus_head', candidate
    return 'unconfirmed_head', None


source_path = find_file(CONTROL_MOUNT, '075_paired_scan_status.json')
root = source_path.parent
control = (root / 'submission.csv').read_bytes()
pin = hashlib.sha256(control).hexdigest()
assert pin == CONTROL_SHA
source = json.loads(source_path.read_bytes())
assert source['submission_sha256'] == source['original_sha256'] == pin and not source['hidden_rerun']
reader = csv.DictReader(io.StringIO(control.decode()))
slates = {row['molecule_id']: row['smiles'].split(';') for row in reader}
assert len(slates) == 400
c34 = json.loads((root / 'pc_lists.json').read_bytes())
scans = pd.read_parquet(root / 'effective_query_spectra.parquet')
scans['molecule_id'] = scans['molecule_id'].astype(str)
cut = json.loads((root / 'c2a_real_audit.json').read_bytes())
assert cut['written'] == 0 and not cut['rerun']
evidence = pd.read_parquet(root / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max', 'processed'])
evidence['molecule_id'] = evidence['molecule_id'].astype(str)
library = evidence.groupby('molecule_id').library_max.max().to_dict()
active = set(evidence.loc[evidence.processed, 'molecule_id'])
assert len(active) == source['query_molecules'] == 12
apex = json.loads((root / 'apex_extlib_audit.json').read_bytes())
has_apex_actions = bool(apex['promoted'] or apex['tier2_moved'])

compact, full = grab_pool(), open_pubchem()
results, counts = [], Counter()
for mid, group in scans.groupby('molecule_id', sort=False):
    if mid not in active:
        continue
    query = group.to_dict('records')
    observed = {canon_adduct(row['adduct']) for row in query}
    if not all(adduct.endswith('-') for adduct in observed):
        counts['not_pure_negative'] += 1
        continue
    usable = [row for row in query if canon_adduct(row['adduct']) in VERIFIED_NEG_PHYSCHEM_WEIGHTS]
    neutral_masses = [neutral_mass_from_adduct(row['precursor_mz'], row['adduct']) for row in usable]
    measured = [mass for mass in neutral_masses if mass is not None]
    if not measured:
        counts['unsupported_negative'] += 1
        continue
    parent = float(np.median(measured))
    stock = metric_slates(slates[mid])
    authored = metric_slates((c34.get(mid) or {}).get('pc', []))
    shortlists, compact_keys, width = retrieve(usable, parent, compact, full)
    c34_outside = {key: smiles for key, smiles in authored.items() if key not in compact_keys}
    rows = {}
    lm = float(library.get(mid, float('nan')))
    for band, neural in shortlists.items():
        fused = fuse(c34_outside, neural)
        status, proposed = choose_action(stock, c34_outside, neural, fused, lm)
        if proposed and has_apex_actions:
            status, proposed = 'apex_seen_in_parent_run', None
        rows[band] = dict(v90_size=len(neural), intersection=len(c34_outside.keys() & neural.keys()),
                          winner=fused[0] if fused else None, decision=status, head=proposed)
    counts['native_negative_scored'] += 1
    results.append(dict(mid=mid, adducts=sorted(observed), library_max=lm if math.isfinite(lm) else None,
                        head_is_c34=next(iter(stock), None) in c34_outside, c34_outside=len(c34_outside),
                        wide_raw_window=width, windows=rows))
assert (root / 'submission.csv').read_bytes() == control
report = dict(status='VISIBLE_REPLAY', competition_submission=False, labels_read=False, control_sha256=pin,
              counts=dict(counts), active_molecules=len(active), original_rows=len(slates), rows=results,
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'negative_rrf_replay_report.json').write_text(json.dumps(report, allow_nan=False, indent=2))
print('[negative-rrf-replay]', json.dumps(report), flush=True)
'''


def runtime_source():
    b2 = HERE.parent / 'phase6_breakthrough' / 'build_b2_deep_v90.py'
    src = next(ast.literal_eval(node.value) for node in ast.parse(b2.read_text()).body
               if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RUNNER' for t in node.targets))
    parts = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)), pick_functions(src, ('mol_info',))))
    scoring = pick_functions(ODDS_RUNNER, ('zscore', 'grab_pool', 'open_pubchem', 'candidate_window', 'add_candidate'))
    core = ODDS_RUNNER.split('\n\ndef zscore(', 1)[0]
    sources = [HERE.parent / 'scorer_v90' / f'{stem}_v90.py' for stem in ('features', 'model', 'inference')]
    sources.append(HERE.parent / 'multi_adduct' / 'production_multi_adduct_interface.py')
    modules = {path.name: base64.b64encode(zlib.compress(path.read_bytes(), 9)).decode() for path in sources}
    settings = dict(HELPERS=parts, MODULES=modules, CONTROL_MOUNT=CONTROL.split('/')[1], CONTROL_SHA=CONTROL_SHA,
                    SCORER_MOUNT=CHECKPOINT.split('/')[1], CKPT='best_validation_model.pt',
                    POOL_MOUNT=POOL.split('/')[1], PRIOR_MOUNT=WIDE_PRIOR.split('/')[1])
    entry = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n'
    return entry + core + '\n\n' + scoring + '\n'


def build(out):
    entry = runtime_source() + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', POOL, WIDE_PRIOR], kernel_sources=[CONTROL, CHECKPOINT])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    build(cli.parse_args().out)
