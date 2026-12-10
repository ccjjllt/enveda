"""Add a guarded late negative-ion head swap to the pinned 0.531 notebook."""

import argparse
import ast
import base64
import hashlib
import json
import lzma
import zlib
from pathlib import Path

from build_0531_deep_transfer import CHECKPOINT
from build_0531_negative_rrf_replay import RUNNER as REPLAY_RUNNER, runtime_source
from build_e217_paired_scan_cpu import pick_functions
from build_negative_ion_odds_cpu import POOL, WIDE_PRIOR
from build_paired_scan_notebook import CONTROL_C2, _source


SLUG = 'enveda-075-wave26-0531-negative-rrf'
APEX_CELL = 18
APEX_SHA = 'e4f99f9bc87c833ae1d6279d9bde347f6f67e9bf43076fc6ecfa1b5afcd656e8'
V90_SHA = '6d2c0a5b598a65aa16bb27c3448b6d07e2b3b93d66bce61ad355fc3a7aed23b1'


WORKER = r'''
import csv
import io
from collections import Counter

context = json.loads(Path(sys.argv[1]).read_bytes())
root = Path(context['work'])
out_path = root / 'submission.csv'
original = out_path.read_bytes()
before = hashlib.sha256(original).hexdigest()
assert before == context['input_sha256']
with find_file(SCORER_MOUNT, CKPT).open('rb') as weights:
    assert hashlib.file_digest(weights, 'sha256').hexdigest() == V90_SHA
reader = csv.DictReader(io.StringIO(original.decode('utf-8')))
rows = list(reader)
assert reader.fieldnames == ['molecule_id', 'smiles']
assert len({row['molecule_id'] for row in rows}) == len(rows)
stock = {row['molecule_id']: row['smiles'].split(';') for row in rows}
assert all(1 <= len(slate) <= 25 and all(slate) for slate in stock.values())

queries = pd.read_parquet(root / 'effective_query_spectra.parquet')
queries['molecule_id'] = queries['molecule_id'].astype(str)
authored = json.loads((root / 'pc_lists.json').read_bytes())
libraries = context['library']
protected = context['protected']
changes, decisions, counts = {}, [], Counter()
compact = full = None
for mid, group in queries.groupby('molecule_id', sort=False):
    if time.time() >= context['deadline']:
        counts['time_limit'] += 1
        break
    if mid not in stock:
        raise ValueError('Query absent from the original competition output')
    scans = group.to_dict('records')
    observed = {canon_adduct(scan['adduct']) for scan in scans}
    if not observed or not all(adduct.endswith('-') for adduct in observed):
        counts['not_pure_negative'] += 1
        continue
    usable = [scan for scan in scans if canon_adduct(scan['adduct']) in VERIFIED_NEG_PHYSCHEM_WEIGHTS]
    masses = [neutral_mass_from_adduct(scan['precursor_mz'], scan['adduct']) for scan in usable]
    measured = [mass for mass in masses if mass is not None and math.isfinite(mass) and mass > 0]
    if not measured:
        counts['unsupported_adduct'] += 1
        continue
    parent = float(np.median(measured))
    slate = stock[mid]
    identities = metric_slates(slate)
    raw_c34 = metric_slates((authored.get(mid) or {}).get('pc', []))
    lm = libraries.get(mid)
    reason = protected.get(mid)
    if reason is None:
        if lm is None or lm >= .825:
            reason = 'library_protected'
        elif len(identities) != len(slate):
            reason = 'candidate_identity_collision'
        elif next(iter(identities), None) not in raw_c34:
            reason = 'head_not_c34'
    if reason is not None and context['rerun']:
        counts[reason] += 1
        continue

    if compact is None:
        compact, full = grab_pool(), open_pubchem()
    shortlists, compact_keys, width = retrieve(usable, parent, compact, full)
    scorer._mol_cache.clear()
    c34 = {key: smiles for key, smiles in raw_c34.items() if key not in compact_keys}
    v90 = shortlists.get('15', {})
    ranked = fuse(c34, v90)
    action, winner = choose_action(identities, c34, v90, ranked, lm if lm is not None else float('nan'))
    if reason is not None:
        action, winner = reason, None
    if winner is not None:
        ordinals = list(identities)
        if winner not in ordinals[:MAX_RANK]:
            action = 'winner_outside_original_prefix'
        else:
            position = ordinals.index(winner)
            changed = list(slate)
            changed[0], changed[position] = slate[position], slate[0]
            assert set(changed) == set(slate) and changed[0] != slate[0]
            changes[mid] = ';'.join(changed)
    counts[action] += 1
    counts['native_negative_scored'] += 1
    decisions.append(dict(mid=mid, action=action, c34_size=len(c34), v90_size=len(v90), window_rows=width,
                          shared=len(c34.keys() & v90.keys())))

if out_path.read_bytes() != original:
    raise RuntimeError('The original output changed while the overlay was scoring')
if changes and context['rerun']:
    dest = out_path.with_name('submission_negative_rrf.tmp')
    with dest.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in rows:
            mid = row['molecule_id']
            writer.writerow(dict(molecule_id=mid, smiles=changes.get(mid, row['smiles'])))
    dest.replace(out_path)
after = hashlib.sha256(out_path.read_bytes()).hexdigest()
report = dict(status='verified', rerun=context['rerun'], rows=len(rows), rank_limit=MAX_RANK,
              before_sha256=before, after_sha256=after, protected_rows=len(protected),
              proposed=len(changes), applied=len(changes) if context['rerun'] else 0,
              counts=dict(counts), scored=decisions, elapsed_s=round(time.monotonic() - START, 3))
(root / 'negative_rrf_submission_audit.json').write_text(json.dumps(report, allow_nan=False, indent=2))
print('[negative-rrf-submit]', json.dumps({key: val for key, val in report.items() if key != 'scored'}), flush=True)
'''


PARENT = r'''
def _enveda_run_negative_rrf():
    import base64
    import hashlib
    import json
    import math
    import subprocess
    import sys
    import tempfile
    import time
    import zlib
    from pathlib import Path

    root = Path(ROOT)
    target = root / 'submission.csv'
    before = target.read_bytes()
    pin = hashlib.sha256(before).hexdigest()
    try:
        audit = json.loads((root / 'apex_extlib_audit.json').read_bytes())
        protected = {str(mid): 'apex_protected' for mid in audit['rrf_protected_mids']}
        c2 = json.loads((root / 'c2a_real_audit.json').read_bytes())
        written = int(c2['written'])
        applied = {str(row['mid']) for row in c2.get('fired', [])} if written else set()
        if len(applied) != written or bool(c2['rerun']) != bool(IS_RERUN):
            raise ValueError('Unexpected C2 provenance')
        protected.update({mid: 'c2_protected' for mid in applied})
        state = _C2_E160_STATE
        if state['_audit']['status'] != 'applied':
            raise ValueError('Missing native fusion state')
        for key in ('_ice_out', '_gl_out'):
            for mid, scores in (state.get(key) or {}).items():
                if any(value is not None and math.isfinite(float(value)) for value in (scores or {}).values()):
                    protected.setdefault(str(mid), 'forward_physics_protected')
        lib = {str(mid): float(value) for mid, value in _c2_libmax(str(root), globals()).items()
               if math.isfinite(float(value))}
        deadline = NB_T0 + 9 * 3600 - 180
        if deadline - time.time() < 100:
            raise TimeoutError('Insufficient Kaggle rerun time for negative-ion retrieval')
        with tempfile.TemporaryDirectory(prefix='enveda_negative_rrf_') as directory:
            worker, context = Path(directory, 'run.py'), Path(directory, 'context.json')
            worker.write_bytes(zlib.decompress(base64.b64decode(_ENVEDA_NEGATIVE_WORKER)))
            context.write_text(json.dumps(dict(work=str(root), rerun=bool(IS_RERUN), input_sha256=pin,
                                               library=lib, protected=protected, deadline=deadline - 60)))
            subprocess.run([sys.executable, str(worker), str(context)], check=True,
                           timeout=max(20., deadline - time.time()))
    except (OSError, ValueError, TypeError, KeyError, NameError, RuntimeError, subprocess.SubprocessError) as error:
        if target.read_bytes() != before:
            raise
        report = dict(status='fallback', reason=type(error).__name__, detail=str(error)[:300],
                      before_sha256=pin, after_sha256=pin, rerun=bool(IS_RERUN))
        (root / 'negative_rrf_submission_audit.json').write_text(json.dumps(report, indent=2))
        print('[negative-rrf-submit]', json.dumps(report), flush=True)


_enveda_run_negative_rrf()
'''


def apex_capture(outer):
    call = next(node for node in ast.walk(ast.parse(outer)) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'b85decode')
    encoded = call.args[0].value
    inner = lzma.decompress(base64.b85decode(encoded)).decode()
    edits = (
        ('  hits_count = 0\n', '  rrf_protected_mids = []\n  hits_count = 0\n'),
        ('        elif smis:\n          match_k14', '        elif smis:\n          rrf_protected_mids.append(mid)\n          match_k14'),
        ('      elapsed_s=elapsed,\n', '      elapsed_s=elapsed,\n      rrf_protected_mids=rrf_protected_mids,\n'),
    )
    for anchor, replacement in edits:
        if inner.count(anchor) != 1:
            raise ValueError('Could not locate a unique Apex provenance anchor')
        inner = inner.replace(anchor, replacement, 1)
    compile(inner, 'apex_with_provenance', 'exec')
    packed = base64.b85encode(lzma.compress(inner.encode())).decode()
    return outer.replace(encoded, packed, 1).replace(
        hashlib.sha256(lzma.decompress(base64.b85decode(encoded))).hexdigest(),
        hashlib.sha256(inner.encode()).hexdigest(), 1)


def build(control, out, max_rank):
    metadata = json.loads((control / 'kernel-metadata.json').read_bytes())
    note = json.loads((control / metadata['code_file']).read_bytes())
    cells = note['cells']
    _source(cells, 41, CONTROL_C2)
    cells[APEX_CELL]['source'] = apex_capture(_source(cells, APEX_CELL, APEX_SHA))
    prefix = f'MAX_RANK = {max_rank}\nV90_SHA = {V90_SHA!r}\n'
    worker = prefix + runtime_source() + '\n'
    worker += pick_functions(REPLAY_RUNNER, ('metric_slates', 'retrieve', 'fuse', 'choose_action')) + '\n' + WORKER
    compile(worker, 'negative_rrf_worker', 'exec')
    archive = base64.b64encode(zlib.compress(worker.encode(), 9)).decode()
    entry = f'_ENVEDA_NEGATIVE_WORKER = {archive!r}\n' + PARENT
    compile(entry, 'negative_rrf_overlay', 'exec')
    cells.insert(42, dict(id='negative-rrf-overlay', cell_type='code', metadata={}, execution_count=None,
                          outputs=[], source=entry))
    notebook = json.dumps(note, ensure_ascii=False, separators=(',', ':')).encode()
    if len(notebook) >= 1_000_000:
        raise ValueError(f'Notebook exceeds the Kaggle source limit: {len(notebook)} bytes')
    metadata.update(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.ipynb', is_private=True, enable_internet=False)
    versions = {ref.rsplit('/', 1)[0]: ref for ref in (POOL, WIDE_PRIOR)}
    metadata['dataset_sources'] = [versions.get(ref, ref) for ref in metadata['dataset_sources']]
    metadata['kernel_sources'] = [*metadata['kernel_sources'], CHECKPOINT]
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.ipynb').write_bytes(notebook)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(notebook), out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--control', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--max-rank', type=int, choices=(2, 5, 25), required=True)
    build(**vars(cli.parse_args()))
