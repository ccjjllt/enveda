"""Exercise the shipped Wave-60 writeback with archived measured spectra."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from build_0531_forward_utility_notebook import SLATE_PREDICTION_SHA
from build_deep_attrition_cpu import REBASE, REBASE_SHA
from build_e217_paired_scan_cpu import PANEL_SOURCES, pick_functions
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave73-0531-forward-writeback'
NOTEBOOK_SHA = 'b281acfc83fcbf16ceba19a7d04656b9b64551d1dcc2cb09b612dc2459065c79'

SETUP = r'''
import csv
from collections import Counter


sealed_archive = find_file(REBASE.split('/')[1], 'deep_rebase_baseline_slates.json').read_bytes()
if hashlib.sha256(sealed_archive).hexdigest() != REBASE_SHA:
    raise ValueError('The archived historical slate differs')
archive = json.loads(sealed_archive)
ROOT = OUT / 'writeback_replay'
ROOT.mkdir(exist_ok=False)
IS_RERUN = True
NB_T0 = time.time()
state = {'_audit': {'status': 'applied'}, '_ice_out': {}, '_gl_out': {}}
library, rows, spectra, skipped, apex = {}, {}, [], [], []
for panel, source in PANELS.items():
    mount = source.split('/')[1]
    root = find_file(mount, 'koushik_stock.csv').parent
    stock = read_csv_rankings(root / 'koushik_stock.csv')
    before = read_csv_rankings(root / 'submission_before_vt.csv')
    virtual_path = root / 'vt_lists.json'
    virtual = json.loads(virtual_path.read_bytes()) if virtual_path.is_file() else {}
    frame = pd.read_parquet(root / 'effective_query_spectra.parquet')
    for mid in REPLAY_CASES[panel]:
        case = archive[panel][mid]
        meta = case['meta']
        old = case['slates']['vtchk_v90s2_e1']
        pool = (stock[mid], before[mid], (virtual.get(mid) or {}).get('smiles', ()))
        literal = [text for text, _ in resolve(old, pool)]
        if len(literal) < 5 or not all(literal[:5]):
            skipped.append(mid)
            continue
        rows[mid] = [text for text in literal if text is not None]
        if meta['library_max'] is not None:
            library[mid] = meta['library_max']
        if meta['apex_hit']:
            apex.append(mid)
    for key, file in (('_ice_out', 'ice_work/ice_out.json'), ('_gl_out', 'gl_work/gl_out.json')):
        path = root / file
        raw = json.loads(path.read_bytes()) if path.is_file() else {}
        state[key].update({mid: raw[mid] for mid in REPLAY_CASES[panel] if mid in rows and mid in raw})
    spectra.append(frame[frame.molecule_id.astype(str).isin(set(REPLAY_CASES[panel]) & rows.keys())])

spectra = pd.concat(spectra, ignore_index=True)
if not rows or set(spectra.molecule_id.astype(str)) != rows.keys():
    raise ValueError('The writeback input has mismatched spectra and candidate rows')
spectra.to_parquet(ROOT / 'effective_query_spectra.parquet', index=False)
target = ROOT / 'submission.csv'
with target.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=['molecule_id', 'smiles'])
    writer.writeheader()
    writer.writerows(dict(molecule_id=mid, smiles=';'.join(order)) for mid, order in rows.items())
original = target.read_bytes()
(ROOT / 'apex_extlib_audit.json').write_text(json.dumps({'rrf_protected_mids': apex}))
(ROOT / 'c2a_real_audit.json').write_text(json.dumps(dict(written=0, fired=[], rerun=True)))
_C2_E160_STATE = state


def _c2_libmax(_root, _namespace):
    return library
'''

VERIFY = r'''
audit_path = ROOT / 'forward_utility_submission_audit.json'
raw = audit_path.read_bytes()
audit = json.loads(raw)
updated = read_csv_rankings(target)
if audit['status'] != 'verified' or audit['policy'] != 'listwise_positive':
    raise ValueError(f'The production writeback fell back: {audit}')
if list(updated) != list(rows) or audit['applied'] != len(audit['changes']):
    raise ValueError('The production writeback changed the roster or the recorded swap count')
changes = dict(audit['changes'])
if len(changes) != audit['applied'] or len(changes) > audit['budget']:
    raise ValueError('The writeback contains duplicate or over-budget swaps')
for mid, initial in rows.items():
    wanted = initial.copy()
    if mid in changes:
        slot = changes[mid]
        wanted[0], wanted[slot] = wanted[slot], wanted[0]
    if updated[mid] != wanted:
        raise ValueError(f'An unrequested candidate slot changed for {mid}')
if (audit['base_sha256'] != hashlib.sha256(original).hexdigest()
        or audit['final_sha256'] != hashlib.sha256(target.read_bytes()).hexdigest()):
    raise ValueError('The production writeback hashes do not match the actual files')
if bool(changes) != (original != target.read_bytes()):
    raise ValueError('Written bytes and recorded swaps disagree')
report = dict(status='WRITTEN' if changes else 'VERIFIED_NO_POSITIVE_MOVE', competition_submission=False,
              historical_cases=len(rows), unresolved=len(skipped), notebook_sha256=NOTEBOOK_SHA,
              audit_sha256=hashlib.sha256(raw).hexdigest(),
              inherited_votes={key: len(state[key]) for key in ('_ice_out','_gl_out')}, audit=audit)
(OUT / 'forward_writeback_replay_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[forward-writeback-replay]', json.dumps(report), flush=True)
'''


def build(package, moves, out):
    note = (package / 'run.ipynb').read_bytes()
    sealed = moves.read_bytes()
    if sha256(note).hexdigest() != NOTEBOOK_SHA or sha256(sealed).hexdigest() != SLATE_PREDICTION_SHA:
        raise ValueError('Expected the exact Wave-60 notebook and Wave-59 blind plan')
    cell, = (c for c in json.loads(note)['cells'] if c.get('id') == 'forward-utility')
    entry = ''.join(cell['source'])
    payload = ast.literal_eval(ast.parse(entry).body[0].value)
    worker = zlib.decompress(base64.b64decode(payload)).decode()
    preamble = worker.split('def find_file(', 1)[0]
    helpers = '\n'.join((pick_functions(worker, ('find_file', 'candidate_identity')),
                         pick_functions(EXCLUSIVE, ('read_csv_rankings', 'resolve'))))
    plan = json.loads(sealed)['standalone']
    roster = {panel: sorted(plan[panel]['slate_positive']) for panel in PANEL_SOURCES}
    if sum(map(len, roster.values())) != 14:
        raise ValueError('The diagnostic roster must include all fourteen sealed proposals')
    settings = dict(NOTEBOOK_SHA=NOTEBOOK_SHA, REBASE=REBASE, REBASE_SHA=REBASE_SHA,
                    PANELS=PANEL_SOURCES, REPLAY_CASES=roster)
    settings = '\n'.join(f'{key} = {value!r}' for key, value in settings.items())
    source = '\n'.join((settings, preamble, helpers, SETUP, entry, VERIFY))
    compile(source, SLUG, 'exec')
    origins = json.loads((package / 'kernel-metadata.json').read_bytes())['kernel_sources']
    runtime = [ref for ref in origins if 'wave59-forward-listwise-utility/' in ref or 'wave17-iceberg-msg-all-cpu-bridge/' in ref]
    if len(runtime) != 2 or any(not ref.endswith('/2') for ref in runtime):
        raise ValueError('The deployed score model or author runtime differs')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1'], competition_sources=[],
                    kernel_sources=[*runtime, REBASE, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('package', 'moves', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    build(**vars(parser.parse_args()))
