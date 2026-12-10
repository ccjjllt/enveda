"""Replay the Wave-16 insertion rule on the exact visible 0.531 pipeline artifacts."""

import argparse
import ast
import base64
import json
import zlib
from pathlib import Path

from build_deep_fragment_retrieval_cpu import RUNNER as DEEP_RUNNER
from build_e217_paired_scan_cpu import HERE, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave19-0531-deep-transfer'
CONTROL = 'qingyu1232/enveda-075-wave8-0531-paired-scans/1'
CONTROL_SHA = '02d821754b4abfb69f2820c898d1e36b9f87fea8c13a4c6310beb74295ad050e'
CHECKPOINT = 'qingyu1232/enveda-075-scorer-v90-benchmark/1'

RUNNER = r'''
import base64
import csv
import io
import zlib
from collections import Counter

import torch

torch.set_num_threads(4)
mod_dir = Path('/tmp/enveda_0531_deep_transfer')
mod_dir.mkdir(exist_ok=True)
for name, packed in MODULES.items():
    (mod_dir / name).write_bytes(zlib.decompress(base64.b64decode(packed)))
sys.path.insert(0, str(mod_dir))
from inference_v90 import ScorerV90


def source_pool(slate, data, mid):
    stock, outside = [], []
    seen = set()
    for rank, smiles in enumerate(slate, 1):
        info = pool_identity(smiles)
        if not info or info[0] in seen:
            return [], []
        key, formula, mass = info
        seen.add(key)
        stock.append(dict(id=key, smiles=smiles, stock=rank, prior=rank,
                          formula=formula, mass=mass, sources=1))
    sources = (data['fusion_overflow'].get(mid) or [],
               (data['engine2'].get(mid) or {}).get('smiles') or [],
               data['base_tail'].get(mid) or [],
               (data['pubchem'].get(mid) or {}).get('pc') or [],
               data['prefusion'].get(mid) or [])
    for idx in range(max(map(len, sources))):
        for source in sources:
            if idx >= len(source):
                continue
            smiles = str(source[idx] or '').strip()
            if not smiles or smiles == 'CCO':
                continue
            info = pool_identity(smiles)
            if not info or info[0] in seen:
                continue
            key, formula, mass = info
            seen.add(key)
            outside.append(dict(id=key, smiles=smiles, stock=None, prior=len(stock) + len(outside) + 1,
                                formula=formula, mass=mass, sources=1))
    return stock, outside


def propose(stock, outside, scans, wrong_scans, library, specs, mass, scorer):
    candidates = stock + outside
    logits = scorer.score_candidates(specs, [row['smiles'] for row in candidates])
    if not np.isfinite(logits[:len(stock)]).all():
        return None
    for row, score in zip(candidates, logits):
        row['v90'] = round(float(score), 5)
        row['ppm'] = round(abs(row['mass'] - mass) / mass * 1e6, 2) if mass and mass > 0 else None
    outside = [row for row in outside if np.isfinite(row['v90'])]
    if not outside:
        return None
    prior = outside[:24]
    neural = sorted(outside, key=lambda row: (-row['v90'], row['prior'], row['id']))[:24]
    shortlist = list({row['id']: row for row in (*prior, *neural)}.values())
    candidates = stock + shortlist
    base, features, real, wrong = profile(candidates, len(stock), library, scans, wrong_scans)
    row = dict(stock=stock, candidates=[item['id'] for item in candidates], base=base,
               features=features, real=real, wrong=wrong)
    by_id = {item['id']: item for item in shortlist}
    proposals = {}
    for arm in ('neural', 'selective', 'wrong'):
        model, mode = ('selective', 'wrong') if arm == 'wrong' else (arm, 'real')
        key, utility = move(row, np.asarray(WEIGHTS[model]), model, mode)
        item = by_id[key]
        proposals[arm] = {k: item[k] for k in ('id', 'smiles', 'prior', 'formula', 'ppm', 'v90')}
        proposals[arm]['expected_gain'] = utility
    return dict(scored_outside=len(outside), shortlist=len(shortlist), proposals=proposals)


source_path = find_file(CONTROL_MOUNT, 'e004_candidate_inputs.json')
root = source_path.parent
control_path = root / 'submission.csv'
control_bytes = control_path.read_bytes()
control_pin = hashlib.sha256(control_bytes).hexdigest()
assert control_pin == CONTROL_SHA, control_pin
paired = json.loads((root / '075_paired_scan_status.json').read_bytes())
assert paired['original_sha256'] == paired['submission_sha256'] == control_pin
assert paired['hidden_rerun'] is False and not paired['written']
input_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in ('e004_candidate_inputs.json', 'frozen_candidate_evidence.parquet',
                             'effective_query_spectra.parquet', 'c2a_real_audit.json')}
e004 = json.loads(source_path.read_bytes())
reader = csv.DictReader(io.StringIO(control_bytes.decode('utf-8')))
slates = {row['molecule_id']: row['smiles'].split(';') for row in reader}
assert list(reader.fieldnames) == ['molecule_id', 'smiles'] and len(slates) == 400
assert all(1 <= len(rows) <= 25 and all(rows) for rows in slates.values())

evidence = pd.read_parquet(root / 'frozen_candidate_evidence.parquet',
                           columns=['molecule_id', 'library_max', 'processed'])
evidence['molecule_id'] = evidence['molecule_id'].astype(str)
library = evidence.groupby('molecule_id').library_max.max().to_dict()
active = set(evidence.loc[evidence.processed, 'molecule_id'])
assert len(active) == paired['query_molecules'] == 12 and active <= slates.keys()
c2 = json.loads((root / 'c2a_real_audit.json').read_bytes())
assert c2['written'] == 0 and not c2['rerun']
queries = pd.read_parquet(root / 'effective_query_spectra.parquet')
queries['molecule_id'] = queries['molecule_id'].astype(str)
groups = {mid: qrows_to_v90_specs(group) for mid, group in queries.groupby('molecule_id', sort=False)}
scans, wrong = query_scans(CONTROL_MOUNT)

ckpt = find_file(CHECKPOINT_MOUNT, 'best_validation_model.pt', optional=True)
if ckpt is None:
    ckpt = find_file(CHECKPOINT_MOUNT, 'final_model.pt')
scorer = ScorerV90(ckpt.parent, checkpoint=ckpt.name, device='cpu')
counts = Counter()
requests = []
for mid in sorted(active):
    stock, outside = source_pool(slates[mid], e004, mid)
    if len(stock) < SLOT:
        counts['short_or_invalid_stock'] += 1
        continue
    if not outside or not scans.get(mid) or not wrong.get(mid):
        counts['no_outside_or_paired_spectra'] += 1
        continue
    lm = float(library.get(mid, float('nan')))
    guard = not math.isfinite(lm) or lm >= .825
    specs, mass = groups[mid]
    proposed = propose(stock, outside, scans[mid], wrong[mid], lm if math.isfinite(lm) else 0.,
                       specs, mass, scorer)
    if proposed is None:
        counts['invalid_scores'] += 1
        continue
    counts['scored_protected' if guard else 'scored_unprotected'] += 1
    requests.append(dict(mid=mid, protected=guard, library_max=lm if math.isfinite(lm) else None,
                         outside=len(outside), scans=len(scans[mid]), **proposed))

shadow = {}
for row in requests:
    mid = row['mid']
    if row['protected']:
        continue
    ranked = slates[mid]
    challenger = row['proposals']['selective']['smiles']
    repaired = [*ranked[:SLOT-1], challenger, *ranked[SLOT-1:]][:25]
    assert repaired[:SLOT-1] == ranked[:SLOT-1]
    identities = [pool_identity(smiles)[0] for smiles in repaired]
    assert len(set(identities)) == len(repaired)
    shadow[mid] = ';'.join(repaired)
if shadow:
    with (OUT / 'deep_transfer_shadow.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('molecule_id', 'smiles'))
        for mid, ranked in slates.items():
            writer.writerow((mid, shadow.get(mid, ';'.join(ranked))))
assert control_path.read_bytes() == control_bytes
with ckpt.open('rb') as handle:
    checkpoint_pin = hashlib.file_digest(handle, 'sha256').hexdigest()
report = dict(status='VISIBLE_REPLAY', competition_submission=False, labels_read=False,
              control_sha256=control_pin, input_hashes=input_hashes, checkpoint=ckpt.name,
              checkpoint_sha256=checkpoint_pin,
              active_molecules=len(active), submission_rows=len(slates), insertion_rank=SLOT,
              counts=dict(counts), shadow_insertions=len(shadow), rows=requests,
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'deep_transfer_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[deep-transfer]', json.dumps({k: v for k, v in report.items() if k not in ('rows', 'input_hashes')}), flush=True)
'''


def build(out, owner):
    b2_file = HERE.parent / 'phase6_breakthrough' / 'build_b2_deep_v90.py'
    b2_source = next(ast.literal_eval(node.value) for node in ast.parse(b2_file.read_text()).body
                     if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RUNNER'
                                                             for t in node.targets))
    adduct_offset = next(ast.literal_eval(node.value) for node in ast.parse(b2_source).body
                         if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ADDUCT_OFFSET'
                                                                 for t in node.targets))
    graph_eval = HERE.parent / 'scorer_v92_graph' / 'eval_5panel_v92.py'
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(graph_eval.read_text(), ('_read_ice_queries',)),
                           pick_functions(b2_source, ('mol_info', 'qrows_to_v90_specs'))))
    benchmark = HERE.parents[2] / 'data/references/075-wave13-deep-fragment-cpu-2026-12-09.json'
    frozen = json.loads(benchmark.read_text())['folds']['enveda']
    modules = {}
    for name in ('features_v90.py', 'model_v90.py', 'inference_v90.py'):
        raw = (HERE.parent / 'scorer_v91' / name).read_bytes()
        modules[name] = base64.b64encode(zlib.compress(raw, 9)).decode()
    constants = dict(HELPERS=helpers, FRAGMENT_MODULE=(HERE / 'frag_phys_magma.py').read_text(),
                     MODULES=modules, ADDUCT_OFFSET=adduct_offset, CONTROL_SHA=CONTROL_SHA,
                     CONTROL_MOUNT=CONTROL.split('/')[1], CHECKPOINT_MOUNT=CHECKPOINT.split('/')[1],
                     WEIGHTS={key: frozen[key]['weights'] for key in ('neural', 'selective')})
    preamble = DEEP_RUNNER.split('\n\ndef reservoir(', 1)[0]
    functions = pick_functions(DEEP_RUNNER, ('neutral_fragments', 'match_ions', 'fragment_scores',
                                            'query_scans', 'profile', 'design', 'move'))
    entry = '\n'.join(f'{key} = {value!r}' for key, value in constants.items())
    entry += preamble + '\n\n' + functions + '\n' + RUNNER
    compile(entry, SLUG, 'exec')
    compile(helpers, 'deep_transfer_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1'], kernel_sources=[CONTROL, CHECKPOINT])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--owner', default='qingyu1232')
    args = parser.parse_args()
    build(args.out, args.owner)
