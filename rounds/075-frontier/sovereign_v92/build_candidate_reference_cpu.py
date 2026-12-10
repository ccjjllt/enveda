"""Package the candidate-centered reference trial for offline Kaggle CPU."""

import argparse
import base64
import json
import sys
import zlib
from pathlib import Path

from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, PANEL_SOURCES, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
sys.path.insert(0, str(FRONTIER / 'scorer_v92_graph'))
from pack_train_kaggle_v92 import CORPUS_TAR_SHA256

CORPUS_SOURCE = 'jiyujia/enveda-075-v92-prepared-corpus/1'
SLUG = 'enveda-075-wave10-candidate-reference-cpu'


RUNNER = '''
import base64
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
T0 = time.monotonic()
WORK = Path('/tmp/enveda_candidate_reference')
WORK.mkdir(exist_ok=True)

try:
    from rdkit import rdBase
    version = rdBase.rdkitVersion
except ImportError:
    version = None
if version != '2026.03.3':
    if os.environ.get('ENVEDA_REFERENCE_RDKIT_RESTARTED'):
        raise RuntimeError(f'Expected RDKit 2026.03.3, got {version}')
    wheel = next(INPUT.rglob(f'rdkit-2026.3.3-cp{sys.version_info.major}{sys.version_info.minor}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
    os.environ['ENVEDA_REFERENCE_RDKIT_RESTARTED'] = '1'
    os.execv(sys.executable, [sys.executable, __file__])

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
exec(HELPERS, globals())

for name, encoded in MODULES.items():
    (WORK / name).write_bytes(zlib.decompress(base64.b64decode(encoded)))
sys.path.insert(0, str(WORK))
from candidate_reference_rerank import DonorLibrary, acquisition_rows, promotions, score_candidates

def extract_corpus():
    path = find_file(CORPUS_MOUNT, 'work_v92g.tar.gz')
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != CORPUS_SHA:
        raise ValueError(f'GraphSpec donor corpus SHA changed: {digest}')
    wanted = {'data_audit.json', 'molecules.parquet', 'spectra.parquet', 'peaks_raw.bin',
              'meta_v90.bin', 'mol_fp_packed.npy'}
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = Path(member.name).name
            if name in wanted and member.isfile():
                with archive.extractfile(member) as source, (WORK / name).open('wb') as target:
                    shutil.copyfileobj(source, target, length=4 << 20)
                wanted.remove(name)
            if not wanted:
                break
    if wanted:
        raise ValueError(f'Donor corpus does not contain {wanted}')
    audit = json.loads((WORK / 'data_audit.json').read_text())
    if not audit['zero_leak_exclude'] or not audit['scaffold_disjoint_verified']:
        raise ValueError('Expected the structure- and scaffold-held donor corpus')
    return audit


def collect(panel, mount, library):
    pq = find_file(mount, 'effective_query_spectra.parquet', optional=True)
    frame = pd.read_parquet(pq) if pq else _read_ice_queries(find_file(mount, 'ice_in.json'))
    frame.molecule_id = frame.molecule_id.astype(str)
    queries = {mid: acquisition_rows(group.to_dict('records')) for mid, group in frame.groupby('molecule_id', sort=False)}
    buckets = defaultdict(list)
    for mid, scans in queries.items():
        if scans:
            buckets[scans[0][3]].append(mid)
    stock = pd.read_csv(find_file(mount, 'koushik_stock.csv'), dtype=str, keep_default_na=False)
    col = 'predictions' if 'predictions' in stock else 'smiles'
    captured = []
    for mid, blob in zip(stock.molecule_id, stock[col]):
        ranked = blob.split(';')[:25]
        row = dict(panel=panel, mid=mid, ranked=ranked, compared=[], real={}, wrong={})
        captured.append(row)
        scans = queries.get(mid) or []
        if len(ranked) < 2 or not scans:
            continue
        incumbent = Chem.MolFromSmiles(ranked[0]) if 0 < len(ranked[0]) <= 700 else None
        if incumbent is None or not 0 < incumbent.GetNumHeavyAtoms() <= 128:
            continue
        formula = CalcMolFormula(incumbent)
        keys = {official_digest_and_scaf(ranked[0])[0]}
        candidates, ranks = [ranked[0]], [1]
        for j, smiles in enumerate(ranked[1:5], 2):
            mol = Chem.MolFromSmiles(smiles) if 0 < len(smiles) <= 700 else None
            if mol is None or not 0 < mol.GetNumHeavyAtoms() <= 128 or CalcMolFormula(mol) != formula:
                continue
            key = official_digest_and_scaf(smiles)[0]
            if key not in keys:
                keys.add(key)
                candidates.append(smiles)
                ranks.append(j)
        if len(ranks) == 1:
            continue
        row['compared'] = ranks[1:]
        real = score_candidates(library, candidates, scans)
        row.update(real=promotions(ranks, real), real_support=real)
        others = [other for other in buckets[scans[0][3]] if other != mid]
        if others:
            wrong_id = min(others, key=lambda m: (abs(queries[m][0][2] - scans[0][2]), m))
            wrong = score_candidates(library, candidates, queries[wrong_id])
            row.update(wrong=promotions(ranks, wrong), wrong_support=wrong)
    print('[candidate-reference]', panel, len(captured), sum(bool(r['compared']) for r in captured), flush=True)
    return captured


extract_corpus()
library = DonorLibrary(WORK)
print('[candidate-reference] corpus ready', len(library.key), len(library.length), flush=True)
rows = [row for panel, mount in PANEL_MOUNTS.items() for row in collect(panel, mount, library)]
if len(rows) != 391:
    raise ValueError(f'Expected 391 panel queries, got {len(rows)}')
frozen = json.dumps(rows, allow_nan=False).encode()
seal = hashlib.sha256(frozen).hexdigest()
(OUT / 'candidate_reference_frozen.json').write_bytes(frozen)
print('[candidate-reference] sealed before truth', seal, flush=True)

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {panel: bind_e180_truth(PANEL_MOUNTS[panel], compact) for panel in ('e180121', 'e18096')}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
for row in rows:
    truth, row['scaffold'] = truths[row['panel']][row['mid']]
    keys = [official_digest_and_scaf(s)[0] if s and Chem.MolFromSmiles(s) is not None else None for s in row['ranked']]
    row['rank'] = next((rank for rank, key in enumerate(keys, 1) if key == truth), 0)

arms = ('joint_rank2', 'joint_top5', 'structure_top5')
cohorts = {panel: [r for r in rows if r['panel'] == panel] for panel in PANEL_MOUNTS}
cohorts['e217'] = cohorts['e180121'] + cohorts['e18096']
cohorts['external174'] = cohorts['pluskal64'] + cohorts['mb110']
results = {}
for name, selected in cohorts.items():
    results[name] = {mode: {arm: summarize(selected, arm, mode) for arm in arms} for mode in ('real', 'wrong')}
    results[name]['eligible_rank2_truth'] = sum(2 in r['compared'] and r['rank'] == 2 for r in selected)
    results[name]['eligible_top5_truth'] = sum(r['rank'] in r['compared'] for r in selected)
    results[name]['candidates_two_matched_donors'] = sum(s['matched'] >= 2 for r in selected for s in r.get('real_support', []))
report = dict(status='SCORED', n=len(rows), corpus_sha256=CORPUS_SHA, score_seal=seal,
              competition_submission=False, elapsed_s=time.monotonic() - T0, results=results)
(OUT / 'candidate_reference_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[candidate-reference] DONE', json.dumps({p: {a: results[p]['real'][a]['delta'] for a in arms}
                                                 for p in ('e217', 'external174')}), flush=True)
'''


def build(out, owner='zhuating'):
    base_functions = pick_functions(PAIR_RUNNER, ('find_file', 'summarize'))
    labels = pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                           'bind_pluskal_truth', 'bind_mb110_truth'))
    graph = FRONTIER / 'scorer_v92_graph'
    extra = pick_functions((graph / 'eval_5panel_v92.py').read_text(), ('_read_ice_queries',))
    helpers = '\n\n'.join((base_functions, labels, extra))
    analog = (FRONTIER / 'analog_frontier' / 'analog_core_v2.py').read_text()
    peaks = pick_functions(analog, ('top_peaks',))
    cosine = pick_functions(analog, ('modcos',))
    source = {'reference_cosine.py': 'import numpy as np\nimport numba\nTOPK = 30\n\n' + peaks
              + '\n\n@numba.njit(cache=True)\n' + cosine}
    for p in (graph / 'features_v90.py', HERE / 'candidate_reference_rerank.py'):
        source[p.name] = p.read_text()
    for name, code in source.items():
        compile(code, name, 'exec')
    compile(helpers, 'reference_helpers', 'exec')
    modules = {name: base64.b64encode(zlib.compress(code.encode(), 9)).decode() for name, code in source.items()}
    panels = {**PANEL_SOURCES, **EXTERNAL_PANELS}
    mounts = {panel: ref.split('/')[1] for panel, ref in panels.items()}
    entry = (f'MODULES = {modules!r}\nHELPERS = {helpers!r}\nPANEL_MOUNTS = {mounts!r}\n'
             f'CORPUS_MOUNT = {CORPUS_SOURCE.split("/")[1]!r}\nCORPUS_SHA = {CORPUS_TAR_SHA256!r}\n' + RUNNER)
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[*panels.values(), *EXTERNAL_LABELS, CORPUS_SOURCE])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    build(args.out)
