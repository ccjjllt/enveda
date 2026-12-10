"""Run the formula-residual fingerprint model and frozen-panel evaluation on Kaggle CPU."""

import argparse
import base64
import json
import zlib
from pathlib import Path

from build_candidate_reference_cpu import CORPUS_SOURCE, CORPUS_TAR_SHA256, RUNNER as REFERENCE_RUNNER
from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, PANEL_SOURCES, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

HERE = Path(__file__).resolve().parent
GRAPH = HERE.parent / 'scorer_v92_graph'
SLUG = 'enveda-075-wave11-formula-residual-cpu'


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

os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['NUMBA_NUM_THREADS'] = '4'

import numpy as np
import pandas as pd

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
WORK = Path('/tmp/enveda_formula_residual')
WORK.mkdir(exist_ok=True)
T0 = time.monotonic()

try:
    from rdkit import rdBase
    version = rdBase.rdkitVersion
except ImportError:
    version = None
if version != '2026.03.3':
    if os.environ.get('ENVEDA_RESIDUAL_RDKIT_RESTARTED'):
        raise RuntimeError(f'Expected RDKit 2026.03.3, got {version}')
    wheel = next(INPUT.rglob(f'rdkit-2026.3.3-cp{sys.version_info.major}{sys.version_info.minor}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
    os.environ['ENVEDA_RESIDUAL_RDKIT_RESTARTED'] = '1'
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
import features_v90 as fv
from formula_residual_fingerprint import BITS, evidence, fit_models, load_training, query_features, validation_summary

extract_corpus()
mol, train_x, train_y = load_training(WORK)
print('[formula-residual] encoded', len(mol), 'structure rows', flush=True)
models = fit_models(mol, train_x, train_y)
validation = validation_summary(models, mol, train_x, train_y)
print('[formula-residual] scaffold-held internal validation', json.dumps(validation), flush=True)
del train_x, train_y, mol

names = ('absolute', 'residual')
with (OUT / 'formula_residual_weights.npz').open('wb') as handle:
    np.savez_compressed(handle, formulas=np.asarray(list(models['formula_row'])),
                        **{f'{name}_{label}': models[name][i] for name in names for i, label in enumerate(('mean', 'w'))})

ARMS = ('absolute_top5', 'residual_rank2', 'residual_top5', 'agree_top5')


def act(ranks, scores_a, scores_r):
    margins = {name: max(1e-6, validation[name]['score_margin']) for name in names}
    result = dict.fromkeys(ARMS, 0)
    for i, rank in enumerate(ranks[1:], 1):
        yes_a = scores_a[i] - scores_a[0] > margins['absolute']
        yes_r = scores_r[i] - scores_r[0] > margins['residual']
        if yes_a and not result['absolute_top5']:
            result['absolute_top5'] = rank
        if yes_r and rank == 2:
            result['residual_rank2'] = rank
        if yes_r and not result['residual_top5']:
            result['residual_top5'] = rank
        if yes_a and yes_r and not result['agree_top5']:
            result['agree_top5'] = rank
    return result


def collect(panel, mount):
    spectra = find_file(mount, 'effective_query_spectra.parquet', optional=True)
    df = pd.read_parquet(spectra) if spectra else _read_ice_queries(find_file(mount, 'ice_in.json'))
    df.molecule_id = df.molecule_id.astype(str)
    feature_rows = {}
    buckets = defaultdict(list)
    for mid, frame in df.groupby('molecule_id', sort=False):
        scans = frame.to_dict('records')
        features = query_features(scans)
        if features is None:
            continue
        first = scans[0]
        adduct = fv.parse_adduct(first.get('adduct'))[0]
        parent = float(first['precursor_mz'])
        feature_rows[mid] = features, adduct, parent
        buckets[adduct].append(mid)
    stock = pd.read_csv(find_file(mount, 'koushik_stock.csv'), dtype=str, keep_default_na=False)
    column = 'predictions' if 'predictions' in stock else 'smiles'
    result = []
    for mid, raw in zip(stock.molecule_id, stock[column]):
        ranked = raw.split(';')[:25]
        row = dict(panel=panel, mid=mid, ranked=ranked, real={}, wrong={}, compared=[])
        result.append(row)
        if mid not in feature_rows or len(ranked) < 2:
            continue
        ranks, fingerprints, identities = [], [], set()
        first = Chem.MolFromSmiles(ranked[0]) if 0 < len(ranked[0]) <= 700 else None
        if first is None or not 0 < first.GetNumHeavyAtoms() <= 128:
            continue
        original_formula = CalcMolFormula(first)
        for rank, smiles in enumerate(ranked[:5], 1):
            mol = Chem.MolFromSmiles(smiles) if 0 < len(smiles) <= 700 else None
            if mol is None or not 0 < mol.GetNumHeavyAtoms() <= 128 or CalcMolFormula(mol) != original_formula:
                continue
            s = fv.structure_v90(smiles, need_scaffolds=False)
            if s['key'] in identities:
                continue
            ranks.append(rank)
            fingerprints.append(np.unpackbits(s['fp_packed'], count=BITS))
            identities.add(s['key'])
            if rank == 1:
                canonical_formula = s['formula']
        if len(ranks) < 2:
            continue
        fingerprints = np.asarray(fingerprints, dtype=np.float32)
        row['compared'] = ranks[1:]
        x, adduct, parent = feature_rows[mid]
        row['real'] = act(ranks, *evidence(models, x, canonical_formula, fingerprints))
        pool = [other for other in buckets[adduct] if other != mid]
        if pool:
            donor = min(pool, key=lambda other: (abs(feature_rows[other][2] - parent), other))
            row['wrong'] = act(ranks, *evidence(models, feature_rows[donor][0], canonical_formula, fingerprints))
    print('[formula-residual]', panel, len(result), sum(bool(r['compared']) for r in result), flush=True)
    return result


rows = [r for panel, mount in PANEL_MOUNTS.items() for r in collect(panel, mount)]
if len(rows) != 391:
    raise ValueError(f'Expected 391 panel queries, got {len(rows)}')
sealed = json.dumps(rows, allow_nan=False).encode()
score_sha = hashlib.sha256(sealed).hexdigest()
(OUT / 'formula_residual_frozen.json').write_bytes(sealed)
print('[formula-residual] sealed before truth', score_sha, flush=True)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {panel: bind_e180_truth(PANEL_MOUNTS[panel], compact) for panel in ('e180121', 'e18096')}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
for row in rows:
    truth, row['scaffold'] = truths[row['panel']][row['mid']]
    ids = [official_digest_and_scaf(s)[0] if s and Chem.MolFromSmiles(s) is not None else None for s in row['ranked']]
    row['rank'] = next((i for i, k in enumerate(ids, 1) if k == truth), 0)

cohorts = {p: [r for r in rows if r['panel'] == p] for p in PANEL_MOUNTS}
cohorts['e217'] = cohorts['e180121'] + cohorts['e18096']
cohorts['external174'] = cohorts['pluskal64'] + cohorts['mb110']
results = {panel: {mode: {arm: summarize(q, arm, mode) for arm in ARMS} for mode in ('real', 'wrong')}
           for panel, q in cohorts.items()}
report = dict(status='SCORED', n=len(rows), train_structures=models['train_count'], validation=validation,
              corpus_sha256=CORPUS_SHA, score_seal=score_sha, competition_submission=False,
              elapsed_s=time.monotonic()-T0, results=results)
(OUT / 'formula_residual_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[formula-residual] DONE', json.dumps({p: {a: results[p]['real'][a]['delta'] for a in ARMS}
                                               for p in ('e217', 'external174')}), flush=True)
'''


def build(out, owner='qingyu1232'):
    helpers = '\n\n'.join((
        pick_functions(PAIR_RUNNER, ('find_file', 'summarize')),
        pick_functions(REFERENCE_RUNNER, ('extract_corpus',)),
        pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                       'bind_pluskal_truth', 'bind_mb110_truth')),
        pick_functions((GRAPH / 'eval_5panel_v92.py').read_text(), ('_read_ice_queries',)),
    ))
    paths = (GRAPH / 'features_v90.py', HERE / 'formula_residual_fingerprint.py')
    modules = {p.name: base64.b64encode(zlib.compress(p.read_bytes(), 9)).decode() for p in paths}
    panels = {**PANEL_SOURCES, **EXTERNAL_PANELS}
    mounts = {p: r.split('/')[1] for p, r in panels.items()}
    entry = (f'MODULES = {modules!r}\nHELPERS = {helpers!r}\nPANEL_MOUNTS = {mounts!r}\n'
             f'CORPUS_MOUNT = {CORPUS_SOURCE.split("/")[1]!r}\nCORPUS_SHA = {CORPUS_TAR_SHA256!r}\n' + RUNNER)
    compile(entry, SLUG, 'exec')
    compile(helpers, 'formula_residual_helpers', 'exec')
    for p in paths:
        compile(p.read_bytes(), p.name, 'exec')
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
