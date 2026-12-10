"""Evaluate absolute negative-ion evidence in a freshly retrieved public candidate pool."""

import argparse
import ast
import base64
import json
from pathlib import Path
import zlib

from build_e217_paired_scan_cpu import CKPT, HERE, RUNNER as PAIR_RUNNER, SCORER_SOURCE, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave14-negative-ion-odds-cpu'
WIDE_SLUG = 'enveda-075-wave18-negative-pubchem-tier-cpu'
PANEL = 'jiyujia/enveda-075b-external-massbank-adducts/1'
POOL = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
PRIOR = 'dmitriigluzdov/casmi26-pubchem-popularity-prior'
WIDE_PRIOR = PRIOR + '/13'


RUNNER = '''
import base64
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'
import numpy as np
import pandas as pd
import torch

START = time.monotonic()
INPUT, OUT = Path('/kaggle/input'), Path('/kaggle/working')
try:
    from rdkit import rdBase
    version = rdBase.rdkitVersion
except ImportError:
    version = None
if version != '2026.03.3':
    if os.environ.get('ENVEDA_ION_ODDS_RDKIT_READY'):
        raise RuntimeError(f'Unexpected RDKit version {version}')
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheel = next(INPUT.rglob(f'rdkit-2026.3.3-{tag}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
    os.environ['ENVEDA_ION_ODDS_RDKIT_READY'] = '1'
    os.execv(sys.executable, [sys.executable, __file__])

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(256)
exec(HELPERS, globals())
pool_identity = lru_cache(20000)(mol_info)

module_dir = Path('/tmp/enveda_ion_odds')
module_dir.mkdir(exist_ok=True)
for name, encoded in MODULES.items():
    (module_dir / name).write_bytes(zlib.decompress(base64.b64decode(encoded)))
sys.path.insert(0, str(module_dir))
from inference_v90 import ScorerV90
from production_multi_adduct_interface import (VERIFIED_NEG_PHYSCHEM_WEIGHTS, canon_adduct, extract_physchem_34,
    neutral_mass_from_adduct, score_negative_ionization_compatibility)

torch.set_num_threads(4)
scorer = ScorerV90(find_file(SCORER_MOUNT, CKPT).parent, checkpoint=CKPT, device='cpu')
ARMS = ('stock', 'local_z', 'local_odds', 'local_wrong', 'deep_odds', 'deep_wrong')
LOGIT_WEIGHT = .5
PUBCHEM_CITATION_BUDGET = 384
PUBCHEM_MASS_BUDGET = 128


def zscore(values):
    values = np.asarray(values, dtype=np.float64)
    sd = np.std(values)
    return (values - values.mean()) / sd if sd > 1e-8 else np.zeros(len(values))


def adjust(base, formulas, logits, mode):
    existing = list(range(len(base)))
    groups = defaultdict(list)
    for i, formula in enumerate(formulas):
        groups[formula].append(i)
    for group in groups.values():
        if len(group) < 2:
            continue
        idx = np.asarray(group)
        if mode == 'z':
            updated = zscore(base[idx]) + .35 * zscore(logits[idx])
        else:
            # log P(adduct | structure), capped so outlier logit magnitudes cannot dominate.
            evidence = np.maximum(-4., -np.logaddexp(0., -logits[idx]))
            updated = base[idx] + LOGIT_WEIGHT * evidence
        for slot, chosen in zip(group, idx[np.argsort(-updated, kind='stable')]):
            existing[slot] = int(chosen)
    return existing


def grab_pool():
    pool_path = find_file(POOL_MOUNT, 'pool_meta.parquet')
    prior_path = find_file(PRIOR_MOUNT, 'pool_lsid.npy')
    pool = pd.read_parquet(pool_path, columns=['mass', 'smiles'])
    support = np.load(prior_path, mmap_mode='r').reshape(-1)
    if len(support) != len(pool):
        raise ValueError('The public citation prior does not match the public candidate pool')
    mass = pool.mass.to_numpy(dtype=np.float64)
    keep = np.flatnonzero(np.isfinite(mass) & (mass > 0))
    index = keep[np.argsort(mass[keep], kind='stable')]
    return pool.smiles.to_numpy(), support, mass[index], index


def open_pubchem():
    mass_file = find_file(PRIOR_MOUNT, 'pc_mass.npy')
    offsets = np.load(mass_file.with_name('pc_off.npy'), mmap_mode='r', allow_pickle=False)
    smiles = np.load(mass_file.with_name('pc_smiles.npy'), mmap_mode='r', allow_pickle=False)
    mass = np.load(mass_file, mmap_mode='r', allow_pickle=False)
    citations = np.load(find_file(PRIOR_MOUNT, 'pc_lsid.npy'), mmap_mode='r', allow_pickle=False)
    papers = np.load(find_file(PRIOR_MOUNT, 'pc_lpmid.npy'), mmap_mode='r', allow_pickle=False)
    if len(offsets) != len(mass) + 1 or int(offsets[-1]) != len(smiles) or len(citations) != len(mass) or len(papers) != len(mass):
        raise ValueError('Unexpected alignment of the public PubChem mass and popularity indexes')
    return mass, offsets, smiles, citations, papers


def candidate_window(store, parent, tolerance):
    mass, offsets, smiles, citations, papers = store
    lower, upper = np.searchsorted(mass, [parent - tolerance, parent + tolerance])
    difference = np.abs(mass[lower:upper].astype(float) - parent) / tolerance
    sid = np.nan_to_num(citations[lower:upper].astype(float), posinf=0., neginf=0.)
    pmid = np.nan_to_num(papers[lower:upper].astype(float), posinf=0., neginf=0.)
    written = sid + .5 * pmid
    by_citation = np.lexsort((difference, -written))[:PUBCHEM_CITATION_BUDGET]
    excluded = np.ones(len(written), dtype=bool)
    excluded[by_citation] = False
    remaining = np.flatnonzero(excluded)
    by_mass = remaining[np.lexsort((-written[remaining], difference[remaining]))[:PUBCHEM_MASS_BUDGET]]
    candidates = []
    for index in np.concatenate((by_citation, by_mass)):
        start, stop = offsets[lower + index:lower + index + 2]
        if not 1 <= stop - start <= 2400:
            continue
        literal = bytes(smiles[int(start):int(stop)]).decode('ascii', errors='strict')
        candidates.append((literal, float(written[index])))
    return candidates, int(upper - lower)


def freeze():
    pool_smi, pool_prior, pool_mass, pool_idx = grab_pool()
    public = open_pubchem() if USE_PUBCHEM else None
    query_path = find_file(PANEL_MOUNT, 'pipeline_queries.parquet')
    queries = pd.read_parquet(query_path)
    rows = []
    for mid, query in queries.groupby('molecule_id', sort=True):
        scans = query.to_dict('records')
        observed = {canon_adduct(scan['adduct']) for scan in scans}
        neg = sorted(observed & VERIFIED_NEG_PHYSCHEM_WEIGHTS.keys())
        if not neg:
            continue
        kept = [scan for scan in scans if canon_adduct(scan['adduct']) in neg]
        neutral = [neutral_mass_from_adduct(scan['precursor_mz'], scan['adduct']) for scan in kept]
        masses = [mass for mass in neutral if mass is not None]
        row = dict(mid=str(mid), pure_negative=all(a.endswith('-') for a in observed),
                   observed=neg, pool=[], compact_pool=[], pubchem_mass_window_rows=0, arms={a: [] for a in ARMS})
        rows.append(row)
        if not masses:
            continue
        parent = float(np.median(masses))
        tol = parent * 15e-6
        lo, hi = np.searchsorted(pool_mass, [parent - tol, parent + tol])
        candidates = {}
        compact = [(str(pool_smi[i]), float(pool_prior[i])) for i in pool_idx[lo:hi]]
        broad, row['pubchem_mass_window_rows'] = candidate_window(public, parent, tol) if public is not None else ([], 0)
        compact_keys = set()
        for tier, entries in (('compact', compact), ('pubchem', broad)):
            for smiles, support in entries:
                add_candidate(candidates, compact_keys, tier, smiles, support, parent, tol)
        row['compact_pool'] = sorted(compact_keys)
        row['pool'] = list(candidates)
        if not candidates:
            continue
        values = list(candidates.values())
        # Use the same ranked shortlist and frozen scorer across all ion-evidence arms.
        real_v90 = scorer.score_candidates(kept, [item[0] for item in values])
        valid = np.flatnonzero(np.isfinite(real_v90))
        if not len(valid):
            continue
        support = np.asarray([values[i][2] for i in valid])
        distance = np.asarray([abs(values[i][3] - parent) / tol for i in valid])
        base = zscore(real_v90[valid]) + .35 * zscore(support) - .20 * distance
        order = np.argsort(-base, kind='stable')[:80]
        valid, base = valid[order], base[order]
        slates = [row['pool'][i] for i in valid]
        structures = [values[i][0] for i in valid]
        formulas = [values[i][1] for i in valid]
        wrong = next(([a] for a in ('[M-H]-', '[M+CH2O2-H]-', '[2M-H]-') if a not in neg), [])
        features = [extract_physchem_34(smiles) for smiles in structures]
        real = np.asarray([score_negative_ionization_compatibility(f, neg) for f in features])
        control = np.asarray([score_negative_ionization_compatibility(f, wrong) for f in features]) if wrong else np.zeros(len(features))
        programs = {
            'stock': range(len(base)),
            'local_z': adjust(base[:25], formulas[:25], real[:25], 'z'),
            'local_odds': adjust(base[:25], formulas[:25], real[:25], 'odds'),
            'local_wrong': adjust(base[:25], formulas[:25], control[:25], 'odds'),
            'deep_odds': adjust(base, formulas, real, 'odds'),
            'deep_wrong': adjust(base, formulas, control, 'odds'),
        }
        row['arms'] = {arm: [slates[i] for i in list(idx)[:25]] for arm, idx in programs.items()}
        row['shortlist'] = slates
    data = json.dumps(rows, allow_nan=False, separators=(',', ':')).encode()
    (OUT / 'negative_ion_odds_frozen.json').write_bytes(data)
    seal = hashlib.sha256(data).hexdigest()
    print('[negative-odds] sealed before truth', seal, 'queries', len(rows), flush=True)
    return rows, seal


def add_candidate(candidates, compact_keys, tier, smiles, support, parent, tolerance):
    info = pool_identity(smiles)
    if info is None:
        return
    key, formula, exact_mass = info
    if abs(exact_mass - parent) > tolerance:
        return
    if tier == 'compact':
        compact_keys.add(key)
    support = support if math.isfinite(support) else 0.
    if key not in candidates or support > candidates[key][2]:
        candidates[key] = (smiles, formula, support, exact_mass)


def summarize(rows):
    if not rows:
        return dict(n=0)
    base = np.asarray([row['ranks']['stock'] for row in rows])
    base_rr = 1 / np.where(base > 0, base, np.inf)
    group_ids = np.unique([row['scaffold'] for row in rows], return_inverse=True)[1]
    sizes = np.bincount(group_ids)
    draws = np.random.default_rng(20261209).integers(len(sizes), size=(4000, len(sizes)))
    result = {}
    for arm in ARMS:
        ranks = np.asarray([row['ranks'][arm] for row in rows])
        rr = 1 / np.where(ranks > 0, ranks, np.inf)
        delta = rr - base_rr
        sums = np.bincount(group_ids, weights=delta)
        ci = np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975])
        result[arm] = dict(mrr25=float(rr.mean()), delta=float(delta.mean()), ci95=ci.tolist(),
                           top1=int((ranks == 1).sum()), top5=int(((ranks > 0) & (ranks <= 5)).sum()),
                           top25=int((ranks > 0).sum()), rises=int((delta > 0).sum()), drops=int((delta < 0).sum()))
    return dict(n=len(rows), pool_covered=sum(row['in_pool'] for row in rows),
                compact_pool_covered=sum(row['in_compact_pool'] for row in rows),
                pubchem_window_rows=sum(row['pubchem_mass_window_rows'] for row in rows),
                shortlist_covered=sum(row['in_shortlist'] for row in rows), arms=result)


rows, pin = freeze()
label_path = find_file(PANEL_MOUNT, 'labels.parquet')
labels = pd.read_parquet(label_path).set_index('molecule_id', verify_integrity=True)
for row in rows:
    label = labels.loc[row['mid']]
    key, row['scaffold'] = official_digest_and_scaf(label.truth_smiles)
    row['scaffold_novel'] = label.scaffold_tier == 'generic_absent_in_enveda'
    row['in_pool'] = key in row['pool']
    row['in_compact_pool'] = key in row['compact_pool']
    row['in_shortlist'] = key in row.get('shortlist', ())
    row['ranks'] = {arm: next((i for i, item in enumerate(slate, 1) if item == key), 0)
                    for arm, slate in row['arms'].items()}

views = {'negative': rows, 'pure_negative': [r for r in rows if r['pure_negative']],
         'novel_scaffold': [r for r in rows if r['scaffold_novel']],
         'pure_negative_novel': [r for r in rows if r['pure_negative'] and r['scaffold_novel']]}
report = dict(status='SCORED', competition_submission=False, frozen_sha256=pin, pool_ppm=15,
              includes_pubchem_tier=USE_PUBCHEM,
              logit_weight=LOGIT_WEIGHT, results={name: summarize(group) for name, group in views.items()},
              elapsed_s=time.monotonic() - START)
(OUT / 'negative_ion_odds_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[negative-odds] DONE', json.dumps({name: {a: m['delta'] for a, m in view.get('arms', {}).items()}
                                        for name, view in report['results'].items()}), flush=True)
'''


def build(out, owner, pubchem_tier):
    deep_builder = HERE.parent / 'phase6_breakthrough' / 'build_b2_deep_v90.py'
    deep_runner = next(ast.literal_eval(node.value) for node in ast.parse(deep_builder.read_text()).body
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'RUNNER'
                                                               for t in node.targets))
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)), pick_functions(deep_runner, ('mol_info',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',))))
    files = [HERE.parent / 'scorer_v90' / f'{name}_v90.py' for name in ('features', 'model', 'inference')]
    files.append(HERE.parent / 'multi_adduct' / 'production_multi_adduct_interface.py')
    modules = {path.name: base64.b64encode(zlib.compress(path.read_bytes(), 9)).decode() for path in files}
    slug = WIDE_SLUG if pubchem_tier else SLUG
    prior = WIDE_PRIOR if pubchem_tier else PRIOR
    entry = (f'HELPERS = {helpers!r}\nMODULES = {modules!r}\nCKPT = {CKPT!r}\nUSE_PUBCHEM = {pubchem_tier!r}\n'
             f'PANEL_MOUNT = {PANEL.split("/")[1]!r}\nSCORER_MOUNT = {SCORER_SOURCE.split("/")[1]!r}\n'
             f'POOL_MOUNT = {POOL.split("/")[1]!r}\nPRIOR_MOUNT = {PRIOR.split("/")[1]!r}\n' + RUNNER)
    compile(entry, slug, 'exec')
    compile(helpers, 'negative_ion_odds_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', POOL, prior],
                    kernel_sources=[PANEL, SCORER_SOURCE])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', default='zhuating')
    parser.add_argument('--pubchem-tier', action='store_true')
    args = parser.parse_args()
    build(args.out, args.owner, args.pubchem_tier)
