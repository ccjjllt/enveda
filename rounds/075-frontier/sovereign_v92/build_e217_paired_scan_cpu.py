"""Package a Kaggle CPU comparison of pooled and condition-specific pair scores."""

from __future__ import annotations

import argparse
import ast
import base64
import json
import zlib
from pathlib import Path

from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

HERE = Path(__file__).resolve().parent
CKPT = 'best_validation_model.pt'
PANEL_SOURCES = {
    'e180121': 'zhuating/enveda-075-e180121-v80-source-held/1',
    'e18096': 'ccjjllt/enveda-075-e18096-v80-source-held/1',
}
EXTERNAL_PANELS = {
    'pluskal64': 'qingyu1232/enveda-075-pluskal-v80-source-held/1',
    'mb110': 'ccjjllt/enveda-075-0511-mb110-native-top5/1',
}
EXTERNAL_LABELS = (
    'jiyujia/enveda-075-native-head-training-roster-labels/1',
    'jiyujia/enveda-075b-external-massbank-202611/1',
)
SCORER_SOURCE = 'qingyu1232/enveda-075-scorer-v90-benchmark/1'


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
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
T0 = time.monotonic()


def find_file(mount, name, optional=False):
    hits = sorted((path for path in INPUT.rglob(name) if any(part == mount or part.endswith('-' + mount)
                                                           for part in path.parts)),
                  key=lambda path: (len(path.parts), path))
    if optional and not hits:
        return None
    if not hits or (len(hits) > 1 and len(hits[0].parts) == len(hits[1].parts)):
        raise FileNotFoundError(f'Could not locate an unambiguous {name} in {mount}: {hits}')
    return hits[0]


try:
    from rdkit import rdBase
    rdkit_version = rdBase.rdkitVersion
except ImportError:
    rdkit_version = None
if rdkit_version != '2026.03.3':
    if os.environ.get('ENVEDA_PAIR_RDKIT_RESTARTED'):
        raise RuntimeError(f'Expected RDKit 2026.03.3 after wheel install, got {rdkit_version}')
    wheel = next(INPUT.rglob(f'rdkit-2026.3.3-cp{sys.version_info.major}{sys.version_info.minor}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
    # The imported extension cannot be reloaded in-place after changing wheels.
    os.environ['ENVEDA_PAIR_RDKIT_RESTARTED'] = '1'
    os.execv(sys.executable, [sys.executable, __file__])

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
torch.set_num_threads(4)
module_dir = Path('/tmp/enveda_075_paired')
module_dir.mkdir(exist_ok=True)
for name, encoded in MODULES.items():
    (module_dir / name).write_bytes(zlib.decompress(base64.b64decode(encoded)))
sys.path.insert(0, str(module_dir))

from inference_v90 import ScorerV90
from frag_phys_magma import build_fragment_mass_table, prepare_query_scans, score_query_against_table
from paired_scan_overlay import _has_independent_support
from paired_top5 import MASS_OFFSETS_DA, TOP5_ARMS, select_challengers

exec(HELPERS, globals())
scorer = ScorerV90(find_file(SCORER_MOUNT, CKPT).parent, checkpoint=CKPT, device='cpu')


def evidence(scans, pair, tables):
    pooled = scorer.score_candidates(scans, pair)
    votes, fragment_votes = [], []
    for scan in scans:
        if _condition(scan) is None:
            continue
        neural = scorer.score_candidates([scan], pair)
        votes.append(dict(scan, score_a=neural[0], score_b=neural[1]))
        usable = prepare_query_scans([scan])
        if usable and all(table is not None for table in tables):
            a, b = [score_query_against_table(table, usable)[2] for table in tables]
            fragment_votes.append(dict(scan, score_a=a, score_b=b))
    _, neural = adjudicate(pair, votes)
    _, frag = adjudicate(pair, fragment_votes)
    two_scans = _has_independent_support(neural['groups'])
    frag_support = frag['n_b_wins'] > 0 and all(group['winner'] != 'A' for group in frag['groups'])
    return dict(pooled=bool(pooled[1] > pooled[0]), scans=two_scans,
                scans_and_frag=two_scans and frag_support, fragments=_has_independent_support(frag['groups']),
                neural_groups=neural['n_valid_groups'], fragment_groups=frag['n_valid_groups'])


def capture(panel, mount):
    spectra = find_file(mount, 'effective_query_spectra.parquet', optional=True)
    df = pd.read_parquet(spectra) if spectra else _read_ice_queries(find_file(mount, 'ice_in.json'))
    df['molecule_id'] = df['molecule_id'].astype(str)
    queries = {mid: group.to_dict('records') for mid, group in df.groupby('molecule_id', sort=False)}
    first_prec = {mid: float(scans[0]['precursor_mz']) for mid, scans in queries.items()}
    first_ion = {mid: (scans[0]['ionization_mode'], scans[0]['adduct']) for mid, scans in queries.items()}
    buckets = defaultdict(list)
    for mid, ion in first_ion.items():
        buckets[ion].append(mid)
    stock = pd.read_csv(find_file(mount, 'koushik_stock.csv'), dtype=str, keep_default_na=False)
    col = 'predictions' if 'predictions' in stock else 'smiles'
    rows = []
    for mid, blob in zip(stock.molecule_id, stock[col]):
        ranked = blob.split(';')[:25]
        rec = dict(panel=panel, mid=mid, ranked=ranked, real={}, wrong={}, compared=[])
        rows.append(rec)
        if len(ranked) < 2:
            continue
        incumbent = Chem.MolFromSmiles(ranked[0])
        if incumbent is None:
            continue
        formula = CalcMolFormula(incumbent)
        candidates, ranks = [ranked[0]], [1]
        seen = {official_digest_and_scaf(ranked[0])[0]}
        for rank, smiles in enumerate(ranked[1:5 if TOP5 else 2], start=2):
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None or CalcMolFormula(mol) != formula:
                continue
            identity = official_digest_and_scaf(smiles)[0]
            if identity not in seen:
                candidates.append(smiles)
                ranks.append(rank)
                seen.add(identity)
        if len(candidates) < 2:
            continue
        tables = [build_fragment_mass_table(s) for s in candidates]
        rec['compared'] = ranks[1:]
        if TOP5:
            score = lambda scans: select_challengers(scans, candidates, ranks, tables, scorer, _condition, adjudicate)
        else:
            score = lambda scans: evidence(scans, candidates, tables)
        rec['real'] = score(queries[mid])
        alternatives = [other for other in buckets[first_ion[mid]] if other != mid]
        if alternatives:
            wrong_id = min(alternatives, key=lambda other: (abs(first_prec[other] - first_prec[mid]), other))
            rec['wrong'] = score(queries[wrong_id])
    print(f'[e217-pairs] {panel}: {len(rows)} queries, '
          f'{sum(bool(row["compared"]) for row in rows)} same-formula lists', flush=True)
    return rows


rows = [row for panel, mount in PANEL_MOUNTS.items() for row in capture(panel, mount)]
counts = {panel: sum(r['panel'] == panel for r in rows) for panel in PANEL_MOUNTS}
expected = {panel: n for panel, n in dict(e180121=121, e18096=96, pluskal64=64, mb110=110).items() if panel in PANEL_MOUNTS}
if counts != expected:
    raise ValueError(f'Unexpected panel sizes: {counts}; expected {expected}')
frozen = json.dumps(rows, allow_nan=False).encode()
(OUT / '075_e217_pair_frozen.json').write_bytes(frozen)
print('[e217-pairs] scores sealed before truth binding', hashlib.sha256(frozen).hexdigest(), flush=True)
if 'e180121' in counts:
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    truth = {panel: bind_e180_truth(mount, compact) for panel, mount in PANEL_MOUNTS.items()}
else:
    truth = dict(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
for row in rows:
    digest, scaffold = truth[row['panel']][row['mid']]
    keys = [official_digest_and_scaf(s)[0] if s and Chem.MolFromSmiles(s) is not None else None for s in row['ranked']]
    row['rank'] = next((i for i, candidate in enumerate(keys, 1) if candidate == digest), 0)
    row['scaffold'] = scaffold


def summarize(selected, arm, mode):
    def promotion(row):
        pick = row[mode].get(arm, 0)
        return 2 if pick is True else int(pick)

    def swap_delta(row):
        truth, pick = row['rank'], promotion(row)
        if not truth or not pick or truth > pick:
            return 0.0
        return 1 - 1 / truth if truth == pick else 1 / (truth + 1) - 1 / truth

    deltas = [swap_delta(row) for row in selected]
    grouped = defaultdict(list)
    for row, delta in zip(selected, deltas):
        grouped[row['scaffold']].append(delta)
    sums = np.asarray([sum(group) for group in grouped.values()])
    sizes = np.asarray([len(group) for group in grouped.values()])
    draws = np.random.default_rng(20261209).integers(len(sums), size=(4000, len(sums)))
    boot = np.sum(sums[draws], axis=1) / np.sum(sizes[draws], axis=1)
    base = float(np.mean([1 / row['rank'] if row['rank'] else 0 for row in selected]))
    delta = float(np.mean(deltas))
    return dict(base_mrr25=base, mrr25=base + delta, delta=delta,
                ci95=np.quantile(boot, [.025, .975]).tolist(),
                swaps=sum(bool(row[mode].get(arm)) for row in selected),
                fixed=sum(bool(promotion(row)) and promotion(row) == row['rank'] for row in selected),
                broken=deltas.count(-.5), displaced_tail=sum(-.5 < delta < 0 for delta in deltas))


combined = 'e217' if 'e180121' in counts else 'external174'
cohorts = {combined: rows, **{p: [r for r in rows if r['panel'] == p] for p in PANEL_MOUNTS}}
arms = TOP5_ARMS if TOP5 else ('pooled', 'scans', 'scans_and_frag', 'fragments')
report = dict(status='SCORED', n=len(rows), competition_submission=False,
              frozen_sha256=hashlib.sha256(frozen).hexdigest(), elapsed_s=time.monotonic() - T0,
              sampler='nearest precursor in same panel, first-scan adduct and polarity; different query',
              candidate_depth=5 if TOP5 else 2, mass_offsets_da=MASS_OFFSETS_DA if TOP5 else [],
              results={name: dict(oracle_recoverable=sum(r['rank'] in r['compared'] for r in selection),
                                  oracle_recoverable_by_rank={str(rank): sum(r['rank'] == rank and rank in r['compared'] for r in selection)
                                                              for rank in range(2, 6 if TOP5 else 3)},
                                  **{mode: {arm: summarize(selection, arm, mode) for arm in arms} for mode in ('real', 'wrong')})
                       for name, selection in cohorts.items()})
(OUT / '075_e217_pair_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[e217-pairs] DONE', json.dumps(report['results'][combined]), flush=True)
'''


def pick_functions(source, names):
    found = {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in names}
    return '\n\n'.join(found[name] for name in names)


def build(e1, out, owner='qingyu1232', slug=None, top5=False, external=False):
    from build_paired_scan_notebook import E1_HELPERS, _source

    e1_source = _source(json.loads(e1.read_text())['cells'], 39, E1_HELPERS)
    e1_helpers = pick_functions(e1_source, ('_finite_number', '_energy_bins', '_adduct_label', '_condition',
                                            '_observation', 'adjudicate'))
    label_helpers = pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                                    'bind_pluskal_truth', 'bind_mb110_truth'))
    graph_eval = HERE.parent / 'scorer_v92_graph' / 'eval_5panel_v92.py'
    label_helpers += '\n\n' + pick_functions(graph_eval.read_text(), ('_read_ice_queries',))
    helpers = 'import re\nimport statistics\n\n' + e1_helpers + '\n\n' + label_helpers
    slug = slug or ('enveda-075-wave9-e217-top5' if top5 else 'enveda-075-wave8-e217-pair-cpu')
    if external:
        slug = 'enveda-075-wave9-external174-top5'
    paths = [HERE / name for name in ('frag_phys_magma.py', 'paired_scan_overlay.py', 'paired_top5.py')]
    paths.extend(HERE.parent / 'scorer_v90' / f'{stem}_v90.py' for stem in ('features', 'model', 'inference'))
    modules = {p.name: base64.b64encode(zlib.compress(p.read_bytes(), 9)).decode() for p in paths}
    panel_sources = EXTERNAL_PANELS if external else PANEL_SOURCES
    mounts = {panel: source.split('/')[1] for panel, source in panel_sources.items()}
    entry = (f'MODULES = {modules!r}\nHELPERS = {helpers!r}\nPANEL_MOUNTS = {mounts!r}\n'
             f'SCORER_MOUNT = {SCORER_SOURCE.split("/")[1]!r}\nCKPT = {CKPT!r}\nTOP5 = {top5!r}\n' + RUNNER)
    compile(entry, slug, 'exec')
    compile(helpers, 'paired_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1'],
                    kernel_sources=[*panel_sources.values(), SCORER_SOURCE])
    if external:
        metadata['kernel_sources'].extend(EXTERNAL_LABELS)
    else:
        metadata['dataset_sources'].append('aryanawasthiteykik/casmi26-e180-not-in-train/2')
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e1', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--top5', action='store_true')
    parser.add_argument('--external', action='store_true', help='Use Pluskal64 and MB110 instead of E217')
    args = parser.parse_args()
    build(args.e1, args.out, top5=args.top5 or args.external, external=args.external)
