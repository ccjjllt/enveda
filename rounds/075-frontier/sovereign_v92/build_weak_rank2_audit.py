"""Replay frozen rank-2 decisions under the 0.531 weak-list guard on Kaggle CPU."""

import argparse
import json
from pathlib import Path

from build_e217_paired_scan_cpu import EXTERNAL_LABELS, PANEL_SOURCES, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

BLIND_SOURCE = 'zhuating/enveda-075-5panel-postpipe-blind-zhuating'
SOURCES = {
    'paired_fragments': ('qingyu1232/enveda-075-wave8-e217-pair-cpu/3', '075_e217_pair_frozen.json',
                         'e31ac6dc274387c9bb01450ebeba616766be8dd4b8a409494723b9c54093ce34', 'scans_and_frag'),
    'candidate_reference': ('zhuating/enveda-075-wave10-candidate-reference-cpu/1', 'candidate_reference_frozen.json',
                            'a025e7c7ee4e1f33dbf5621ca7dafef96af28790a1137d42a0f9c8820f6d47a2', 'joint_rank2'),
}
SLUG = 'enveda-075-wave11-weak-rank2-audit'


RUNNER = '''
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
try:
    from rdkit import rdBase
    rdkit_version = rdBase.rdkitVersion
except ImportError:
    rdkit_version = None
if rdkit_version != '2026.03.3':
    if os.environ.get('ENVEDA_WEAK_AUDIT_RDKIT_RESTARTED'):
        raise RuntimeError(f'Expected official RDKit, got {rdkit_version}')
    wheel = next(INPUT.rglob(f'rdkit-2026.3.3-cp{sys.version_info.major}{sys.version_info.minor}-*.whl'))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
    os.environ['ENVEDA_WEAK_AUDIT_RDKIT_RESTARTED'] = '1'
    os.execv(sys.executable, [sys.executable, __file__])

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
exec(HELPERS, globals())

seal_path = find_file(BLIND_SOURCE.split('/')[1], 'five_panel_blind_seal.json')
seal_bytes = seal_path.read_bytes()
seal = json.loads(seal_bytes)
assert seal['labels_mounted'] is False and seal['competition_submission'] is False, seal_path
feature_path = seal_path.with_name(seal['features_file'])
if feature_path.is_file():
    compressed = feature_path.read_bytes()
    assert hashlib.sha256(compressed).hexdigest() == seal['features_sha256'], feature_path
    features = gzip.decompress(compressed)
else:
    features = feature_path.with_suffix('').read_bytes()
blind_features_sha = hashlib.sha256(features).hexdigest()
panels = json.loads(features)['panels']
if sum(map(len, panels.values())) != seal['total_cases']:
    raise ValueError('Unexpected blind panel size')
del features

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {panel: bind_e180_truth(mount, compact) for panel, mount in PANEL_MOUNTS.items()}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())


def disposition(case):
    meta = case['meta']
    lib = meta.get('library_max')
    if lib is None or not math.isfinite(lib):
        return 'library_unknown'
    if lib >= 0.825 or meta.get('apex_hit'):
        return 'library_protected'
    if any(c.get('ice') is not None or c.get('gl') is not None for c in case['cands'].values()):
        return 'forward_physics_protected'
    return 'weak'


def candidate_digest(smiles):
    return official_digest_and_scaf(smiles)[0] if smiles and Chem.MolFromSmiles(smiles) is not None else None


def audit(spec):
    ref, name, expected_sha, key = spec
    payload = find_file(ref.split('/')[1], name).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == expected_sha, ref
    rows = json.loads(payload)
    strata = defaultdict(list)
    bound = []
    for row in rows:
        panel, mid = row['panel'], row['mid']
        blind = panels[panel][mid]
        category = disposition(blind)
        ranked = [candidate_digest(s) for s in row['ranked']]
        identity, scaffold = truths[panel][mid]
        rank = next((i for i, digest in enumerate(ranked, 1) if digest == identity), 0)
        replay = dict(panel=panel, rank=rank, scaffold=scaffold, disposition=category)
        for mode in ('real', 'wrong'):
            baseline = row[mode].get(key, 0)
            replay[mode] = dict(full=baseline, guarded=baseline if category == 'weak' else 0)
        strata[panel].append(replay)
        bound.append(replay)
    strata['e217'] = [r for r in bound if r['panel'].startswith('e180')]
    if len(bound) > len(strata['e217']):
        strata['external174'] = [r for r in bound if not r['panel'].startswith('e180')]
    results = {name: dict(n=len(r), distribution=dict(Counter(q['disposition'] for q in r)),
                          **{mode: {arm: summarize(r, arm, mode) for arm in ('full', 'guarded')}
                             for mode in ('real', 'wrong')})
               for name, r in strata.items()}
    return results


results = {name: audit(spec) for name, spec in SOURCES.items()}
report = dict(status='SCORED', guard='library_max < .825, no apex, no finite ICE/GL support',
              proxy='historical frozen panels; C2 swaps on the hidden 0.531 run are unavailable',
              blind_seal_sha256=hashlib.sha256(seal_bytes).hexdigest(), blind_features_sha256=blind_features_sha,
              competition_submission=False,
              sources=SOURCES, results=results)
(OUT / 'weak_rank2_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[weak-rank2] DONE', json.dumps({name: {panel: {k: v['real'][k]['delta'] for k in ('full', 'guarded')}
                                               for panel, v in data.items() if panel in ('e217', 'external174')}
                                      for name, data in results.items()}), flush=True)
'''


def build(out, owner='zhuating'):
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file', 'summarize')),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                                           'bind_pluskal_truth', 'bind_mb110_truth'))))
    mounts = {p: r.split('/')[1] for p, r in PANEL_SOURCES.items()}
    entry = (f'HELPERS = {helpers!r}\nPANEL_MOUNTS = {mounts!r}\nSOURCES = {SOURCES!r}\n'
             f'BLIND_SOURCE = {BLIND_SOURCE!r}\n' + RUNNER)
    compile(entry, SLUG, 'exec')
    compile(helpers, 'weak_audit_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2', BLIND_SOURCE],
                kernel_sources=[*PANEL_SOURCES.values(), *EXTERNAL_LABELS, *(spec[0] for spec in SOURCES.values())])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.out)
