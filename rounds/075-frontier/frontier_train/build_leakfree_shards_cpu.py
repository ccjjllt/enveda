"""Build leak-free training shards (Wave170) on a Kaggle CPU kernel.

Generates a self-contained Kaggle script (``enveda-075-wave170-leakfree-shards``,
30 GiB RAM, internet OFF) that streams the competition ``train.parquet``
without ever materialising peak arrays in the metadata passes, excludes every
molecule/scaffold held out in Wave-151 (217 Enveda-180) + Wave-157
(174 MassBank/Pluskal), reserves a whole-scaffold stratified ``dev_2k``
validation set, and writes balanced ``fiora_train_400k`` /
``alladduct_train_600k`` shards with Top-64 compressed spectra.

Local usage (generates ``run.py`` + ``kernel-metadata.json`` only)::

    python3 build_leakfree_shards_cpu.py --out <out_dir> --owner zhuating

Then push ``<out_dir>`` with ``kaggle kernels push``. No local training or
peak processing happens in this builder.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path


SLUG = 'enveda-075-wave170-leakfree-shards'
# Must match CPU_IMAGE in sovereign_v92/run_phase6a_5panel_cpu.py.
CPU_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f'
COMPETITION_SOURCES = ['enveda-CASMI26-molecule-id-mass-spectra']
DATASET_SOURCES = [
    'metric/rdkit-2026-3-3-wheel/1',
    'aryanawasthiteykik/casmi26-e180-not-in-train/2',
]
KERNEL_SOURCES = [
    'zhuating/enveda-075-wave151-0531-held-replay/1',
    'zhuating/enveda-075-wave157-0531-external-replay/1',
    'zhuating/enveda-075-e180121-v80-source-held/1',
    'ccjjllt/enveda-075-e18096-v80-source-held/1',
    'ccjjllt/enveda-075-0511-mb110-native-top5/1',
    'qingyu1232/enveda-075-pluskal-v80-source-held/1',
    'jiyujia/enveda-075-native-head-training-roster-labels/1',
    'jiyujia/enveda-075b-external-massbank-202611/1',
]


RUNNER = r'''
# Wave170 leak-free shard builder (Kaggle CPU, internet OFF, ~30 GiB RAM).
# Memory contract: pass 1/2 touch metadata columns only; peak arrays are read
# once in the final pass and only kept rows are compressed/written.
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SLUG = 'enveda-075-wave170-leakfree-shards'
INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.monotonic()


def log(*args):
    print(f'[{time.monotonic() - T0:7.1f}s]', *args, flush=True)


# ---------------------------------------------------------------------------
# RDKit 2026.03.3 wheel install (same pattern as build_0531_held_input.py).
# ---------------------------------------------------------------------------
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel, = (path for path in INPUT.rglob('rdkit-2026.3.3-*.whl') if tag in path.name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

assert rdkit.__version__ == '2026.03.3', rdkit.__version__
RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
log('RDKit verified:', rdkit.__version__)


# ---------------------------------------------------------------------------
# Mount discovery helpers (find_file semantics from build_e217_paired_scan_cpu).
# ---------------------------------------------------------------------------
def find_dir(substr):
    hits = []
    for root, dirs, _files in os.walk(INPUT):
        depth = len(Path(root).relative_to(INPUT).parts)
        for d in dirs:
            if substr.lower() in d.lower():
                hits.append(Path(root) / d)
        if depth >= 2:
            dirs[:] = []
    hits = sorted(set(hits), key=lambda p: (len(p.parts), str(p)))
    assert hits, f'Mount dir not found: {substr}'
    return hits[0]


def find_file(mount, name, optional=False):
    hits = sorted(
        (p for p in INPUT.rglob(name)
         if any(part == mount or part.endswith('-' + mount) for part in p.parts)),
        key=lambda p: (len(p.parts), str(p)))
    if not hits:
        if optional:
            return None
        raise FileNotFoundError(f'Could not locate {name} in mount {mount}')
    if len(hits) > 1 and len(hits[0].parts) == len(hits[1].parts) and hits[0].parent != hits[1].parent:
        raise FileNotFoundError(f'Ambiguous {name} in mount {mount}: {hits}')
    return hits[0]


def find_under(directory, name):
    hits = sorted(directory.rglob(name), key=lambda p: (len(p.parts), str(p)))
    return hits[0] if hits else None


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Canonical identity: tautomer + stereo-removed InChIKey14, generic Murcko
# scaffold, exact mass, RDKit formula. Mirrors structure() in
# build_0531_held_input.py / official_digest_and_scaf in run_phase6a_5panel_cpu.py,
# extended with exact mass and a per-SMILES cache (~275k unique train strings).
# Acyclic molecules get scaffold '' here; callers use scaffold_group
# ('ACYCLIC:<key14>') when they need a per-molecule grouping key.
# ---------------------------------------------------------------------------
def structure(smiles):
    if smiles is None:
        return None, '', float('nan'), ''
    text = str(smiles).strip()
    if not text or text.lower() == 'nan':
        return None, '', float('nan'), ''
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None, '', float('nan'), ''
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    ik14 = Chem.MolToInchiKey(can)[:14] or None
    if not ik14:
        return None, '', float('nan'), ''
    generic = ''
    core = MurckoScaffold.GetScaffoldForMol(can)
    if core.GetNumAtoms():
        gen = MurckoScaffold.MakeScaffoldGeneric(core)
        generic = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(gen), isomericSmiles=False) or ''
    return ik14, generic, float(Descriptors.ExactMolWt(can)), rdMolDescriptors.CalcMolFormula(can)


_STRUCT_CACHE = {}


def cached_structure(smiles):
    key = '' if smiles is None else str(smiles)
    hit = _STRUCT_CACHE.get(key)
    if hit is None:
        hit = structure(key)
        _STRUCT_CACHE[key] = hit
    return hit


def scaffold_group_of(ik14, generic):
    return generic or f'ACYCLIC:{ik14}'


def official_digest_and_scaf(smiles):
    # Phase-6A-compatible (identity, scaffold-group) pair for held truths.
    ik14, generic, _mass, _formula = cached_structure(smiles)
    assert ik14, f'Unparseable truth SMILES: {smiles!r}'
    return ik14, scaffold_group_of(ik14, generic)


def alias(panel, identifier):
    payload = f'enveda-075-0531-held-v1:{panel}:{identifier}'.encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def peak_signature(precursor, mzs, intensities):
    m = np.asarray(mzs, dtype='<f8')
    it = np.asarray(intensities, dtype='<f8')
    if not math.isfinite(float(precursor)) or float(precursor) <= 0 or m.ndim != 1 or m.shape != it.shape or len(m) < 3:
        return None
    h = hashlib.sha256(np.asarray(float(precursor), dtype='<f8').tobytes())
    h.update(m.tobytes())
    h.update(it.tobytes())
    return h.hexdigest()


def compress_top64(mzs, intensities, top_k=64):
    # Returns (top64 mzs, top64 ints normalised to max=1, n_orig, n_kept).
    # Kept peaks stay in intensity-descending order (ties: m/z ascending).
    try:
        mz = np.asarray(mzs, dtype=np.float64).ravel()
        it = np.asarray(intensities, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return [], [], 0, 0
    n_orig = int(min(mz.size, it.size))
    if n_orig == 0:
        return [], [], 0, 0
    mz = mz[:n_orig]
    it = it[:n_orig]
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it >= 0)
    if not ok.any():
        return [], [], n_orig, 0
    mz = mz[ok]
    it = it[ok]
    order = np.lexsort((mz, -it))[:top_k]
    sel_mz = mz[order]
    sel_it = it[order]
    peak = float(sel_it.max()) if sel_it.size else 0.0
    if peak > 0:
        sel_it = sel_it / peak
    return sel_mz.astype('<f4').tolist(), sel_it.astype('<f4').tolist(), n_orig, int(sel_mz.size)


# ---------------------------------------------------------------------------
# Adduct canonicalisation. Train labels are mostly already canonical; this map
# only folds punctuation/case/formate spelling variants into the 11 main
# adducts and otherwise preserves the (whitespace-stripped) raw label.
# ---------------------------------------------------------------------------
MAIN_ADDUCTS = (
    '[M+H]+', '[M-H]-', '[M+Na]+', '[M+CH2O2-H]-', '[M+NH4]+', '[M+Cl]-',
    '[M-H2O+H]+', '[M+K]+', '[2M+Na]+', '[2M+H]+', '[2M-H]-',
)
MAIN_SET = set(MAIN_ADDUCTS)
_ADDUCT_VARIANTS = {
    '[M+H]+': ('[M+H]+', 'M+H', '[M+H]', '(M+H)+', 'MH+'),
    '[M-H]-': ('[M-H]-', 'M-H', '[M-H]', '(M-H)-', 'M-H-'),
    '[M+Na]+': ('[M+Na]+', 'M+Na', '[M+Na]', '(M+Na)+'),
    '[M+NH4]+': ('[M+NH4]+', 'M+NH4', '[M+NH4]', '(M+NH4)+'),
    '[M+K]+': ('[M+K]+', 'M+K', '[M+K]', '(M+K)+'),
    '[M+Cl]-': ('[M+Cl]-', 'M+Cl', '[M+Cl]', '(M+Cl)-'),
    '[M-H2O+H]+': ('[M-H2O+H]+', 'M-H2O+H', '[M-H2O+H]', '[M+H-H2O]+'),
    '[M+CH2O2-H]-': ('[M+CH2O2-H]-', 'M+CH2O2-H', '[M+CH2O2-H]', '[M+HCOO]-', '[M+CHO2]-'),
    '[2M+Na]+': ('[2M+Na]+', '2M+Na', '[2M+Na]'),
    '[2M+H]+': ('[2M+H]+', '2M+H', '[2M+H]'),
    '[2M-H]-': ('[2M-H]-', '2M-H', '[2M-H]'),
}
_ADDUCT_ALIASES_UP = {}
for _canon, _variants in _ADDUCT_VARIANTS.items():
    for _v in _variants:
        _ADDUCT_ALIASES_UP[''.join(_v.split()).upper()] = _canon
        _ADDUCT_ALIASES_UP[''.join(_v.split()).replace('^', '').upper()] = _canon


def canon_adduct(raw):
    if raw is None:
        return ''
    s = ''.join(str(raw).split())
    if s in MAIN_SET:
        return s
    if s.upper() in _ADDUCT_ALIASES_UP:
        return _ADDUCT_ALIASES_UP[s.upper()]
    s2 = s.replace('^', '')
    if s2 in MAIN_SET:
        return s2
    if s2.upper() in _ADDUCT_ALIASES_UP:
        return _ADDUCT_ALIASES_UP[s2.upper()]
    return s


def _norm_tag(value):
    return ''.join(ch for ch in str(value or '').lower() if ch.isalnum())


def is_timstof(value):
    return 'timstof' in _norm_tag(value)


def is_enveda180_source(ingest_lib, instrument_type):
    tag = _norm_tag(ingest_lib) + '|' + _norm_tag(instrument_type)
    return 'enveda' in tag or 'e180' in tag


FLAG_TIMS = 1
FLAG_ENVEDA180 = 2
FLAG_POS_MH = 4
FLAG_NEG_MH = 8
FLAG_NON_MH_MAIN = 16


# ---------------------------------------------------------------------------
# Held-out truth binding (391 molecules before any train row is read).
# e180 panels: bind via peak signatures against e180_not_in_train.parquet
# (streamed). External panels: labels from the jiyujia roster datasets.
# ---------------------------------------------------------------------------
def bind_e180_truth(panel_mount, compact_path):
    qpath = find_file(panel_mount, 'effective_query_spectra.parquet')
    qdf = pd.read_parquet(qpath, columns=['molecule_id', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    qdf['molecule_id'] = qdf['molecule_id'].astype(str)
    obs, wanted = {}, set()
    for mid, grp in qdf.groupby('molecule_id', sort=False):
        pins = [peak_signature(r['precursor_mz'], r['ms2_mzs'], r['ms2_normalized_intensities'])
                for r in grp.to_dict('records')]
        assert all(p is not None for p in pins), f'Invalid query spectrum in {panel_mount}:{mid}'
        obs[str(mid)] = pins
        wanted.update(pins)
    cols = ['adduct', 'mode', 'precursor_mz', 'mzs', 'intensities', 'smiles']
    matches = {}
    for batch in pq.ParquetFile(compact_path).iter_batches(batch_size=8192, columns=cols):
        vals = [batch.column(c).to_pylist() for c in cols]
        for adduct, mode, precursor, mzs, intensities, smi in zip(*vals):
            if adduct != '[M+H]+' or mode != 'positive':
                continue
            pin = peak_signature(precursor, mzs, intensities)
            if pin in wanted:
                ik14, _generic, _mass, _formula = cached_structure(smi)
                assert ik14, f'Unparseable e180 truth SMILES: {smi!r}'
                matches.setdefault(pin, {})[ik14] = str(smi)
    truth = {}
    for mid, pins in obs.items():
        common = set.intersection(*(set(matches.get(p, {}).keys()) for p in pins))
        assert len(common) == 1, f'Non-unique e180 truth for {panel_mount}:{mid}'
        ik14 = next(iter(common))
        truth[mid] = matches[pins[0]][ik14]
    return truth


def bind_mb110_truth():
    path = find_file('external-massbank-202611', 'labels.parquet')
    df = pd.read_parquet(path, columns=['molecule_id', 'truth_smiles'])
    truth = {str(mid): str(smi) for mid, smi in
             df.itertuples(index=False, name=None)}
    assert len(truth) == 110, len(truth)
    return truth


def bind_pluskal_truth():
    path = find_file('native-head-training-roster-labels', 'native_head_training_labels.json')
    truth = {}
    for row in json.loads(path.read_bytes()):
        if row.get('source') == 'pluskal_ms2':
            truth[str(row['molecule_id'])] = str(row['truth_smiles'])
    assert len(truth) == 64, len(truth)
    return truth


PANEL_MOUNTS = {
    'e180121': 'e180121-v80-source-held',
    'e18096': 'e18096-v80-source-held',
    'pluskal64': 'pluskal-v80-source-held',
    'mb110': '0511-mb110-native-top5',
}
PANEL_EXPECTED = {'e180121': 121, 'e18096': 96, 'pluskal64': 64, 'mb110': 110}

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
panel_truths = {
    'e180121': bind_e180_truth('e180121-v80-source-held', compact),
    'e18096': bind_e180_truth('e18096-v80-source-held', compact),
    'pluskal64': bind_pluskal_truth(),
    'mb110': bind_mb110_truth(),
}
assert {p: len(t) for p, t in panel_truths.items()} == PANEL_EXPECTED
assert sum(len(t) for t in panel_truths.values()) == 391

HELD_RECORDS = []
HELD_KEYS = set()
HELD_SCAFFOLDS = set()
HELD_GROUPS = set()
for panel in ('e180121', 'e18096', 'pluskal64', 'mb110'):
    for raw_mid, smi in sorted(panel_truths[panel].items()):
        ik14, generic, mass, formula = cached_structure(smi)
        assert ik14, f'Unparseable held truth {panel}:{raw_mid}'
        group = scaffold_group_of(ik14, generic)
        HELD_RECORDS.append({
            'panel': panel,
            'molecule_id_raw': str(raw_mid),
            'molecule_id': alias(panel, str(raw_mid)),
            'truth_smiles': str(smi),
            'canon_key14': ik14,
            'canon_scaf': generic,
            'scaffold_group': group,
            'exact_mass': mass,
            'molecular_formula': formula,
        })
        HELD_KEYS.add(ik14)
        if generic:
            HELD_SCAFFOLDS.add(generic)
        HELD_GROUPS.add(group)
log('Held truths bound:', {p: len(t) for p, t in panel_truths.items()},
    'unique_keys=', len(HELD_KEYS), 'generic_scaffolds=', len(HELD_SCAFFOLDS))


# ---------------------------------------------------------------------------
# Replay artifacts (Wave-151 / Wave-157): pre-strat + final Top-25 slates,
# ICE/GL coverage keys, and c2a_real_audit protected roster. A molecule is
# c2a-eligible for this bundle when it is NOT in the c2a fired/protected set.
# ---------------------------------------------------------------------------
def read_orders(path):
    if path is None or not Path(path).is_file():
        return {}
    out = {}
    with Path(path).open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or reader.fieldnames[:2] != ['molecule_id', 'smiles']:
            return {}
        for row in reader:
            mid = str(row.get('molecule_id') or '')
            if mid:
                out[mid] = [x for x in str(row.get('smiles') or '').split(';') if x][:25]
    return out


def _json_mid_keys(obj):
    keys = set()
    if isinstance(obj, dict):
        keys.update(str(k) for k in obj.keys())
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                mid = item.get('mid') or item.get('molecule_id')
                if mid is not None:
                    keys.add(str(mid))
    return keys


def load_replay_artifacts(mount_substr):
    directory = find_dir(mount_substr)
    pre_path = directory / 'submission_pre_strat.csv'
    if not pre_path.is_file():
        pre_path = find_under(directory, 'submission_pre_strat.csv')
    final_path = directory / 'submission.csv'
    if not final_path.is_file():
        final_path = find_under(directory, 'submission.csv')
    stages = {}
    for path in sorted(directory.rglob('*.csv'), key=lambda p: (len(p.parts), str(p))):
        orders = read_orders(path)
        if orders:
            stages.setdefault(path.stem, orders)
    pre = read_orders(pre_path)
    if not pre:
        pre = stages.get('submission_pre_strat', {})
    final = read_orders(final_path)
    if not final:
        final = stages.get('c2') or stages.get('submission', {})
    ice_path = find_under(directory, 'ice_out.json')
    gl_path = find_under(directory, 'gl_out.json')
    ice_keys = _json_mid_keys(json.loads(ice_path.read_bytes())) if ice_path else set()
    gl_keys = _json_mid_keys(json.loads(gl_path.read_bytes())) if gl_path else set()
    audit_path = find_under(directory, 'c2a_real_audit.json')
    protected = set()
    if audit_path:
        audit = json.loads(audit_path.read_bytes())
        if isinstance(audit, dict) and audit.get('written'):
            for row in audit.get('fired', []):
                if isinstance(row, dict) and (row.get('mid') is not None or row.get('molecule_id') is not None):
                    protected.add(str(row.get('mid') if row.get('mid') is not None else row.get('molecule_id')))
    log('Replay artifacts', mount_substr, 'dir=', str(directory),
        'pre=', len(pre), 'final=', len(final), 'ice=', len(ice_keys),
        'gl=', len(gl_keys), 'c2a_protected=', len(protected))
    return {
        'dir': directory,
        'pre_strat': pre,
        'final': final,
        'stages': stages,
        'ice_keys': ice_keys,
        'gl_keys': gl_keys,
        'c2a_protected': protected,
        'pre_path': str(pre_path) if pre_path else '',
        'final_path': str(final_path) if final_path else '',
    }


replay_held = load_replay_artifacts('0531-held-replay')
replay_external = load_replay_artifacts('0531-external-replay')
REPLAY_FOR_PANEL = {
    'e180121': replay_held,
    'e18096': replay_held,
    'pluskal64': replay_external,
    'mb110': replay_external,
}


def load_panel_queries(panel, mount_substr):
    path = find_file(mount_substr, 'effective_query_spectra.parquet', optional=True)
    if path is not None:
        return pd.read_parquet(path)
    # Fallback for mounts that only ship the ICE input JSON.
    ice_in = find_under(find_dir(mount_substr), 'ice_in.json')
    assert ice_in is not None, f'No effective_query_spectra.parquet or ice_in.json for {panel} ({mount_substr})'
    rows = []
    for item in json.loads(ice_in.read_bytes()):
        mid = str(item['mid'])
        for idx, scan in enumerate(item['spectra'], 1):
            rows.append({
                'molecule_id': mid,
                'spectrum_id': f"{mid}_{idx:02d}",
                'ms2_mzs': list(scan['mz']),
                'ms2_normalized_intensities': list(scan['it']),
                'adduct': str(scan.get('adduct') or ''),
                'ionization_mode': str(scan.get('mode') or ''),
                'instrument_type': str(scan.get('instrument') or ''),
                'precursor_mz': float(scan['prec']),
            })
    return pd.DataFrame(rows)


EVAL_SCHEMA = pa.schema([
    ('panel', pa.string()), ('molecule_id_raw', pa.string()), ('molecule_id', pa.string()),
    ('spectrum_id_raw', pa.string()), ('spectrum_id', pa.string()),
    ('truth_smiles', pa.string()), ('canon_key14', pa.string()), ('canon_scaf', pa.string()),
    ('scaffold_group', pa.string()), ('molecular_formula', pa.string()), ('exact_mass', pa.float64()),
    ('precursor_mz', pa.float64()), ('adduct', pa.string()), ('ionization_mode', pa.string()),
    ('instrument_type', pa.string()), ('ingest_lib', pa.string()),
    ('num_peaks_orig', pa.int64()), ('n_peaks_top64', pa.int64()),
    ('ms2_mzs_top64', pa.list_(pa.float32())), ('ms2_ints_top64', pa.list_(pa.float32())),
    ('candidate_smiles_top25', pa.list_(pa.string())), ('candidate_key14s_top25', pa.list_(pa.string())),
    ('candidate_smiles_final_top25', pa.list_(pa.string())), ('candidate_key14s_final_top25', pa.list_(pa.string())),
    ('truth_rank_pre_strat', pa.int64()), ('truth_in_pre_strat', pa.bool_()),
    ('truth_rank_final', pa.int64()),
    ('has_ice_out', pa.bool_()), ('has_gl_out', pa.bool_()),
    ('c2a_protected', pa.bool_()), ('c2a_eligible', pa.bool_()),
])

truth_by_panel_alias = {}
for rec in HELD_RECORDS:
    truth_by_panel_alias.setdefault(rec['panel'], {})[rec['molecule_id']] = rec

eval_columns = {field.name: [] for field in EVAL_SCHEMA}
eval_mols = Counter()
for panel in ('e180121', 'e18096', 'pluskal64', 'mb110'):
    artifacts = REPLAY_FOR_PANEL[panel]
    pre_orders = artifacts['pre_strat']
    final_orders = artifacts['final']
    assert pre_orders, f'Missing submission_pre_strat slates for panel {panel}'
    qdf = load_panel_queries(panel, PANEL_MOUNTS[panel])
    qdf['molecule_id'] = qdf['molecule_id'].astype(str)
    assert set(qdf['molecule_id']) == set(panel_truths[panel].keys()), panel
    eval_mols[panel] = int(qdf['molecule_id'].nunique())
    for row in qdf.to_dict('records'):
        raw_mid = str(row['molecule_id'])
        aliased_mid = alias(panel, raw_mid)
        truth_rec = truth_by_panel_alias[panel][aliased_mid]
        assert truth_rec['molecule_id_raw'] == raw_mid
        pre_cands = list(pre_orders.get(aliased_mid) or [])
        final_cands = list(final_orders.get(aliased_mid) or [])
        assert pre_cands, f'Missing pre-strat slate for {panel}:{raw_mid}'
        pre_keys = [(cached_structure(s)[0] or '') for s in pre_cands]
        final_keys = [(cached_structure(s)[0] or '') for s in final_cands]
        tkey = truth_rec['canon_key14']
        rank_pre = pre_keys.index(tkey) + 1 if tkey in pre_keys else 0
        rank_final = final_keys.index(tkey) + 1 if tkey in final_keys else 0
        mzs64, ints64, n_orig, n_kept = compress_top64(
            row.get('ms2_mzs'), row.get('ms2_normalized_intensities'))
        sid_raw = str(row.get('spectrum_id') or f'{raw_mid}_scan')
        protected = aliased_mid in artifacts['c2a_protected'] or raw_mid in artifacts['c2a_protected']
        values = {
            'panel': panel,
            'molecule_id_raw': raw_mid,
            'molecule_id': aliased_mid,
            'spectrum_id_raw': sid_raw,
            'spectrum_id': alias(panel + ':scan', sid_raw),
            'truth_smiles': truth_rec['truth_smiles'],
            'canon_key14': tkey,
            'canon_scaf': truth_rec['canon_scaf'],
            'scaffold_group': truth_rec['scaffold_group'],
            'molecular_formula': truth_rec['molecular_formula'],
            'exact_mass': float(truth_rec['exact_mass']),
            'precursor_mz': float(row.get('precursor_mz') or float('nan')),
            'adduct': canon_adduct(row.get('adduct')),
            'ionization_mode': str(row.get('ionization_mode') or ''),
            'instrument_type': str(row.get('instrument_type') or ''),
            'ingest_lib': str(row.get('ingest_lib') or ''),
            'num_peaks_orig': int(n_orig),
            'n_peaks_top64': int(n_kept),
            'ms2_mzs_top64': mzs64,
            'ms2_ints_top64': ints64,
            'candidate_smiles_top25': pre_cands,
            'candidate_key14s_top25': pre_keys,
            'candidate_smiles_final_top25': final_cands,
            'candidate_key14s_final_top25': final_keys,
            'truth_rank_pre_strat': int(rank_pre),
            'truth_in_pre_strat': bool(rank_pre > 0),
            'truth_rank_final': int(rank_final),
            'has_ice_out': bool(aliased_mid in artifacts['ice_keys'] or raw_mid in artifacts['ice_keys']),
            'has_gl_out': bool(aliased_mid in artifacts['gl_keys'] or raw_mid in artifacts['gl_keys']),
            'c2a_protected': bool(protected),
            'c2a_eligible': bool(not protected),
        }
        for col in eval_columns:
            eval_columns[col].append(values[col])
assert dict(eval_mols) == PANEL_EXPECTED, dict(eval_mols)
eval_table = pa.Table.from_arrays(
    [pa.array(eval_columns[f.name], type=f.type) for f in EVAL_SCHEMA], schema=EVAL_SCHEMA)
pq.write_table(eval_table, OUT / 'eval_391_bundle.parquet', compression='zstd', use_dictionary=True)
log('Wrote eval_391_bundle.parquet rows=', eval_table.num_rows,
    'molecules=', dict(eval_mols))


# ---------------------------------------------------------------------------
# Train location + pass 1 (metadata columns ONLY, no peak arrays).
# Per (molecule, adduct) we keep bounded tims/non-tims reservoirs so the
# later balanced selection never needs per-row storage for all 2.54M rows.
# ---------------------------------------------------------------------------
META_COLS = [
    'inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct',
    'ionization_mode', 'instrument_type', 'precursor_mz', 'ingest_lib',
    'num_peaks', 'collision_energy_ev',
]
RESERVOIR_CAP = 24
DEV_TARGET = 2000
FIORA_TARGET = 400000
ALLADDUCT_TARGET = 600000
FIORA_CAP_PER_MOL = 6
ALLADDUCT_CAP_PER_MOL_ADDUCT = 6
FIORA_ADDUCTS = ('[M+H]+', '[M-H]-')

train_candidates = [p for p in INPUT.rglob('train.parquet')
                    if p.parent.name.lower() == 'enveda-casmi26-molecule-id-mass-spectra']
if not train_candidates:
    train_candidates = sorted(INPUT.rglob('train.parquet'), key=lambda p: (len(p.parts), str(p)))
assert train_candidates, 'train.parquet not found under /kaggle/input'
train_path = sorted(train_candidates, key=lambda p: (len(p.parts), str(p)))[0]
pf = pq.ParquetFile(train_path)
schema_names = pf.schema_arrow.names
meta_cols = [c for c in META_COLS if c in schema_names]
assert 'normalized_smiles' in meta_cols, f'normalized_smiles missing from train schema {schema_names}'
log('Train:', str(train_path), 'metadata cols=', meta_cols)

rng = random.Random(170)
mol_info = {}    # canon_key14 -> [formula, generic_scaf, scaffold_group, exact_mass, rep_smiles]
mol_flags = {}   # canon_key14 -> FLAG_* bitmask
group_res = {}   # (canon_key14, adduct) -> [tims_rows, other_rows, tims_seen, other_seen]
rows_total = 0
excluded_held_rows = 0
invalid_rows = 0
batch_no = 0


def _col_values(batch, name):
    if name in batch.schema.names:
        return batch.column(name).to_pylist()
    return [None] * batch.num_rows


def _clean_str(value):
    if value is None:
        return ''
    if isinstance(value, float) and math.isnan(value):
        return ''
    return str(value).strip()


for batch in pf.iter_batches(batch_size=32768, columns=meta_cols):
    n = batch.num_rows
    smiles_list = _col_values(batch, 'normalized_smiles')
    formula_list = _col_values(batch, 'molecular_formula')
    adduct_list = _col_values(batch, 'adduct')
    instr_list = _col_values(batch, 'instrument_type')
    ingest_list = _col_values(batch, 'ingest_lib')
    for i in range(n):
        ik14, generic, mass, rd_formula = cached_structure(smiles_list[i])
        if not ik14:
            invalid_rows += 1
            continue
        group = scaffold_group_of(ik14, generic)
        if ik14 in HELD_KEYS or (generic and generic in HELD_SCAFFOLDS) or group in HELD_GROUPS:
            excluded_held_rows += 1
            continue
        adduct = canon_adduct(adduct_list[i])
        info = mol_info.get(ik14)
        if info is None:
            formula = _clean_str(formula_list[i]) or rd_formula
            mol_info[ik14] = [formula, generic, group, mass, str(smiles_list[i])]
            mol_flags[ik14] = 0
        elif not info[0]:
            info[0] = _clean_str(formula_list[i]) or rd_formula
        flags = mol_flags[ik14]
        tims = is_timstof(instr_list[i])
        if tims:
            flags |= FLAG_TIMS
        if is_enveda180_source(ingest_list[i], instr_list[i]):
            flags |= FLAG_ENVEDA180
        if adduct == '[M+H]+':
            flags |= FLAG_POS_MH
        elif adduct == '[M-H]-':
            flags |= FLAG_NEG_MH
        elif adduct in MAIN_SET:
            flags |= FLAG_NON_MH_MAIN
        mol_flags[ik14] = flags
        gkey = (ik14, adduct)
        res = group_res.get(gkey)
        if res is None:
            res = [[], [], 0, 0]
            group_res[gkey] = res
        row_idx = rows_total + i
        if tims:
            res[2] += 1
            if len(res[0]) < RESERVOIR_CAP:
                res[0].append(row_idx)
            else:
                j = rng.randrange(res[2])
                if j < RESERVOIR_CAP:
                    res[0][j] = row_idx
        else:
            res[3] += 1
            if len(res[1]) < RESERVOIR_CAP:
                res[1].append(row_idx)
            else:
                j = rng.randrange(res[3])
                if j < RESERVOIR_CAP:
                    res[1][j] = row_idx
    rows_total += n
    batch_no += 1
    if batch_no % 10 == 0:
        log(f'Pass1 batch={batch_no} rows={rows_total} molecules={len(mol_info)} '
            f'cached_smiles={len(_STRUCT_CACHE)} excluded_held={excluded_held_rows} invalid={invalid_rows}')
log(f'Pass1 done rows={rows_total} safe_molecules={len(mol_info)} '
    f'excluded_held_rows={excluded_held_rows} invalid_rows={invalid_rows} '
    f'cached_smiles={len(_STRUCT_CACHE)} groups={len(group_res)}')


# ---------------------------------------------------------------------------
# dev_2k: whole generic-scaffold groups from safe molecules, round-robin
# across strata buckets (enveda180/timsTOF first) until >=2000 molecules.
# Every row of a dev molecule is routed to dev_2k in pass 2, so no dev
# scaffold can leak into train shards.
# ---------------------------------------------------------------------------
scaf_groups = defaultdict(list)
for key, info in mol_info.items():
    scaf_groups[info[2]].append(key)


def dev_bucket(flags):
    tims = bool(flags & FLAG_TIMS)
    env = bool(flags & FLAG_ENVEDA180)
    pos = bool(flags & FLAG_POS_MH)
    neg = bool(flags & FLAG_NEG_MH)
    non = bool(flags & FLAG_NON_MH_MAIN)
    if tims and env:
        return 'enveda180_timsTOF'
    if tims:
        return 'timsTOF'
    if env:
        return 'enveda180'
    if neg and non and not pos:
        return 'negMH_plus_nonMH'
    if neg:
        return 'negMH'
    if non and not pos:
        return 'nonMH_only'
    if pos:
        return 'posMH'
    return 'other'


DEV_BUCKET_ORDER = ('enveda180_timsTOF', 'timsTOF', 'enveda180', 'negMH_plus_nonMH',
                    'negMH', 'nonMH_only', 'posMH', 'other')
bucket_groups = {name: [] for name in DEV_BUCKET_ORDER}
for group, keys in scaf_groups.items():
    combined = 0
    for key in keys:
        combined |= mol_flags[key]
    bucket_groups[dev_bucket(combined)].append(group)
dev_rng = random.Random(170020)
bucket_queues = {}
for name, groups in bucket_groups.items():
    shuffled = list(groups)
    dev_rng.shuffle(shuffled)
    bucket_queues[name] = deque(shuffled)

dev_keys = set()
dev_groups = set()
dev_bucket_mols = Counter()
while len(dev_keys) < DEV_TARGET and any(bucket_queues[name] for name in DEV_BUCKET_ORDER):
    for name in DEV_BUCKET_ORDER:
        if len(dev_keys) >= DEV_TARGET:
            break
        queue = bucket_queues[name]
        if not queue:
            continue
        group = queue.popleft()
        dev_groups.add(group)
        dev_keys.update(scaf_groups[group])
        dev_bucket_mols[name] += len(scaf_groups[group])
log(f'dev_2k selected molecules={len(dev_keys)} scaffold_groups={len(dev_groups)} '
    f'by_bucket={dict(dev_bucket_mols)}')

safe_keys = sorted(mol_info.keys())
train_mols = [k for k in safe_keys if k not in dev_keys]


# ---------------------------------------------------------------------------
# Structure candidate lookups: safe catalog, hard-negative index (train
# split only), and dev_2k evaluation distractors (safe catalog pool).
# Same-formula order is seeded per formula; tight-mass uses a mass-sorted
# pool with a +/-10 ppm bisect window, ordered by |ppm| then key.
# ---------------------------------------------------------------------------
def build_formula_order(keys):
    groups = defaultdict(list)
    for key in keys:
        formula = mol_info[key][0]
        if formula:
            groups[formula].append(key)
    order = {}
    for formula, members in groups.items():
        seed = int.from_bytes(hashlib.sha256(f'wave170-formula:{formula}'.encode()).digest()[:8], 'little')
        shuffled = list(members)
        random.Random(seed).shuffle(shuffled)
        order[formula] = shuffled
    return groups, order


def build_mass_pool(keys):
    pairs = sorted((mol_info[k][3], k) for k in keys if math.isfinite(mol_info[k][3]) and mol_info[k][3] > 0)
    return [k for _m, k in pairs], [m for m, _k in pairs]


def same_formula_keys(key, order, limit):
    formula = mol_info[key][0]
    if not formula:
        return []
    out = []
    for cand in order.get(formula, []):
        if cand != key:
            out.append(cand)
            if len(out) >= limit:
                break
    return out


def tight_mass_keys(key, pool_keys, pool_masses, limit, exclude_same_formula=False, exclude=None):
    mass = mol_info[key][3]
    if not math.isfinite(mass) or mass <= 0:
        return []
    lo = bisect_left(pool_masses, mass * (1.0 - 1e-5))
    hi = bisect_right(pool_masses, mass * (1.0 + 1e-5))
    formula = mol_info[key][0]
    skip = exclude or set()
    cand = []
    for kk in pool_keys[lo:hi]:
        if kk == key or kk in skip:
            continue
        if exclude_same_formula and formula and mol_info[kk][0] == formula:
            continue
        cand.append((abs(mol_info[kk][3] - mass) / mass, kk))
    cand.sort()
    return [kk for _d, kk in cand[:limit]]


def write_rows_chunked(path, schema, rows, chunk=8192):
    names = [f.name for f in schema]
    writer = pq.ParquetWriter(path, schema, compression='zstd', use_dictionary=True)
    cols = {name: [] for name in names}
    count = 0

    def flush():
        if count == 0:
            return
        table = pa.Table.from_arrays([pa.array(cols[name], type=schema.field(name).type) for name in names],
                                     schema=schema)
        writer.write_table(table)

    written = 0
    for row in rows:
        for name in names:
            cols[name].append(row[name])
        count += 1
        written += 1
        if count >= chunk:
            flush()
            count = 0
            for name in names:
                cols[name] = []
    flush()
    writer.close()
    return written


CATALOG_SCHEMA = pa.schema([
    ('canon_key14', pa.string()), ('normalized_smiles', pa.string()),
    ('molecular_formula', pa.string()), ('exact_mass', pa.float64()),
    ('canon_scaf', pa.string()), ('scaffold_group', pa.string()), ('is_dev2k', pa.bool_()),
])


def catalog_rows():
    for key in safe_keys:
        info = mol_info[key]
        yield {
            'canon_key14': key,
            'normalized_smiles': info[4],
            'molecular_formula': info[0],
            'exact_mass': float(info[3]),
            'canon_scaf': info[1],
            'scaffold_group': info[2],
            'is_dev2k': bool(key in dev_keys),
        }


n_catalog = write_rows_chunked(OUT / 'safe_mol_catalog.parquet', CATALOG_SCHEMA, catalog_rows())
log('Wrote safe_mol_catalog.parquet rows=', n_catalog, 'train_molecules=', len(train_mols))

_train_groups, train_formula_order = build_formula_order(train_mols)
train_mass_keys, train_mass_vals = build_mass_pool(train_mols)
HARDNEG_SCHEMA = pa.schema([
    ('canon_key14', pa.string()), ('molecular_formula', pa.string()), ('exact_mass', pa.float64()),
    ('same_formula_keys', pa.list_(pa.string())), ('tight_mass_keys', pa.list_(pa.string())),
])


def hardneg_rows():
    for key in train_mols:
        info = mol_info[key]
        yield {
            'canon_key14': key,
            'molecular_formula': info[0],
            'exact_mass': float(info[3]),
            'same_formula_keys': same_formula_keys(key, train_formula_order, 16),
            'tight_mass_keys': tight_mass_keys(key, train_mass_keys, train_mass_vals, 8,
                                               exclude_same_formula=True),
        }


n_hardneg = write_rows_chunked(OUT / 'hard_neg_index.parquet', HARDNEG_SCHEMA, hardneg_rows())
log('Wrote hard_neg_index.parquet rows=', n_hardneg)

_safe_groups, safe_formula_order = build_formula_order(safe_keys)
safe_mass_keys, safe_mass_vals = build_mass_pool(safe_keys)
DEV_EVAL_SCHEMA = pa.schema([
    ('canon_key14', pa.string()), ('normalized_smiles', pa.string()),
    ('molecular_formula', pa.string()), ('exact_mass', pa.float64()),
    ('canon_scaf', pa.string()), ('scaffold_group', pa.string()),
    ('candidate_key14s', pa.list_(pa.string())),
    ('same_formula_keys', pa.list_(pa.string())), ('tight_mass_keys', pa.list_(pa.string())),
    ('n_candidates', pa.int64()),
])


def dev_eval_rows():
    for key in sorted(dev_keys):
        info = mol_info[key]
        same = same_formula_keys(key, safe_formula_order, 24)
        tight = tight_mass_keys(key, safe_mass_keys, safe_mass_vals, 24, exclude=set(same))
        combined = (same + tight)[:24]
        yield {
            'canon_key14': key,
            'normalized_smiles': info[4],
            'molecular_formula': info[0],
            'exact_mass': float(info[3]),
            'canon_scaf': info[1],
            'scaffold_group': info[2],
            'candidate_key14s': combined,
            'same_formula_keys': same,
            'tight_mass_keys': tight[:24 - len(same)] if len(same) < 24 else [],
            'n_candidates': int(len(combined)),
        }


n_dev_eval = write_rows_chunked(OUT / 'dev_2k_eval.parquet', DEV_EVAL_SCHEMA, dev_eval_rows())
log('Wrote dev_2k_eval.parquet rows=', n_dev_eval)


# ---------------------------------------------------------------------------
# Balanced selections from pass-1 reservoirs (dev molecules excluded).
# FIOra: [M+H]+/[M-H]- only, cap 6 rows/mol, rounds over molecules ordered
# tims+neg first; inside a molecule tims rows come before non-tims, neg
# before pos. All-adduct: cap 6 rows/(mol,adduct), rounds over
# (mol,adduct) groups ordered non-[M+H]+/tims first, tims rows first inside
# each group. Targets are reached exactly when the capped pool allows.
# ---------------------------------------------------------------------------
def ordered_group_rows(gkey):
    res = group_res.get(gkey)
    if res is None:
        return [], []
    return list(res[0]), list(res[1])


fiora_by_mol = {}
fiora_mols = []
for key in train_mols:
    tims_rows, other_rows = [], []
    for adduct in ('[M-H]-', '[M+H]+'):
        t_rows, o_rows = ordered_group_rows((key, adduct))
        tims_rows.extend((r, adduct) for r in t_rows)
        other_rows.extend((r, adduct) for r in o_rows)
    rows = tims_rows + other_rows
    if rows:
        fiora_by_mol[key] = rows
        fiora_mols.append(key)
sel_rng = random.Random(170001)
fiora_priority = []
for key in fiora_mols:
    flags = mol_flags[key]
    if flags & FLAG_TIMS and flags & FLAG_NEG_MH:
        tier = 0
    elif flags & FLAG_TIMS:
        tier = 1
    elif flags & FLAG_NEG_MH:
        tier = 2
    else:
        tier = 3
    fiora_priority.append((tier, sel_rng.random(), key))
fiora_priority.sort()
fiora_ordered_mols = [key for _tier, _rand, key in fiora_priority]

fiora_idx = set()
fiora_keys = set()
for r in range(FIORA_CAP_PER_MOL):
    if len(fiora_idx) >= FIORA_TARGET:
        break
    for key in fiora_ordered_mols:
        if len(fiora_idx) >= FIORA_TARGET:
            break
        rows = fiora_by_mol[key]
        if r < len(rows):
            fiora_idx.add(rows[r][0])
            fiora_keys.add(key)
log(f'FIORA selection rows={len(fiora_idx)} target={FIORA_TARGET} molecules={len(fiora_keys)} '
    f'eligible_molecules={len(fiora_mols)} cap_per_mol={FIORA_CAP_PER_MOL}')

alladduct_groups = []
alladduct_by_group = {}
for key in train_mols:
    for adduct in MAIN_ADDUCTS:
        t_rows, o_rows = ordered_group_rows((key, adduct))
        rows = [(r, adduct) for r in (t_rows + o_rows)]
        if rows:
            gkey = (key, adduct)
            alladduct_by_group[gkey] = rows
            has_tims = bool(t_rows)
            if adduct != '[M+H]+' and has_tims:
                tier = 0
            elif adduct != '[M+H]+':
                tier = 1
            elif has_tims:
                tier = 2
            else:
                tier = 3
            alladduct_groups.append((tier, sel_rng.random(), key, adduct))
alladduct_groups.sort()
alladduct_ordered = [(key, adduct) for _tier, _rand, key, adduct in alladduct_groups]

alladduct_idx = set()
alladduct_keys = set()
for r in range(ALLADDUCT_CAP_PER_MOL_ADDUCT):
    if len(alladduct_idx) >= ALLADDUCT_TARGET:
        break
    for gkey in alladduct_ordered:
        if len(alladduct_idx) >= ALLADDUCT_TARGET:
            break
        rows = alladduct_by_group[gkey]
        if r < len(rows):
            alladduct_idx.add(rows[r][0])
            alladduct_keys.add(gkey[0])
log(f'ALLADDUCT selection rows={len(alladduct_idx)} target={ALLADDUCT_TARGET} '
    f'molecules={len(alladduct_keys)} groups={len(alladduct_ordered)} '
    f'cap_per_mol_adduct={ALLADDUCT_CAP_PER_MOL_ADDUCT}')


# ---------------------------------------------------------------------------
# Pass 2 (the only peak pass): keep dev rows (all of them) plus selected
# train rows, compress to Top-64, stream-write the three shards.
# ---------------------------------------------------------------------------
peak_mz_col = next((c for c in ('ms2_mzs', 'mzs', 'ms2_mz', 'mz_array') if c in schema_names), None)
peak_it_col = next((c for c in ('ms2_normalized_intensities', 'intensities', 'normalized_intensities',
                                'ms2_intensities') if c in schema_names), None)
assert peak_mz_col and peak_it_col, f'Peak columns not found in train schema {schema_names}'
pass2_cols = list(dict.fromkeys(meta_cols + [peak_mz_col, peak_it_col]))
log('Pass2 peak cols=', peak_mz_col, peak_it_col)

SHARD_SCHEMA = pa.schema([
    ('row_idx', pa.int64()), ('canon_key14', pa.string()), ('canon_scaf', pa.string()),
    ('scaffold_group', pa.string()), ('normalized_smiles', pa.string()),
    ('molecular_formula', pa.string()), ('exact_mass', pa.float64()),
    ('adduct', pa.string()), ('ionization_mode', pa.string()), ('instrument_type', pa.string()),
    ('ingest_lib', pa.string()), ('precursor_mz', pa.float64()),
    ('collision_energy_ev_f64', pa.float64()), ('collision_energy_raw', pa.string()),
    ('num_peaks_orig', pa.int64()), ('n_peaks_top64', pa.int64()),
    ('ms2_mzs_top64', pa.list_(pa.float32())), ('ms2_ints_top64', pa.list_(pa.float32())),
])
SHARD_NAMES = [f.name for f in SHARD_SCHEMA]
SHARD_FILES = {
    'fiora': 'fiora_train_400k.parquet',
    'alladduct': 'alladduct_train_600k.parquet',
    'dev': 'dev_2k.parquet',
}
writers = {name: pq.ParquetWriter(OUT / fname, SHARD_SCHEMA, compression='zstd', use_dictionary=True)
           for name, fname in SHARD_FILES.items()}
buffers = {name: {col: [] for col in SHARD_NAMES} for name in SHARD_FILES}
split_stats = {name: {'rows': 0, 'adduct': Counter(), 'tims': 0} for name in SHARD_FILES}
dev_keys_seen = set()


def flush_shard(name):
    buf = buffers[name]
    if not buf['row_idx']:
        return
    table = pa.Table.from_arrays(
        [pa.array(buf[col], type=SHARD_SCHEMA.field(col).type) for col in SHARD_NAMES], schema=SHARD_SCHEMA)
    writers[name].write_table(table)
    for col in SHARD_NAMES:
        buf[col] = []


def parse_ce(value):
    if isinstance(value, (list, tuple)):
        vals = []
        for x in value:
            try:
                fx = float(x)
                if math.isfinite(fx):
                    vals.append(fx)
            except (TypeError, ValueError):
                pass
        return float(sum(vals) / len(vals)) if vals else float('nan')
    if value is None:
        return float('nan')
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')


def ce_raw_str(value):
    if value is None:
        return ''
    if isinstance(value, float) and math.isnan(value):
        return ''
    return str(value)


rows_pass2 = 0
batch_no = 0
for batch in pf.iter_batches(batch_size=32768, columns=pass2_cols):
    n = batch.num_rows
    smiles_list = _col_values(batch, 'normalized_smiles')
    formula_list = _col_values(batch, 'molecular_formula')
    adduct_list = _col_values(batch, 'adduct')
    mode_list = _col_values(batch, 'ionization_mode')
    instr_list = _col_values(batch, 'instrument_type')
    ingest_list = _col_values(batch, 'ingest_lib')
    prec_list = _col_values(batch, 'precursor_mz')
    ce_list = _col_values(batch, 'collision_energy_ev')
    mz_list = _col_values(batch, peak_mz_col)
    it_list = _col_values(batch, peak_it_col)
    for i in range(n):
        row_idx = rows_pass2 + i
        is_dev = False
        in_fiora = row_idx in fiora_idx
        in_alladduct = row_idx in alladduct_idx
        if not (in_fiora or in_alladduct):
            # Dev membership needs the molecule key; resolve via the cache.
            ik_peek, _g, _m, _f = cached_structure(smiles_list[i])
            if ik_peek is not None and ik_peek in dev_keys:
                is_dev = True
            else:
                continue
        else:
            ik_peek, _g, _m, _f = cached_structure(smiles_list[i])
            if ik_peek is None:
                continue
            if ik_peek in dev_keys:
                is_dev = True
        ik14, generic, mass, rd_formula = ik_peek, _g, _m, _f
        info = mol_info.get(ik14)
        if info is None:
            # Held/invalid rows are never selected; this is only a guard.
            continue
        group = info[2]
        adduct = canon_adduct(adduct_list[i])
        mzs64, ints64, n_orig, n_kept = compress_top64(mz_list[i], it_list[i])
        try:
            precursor = float(prec_list[i])
        except (TypeError, ValueError):
            precursor = float('nan')
        record = [
            int(row_idx), ik14, info[1], group, str(smiles_list[i]),
            info[0] or rd_formula, float(mass), adduct,
            str(mode_list[i] or ''), str(instr_list[i] or ''), str(ingest_list[i] or ''),
            precursor, parse_ce(ce_list[i]), ce_raw_str(ce_list[i]),
            int(n_orig), int(n_kept), mzs64, ints64,
        ]
        targets = []
        if is_dev:
            targets.append('dev')
            dev_keys_seen.add(ik14)
        if in_fiora:
            targets.append('fiora')
        if in_alladduct:
            targets.append('alladduct')
        tims = is_timstof(instr_list[i])
        for name in targets:
            buf = buffers[name]
            for col, val in zip(SHARD_NAMES, record):
                buf[col].append(val)
            stats = split_stats[name]
            stats['rows'] += 1
            stats['adduct'][adduct] += 1
            if tims:
                stats['tims'] += 1
            if len(buf['row_idx']) >= 8192:
                flush_shard(name)
    rows_pass2 += n
    batch_no += 1
    if batch_no % 10 == 0:
        log(f'Pass2 batch={batch_no} rows={rows_pass2} '
            f"fiora={split_stats['fiora']['rows']} alladduct={split_stats['alladduct']['rows']} "
            f"dev={split_stats['dev']['rows']}")
for name in SHARD_FILES:
    flush_shard(name)
    writers[name].close()
assert rows_pass2 == rows_total, (rows_pass2, rows_total)
assert split_stats['fiora']['rows'] == len(fiora_idx), (split_stats['fiora']['rows'], len(fiora_idx))
assert split_stats['alladduct']['rows'] == len(alladduct_idx), (
    split_stats['alladduct']['rows'], len(alladduct_idx))
assert dev_keys_seen == dev_keys, (len(dev_keys_seen), len(dev_keys))
log('Pass2 done:', {name: split_stats[name]['rows'] for name in SHARD_FILES})


# ---------------------------------------------------------------------------
# Leak assertions + manifest. train_* are the molecules actually present in
# the train shards; dev_* are the reserved validation molecules.
# ---------------------------------------------------------------------------
train_keys = fiora_keys | alladduct_keys
train_scafs = {mol_info[k][1] for k in train_keys if mol_info[k][1]}
train_groups = {mol_info[k][2] for k in train_keys}
dev_scafs = {mol_info[k][1] for k in dev_keys if mol_info[k][1]}
dev_group_set = {mol_info[k][2] for k in dev_keys}
held_keys = HELD_KEYS
held_scafs = HELD_SCAFFOLDS
held_groups = HELD_GROUPS
assert len(train_keys & held_keys) == 0
assert len(train_scafs & held_scafs) == 0
assert len(train_keys & dev_keys) == 0
assert len(train_scafs & dev_scafs) == 0
assert len(train_groups & held_groups) == 0
assert len(dev_group_set & held_groups) == 0
log('Leak assertions passed: train/dev/held keys and scaffolds are disjoint')

output_files = [
    'eval_391_bundle.parquet', 'safe_mol_catalog.parquet', 'hard_neg_index.parquet',
    'dev_2k_eval.parquet', 'fiora_train_400k.parquet', 'alladduct_train_600k.parquet',
    'dev_2k.parquet',
]
manifest = {
    'status': 'LEAKFREE_SHARDS_BUILT',
    'slug': SLUG,
    'rdkit_version': rdkit.__version__,
    'train_parquet': str(train_path),
    'train_rows_total': int(rows_total),
    'train_rows_excluded_held_key_or_scaffold': int(excluded_held_rows),
    'train_rows_invalid_structure': int(invalid_rows),
    'unique_normalized_smiles_cached': int(len(_STRUCT_CACHE)),
    'unique_safe_molecules': int(len(mol_info)),
    'unique_train_molecules': int(len(train_mols)),
    'held': {
        'panel_molecules': {p: int(len(t)) for p, t in panel_truths.items()},
        'records': int(len(HELD_RECORDS)),
        'unique_keys': int(len(held_keys)),
        'unique_generic_scaffolds': int(len(held_scafs)),
        'unique_scaffold_groups': int(len(held_groups)),
    },
    'dev_2k': {
        'target_molecules': int(DEV_TARGET),
        'molecules': int(len(dev_keys)),
        'scaffold_groups': int(len(dev_group_set)),
        'rows': int(split_stats['dev']['rows']),
        'adduct_rows': {k: int(v) for k, v in sorted(split_stats['dev']['adduct'].items())},
        'timsTOF_rows': int(split_stats['dev']['tims']),
        'bucket_molecules': {k: int(v) for k, v in sorted(dev_bucket_mols.items())},
    },
    'splits': {
        'fiora_train_400k': {
            'file': SHARD_FILES['fiora'],
            'target_rows': int(FIORA_TARGET),
            'rows': int(split_stats['fiora']['rows']),
            'molecules': int(len(fiora_keys)),
            'cap_per_molecule': int(FIORA_CAP_PER_MOL),
            'adducts': ['[M+H]+', '[M-H]-'],
            'adduct_rows': {k: int(v) for k, v in sorted(split_stats['fiora']['adduct'].items())},
            'timsTOF_rows': int(split_stats['fiora']['tims']),
        },
        'alladduct_train_600k': {
            'file': SHARD_FILES['alladduct'],
            'target_rows': int(ALLADDUCT_TARGET),
            'rows': int(split_stats['alladduct']['rows']),
            'molecules': int(len(alladduct_keys)),
            'cap_per_molecule_adduct': int(ALLADDUCT_CAP_PER_MOL_ADDUCT),
            'adduct_rows': {k: int(v) for k, v in sorted(split_stats['alladduct']['adduct'].items())},
            'timsTOF_rows': int(split_stats['alladduct']['tims']),
        },
    },
    'assertions': {
        'train_keys_intersect_held_keys': int(len(train_keys & held_keys)),
        'train_scafs_intersect_held_scafs': int(len(train_scafs & held_scafs)),
        'train_keys_intersect_dev_keys': int(len(train_keys & dev_keys)),
        'train_scafs_intersect_dev_scafs': int(len(train_scafs & dev_scafs)),
        'train_groups_intersect_held_groups': int(len(train_groups & held_groups)),
        'dev_groups_intersect_held_groups': int(len(dev_group_set & held_groups)),
    },
    'peak_compression': {
        'top_k': 64,
        'order': 'intensity_descending_ties_mz_ascending',
        'normalization': 'divide_by_max_after_top64_selection',
        'dtypes': {'ms2_mzs_top64': 'float32 list', 'ms2_ints_top64': 'float32 list'},
    },
    'reservoir_cap_per_mol_adduct_per_instrument_class': int(RESERVOIR_CAP),
    'eval_391': {
        'molecules_by_panel': {p: int(eval_mols[p]) for p in PANEL_EXPECTED},
        'rows': int(eval_table.num_rows),
        'candidate_source': 'submission_pre_strat.csv Top-25 (final c2 slate also stored)',
        'c2a_eligible_definition': 'molecule not in c2a_real_audit.json fired/protected set',
        'replay_dirs': {
            'wave151_held': str(replay_held['dir']),
            'wave157_external': str(replay_external['dir']),
        },
    },
    'catalogs': {
        'safe_mol_catalog_rows': int(n_catalog),
        'hard_neg_index_rows': int(n_hardneg),
        'hard_neg_same_formula_limit': 16,
        'hard_neg_tight_mass_limit': 8,
        'tight_mass_ppm': 10.0,
        'dev_2k_eval_rows': int(n_dev_eval),
        'dev_2k_eval_candidate_limit': 24,
    },
    'outputs': {},
}
for name in output_files:
    path = OUT / name
    manifest['outputs'][name] = {'bytes': int(path.stat().st_size), 'sha256': file_digest(path)}
(OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + chr(10))
log('Wrote manifest.json')
print(json.dumps({
    'status': manifest['status'],
    'train_rows': int(rows_total),
    'safe_molecules': int(len(mol_info)),
    'dev_molecules': int(len(dev_keys)),
    'fiora_rows': int(split_stats['fiora']['rows']),
    'alladduct_rows': int(split_stats['alladduct']['rows']),
    'dev_rows': int(split_stats['dev']['rows']),
}, sort_keys=True), flush=True)
'''


def build(out_dir, owner='zhuating'):
    """Write run.py + kernel-metadata.json for the Wave170 leak-free shards."""
    out_dir = Path(out_dir)
    source = RUNNER.lstrip()
    compile(source, SLUG, 'exec')
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / 'run.py').write_text(source)
    meta = dict(
        id=f'{owner}/{SLUG}',
        title=SLUG,
        code_file='run.py',
        language='python',
        kernel_type='script',
        is_private=True,
        enable_gpu=False,
        enable_tpu=False,
        enable_internet=False,
        docker_image=CPU_IMAGE,
        competition_sources=list(COMPETITION_SOURCES),
        dataset_sources=list(DATASET_SOURCES),
        kernel_sources=list(KERNEL_SOURCES),
    )
    (out_dir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(source.encode()).hexdigest(), out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, dest='out_dir')
    parser.add_argument('--owner', default='zhuating')
    args = parser.parse_args()
    build(args.out_dir, owner=args.owner)
