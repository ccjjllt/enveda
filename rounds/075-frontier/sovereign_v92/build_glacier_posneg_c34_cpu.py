"""Blindly compare published base and all-polarity GLACIER on C34 candidates."""

import base64
import hashlib
import json
import zlib
from argparse import ArgumentParser
from pathlib import Path

from build_e217_paired_scan_cpu import RUNNER as PAIR_RUNNER, pick_functions
from build_negative_c34_complement_cpu import ARCHIVE_SOURCE, literals
from build_negative_ion_odds_cpu import PANEL, RUNNER as ODDS_RUNNER
from build_negative_pubchem_window_audit import FROZEN_SHA, FROZEN_SOURCE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave24-glacier-posneg-c34-cpu'
MODEL = 'hukumjailer/casmi26-glacier-posneg-fold1/1'
BASE_SHA = '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'


FORWARD = r'''
import glob
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import warnings
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)
exec(AUTHOR_SETUP, globals())
gl_pkg, gl = setup_glacier_env()
from ms_pred.glacier import dataset as gl_ds, joint_model as gl_jm

device = torch.device('cpu')
request, destination = map(Path, sys.argv[1:3])
rows = json.loads(request.read_bytes())
checkpoints = {'base': Path(gl_pkg, 'ckpt', 'glacier.pt'), 'posneg': find_input('glacier_posneg_fold1.pt')}
hashes = {}
for name, path in checkpoints.items():
    with path.open('rb') as handle:
        hashes[name] = hashlib.file_digest(handle, 'sha256').hexdigest()
assert hashes['base'] == BASE_SHA


def prepare_query(scan):
    ce = gl.ce_bucket(gl.spectrum_ce(scan))
    ce = float(ce) if np.isfinite(ce) else 30.0
    instrument = gl.instr_token(scan)
    mz, it = np.asarray(scan['mz'], dtype=float), np.asarray(scan['it'], dtype=float)
    keep = (mz > 0) & (mz <= scan['prec'] + 2.) & (it > 0.0)
    if not keep.any():
        return None
    mz, it = mz[keep], it[keep]
    qm, qi = gl.prep_query(mz, it, gl.FLOOR, gl.TOPK, gl.POWER, gl.ENTW)
    sm, si = gl.prep_query(mz + .073, it, gl.FLOOR, gl.TOPK, gl.POWER, gl.ENTW)
    if not len(qm):
        return None
    return (scan['adduct'], instrument, ce, scan['prec'], (qm, qi), (sm, si))


for row in rows:
    row['prepared'] = [query for scan in row['scans'] if (query := prepare_query(scan)) is not None]
    for candidate in row['candidates'][:8]:
        try:
            candidate['canonical'] = gl.canon(candidate['canonical'])
        except (RuntimeError, ValueError):
            candidate['canonical'] = None


def choose_donor(row, control):
    adduct, instrument, ce, prec = control[:4]
    available = [(abs(other[3] - prec), abs(other[2] - ce), peer['mid'], idx, other[4])
                 for peer in rows if peer['mid'] != row['mid']
                 for idx, other in enumerate(peer['prepared'])
                 if other[:2] == (adduct, instrument) and abs(other[3] - prec) <= .01 * prec]
    return min(available, key=lambda item: item[:4])[-1] if available else None


@torch.inference_mode()
def predict(model, jobs):
    featurizer = gl.Featurizer(model, cache=512)
    collate = gl_ds.IntenDataset.collate_fn
    cache = {}
    failures = 0
    for first in range(0, len(jobs), 12):
        usable, items = [], []
        for job in jobs[first:first+12]:
            smiles, adduct, instrument, ce = job
            try:
                features = featurizer.item(smiles, adduct, ce, instrument)
            except (RuntimeError, ValueError, KeyError, AssertionError):
                failures += 1
                continue
            if features is None:
                failures += 1
                continue
            usable.append(job)
            items.append(features)
        if not items:
            continue
        batch = gl._batch_to_device(collate(items), device)
        prediction = model.forward(
            batch['graphormer_input'], batch['num_atoms'], batch['adducts'], batch['collision_engs'],
            root_form_vecs=batch['root_form_vecs'], masses=batch['masses'],
            adduct_mass_shifts=batch['adduct_mass_shifts'], atom_form_vecs=batch['atom_form_vecs'],
            adj_matrices=batch['adj_matrices'], atom_hs=batch['atom_hs'], total_hs=batch['total_hs'],
            instruments=batch['instruments'] if model.embed_instrument else None,
            include_magma=False, is_decoy=True)
        raw = model._assemble_spec_frag(prediction, batch['adduct_mass_shifts'])['spec']
        for job, spectrum in zip(usable, raw, strict=True):
            pm, pi = gl.post(spectrum.float().cpu().numpy())
            if len(pm):
                cache[job] = gl.prep_query(pm.astype(float), pi.astype(float), gl.FLOOR, gl.TOPK, gl.POWER, gl.ENTW)
        if first % 120 == 0:
            print('[glacier-posneg-forward]', first, len(jobs), len(cache), flush=True)
    return cache, failures


jobs = sorted({(candidate['canonical'], *scan[:3]) for row in rows for candidate in row['candidates'][:8]
               for scan in row['prepared'] if candidate['canonical']})
assert jobs, 'No usable native GLACIER conditions'
for row in rows:
    row['donors'] = [choose_donor(row, scan) for scan in row['prepared']]
scores, coverage = {}, {}
for name, path in checkpoints.items():
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    hyper = {key: value for key, value in checkpoint['hyper_parameters'].items() if not str(key).startswith('_')}
    model = gl_jm.JointModel(**hyper).to(device)
    gl._align_onehot_tables(checkpoint['state_dict'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    cache, failures = predict(model.eval(), jobs)
    assert cache, f'{name} returned no finite simulated spectra'
    coverage[name] = dict(jobs=len(jobs), predictions=len(cache), featurization_failures=failures)
    scores[name] = {}
    for row in rows:
        score = {}
        for candidate in row['candidates'][:8]:
            sim = {mode: [] for mode in ('true', 'shift', 'wrong', 'paired_true')}
            for scan, donor in zip(row['prepared'], row['donors'], strict=True):
                predicted = cache.get((candidate['canonical'], *scan[:3]))
                if predicted is None:
                    continue
                query_true, shifted = scan[4:6]
                modes = (('true', query_true), ('shift', shifted), ('wrong', donor),
                         ('paired_true', query_true if donor is not None else None))
                for mode, spectrum in modes:
                    if spectrum is not None and len(spectrum[0]):
                        value = gl.entropy_sim(*spectrum, *predicted, gl.TOL, gl.PPM)
                        if np.isfinite(value):
                            sim[mode].append(float(value))
            score[candidate['id']] = {mode: float(np.mean(values)) if values else None for mode, values in sim.items()}
        scores[name][row['mid']] = score
    del model, checkpoint, cache
paired_count = sum(any(donor is not None for donor in row['donors']) for row in rows)
destination.write_text(json.dumps(dict(scores=scores, coverage=coverage, checkpoints=hashes,
                                      paired_wrong_queries=paired_count), allow_nan=False))
'''


RUNNER = r'''
from collections import Counter

native_bytes = zlib.decompress(base64.b64decode(NATIVE_ARCHIVE))
assert hashlib.sha256(native_bytes).hexdigest() == NATIVE_INPUT_PIN
c34 = json.loads(native_bytes)['lists']
wave_path = find_file(WAVE18_MOUNT, 'negative_ion_odds_frozen.json')
wave_bytes = wave_path.read_bytes()
assert hashlib.sha256(wave_bytes).hexdigest() == WAVE18_SHA
assert set(c34) == {row['mid'] for row in json.loads(wave_bytes)}


def candidates(authored):
    result, seen = [], set()
    for smiles, logit in zip(authored['pc'], authored['pc_fz'], strict=True):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        try:
            key, _ = official_digest_and_scaf(smiles)
        except (RuntimeError, ValueError):
            continue
        if key not in seen:
            canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
            result.append(dict(id=key, canonical=canonical, formula=CalcMolFormula(mol), c34=float(logit)))
            seen.add(key)
    return result


query_path = find_file(PANEL_MOUNT, 'pipeline_queries.parquet')
queries = pd.read_parquet(query_path)
rows, adduct_counts = [], Counter()
for mid, group in queries.groupby('molecule_id', sort=False):
    mid = str(mid)
    if mid not in c34:
        continue
    scans = []
    for rec in group.to_dict('records'):
        adduct = ADDUCT_MAP.get(str(rec['adduct']).strip())
        if adduct is None or not adduct.endswith('-'):
            continue
        ce = rec.get('collision_energy_ev')
        scans.append(dict(mz=list(rec['ms2_mzs']), it=list(rec['ms2_normalized_intensities']),
                          instrument=str(rec['instrument_type']), prec=float(rec['precursor_mz']),
                          adduct=adduct, ce_ev=list(ce) if ce is not None else [],
                          ce_orig=str(rec['collision_energy_orig']), ce_units=str(rec['collision_energy_orig_units'])))
        adduct_counts[adduct] += 1
    rows.append(dict(mid=mid, candidates=candidates(c34[mid]), scans=scans[:4]))
assert len(rows) == len(c34) == 47
request = Path('/tmp/enveda_native_negative_glacier_request.json')
request.write_text(json.dumps(rows, allow_nan=False))
worker = Path('/tmp/enveda_native_negative_glacier_worker.py')
worker.write_text(FORWARD)
raw_score = OUT / 'glacier_negative_forward_scores.json'
subprocess.run([sys.executable, str(worker), str(request), str(raw_score)], check=True, timeout=7200)
predictions = json.loads(raw_score.read_bytes())


def reorder(row, model, mode, same_formula=False, limit=5):
    slate = row['candidates']
    ranked = [c['id'] for c in slate]
    groups = defaultdict(list)
    for i, candidate in enumerate(slate[:limit]):
        groups[candidate['formula'] if same_formula else 'all'].append(i)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        selected = [slate[i] for i in indices]
        keys = [item['id'] for item in selected]
        base = predictions['scores']['base'][row['mid']]
        fine = predictions['scores']['posneg'][row['mid']]
        if any(base[key]['true'] is None or fine[key]['true'] is None for key in keys):
            continue
        scores = predictions['scores'][model][row['mid']]
        values = [scores[key][mode] for key in keys]
        if any(value is None for value in values):
            continue
        values = np.asarray(values, dtype=float)
        scale = max(.02, float(values.std()))
        fused = np.asarray([item['c34'] for item in selected]) + .35 * (values - values.mean()) / scale
        for slot, winner in zip(indices, np.argsort(-fused, kind='stable'), strict=True):
            ranked[slot] = keys[winner]
    return ranked


for row in rows:
    row['slates'] = {'c34': [c['id'] for c in row['candidates']]}
    for tag, condition, limit in (('same8', True, 8), ('top5', False, 5)):
        for model, mode in (('base', 'true'), ('posneg', 'true'), ('posneg', 'shift'),
                            ('posneg', 'wrong'), ('posneg', 'paired_true')):
            row['slates'][f'{model}_{mode}_{tag}'] = reorder(row, model, mode, condition, limit)
sealed = json.dumps({row['mid']: row['slates'] for row in rows}, separators=(',', ':')).encode()
(OUT / 'glacier_negative_slates.json').write_bytes(sealed)
print('[glacier-posneg] sealed', hashlib.sha256(sealed).hexdigest(), flush=True)

labels = pd.read_parquet(find_file(PANEL_MOUNT, 'labels.parquet')).set_index('molecule_id', verify_integrity=True)
for row in rows:
    label = labels.loc[row['mid']]
    key, row['scaffold'] = official_digest_and_scaf(label.truth_smiles)
    row['novel'] = label.scaffold_tier == 'generic_absent_in_enveda'
    row['ranks'] = {name: ordered.index(key) + 1 if key in ordered else 0 for name, ordered in row['slates'].items()}


def summarize(group):
    ranks = {arm: np.asarray([row['ranks'][arm] for row in group]) for arm in group[0]['ranks']}
    rr = {arm: 1. / np.where(rank > 0, rank, np.inf) for arm, rank in ranks.items()}
    _, ids = np.unique([row['scaffold'] for row in group], return_inverse=True)
    sizes = np.bincount(ids)
    resamples = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    result = {}
    for arm, rank in ranks.items():
        delta = rr[arm] - rr['c34']
        sums = np.bincount(ids, weights=delta)
        ci = np.quantile(sums[resamples].sum(axis=1) / sizes[resamples].sum(axis=1), [.025, .975])
        result[arm] = dict(mrr25=float(rr[arm].mean()), delta=float(delta.mean()), ci95=ci.tolist(),
                           top1=int((rank == 1).sum()), top5=int(((rank > 0) & (rank <= 5)).sum()))
    return dict(n=len(group), arms=result)


report = dict(status='SCORED', competition_submission=False, device='cpu',
              c34_ref=ARCHIVE_SOURCE, c34_sha256=C34_SHA, author_source_sha256=AUTHOR_SOURCE_SHA,
              scores_sha256=hashlib.sha256(raw_score.read_bytes()).hexdigest(),
              ranks_sha256=hashlib.sha256(sealed).hexdigest(), checkpoint_ref=MODEL,
              checkpoint_pins=predictions['checkpoints'], coverage=predictions['coverage'],
              paired_wrong_queries=predictions['paired_wrong_queries'],
              adduct_counts=dict(adduct_counts), elapsed_s=time.monotonic() - START,
              results={name: summarize(group) for name, group in
                       {'all': rows, 'novel_scaffold': [r for r in rows if r['novel']]}.items() if group})
(OUT / 'glacier_posneg_c34_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[glacier-posneg] DONE', json.dumps(report['results']['all']), flush=True)
'''


def build(out, source_path, archive):
    source = source_path.read_text()
    author_setup = pick_functions(source, ('find_input', 'setup_glacier_env'))
    adduct_map = literals(source, ('ADDUCT_MAP',))['ADDUCT_MAP']
    worker = f'AUTHOR_SETUP = {author_setup!r}\nBASE_SHA = {BASE_SHA!r}\n' + FORWARD
    compile(worker, 'glacier_forward_worker', 'exec')
    raw = archive.read_bytes()
    selected = {mid: {key: row[key][:25] for key in ('pc', 'pc_fz')} for mid, row in json.loads(raw).items()}
    assert len(selected) == 47
    projection = json.dumps({'lists': selected}, separators=(',', ':'), allow_nan=False).encode()
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',))))
    settings = dict(HELPERS=helpers, FORWARD=worker, AUTHOR_SOURCE_SHA=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                    NATIVE_ARCHIVE=base64.b64encode(zlib.compress(projection, 9)).decode(),
                    NATIVE_INPUT_PIN=hashlib.sha256(projection).hexdigest(), ADDUCT_MAP=adduct_map,
                    WAVE18_MOUNT=FROZEN_SOURCE.split('/')[1], WAVE18_SHA=FROZEN_SHA,
                    PANEL_MOUNT=PANEL.split('/')[1], MODEL=MODEL, ARCHIVE_SOURCE=ARCHIVE_SOURCE,
                    C34_SHA=hashlib.sha256(raw).hexdigest())
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'ahmedberatozer/casmi26-iceberg/1',
                                 'ahmedberatozer/casmi26-glacier/1'], kernel_sources=[PANEL, FROZEN_SOURCE, MODEL])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--source', dest='source_path', type=Path, required=True)
    cli.add_argument('--archive', type=Path, required=True)
    build(**vars(cli.parse_args()))
