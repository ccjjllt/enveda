"""Check whether unfragmented MS/MS precursor isotopes can improve formula ordering."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from build_0531_held_input import COMPACT, PANEL_SOURCES
from build_e217_paired_scan_cpu import EXTERNAL_PANELS, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave153-precursor-isotope-probe'
RUNNER = '''
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel, = (path for path in INPUT.rglob('rdkit-2026.3.3-*.whl') if tag in path.name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

assert rdBase.rdkitVersion == '2026.03.3'
RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
PERIODIC = Chem.GetPeriodicTable()
exec(HELPERS, globals())


@lru_cache(maxsize=30000)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    dig, group = official_digest_and_scaf(smiles)
    explicit = Chem.AddHs(mol)
    isotope1 = unique2 = isotope2 = 0.
    for atomic in [a.GetAtomicNum() for a in explicit.GetAtoms()] + [1]:
        mono = PERIODIC.GetMostCommonIsotope(atomic)
        abundance = PERIODIC.GetAbundanceForIsotope(atomic, mono)
        if abundance <= 0:
            return None
        first = PERIODIC.GetAbundanceForIsotope(atomic, mono + 1) / abundance
        unique2 += isotope1 * first
        isotope1 += first
        isotope2 += PERIODIC.GetAbundanceForIsotope(atomic, mono + 2) / abundance
    return (dig, group, rdMolDescriptors.CalcMolFormula(mol), isotope1, isotope2 + unique2)


REAL = (1.003, 2.001)
SHIFTS = (-.217, -.133, .149, .236)
CHANNELS = (REAL, *((REAL[0] + offset, REAL[1] + offset) for offset in SHIFTS))


def probe(row):
    precursor = float(row.precursor_mz)
    if not math.isfinite(precursor) or precursor <= 0:
        return None
    x = np.asarray(row.ms2_mzs, dtype=float)
    y = np.asarray(row.ms2_normalized_intensities, dtype=float)
    clean = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[clean], y[clean]
    if not len(x):
        return None
    near = np.flatnonzero(abs(x - precursor) <= max(.007, precursor * 12.e-6))
    if not len(near):
        return None
    anchor = near[np.argmax(y[near])]
    if y[anchor] < .01 * np.max(y):
        return None
    relative = x - x[anchor]
    signals = []
    for center1, center2 in CHANNELS:
        ratios = []
        for center, width in ((center1, .008), (center2, .014)):
            signal = y[abs(relative - center) <= width]
            ratio = float(signal.sum() / y[anchor])
            ratios.append(ratio if .002 <= ratio <= 2. else None)
        signals.append(ratios)
    return signals


def summarize_group(panel, query):
    counts, by_instrument = Counter(), {}
    groups, needed = {}, set()
    for mid, rows in query.groupby('molecule_id', sort=False):
        pins, channels = [], [[[], []] for _ in CHANNELS]
        seen = set()
        for row in rows.itertuples(index=False):
            if str(row.adduct) != '[M+H]+' or str(row.ionization_mode).lower() != 'positive':
                continue
            pin = peak_signature(row.precursor_mz, row.ms2_mzs, row.ms2_normalized_intensities)
            if pin is None or pin in seen:
                continue
            seen.add(pin)
            pins.append(pin)
            instrument = str(row.instrument_type or 'unknown').lower()
            c = by_instrument.setdefault(instrument, Counter())
            c['spectra'] += 1
            signals = probe(row)
            if signals is None:
                continue
            c['precursor'] += 1
            for index, (first, second) in enumerate(signals):
                c[f'channel_{index}_m1'] += first is not None
                c[f'channel_{index}_m2'] += second is not None
                if first is not None:
                    channels[index][0].append(first)
                if second is not None:
                    channels[index][1].append(second)
        needed.update(pins)
        groups[str(mid)] = dict(panel=panel, pins=pins, channels=channels)
        counts['cases'] += 1
        counts['protonated_cases'] += bool(pins)
        for i, (first, second) in enumerate(channels):
            counts[f'channel_{i}_m1_cases'] += bool(first)
            counts[f'channel_{i}_m2_cases'] += bool(second)
            counts[f'channel_{i}_m1_repeat_cases'] += len(first) >= 2
    return groups, needed, dict(cases=counts, instruments=by_instrument)


def rr(rank):
    return 1. / rank if rank else 0.


def evaluate(rows, fit, channel):
    base, after, corrected, impaired, actions = [], [], 0, 0, 0
    fit_counts, scales, correlations = [], [], []
    for i in range(2):
        training = [r for r in fit if r['channels'][channel][i] and r['gold'][3+i] > 0]
        fit_counts.append(len(training))
        scales.append(float(np.median([np.median(r['channels'][channel][i]) / r['gold'][3+i] for r in training]))
                      if len(training) >= 8 else None)
        measured = [r for r in rows if r['channels'][channel][i]]
        corr = (spearmanr([np.median(r['channels'][channel][i]) for r in measured],
                          [r['gold'][3+i] for r in measured]).statistic if len(measured) >= 8 else None)
        correlations.append(float(corr) if corr is not None and math.isfinite(corr) else None)
    for r in rows:
        slate = r['candidates']
        gold = r['gold']
        rank = next((j for j, c in enumerate(slate, 1) if c and c[0] == gold[0]), 0)
        features = [(i, np.median(values)/scales[i]) for i, values in enumerate(r['channels'][channel])
                    if scales[i] is not None and values]
        updated = rank
        if features and slate[0]:
            def error(candidate):
                return float(np.mean([abs(math.log(ratio/max(candidate[3+i], 1e-6))) for i, ratio in features]))
            leader = slate[0]
            choices = [(error(c), j) for j, c in enumerate(slate[:5]) if c and c[2] != leader[2]]
            if choices:
                candidate, j = min(choices)
                if candidate + math.log(1.5) < error(leader):
                    actions += 1
                    updated = 1 if rank == j + 1 else j + 1 if rank == 1 else rank
                    corrected += updated == 1
                    impaired += rank == 1
        after.append(rr(updated))
        base.append(rr(rank))
    observed = [sum(bool(r['channels'][channel][i]) for r in rows) for i in range(2)]
    return dict(cases=len(rows), observed=observed, fit_cases=fit_counts, scales=scales,
                abundance_correlations=correlations, mrr25_base=float(np.mean(base)), delta=float(np.mean(np.subtract(after, base))),
                swaps=actions, top1_fixed=corrected, top1_lost=impaired)


panels, census, stocks, wanted = {}, {}, {}, set()
for panel, mount in PANEL_MOUNTS.items():
    path = find_file(mount, 'effective_query_spectra.parquet')
    query = pd.read_parquet(path)
    panels[panel], pins, census[panel] = summarize_group(panel, query)
    if panel.startswith('e180'):
        wanted.update(pins)
        stock = pd.read_csv(path.with_name('koushik_stock.csv'), dtype=str, keep_default_na=False)
        stocks[panel] = {mid: [structure(s) for s in answer.split(';')][:25]
                         for mid, answer in stock.itertuples(index=False, name=None)}

payload = json.dumps(census, sort_keys=True, separators=(',', ':')).encode()
(OUT / 'precursor_isotope_census.json').write_bytes(payload)
pin = hashlib.sha256(payload).hexdigest()
print('Blind isotope availability', pin, json.dumps(census), flush=True)

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
matches = {}
columns = ['adduct', 'mode', 'precursor_mz', 'mzs', 'intensities', 'smiles']
for batch in pq.ParquetFile(compact).iter_batches(batch_size=8192, columns=columns):
    for adduct, mode, precursor, mz, intensity, smi in zip(*(c.to_pylist() for c in batch.columns)):
        if adduct == '[M+H]+' and mode == 'positive':
            key = peak_signature(precursor, mz, intensity)
            if key in wanted:
                record = structure(smi)
                if record is not None:
                    matches.setdefault(key, set()).add(record)

for panel, stock in stocks.items():
    assert set(panels[panel]) == set(stock)
    for mid, query in panels[panel].items():
        consensus = set.intersection(*(matches.get(pin, set()) for pin in query['pins']))
        assert len(consensus) == 1
        query.update(gold=next(iter(consensus)), candidates=stock[mid])

results = {}
for test, fit in (('e180121','e18096'), ('e18096','e180121')):
    rows = list(panels[test].values())
    blocked_keys = {r['gold'][0] for r in rows}
    blocked_groups = {r['gold'][1] for r in rows}
    calibration = [r for r in panels[fit].values() if r['gold'][0] not in blocked_keys
                   and r['gold'][1] not in blocked_groups]
    results[test] = {'real': evaluate(rows, calibration, 0),
                     'shifted': [evaluate(rows, calibration, i) for i in range(1, len(CHANNELS))]}
report = dict(status='SCORED', competition_submission=False, census_sha256=pin,
              offsets=CHANNELS, census=census, frozen_control='koushik_stock.csv', cross_panel=results)
(OUT / 'precursor_isotope_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\\n')
print(json.dumps(report['cross_panel']), flush=True)
'''


def build(out):
    panel_sources = {**PANEL_SOURCES, **EXTERNAL_PANELS}
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)), pick_functions(
        PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature'))))
    panels = {p: ref.split('/')[1] for p, ref in panel_sources.items()}
    payload = f'HELPERS = {helpers!r}\nPANEL_MOUNTS = {panels!r}\n' + RUNNER
    compile(payload, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(payload)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', COMPACT],
                kernel_sources=list(panel_sources.values()))
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(payload.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(**vars(parser.parse_args()))
