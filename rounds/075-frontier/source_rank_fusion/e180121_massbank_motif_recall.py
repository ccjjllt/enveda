"""Package a blind E180121 full-window retrieval assay using curated MassBank motifs."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import deepmet_e180121_reachability as frozen
from casmi2022_c34_formula_reachability import window_rows
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-e180121-massbank-motif'
CATALOG = 'dmitriigluzdov/casmi26-pubchem-popularity-prior/13'
ASSET_SHA = 'cb1823b52ec0aa1840194636c959f66574c0e2f29e68e047c62986fc4a68091b'
ASSET_URL = ('https://raw.githubusercontent.com/vdhooftcompmet/MS2LDA/'
             '68cdb2d5322088d2f3129024e5b646f7fb870b04/MS2LDA/MotifDB/'
             'Motifset%20Massbank%20library%20derived%20Mass2Motifs.json')
RESULT = 'e180121_massbank_motif_grade.json'
SEAL = 'e180121_massbank_motif_seal.json'
OFFERS = 'e180121_massbank_motif_offers.json'
ARMS = ('mass_only', 'real', 'permuted', 'wrong')
POLICY = (
    'Use the neutral first C34 formula and the nearest-to-40 eV protonated E180121 acquisition per query. '
    'Offer non-stock identities within its measured ±10 ppm from the pinned PubChem tier, delta and growth. '
    'Use six explicit historical human MassBank substructure annotations. For a motif require its strongest '
    'fragment and another distinct fragment among its six strongest features, using ±5 mDa and 2% query '
    'intensity. Give equal weight to activated SMARTS, break score ties by mass error then SMILES, and '
    'offer up to 25 unique candidates from the identical pool in each arm. Compare mass only, a fixed '
    'two-place SMARTS rotation, and the nearest different-molecule spectrum with equal energy and at '
    'most 10 Da precursor gap. Report independent incremental and top-20-protected coverage.'
)
# Only the authors' manual text and measured fragment peaks are read from these six records.
# SMARTS are simple structural interpretations fixed before the held spectra are inspected.
MANUAL = {
    'motif_16': ('quercetin/glycosylated quercetin',
                 '[#8]=c1c([#8])c(-c2[cH][cH]c([#8])c([#8])[cH]2)oc2[cH]c([#8])[cH]c([#8])c12'),
    'motif_20': ('cinnamic/hydroxycinnamic acid', 'c-[CH]=[CH]-[CX3](=[OX1])-[OX2]'),
    'motif_21': ('adenine', '[NX3]-c1ncnc2[nH,n]cnc12'),
    'motif_31': ('Imidazole group linked to a carboxylgroup',
                 '[$([CX3](=[OX1])(-[OX1-,OX2])-[CH2]-c1c[nH,n]c[nH,n]1),'
                 '$([CX3](=[OX1])(-[OX1-,OX2])-[CH2]-c1[nH,n]cc[nH,n]1)]'),
    'motif_33': ('guanine', '[NX3]-c1[nH,n]c(=[OX1])c2[nH,n]cnc2n1'),
    'motif_42': ('kaempferol/glycosylated kaempferol',
                 '[#8]=c1c([#8])c(-c2[cH][cH]c([#8])[cH][cH]2)oc2[cH]c([#8])[cH]c([#8])c12'),
}


def asset(path):
    if path is None:
        raise ValueError('Supply the byte-exact publisher motif file with --motifs')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ASSET_SHA:
        raise ValueError('The publisher motif bytes differ from the pinned Git blob')
    payload = json.loads(raw, parse_constant=lambda _: None)
    selected = {}
    for row in payload['ms2']:
        mid = row['motif_id']
        if mid not in MANUAL:
            continue
        annotation, smarts = MANUAL[mid]
        if (mid in selected or annotation not in row['annotation'] or 'MzCloud' in row['annotation']
                or row['motifset'] != 'Massbank library derived Mass2Motifs'
                or row['ms2accuracy'] != .005):
            raise ValueError(f'Unverified manual record {mid}')
        pairs = [(mass, weight) for mass, weight in zip(row['frag_mz'], row['frag_intens'], strict=True)
                 if mass is not None and weight is not None and weight > 0]
        selected[mid] = (smarts, tuple(mass for mass, _ in sorted(pairs, key=lambda x: (-x[1], x[0]))[:6]))
    if selected.keys() != MANUAL.keys() or any(len(peaks) < 2 for _, peaks in selected.values()):
        raise ValueError('The fixed manual fragment annotations changed')
    return selected


def acquisitions(inputs):
    from collections import Counter, defaultdict

    import pyarrow.parquet as pq

    raw = checked(mounted(inputs, QUERY, 'test.parquet'), QUERY_SHA)
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'precursor_mz',
               'collision_energy_ev', 'collision_energy_orig_units', 'ms2_mzs', 'ms2_normalized_intensities']
    groups, ids, energies = defaultdict(list), set(), Counter()
    for row in pq.read_table(raw, columns=columns).to_pylist():
        energy, = row['collision_energy_ev']
        mz, weights = row['ms2_mzs'], row['ms2_normalized_intensities']
        spectrum_id = row['spectrum_id']
        if (spectrum_id in ids or row['adduct'] != '[M+H]+' or row['instrument_type'] != 'timsTOF'
                or row['collision_energy_orig_units'] != 'eV' or energy not in (20, 40, 60)
                or not PROTON < row['precursor_mz'] < 2000 or not len(mz) == len(weights) >= 4):
            raise ValueError('Unexpected frozen measured acquisition')
        strongest = max((w for w in weights if isfinite(w)), default=0)
        if strongest <= 0:
            raise ValueError('Selected measured spectrum has no positive intensity')
        peaks = [m for m, w in zip(mz, weights, strict=True)
                 if isfinite(m) and isfinite(w) and m > 0 and w >= .02 * strongest]
        ids.add(spectrum_id)
        energies[energy] += 1
        groups[row['molecule_id']].append((energy, spectrum_id, row['precursor_mz'], sorted(peaks)))
    if len(groups) != CASES or len(ids) != SCANS or sum(energies.values()) != SCANS:
        raise ValueError('The original E180121 roster changed')
    return {mid: min(rows, key=lambda row: (abs(row[0] - 40), row[1])) for mid, rows in groups.items()}


def catalog_arrays(inputs, pins):
    import numpy as np

    slug = CATALOG.split('/')[1]
    start = mounted(inputs, CATALOG, 'growth_pc_off.npy').parent
    if slug not in start.parts:
        raise ValueError('Unbound original PubChem dataset')
    arrays = {}
    for name, directory, prefix in (('tier', 'casmi26-pubchem-tier/', 'pc'), ('delta', '', 'delta_pc'),
                                    ('growth', '', 'growth_pc')):
        values = []
        for suffix in ('mass', 'off', 'smiles'):
            relative = f'{directory}{prefix}_{suffix}.npy'
            path = start / relative
            if path.stat().st_size != pins[relative]['bytes']:
                raise ValueError(f'Published byte count differs at {relative}')
            values.append(np.load(checked(path, pins[relative]['sha256']), mmap_mode='r', allow_pickle=False))
        mass, offsets, buffer = values
        if mass.ndim != 1 or offsets.shape != (len(mass) + 1,) or offsets[0] != 0 or offsets[-1] != len(buffer):
            raise ValueError('Unexpected immutable mass-window storage layout')
        arrays[name] = values
    return arrays


def matched_motifs(spectrum, motifs):
    from bisect import bisect_left

    peaks = spectrum[3]
    for name, (_, fragments) in motifs.items():
        matches = set()
        for mass in fragments:
            i = bisect_left(peaks, mass - .005)
            if i < len(peaks) and peaks[i] <= mass + .005:
                matches.add(i)
            elif mass == fragments[0]:
                break
        if len(matches) >= 2:
            yield name


def nominate(arrays, target, formula, patterns, active, excluded, identify):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    seen, rows = set(), []
    evaluated = set().union(*active.values())
    for _, literal in window_rows(arrays, target):
        if literal in seen:
            continue
        seen.add(literal)
        mol = Chem.MolFromSmiles(literal)
        if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
                or CalcMolFormula(mol) != formula):
            continue
        ppm = abs(CalcExactMolWt(mol) - target) / target * 1e6
        if ppm > PPM:
            continue
        present = {name for name in evaluated if mol.HasSubstructMatch(patterns[name])}
        rows.append((ppm, literal, present))

    result = {}
    for arm in ARMS:
        ranked = sorted(rows, key=lambda row: (-len(row[2] & active[arm]), row[0], row[1]))
        offered, occupied = [], set(excluded)
        for _, literal, _ in ranked:
            key = identify(literal)
            if key is not None and key not in occupied:
                offered.append(literal)
                occupied.add(key)
                if len(offered) == BUDGET:
                    break
        result[arm] = offered
    if len({len(rows) for rows in result.values()}) != 1:
        raise ValueError('Proposal widths differ across controls')
    return result, len(rows)


def blind(inputs, out, pins, motifs):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABEL_FILE)):
        raise ValueError('The blind requires the official normalization runtime without held truth')
    RDLogger.DisableLog('rdApp.*')
    acquisitions_by_id = acquisitions(inputs)
    first = read_json(mounted(inputs, BASE, 'pc_lists.json'), C34_SHA)
    stock = read_json(mounted(inputs, BASE, 'e004_candidate_inputs.json'), C41_SHA)['pubchem']
    if not acquisitions_by_id.keys() == first.keys() == stock.keys():
        raise ValueError('Blind input and archived outputs have distinct rosters')
    identify = identity_function()
    arrays = catalog_arrays(inputs, pins)
    patterns = {name: Chem.MolFromSmarts(query) for name, (query, _) in motifs.items()}
    if None in patterns.values():
        raise ValueError('Invalid fixed manual SMARTS')
    names = sorted(motifs)
    permute = {name: names[(i + 2) % len(names)] for i, name in enumerate(names)}
    result = {}
    for mid, scan in sorted(acquisitions_by_id.items()):
        energy, spectrum_id, precursor, _ = scan
        same_energy = [(abs(other[2] - precursor), donor, other)
                       for donor, other in acquisitions_by_id.items()
                       if donor != mid and energy == other[0] and abs(other[2] - precursor) <= 10]
        donor = min(same_energy, default=None)
        molecules = (Chem.MolFromSmiles(literal) for literal in first[mid]['pc'])
        formula = next(CalcMolFormula(mol) for mol in molecules if mol is not None and not Chem.GetFormalCharge(mol))
        original = stock[mid]['pc']
        excluded = set(map(identify, original))
        if len(original) != BUDGET or None in excluded:
            raise ValueError('The frozen pre-experiment stock is invalid')
        real = set(matched_motifs(scan, motifs))
        active = dict(mass_only=set(), real=real, permuted={permute[name] for name in real},
                      wrong=set(matched_motifs(donor[2], motifs)) if donor else set())
        offers, pool = nominate(arrays, precursor - PROTON, formula, patterns, active, excluded, identify)
        result[mid] = dict(spectrum_id=spectrum_id, formula=formula, literal_window=pool, stock=original, offers=offers,
                           donor=donor[1] if donor else None, motifs={arm: sorted(names) for arm, names in active.items()})
    digest = emit(out / OFFERS, result)
    print(emit(out / SEAL, dict(status='sealed', policy=POLICY, source=ASSET_URL, asset_sha256=ASSET_SHA,
                                query_sha256=QUERY_SHA, original_sha256=C41_SHA, candidate_pins=pins,
                                cases=CASES, scopes={'labels_mounted': False, 'competition_submission': False},
                                prediction_sha256=digest)), flush=True)


def score(inputs, out, seal_pin):
    from collections import Counter

    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Use the official competition normalization runtime')
    path = mounted(inputs, f'{OWNER}/{SLUG}/1', SEAL)
    seal = read_json(path, seal_pin)
    rows = read_json(path.with_name(OFFERS), seal['prediction_sha256'])
    labels_path = mounted(inputs, LABELS, LABEL_SEAL)
    labels_seal = read_json(labels_path, LABEL_SEAL_SHA)
    labels = read_json(labels_path.with_name(LABEL_FILE), LABEL_SHA)
    if (seal['policy'] != POLICY or seal['asset_sha256'] != ASSET_SHA or seal['query_sha256'] != QUERY_SHA
            or seal['original_sha256'] != C41_SHA or seal['status'] != 'sealed'
            or seal['scopes'] != {'labels_mounted': False, 'competition_submission': False}
            or labels_seal['status'] != 'sealed' or labels_seal['label_sha256'] != LABEL_SHA
            or labels_seal['query_sha256'] != QUERY_SHA or labels_seal['cases'] != CASES
            or rows.keys() != labels.keys() or len(rows) != CASES):
        raise ValueError('The independent score inputs do not bind the blind experiment')
    identify = identity_function()
    metrics, paired = Counter(), Counter()
    for mid, row in rows.items():
        label = labels[mid]
        truth = identify(label['smiles'])
        key, heavy = label['official_identity']
        if truth != (key, tuple(tuple(part) for part in heavy)):
            raise ValueError('Held identity differs from its official seal')
        stock = [identify(smiles) for smiles in row['stock']]
        metrics['stock_hits'] += truth in stock
        metrics['stock_rr'] += 1 / (stock.index(truth) + 1) if truth in stock else 0
        metrics['real_motif_eligible'] += bool(row['motifs']['real'])
        metrics['paired_wrong'] += row['donor'] is not None
        metrics['total_offer_slots_per_arm'] += len(row['offers']['real'])
        metrics['candidate_window_literals'] += row['literal_window']
        recovered = {}
        for arm in ARMS:
            offers = [identify(smiles) for smiles in row['offers'][arm]]
            if None in offers or len(set(offers)) != len(offers) or set(offers).intersection(stock):
                raise ValueError('A duplicate or existing identity was nominated')
            recovered[arm] = truth in offers
            combined = (stock[:20] + offers + stock[20:])[:BUDGET]
            metrics[f'{arm}_incremental_top25'] += recovered[arm]
            metrics[f'{arm}_retained_plus_added_top25'] += truth in combined
            metrics[f'{arm}_protected_rr'] += 1 / (combined.index(truth) + 1) if truth in combined else 0
        if row['donor'] is not None:
            paired['real_incremental'] += recovered['real']
            paired['wrong_incremental'] += recovered['wrong']
    if metrics['stock_hits'] != 108 or abs(metrics['stock_rr'] / CASES - .7615172706081796) > 1e-12:
        raise ValueError('Cannot reproduce the frozen C41 baseline')
    for key in list(metrics):
        if key.endswith('_rr'):
            metrics[key] /= CASES
    emit(out / RESULT, dict(status='scored', blind_seal=seal_pin, metrics=metrics, paired=paired,
                            competition_submission=False))


def build(args):
    import re

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(frozen, name) for name in ('QUERY', 'BASE', 'LABELS', 'QUERY_SHA', 'LABEL_FILE',
                 'LABEL_SHA', 'LABEL_SEAL', 'LABEL_SEAL_SHA', 'C34_SHA', 'C41_SHA', 'CASES', 'SCANS', 'BUDGET',
                 'PROTON', 'PPM')}
    constants.update({name: globals()[name] for name in ('OWNER', 'SLUG', 'CATALOG', 'ASSET_SHA', 'ASSET_URL',
                                                         'RESULT', 'SEAL', 'OFFERS', 'ARMS', 'POLICY')})
    kernels, datasets = [], [common['WHEEL'] + '/1']
    helpers = (frozen.checked, frozen.mounted, frozen.read_json, frozen.emit)
    if args.phase == 'blind':
        motifs = asset(args.motifs)
        receipt_path = HERE.parents[2] / 'data/references/075-native-dehydration-fixed-rank-2026-11-29.json'
        receipt = json.loads(receipt_path.read_bytes())
        sources = receipt['result']['sources']
        if sources['catalogue'] != CATALOG or len(sources['catalogue_arrays']) != 9:
            raise ValueError('Unexpected pinned catalogue receipt')
        pins = sources['catalogue_arrays']
        helpers += (window_rows, acquisitions, catalog_arrays, matched_motifs, nominate, blind)
        launch = f'blind(inputs, out, {pins!r}, {motifs!r})'
        kernels.extend([frozen.QUERY, frozen.BASE])
        datasets.append(CATALOG)
        slug = SLUG
    else:
        if not args.pin or not re.fullmatch('[a-f0-9]{64}', args.pin):
            raise ValueError('Bind the exact completed blind seal with --pin')
        helpers += (score,)
        launch = f'score(inputs, out, {args.pin!r})'
        kernels.extend([f'{OWNER}/{SLUG}/1', frozen.LABELS])
        slug = SLUG + '-score'
    py = '\n\n'.join(('import json, subprocess, sys\nfrom collections import Counter\nfrom functools import lru_cache\n'
                       'from hashlib import file_digest, sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
                       'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")',
                       common['METRIC_BOOTSTRAP'], '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
                       functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                       *(getsource(fn) for fn in helpers), launch)) + '\n'
    compile(py, slug, 'exec')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run.py').write_text(py)
    meta = dict(id=f'{OWNER}/{slug}', title=slug, language='python', code_file='run.py', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=datasets,
                kernel_sources=kernels, competition_sources=[], docker_image=common['IMAGE'])
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(dict(ref=f'{OWNER}/{slug}/1', runtime_sha256=sha256(py.encode()).hexdigest())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('blind', 'score'))
    parser.add_argument('--motifs', type=Path)
    parser.add_argument('--pin')
    parser.add_argument('--out', required=True, type=Path)
    build(parser.parse_args())
