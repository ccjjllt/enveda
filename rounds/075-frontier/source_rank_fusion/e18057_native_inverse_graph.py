"""Freeze and grade candidate-frequency weighted native fragment retrieval on E18057."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import los_e18057_fpnet_cache as acquisition
import los_full_fingerprint_rerank as reference
import los_pubchem_full_source_fingerprint as reservoir
import native_reciprocal_fragment_likelihood as graph
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e18057-native-inverse-graph'
BLIND_REF = f'{acquisition.OWNER}/{SLUG}-blind/1'
ORDER = 'e18057_native_inverse_orders.json'
SEAL = 'e18057_native_inverse_seal.json'
GRADE = 'e18057_native_inverse_grade.json'
ROUTES = ('catalog_top5', 'fiddle_top5', 'c34_mass_top5')
ARMS = ('coarse', 'unweighted', 'single', 'real', 'shift')
INSERTIONS = (2, 6)
RRF_OFFSET = 60
MAX_PEAKS = 32
NATIVE = {
    '[M+H]+': (1.007276466621, 0, 1),
    '[M+NH4]+': (18.03382555335, 0, 1),
    '[M+Na]+': (22.989220702, 0, 1),
    '[M+K]+': (38.963157906, 0, 1),
    '[M-H2O+H]+': (-17.003288217409, 1, 1),
    '[M-2H2O+H]+': (-35.013852901439, 2, 1),
    '[M-H2O-H]-': (-19.017841150651, 1, -1),
    '[M-H]-': (-1.007276466621, 0, -1),
}
WATER = 18.01056468403
POLICY = (
    'Keep every fingerprintable eligible literal in the exact C34 10 ppm PubChem union of the three real '
    'frozen formula routes. Require compatible measured precursor and retain at most two distinct '
    'timsTOF acquisitions, preferring distinct native ions then documented collision energies. '
    'Explained fragment m/z or complementary loss uses closed-shell bridge or same-ring split hypotheses '
    'with water deficit allocated only when both sides have adequate H and O. Ring-only or ambiguous metal '
    'retention receives half weight. Estimate each peak inverse document frequency over the entire frozen '
    'literal pool. Compare unweighted and inverse-frequency fragment scores. Compare one-view with '
    'replicated evidence (minimum of the normalized physical scores across selected views) and a '
    'signed 0.1 Da peak shift with the same acquisitions and candidate budget. All spectral arms fuse '
    'with original FPNet rank using equally weighted reciprocal ranks at offset 60; the fragment-free '
    'control is exactly the coarse order. Report unique top 100 and fixed rank-2/6 outsider actions. '
    'Do not use labels or fit weights until the separately admitted score stage.'
)


def query_views(masses, ids):
    import pyarrow.parquet as pq

    manifest = mounted(BLIND.split('/')[1], 'blind_manifest.json')
    seal = checked(manifest, QUERY_MANIFEST)
    path = manifest.with_name('test.parquet')
    if (seal['status'], seal['molecules'], seal['spectra'], seal['files']['test.parquet'], digest(path)) != (
            'frozen', CASES, 201, QUERY_PIN, QUERY_PIN):
        raise ValueError('Original anonymous measured scans did not bind')
    cols = ['molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'ionization_mode', 'precursor_mz',
            'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
    raw = pq.read_table(path, columns=cols).to_pylist()
    if len(raw) != 201 or len({row['spectrum_id'] for row in raw}) != 201 or {r['molecule_id'] for r in raw} != set(ids):
        raise ValueError('Measured roster changed')
    targets = dict(zip(ids, masses, strict=True))
    eligible = defaultdict(list)
    for row in raw:
        mid, ion = row['molecule_id'], row['adduct']
        info = NATIVE.get(ion)
        energy, parent = row['collision_energy_ev'], row['precursor_mz']
        if (info is None or row['instrument_type'] != 'timsTOF' or parent is None or not math.isfinite(parent)
                or row['ionization_mode'] != ('positive' if info[2] > 0 else 'negative')
                or not within_native(parent - info[0], targets[mid])):
            continue
        if not energy or len(energy) != 1 or not math.isfinite(float(energy[0])) or energy[0] < 0:
            continue
        peaks = {}
        for mz, intensity in zip(row['ms2_mzs'], row['ms2_normalized_intensities'], strict=True):
            if math.isfinite(mz) and math.isfinite(intensity) and 35. <= mz <= parent - 15. and intensity > 0:
                peaks[mz] = max(peaks.get(mz, 0.), intensity)
        chosen = sorted(sorted(peaks, key=lambda mz: (-peaks[mz], mz))[:MAX_PEAKS])
        if len(chosen) < 6:
            continue
        mz = np.asarray(chosen, dtype=np.float64)
        weight = np.sqrt([peaks[x] for x in chosen])
        peak_pin = sha256(mz.tobytes() + weight.tobytes()).hexdigest()
        eligible[mid].append((ion, energy[0], parent, mz, weight / weight.sum(), row['spectrum_id'], peak_pin))

    selected = {}
    for mid in ids:
        options = sorted(eligible[mid], key=lambda item: (abs(item[1] - 40.), -len(item[3]), item[5]))
        selected[mid] = options[:1]
        if options:
            first = options[0]
            extra = [item for item in options[1:] if item[6] != first[6] and item[:2] != first[:2]]
            if extra:
                selected[mid].append(min(extra, key=lambda item: (item[0] == first[0], abs(item[1] - 40.),
                                                                 -len(item[3]), item[5])))
    return selected


def fragment_budgets(molecule):
    from rdkit import Chem

    n = molecule.GetNumAtoms()
    if n > MAX_ATOMS or len(Chem.GetMolFrags(molecule)) != 1 or any(
            atom.GetFormalCharge() or atom.GetIsotope() or atom.GetNumRadicalElectrons()
            or atom.GetSymbol() == 'H' or atom.GetSymbol() not in ELEMENT_MASS for atom in molecule.GetAtoms()):
        return ()
    atoms = [Counter({atom.GetSymbol(): 1, 'H': atom.GetTotalNumHs()}) for atom in molecule.GetAtoms()]
    total = sum(atoms, Counter())
    adjacency = [[] for _ in atoms]
    endpoints, bridges = [], []
    for bond in molecule.GetBonds():
        left, right, index = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        endpoints.append((left, right))
        adjacency[left].append((right, index))
        adjacency[right].append((left, index))
        if not bond.IsInRing():
            bridges.append((index,))
    ring_lengths = {}
    for ring in molecule.GetRingInfo().BondRings():
        for pair in combinations(sorted(ring), 2):
            ring_lengths[pair] = min(ring_lengths.get(pair, len(ring)), len(ring))
    rings = sorted(ring_lengths, key=lambda pair: (ring_lengths[pair], pair))[:MAX_RING_PAIRS]
    full = set(range(n))
    products = {}
    for cut in (*bridges[:MAX_BRIDGES], *rings):
        i, j = endpoints[cut[0]]
        left = disconnect(adjacency, cut, i)
        right = full - left
        if j in left or not right or disconnect(adjacency, cut, j) != right:
            continue
        for side in (left, right):
            fragment = sum((atoms[i] for i in side), Counter())
            hydrogen = fragment['H']
            for shift in ((-1, 1) if len(cut) == 1 else (-2, 0, 2)):
                fragment['H'] = hydrogen + shift
                if not fragment['C'] or not 0 <= fragment['H'] <= total['H'] or not closed_shell(fragment):
                    continue
                other = total - fragment
                if not closed_shell(other):
                    continue
                mass = math.fsum(ELEMENT_MASS[el] * count for el, count in fragment.items())
                key = (round(mass, 6), min(fragment['O'], fragment['H'] // 2, 2), min(other['O'], other['H'] // 2, 2))
                priority = (len(cut), abs(shift), cut)
                products[key] = min(products.get(key, priority), priority)
    return tuple((*key, 3 - products[key][0]) for key in sorted(products, key=lambda k: (products[k], k))[:MAX_MASSES])


def graph_channels(components, ion, mass):
    shift, deficit, mode = NATIVE[ion]
    proton = PROTON * mode
    retained = (shift, 2) if ion in ('[M+Na]+', '[M+K]+') else (proton, 2)
    secondary = ((proton, 1) if ion in ('[M+Na]+', '[M+K]+') else (shift, 1)) if ion in (
        '[M+NH4]+', '[M+Na]+', '[M+K]+') else None
    channels = [set(), set()]
    for fragment_mass, fragment_water, other_water, quality in components:
        for removed in range(max(0, deficit - other_water), min(deficit, fragment_water) + 1):
            for carrier, q in (retained, secondary) if secondary else (retained,):
                product = fragment_mass - removed * WATER + carrier
                if 35. <= product <= mass + shift - 15.:
                    channels[min(q, quality) - 1].add(product)
    return tuple(np.asarray(sorted(group), dtype=np.float64) for group in channels)


def evidence(channels, peaks, tol, offset):
    def hits(products, values):
        return np.searchsorted(products, values + tol, side='right') > np.searchsorted(products, values - tol)

    ring, bond = channels
    ring_hits = hits(ring, peaks) | hits(ring, peaks - offset)
    bond_hits = hits(bond, peaks) | hits(bond, peaks - offset)
    return np.maximum(ring_hits.astype(np.uint8), 2 * bond_hits.astype(np.uint8))


def rank_case(task):
    from official_identity import identity_function
    from rdkit import Chem, RDLogger
    from casmi import chem

    RDLogger.DisableLog('rdApp.*')
    mid, target, logits, bits, cases, scans = task
    width = sum(len(scan[3]) for scan in scans)
    measured = np.empty((len(cases), width), dtype=np.uint8)
    shifted = np.empty_like(measured)
    ordinals, literals, coarse = [], [], []
    shift = .1 if sha256(mid.encode()).digest()[0] % 2 else -.1
    controls = [(ion, parent, peaks, peaks + shift, np.clip(peaks * 20e-6, .003, .015))
                for ion, _, parent, peaks, _, _, _ in scans]
    for ordinal, formula, literal in cases:
        properties = chem.mol_props(literal)
        if properties is None or properties[0] != formula or not math.isfinite(properties[1]):
            raise ValueError('Source chemistry differs from the sealed PubChem literal')
        mass = properties[1]
        if not within_native(mass, target):
            continue
        raw = chem.raw_fingerprint(literal)
        if raw is None:
            continue
        if raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
            raise ValueError('Native fingerprint coordinates changed')
        j = len(literals)
        score = float(raw[bits].astype(np.float32) @ logits)
        if not math.isfinite(score):
            raise ValueError('Nonfinite native coarse dot product')
        ordinals.append(ordinal)
        literals.append(literal)
        coarse.append(score)
        if not scans:
            continue
        components = fragment_budgets(Chem.MolFromSmiles(literal))
        channels = {ion: graph_channels(components, ion, mass) for ion in {s[0] for s in scans}}
        col = 0
        for ion, parent, peaks, fake, tolerance in controls:
            span = slice(col, col + len(peaks))
            delta = parent - (mass + NATIVE[ion][0])
            measured[j, span] = evidence(channels[ion], peaks, tolerance, delta)
            shifted[j, span] = evidence(channels[ion], fake, tolerance, delta)
            col += len(peaks)

    if len(literals) != len(set(literals)):
        raise ValueError('Repeated literals must be removed before ranking')
    ordinals = np.asarray(ordinals, dtype=np.int64)
    coarse_order = np.lexsort((ordinals, -np.asarray(coarse)))
    orders = dict.fromkeys(ARMS, coarse_order)
    n = len(literals)
    positive = 0
    if n and scans:
        reciprocal = 1. / (RRF_OFFSET + 1. + np.arange(n))
        baseline = np.empty(n)
        baseline[coarse_order] = reciprocal
        coarse_rank = np.empty(n, dtype=np.int64)
        coarse_rank[coarse_order] = np.arange(n)

        def per_scan(array, weighted):
            result = []
            offset = 0
            for scan in scans:
                weights = scan[4]
                values = array[:n, offset:offset + len(weights)]
                if weighted:
                    rarity = np.log((1. + n) / (1. + np.count_nonzero(values, axis=0)))
                    weights = weights * rarity
                score = values @ weights
                max_score = score.max()
                result.append(score / max_score if max_score > 0 else score)
                offset += len(weights)
            return np.stack(result)

        def fuse(scores):
            if scores.max() <= 0:
                return coarse_order
            order = np.lexsort((coarse_rank, -scores))
            rerank = np.zeros(n)
            rerank[order] = reciprocal * (scores[order] > 0)
            return np.lexsort((coarse_rank, -(baseline + rerank)))

        actual = per_scan(measured, True)
        joint = actual.min(axis=0)
        positive = int(np.count_nonzero(joint))
        orders.update(unweighted=fuse(per_scan(measured, False).min(axis=0)), single=fuse(actual[0]),
                      real=fuse(joint), shift=fuse(per_scan(shifted, True).min(axis=0)))

    identify = identity_function()

    def unique(order):
        selected, seen = [], set()
        for i in order:
            literal = literals[i]
            key = identify(literal)
            if key is not None and key not in seen:
                seen.add(key)
                selected.append(literal)
            if len(selected) == FULL_LIMIT:
                break
        return selected

    return mid, dict(slate={name: unique(order) for name, order in orders.items()}, candidates=n,
                     selected_scans=len(scans), ions=[scan[0] for scan in scans], positive=positive)


def blind(out, pins):
    from multiprocessing import get_context
    from time import monotonic
    from rdkit import rdBase

    start = monotonic()
    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('labels.parquet')):
        raise ValueError('Use official chemistry and no label mount')
    ids, logits, bits, masses, proposals, cache = frozen_inputs(pins)
    scans = query_views(masses, ids)
    scan_counts = Counter(map(len, scans.values()))
    if not scan_counts[2]:
        raise ValueError('Frozen acquisitions provide no independent same-query spectral pair')
    print(json.dumps(dict(eligible_scans=scan_counts)), flush=True)
    seal, candidates, _ = read_candidates(pins, proposals)
    chem_path, = (path for path in inputs.rglob('chem.py') if path.parent.name == 'casmi'
                  and ASSETS.split('/')[1] in path.parts and 'casmi26-v3-models' in path.parts)
    if digest(chem_path) != cache['source']['runtime_source_sha256']['chem.py']:
        raise ValueError('Original fingerprint source changed')
    sys.path.insert(0, str(chem_path.parent.parent))
    tasks = []
    for i, mid in enumerate(ids):
        formulas = tuple(dict.fromkeys(f for arm in ROUTES for f in proposals[mid][arm]))
        cases = [(cid, f, literal) for f in formulas for cid, literal in candidates.get(f, ())]
        tasks.append((mid, masses[i], logits[i], bits, cases, scans[mid]))
    workers = min(4, len(os.sched_getaffinity(0)))
    rows = {}
    with get_context('fork').Pool(workers) as pool:
        for mid, result in pool.imap_unordered(rank_case, tasks):
            rows[mid] = result
            if len(rows) % 5 == 0:
                print(f'Ranked {len(rows)} frozen cases', flush=True)
    if set(rows) != set(ids):
        raise ValueError('Incomplete frozen blind query roster')
    report = dict(status='sealed', policy=POLICY, pins=pins, cases=len(rows), source_rows=seal['output_rows'],
                  pool_sha256=seal['sha256'], candidate_count=sum(r['candidates'] for r in rows.values()),
                  scan_count=dict(scan_counts),
                  two_ion_cases=sum(len(set(r['ions'])) > 1 for r in rows.values()),
                  labels_mounted=False, competition_submission=False, orders_sha256=emit(out / ORDER, rows),
                  runtime_sha256=digest(Path(__file__)), seconds=monotonic() - start)
    emit(out / SEAL, report)
    print(json.dumps(report), flush=True)


def paired(a, b, cutoff):
    first = np.asarray(a)
    second = np.asarray(b)
    x, y = (first > 0) & (first <= cutoff), (second > 0) & (second <= cutoff)
    delta = x.astype(np.float64) - y
    draws = np.random.default_rng(20261201).integers(0, len(delta), (4000, len(delta)))
    return dict(gained=int((x & ~y).sum()), lost=int((y & ~x).sum()),
                interval95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())


def grade(out, pins):
    import pyarrow.parquet as pq
    from official_identity import identity_function

    path = mounted(BLIND_REF.split('/')[1], SEAL)
    seal = checked(path, pins['blind_sha256'])
    ranked = checked(path.with_name(ORDER), seal['orders_sha256'])
    if (seal['status'], seal['policy'], seal['cases'], seal['labels_mounted'], seal['competition_submission']) != (
            'sealed', POLICY, CASES, False, False) or seal['pins'] != pins['blind_pins']:
        raise ValueError('Blind protocol or sealed candidate roster changed')
    labels_path = mounted(pins['label_ref'].split('/')[1], 'labels.parquet')
    if digest(labels_path) != pins['label_sha256']:
        raise ValueError('Original detached independent labels changed')
    labels = pq.read_table(labels_path, columns=['molecule_id', 'truth_smiles', 'truth_key', 'generic_murcko']).to_pylist()
    stock, stock_pin = original_stock()
    if (len(labels) != CASES or len({row['generic_murcko'] for row in labels}) != CASES
            or {row['molecule_id'] for row in labels} != set(stock) or stock.keys() != ranked.keys()):
        raise ValueError('Detached query and scaffold roster changed')
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label['molecule_id']
        expected = identify(label['truth_smiles'])
        if expected is None or expected[0] != label['truth_key']:
            raise ValueError('Truth structure no longer matches frozen official identity')
        item = ranked[mid]
        slates = item['slate']
        if set(slates) != set(ARMS) or len({len(slate) for slate in slates.values()}) != 1:
            raise ValueError('Resolved shortlist widths differ across controls')
        known = [identify(literal) for literal in stock[mid]]
        row = dict(stock=next((i for i, key in enumerate(known, 1) if key == expected), 0),
                   scans=item['selected_scans'])
        for arm, slate in slates.items():
            keys = list(map(identify, slate))
            if None in keys or len(set(keys)) != len(keys):
                raise ValueError('Unexpected duplicate or invalid official shortlist key')
            row[arm] = next((i for i, key in enumerate(keys, 1) if key == expected), 0)
            outsider = next((key for key in keys if key not in known), None) if item['positive'] else None
            for position in INSERTIONS:
                merged = known[:]
                if outsider is not None:
                    merged.insert(min(position - 1, len(known)), outsider)
                row[f'{arm}_at{position}'] = next((i for i, key in enumerate(merged[:STOCK_LIMIT], 1)
                                                   if key == expected), 0)
        rows.append(row)
    if Counter(row['stock'] for row in rows) != {0: 56, 4: 1}:
        raise ValueError('Original terminal hit count differs')

    def summary(group):
        keys = ('stock', *ARMS, *(f'{arm}_at{slot}' for slot in INSERTIONS for arm in ARMS))
        by_arm = {key: [row[key] for row in group] for key in keys}
        metrics = {key: {f'top{cut}': sum(0 < rank <= cut for rank in values) for cut in (1, 5, 25, 100)} | {
            'mrr25': math.fsum(1 / rank for rank in values if 0 < rank <= 25) / len(group)}
            for key, values in by_arm.items()}
        controls = ('coarse', 'shift', 'single', 'unweighted')
        return dict(cases=len(group), metrics=metrics,
                    paired={f'real_vs_{base}': {str(cut): paired(by_arm['real'], by_arm[base], cut)
                                                for cut in (1, 5, 25, 100)} for base in controls})

    groups = {'all': rows, 'stock_miss': [row for row in rows if not row['stock']],
              'replicated': [row for row in rows if row['scans'] == 2],
              'replicated_miss': [row for row in rows if row['scans'] == 2 and not row['stock']]}
    report = dict(status='scored', policy=POLICY, cases=len(rows), blind_sha256=pins['blind_sha256'],
                  labels_sha256=pins['label_sha256'], stock_sha256=stock_pin, competition_submission=False,
                  individual_rows_exported=False, runtime_sha256=digest(Path(__file__)),
                  groups={name: summary(group) for name, group in groups.items() if group})
    emit(out / GRADE, report)
    print(json.dumps(report), flush=True)


def build(stage, out, blind_sha256=None):
    old = json.loads((REFS / '075-e18057-pubchem-full-source-fingerprint-2026-11-29.json').read_bytes())
    stock = json.loads((REFS / '075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
    if old['status'] != 'SCORED' or old['result']['labels_sha256'] != stock['labels_sha256']:
        raise ValueError('No exact independent source and stock binding')
    keys = ('strict_ref', 'strict_seal', 'cache_ref', 'cache', 'proposal_ref', 'proposal', 'c34')
    original = {key: old['result']['inputs'][key] for key in keys}
    shared = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in ('BLIND_REF', 'ORDER', 'SEAL', 'GRADE', 'ROUTES', 'INSERTIONS',
                                                 'RRF_OFFSET', 'MAX_PEAKS', 'NATIVE', 'WATER', 'POLICY')}
    constants['ARMS'] = ARMS
    constants.update({key: getattr(reference, key) for key in ('ASSETS', 'C34', 'C34_SEAL', 'QUERY_MANIFEST',
                                                               'QUERY_PIN', 'CASES', 'FULL_LIMIT', 'STOCK_LIMIT',
                                                               'STOCK_FILE', 'PPM')})
    helper = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit'))
    libs = [shared['WHEEL']]
    if stage == 'blind':
        if blind_sha256:
            raise ValueError('No grading result may enter the blind stage')
        mounts = [original[k] for k in ('strict_ref', 'cache_ref', 'proposal_ref')] + [acquisition.BLIND, acquisition.C34]
        libs.append(acquisition.ASSETS)
        pins = original
        constants.update({key: getattr(reference, key) for key in ('ARRAY', 'BIT_PIN', 'N_BITS', 'E180_PINS',
                                                                    'PROPOSAL_FILE', 'PROPOSAL_SEAL')})
        constants['CACHE_SEAL'] = reference.SEAL
        constants['SOURCE_ARMS'] = reference.ARMS
        constants['BLIND'] = acquisition.BLIND
        constants.update({key: getattr(reservoir, key) for key in ('CORPUS_SHA', 'MAX_CID', 'SOURCE_ROWS', 'HEADER',
                                                                   'MAX_ROW_BYTES', 'OUTPUT', 'STRICT_SEAL_FILE')})
        constants.update({key: getattr(graph, key) for key in ('ELEMENT_MASS', 'PROTON', 'MAX_ATOMS', 'MAX_BRIDGES',
                                                               'MAX_RING_PAIRS', 'MAX_MASSES')})
        methods = (getsource(reservoir.DigestReader),
                   getsource(reference.frozen_inputs).replace(', SEAL)', ', CACHE_SEAL)'),
                   getsource(reservoir.read_candidates).replace('set(ARMS)', 'set(SOURCE_ARMS)'),
                   *(getsource(fn) for fn in (reference.within_native, graph.disconnect, graph.closed_shell,
                                               query_views, fragment_budgets, graph_channels, evidence, rank_case, blind)))
        output = SEAL
    else:
        if len(blind_sha256 or '') != 64:
            raise ValueError('A verified independently sealed blind artifact is required')
        mounts = [BLIND_REF, acquisition.C34, stock['selection']]
        pins = dict(blind_pins=original, label_ref=stock['selection'], label_sha256=stock['labels_sha256'],
                    blind_sha256=blind_sha256)
        methods = tuple(getsource(fn) for fn in (reference.original_stock, paired, grade))
        output = GRADE
    identity = ('from collections import Counter\nfrom functools import lru_cache\n' +
                functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)))
    source = '\n\n'.join((
        'import io,json,math,os,subprocess,sys,tempfile\nfrom collections import Counter,defaultdict\n'
        'from hashlib import sha256\nfrom itertools import combinations\nfrom pathlib import Path\n'
        'for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[key]="1"\n'
        'import numpy as np\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")', shared['METRIC_BOOTSTRAP'],
        '\n'.join(f'{key}={value!r}' for key, value in constants.items()), helper, *methods,
        'if __name__ == "__main__":\n'
        '    with tempfile.TemporaryDirectory(prefix="e18057-native-inverse-") as folder:\n'
        f'        Path(folder,"official_identity.py").write_text({identity!r})\n'
        f'        sys.path.insert(0,folder)\n        {stage}(out,{pins!r})\n',
    ))
    compile(identity, 'official_identity.py', 'exec')
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    slug = f'{SLUG}-{stage}'
    meta = dict(id=f'{acquisition.OWNER}/{slug}', title=slug, code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[], dataset_sources=libs, kernel_sources=mounts, docker_image=shared['IMAGE'])
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=f'{acquisition.OWNER}/{slug}/1', runtime_sha256=sha256(source.encode()).hexdigest(),
                mounts=mounts, output=output, device='CPU', private=True, competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-sha256')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
