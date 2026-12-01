"""Package a label-separated CPU pilot of cross-formula spectral neighbours."""

import argparse
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from runpy import run_path
from textwrap import indent


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-khoo-subformula-e180121'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
QUERY = 'jiyujia/enveda-075-e180-full-blind-input/1'
BLIND_QUERY = 'jiyujia/enveda-075-e180121-v80-acquisition-bridge/2'
BLIND_QUERY_SEAL = '3384743acdfa8b09420a352003c5cf691d02a21b6d6ce21e1581ea114455dd92'
LABELS = 'jiyujia/enveda-075-e180121-catalog-pool-score/1'
CONTROL = 'jiyujia/enveda-075-first-formula-baseline-e180/2'
DONORS = SLUG + '-donors'
DONOR_REF = f'{OWNER}/{DONORS}/4'
PREDICT = SLUG + '-blind'
BLIND_REF = f'{OWNER}/{PREDICT}/2'
DONOR_REPORT = 'subformula_analog_donors.json'
DONOR_DATA = 'subformula_analog_donors.json.gz'
BLIND_REPORT = 'subformula_analog_blind.json'
BLIND_DATA = 'subformula_analog_orders.json'
GRADE_REPORT = 'subformula_analog_score.json'
PINS = {
    'query_manifest': 'b1cba573bce9b7420ff0c888f245f5f5462aa24aff752789233c231a305211e4',
    'queries': '6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b',
    'labels_seal': '5bc8d3f093d28f8dd2bb24e0a545c83b081f3ab5301417d00177c2d28e17c16e',
    'labels': '10f64f7caaefc607e13644cb566c803adf31f6fa7e48db36a6cde78c382686e6',
    'train': '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98',
    'c34': 'f9404c9276c1208e82c4dda93329f3fffd8096c8cedf98338feb76776765422f',
    'c41': '7fc3f74d2f88c9952e11b931ef6624e3fd51c374203d1828b691bed94e1a39c7',
}
ELEMENTS = ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br')
MASS = (12., 1.00782503223, 14.00307400443, 15.99491461957, 30.97376199842,
        31.9720711744, 18.99840316273, 34.968852682, 78.9183376)
PROTON = 1.007276466621
ELECTRON = .000548579909
FIELDS = ('molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode',
          'instrument_type', 'collision_energy_ev', 'collision_energy_orig',
          'collision_energy_orig_units', 'ms2_mzs', 'ms2_normalized_intensities')
DONOR_CAP = 12288
NEIGHBOURS = 20
ARMS = ('real', 'wrong', 'composition', 'unconstrained_peaks')
POLICY = ('Measured [M+H]+ timsTOF analogues with explicit eV only. Each fixed C34 formula uses its own '
          'subformula/neutral-loss token vector, and only permutes positions occupied by that formula in the '
          'original C41 list. Compare matched wrong spectra, precursor-composition-only and raw peak neighbours. '
          'Donor curation alone reads score-only truth to drop overlapping identities, raw connectivity keys, entire '
          'generic scaffolds (including the acyclic group) and exact or near-copy peak lists. No target formula '
          'enters prediction, no new model requests, and no new candidates or competition submission.')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def find(inputs, ref, filename, pin):
    slug = ref.split('/')[-2] if '/' in ref else ref
    found = [p for p in inputs.rglob(filename) if slug.casefold() in {part.casefold() for part in p.parts}]
    if len(found) != 1 or digest(found[0]) != pin:
        raise ValueError(f'Unexpected mounted {ref}/{filename}')
    return found[0]


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def emit(out, filename, data):
    blob = encode(data)
    (out / filename).write_bytes(blob)
    return sha256(blob).hexdigest()


def collision(scan):
    values = scan['collision_energy_ev'] or []
    text = re.sub(r'\s*eV\s*$', '', str(scan['collision_energy_orig']), flags=re.I).strip(' []()')
    if (scan['adduct'] != '[M+H]+' or (scan['ionization_mode'] or '').casefold() not in ('positive', 'pos', '+')
            or (scan['instrument_type'] or '').casefold() != 'timstof'
            or (scan['collision_energy_orig_units'] or '').casefold() != 'ev' or len(values) != 1
            or values[0] not in (20, 40, 60) or not re.fullmatch(r'\d+(?:\.\d+)?', text)
            or float(text) != values[0]):
        return None
    return int(values[0])


def peaks(scan, recipient=None):
    precursor = scan['precursor_mz'] if recipient is None else recipient
    if precursor is None or not isfinite(precursor) or precursor <= 30:
        return ()
    mzs = scan['ms2_mzs'] or []
    ints = scan['ms2_normalized_intensities'] or []
    if len(mzs) != len(ints):
        return ()
    unique = {}
    for mz, intensity in zip(mzs, ints, strict=True):
        if (mz is not None and intensity is not None and isfinite(mz) and isfinite(intensity)
                and 20 <= mz < precursor - 1.5 and intensity > 0):
            unique[mz] = max(intensity, unique.get(mz, 0))
    return tuple(sorted(unique.items(), key=lambda pair: (-pair[1], pair[0]))[:100])


def query_data(inputs, table=None):
    import pyarrow.parquet as pq

    if table is None:
        path = find(inputs, QUERY, 'e180_blind_input.json', PINS['query_manifest'])
        manifest = json.loads(path.read_bytes())
        table = path.with_name('test.parquet')
        if (manifest['molecules'], manifest['spectra'], manifest['sha256']['test.parquet']) != (
                121, 299, PINS['queries']):
            raise ValueError('Anonymous E180121 manifest changed')
    if digest(table) != PINS['queries']:
        raise ValueError('Anonymous E180121 acquisition bytes changed')
    groups, counts = defaultdict(list), Counter()
    for row in pq.read_table(table, columns=list(FIELDS)).to_pylist():
        ev = collision(row)
        if ev is None or len(row['ms2_mzs']) < 4 or len(row['ms2_mzs']) != len(row['ms2_normalized_intensities']):
            raise ValueError('The verified anonymous acquisition is outside pilot chemistry')
        counts[ev] += 1
        groups[row['molecule_id']].append(row)
    if len(groups) != 121 or counts != {20: 65, 40: 120, 60: 114}:
        raise ValueError('Anonymous acquisition roster changed')
    return dict(groups)


def blind_query_table(inputs):
    seal = find(inputs, BLIND_QUERY, 'acquisition_bridge_seal.json', BLIND_QUERY_SEAL)
    receipt = json.loads(seal.read_bytes())
    files = receipt['output_sha256']
    if (receipt['status'], receipt['cases'], receipt['scans'], receipt['labels_exported'],
            receipt['competition_submission'], files['test.parquet']) != (
            'BRIDGED', 121, 299, False, False, PINS['queries']) or set(files) != {
            'test.parquet', 'sample_submission.csv'}:
        raise ValueError('Anonymous acquisition bridge or release scope changed')
    return seal.with_name('test.parquet')


def labels_data(inputs):
    path = find(inputs, LABELS, 'e180121_score_only_labels_seal.json', PINS['labels_seal'])
    receipt = json.loads(path.read_bytes())
    body = path.with_name('e180121_score_only_labels.json')
    if (receipt['status'], receipt['cases'], receipt['query_sha256'], receipt['label_sha256'], digest(body)) != (
            'sealed', 121, PINS['queries'], PINS['labels'], PINS['labels']):
        raise ValueError('Detached E180121 source identity differs')
    return json.loads(body.read_bytes())


@lru_cache(maxsize=512)
def mass_grid(ion_formula):
    import numpy as np

    heavy = tuple(n for j, n in enumerate(ion_formula) if j != 1)
    if prod(n + 1 for n in heavy) > 25000:
        return None
    counts = np.indices(tuple(n + 1 for n in heavy), dtype=np.int16).reshape(len(heavy), -1).T
    center = np.sum(counts * np.asarray([mass for j, mass in enumerate(MASS) if j != 1]), axis=1)
    c, n, _, p, _, f, cl, br = counts.T
    valence = 2 * c + 2 + n + p - f - cl - br
    return counts, center, valence


def tokens(neutral, observed):
    import numpy as np

    ion = (neutral[0], neutral[1] + 1, *neutral[2:])
    grid = mass_grid(ion)
    if grid is None:
        return {}
    counts, base, valency = grid
    weights = {}
    for mz, intensity in observed:
        # Match the mass of a singly charged formula and retain the nearest admissible composition.
        hydrogen = np.rint((mz + ELECTRON - base) / MASS[1]).astype(np.int16)
        errors = np.abs(base + hydrogen * MASS[1] - (mz + ELECTRON))
        allowed = ((hydrogen >= 0) & (hydrogen <= ion[1]) & (hydrogen <= valency + 1)
                   & (errors <= max(.01, 20e-6 * mz)))
        if not np.any(allowed):
            continue
        ix = int(np.argmin(np.where(allowed, errors, np.inf)))
        formula = (int(counts[ix, 0]), int(hydrogen[ix]), *map(int, counts[ix, 1:]))
        loss = tuple(x - y for x, y in zip(ion, formula, strict=True))
        for prefix, key in (('F', formula), ('L', loss)):
            token = prefix + ','.join(map(str, key))
            weights[token] = max(weights.get(token, 0), sqrt(intensity))
    norm = sqrt(sum(value * value for value in weights.values()))
    return {key: value / norm for key, value in weights.items()} if norm else {}


def raw_tokens(observed):
    weights = {}
    for mz, intensity in observed:
        key = str(round(mz * 10))
        weights[key] = max(weights.get(key, 0), sqrt(intensity))
    norm = sqrt(sum(value * value for value in weights.values()))
    return {key: value / norm for key, value in weights.items()} if norm else {}


def chemistry(smiles, identify, fingerprint):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if (mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol)
            or any(atom.GetIsotope() for atom in mol.GetAtoms())):
        return None
    count = Counter({atom: int(number or 1) for atom, number in
                     re.findall(r'([A-Z][a-z]?)(\d*)', rdMolDescriptors.CalcMolFormula(mol))})
    if count.keys() - set(ELEMENTS) or not count['C']:
        return None
    identity = identify(smiles)
    if identity is None:
        return None
    return identity, tuple(count[element] for element in ELEMENTS), list(fingerprint.GetFingerprint(mol).GetOnBits())


def near_copy(observed, other):
    candidate = sorted(observed)
    prior = sorted(other)
    scored = []
    for i, (mass, intensity) in enumerate(candidate):
        for j, (other_mass, other_intensity) in enumerate(prior):
            if other_mass > mass + .015:
                break
            if abs(other_mass - mass) <= .015:
                scored.append((sqrt(intensity * other_intensity), i, j))
    used_i, used_j, total = set(), set(), 0.
    for weight, i, j in sorted(scored, reverse=True):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            total += weight
    denom = sqrt(sum(i for _, i in candidate) * sum(i for _, i in prior))
    return len(used_i) >= 3 and denom > 0 and total / denom >= .95


def make_donors(inputs, out):
    import gzip
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from c39_request_cache import identity_function

    RDLogger.DisableLog('rdApp.*')
    start = monotonic()
    label_rows, groups = labels_data(inputs), query_data(inputs)
    if label_rows.keys() != groups.keys():
        raise ValueError('Score-only labels and anonymous acquisitions differ')
    identify = identity_function()
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    banned_ids, banned_scaffolds, banned_spectra = set(), set(), set()
    close_checks = []
    for mid, label in label_rows.items():
        description = describe(label['smiles'])
        key = identify(label['smiles'])
        if description is None or key is None or key[0] != label['official_identity'][0]:
            raise ValueError('Score-side identity could not be verified')
        banned_ids.update((description[0], label['raw_connectivity']))
        banned_scaffolds.add(description[3])
        for scan in groups[mid]:
            observed = peaks(scan)
            banned_spectra.add(tuple(sorted(observed)))
            close_checks.append((scan['precursor_mz'], observed))
    close_checks.sort()
    masses = [mass for mass, _ in close_checks]
    train = pq.ParquetFile(find(inputs, COMP, 'train.parquet', PINS['train']))
    source_fields = (*(field for field in FIELDS if field not in ('molecule_id', 'spectrum_id')),
                     'inchikey14', 'normalized_smiles', 'ingest_lib')
    missing = sorted(set(source_fields) - set(train.schema_arrow.names))
    if missing:
        raise ValueError(f'The verified official training metadata is missing columns {missing}')
    best, audit = {}, Counter()
    row_offset = 0
    for batch in train.iter_batches(batch_size=8192, columns=list(source_fields), use_threads=True):
        for row_index, row in enumerate(batch.to_pylist(), start=row_offset):
            ev = collision(row)
            if ev is None or (row['ingest_lib'] or '').casefold().replace('-', '') != 'enveda180':
                continue
            observed = peaks(row)
            source_key = row['inchikey14']
            if len(observed) < 4 or not row['normalized_smiles'] or not re.fullmatch('[A-Z]{14}', source_key or ''):
                continue
            audit['eligible_acquisitions'] += 1
            order = (abs(ev - 40), row_index)
            previous = best.get(source_key)
            if previous is None or order < previous[0]:
                best[source_key] = (order, row['normalized_smiles'], row['precursor_mz'], ev, observed)
        row_offset += batch.num_rows
    donors, seen = [], set()
    for mid in sorted(best, key=lambda key: sha256(('subformula-analog-e180121-donors-v1|' + str(key)).encode()).digest()):
        _, smiles, precursor, ev, observed = best[mid]
        props = chemistry(smiles, identify, fp)
        if props is None:
            audit['unsupported_structure'] += 1
            continue
        identity, formula, bits = props
        exact_precursor = sum(n * mass for n, mass in zip(formula, MASS, strict=True)) + PROTON
        if abs(precursor - exact_precursor) > max(.005, 10e-6 * precursor):
            audit['source_formula_inconsistent'] += 1
            continue
        raw = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]
        description = describe(smiles)
        if description is None or identity in seen:
            audit['duplicate_or_missing_identity'] += 1
            continue
        if {mid, raw, identity[0]} & banned_ids or description[3] in banned_scaffolds:
            audit['identity_or_scaffold_excluded'] += 1
            continue
        tolerance = precursor * 20e-6
        lo, hi = bisect_left(masses, precursor - tolerance), bisect_right(masses, precursor + tolerance)
        if (tuple(sorted(observed)) in banned_spectra
                or any(near_copy(observed, reference) for _, reference in close_checks[lo:hi])):
            audit['near_copy_excluded'] += 1
            continue
        signal = tokens(formula, observed)
        if len(signal) < 6:
            audit['insufficient_formula_matches'] += 1
            continue
        donors.append(dict(formula=formula, fp=bits, energy=ev, tokens=signal, raw=raw_tokens(observed)))
        seen.add(identity)
        if len(donors) >= DONOR_CAP:
            break
    if len(donors) < 2048:
        raise ValueError(f'Insufficient isolated realistic chemistry support: {len(donors)}; {dict(audit)}')
    body = gzip.compress(encode(donors), mtime=0)
    (out / DONOR_DATA).write_bytes(body)
    report = dict(status='sealed_donors', cases=121, scans=299, donor_structures=len(donors), queries=PINS['queries'],
                  official_train=PINS['train'], score_only_exclusion=PINS['labels_seal'], policy=POLICY,
                  output_sha256=sha256(body).hexdigest(), available_candidates=len(best), exclusions=dict(audit),
                  donor_energies=dict(Counter(row['energy'] for row in donors)), excluded_all_query_scaffolds=True,
                  labels_exported=False, donors_export_only_features=True, seconds=monotonic()-start,
                  competition_submission=False)
    emit(out, DONOR_REPORT, report)


def index_tokens(rows):
    import numpy as np
    from scipy.sparse import csr_matrix

    vocabulary, indices, weights, ends = {}, [], [], [0]
    for row in rows:
        for token, weight in row.items():
            indices.append(vocabulary.setdefault(token, len(vocabulary)))
            weights.append(weight)
        ends.append(len(indices))
    return vocabulary, csr_matrix((np.asarray(weights, dtype=np.float32), indices, ends),
                                  shape=(len(ends)-1, len(vocabulary)))


def matching(indexed, weights):
    import numpy as np
    from scipy.sparse import csr_matrix

    symbols, matrix = indexed
    nodes = [(symbols[token], value) for token, value in weights.items() if token in symbols]
    if not nodes:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    ix, coefficients = zip(*nodes, strict=True)
    query = csr_matrix((coefficients, (ix, np.zeros(len(ix), dtype=int))), shape=(matrix.shape[1], 1))
    return (matrix @ query).toarray().ravel()


def weighted_fp(score, donor_bits, possible):
    import numpy as np

    ids = possible[np.argsort(-score[possible], kind='stable')[:NEIGHBOURS]]
    if not len(ids):
        return None
    weights = np.exp((score[ids] - score[ids[0]]) / .05)
    fp = np.zeros(4096)
    for ix, weight in zip(ids, weights, strict=True):
        fp[donor_bits[ix]] += weight
    return fp


def read_slate(inputs, groups):
    original = json.loads(find(inputs, CONTROL, 'pc_lists.json', PINS['c34']).read_bytes())
    c41 = json.loads(find(inputs, CONTROL, 'e004_candidate_inputs.json', PINS['c41']).read_bytes())['pubchem']
    if original.keys() != c41.keys() or original.keys() != groups.keys():
        raise ValueError('Anonymous spectra and original C34/C41 slates differ')
    return original, c41


def predict(inputs, out, donor_pin):
    import gzip
    import numpy as np
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from c39_request_cache import identity_function

    RDLogger.DisableLog('rdApp.*')
    start = monotonic()
    if any(inputs.rglob('train.parquet')) or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Blind inference must not mount labels or the official source train table')
    groups = query_data(inputs, blind_query_table(inputs))
    original, ranks = read_slate(inputs, groups)
    donors_path = find(inputs, DONOR_REF, DONOR_REPORT, donor_pin)
    donor_report = json.loads(donors_path.read_bytes())
    data = donors_path.with_name(DONOR_DATA)
    if ((donor_report['status'], donor_report['queries'], donor_report['official_train'],
         donor_report['score_only_exclusion'], donor_report['labels_exported'], donor_report['policy'])
            != ('sealed_donors', PINS['queries'], PINS['train'], PINS['labels_seal'], False, POLICY)
            or not donor_report['excluded_all_query_scaffolds'] or digest(data) != donor_report['output_sha256']):
        raise ValueError('Wrong independently curated donor payload')
    donors = json.loads(gzip.decompress(data.read_bytes()))
    if not 2048 <= len(donors) == donor_report['donor_structures'] <= DONOR_CAP:
        raise ValueError('Wrong curated donor count')
    donor_tokens = index_tokens(row['tokens'] for row in donors)
    raw_index = index_tokens(row['raw'] for row in donors)
    donor_ev = np.array([row['energy'] for row in donors])
    donor_formula = np.array([row['formula'] for row in donors])
    donor_fp = [np.array(row['fp'], dtype=int) for row in donors]
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    identify = identity_function()
    describe_candidate = lru_cache(maxsize=8192)(lambda smiles: chemistry(smiles, identify, fp))
    selected = {mid: min(scans, key=lambda scan: (abs(collision(scan)-40), scan['spectrum_id']))
                for mid, scans in groups.items()}
    weights = np.array([1, 1, 8, 8, 8, 8, 8, 8, 8])
    predictions, audit = {}, Counter()
    for mid, scans in sorted(groups.items()):
        scan = selected[mid]
        ev = collision(scan)
        precursor = scan['precursor_mz']
        slate = ranks[mid]['pc']
        before = original[mid]['pc']
        keys = list(map(identify, slate))
        if (len(slate) != 25 or len(before) != 25 or None in keys
                or Counter(keys) != Counter(map(identify, before))):
            raise ValueError('C34/C41 fixed identity inventory changed')
        # A paired donor comes from another case at the same measured collision energy.
        possible_wrong = [(abs(precursor - value['precursor_mz']), other, value) for other, value in selected.items()
                          if other != mid and collision(value) == ev and abs(precursor-value['precursor_mz']) <= 15.]
        wrong = min(possible_wrong)[2] if possible_wrong else None
        observed = peaks(scan)
        different = peaks(wrong, recipient=precursor) if wrong is not None else ()
        possible = np.flatnonzero(donor_ev == ev)
        if len(possible) < NEIGHBOURS:
            audit['no_energy_matched_donors'] += 1
            possible = np.arange(0)
        descriptions = [describe_candidate(smiles) for smiles in slate]
        records = defaultdict(list)
        for slot, record in enumerate(descriptions):
            if record is not None:
                _, formula, bits = record
                records[formula].append((slot, bits))
        proposals = list(dict.fromkeys(record[1] for smiles in before if (record := describe_candidate(smiles))))[:5]
        orders = {arm: slate.copy() for arm in ARMS}
        raw_similarity = matching(raw_index, raw_tokens(observed))
        eligible = 0
        for formula in proposals:
            block = records[formula]
            if len(block) < 2 or len(possible) < NEIGHBOURS:
                continue
            measured = tokens(formula, observed)
            if len(measured) < 6:
                continue
            values = np.asarray(formula)
            composition = 1 - np.sum(np.abs(donor_formula-values)*weights, axis=1) / np.sum(
                (donor_formula+values)*weights, axis=1)
            scores = dict(real=matching(donor_tokens, measured)+composition,
                          wrong=matching(donor_tokens, tokens(formula, different))+composition,
                          composition=composition, unconstrained_peaks=raw_similarity+composition)
            if different == ():
                del scores['wrong']
            eligible += 1
            slots = [slot for slot, _ in block]
            for arm, score in scores.items():
                template = weighted_fp(score, donor_fp, possible)
                win = sorted(block, key=lambda entry: (-template[entry[1]].sum()/sqrt(len(entry[1])), entry[0]))
                for slot, (source, _) in zip(slots, win, strict=True):
                    orders[arm][slot] = slate[source]
        audit['cases_with_formula_support'] += bool(eligible)
        audit['cases_with_wrong_donor'] += bool(different)
        audit['rankable_formula_groups'] += eligible
        for name, order in orders.items():
            audit[name + '_changed'] += order != slate
        predictions[mid] = dict(stock=slate, arms=orders, paired=bool(different), formula_groups=eligible)
    payload = emit(out, BLIND_DATA, predictions)
    emit(out, BLIND_REPORT, dict(status='sealed_blind', cases=121, scans=299, donor_sha256=donor_pin,
                                c34=PINS['c34'], c41=PINS['c41'], queries=PINS['queries'], policy=POLICY,
                                labels_mounted=False, new_model_requests=0, prediction_sha256=payload,
                                audit=dict(audit), seconds=monotonic()-start, competition_submission=False))


def grade(inputs, out, prediction_pin):
    from c39_request_cache import identity_function

    path = find(inputs, BLIND_REF, BLIND_REPORT, prediction_pin)
    seal = json.loads(path.read_bytes())
    data = path.with_name(BLIND_DATA)
    if (seal['status'], seal['cases'], seal['labels_mounted'], seal['policy'], digest(data)) != (
            'sealed_blind', 121, False, POLICY, seal['prediction_sha256']):
        raise ValueError('The blind outputs do not match the detached protocol')
    predictions, labels = json.loads(data.read_bytes()), labels_data(inputs)
    if predictions.keys() != labels.keys() or len(labels) != 121:
        raise ValueError('Prediction and detached label rosters differ')
    identify = identity_function()
    rows = []
    for mid, entry in predictions.items():
        label, stock = labels[mid], entry['stock']
        key = identify(label['smiles'])
        cap = lambda slate: next((i for i, smiles in enumerate(slate, 1) if identify(smiles) == key), 0)
        assert key is not None and key[0] == label['official_identity'][0]
        assert set(entry['arms']) == set(ARMS) and all(Counter(slate) == Counter(stock) for slate in entry['arms'].values())
        rows.append(dict(molecule_id=mid, stock=cap(stock), **{arm: cap(slate) for arm, slate in entry['arms'].items()},
                         paired=entry['paired'], eligible=entry['formula_groups'] > 0,
                         scaffold=describe(label['smiles'])[3]))
    baseline = (sum(r['stock'] == 1 for r in rows), sum(r['stock'] > 0 for r in rows),
                sum(1/r['stock'] for r in rows if r['stock'])/len(rows))
    if baseline[:2] != (85, 108) or not isclose(baseline[2], .7615172706081796, abs_tol=1e-12):
        raise ValueError('Detached grade did not reproduce the original C41 rank summary')
    subsets = dict(all=rows, eligible=[row for row in rows if row['eligible']],
                   matched=[row for row in rows if row['paired'] and row['eligible']])
    comparisons = {(left, right) for left, right in [('real', 'stock'), ('real', 'wrong'), ('real', 'composition'),
                   ('real', 'unconstrained_peaks'), ('stock', 'stock')]}
    groups = {name: {f'{left}_vs_{right}': summary(group, left, right) for left, right in sorted(comparisons)}
              for name, group in subsets.items() if group}
    for group in groups.values():
        for arm in group.values():
            for cutoff in arm['cutoffs'].values():
                cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
    emit(out, GRADE_REPORT, dict(status='scored', cases=121, policy=POLICY, counts={k:len(v) for k,v in subsets.items()},
                                 groups=groups, prediction_sha256=prediction_pin, labels_exported=False,
                                 competition_submission=False))


def build(stage, out, prior):
    from real_trace_build import functions

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    if stage != 'donors' and not re.fullmatch(r'[0-9a-f]{64}', prior or ''):
        raise ValueError('Pin the exact completed previous report SHA-256')
    if stage == 'donors' and prior is not None:
        raise ValueError('The donor curation uses fixed scope without a previous stage')
    dependency = {'donors': ([QUERY, LABELS], [COMP], DONORS, 'make_donors(inputs,out)'),
                  'blind': ([BLIND_QUERY, CONTROL, DONOR_REF], [], PREDICT, f'predict(inputs,out,{prior!r})'),
                  'grade': ([BLIND_REF, LABELS], [], SLUG+'-score', f'grade(inputs,out,{prior!r})')}
    kernels, competitions, slug, command = dependency[stage]
    constants = ('OWNER', 'COMP', 'QUERY', 'LABELS', 'CONTROL', 'DONOR_REF', 'PREDICT', 'DONOR_REPORT', 'DONOR_DATA',
                 'BLIND_REPORT', 'BLIND_DATA', 'GRADE_REPORT', 'PINS', 'ELEMENTS', 'MASS', 'PROTON', 'ELECTRON', 'FIELDS',
                 'DONOR_CAP', 'NEIGHBOURS', 'ARMS', 'POLICY')
    if stage == 'blind':
        constants += ('BLIND_QUERY', 'BLIND_QUERY_SEAL')
    if stage == 'grade':
        constants += ('BLIND_REF',)
    shared = ('digest', 'find', 'encode', 'emit')
    spectrum = ('collision', 'peaks', 'query_data', 'mass_grid', 'tokens', 'raw_tokens', 'chemistry')
    sections = {'donors': (*spectrum, 'labels_data', 'near_copy', 'make_donors'),
                'blind': (*spectrum, 'blind_query_table', 'index_tokens', 'matching', 'weighted_fp', 'read_slate', 'predict'),
                'grade': ('labels_data', 'grade')}
    prefix = '''from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import file_digest,sha256
from math import isclose,isfinite,prod,sqrt
from pathlib import Path
from time import monotonic
import json,re,subprocess,sys
'''
    code = '\n\n'.join((prefix, '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
                         functions(Path(__file__), shared + sections[stage])))
    if stage in ('donors', 'grade'):
        code += '\nfrom rdkit import Chem\nfrom rdkit.Chem.MolStandardize import rdMolStandardize\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
        code += 'TAUT=rdMolStandardize.TautomerEnumerator()\n'
        code += functions(HERE.parent / 'e180_holdout/select.py', ('generic_mol', 'describe'))
    if stage == 'grade':
        code += '\n' + functions(HERE / 'npx_head_protection.py', ('summary',))
        code += '\nimport numpy as np\n'
    helper = (HERE.parent / 'virtual_np/c39_request_cache.py').read_bytes()
    packed, pin = common['pack'](helper)
    payload = ('import base64,sys,tempfile,zlib\nfrom pathlib import Path\nfrom hashlib import sha256\n'
               'inputs=Path("/kaggle/input");out=Path("/kaggle/working")\n'
               + 'with tempfile.TemporaryDirectory(prefix="enveda-khoo-") as directory:\n'
               + f'    data=zlib.decompress(base64.b64decode({packed!r}))\n'
               + f'    if sha256(data).hexdigest()!={pin!r}: raise ValueError("Identity helper changed")\n'
               + '    Path(directory,"c39_request_cache.py").write_bytes(data);sys.path.insert(0,directory)\n'
               + indent(prefix + common['METRIC_BOOTSTRAP'] + '\n' + code + '\n' + command, '    ') + '\n')
    compile(payload, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(payload)
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    competition_sources=competitions, kernel_sources=kernels, dataset_sources=[common['WHEEL'] + '/1'])
    blob = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(blob)
    report = {'donors': DONOR_REPORT, 'blind': BLIND_REPORT, 'grade': GRADE_REPORT}[stage]
    ref = {'donors': DONOR_REF, 'blind': BLIND_REF, 'grade': f'{OWNER}/{slug}/1'}[stage]
    print(json.dumps(dict(ref=ref, runtime_sha256=sha256(payload.encode()).hexdigest(),
                          metadata_sha256=sha256(blob).hexdigest(), observer_output=report)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('donors', 'blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prior')
    args = cli.parse_args()
    build(args.stage, args.out, args.prior)
