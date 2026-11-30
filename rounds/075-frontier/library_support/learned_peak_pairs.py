"""Learn measured peak-pair evidence for source-held-out spectral-library ranking."""

import argparse
from pathlib import Path
from runpy import run_path
import json

OWNER = 'zhuating'
SLUG = 'enveda-075-library-peak-pairs'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
SEED = 751130
FIT_QUERY = ('enveda-np-examples', 'enveda-180')
HELD_QUERY = ('riken', 'pluskal_ms2')
BANK_SOURCES = frozenset(('gnps', 'mona', 'massbank', 'msdial', 'spectraverse'))
PREPARATION_VERSION = 2
ADDUCTS = ('[M+H]+', '[M-H]-')
MAX_QUERY = {'enveda-np-examples': 1200, 'enveda-180': 2800, 'riken': 1000, 'pluskal_ms2': 700}
MAX_REFS = 4
MAX_ALTERNATIVES = 25
PEAKS = 24
PEAK_FEATURES = 8
PAIR_FEATURES = 7
LOCK = .90
TOL = .015
SCANS_COLUMNS = ('ms2_mzs', 'ms2_normalized_intensities')
META_COLUMNS = ('ingest_lib', 'instrument_type', 'normalized_smiles', 'inchikey14',
                'adduct', 'precursor_mz', 'num_peaks')
BLIND_DATA = 'peak_pairs.npz'
BLIND_ROWS = 'peak_pairs_queries.json'
SEAL = 'peak_pairs_seal.json'
WEIGHTS = 'peak_pairs_fit.pt'
PREDICTIONS = 'peak_pairs_predictions.json'
RESULT = 'peak_pairs_result.json'
SCORE_ROWS = 'peak_pairs_ranks.json'
ROLE_SCOPE = 'Official train only. Fit queries Enveda timsTOF, held queries RIKEN/Pluskal FT. Disjoint canonical generic scaffold buckets apply to every query, donor and reference in both roles. Library reference source families are shared across roles; query-source groups are held out. Ranking model sees no dataset, structure, adduct, precursor or candidate identity features.'


def file_sha(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def emit(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
    return file_sha(path)


def pin(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f'Changed pinned input {path.name}')
    return path


def code_hash(value):
    return sha256(value.encode()).hexdigest()


def source_train(inputs):
    path, = (p for p in inputs.rglob('train.parquet') if COMPETITION.lower() in set(map(str.lower, p.parts)))
    return pin(path, TRAIN_SHA)


def chemistry_factory():
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    from rdkit.Chem.MolStandardize import rdMolStandardize

    taut = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=52000)
    def chemistry(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if not mol or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
                return None
            Chem.RemoveStereochemistry(mol)
            normalized = taut.Canonicalize(mol)
            raw_core, canonical_core = (MurckoScaffold.GetScaffoldForMol(v) for v in (mol, normalized))
            if not raw_core.GetNumAtoms() or not canonical_core.GetNumAtoms():
                return None
            raw, canonical = (Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(v))
                              for v in (raw_core, canonical_core))
            if raw != canonical:
                return None
            composition = tuple(sorted(Counter(a.GetSymbol() for a in normalized.GetAtoms()
                                               if a.GetAtomicNum() > 1).items()))
            key = Chem.MolToInchiKey(normalized)[:14]
            if len(key) != 14:
                return None
            scaffold = code_hash('generic-scaffold/' + canonical)
            held = int(scaffold[:12], 16) % 5 < 2
            return code_hash(repr((key, composition))), scaffold, held, CalcMolFormula(normalized), float(CalcExactMolWt(normalized))
        except (ValueError, RuntimeError, TypeError):
            return None

    return chemistry


def channel(row):
    source, device = (norm(row[k]) for k in ('ingest_lib', 'instrument_type'))
    if source in FIT_QUERY and 'tims' in device:
        return source, device
    if source in HELD_QUERY and is_ft(device):
        return source, device
    return None


def is_ft(device):
    return any(x in device for x in ('orbitrap', 'exactive', 'ftms', 'fticr', 'ft-icr', 'fourier'))


def query_roster(train, role, describe):
    source_names = FIT_QUERY if role == 'fit' else HELD_QUERY
    by_source = defaultdict(dict)
    for offset, rows in batches(train, [*META_COLUMNS], allowed=source_names):
        for i, row in rows:
            observed = channel(row)
            if observed is None or not row['inchikey14']:
                continue
            source, device = observed
            index = row['inchikey14'], row['adduct']
            rank = code_hash('scan/' + str(SEED) + '/' + str(offset + i))
            found = by_source[source].get(index)
            if found is None or rank < found[0]:
                by_source[source][index] = rank, offset + i, device, row
    cohort, donors = {}, defaultdict(list)
    summary = Counter()
    for source in source_names:
        identities = set()
        mapping = sorted(by_source[source].values(), key=lambda row: row[0])
        for _, offset, device, row in mapping:
            data = describe(row['normalized_smiles'])
            if data is None or data[2] != (role == 'blind'):
                continue
            key, scaffold, _, formula, mass = data
            row.update(offset=offset, device=device, identity=key, scaffold=scaffold, formula=formula, exact=mass)
            donors[source, device, row['adduct']].append(row)
            if key not in identities and len(identities) < MAX_QUERY[source]:
                identities.add(key)
                mid = code_hash('anonymous-query/' + str(SEED) + '/' + str(offset))[:24]
                cohort[mid] = row
                summary[source] += 1
    controls = {}
    if role == 'blind':
        donor_groups = {group: sorted(rows, key=lambda v: (v['precursor_mz'], v['offset']))
                        for group, rows in donors.items()}
        centers = {k: [v['precursor_mz'] for v in rows] for k, rows in donor_groups.items()}
        for mid, row in cohort.items():
            source = norm(row['ingest_lib'])
            group = source, row['device'], row['adduct']
            mass = row['precursor_mz']
            lo = bisect_left(centers[group], mass * (1. - 1e-5))
            hi = bisect_right(centers[group], mass * (1. + 1e-5))
            choices = [v for v in donor_groups[group][lo:hi] if v['identity'] != row['identity']
                       and v['scaffold'] != row['scaffold']]
            if choices:
                controls[mid] = min(choices, key=lambda v: (abs(v['precursor_mz'] - mass), v['offset']))
    if any(not summary[s] for s in source_names):
        raise ValueError(f'Named query sources absent in preselected {role} roster: {dict(summary)}')
    return cohort, controls, summary


def batches(train, columns, allowed=None):
    import pyarrow as pa
    import pyarrow.compute as pc

    selected = pa.array(sorted(allowed)) if allowed is not None else None
    offset = 0
    for batch in train.iter_batches(batch_size=32768, columns=columns):
        ids = np.arange(len(batch))
        if selected is not None:
            mask = pc.is_in(batch.column('ingest_lib'), value_set=selected).to_numpy(zero_copy_only=False)
            ids = ids[mask]
        indices = batch.column('adduct').to_numpy(zero_copy_only=False)
        p = batch.column('precursor_mz').to_numpy(zero_copy_only=False)
        n = batch.column('num_peaks').to_numpy(zero_copy_only=False)
        ids = ids[np.isin(indices[ids], ADDUCTS) & np.isfinite(p[ids]) & (p[ids] > 40) & (n[ids] >= 4)]
        if len(ids):
            yield offset, zip(ids.tolist(), batch.take(ids).to_pylist(), strict=True)
        offset += len(batch)


def library_index(train, queries, role, describe, ft_blind=False):
    import pyarrow as pa
    import pyarrow.compute as pc

    windows = {}
    for adduct in ADDUCTS:
        rows = sorted((row['precursor_mz'], mid) for mid, row in queries.items() if row['adduct'] == adduct)
        windows[adduct] = np.asarray([x[0] for x in rows]), [x[1] for x in rows]
    bank = defaultdict(lambda: defaultdict(list))
    sources = pa.array(sorted(BANK_SOURCES))
    counters = Counter()
    offset = 0
    for batch in train.iter_batches(batch_size=32768, columns=list(META_COLUMNS)):
        src = pc.is_in(batch.column('ingest_lib'), value_set=sources).to_numpy(zero_copy_only=False)
        p = batch.column('precursor_mz').to_numpy(zero_copy_only=False)
        adduct = batch.column('adduct').to_numpy(zero_copy_only=False)
        hits = np.zeros(len(batch), dtype=bool)
        for name, (masses, _) in windows.items():
            lo = np.searchsorted(masses, (p - .002) / (1. + 1e-5), 'left')
            hi = np.searchsorted(masses, (p + .002) / (1. - 1e-5), 'right')
            hits |= (adduct == name) & (lo < hi)
        indices = np.flatnonzero(src & hits & np.isfinite(p) & (p > 40))
        for i, row in zip(indices.tolist(), batch.take(indices).to_pylist(), strict=True):
            if (row['num_peaks'] or 0) < 4:
                continue
            device = norm(row['instrument_type'])
            if not device or 'unknown' in device or 'unspecified' in device or device in ('none', 'na', 'n/a', 'other'):
                continue
            m = row['precursor_mz']
            masses, mids = windows[row['adduct']]
            lo = np.searchsorted(masses, (m - .002) / (1. + 1e-5), 'left')
            hi = np.searchsorted(masses, (m + .002) / (1. - 1e-5), 'right')
            data = describe(row['normalized_smiles'])
            if data is None or data[2] != (role == 'blind'):
                continue
            key, scaffold, _, formula, exact = data
            order = code_hash('reference/' + str(SEED) + '/' + str(offset + i))
            for mid in mids[lo:hi]:
                q = queries[mid]
                if ('tims' in device or (role == 'blind' and is_ft(device) != ft_blind)
                        or abs(exact - q['precursor_mz'] - NEUTRAL_SHIFT[q['adduct']]) > max(.003, exact * 1e-5)):
                    continue
                rows = bank[mid][key]
                item = (order, offset + i, m, formula, scaffold)
                if len(rows) < MAX_REFS or item < rows[-1]:
                    rows.append(item)
                    rows.sort()
                    del rows[MAX_REFS:]
                counters['candidate_reference_rows'] += 1
        offset += len(batch)
    counters['query_candidate_identities'] = sum(map(len, bank.values()))
    return bank, counters


def fetch(train, offsets, columns):
    ordered = np.asarray(sorted(offsets), dtype=np.int64)
    offset, result = 0, {}
    for batch in train.iter_batches(batch_size=8192, columns=list(columns)):
        end = offset + len(batch)
        i, j = np.searchsorted(ordered, (offset, end))
        if i < j:
            result.update(zip(ordered[i:j].tolist(), batch.take(ordered[i:j] - offset).to_pylist(), strict=True))
        if j == len(ordered):
            break
        offset = end
    if set(result) != set(offsets):
        raise ValueError('Fixed raw row projection is incomplete')
    return result


def matches(query, reference):
    qm, qs = query[:2]
    rm, rs = reference[:2]
    lo = np.searchsorted(rm, qm - TOL, 'left')
    hi = np.searchsorted(rm, qm + TOL, 'right')
    pairs = [(qs[i] * rs[j], i, j) for i in np.flatnonzero(hi > lo) for j in range(lo[i], hi[i])]
    used_q, used_r, keep = set(), set(), []
    for score, i, j in sorted(pairs, reverse=True):
        if i not in used_q and j not in used_r:
            keep.append((score, i, j))
            used_q.add(i)
            used_r.add(j)
    return keep


def pair_data(query, reference, aligned, count, candidates, precursor):
    features = np.zeros((PEAKS, PEAK_FEATURES), np.float32)
    mask = np.zeros(PEAKS, bool)
    qm, qs = query[:2]
    rm, rs = reference[:2]
    qa = np.argsort(np.argsort(-qs, kind='stable'), kind='stable')
    ra = np.argsort(np.argsort(-rs, kind='stable'), kind='stable')
    for k, (score, i, j) in enumerate(aligned[:PEAKS]):
        rarity = min(4., max(0., log((1 + candidates) / (1 + count[i])))) / 4.
        features[k] = qs[i], rs[j], score, qm[i] / precursor, abs(qm[i] - rm[j]) / TOL, rarity, 1. / (qa[i]+1), 1. / (ra[j]+1)
        mask[k] = True
    globals_ = np.asarray((sum(v[0] for v in aligned), min(len(aligned), 40) / 40,
                           sum(qs[i] ** 2 for _, i, _ in aligned), sum(rs[j] ** 2 for _, _, j in aligned),
                           log1p(len(qm)) / 6, log1p(len(rm)) / 6,
                           sum(score * features[k, 5] for k, (score, _, _) in enumerate(aligned[:PEAKS]))),
                          dtype=np.float32)
    return features, mask, globals_


def choose_reference(query, hypotheses, measured, counters):
    selected = []
    for key, pool in hypotheses.items():
        candidates = []
        for _, offset, _, formula, _ in pool:
            reference = measured[offset]
            if reference is None:
                continue
            if copy(query, reference):
                counters['removed_query_copy'] += 1
                continue
            aligned = matches(query, reference)
            if len(aligned) >= 4:
                candidates.append((sum(a[0] for a in aligned), offset, formula, aligned))
        if candidates:
            score, offset, formula, aligned = max(candidates, key=lambda v: (v[0], -v[1]))
            selected.append((score, key, offset, formula, aligned))
    selected.sort(key=lambda v: (-v[0], v[1]))
    return selected[:MAX_ALTERNATIVES]


def feature_view(query, slate, references, precursor, valid=True):
    if not valid:
        empty = np.empty(0, dtype=np.float64)
        return [pair_data((empty, empty), references[offset], (), empty, len(slate), precursor)
                for _, _, offset, _, _ in slate]
    frequency = np.zeros(len(query[0]), dtype=np.int32)
    for _, _, _, _, aligned in slate:
        frequency[[i for _, i, _ in aligned]] += 1
    return [pair_data(query, references[offset], aligned, frequency, len(slate), precursor)
            for _, _, offset, _, aligned in slate]


def build_features(train, queries, controls, bank, role):
    raw_offsets = {row['offset'] for row in (*queries.values(), *controls.values())}
    masses = {row['offset']: row['precursor_mz'] for row in (*queries.values(), *controls.values())}
    for by_key in bank.values():
        for refs in by_key.values():
            for _, offset, m, _, _ in refs:
                masses[offset] = m
    measured = fetch(train, set(masses), SCANS_COLUMNS)
    for offset, row in measured.items():
        measured[offset] = peaks(dict(row, precursor_mz=masses[offset]), offset in raw_offsets)
    rows, tensors = {}, defaultdict(list)
    counters = Counter()
    for mid, row in sorted(queries.items()):
        qspec = measured[row['offset']]
        if qspec is None:
            counters['unusable_query_peaks'] += 1
            continue
        donor = controls.get(mid)
        wrong = measured[donor['offset']] if donor is not None else None
        slate = choose_reference(qspec, bank.get(mid, {}), measured, counters)
        start = len(tensors['real'])
        index = {key: i for i, (_, key, _, _, _) in enumerate(slate)}
        truth = row['identity']
        if role == 'fit':
            if truth not in index or not any(key != truth and formula == row['formula']
                                              for _, key, _, formula, _ in slate):
                counters['fit_no_true_reference_or_isomer'] += 1
                continue
            rows[mid] = dict(start=start, size=len(slate), truth=index[truth],
                             isomer=[i for i, (_, key, _, f, _) in enumerate(slate) if key != truth and f == row['formula']])
        else:
            rows[mid] = dict(start=start, size=len(slate), offset=row['offset'],
                             candidate_ids=[key for _, key, _, _, _ in slate], formulas=[f for _, _, _, f, _ in slate],
                             source=norm(row['ingest_lib']), scaffold=row['scaffold'],
                             masked_control=wrong is not None, control_offset=donor['offset'] if wrong is not None else None)
        precursor = row['precursor_mz']
        tensors['real'].extend(feature_view(qspec, slate, measured, precursor))
        if role == 'blind':
            if wrong is None:
                tensors['wrong'].extend(feature_view(qspec, slate, measured, precursor, valid=False))
            else:
                replacements = [(s, k, o, f, () if copy(wrong, measured[o]) else matches(wrong, measured[o]))
                                for s, k, o, f, _ in slate]
                tensors['wrong'].extend(feature_view(wrong, replacements, measured, precursor))
            tensors['zero'].extend(feature_view(qspec, slate, measured, precursor, valid=False))
    for key in tensors:
        if not tensors[key]:
            raise ValueError(f'No usable {role}/{key} candidate comparisons')
    return rows, tensors, counters


def prep(inputs, out, role):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official metric RDKit is required')
    train = pq.ParquetFile(source_train(inputs))
    if train.metadata.num_rows != 2539608:
        raise ValueError('Unexpected official train row count')
    describe = chemistry_factory()
    queries, controls, census = query_roster(train, role, describe)
    print(json.dumps(dict(stage='query_census', role=role, sources=census, controls=len(controls))), flush=True)
    bank, counts = library_index(train, queries, role, describe)
    print(json.dumps(dict(stage='candidate_census', role=role, counts=counts)), flush=True)
    rows, tensors, choices = build_features(train, queries, controls, bank, role)
    if (role == 'fit' and len(rows) < 30) or (role == 'blind' and len(rows) < 80):
        raise ValueError(f'Insufficient no-leak coverage for {role}: {len(rows)}; {choices}')
    row_pin = emit(out / BLIND_ROWS, rows)
    arrays = {}
    for view, group in tensors.items():
        x, m, g = zip(*group, strict=True)
        arrays.update({view+'_x': np.stack(x), view+'_mask': np.stack(m), view+'_g': np.stack(g)})
    np.savez_compressed(out / BLIND_DATA, **arrays)
    seal = dict(status='sealed', role=role, source_sha256=TRAIN_SHA, scope=ROLE_SCOPE,
                label_columns=('truth', 'isomer') if role == 'fit' else (), query_sources=list(census),
                coverage=dict(sampled=sum(census.values()), usable=len(rows), spectra_pairs=len(tensors['real']),
                              held_wrong_controls=sum(r['masked_control'] for r in rows.values()) if role == 'blind' else 0),
                candidate_census=dict(counts), preparation=dict(choices), competition_submission=False,
                outputs={BLIND_ROWS: row_pin, BLIND_DATA: file_sha(out / BLIND_DATA)})
    emit(out / SEAL, seal)
    print(json.dumps(seal), flush=True)


def kernel_file(inputs, ref, filename):
    slug = ref.split('/')[1]
    path, = (candidate for candidate in inputs.rglob(filename) if slug in candidate.parts)
    return path


def read_preparation(inputs, spec, role):
    path = kernel_file(inputs, spec['ref'], SEAL)
    seal = json.loads(pin(path, spec['sha256']).read_bytes())
    if (seal['status'] != 'sealed' or seal['role'] != role or seal['source_sha256'] != TRAIN_SHA
            or seal['scope'] != ROLE_SCOPE or seal['competition_submission'] is not False
            or set(seal['outputs']) != {BLIND_ROWS, BLIND_DATA}
            or tuple(seal['query_sources']) != (FIT_QUERY if role == 'fit' else HELD_QUERY)):
        raise ValueError(f'Invalid pinned {role} preparation')
    raw = pin(path.with_name(BLIND_ROWS), seal['outputs'][BLIND_ROWS])
    rows = json.loads(raw.read_bytes())
    if not rows or len(rows) != seal['coverage']['usable']:
        raise ValueError(f'Prepared {role} roster incomplete')
    for row in rows.values():
        if ('truth' in row) != (role == 'fit'):
            raise ValueError(f'Invalid labels for {role}')
    count = sum(r['size'] for r in rows.values())
    if count != seal['coverage']['spectra_pairs']:
        raise ValueError('Reference windows do not cover all prepared spectra')
    offset = 0
    for row in rows.values():
        if row['start'] != offset or not (0 <= row['size'] <= MAX_ALTERNATIVES):
            raise ValueError('Candidate ranges do not partition the feature tensor')
        offset += row['size']
    data = pin(path.with_name(BLIND_DATA), seal['outputs'][BLIND_DATA])
    return rows, data, seal


def read_arrays(path, count, views):
    archive = np.load(path, allow_pickle=False)
    expected = {view + suffix for view in views for suffix in ('_x', '_mask', '_g')}
    if set(archive.files) != expected:
        raise ValueError('The requested views and sealed features differ')
    output = {}
    for view in views:
        arrays = tuple(archive[view + s] for s in ('_x', '_mask', '_g'))
        x, mask, g = arrays
        if (x.shape != (count, PEAKS, PEAK_FEATURES) or mask.shape != (count, PEAKS)
                or g.shape != (count, PAIR_FEATURES) or mask.dtype != bool
                or not np.isfinite(x).all() or not np.isfinite(g).all()):
            raise ValueError('A frozen feature tensor is invalid')
        output[view] = arrays
    archive.close()
    return output


def network(arm):
    import torch
    from torch import nn

    class PeakPairs(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = arm
            if arm == 'peaks':
                self.encode = nn.Sequential(nn.Linear(PEAK_FEATURES, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
            width = PAIR_FEATURES + (32 if arm == 'peaks' else 0)
            self.head = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, x, ok, g):
            if self.arm == 'peaks':
                t = self.encode(x) * ok.unsqueeze(-1)
                aggregate = t.sum(-2) / ok.sum(-1).clamp(min=1).unsqueeze(-1)
                maximum = t.masked_fill(~ok.unsqueeze(-1), -torch.inf).amax(-2)
                maximum = torch.where(ok.any(-1, keepdim=True), maximum, torch.zeros_like(maximum))
                features = torch.cat((g, aggregate, maximum), -1)
            else:
                features = g
            return 5 * g[..., 0] + self.head(features).squeeze(-1)

    if arm not in ('global', 'peaks'):
        raise ValueError(f'Unknown learned arm {arm}')
    return PeakPairs()


def fit(inputs, out, refs):
    import torch
    from torch.nn.functional import cross_entropy

    if not torch.cuda.is_available():
        raise RuntimeError('A Kaggle GPU is required for the one-time learned fit')
    start = monotonic()
    seen, data, input_seal = read_preparation(inputs, refs['prep-fit'], 'fit')
    count = input_seal['coverage']['spectra_pairs']
    arrays = read_arrays(data, count, ('real',))['real']
    tensors = tuple(torch.from_numpy(a).to('cuda') for a in arrays)
    idx, labels = [], []
    for row in seen.values():
        options = [row['truth'], *row['isomer']]
        if (not 2 <= len(options) <= row['size'] or len(set(options)) != len(options)
                or min(options) < 0 or max(options) >= row['size']):
            raise ValueError('Listwise training contrasts require measured same-formula isomers')
        idx.append([row['start'] + s for s in options] + [-1] * (MAX_ALTERNATIVES - len(options)))
        labels.append(0)
    windows = torch.as_tensor(idx, device='cuda')
    targets = torch.as_tensor(labels, dtype=torch.long, device='cuda')
    fits, losses = {}, {}
    for arm in ('global', 'peaks'):
        torch.manual_seed(SEED)
        permutation = torch.Generator().manual_seed(SEED)
        model = network(arm).to('cuda')
        optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        losses[arm] = []
        for _ in range(24):
            total = 0.
            for batch in torch.randperm(len(idx), generator=permutation).split(96):
                batch = batch.to('cuda')
                w = windows[batch]
                logits = model(*(a[w.clamp_min(0)] for a in tensors)).masked_fill(w < 0, -torch.inf)
                loss = cross_entropy(logits, targets[batch])
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
                total += float(loss.detach()) * len(batch)
            losses[arm].append(total / len(idx))
        if not all(isfinite(loss) for loss in losses[arm]):
            raise FloatingPointError(f'Nonfinite {arm} fit')
        fits[arm] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(fits, out / WEIGHTS)
    report = dict(status='sealed', role='weights', source_sha256=TRAIN_SHA, fit_ref=refs['prep-fit'],
                  fits=len(idx), losses=losses, seconds=monotonic()-start,
                  device=torch.cuda.get_device_name(0), epochs=24, seed=SEED,
                  scope=ROLE_SCOPE, competition_submission=False, outputs={WEIGHTS:file_sha(out/WEIGHTS)})
    emit(out / SEAL, report)
    print(json.dumps(report), flush=True)


def rank_slate(cosine, formulas, logits, lock=LOCK):
    stock = list(range(len(cosine)))
    if not stock or cosine[0] >= lock:
        return stock
    allowed = [i for i in stock[:5] if formulas[i] == formulas[0] and cosine[i] >= cosine[0] - .15]
    winner = max(allowed, key=lambda i: (float(logits[i]), -i))
    if logits[winner] > logits[0]:
        stock[0], stock[winner] = stock[winner], stock[0]
    return stock


def predict(inputs, out, refs):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('A Kaggle GPU is required for matched-peak scoring')
    blind, features, bs = read_preparation(inputs, refs['prep-blind'], 'blind')
    wpath = kernel_file(inputs, refs['fit']['ref'], SEAL)
    wseal = json.loads(pin(wpath, refs['fit']['sha256']).read_bytes())
    if (wseal['role'] != 'weights' or wseal['status'] != 'sealed' or wseal['source_sha256'] != TRAIN_SHA
            or wseal['scope'] != ROLE_SCOPE or wseal['fit_ref']['ref'] != f'{OWNER}/{SLUG}-prep-fit/{PREPARATION_VERSION}'
            or wseal['competition_submission'] is not False):
        raise ValueError('Wrong fit role or unseen feature protocol')
    weights = torch.load(pin(wpath.with_name(WEIGHTS), wseal['outputs'][WEIGHTS]), map_location='cpu', weights_only=True)
    count = bs['coverage']['spectra_pairs']
    arms = ('global', 'peaks')
    views = ('real', 'wrong', 'zero')
    arrays = read_arrays(features, count, views)
    full = {}
    with torch.inference_mode():
        for arm in arms:
            model = network(arm).to('cuda').eval()
            model.load_state_dict(weights[arm], strict=True)
            for view, tensors in arrays.items():
                scores = [model(*(torch.from_numpy(a[i:i+512]).to('cuda') for a in tensors)).cpu().numpy()
                          for i in range(0, count, 512)]
                full[f'{arm}_{view}'] = np.concatenate(scores)
    if any(not np.isfinite(score).all() for score in full.values()):
        raise FloatingPointError('A held score is nonfinite')
    predictions = {}
    for mid, row in blind.items():
        start, size = row['start'], row['size']
        selection = slice(start, start+size)
        g = arrays['real'][2][selection]
        cosine = g[:, 0]
        formulas = row['formulas']
        if len(formulas) != size or len(set(row['candidate_ids'])) != size or np.any(cosine[1:] > cosine[:-1] + 1e-7):
            raise ValueError('Candidate pool no longer reproduces the APEX-style cosine order')
        stock = list(range(size))
        orders = {'cosine': stock, 'rarity': rank_slate(cosine, formulas, cosine+.20*g[:, -1])}
        for name, values in full.items():
            if name.endswith('_wrong') and not row['masked_control']:
                orders[name] = stock
            else:
                orders[name] = rank_slate(cosine, formulas, values[selection])
        if size:
            if any(sorted(order) != stock for order in orders.values()):
                raise ValueError('Candidate members changed under learned scores')
            if cosine[0] >= LOCK and any(order != stock for order in orders.values()):
                raise ValueError('Strong measured reference lost its original ordering')
        predictions[mid] = dict(orders=orders, cosine=cosine.tolist())
    seal = dict(status='sealed', role='prediction', scope=ROLE_SCOPE, source_sha256=TRAIN_SHA,
                refs=refs, hold_cases=len(blind), visibility='no holdout truth mounted',
                outputs={PREDICTIONS:emit(out/PREDICTIONS, predictions)}, competition_submission=False)
    emit(out / SEAL, seal)
    print(json.dumps(seal), flush=True)


def metrics(rows, arm, baseline):
    def rr(rank):
        return 1/rank if 0 < rank <= MAX_ALTERNATIVES else 0.

    n = len(rows)
    if not n:
        return {'n': 0}
    stock, ranked = zip(*((r[baseline], r[arm]) for r in rows), strict=True)
    groups = defaultdict(list)
    for row, a, b in zip(rows, stock, ranked, strict=True):
        groups[row['scaffold']].append(rr(b) - rr(a))
    delta = np.asarray([sum(v) for v in groups.values()])
    size = np.asarray([len(v) for v in groups.values()])
    sample = np.random.default_rng(SEED).integers(0, len(groups), (2000,len(groups)))
    return dict(n=n, mrr25=sum(map(rr,ranked))/n, delta_mrr25=float(delta.sum()/n),
                paired_scaffold_ci95=np.quantile(delta[sample].sum(1)/size[sample].sum(1),(.025,.975)).tolist(),
                top1=sum(r==1 for r in ranked), top1_gain=sum(a!=1 and b==1 for a,b in zip(stock,ranked,strict=True)),
                top1_loss=sum(a==1 and b!=1 for a,b in zip(stock,ranked,strict=True)),
                top25=sum(r>0 for r in ranked))


def grade(inputs, out, refs):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official metric RDKit is required for scoring')
    hold, _, bs = read_preparation(inputs, refs['prep-blind'], 'blind')
    p = kernel_file(inputs, refs['predict']['ref'], SEAL)
    ps = json.loads(pin(p, refs['predict']['sha256']).read_bytes())
    if (ps['status'] != 'sealed' or ps['role'] != 'prediction' or ps['refs']['prep-blind'] != refs['prep-blind']
            or ps['source_sha256'] != TRAIN_SHA or ps['scope'] != ROLE_SCOPE or ps['hold_cases'] != len(hold)
            or ps['competition_submission'] is not False):
        raise ValueError('Prediction does not bind the exact blind source')
    predicted = json.loads(pin(p.with_name(PREDICTIONS), ps['outputs'][PREDICTIONS]).read_bytes())
    if predicted.keys() != hold.keys():
        raise ValueError('Prediction coverage must retain the entire held spectrum roster')
    train = pq.ParquetFile(source_train(inputs))
    offsets = {r['offset'] for r in hold.values()} | {r['control_offset'] for r in hold.values() if r['masked_control']}
    raw = fetch(train, offsets, META_COLUMNS)
    describe = chemistry_factory()
    scored = []
    arms = ('cosine','rarity','global_real','peaks_real','global_wrong','peaks_wrong','global_zero','peaks_zero')
    for mid, row in hold.items():
        q = raw[row['offset']]
        truth, scaffold, held, truth_formula, _ = describe(q['normalized_smiles'])
        device = channel(q)
        if (not held or scaffold != row['scaffold'] or device is None or device[0] != row['source']
                or mid != code_hash('anonymous-query/' + str(SEED) + '/' + str(row['offset']))[:24]):
            raise ValueError('Independent grading inputs differ from the source-held roster')
        if row['masked_control']:
            swap = raw[row['control_offset']]
            donor_key, donor_scaffold, donor_held, _, _ = describe(swap['normalized_smiles'])
            if (not donor_held or donor_key == truth or donor_scaffold == scaffold
                    or channel(swap) != device or swap['adduct'] != q['adduct']
                    or abs(swap['precursor_mz'] - q['precursor_mz']) > q['precursor_mz']*1.000001e-5):
                raise ValueError('Wrong-spectrum control was not independent and matched in mass')
        identities, formulas = row['candidate_ids'], row['formulas']
        data = predicted[mid]
        cosine, orders = data['cosine'], data['orders']
        stock = list(range(len(identities)))
        if (set(orders) != set(arms) or orders['cosine'] != stock or len(cosine) != len(identities)
                or len(cosine) != len(formulas)):
            raise ValueError('Invalid prediction arms or fixed list dimensions')
        observed = identities.index(truth) if truth in identities else None
        protected = bool(stock and cosine[0] >= LOCK)
        eligible = bool(observed is not None and observed < 5 and formulas[observed] == formulas[0]
                        and cosine[observed] >= cosine[0] - .15 and not protected)
        if observed is not None and formulas[observed] != truth_formula:
            raise ValueError('Paired formula differs from official canonical identity evidence')
        record = dict(id=mid, source=row['source'], scaffold=scaffold, protected=protected, same_formula_isomer=(
                              observed is not None and sum(f==truth_formula for f in formulas) >= 2),
                      same_mass_wrong=row['masked_control'], possible_head_gain=bool(eligible and observed != 0),
                      candidate_count=len(stock))
        for arm, slate in orders.items():
            if sorted(slate) != stock or (protected and slate != stock):
                raise ValueError('A grade exposed candidate changes or a moved protected identity')
            if stock and slate != stock:
                pos = slate[0]
                expected = stock.copy()
                expected[0], expected[pos] = expected[pos], expected[0]
                if (pos >= 5 or formulas[pos] != formulas[0] or cosine[pos] < cosine[0]-.15
                        or expected != slate):
                    raise ValueError('The measured-lock one-swap policy differs')
            record[arm] = slate.index(observed)+1 if observed is not None else 0
            record[arm+'_swap'] = slate != stock
        scored.append(record)
    strata = {'overall': scored, 'weak': [r for r in scored if not r['protected']],
              'known_and_isomer': [r for r in scored if r['same_formula_isomer']],
              'same_mass_wrong': [r for r in scored if r['same_mass_wrong']]}
    strata.update({source: [r for r in scored if r['source'] == source] for source in HELD_QUERY})
    reports = {name: {arm: metrics(group, arm, 'cosine') for arm in arms} for name, group in strata.items()}
    paired = {arm: {control:metrics(strata['same_mass_wrong'], arm+'_real', arm+'_'+control)
                    for control in ('wrong','zero')} for arm in ('global','peaks')}
    result = dict(status='scored', role='grade', scope=ROLE_SCOPE, inputs=refs, official_training_sha256=TRAIN_SHA,
                  cases=len(scored), candidate_reference_coverage=sum(r['cosine']>0 for r in scored),
                  support_upper_bound=sum(r['possible_head_gain'] for r in scored),
                  max_gate_delta_mrr25=sum((1-1/r['cosine']) for r in scored if r['possible_head_gain'])/len(scored),
                  held_protected=sum(r['protected'] for r in scored), strata=reports, paired_control=paired,
                  zero_scope='Freeze measured candidate pool, original confidence gate and reference observations, blank all query peaks.',
                  rows=emit(out/SCORE_ROWS, scored), competition_submission=False)
    emit(out / RESULT, result)
    print(json.dumps(result), flush=True)


def package(stage, out, pins):
    import ast
    from hashlib import sha256
    import re

    here = Path(__file__).resolve().parent
    common = run_path(str(here.parent / 'virtual_np/build.py'))
    private_image = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
    deps = {'prep-fit': (), 'prep-blind': (), 'fit': ('prep-fit',), 'predict': ('prep-blind', 'fit'),
            'grade': ('prep-blind', 'predict')}[stage]
    if set(deps) != pins.keys() or any(not re.fullmatch('[0-9a-f]{64}', p) for p in pins.values()):
        raise ValueError(f'Expected immutable seal hashes for {deps}')
    refs = {name: dict(ref=f"{OWNER}/{SLUG}-{name}/{PREPARATION_VERSION if name.startswith('prep-') else 1}",
                       sha256=pins[name]) for name in deps}
    slug = f'{SLUG}-{stage}'
    gpu = stage in ('fit', 'predict')
    original = (here / 'run.py').read_text()
    methods = {node.name: ast.get_source_segment(original, node) for node in ast.parse(original).body
               if isinstance(node, ast.FunctionDef) and node.name in ('norm', 'peaks', 'dot', 'copy')}
    own = Path(__file__).read_text().split('\ndef package(', 1)[0]
    setup = ('import subprocess,sys\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n'
             'from bisect import bisect_left,bisect_right\nfrom collections import defaultdict,Counter\n'
             'from functools import lru_cache\nfrom math import log,log1p,isfinite\nfrom time import monotonic\nimport numpy as np\n'
             'import pyarrow.parquet as pq\ninputs=Path(\'/kaggle/input\')\nout=Path(\'/kaggle/working\')')
    call = f'prep(inputs,out,{stage.removeprefix("prep-")!r})' if stage.startswith('prep-') else f'{stage}(inputs,out,{refs!r})'
    chemistry = '' if gpu else common['METRIC_BOOTSTRAP'] + '\nfrom rdkit import Chem\n'
    code = '\n\n'.join((setup, chemistry,
                          'NEUTRAL_SHIFT={"[M+H]+":-1.007276,"[M-H]-":1.007276}',
                          *methods.values(), own, call)) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_internet=False, enable_gpu=gpu,
                    kernel_sources=[v['ref'] for v in refs.values()],
                    dataset_sources=[common['WHEEL']+'/1'] if not gpu else [],
                    competition_sources=[COMPETITION] if stage in ('prep-fit', 'prep-blind', 'grade') else [],
                    docker_image=private_image if gpu else common['IMAGE'])
    if gpu:
        metadata['machine_shape'] = 'NvidiaTeslaT4'
    out.mkdir(parents=True, exist_ok=False)
    (out/'run.py').write_text(code)
    raw = json.dumps(metadata, indent=2) + '\n'
    (out/'kernel-metadata.json').write_text(raw)
    version = PREPARATION_VERSION if stage.startswith('prep-') else 1
    return dict(ref=f"{metadata['id']}/{version}", stage=stage, mounts=refs, scope=ROLE_SCOPE,
                runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest(), source_sha256=sha256(own.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prep-fit', 'prep-blind', 'fit', 'predict', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--pin', action='append', default=[])
    args = cli.parse_args()
    print(json.dumps(package(args.stage, args.out, dict(s.split('=', 1) for s in args.pin))))
