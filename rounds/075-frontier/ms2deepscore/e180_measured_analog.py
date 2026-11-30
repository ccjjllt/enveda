"""Evaluate the author MS2DeepScore on fixed E18057 PubChem candidates with measured analogs."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e18057-ms2ds-measured-analog'
BLIND = 'jiyujia/enveda-075-e180-nonprotonated-blind/2'
SAFE = 'jiyujia/enveda-075-e180-curated-refs/1'
C34 = 'jiyujia/enveda-075-pubchem-e18057-allfp/1'
LABELS = 'jiyujia/enveda-075-e180-nonprotonated-select/2'
QUERY_PIN = '1bf6570d2684bd6f6c831daa08598503d892d75b3bc8dd6be4347e9c63370235'
SAFE_PIN = '6b78f5efb1693415f9db7f6e45bd026dff5114873f7850ce053cce4bc273dad0'
C34_PIN = '617c776ae0101437e79c536b0a9c2e27c04abae8be9931dd4ecb992fcbe8c649'
CANDIDATE_PIN = 'e1cb3d91fdfe8c28ac11119f1e80586302dc7a4b0f5292e517bcdb58f9c3ccbb'
LABEL_PIN = 'd6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552'
PREDICTIONS = 'e18057_ms2ds_measured_analog_predictions.json'
SEAL = 'e18057_ms2ds_measured_analog_seal.json'
RESULT = 'e18057_ms2ds_measured_analog_result.json'
ROUTES = ('catalog_top5', 'fiddle_top5', 'shifted_fiddle_top5', 'c34_mass_top5')
TRAIN = ('masaryk', 'pluskal_ms2', 'riken')
FAMILIES = (*TRAIN, 'gnps', 'massbank')
ARMS = ('real', 'donor', 'donor_query_precursor')
PROTON = 1.007276466621
WATER = 18.010564684
SHIFTS = {
    '[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.989218,
    '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
    '[M-H2O+H]+': PROTON-WATER, '[M-H2O-H]-': -PROTON-WATER,
    '[M-2H2O+H]+': PROTON-2*WATER, '[M+CH2O2-H]-': 46.005479304-PROTON,
    '[M+Cl]-': 34.968852682+.000548580,
}
GROUP_BUDGET = 8
PHYSICAL_BUDGET = 16
ANCHOR_BUDGET = 4
TARGET_BUDGET = 25
MAX_ANALOG_DA = 25.
MAX_DONOR_DA = 10.
POLICY = (
    'Official metric identity union of four strict native-mass C34 top-100 routes. Freeze C34 top-25 '
    'membership for the primary rerank, with the same deeper union as a diagnostic. Each training '
    'source contributes at most eight evenly spaced parquet row groups. Within 25 Da, shortlist '
    '16 distinct connectivity keys per named source or external bank by neutral mass, preferring '
    'measured matching polarity on exact mass ties. Select four distinct keys per family by symmetric '
    'maximum query/donor fragment and neutral-loss cosine. The source-masked curation is frozen. '
    'Real and control get the same labeled-reference structures, candidate members, dominant ion, '
    'and scan count. Match the nearest distinct bag of that ion within 10 Da before scoring. Retain '
    'actual donor precursor as one control and replace precursor-only metadata with the ordered '
    'actual query precursor in a second control. For each candidate, minimize mean squared discrepancy '
    'between official spectral MS2DeepScore and structure Daylight 4096 Tanimoto to each anchor.'
)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def locate(inputs, source, name):
    hits = [path for path in inputs.rglob(name) if source.split('/')[1] in path.parts]
    if len(hits) != 1:
        raise ValueError(f'{source}/{name}: found {len(hits)} matches')
    return hits[0]


def checked(path, seal):
    if digest(path) != seal:
        raise ValueError(f'File digest differs for {path.name}')
    return path


def emit(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, separators=(',', ':'), sort_keys=True) + '\n')
    return digest(path)


def c34_orders(inputs, identify):
    path = locate(inputs, C34, 'e18057_pubchem_allfp_seal.json')
    seal = json.loads(checked(path, C34_PIN).read_bytes())
    if (seal['status'], seal['cases'], seal['source_rows'], seal['full_bits'], seal['native_ppm'],
            seal['rankings_sha256']) != ('sealed', 57, 856464, 10226, 10, CANDIDATE_PIN):
        raise ValueError('Wrong blind C34 prediction scope')
    orders = json.loads(checked(path.with_name('e18057_pubchem_allfp_predictions.json'), CANDIDATE_PIN).read_bytes())
    out = {}
    for query, routes in sorted(orders.items()):
        if set(routes) != set(ROUTES):
            raise ValueError(f'{query}: wrong frozen C34 route set')
        candidates = [row for route in ROUTES for row in routes[route]['native_10ppm']['full_top100']]
        out[query] = {}
        for row in sorted(candidates, key=lambda r: (-r['full_score'], r['source_ordinal'], r['smiles'])):
            key = identify(row['smiles'])
            if key is None or not isfinite(row['full_score']) or row['source_ordinal'] <= 0:
                raise ValueError(f'{query}: invalid frozen C34 candidate record')
            out[query].setdefault(key, row['smiles'])
        out[query] = list(out[query].values())
    if len(out) != 57:
        raise ValueError('Wrong frozen C34 query count')
    return out


def peaks(mzs, intensities, precursor, mode):
    import numpy as np

    mz = np.asarray(mzs, dtype=float)
    weight = np.asarray(intensities, dtype=float)
    if mode not in ('positive', 'negative') or not 0 < precursor < float('inf') or mz.shape != weight.shape:
        return None
    mask = np.isfinite(mz) & np.isfinite(weight) & (mz > 0) & (weight > 0)
    mz, weight = mz[mask], weight[mask]
    if np.count_nonzero((mz >= 10) & (mz < 1000)) < 3:
        return None
    order = np.argsort(mz, kind='stable')
    return [float(precursor), mode, mz[order].tolist(), (weight[order] / weight.max()).tolist()]


def query_bags(inputs):
    import pyarrow.parquet as pq

    path = checked(locate(inputs, BLIND, 'test.parquet'), QUERY_PIN)
    cols = ['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode', 'precursor_mz',
            'ms2_mzs', 'ms2_normalized_intensities']
    rows = pq.read_table(path, columns=cols).to_pylist()
    by_ion = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda r: r['spectrum_id']):
        ion, mode = r['adduct'], r['ionization_mode']
        spectrum = peaks(r['ms2_mzs'], r['ms2_normalized_intensities'], r['precursor_mz'], mode)
        if ion not in SHIFTS or ion == '[M+H]+' or mode != ('positive' if ion.endswith('+') else 'negative'):
            raise ValueError('Unrecognized frozen E18057 ion')
        by_ion[r['molecule_id']][ion].append(spectrum)
    if len(rows) != 201 or len(by_ion) != 57:
        raise ValueError('Unrecognized E18057 query scope')
    dominant = {q: min(bags, key=lambda name: (-len(bags[name]), name)) for q, bags in by_ion.items()}
    # Check bag matching on original scan counts. Invalid/empty spectra disable the affected pair.
    def mass(bag, ion):
        valid = [p[0] for p in bag if p is not None]
        return median(valid) - SHIFTS[ion] if valid else float('nan')

    out = {}
    for q, ion in sorted(dominant.items()):
        scans = by_ion[q][ion]
        center = mass(scans, ion)
        links = [(abs(mass(bags[ion], ion) - center), k) for k, bags in by_ion.items()
                 if q != k and ion in bags and len(scans) == len(bags[ion])
                 and all(p is not None for p in bags[ion])]
        delta, donor = min(((d, k) for d, k in links if isfinite(d)), default=(float('inf'), None))
        valid_scans = all(p is not None for p in scans)
        donor = donor if delta <= MAX_DONOR_DA and valid_scans else None
        donor_scans = by_ion[donor][ion] if donor else []
        if donor and any(x[2:] == y[2:] for x in scans for y in donor_scans):
            raise ValueError('The designated wrong-spectrum donor repeats the tested spectrum')
        out[q] = dict(ion=ion, mass=center if isfinite(center) else None, scans=len(scans),
                      donor=donor, donor_gap=delta if donor else None,
                      real=scans if valid_scans else [], donor_spectra=donor_scans)
    return out


def physical_spectrum(spectrum):
    from math import sqrt

    precursor, _, mzs, weights = spectrum
    result = ({}, {})
    for mz, weight in zip(mzs, weights, strict=True):
        if not 10 <= mz < 1000:
            continue
        for table, coord in zip(result, (mz, precursor-mz), strict=True):
            if coord < 0:
                continue
            b = round(coord / .05)
            table[b] = max(table.get(b, 0.), sqrt(weight))
    for table in result:
        norm = sqrt(sum(w*w for w in table.values()))
        for k in table:
            table[k] /= norm
    return result


def physical_similarity(left, right):
    return sum(sum(w * b.get(k, 0.) for k, w in a.items()) for a, b in zip(left, right, strict=True)) / 2


def training_metadata(path):
    import numpy as np
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    groups_by_source = {source: [] for source in TRAIN}
    for g in range(f.num_row_groups):
        counts = Counter(f.read_row_group(g, columns=['ingest_lib']).column('ingest_lib').to_pylist())
        if counts.keys() - set(TRAIN):
            raise ValueError('Unexpected source in curated train')
        for source in counts:
            groups_by_source[source].append(g)
    if f.metadata.num_rows != 875404 or not all(groups_by_source.values()):
        raise ValueError('Unexpected curated train row groups')
    columns = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'precursor_mz', 'adduct', 'ionization_mode']
    metadata = {source: [] for source in TRAIN}
    for source, groups in groups_by_source.items():
        selected = [groups[i] for i in np.linspace(0, len(groups)-1, min(GROUP_BUDGET, len(groups)), dtype=int)]
        for group in selected:
            for idx, row in enumerate(f.read_row_group(group, columns=columns).to_pylist()):
                if row['ingest_lib'] != source:
                    continue
                precursor, ion, mode = row['precursor_mz'], row['adduct'], row['ionization_mode']
                if (precursor is None or not 0 < precursor < float('inf') or ion not in SHIFTS
                        or mode != ('positive' if ion.endswith('+') else 'negative')):
                    continue
                metadata[source].append((precursor-SHIFTS[ion], row['inchikey14'], row['normalized_smiles'],
                                         float(precursor), mode, (group, idx)))
    return f, metadata


def external_metadata(paths):
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    @lru_cache(maxsize=9000)
    def structure(smiles):
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        return (CalcExactMolWt(mol), Chem.MolToInchiKey(mol)[:14]) if mol is not None else (None, None)

    mg = pq.ParquetFile(paths['gnps/ext_meta.parquet'])
    mb = pq.ParquetFile(paths['massbank/spectra.parquet'])
    gmz = np.load(paths['gnps/ext_mz.npy'], mmap_mode='r')
    gi = np.load(paths['gnps/ext_in.npy'], mmap_mode='r')
    if gmz.shape != (5170, 128) or gmz.shape != gi.shape or mg.metadata.num_rows != 5170 or mb.metadata.num_rows != 3235:
        raise ValueError('Wrong external curated reference size')
    gh = next(name for name in ('ionization_mode', 'ion_mode', 'ionmode') if name in mg.schema_arrow.names)
    output = {'gnps': [], 'massbank': []}
    for family, pf, smiles_col, mode_col in [('gnps', mg, 'normalized_smiles', gh), ('massbank', mb, 'smiles', 'ion_mode')]:
        for idx, row in enumerate(pf.read(columns=[smiles_col, mode_col, 'precursor_mz']).to_pylist()):
            mode = {'p': 'positive', 'n': 'negative', 'pos': 'positive', 'neg': 'negative',
                    'positive': 'positive', 'negative': 'negative', '+': 'positive', '-': 'negative'}.get(
                        str(row[mode_col]).strip().lower())
            precursor, smiles = row['precursor_mz'], row[smiles_col]
            mass, key = structure(smiles)
            if mode and precursor is not None and 0 < precursor < float('inf') and mass and len(key) == 14:
                output[family].append((mass, key, smiles, float(precursor), mode, idx))
    return output, (gmz, gi, mb)


def shortlist(metadata, queries):
    import numpy as np

    picks = {q: {} for q in queries}
    for family, rows in metadata.items():
        masses = np.asarray([r[0] for r in rows])
        polarity = np.asarray([r[4] for r in rows])
        for q, query in queries.items():
            chosen = []
            picks[q][family] = chosen
            if not query['real']:
                continue
            mode = query['real'][0][1]
            gap = np.abs(masses-query['mass'])
            idx = np.flatnonzero(gap <= MAX_ANALOG_DA)
            order = idx[np.lexsort((idx, polarity[idx] != mode, gap[idx]))]
            seen = set()
            for i in order:
                row = rows[i]
                if row[1] not in seen:
                    chosen.append(row)
                    seen.add(row[1])
                if len(chosen) == PHYSICAL_BUDGET:
                    break
    return picks


def load_reference_peaks(training, external, short):
    gmz, gi, mb = external
    pending = defaultdict(dict)
    for references in short.values():
        for group, selected in references.items():
            for row in selected:
                pending[group][row[-1]] = row
    rows = {}
    by_group = defaultdict(dict)
    for source in TRAIN:
        for pair, row in pending[source].items():
            by_group[pair[0]][pair[1]] = source, row
    fields = ['ms2_mzs', 'ms2_normalized_intensities']
    for group, loci in sorted(by_group.items()):
        t = training.read_row_group(group, columns=fields)
        a, b = t.column(0), t.column(1)
        for idx, (source, row) in loci.items():
            rows[(source, (group, idx))] = peaks(a[idx].as_py(), b[idx].as_py(), row[3], row[4])
    for idx, row in pending['gnps'].items():
        rows[('gnps', idx)] = peaks(gmz[idx], gi[idx] ** 2, row[3], row[4])
    if pending['massbank']:
        t = mb.read(columns=['mzs', 'intensities'])
        a, b = t.column(0), t.column(1)
        for idx, row in pending['massbank'].items():
            rows[('massbank', idx)] = peaks(a[idx].as_py(), b[idx].as_py(), row[3], row[4])
    cards = dict(peak_train_groups=len(by_group), peak_train_rows=sum(training.metadata.row_group(g).num_rows
                                                                   for g in by_group),
                 physical_candidates=len(rows), physical_candidates_valid=sum(x is not None for x in rows.values()))
    return rows, cards


def select_anchors(queries, short, rows, identify):
    physical_refs = {k: physical_spectrum(x) for k, x in rows.items() if x is not None}
    banks, spectra = {}, {}
    for q, query in queries.items():
        physical_query = [physical_spectrum(x) for x in query['real'] + query['donor_spectra']]
        seen, bank = set(), []
        banks[q] = bank
        for family in FAMILIES:
            scored = []
            for row in short[q][family]:
                mass, _, smiles, _, mode, idx = row
                anchor = physical_refs.get((family, idx))
                if anchor is not None:
                    score = max(physical_similarity(x, anchor) for x in physical_query)
                    scored.append((-score, abs(query['mass']-mass), idx, smiles, mode))
            used = 0
            for score, distance, idx, smiles, mode in sorted(scored):
                key = identify(smiles)
                if key is None or key in seen:
                    continue
                seen.add(key)
                name = f'{family}:{idx[0]}:{idx[1]}' if isinstance(idx, tuple) else f'{family}:{idx}'
                bank.append(dict(ref=name, family=family, smiles=smiles, mode=mode, mass_gap=distance,
                                 physical=-score))
                spectra[name] = rows[(family, idx)]
                used += 1
                if used == ANCHOR_BUDGET:
                    break
    return banks, spectra


def score(request, out, weights):
    """Run the author model and Daylight chemistry in its pinned portable interpreter."""
    import numpy as np
    import torch
    from matchms import Spectrum
    from ms2deepscore import MS2DeepScore
    from ms2deepscore.models import load_model
    from ms2deepscore.tensorize_spectra import tensorize_spectra
    from rdkit import Chem, DataStructs

    torch.set_num_threads(4)
    payload = json.loads(request.read_bytes())
    model = load_model(str(weights)).cpu().eval()
    settings = model.model_settings
    if (settings.fingerprint_type, settings.fingerprint_nbits, settings.embedding_dim,
            settings.ionisation_mode) != ('daylight', 4096, 500, 'both'):
        raise ValueError('Wrong author fingerprint, embedding or polarity configuration')
    mappings = {}
    spectra = []

    def append(name, rows):
        mappings[name] = slice(len(spectra), len(spectra) + len(rows))
        for precursor, mode, mz, weight in rows:
            spectra.append(Spectrum(mz=np.array(mz), intensities=np.array(weight), metadata_harmonization=False,
                                    metadata={'ionmode': mode, 'precursor_mz': precursor}))

    for name, row in payload['references'].items():
        append(name, [row])
    for q, query in payload['queries'].items():
        real, donor = query['real'], query['donor_spectra']
        append((q, 'real'), real)
        if donor:
            append((q, 'donor'), donor)
            append((q, 'donor_query_precursor'),
                   [[a[0], *b[1:]] for a, b in zip(real, donor, strict=True)])
    if not spectra:
        raise ValueError('No measured spectra can be scored in this sealed cohort')

    with torch.inference_mode():
        chunks = []
        for offset in range(0, len(spectra), 64):
            x, metadata = tensorize_spectra(spectra[offset:offset+64], settings)
            chunks.append(model.encoder(x, metadata).cpu().numpy())
        vectors = np.concatenate(chunks)
        sample_at = np.linspace(0, len(spectra)-1, min(8, len(spectra)), dtype=int)
        sample = [spectra[i] for i in sample_at]
        author = MS2DeepScore(model, progress_bar=False)
        reference_embeddings = author.get_embedding_array(sample)
        if not np.allclose(vectors[sample_at], reference_embeddings, atol=1e-5, rtol=1e-5):
            raise ValueError('Batched embeddings disagree with the official per-spectrum API')
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or not (norm > 0).all():
            raise ValueError('Non-finite or zero author embedding')
        vectors = vectors / norm
        check = author.matrix(sample, sample)
        if not np.allclose(vectors[sample_at] @ vectors[sample_at].T, check, atol=1e-5, rtol=1e-5):
            raise ValueError('Batched cosine disagrees with the official API')

    @lru_cache(maxsize=30000)
    def fp(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError('Invalid compound in author Daylight fingerprint runtime')
        return Chem.RDKFingerprint(mol, fpSize=settings.fingerprint_nbits)

    results = {}
    for q, query in payload['queries'].items():
        bank = payload['banks'][q]
        candidates = payload['candidates'][q]
        n = len(candidates)
        entry = {name: query[name] for name in ('ion', 'mass', 'scans', 'donor', 'donor_gap')}
        entry.update(anchors=bank, members=n, arms={})
        results[q] = entry
        if not candidates or not bank or not query['real']:
            continue
        refvec = np.vstack([vectors[mappings[a['ref']]][0] for a in bank])
        reffps = [fp(a['smiles']) for a in bank]
        structure = np.array([DataStructs.BulkTanimotoSimilarity(fp(name), reffps) for name in candidates])
        for arm in ARMS:
            loc = mappings.get((q, arm))
            if loc is None:
                continue
            predicted = (vectors[loc] @ refvec.T).mean(axis=0, dtype=np.float64)
            error = np.mean((structure - predicted) ** 2, axis=1)
            sort = sorted(range(n), key=lambda i: (error[i], i))
            fixed = [i for i in sort if i < TARGET_BUDGET]
            entry['arms'][arm] = dict(fixed=fixed, deep=sort[:TARGET_BUDGET],
                                      predicted_similarity=predicted.tolist(), mse=error.tolist())
    emit(out, dict(rows=results, author_parity_samples=len(sample_at), embedded_spectra=len(spectra),
                   embedded_references=len(payload['references'])))


def predict(inputs, out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    started = monotonic()
    candidates = c34_orders(inputs, identify)
    queries = query_bags(inputs)
    if candidates.keys() != queries.keys():
        raise ValueError('Blind and C34 input IDs differ')
    safe_seal = checked(locate(inputs, SAFE, 'curation_manifest.json'), SAFE_PIN)
    safe = json.loads(safe_seal.read_bytes())
    if (safe_seal.parent.name != 'safe' or safe['status'] != 'sealed' or safe['queries'] != 57
            or safe['spectra'] != 201):
        raise ValueError('The source-masked reference seal does not cover E18057')
    names = ('train.parquet', 'gnps/ext_meta.parquet', 'gnps/ext_mz.npy', 'gnps/ext_in.npy', 'massbank/spectra.parquet')
    paths = {name: checked(safe_seal.parent / name, safe['files'][name]) for name in names}
    train, training = training_metadata(paths['train.parquet'])
    external, files = external_metadata(paths)
    metadata = {**training, **external}
    short = shortlist(metadata, queries)
    rows, cards = load_reference_peaks(train, files, short)
    banks, spectra = select_anchors(queries, short, rows, identify)
    source = locate(inputs, pins['asset_ref'], 'ms2ds_runtime_manifest.json')
    with TemporaryDirectory(prefix='ms2ds-', dir=out) as folder:
        tmp = Path(folder)
        request = tmp / 'request.json'
        emit(request, dict(queries=queries, references=spectra, candidates=candidates, banks=banks))
        python, weights = acquisition['restore'](source.parent, tmp / 'portable', pins['asset_seal'])
        subprocess.run([str(python), '-I', str(Path(__file__).resolve()), '--score', str(request), str(out / PREDICTIONS),
                        str(weights)], check=True)
    path = out / PREDICTIONS
    proof = json.loads(path.read_bytes())
    if (set(proof['rows']) != set(queries) or proof['embedded_references'] != len(spectra)
            or proof['embedded_spectra'] > len(spectra) + 3*201 or len(spectra) > 57*len(FAMILIES)*ANCHOR_BUDGET):
        raise ValueError('Wrong sealed reference or embedding workload')
    seal = dict(status='sealed', inputs=pins, policy=POLICY, cases=len(queries),
                pairs=sum(bool(x['donor']) for x in queries.values()),
                paired_scored=sum('donor_query_precursor' in x['arms'] for x in proof['rows'].values()),
                reference_files={k: safe['files'][k] for k in names}, blind_sha256=QUERY_PIN,
                curated_sha256=SAFE_PIN, c34_sha256=C34_PIN, candidate_file_sha256=CANDIDATE_PIN,
                ranking_sha256=digest(path), embedded_references=len(spectra),
                embedded_spectra=proof['embedded_spectra'], author_parity_samples=proof['author_parity_samples'],
                reference_metadata={k: len(v) for k, v in metadata.items()}, reference_budget=cards,
                author_training_overlap='Author pretraining exposure is unresolved. Retrieval references are source masked.',
                external_scope=safe['external_scope'], seconds=monotonic()-started)
    seal_digest = emit(out / SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_digest, pairs=seal['pairs'], paired_scored=seal['paired_scored'],
                          embedded_references=len(spectra), reference_budget=cards)), flush=True)


def metrics(rows, keys):
    n = len(rows)
    return {key: dict(n=n, hit1=sum(r[key] == 1 for r in rows), hit5=sum(0 < r[key] <= 5 for r in rows),
                      hit25=sum(0 < r[key] <= 25 for r in rows),
                      mrr25=sum(1/r[key] for r in rows if 0 < r[key] <= 25) / n if n else None)
            for key in keys}


def grade(inputs, out, pins):
    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    candidates = c34_orders(inputs, identify)
    path = locate(inputs, pins['predict_ref'], SEAL)
    frozen = json.loads(checked(path, pins['predict_seal']).read_bytes())
    if (frozen['status'] != 'sealed' or frozen['cases'] != 57 or frozen['policy'] != POLICY
            or frozen['blind_sha256'] != QUERY_PIN or frozen['c34_sha256'] != C34_PIN
            or frozen['curated_sha256'] != SAFE_PIN or frozen['candidate_file_sha256'] != CANDIDATE_PIN):
        raise ValueError('The blind prediction scope changed')
    payload = json.loads(checked(path.with_name(PREDICTIONS), frozen['ranking_sha256']).read_bytes())
    labels = checked(locate(inputs, LABELS, 'labels.parquet'), LABEL_PIN)
    cols = ['molecule_id', 'truth_smiles', 'truth_key', 'heavy', 'generic_murcko']
    grade_rows = pq.read_table(labels, columns=cols).to_pylist()
    label_by_id = {r['molecule_id']: r for r in grade_rows}
    truth = {q: (r['truth_key'], tuple(tuple(pair) for pair in json.loads(r['heavy'])))
             for q, r in label_by_id.items()}
    if (len(grade_rows) != 57 or len({r['generic_murcko'] for r in grade_rows}) != 57
            or any(identify(r['truth_smiles']) != truth[q] for q, r in label_by_id.items())
            or set(truth) != set(payload['rows']) or set(truth) != set(candidates)):
        raise ValueError('Wrong independently graded identity or scaffold roster')
    truth_keys = set(truth.values())
    rows, paired = {}, []
    for q, data in payload['rows'].items():
        n = len(candidates[q])
        k = min(n, TARGET_BUDGET)
        seen, family_counts = set(), Counter()
        for anchor in data['anchors']:
            key = identify(anchor['smiles'])
            if key is None or key in truth_keys or key in seen or anchor['family'] not in FAMILIES:
                raise ValueError('Reference fails distinct structure or held-out identity check')
            seen.add(key)
            family_counts[anchor['family']] += 1
        if data['members'] != n or any(count > ANCHOR_BUDGET for count in family_counts.values()):
            raise ValueError('Changed C34 or measured reference budget')

        cid = next((i for i, s in enumerate(candidates[q]) if identify(s) == truth[q]), None)
        base = list(range(k))

        def rank(order):
            return order.index(cid) + 1 if cid in order else 0

        entry = dict(c34=rank(base), union_coverage=cid is not None, ion=data['ion'],
                     donor=data['donor'], refs=sum(family_counts.values()),
                     cross_polarity_refs=sum(a['mode'] != ('positive' if data['ion'].endswith('+') else 'negative')
                                             for a in data['anchors']), real_scored='real' in data['arms'])
        rows[q] = entry
        if set(data['arms']) - set(ARMS):
            raise ValueError('Unexpected arm')
        for arm in ARMS:
            selected = data['arms'].get(arm)
            if selected is not None:
                errors = selected['mse']
                if len(errors) != n or not all(isfinite(v) and v >= 0 for v in errors):
                    raise ValueError('Invalid MS2DeepScore candidate errors')
                order = sorted(range(n), key=lambda i: (errors[i], i))
                if (selected['deep'] != order[:k] or selected['fixed'] != [i for i in order if i < k]
                        or len(selected['predicted_similarity']) != entry['refs']
                        or not all(isfinite(v) and abs(v) <= 1.00001 for v in selected['predicted_similarity'])):
                    raise ValueError('Reranked candidates disagree with the sealed candidate ordering')
            entry[arm + '_fixed'] = rank(selected['fixed']) if selected else entry['c34']
            entry[arm + '_deep'] = rank(selected['deep']) if selected else entry['c34']
        if data['donor']:
            donor = label_by_id[data['donor']]
            if (data['donor'] == q or donor['generic_murcko'] == label_by_id[q]['generic_murcko']
                    or not 0 <= data['donor_gap'] <= MAX_DONOR_DA):
                raise ValueError('Donor fails independently verified distinct-scaffold rule')
        if 'donor_query_precursor' in data['arms']:
            if set(data['arms']) != set(ARMS) or not data['donor']:
                raise ValueError('Wrong-spectrum pair did not run all arms')
            paired.append(entry)
    if len(paired) != frozen['paired_scored'] or sum(bool(row['donor']) for row in rows.values()) != frozen['pairs']:
        raise ValueError('Pair accounting differs from the blind seal')
    real_keys = ('c34', 'real_fixed', 'real_deep')
    paired_keys = (*real_keys, *(a + tail for a in ARMS[1:] for tail in ('_fixed', '_deep')))
    paired_metrics = metrics(paired, paired_keys)
    result = dict(status='graded', scope='E18057 frozen native mass candidate union', inputs=pins,
                  protocol=frozen, all_cases=metrics(list(rows.values()), real_keys), paired=paired_metrics,
                  paired_by_ion={ion: metrics([r for r in paired if r['ion'] == ion], paired_keys)
                                 for ion in sorted({r['ion'] for r in paired})},
                  paired_net_mrr25={arm: paired_metrics['real_fixed']['mrr25']-paired_metrics[arm]['mrr25']
                                    for arm in ('c34', 'donor_fixed', 'donor_query_precursor_fixed')} if paired else {},
                  fixed_candidate_coverage=sum(bool(r['c34']) for r in rows.values()),
                  union_candidate_coverage=sum(r['union_coverage'] for r in rows.values()), rows=rows)
    print(json.dumps(dict(result_sha256=emit(out / RESULT, result), all_cases=result['all_cases'],
                          paired=result['paired']), allow_nan=False), flush=True)


def package(stage, out, owner, ref, pin):
    from inspect import getsource

    if (not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', owner)
            or not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+/[1-9][0-9]*', ref)
            or not re.fullmatch(r'[0-9a-f]{64}', pin)):
        raise ValueError('An exact version and a SHA256 are required')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    identity = run_path(str(HERE.parent / 'virtual_np/c39_request_cache.py'))['identity_function']
    src = Path(__file__).read_text().split('\ndef package(', 1)[0]
    if stage == 'predict':
        assets = (HERE / 'acquire.py').read_text()
        slug = SLUG
        pins = dict(asset_ref=ref, asset_seal=pin)
        kernel = [BLIND, SAFE, C34, ref]
        acquire = f'acquisition = {{\'__name__\': \'ms2ds_acquisition\'}}\nexec({assets!r}, acquisition)\n'
    else:
        slug = SLUG + '-score'
        pins = dict(predict_ref=ref, predict_seal=pin)
        kernel = [C34, LABELS, ref]
        acquire = ''
    code = '\n\n'.join((src, getsource(identity), acquire,
                       'if len(sys.argv) > 1 and sys.argv[1] == "--score":\n'
                       '    score(*(Path(v) for v in sys.argv[2:]))\n    raise SystemExit(0)',
                       "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
                       common['METRIC_BOOTSTRAP'], f'{stage}(inputs, out, {pins!r})'))
    compile(code, 'run.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                dataset_sources=[common['WHEEL']], kernel_sources=kernel, competition_sources=[],
                docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(dict(kernel=meta['id'], stage=stage, code_sha256=digest(out / 'run.py'), pins=pins)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'grade'))
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--ref', required=True)
    parser.add_argument('--seal', required=True)
    args = parser.parse_args()
    package(args.stage, args.package, args.owner, args.ref, args.seal)
