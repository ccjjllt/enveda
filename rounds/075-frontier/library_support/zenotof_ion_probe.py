"""Freeze independent measured ZenoTOF queries and test spectra against matched swaps."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory

import expolib_native_holdout as audit


HERE = Path(__file__).resolve().parent
ROSTER = 'zenotof_ion_queries.json'
FREEZE_SEAL = 'zenotof_ion_query_seal.json'
ORDERS = 'zenotof_ion_candidate_orders.json'
RANK_SEAL = 'zenotof_ion_rank_seal.json'
RESULT = 'zenotof_ion_probe_result.json'
CAP_PER_ADDUCT = 48
MAX_DONOR_DA = 5.
PEAK_SHIFT_DA = 17.37
POLICY = ('Select an independently measured spectrum with an explicit collision energy using a fixed '
          'identity digest and a bounded roster. Exclude identity or raw-key overlap with official train '
          'and either legal APEX bank, and exclude precursor-matched near-copy peaks without using the '
          'reference identity. Report nonempty unseen training scaffolds separately. For each query keep '
          'the original mass window and acquisition metadata; the wrong-spectrum arm exchanges only '
          'fragments with a disjoint same-adduct, equal-energy donor no further than 5 Da. Use the frozen '
          'C34 checkpoints, renormalize retained donor fragments and rank the same fixed Main 10 ppm '
          'window. For scarce coverage, also report a separate two-structure test across the two '
          'anonymous paired structures. It is conditional on the provided options and is not retrieval. '
          'Grade against the author identity after predictions have been sealed.')
MULTIMS2_POLICY = ('Run the same source-held ZenoTOF C34 benchmark on MultiMS2. At most one copy-clean, '
                   'explicit-energy measured CID scan per identity and adduct. Retain every scoreable case, '
                   'including cases outside the fixed Main pool. Prefer disjoint pairs with matching adduct '
                   'and collision energy and precursor distance at most 5 Da. No true-structure options are '
                   'exported to ranking. Compare the same window under a fixed circular 17.37 Da fragment '
                   'shift, and under measured wrong spectra where eligible. Separate author-label grading.')


def output(path, payload):
    raw = (json.dumps(payload, sort_keys=True, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def opaque(source, adduct, key):
    return sha256(repr((source, adduct, key)).encode()).hexdigest()[:24]


def measured_energy(value):
    from math import isfinite

    if isinstance(value, str):
        decoded = value.strip().removesuffix('eV').strip()
        try:
            value = json.loads(decoded)
        except ValueError:
            return None
    values = value if isinstance(value, list) else [value]
    if not values or not all(type(number) in (int, float) and isfinite(number) and 0 <= number <= 300 for number in values):
        return None
    return float(sum(values) / len(values)), len(values)


def near_copies(inputs, candidates, train, banks, array_pins):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ordered = sorted((row['prec'], i) for i, row in enumerate(candidates))
    masses = np.array([mass for mass, _ in ordered])
    copies, examined = defaultdict(set), Counter()
    if not len(masses):
        return copies, examined
    target_peaks = [near_peaks(np.array(row['mz']), np.array(row['it']), row['prec']) for row in candidates]

    def compatible(mz):
        width = np.maximum(.005, mz * 1e-5)
        return np.searchsorted(masses, mz - width), np.searchsorted(masses, mz + width, side='right')

    def permitted(source):
        return 'nist' not in str(source or '').casefold()

    def examine(source, precursor, candidates_ix, mz, intensities):
        peaks = normalize(mz, intensities)
        if peaks is None:
            return
        ref = near_peaks(*peaks, precursor)
        for _, index in candidates_ix:
            examined['comparisons'] += 1
            if near_duplicate(target_peaks[index], ref):
                copies[index].add(str(source))

    a_file = file_for(inputs, banks['A']['ref'], banks['A']['file'])
    a = pq.read_table(a_file, columns=['precursor_mz', 'source_library'])
    prec = a['precursor_mz'].to_numpy()
    lo, hi = compatible(prec)
    paths = [file_for(inputs, banks['A']['ref'], name) for name in ('ext_mz.npy', 'ext_in.npy')]
    for path in paths:
        with path.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != array_pins[path.name]:
                raise ValueError('Changed APEX peak array')
    a_mz, a_y = [np.load(path, mmap_mode='r') for path in paths]
    if a_mz.shape != a_y.shape or len(a_mz) != len(prec):
        raise ValueError('APEX metadata and arrays differ in length')
    stores = a['source_library'].to_pylist()
    for i in np.flatnonzero(lo < hi):
        if permitted(stores[i]):
            examine(stores[i], prec[i], ordered[lo[i]:hi[i]], a_mz[i], np.square(a_y[i]))
    boundaries = float(masses[0] - .02), float(masses[-1] + .02)
    records = ((file_for(inputs, banks['B']['ref'], banks['B']['file']), 'source', 'mzs', 'intensities', 'is_casmi_subset'),
               (train, 'ingest_lib', 'ms2_mzs', 'ms2_normalized_intensities', None))
    for path, origin, mz_name, y_name, flag in records:
        table = pq.ParquetFile(path)
        scan_fields = ['precursor_mz', origin, *([flag] if flag else [])]
        for group in range(table.num_row_groups):
            meta = table.read_row_group(group, columns=scan_fields)
            mz = meta['precursor_mz'].to_numpy()
            lo, hi = compatible(mz)
            relevant = np.flatnonzero((lo < hi) & (mz >= boundaries[0]) & (mz <= boundaries[1]))
            if not len(relevant):
                continue
            metadata = meta.take(pa.array(relevant)).to_pylist()
            accepted = [(i, row[origin]) for i, row in zip(relevant, metadata, strict=True)
                        if (not flag or not row[flag]) and permitted(row[origin])]
            if not accepted:
                continue
            offsets = pa.array([i for i, _ in accepted])
            spectra = table.read_row_group(group, columns=[mz_name, y_name]).take(offsets).to_pylist()
            for (i, source), peaks in zip(accepted, spectra, strict=True):
                examine(source, mz[i], ordered[lo[i]:hi[i]], peaks[mz_name], peaks[y_name])
    return copies, examined


def freeze(inputs, out, pins, read_source):
    from rdkit import RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected competition identity chemistry')
    identify, tautomer = identity_function(), rdMolStandardize.TautomerEnumerator()
    records = []
    rows, source_counts, author = read_source(inputs, pins['author'], identify, tautomer, records)
    if author != pins['audit']['author_sha256'] or source_counts != pins['audit']['source_counts']:
        raise ValueError('The source differs from the completed eligibility audit')
    profiles = list({(a, k, tuple(sorted(raw)), tuple(sorted(cores))) for a, k, raw, cores, _ in rows})
    profiles = [(a, k, set(raw), set(cores)) for a, k, raw, cores in profiles]
    train = verified_train(inputs)
    raw_hits, metric_hits, cores, unresolved, train_counts, _ = exposures(train, profiles, identify, tautomer)
    apex, _ = apex_identities(inputs, pins['banks'], profiles, identify)
    admitted = {}
    for a, key, aliases, family in profiles:
        clean = aliases.isdisjoint(raw_hits) and key not in metric_hits and key not in apex and key[1] not in unresolved
        unseen = bool(family) and family.isdisjoint(cores)
        prior = admitted.get((a, key), (True, True))
        admitted[a, key] = clean and prior[0], unseen and prior[1]
    clean_counts = Counter(a for (a, _), (clean, _) in admitted.items() if clean)
    reported = pins['audit']['results']
    if any(clean_counts[a] != reported[f'{a}/train_and_apex_identity_unseen']['cases'] for a in SHIFTS):
        raise ValueError('Clean identity counts changed since the completed census')
    selected, literals = defaultdict(list), defaultdict(set)
    for item in records:
        a, key, precursor = item['adduct'], item['key'], item['precursor']
        clean, unseen = admitted[a, key]
        energy = measured_energy(item['energy'])
        if not clean or energy is None:
            continue
        mz, it = normalize(*zip(*item['peaks'], strict=False))
        keep = mz < precursor - .5
        if np.count_nonzero(keep) < 6:
            continue
        qid = opaque(author, a, key)
        literals[qid].add(item['smiles'])
        selected[qid].append(dict(qid=qid, adduct=a, prec=precursor, ce=energy[0], ce_n=energy[1],
                                  mz=mz[keep].tolist(), it=it[keep].tolist(), scaffold_unseen=unseen))
    priority = lambda row: sha256(json.dumps(row, sort_keys=True).encode()).digest()
    chosen = [min(variants, key=priority) for _, variants in sorted(selected.items())]
    bounded = {row['qid'] for a in SHIFTS for row in [q for q in chosen if q['adduct'] == a][:CAP_PER_ADDUCT]}
    multi = pins.get('multims2', False)
    candidates = ([row for qid in sorted(bounded) for row in selected[qid]] if multi
                  else [row for row in chosen if row['qid'] in bounded])
    copies, trace = near_copies(inputs, candidates, train, pins['banks'], pins['array_pins'])
    rows = [row for i, row in enumerate(candidates) if i not in copies]
    paired, options = {}, {}
    variants = defaultdict(list)
    for row in rows:
        variants[row['qid']].append(row)
    keep = {qid: min(group, key=priority) for qid, group in variants.items()}
    combos = sorted((abs(left['prec'] - right['prec']), left['qid'], right['qid'], priority(left), priority(right), i, j)
                    for i, left in enumerate(rows) for j, right in enumerate(rows[i+1:], i+1)
                    if left['qid'] != right['qid'] and left['adduct'] == right['adduct'] and left['ce'] == right['ce']
                    and left['ce_n'] == right['ce_n'] and abs(left['prec'] - right['prec']) <= MAX_DONOR_DA)
    for gap, left, right, _, _, i, j in combos:
        if left not in paired and right not in paired:
            paired[left], paired[right] = (right, gap), (left, gap)
            keep[left], keep[right] = rows[i], rows[j]
            if not multi:
                options[min(left, right)] = sorted([min(literals[left]), min(literals[right])],
                                                  key=lambda text: sha256(text.encode()).digest())
    rows = list(keep.values())
    counts = Counter(row['adduct'] for row in rows)
    roster_sha = output(out / ROSTER, dict(rows=rows, paired=paired, conditional_candidates=options))
    result = dict(status='sealed', competition_submission=False, competition_test_read=False,
                  labels_exported=False, author_sha256=author, original_audit=pins['audit_sha256'],
                  queries_sha256=roster_sha, eligible_identity_counts=dict(clean_counts),
                  explicit_energy_and_six_fragments=dict(Counter(row['adduct'] for row in chosen)),
                  bounded_scans=len(candidates), reference_copy_scans_removed=len(copies), copy_comparisons=dict(trace),
                  cases=dict(counts), paired_cases=dict(Counter(row['adduct'] for row in rows if row['qid'] in paired)),
                  scaffold_unseen=dict(Counter(row['adduct'] for row in rows if row['scaffold_unseen'])),
                  official_train_distinct_smiles=train_counts['distinct_smiles'], policy=POLICY)
    print(json.dumps(dict(sha256=output(out / FREEZE_SEAL, result), result=result), allow_nan=False), flush=True)


def candidate_key(key):
    return sha256(repr(key).encode()).hexdigest()


def rank(inputs, out, pins):
    import pyarrow.parquet as pq
    import torch
    from functools import lru_cache
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, pins['freeze_ref'], FREEZE_SEAL)
    seal = json.loads(verify(path, pins['freeze_sha256']))
    if (seal['status'], seal['labels_exported'], seal['competition_test_read']) != ('sealed', False, False):
        raise ValueError('Probe requires an anonymous external roster')
    roster = json.loads(verify(path.with_name(ROSTER), seal['queries_sha256']))
    queries = {row['qid']: row for row in roster['rows']}
    if len(queries) != len(roster['rows']) or any(set(row) != {'qid', 'adduct', 'prec', 'ce', 'ce_n', 'mz', 'it', 'scaffold_unseen'}
                                               for row in roster['rows']):
        raise ValueError('Unexpected query schema or duplicate opaque query IDs')
    if not queries:
        raise ValueError('There are no copy-clean measured queries')
    multi = pins.get('multims2', False)
    if multi and roster['conditional_candidates']:
        raise ValueError('Ranking must have no provided true-structure options')
    identify = identity_function()
    table = pq.read_table(file_for(inputs, ASSETS, 'pool_meta.parquet'), columns=['mass', 'smiles'])
    pool = file_for(inputs, ASSETS, 'pool_meta.parquet')
    with pool.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != POOL_SHA:
            raise ValueError('The exact Main mass index changed')
    masses, literals = np.asarray(table['mass'], dtype=float), table['smiles'].to_pylist()
    if len(masses) != POOL_ROWS or not np.isfinite(masses).all() or np.any(np.diff(masses) < 0):
        raise ValueError('Malformed 710,701-row candidate index')
    torch.set_num_threads(4)
    model, bits, chem, fpnet = acquire_models(inputs, pins['provenance'], pins['assets'], pins['fold'])
    views, labels = [], []
    for qid, row in queries.items():
        donor, gap = roster['paired'].get(qid, (None, None))
        if donor is not None:
            partner = queries[donor]
            if (roster['paired'][donor] != [qid, gap] or partner['adduct'] != row['adduct'] or
                    (partner['ce'], partner['ce_n']) != (row['ce'], row['ce_n']) or gap > MAX_DONOR_DA):
                raise ValueError('The frozen wrong-scan pairing differs')
        controls = [('real', row), *([('wrong', queries[donor])] if donor else [])]
        if multi:
            upper = row['prec'] - .5
            shiftable = [(x, y) for x, y in zip(row['mz'], row['it'], strict=True) if 20 <= x < upper]
            if len(shiftable) >= 6:
                mz, it = zip(*((20 + (x - 20 + PEAK_SHIFT_DA) % (upper - 20), y) for x, y in shiftable), strict=True)
                controls.append(('shifted', dict(mz=mz, it=it)))
        for arm, observed in controls:
            mz, it = np.asarray(observed['mz'], float), np.asarray(observed['it'], float)
            keep = mz < row['prec'] - .5
            if np.count_nonzero(keep) < 6:
                continue
            views.append([dict(mz=mz[keep], it=it[keep] / it[keep].max(), mode=1, adduct=row['adduct'],
                               prec=row['prec'], ce=row['ce'], ce_n=row['ce_n'])])
            labels.append((qid, arm))
    logits, _, _ = vectors(views, model, fpnet)
    signals = dict(zip(labels, logits, strict=True))

    @lru_cache(maxsize=16384)
    def coded(text):
        key = identify(text)
        raw = chem.raw_fingerprint(text) if key is not None else None
        return (candidate_key(key), raw[bits].astype(np.float32)) if raw is not None else (None, None)

    orders, trace = {}, Counter()
    for qid, row in queries.items():
        mass = row['prec'] - SHIFTS[row['adduct']]
        width = row['prec'] * 1.e-5
        low, high = np.searchsorted(masses, mass - width), np.searchsorted(masses, mass + width, 'right')
        arms = {arm: signals[qid, arm] for arm in ('real', 'wrong', 'shifted') if (qid, arm) in signals}
        scores = {arm: {} for arm in arms}
        for text in literals[low:high]:
            key, fingerprint = coded(text)
            if key:
                for arm, logits in arms.items():
                    order = scores[arm]
                    order[key] = max(order.get(key, -float('inf')), float(fingerprint @ logits))
        lookup = {arm: sorted(order, key=lambda key: (-order[key], key)) for arm, order in scores.items()}
        lookup.setdefault('wrong', None)
        trace['cases'] += 1
        trace['case_candidate_pairs'] += len(lookup['real'])
        trace['wrong_paired_usable'] += 'wrong' in arms
        if multi:
            trace['shifted_paired_usable'] += 'shifted' in arms
        options, conditional = roster['conditional_candidates'].get(min(qid, roster['paired'].get(qid, (qid,))[0])), None
        if 'wrong' in arms and options is not None:
            pair = dict(coded(text) for text in options)
            if len(pair) == 2 and None not in pair:
                conditional = {name: sorted(pair, key=lambda key: (-float(pair[key] @ logits), key))
                               for name, logits in arms.items()}
        orders[qid] = dict(adduct=row['adduct'], scaffold_unseen=row['scaffold_unseen'], conditional=conditional, **lookup)
    result = dict(status='sealed', competition_submission=False, labels_mounted=False, competition_test_read=False,
                  freeze_ref=pins['freeze_ref'], freeze_sha256=pins['freeze_sha256'], author_sha256=seal['author_sha256'],
                  orders_sha256=output(out / ORDERS, orders), pool_sha256=POOL_SHA, trace=dict(trace), policy=POLICY)
    print(json.dumps(dict(sha256=output(out / RANK_SEAL, result), result=result), allow_nan=False), flush=True)


def grade(inputs, out, pins, read_source):
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, pins['rank_ref'], RANK_SEAL)
    seal = json.loads(checked(path, pins['rank_sha256']))
    if (seal['status'], seal['labels_mounted'], seal['competition_test_read']) != ('sealed', False, False):
        raise ValueError('Score must precede access to evaluation labels')
    rank = json.loads(checked(path.with_name(ORDERS), seal['orders_sha256']))
    rows, _, author = read_source(inputs, pins['author'], identity_function(), rdMolStandardize.TautomerEnumerator())
    if author != seal['author_sha256']:
        raise ValueError('Label roster differs from the sealed raw acquisition')
    truths = {opaque(author, a, key): candidate_key(key) for a, key, *_ in rows}
    results = defaultdict(Counter)
    for qid, pair in rank.items():
        groups = ['identity_unseen'] + (['and_scaffold_unseen'] if pair['scaffold_unseen'] else [])
        target = truths[qid]
        real_rank = pair['real'].index(target) + 1 if target in pair['real'] else 0
        wrong = pair['wrong']
        wrong_rank = (wrong.index(target) + 1 if target in wrong else 0) if wrong is not None else None
        if wrong is not None and set(wrong) != set(pair['real']):
            raise ValueError('Wrong-scan control changed the candidate windows')
        shifted = pair.get('shifted')
        if shifted is not None and set(shifted) != set(pair['real']):
            raise ValueError('Fragment-shift control changed the candidate windows')
        shift_rank = (shifted.index(target) + 1 if target in shifted else 0) if shifted is not None else None
        for condition in groups:
            metrics = results[f'{pair["adduct"]}/{condition}']
            metrics['cases'] += 1
            metrics['candidate_covered'] += bool(real_rank)
            metrics['top1_real'] += real_rank == 1
            metrics['top25_real'] += 0 < real_rank <= 25
            metrics['rr25_real_sum'] += 1 / real_rank if 0 < real_rank <= 25 else 0
            if wrong_rank is not None:
                metrics['paired_cases'] += 1
                metrics['paired_candidate_covered'] += bool(real_rank)
                metrics['top25_real_paired'] += 0 < real_rank <= 25
                metrics['top25_wrong_paired'] += 0 < wrong_rank <= 25
                metrics['rr25_real_paired_sum'] += 1 / real_rank if 0 < real_rank <= 25 else 0
                metrics['rr25_wrong_paired_sum'] += 1 / wrong_rank if 0 < wrong_rank <= 25 else 0
            if shift_rank is not None:
                metrics['shifted_cases'] += 1
                metrics['rr25_real_shifted_pair_sum'] += 1 / real_rank if 0 < real_rank <= 25 else 0
                metrics['rr25_shifted_sum'] += 1 / shift_rank if 0 < shift_rank <= 25 else 0
                metrics['top25_real_shifted_pair'] += 0 < real_rank <= 25
                metrics['top25_shifted'] += 0 < shift_rank <= 25
            conditional = pair['conditional']
            if conditional is not None:
                if target not in conditional['real'] or set(conditional['real']) != set(conditional['wrong']):
                    raise ValueError('The conditional options must contain the original pair, without roles')
                metrics['conditional_cases'] += 1
                metrics['conditional_top1_real'] += conditional['real'][0] == target
                metrics['conditional_top1_wrong'] += conditional['wrong'][0] == target
    summary = dict(status='measured', competition_submission=False, competition_test_read=False,
                   individual_labels_exported=False, rank_sha256=pins['rank_sha256'], author_sha256=author,
                   scoring='Zero reciprocal rank for absent or beyond rank 25. Same cases for paired comparison.',
                   results={k: dict(v) for k, v in results.items()}, policy=POLICY)
    print(json.dumps(dict(sha256=output(out / RESULT, summary), result=summary), allow_nan=False), flush=True)


def build(stage, source, out, upstream=None, donor=None):
    refs = HERE.parents[2] / 'data/references'
    owner = 'jiyujia' if source == 'expolib' else 'qingyu1232'
    ref = f'{owner}/enveda-075-{source}-zenotof-xfer-{stage}'
    reader = audit.author_rows if source == 'expolib' else audit.multims_rows
    source_ref = audit.SOURCE if source == 'expolib' else audit.MULTI_REF
    author_receipt = 'expolib-author-jsonl' if source == 'expolib' else 'multims2-source'
    author = json.loads((refs / f'075-{author_receipt}-2026-11-30.json').read_bytes())
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    fusion = HERE.parent / 'source_rank_fusion'
    helpers = run_path(str(fusion / 'real_trace_build.py'))['functions']
    constants = {name: globals()[name] for name in ('ROSTER', 'FREEZE_SEAL', 'ORDERS', 'RANK_SEAL', 'RESULT',
                                                   'CAP_PER_ADDUCT', 'MAX_DONOR_DA', 'PEAK_SHIFT_DA', 'POLICY')}
    multi = source == 'multims2'
    if multi:
        constants['POLICY'] = MULTIMS2_POLICY
    data = [common['WHEEL'] + '/1']
    competitions = []
    imports = ('from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nimport json,re,subprocess,sys\nfrom pathlib import Path\n'
               'inputs = Path("/kaggle/input")')
    if stage in ('freeze', 'grade'):
        with TemporaryDirectory() as temp:
            original = Path(temp) / 'package'
            audit.build(original, author['aggregate_sha256'], source == 'multims2')
            prefix = (original / 'run.py').read_text().rsplit('\n\nscope(', 1)[0]
            spec = json.loads((original / 'kernel-metadata.json').read_bytes())
        pins = dict(author=author['aggregate_sha256'], multims2=multi)
        methods = [output, opaque, candidate_key]
        if stage == 'freeze':
            receipt = 'multims2-ion-holdout-retry' if multi else 'expolib-ion-holdout-audit'
            eligibility = json.loads((refs / f'075-{receipt}-2026-11-30.json').read_bytes())
            eligibility_status = 'VERIFIED_AUDIT' if multi else 'VERIFIED_ELIGIBILITY'
            if (eligibility['status'], eligibility['kaggle_status'], eligibility['result']['source']) != (
                    eligibility_status, 'COMPLETE', source_ref):
                raise ValueError('Need the completed eligibility census before selecting blind cases')
            if sum(row['cases'] for name, row in eligibility['result']['results'].items()
                   if name.endswith('/train_and_apex_identity_unseen')) == 0:
                raise ValueError('There are no identity-clean cases to prepare')
            banks = json.loads((refs / '075-li2023-plant-mzvault-coverage-2026-11-29.json').read_bytes())['result']['original_apex']
            arrays = json.loads((refs / '075-multims2-mb110-coverage-2026-11-30.json').read_bytes())['result']['source_audit_sha256']
            pins.update(audit=eligibility['result'], audit_sha256=eligibility['aggregate_sha256'], banks=banks,
                        array_pins={k: arrays[k] for k in ('ext_mz.npy', 'ext_in.npy')})
            methods += [measured_energy, near_copies, freeze]
            base = 'import numpy as np\n\n' + helpers(HERE.parent / 'e180_holdout/curate.py', ('normalize', 'near_peaks', 'near_duplicate'))
            competitions, data = spec['competition_sources'], spec['dataset_sources']
            kernels, seal_name = [source_ref], FREEZE_SEAL
        else:
            if upstream is None:
                raise ValueError('The immutable rank seal is required')
            rank_ref = f'{owner}/enveda-075-{source}-zenotof-xfer-rank/1'
            pins.update(rank_ref=rank_ref, rank_sha256=upstream)
            methods += [grade]
            base, kernels, seal_name = '', [source_ref, rank_ref], RESULT
        program = '\n\n'.join((prefix, base, '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                               *(getsource(method) for method in methods),
                               f'{stage}(inputs, Path("/kaggle/working"), {pins!r}, {reader.__name__})', ''))
    else:
        if upstream is None or donor is None:
            raise ValueError('The frozen roster and native C34 source are required')
        anchor = json.loads((refs / '075-e18057-c34-query-cache-2026-11-28.json').read_bytes())['seal']['source']
        source_builder = run_path(str(fusion / 'los_e18057_fpnet_cache.py'))
        sys.path.insert(0, str(HERE.parent / 'e180_holdout'))
        view_builder = run_path(str(HERE.parent / 'e180_holdout/native_adduct_blind_query_features.py'))
        spectrum_views = view_builder['spectrum_views_source'](donor, anchor, source_builder)
        pins = dict(freeze_ref=f'{owner}/enveda-075-{source}-zenotof-xfer-freeze/1', freeze_sha256=upstream,
                    provenance=anchor, assets=audit.ASSETS, fold=source_builder['FOLD'], multims2=multi)
        source_path = HERE.parent / 'e180_holdout/native_adduct_fpnet_features.py'
        native = helpers(source_path, ('digest', 'checked', 'locate', 'acquire_models', 'vectors'))
        base = source_builder['literals'](source_path.read_text(), 'N_BITS', 'MAX_SCANS')
        constants.update(base, ASSETS=audit.ASSETS, POOL_SHA=audit.POOL_SHA, POOL_ROWS=audit.POOL_ROWS, SHIFTS=audit.SHIFTS)
        data += [pins['assets'], pins['fold']]
        kernels, seal_name = [pins['freeze_ref']], RANK_SEAL
        program = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'], 'import numpy as np',
                               '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                               helpers(fusion / 'sim_pair_real_blind.py', ('file_for',)),
                               helpers(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                               native, 'def verify(path, pin):\n    return checked(path, pin).read_bytes()', spectrum_views,
                               *(getsource(method) for method in (output, candidate_key, rank)),
                               f'rank(inputs, Path("/kaggle/working"), {pins!r})', ''))
    compile(program, 'run.py', 'exec')
    metadata = dict(id=ref, title=ref.split('/')[1], code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                    kernel_sources=kernels, dataset_sources=data, docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=ref + '/1', observer_output=seal_name, runtime_sha256=sha256(program.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'rank', 'grade'))
    parser.add_argument('source', choices=('expolib', 'multims2'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--upstream')
    parser.add_argument('--donor', type=Path)
    print(json.dumps(build(**vars(parser.parse_args()))))
