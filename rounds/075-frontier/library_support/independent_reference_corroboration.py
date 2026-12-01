"""Measure whether independent spectral references corroborate the same query fragments."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import harmonized_msg_peaks as msg
import learned_peak_pairs as base


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data' / 'references'
SLUG = 'enveda-075-library-reference-corroboration'
FEATURES = 'reference_corroboration_blind.json'
SEAL_CORR = 'reference_corroboration_seal.json'
RESULT = 'reference_corroboration_grade.json'
POLICY = (
    'Freeze the measured FT/MassSpecGym union, reference accessions and original order. For candidates represented '
    'in both libraries, reject near-replicas between the reference spectra and require at least four query core '
    'peaks jointly aligned to both. Compare measured fragments with the frozen same-adduct, same-source, same-'
    'instrument, 10 ppm wrong molecule, using the same candidate references, masses and placement. Preserve all '
    'candidates, order after the first five and the strong .90 cosine lock. Fit the challenger margin on the '
    'opposite query source only, purging all held truth identities and generic scaffolds. No held labels in blind.'
)


def shared_peaks(query, left, right):
    if query is None or near_replica(query, left) or near_replica(query, right):
        return [0., 0., 0.]
    core = query[2:4]
    x = {i: weight for weight, i, _ in matches(core, left[2:4])}
    y = {i: weight for weight, i, _ in matches(core, right[2:4])}
    common = x.keys() & y.keys()
    if len(common) < 4:
        return [0., 0., 0.]
    common = sorted(common)
    return [float(sum(min(x[i], y[i]) for i in common)),
            float(sum(core[1][i] ** 2 for i in common)), min(len(common), 20) / 20.]


def blind_corroboration(inputs, out, refs, previous):
    verify_runtime()
    held, npz, hseal = read_preparation(inputs, refs['held'], 'blind')
    fit = read_arrays(npz, hseal['coverage']['spectra_pairs'], ('real', 'wrong', 'zero'))['real'][2]
    ft_rows = existing_ft(inputs, refs['held'], refs['ft'], held)
    old = pin(kernel_file(inputs, refs['blind']['ref'], BLIND_SEAL), refs['blind']['sha256'])
    old_seal = json.loads(old.read_bytes())
    if (old_seal['refs'] != {k: v for k, v in refs.items() if k != 'blind'}
            or old_seal['queries'] != QUERY_ROWS or not old_seal['no_query_truth_projected']):
        raise ValueError('MassSpecGym candidate freeze differs from the verified held roster')
    msg_rows = json.loads(pin(old.with_name(BLIND), old_seal['blind_sha256']).read_bytes())
    intersection = {
        alias: {key: accession for key, _, accession in msg_rows[alias]['real']
                if key in {item[0] for item in ft_rows[alias]}}
        for alias in held
    }
    used = {accession for candidates in intersection.values() for accession in candidates.values()}
    references = {}
    table = peak_asset(inputs, refs['asset'], previous)
    for batch in table.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            accession = row['source_id']
            if accession in used:
                references[accession] = peaks(row, False)
    if references.keys() != used or any(value is None for value in references.values()):
        raise ValueError('A jointly nominated exact reference is missing')
    train = pq.ParquetFile(source_train(inputs))
    offsets = {offset for alias, candidates in ft_rows.items() for key, _, offset in candidates
               if key in intersection[alias]}
    offsets.update(held[alias]['offset'] for alias, matches_ in intersection.items() if matches_)
    offsets.update(held[alias]['control_offset'] for alias, matches_ in intersection.items()
                   if matches_ and held[alias]['masked_control'])
    raw = fetch(train, offsets, QUERY_COLUMNS) if offsets else {}
    rows, census = {}, Counter()
    for alias, query in held.items():
        stock = query['candidate_ids']
        original = fit[query['start']:query['start'] + query['size'], 0].tolist()
        current, current_value = current_contest(stock, original, ft_rows[alias])
        measured = msg_rows[alias]['real']
        candidate_value = dict(zip(current, current_value, strict=True))
        candidate_value.update({key: max(score, candidate_value.get(key, 0.))
                                for key, score, _ in measured})
        order = combine(current, current_value, measured)
        locked = bool(order and candidate_value[order[0]] >= LOCK)
        support, null = [], []
        ft_offsets = {key: offset for key, _, offset in ft_rows[alias]}
        measured_query = raw.get(query['offset'])
        donor = raw.get(query['control_offset']) if measured_query is not None and query['masked_control'] else None
        if donor is not None and (channel(donor) != channel(measured_query) or donor['adduct'] != measured_query['adduct']
                                  or abs(donor['precursor_mz'] - measured_query['precursor_mz'])
                                  > measured_query['precursor_mz'] * 1.000001e-5):
            raise ValueError('The measured acquisition does not match its sealed wrong-spectrum witness')
        for key in order[:5]:
            r, w = [0., 0., 0.], [0., 0., 0.]
            if key in intersection[alias]:
                left = peaks(raw[ft_offsets[key]], False)
                right = references[intersection[alias][key]]
                if left is not None and not near_replica(left, right):
                    r = shared_peaks(peaks(measured_query, True), left, right)
                    if donor is not None:
                        w = shared_peaks(peaks(donor, True), left, right)
                    census['independent_candidate_pairs'] += 1
                else:
                    census['near_replica_candidate_pairs'] += 1
            support.append(r)
            null.append(w)
        census['queries_real_support'] += any(x[0] > 0 for x in support)
        census['queries_wrong_support'] += any(x[0] > 0 for x in null)
        census['unlocked_with_real_support'] += not locked and any(x[0] > 0 for x in support)
        rows[alias] = dict(order=order, scores=[candidate_value[key] for key in order[:5]],
                           real=support, wrong=null, locked=locked)
    if len(rows) != QUERY_ROWS:
        raise ValueError('Blind comparison did not retain the exact query roster')
    publish(out, SEAL_CORR, dict(status='sealed', policy=POLICY, refs=refs, queries=len(rows),
                                census=dict(census), labels_projected=False, competition_submission=False,
                                feature_sha256=emit(out / FEATURES, rows), runtime_sha256=file_sha(Path(__file__))))


def pair_design(row, rank, view):
    core = row['features']
    x = np.asarray([row['scores'][rank], 1 / (rank + 1), *core[view][rank]], dtype=float)
    y = np.asarray([row['scores'][0], 1., *core[view][0]], dtype=float)
    if view == 'scores_only':
        x[2:] = y[2:] = 0.
    return x - y


def estimate_weights(rows, view):
    values, weights = [], []
    for row in rows:
        order = row['order'][:5]
        if row['locked'] or row['truth'] not in order or len(order) < 2:
            continue
        index = order.index(row['truth'])
        rivals = range(1, len(order)) if index == 0 else [index]
        values.extend(pair_design(row, rank, view) * (-1 if index == 0 else 1) for rank in rivals)
        weights.extend([1 / len(rivals)] * len(rivals))
    if len(values) < 16:
        return np.zeros(5), len(values)
    x = np.stack(values)
    w = np.asarray(weights)
    w /= w.sum()
    out = np.zeros(x.shape[1])
    penalty = .04
    for _ in range(12):
        z = 1. / (1. + np.exp(np.clip(x @ out, -30., 30.)))
        curvature = x.T @ ((w*z*(1-z))[:, None] * x)
        out += np.linalg.solve(curvature + penalty*np.eye(len(out)), x.T @ (w*z) - penalty*out)
    return out, len(values)


def order_for(row, view, weights):
    order = row['order'].copy()
    if row['locked'] or len(order) < 2:
        return order
    if view.startswith('fixed_'):
        signal = row['features'][view[6:]]
        score = [value + .125 * f[0] for value, f in zip(row['scores'], signal, strict=True)]
        pick = max(range(len(score)), key=score.__getitem__)
    else:
        score = [0.] + [float(weights @ pair_design(row, i, view)) for i in range(1, len(row['scores']))]
        pick = max(range(len(score)), key=score.__getitem__)
        if score[pick] <= .15:
            return order
    if view not in ('scores_only',) and row['features'][view.removeprefix('fixed_')][pick][0] == 0.:
        return order
    order[0], order[pick] = order[pick], order[0]
    return order


def grade_corroboration(inputs, out, refs, prediction):
    verify_runtime()
    held, _, hseal = read_preparation(inputs, refs['held'], 'blind')
    pred = pin(kernel_file(inputs, prediction['ref'], SEAL_CORR), prediction['sha256'])
    seal = json.loads(pred.read_bytes())
    if (seal['policy'] != POLICY or seal['refs'] != refs or seal['queries'] != QUERY_ROWS
            or seal['labels_projected'] or seal['competition_submission']):
        raise ValueError('Wrong blind seal for corroboration grade')
    rows = json.loads(pin(pred.with_name(FEATURES), seal['feature_sha256']).read_bytes())
    if rows.keys() != held.keys():
        raise ValueError('The independent grading roster differs from the blind run')
    train = pq.ParquetFile(source_train(inputs))
    raw = fetch(train, {row['offset'] for row in held.values()}, META_COLUMNS)
    describe = chemistry_factory()
    all_rows = []
    for alias, q in held.items():
        original = rows[alias]
        datum = raw[q['offset']]
        key, scaffold, bucket, _, _ = describe(datum['normalized_smiles'])
        if not bucket or scaffold != q['scaffold'] or channel(datum)[0] != q['source']:
            raise ValueError('Official label no longer matches the anonymous acquisition')
        order = original['order']
        n = min(5, len(order))
        if len(order) != len(set(order)) or not all(len(original[k]) == n for k in ('scores', 'real', 'wrong')):
            raise ValueError('Altered finite candidate budget')
        features = {k: original[k] for k in ('real', 'wrong')}
        features['scores_only'] = [[0., 0., 0.] for _ in range(n)]
        all_rows.append(dict(order=order, truth=key, source=q['source'], scaffold=scaffold, wrong=q['masked_control'],
                             locked=original['locked'], scores=original['scores'], features=features))
    reports, judged = {}, []
    for source in HELD_QUERY:
        test = [row for row in all_rows if row['source'] == source]
        withheld_key = {row['truth'] for row in test}
        withheld_scaffold = {row['scaffold'] for row in test}
        fit = [row for row in all_rows if row['source'] != source and row['truth'] not in withheld_key
               and row['scaffold'] not in withheld_scaffold]
        if not (fit and test):
            raise ValueError('The source and scaffold held-out cross fit has no support')
        vals = {}
        for view in ('scores_only', 'real'):
            weights, count = estimate_weights(fit, view)
            vals[view] = [weights.tolist(), count]
        arms = {'scores_only': vals['scores_only'][0], 'real': vals['real'][0], 'wrong': vals['real'][0],
                'fixed_real': None, 'fixed_wrong': None}
        graded = []
        for row in test:
            mapped = {'stock': row['order']}
            for view, weights in arms.items():
                mapped[view] = order_for(row, view, np.asarray(weights) if weights is not None else None)
            if any(set(order) != set(mapped['stock']) or order[5:] != mapped['stock'][5:] or
                   (row['locked'] and order != mapped['stock']) for order in mapped.values()):
                raise ValueError('Cross-reference rank policy changed candidates or a locked head')
            ranks = {arm: order.index(row['truth']) + 1 if row['truth'] in order else 0
                     for arm, order in mapped.items()}
            graded.append(dict(scaffold=row['scaffold'], matched_wrong=row['wrong'],
                               supported=any(x[0] for x in row['features']['real']), **ranks))
        judged.extend(graded)
        reports[source] = dict(fit_rows=len(fit), fit_weights_and_pairs=vals,
                               metrics={arm: metrics(graded, arm, 'stock') for arm in arms})
    baseline_check = metrics(judged, 'stock', 'stock')
    if ((len(judged), baseline_check['top1'], baseline_check['top25']) != PRIOR_BASE[:3]
            or abs(baseline_check['mrr25'] - PRIOR_BASE[3]) > 1e-12):
        raise ValueError('Verified original FT/MassSpecGym union ranking did not reproduce')
    groups = dict(all=judged, matched_wrong=[r for r in judged if r['matched_wrong']],
                  real_support=[r for r in judged if r['supported']])
    summaries = {}
    for name, group in groups.items():
        summaries[name] = {arm: metrics(group, arm, 'stock') for arm in ('stock', *arms)}
        summaries[name]['real_vs_wrong'] = metrics(group, 'real', 'wrong')
        summaries[name]['fixed_real_vs_fixed_wrong'] = metrics(group, 'fixed_real', 'fixed_wrong')
    publish(out, RESULT, dict(status='scored', policy=POLICY, prediction=prediction, refs=refs,
                              baseline=baseline_check, groups=summaries, folds=reports, census=seal['census'],
                              individual_rows_exported=False, competition_submission=False,
                              runtime_sha256=file_sha(Path(__file__))))


def build(stage, out, blind_pin=None):
    old = json.loads((REFS / '075-harmonized-msg-peaks-2026-11-30.json').read_bytes())
    if old['status'] != 'VERIFIED':
        raise ValueError('Expect exact verified library universe')
    witnessed = old['stages']
    refs = witnessed['grade']['result']['refs']
    previous = witnessed['assets']['result']['metadata']
    score = witnessed['grade']['result']['results']['all']['union_real']
    before = (score['n'], score['top1'], score['top25'], score['mrr25'])
    with TemporaryDirectory(prefix='reference-corroboration-') as tmp:
        fixed = Path(tmp) / 'package'
        msg.build('grade', fixed, asset_seal=refs['asset']['sha256'], blind_seal=refs['blind']['sha256'])
        earlier = (fixed / 'run.py').read_text().rstrip().rsplit('\n', 1)[0]
        meta = json.loads((fixed / 'kernel-metadata.json').read_bytes())
    constants = dict(FEATURES=FEATURES, SEAL_CORR=SEAL_CORR, RESULT=RESULT, POLICY=POLICY, PRIOR_BASE=before)
    target = f'{base.OWNER}/{SLUG}-blind/1'
    if stage == 'blind':
        from learned_peak_pairs_ft_recall import QUERY_COLUMNS
        constants.update(QUERY_COLUMNS=QUERY_COLUMNS)
        methods = (base.matches, msg.near_replica, shared_peaks, blind_corroboration)
        call, product = f'blind_corroboration(inputs, out, {refs!r}, {previous!r})', SEAL_CORR
    else:
        if len(blind_pin or '') != 64:
            raise ValueError('Exact blind SHA is needed')
        methods = (pair_design, estimate_weights, order_for, grade_corroboration)
        call = f"grade_corroboration(inputs, out, {refs!r}, {dict(ref=target, sha256=blind_pin)!r})"
        meta['kernel_sources'] = [refs['held']['ref'], target]
        product = RESULT
    slug = SLUG + '-' + stage
    code = '\n\n'.join((earlier, '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
                         *map(getsource, methods), call)) + '\n'
    compile(code, slug, 'exec')
    meta.update(id=f'{base.OWNER}/{slug}', title=slug)
    out.mkdir(parents=True, exist_ok=False)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(status='PACKAGED', ref=meta['id']+'/1', runtime_sha256=sha256(code.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), outputs=[product], output=product,
                stage=stage, mounts=meta['kernel_sources'], device='CPU', private=True, internet=False,
                competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
