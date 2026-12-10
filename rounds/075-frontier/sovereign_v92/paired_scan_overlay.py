"""Rank-1 adjudication using paired public E1 scores from distinct acquisitions."""

import hashlib
from itertools import combinations


def _has_independent_support(groups):
    positive = [group for group in groups if group['winner'] == 'B']
    if any(group['winner'] == 'A' for group in groups):
        return False
    for a, b in combinations(positive, 2):
        same_ion = (a['ionization_mode'], a['adduct']) == (b['ionization_mode'], b['adduct'])
        if not same_ion or set(a['ce_bin_lowers_ev']).isdisjoint(b['ce_bin_lowers_ev']):
            return True
    return False


def _fragment_votes(scans, tables):
    from frag_phys_magma import prepare_query_scans, score_query_against_table

    if any(table is None for table in tables):
        return []
    votes = []
    for scan in scans:
        usable = prepare_query_scans([scan])
        if usable:
            a, b = [score_query_against_table(table, usable)[2] for table in tables]
            votes.append(dict(scan, score_a=a, score_b=b))
    return votes


def _fragment_confirms(vote):
    return vote['n_b_wins'] > 0 and all(group['winner'] != 'A' for group in vote['groups'])


def _paired_scan_overlay(work, comp, is_rerun, state, fragment_guard=False):
    work = Path(work)
    target = work / 'submission.csv'
    original = target.read_bytes()
    with target.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    ids = [row['molecule_id'] for row in rows]
    if fields != ['molecule_id', 'smiles'] or len(set(ids)) != len(rows):
        raise ValueError('Unexpected 0.531 submission format or duplicate molecule IDs')

    if (state.get('_audit') or {}).get('status') != 'applied':
        raise RuntimeError('Missing successful e160 run in the 0.531 control')
    c2_audit = json.loads((work / 'c2a_real_audit.json').read_bytes())
    c2_changed = {row['mid'] for row in c2_audit.get('fired', [])} if c2_audit['written'] else set()
    if len(c2_changed) != c2_audit['written']:
        raise RuntimeError('C2 swap audit does not match the applied count')
    queries = _e1_read_queries(work, Path(comp), ids, is_rerun)
    scores, cache_status = _e1_load_scores(work, queries)
    if not scores:
        raise RuntimeError(f'No aligned E1 per-spectrum scores: {cache_status}')

    formula, key = _c2_chem()
    library = _c2_libmax(work, globals())
    ice, gl = state.get('_ice_out') or {}, state.get('_gl_out') or {}
    counts = Counter()
    diagnostics = []
    would_swap = set()
    if fragment_guard:
        from frag_phys_magma import build_fragment_mass_table

        fragment_table = lru_cache(maxsize=512)(build_fragment_mass_table)
    for row in rows:
        mid = row['molecule_id']
        ranked = row['smiles'].split(';')
        if mid not in queries or len(ranked) < 2:
            continue
        a, b = ranked[:2]
        a_key, b_key = key(a), key(b)
        if not a_key or not b_key or a_key == b_key or not formula(a) or formula(a) != formula(b):
            counts['no_distinct_isomer_pair'] += 1
            continue

        bucket = scores.get(mid, {})
        a_scores, b_scores = bucket.get(_e1_canonical(a), {}), bucket.get(_e1_canonical(b), {})
        paired = [dict(s, score_a=a_scores.get(str(s['spectrum_id'])), score_b=b_scores.get(str(s['spectrum_id'])))
                  for s in queries[mid]]
        _, vote = adjudicate([a, b], paired)
        counts['with_aligned_groups'] += bool(vote['n_valid_groups'])
        lm = library.get(mid)
        physically_covered = any(value is not None for model in (ice, gl) for value in (model.get(mid) or {}).values())
        reason = 'swap'
        fragment = None
        if mid in c2_changed:
            reason = 'c2_already_changed'
        elif lm is None or not math.isfinite(lm) or lm >= C2_LIB_GUARD:
            reason = 'library_guard'
        elif physically_covered:
            reason = 'physically_covered'
        elif not _has_independent_support(vote['groups']):
            reason = 'insufficient_concordant_acquisitions'
        elif fragment_guard:
            _, fragment = adjudicate([a, b], _fragment_votes(queries[mid], [fragment_table(a), fragment_table(b)]))
            if not _fragment_confirms(fragment):
                reason = 'fragment_guard'
        counts[reason] += 1
        diagnostics.append(dict(molecule_id=mid, top_two=[a, b], library_max=lm if lm is not None and math.isfinite(lm) else None,
                                physically_covered=physically_covered, decision=reason, fragment_vote=fragment, **vote))
        if reason == 'swap':
            would_swap.add(mid)
            row['smiles'] = ';'.join([b, a, *ranked[2:]])

    if would_swap:
        filename = 'submission.csv' if is_rerun else '075_paired_scan_dryrun.csv'
        _e1_dump_table(work / filename, rows, fields)
    audit = dict(status='applied' if is_rerun and would_swap else 'scored', hidden_rerun=is_rerun, fragment_guard=fragment_guard,
                 original_sha256=hashlib.sha256(original).hexdigest(),
                 submission_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                 query_molecules=len(queries), scored_molecules=len(scores), cache_status=cache_status,
                 counts=dict(counts), would_swap=len(would_swap), written=len(would_swap) if is_rerun else 0)
    (work / '075_paired_scan_pairs.json').write_text(json.dumps(diagnostics, allow_nan=False))
    (work / '075_paired_scan_status.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    print('[075-paired-scan]', json.dumps(audit, allow_nan=False), flush=True)
