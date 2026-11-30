"""Allocate measured July water-loss teacher pairs for disjoint model development."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from math import isfinite


SLUG = 'enveda-075-july-dehydrated-teacher-roster'
PRIMARY_NATIVE_ION = '[M-H2O+H]+'
MAX_WRONG_NEUTRAL_DELTA_DA = 10.
MANIFEST = 'dehydrated_teacher_roster_manifest.json'
SEAL = 'dehydrated_teacher_roster_seal.json'
MATCH_FIELDS = ('native_ion', 'split', 'recorded_ev', 'source_run_relation')


def close_evaluation(groups, evaluation):
    """Expand evaluator scaffolds through every reachable July target alias component."""
    by_core = defaultdict(list)
    for index, (_, _, cores) in enumerate(groups):
        for core in cores:
            by_core[core].append(index)

    report = {}
    for name, (identities, connectivity, scaffolds) in evaluation.items():
        seeds = {i for i, (keys, raw, cores) in enumerate(groups)
                 if keys & identities or raw & connectivity or cores & scaffolds}
        initial_cores = len(scaffolds)
        reached = set(seeds)
        pending = deque(seeds)
        while pending:
            for core in groups[pending.popleft()][2] - scaffolds:
                scaffolds.add(core)
                for index in by_core[core]:
                    if index not in reached:
                        reached.add(index)
                        pending.append(index)
        report[name] = dict(direct_alias_components=len(seeds), closed_alias_components=len(reached),
                            additional_generic_scaffolds=len(scaffolds) - initial_cores)
    return report


def match_key(row):
    return tuple(row[name] for name in MATCH_FIELDS)


def wrong_teachers(rows):
    """Choose disjoint reciprocal swaps by distance and stable row identity."""
    strata, wrong = defaultdict(list), {}
    for row in rows:
        strata[match_key(row)].append(row)
    for group in strata.values():
        group.sort(key=lambda row: (row['neutral_mass'], row['pair_id']))
        edges = []
        for i, left in enumerate(group):
            for j in range(i + 1, len(group)):
                right = group[j]
                delta = right['neutral_mass'] - left['neutral_mass']
                if delta > MAX_WRONG_NEUTRAL_DELTA_DA:
                    break
                if left['split_group'] != right['split_group']:
                    edges.append((delta, left['pair_id'], right['pair_id']))
        for _, left, right in sorted(edges):
            if left in wrong or right in wrong:
                continue
            wrong[left], wrong[right] = right, left
    return wrong


def write(output, rows, seal, closure):
    from census import CAP_PER_ROLE_SPLIT, ROLES, counts, digest
    from precursor_shifts import PROTON, SHIFTS

    anchor_shifts = SHIFTS | {'[M+H]+': PROTON}
    role_splits, history, components = Counter(), Counter(), defaultdict(set)
    component_splits, identity_assignments, scan_splits = defaultdict(set), set(), defaultdict(set)
    by_id = {}
    for row in rows:
        ion, split, ev, relation = match_key(row)
        identity = (ion, row['molecule_id'])
        component = row['split_group']
        if (ROLES.get(ion) != row['anchor_ion'] or split not in ('train', 'validation')
                or not isfinite(ev) or ev <= 0 or relation not in ('same_run', 'unknown_run', 'different_run')
                or identity in identity_assignments or row['anchor_peak_hash'] == row['native_peak_hash']
                or not all(0 <= row[key] < seal['source_rows'] for key in ('anchor_row', 'native_row'))):
            raise ValueError('Invalid measured teacher pair')
        identity_assignments.add(identity)
        component_splits[component].add(split)
        scan_splits[row['anchor_row']].add(split)
        scan_splits[row['native_row']].add(split)
        role_splits[ion, split] += 1
        history[ion, split, row['historical_identity_overlap']] += 1
        components[ion, split].add(component)
        mass = row['anchor_precursor_mz'] - anchor_shifts[row['anchor_ion']]
        if not isfinite(mass) or mass <= 0 or not row['calculated_neutral_formula']:
            raise ValueError('Invalid neutral precursor')
        identity_text = '|'.join(map(str, (SLUG, ion, row['molecule_id'], row['anchor_row'], row['native_row'])))
        row.update(pair_id=sha256(identity_text.encode()).hexdigest(), neutral_mass=mass)
        by_id[row['pair_id']] = row
    if (not rows or not closure or len(by_id) != len(rows)
            or any(len(splits) != 1 for splits in component_splits.values())
            or any(len(splits) != 1 for splits in scan_splits.values())
            or max(role_splits.values()) > CAP_PER_ROLE_SPLIT
            or any(count for panel in seal['holdout_overlap_after_exclusion'].values() for count in panel.values())):
        raise ValueError('Teacher roster scope changed')

    wrong = wrong_teachers(rows)
    summaries = defaultdict(Counter)
    for row in rows:
        key = match_key(row)
        summary = summaries[key]
        summary['true_pairs'] += 1
        peer = by_id.get(wrong.get(row['pair_id']))
        row.update(wrong_teacher_pair_id=None, wrong_teacher_anchor_row=None,
                   wrong_teacher_anchor_precursor_mz=None, wrong_teacher_anchor_peak_hash=None,
                   wrong_teacher_neutral_mass_error_da=None)
        if peer is None:
            continue
        delta = abs(row['neutral_mass'] - peer['neutral_mass'])
        if (wrong.get(peer['pair_id']) != row['pair_id'] or match_key(peer) != key
                or peer['split_group'] == row['split_group'] or delta > MAX_WRONG_NEUTRAL_DELTA_DA
                or peer['anchor_peak_hash'] in (row['anchor_peak_hash'], row['native_peak_hash'])):
            raise ValueError('Invalid reciprocal teacher control')
        row.update(wrong_teacher_pair_id=peer['pair_id'], wrong_teacher_anchor_row=peer['anchor_row'],
                   wrong_teacher_anchor_precursor_mz=peer['anchor_precursor_mz'],
                   wrong_teacher_anchor_peak_hash=peer['anchor_peak_hash'], wrong_teacher_neutral_mass_error_da=delta)
        summary['matched_true_pairs'] += 1
        summary['matched_within_1_da'] += delta <= 1.
        summary['matched_within_5_da'] += delta <= 5.
        summary['matched_same_calculated_formula'] += row['calculated_neutral_formula'] == peer['calculated_neutral_formula']

    role_order = {ion: index for index, ion in enumerate(ROLES)}
    rows.sort(key=lambda row: (role_order[row['native_ion']], row['split'], row['pair_id']))
    path = output / MANIFEST
    path.write_text(json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
    seal.update(status='roster_sealed', manifest_schema_version=1, primary_native_ion=PRIMARY_NATIVE_ION,
                manifest=MANIFEST, manifest_sha256=digest(path), manifest_role_split_counts=counts(role_splits),
                manifest_history_counts=counts(history), manifest_connected_group_counts=counts(
                    {key: len(values) for key, values in components.items()}),
                pairing_groups=[dict(zip(MATCH_FIELDS, key)) | dict(
                    true_pairs=stats['true_pairs'], matched_true_pairs=stats['matched_true_pairs'],
                    matched_within_1_da=stats['matched_within_1_da'], matched_within_5_da=stats['matched_within_5_da'],
                    matched_same_calculated_formula=stats['matched_same_calculated_formula'])
                    for key, stats in sorted(summaries.items())],
                wrong_teacher_matched_pairs=len(wrong), reciprocal_teacher_swaps=len(wrong) // 2,
                wrong_teacher_max_neutral_delta_da=MAX_WRONG_NEUTRAL_DELTA_DA, evaluator_scaffold_closure=closure,
                wrong_teacher_policy='Reciprocal nearest-first swaps among distinct connected components inside each '
                'native ion, split, exact recorded eV and source run relation. Unmatched true pairs retain null controls.',
                training_manifest_policy='One exact-eV measured cross-ion pair per identity and ion role, across all '
                'frozen historical CASMI index statuses. Source run relations preserve unknown provenance. '
                'Calculated formula is derived from the paired source structure. Only metadata are exported.')
    (output / SEAL).write_text(json.dumps(seal, indent=2, sort_keys=True, allow_nan=False) + '\n')
