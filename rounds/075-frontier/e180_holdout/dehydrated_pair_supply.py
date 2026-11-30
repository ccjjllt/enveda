"""Census independently measured July Enveda-180 water-loss precursor pairs."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import combinations, product
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path

from native_adduct_train_inventory import (
    COMPETITION, E18057, E180121, HISTORY, JULY, NP234, NP_TRANSFER, PINS, WHUF_SHA,
    assign_splits, audit_asset_scope, describe, digest, mounted, panels, verified,
)


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e180-july-dehydrated-pair-supply'
SOURCE = 'https://doi.org/10.5281/zenodo.21346580'
ROLES = {
    '[M-H2O+H]+': '[M+H]+',
    '[M-2H2O+H]+': '[M+H]+',
    '[M-H2O-H]-': '[M-H]-',
}
EXTRA = ('msrun_id', 'pool_id', 'merged_msms_ids', 'collision_energies_merged', 'molecular_formula')
CAP_PER_ROLE_SPLIT = 1000
PPM = 10
KEY = re.compile(r'[A-Z]{14}-[A-Z]{10}-[A-Z]')
CHARGE = re.compile(r'[+\-]\d*$')
MASK_COLS = ('adduct', 'inchikey', 'smiles', 'instrument', 'ionmode')


def present(raw):
    return raw if raw is not None and str(raw).strip().lower() not in ('', 'none', 'nan', 'unknown') else None


def label(raw):
    from frozen_identity import adduct

    return adduct(''.join(str(raw or '').split()))


def in_campaign(instrument, mode, ion):
    expected_mode = 'positive' if ion.endswith('+') else 'negative'
    return instrument == 'Bruker timsTOF Pro 2' and expected_mode in str(mode).lower()


def first_pass(source):
    forms, sources = defaultdict(set), defaultdict(set)
    raw, by_role = Counter(), defaultdict(set)
    for batch in source.iter_batches(columns=MASK_COLS, batch_size=16384):
        cols = batch.to_pydict()
        for annotation, key, smiles, instrument, mode in zip(*(cols[name] for name in MASK_COLS)):
            valid_key = isinstance(key, str) and KEY.fullmatch(key) is not None
            if valid_key and isinstance(smiles, str) and smiles:
                forms[key[:14]].add(smiles)
                sources[smiles].add(key[:14])
            ion = label(annotation)
            if ion in ROLES:
                raw[ion, str(annotation), 'all_instruments'] += 1
                if in_campaign(instrument, mode, ion):
                    raw[ion, str(annotation), 'same_timsTOF_campaign'] += 1
                    if valid_key and smiles:
                        by_role[ion].add((key, smiles))
            elif ion in ROLES.values() and in_campaign(instrument, mode, ion):
                raw[ion, str(annotation), 'same_timsTOF_campaign'] += 1
            elif present(annotation) is None:
                raw['unassigned', str(annotation), 'all_instruments'] += 1
            elif '-' in ion and any(x in ion for x in ('H2O', 'H4O2', 'H6O3')):
                raw['unsupported_water_like_label', str(annotation), 'all_instruments'] += 1
    return forms, sources, raw, by_role


def chemistry_pool(forms, sources, primary_raw, evaluation, historic, close_evaluation=None):
    """Close over the source, metric, and RDKit connectivity forms before exclusions."""
    todo = deque(sorted(primary_raw | set().union(*(s[1] for s in evaluation.values()))))
    seen, variants, alias_members = set(), defaultdict(dict), defaultdict(set)
    while todo:
        raw = todo.popleft()
        if raw in seen:
            continue
        seen.add(raw)
        for smiles in sorted(forms.get(raw, ())):
            info = describe(smiles)
            if info is not None:
                key = info[0]
                aliases = sources[smiles] | {info[1], key[0]}
                variants[key][smiles] = info
                for alias in aliases:
                    alias_members[alias].add(key)
                todo.extend(sorted(aliases - seen))

    aliases_for_key, cores_for_key = defaultdict(set), defaultdict(set)
    neighbors = defaultdict(set)
    for raw, keys in alias_members.items():
        first = min(keys)
        neighbors[first].update(keys)
        for key in keys:
            neighbors[key].add(first)
            aliases_for_key[key].add(raw)
    for key, members in variants.items():
        cores_for_key[key].update(set().union(*(info[2] for info in members.values())))

    groups, finished = [], set()
    for seed in sorted(variants):
        if seed in finished:
            continue
        component, pending = set(), [seed]
        while pending:
            key = pending.pop()
            if key not in component:
                component.add(key)
                pending.extend(neighbors[key] - component)
        finished.update(component)
        raw = set().union(*(aliases_for_key[k] for k in component))
        cores = set().union(*(cores_for_key[k] for k in component))
        groups.append((component, raw, cores))

    closure = close_evaluation(groups, evaluation) if close_evaluation else None
    pool, exclusions = {}, Counter()
    for component, raw, cores in groups:
        hits = []
        for name, (identities, connectivity, scaffolds) in evaluation.items():
            if component & identities or raw & connectivity:
                hits.append(name + '_identity_or_connectivity')
                # Other variants of an evaluator may expose further scaffold aliases.
                scaffolds.update(cores)
                connectivity.update(raw)
            if cores & scaffolds:
                hits.append(name + '_generic_scaffold')
        if not raw & primary_raw:
            continue
        if hits:
            exclusions.update(hits)
            continue
        for key in component:
            pool[key] = dict(raw_connectivities=sorted(raw), generic_scaffolds=sorted(cores),
                             historical_identity_overlap=bool(raw & historic))
    # Some evaluator scaffold sets may have expanded after an earlier component was read.
    for key, item in list(pool.items()):
        hits = [name + '_expanded_generic_scaffold' for name, (_, _, scaffolds) in evaluation.items()
                if scaffolds.intersection(item['generic_scaffolds'])]
        if hits:
            exclusions.update(hits)
            del pool[key]
    assign_splits(pool)
    audit = audit_asset_scope(pool, evaluation, (set(), set()))
    return pool, exclusions, audit, closure


def second_pass(source, pool, target_forms):
    from native_energy import energy_values
    from precursor_shifts import SHIFTS, PROTON

    roles = set(ROLES) | set(ROLES.values())
    shifts = SHIFTS | {'[M+H]+': PROTON}
    cols = (*MASK_COLS, 'pepmass', 'collision_energies',
            *(name for name in EXTRA if name in source.schema_arrow.names))
    candidates, counts = defaultdict(lambda: defaultdict(list)), Counter()
    offset = 0
    for batch in source.iter_batches(columns=cols, batch_size=8192):
        for relative, row in enumerate(batch.to_pylist()):
            exact = row['inchikey'], row['smiles']
            if exact not in target_forms:
                continue
            ion = label(row['adduct'])
            if ion not in roles or not in_campaign(row['instrument'], row['ionmode'], ion):
                continue
            info = describe(row['smiles'])
            if info is None or not info[5] or CHARGE.search(info[3]):
                counts[ion, 'invalid_or_non_neutral_parent'] += 1
                continue
            if exact[0][:14] not in {info[0][0], info[1]}:
                counts[ion, 'inconsistent_author_connectivity'] += 1
                continue
            if info[0] not in pool:
                counts[ion, 'excluded_parent'] += 1
                continue
            # Follow the validated July positive-mode electron-mass convention.
            polarity = 'positive' if ion.endswith('+') else 'negative'
            shift = .000548 if polarity == 'positive' else 0.
            try:
                precursor = float(row['pepmass'] or 0.) - shift
            except (TypeError, ValueError):
                counts[ion, 'unparseable_precursor'] += 1
                continue
            predicted = info[4] + shifts[ion]
            if not isfinite(precursor) or precursor <= 0 or abs(precursor - predicted) > precursor * PPM * 1e-6:
                counts[ion, 'independent_precursor_outside_10ppm'] += 1
                continue
            ce = energy_values(row['collision_energies'], polarity)
            merged = str(row.get('collision_energies_merged')).strip().lower() in ('true', '1', 'yes')
            status = 'merged' if merged else 'recorded_single' if len(ce) == 1 else 'missing_or_multiple'
            run = present(row.get('msrun_id'))
            micros = row.get('merged_msms_ids')
            candidates[exact][ion].append(dict(row=offset + relative, precursor_mz=precursor,
                                               raw_adduct=str(row['adduct']),
                                               ev=ce[0] if status == 'recorded_single' else None,
                                               energy_status=status, run=str(run) if run is not None else None,
                                               micros=frozenset(map(str, micros)) if isinstance(micros, (list, tuple)) else frozenset()))
            counts[ion, status] += 1
        offset += len(batch)
    return candidates, counts


def peak_signatures(source, wanted):
    """Use actual MS2 arrays to reject exact reuses and scaled copies."""
    import numpy as np

    wanted = sorted(wanted)
    fingerprints, offset = {}, 0
    for batch in source.iter_batches(columns=['mzs', 'intensities'], batch_size=2048):
        left, right = bisect_left(wanted, offset), bisect_left(wanted, offset + len(batch))
        mzs, intensities = batch.columns
        for index in wanted[left:right]:
            mz = np.asarray(mzs[index - offset].as_py(), dtype=float)
            it = np.asarray(intensities[index - offset].as_py(), dtype=float)
            if (mz.ndim != 1 or len(mz) < 3 or mz.shape != it.shape or not np.isfinite(mz).all()
                    or not np.isfinite(it).all() or (mz <= 0).any() or (it < 0).any() or (it > 0).sum() < 3):
                continue
            positive = it > 0
            peaks = np.column_stack((np.rint(mz[positive] * 1e4), np.rint(it[positive] / it.max() * 1e6))).astype('<i8')
            peaks = peaks[np.lexsort((peaks[:, 1], peaks[:, 0]))]
            fingerprints[index] = sha256(peaks.tobytes()).hexdigest()
        offset += len(batch)
        if right == len(wanted):
            break
    return fingerprints


def pair_evidence(a, b, fingerprints):
    left, right = fingerprints.get(a['row']), fingerprints.get(b['row'])
    if left is None or right is None:
        return None, 'invalid_peaks'
    if left == right:
        return None, 'identical_normalized_peaks'
    run_relation = ('unknown_run' if a['run'] is None or b['run'] is None else
                    'same_run' if a['run'] == b['run'] else 'different_run')
    if run_relation != 'different_run' and a['micros'] & b['micros']:
        return None, 'overlapping_microscans'
    if a['ev'] is None or b['ev'] is None:
        ce_relation = 'merged_energy' if 'merged' in {a['energy_status'], b['energy_status']} else 'missing_or_multiple_ev'
    elif a['ev'] == b['ev']:
        ce_relation = 'same_recorded_ev'
    elif abs(a['ev'] - b['ev']) <= 5:
        ce_relation = 'within_5_different_recorded_ev'
    else:
        ce_relation = 'different_recorded_ev'
    return (run_relation, ce_relation), None


def reject_shared_spectra(candidates, fingerprints):
    owners = defaultdict(set)
    for (_, smiles), ions in candidates.items():
        parent = describe(smiles)[0]
        for rows in ions.values():
            for row in rows:
                if signature := fingerprints.get(row['row']):
                    owners[signature].add(parent)
    shared = {sig for sig, parents in owners.items() if len(parents) > 1}
    return {row: sig for row, sig in fingerprints.items() if sig not in shared}


def pair_support(candidates, fingerprints, pool, include_historical=False):
    from precursor_shifts import WATER

    supported, representatives, rejections = defaultdict(set), defaultdict(dict), Counter()
    for (_, smiles), ions in candidates.items():
        key, _, _, formula, _, _ = describe(smiles)
        info = pool[key]
        for water, proton in ROLES.items():
            native = ions.get(water, ())
            if not native:
                continue
            anchor = ions.get(proton, ())
            strata = (info['split'], 'historical_identity_overlap' if info['historical_identity_overlap'] else 'history_unseen')
            if not any(record['row'] in fingerprints for record in native):
                continue
            supported[water, 'native_single_spectrum', *strata].add(key)
            if not any(record['row'] in fingerprints for record in anchor):
                supported[water, 'no_usable_proton_anchor', *strata].add(key)
            for kind, pairs in [('cross_ion', product(anchor, native)), ('same_native_ion', combinations(native, 2))]:
                for a, b in pairs:
                    if kind == 'cross_ion':
                        expected = WATER * (2 if water == '[M-2H2O+H]+' else 1)
                        tolerance = max(a['precursor_mz'], b['precursor_mz']) * PPM * 1e-6
                        if abs(a['precursor_mz'] - b['precursor_mz'] - expected) > tolerance:
                            rejections[water, 'observed_precursor_gap_outside_10ppm'] += 1
                            continue
                    evidence, reject = pair_evidence(a, b, fingerprints)
                    if evidence is None:
                        rejections[water, reject] += 1
                        continue
                    run, ce = evidence
                    supported[water, kind, ce, *strata].add(key)
                    supported[water, kind, ce, run, *strata].add(key)
                    if kind == 'cross_ion' and ce == 'same_recorded_ev' and (
                            include_historical or not info['historical_identity_overlap']):
                        # Prefer same-run evidence where available, then source row order.
                        order = (('same_run', 'unknown_run', 'different_run').index(run), a['row'], b['row'])
                        best = representatives[water, info['split']].get(key)
                        if best is None or order < best[0]:
                            representatives[water, info['split']][key] = (order, a, b, run, formula)
    manifest, support = [], []
    for (ion, split), members in sorted(representatives.items()):
        selected = sorted(members, key=lambda k: sha256((SLUG + pool[k]['molecule_id']).encode()).hexdigest())
        for key in selected[:CAP_PER_ROLE_SPLIT]:
            _, a, b, run, formula = members[key]
            row = dict(native_ion=ion, anchor_ion=ROLES[ion], split=split,
                       molecule_id=pool[key]['molecule_id'], split_group=pool[key]['split_group'],
                       source_run_relation=run, recorded_ev=a['ev'], anchor_row=a['row'], native_row=b['row'],
                       anchor_precursor_mz=a['precursor_mz'], native_precursor_mz=b['precursor_mz'],
                       anchor_peak_hash=fingerprints[a['row']], native_peak_hash=fingerprints[b['row']])
            if include_historical:
                row.update(historical_identity_overlap=pool[key]['historical_identity_overlap'],
                           calculated_neutral_formula=formula, recorded_anchor_adduct=a['raw_adduct'],
                           recorded_native_adduct=b['raw_adduct'])
            manifest.append(row)
    full = defaultdict(set)
    for scope, members in supported.items():
        full[scope[:-2] + ('all_splits', 'all_history')].update(members)
        full[scope[:-2] + ('all_splits', scope[-1])].update(members)
    for scope, members in sorted((supported | full).items()):
        cores = {core for key in members for core in pool[key]['generic_scaffolds']}
        support.append(dict(scope=scope, unique_identities=len(members), nonempty_generic_scaffolds=len(cores),
                            connected_groups=len({pool[key]['split_group'] for key in members})))
    return manifest, support, rejections


def counts(counter):
    return [dict(scope=scope, count=n) for scope, n in sorted(counter.items())]


def inventory(inputs, output, scratch, training=None):
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official identity metric RDKit is required')
    RDLogger.DisableLog('rdApp.*')
    paths = {key: mounted(inputs, *pin) for key, pin in PINS.items() if key != 'compact'}
    evaluation = panels(paths, scratch / 'whuf_labels.json')
    past = pq.read_table(paths['history'], columns=['inchikey14', 'scorer_key'])
    if len(past) != 277566:
        raise ValueError('Historical CASMI index row count changed')
    historic = (set(past['inchikey14'].to_pylist()) | set(past['scorer_key'].to_pylist())) - {None, ''}
    source = pq.ParquetFile(paths['source'])
    required_fields = {*MASK_COLS, 'mzs', 'intensities', 'pepmass', 'collision_energies'}
    if missing := required_fields - set(source.schema_arrow.names):
        raise ValueError(f'July source lacks fields: {sorted(missing)}')
    forms, aliases, raw, by_role = first_pass(source)
    target_forms = set().union(*by_role.values())
    pool, exclusions, audit, closure = chemistry_pool(
        forms, aliases, {key[:14] for key, _ in target_forms}, evaluation, historic,
        close_evaluation=training.close_evaluation if training else None)
    del forms, aliases
    candidates, checks = second_pass(source, pool, target_forms)
    ids = {record['row'] for ions in candidates.values() for scans in ions.values() for record in scans}
    raw_fingerprints = peak_signatures(source, ids) if ids else {}
    fingerprints = reject_shared_spectra(candidates, raw_fingerprints)
    manifest, support, rejections = pair_support(candidates, fingerprints, pool, include_historical=training is not None)
    result = dict(status='inventoried', competition_submission=False, metadata_only=True,
                  independent_labels_exported=False, peak_arrays_exported=False,
                  source=SOURCE, license='CC BY 4.0', source_mount=JULY,
                  source_rows=source.metadata.num_rows, source_fields=source.schema_arrow.names,
                  optional_recorded_fields={c: c in source.schema_arrow.names for c in EXTRA},
                  source_instrument='Bruker timsTOF Pro 2', raw_label_counts=counts(raw),
                  water_exact_source_forms={role: len(by_role[role]) for role in ROLES},
                  independent_precursor_checks=counts(checks), precursor_ppm=PPM,
                  eligible_peak_rows=len(ids), valid_peak_rows=len(raw_fingerprints),
                  cross_parent_duplicate_peak_rows=len(raw_fingerprints) - len(fingerprints),
                  pair_rejections=counts(rejections),
                  full_unique_support=support, manifest_pairs=len(manifest), manifest_cap_per_role_split=CAP_PER_ROLE_SPLIT,
                  manifest_offsets='zero-based global July parquet row numbers',
                  coverage_scope='Exact full author InChIKey and literal SMILES in the July campaign',
                  exclusions=counts(exclusions), holdout_overlap_after_exclusion=audit,
                  source_hashes={k: PINS[k][2] for k in paths} | {'whuf': WHUF_SHA},
                  training_manifest_policy='At most one exact-eV cross-ion pair per identity per role. History-unseen only. '
                  'Unknown-run rows retain campaign-level provenance only. No spectra are exported.')
    if training is not None:
        training.write(output, manifest, result, closure)
        return
    manifest_path = output / 'dehydrated_pair_manifest.json'
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n')
    result['manifest_sha256'] = digest(manifest_path)
    (output / 'dehydrated_pair_supply.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


def build(output, whuf, owner, training=False):
    from ast import parse
    from textwrap import indent

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    precursor_file = HERE.parent / 'source_rank_fusion/e180_precursor_transfer.py'
    precursor = precursor_file.read_text()
    constants = ('PROTON', 'WATER', 'SHIFTS')
    masses = [node for node in parse(precursor).body if hasattr(node, 'targets') and
              any(getattr(target, 'id', '') in constants for target in node.targets)]
    if len(masses) != len(constants):
        raise ValueError('Measured precursor mass constants changed')
    lines = precursor.splitlines(keepends=True)
    assets = {'census.py': Path(__file__).read_bytes(),
              'native_adduct_train_inventory.py': (HERE / 'native_adduct_train_inventory.py').read_bytes(),
              'frozen_identity.py': (HERE / 'select.py').read_bytes(),
              'native_energy.py': (HERE / 'energy.py').read_bytes(),
              'legacy_np.py': (HERE.parent / 'library_support/run.py').read_bytes(),
              'precursor_shifts.py': ''.join(''.join(lines[n.lineno - 1:n.end_lineno]) for n in masses).encode(),
              'whuf_labels.json': verified(whuf, WHUF_SHA).read_bytes()}
    entry = "from census import inventory\ninventory(inputs, Path('/kaggle/working'), scratch)"
    slug = SLUG
    if training:
        from dehydrated_teacher_roster import SLUG as roster_slug

        slug = roster_slug
        assets['dehydrated_teacher_roster.py'] = (HERE / 'dehydrated_teacher_roster.py').read_bytes()
        entry = ("from census import inventory\nimport dehydrated_teacher_roster as training\n"
                 "inventory(inputs, Path('/kaggle/working'), scratch, training=training)")
    for name, raw in assets.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
    payload = {name: common['pack'](value) for name, value in assets.items()}
    stage = f"""for name, (data, pin) in {payload!r}.items():
    raw = zlib.decompress(base64.b64decode(data))
    if sha256(raw).hexdigest() != pin:
        raise ValueError('Staged input failed integrity check')
    (scratch / name).write_bytes(raw)
sys.path.insert(0, str(scratch))
sys.dont_write_bytecode = True
{entry}
"""
    source = f"""import base64, subprocess, sys, tempfile, zlib
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix={slug + '-'!r}) as tmp:
    scratch = Path(tmp)
{indent(stage, '    ')}"""
    compile(source, 'run.py', 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    dataset_sources=[common['WHEEL'] + '/1', JULY, HISTORY],
                    kernel_sources=[E18057, E180121, NP234, NP_TRANSFER], competition_sources=[COMPETITION])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'run.py').write_text(source)
    (output / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--whuf-labels', type=Path, required=True)
    cli.add_argument('--owner', default='jiyujia')
    cli.add_argument('--teacher-roster', action='store_true')
    args = cli.parse_args()
    build(args.out, args.whuf_labels, args.owner, training=args.teacher_roster)
