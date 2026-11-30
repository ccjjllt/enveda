"""Extend the exact role-specific V1 PubChem window samples without replacement."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import native_candidate_objective_broad_pool as v1
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-native-broad-adaptive'
V1_SOURCE_SHA = 'b9eff39eeef761437880bba001834517b6fc144e1e77889ad10acc05cee607ee'
PILOT_CAPS = {'train': 96, 'validation': 64}
RAW_LIMIT = 8192
PREFIX_ANCHORS = 4
DENSITY = 'native_broad_pool_adaptive_density.json'


def window_ordinals(stores, center, tolerance, row_id):
    lo, hi = center - tolerance, center + tolerance
    spans, stops = [], [0]
    for tier, (mass, _, _) in stores.items():
        start, stop = int(mass.searchsorted(lo)), int(mass.searchsorted(hi, side='right'))
        spans.append((tier, start))
        stops.append(stops[-1] + stop - start)
    count = stops[-1]
    rng = Random(int.from_bytes(stable('index-window', row_id), 'big'))
    prefix = rng.sample(range(count), min(count, RAW_SAMPLE[-1]))
    return spans, stops, lo, hi, prefix, rng


def complement_sample(rng, count, prefix, limit):
    """Sample ranks in the complement, then expand them past the V1 ordinals."""
    remaining = count - len(prefix)
    ranks = rng.sample(range(remaining), min(remaining, limit))
    taken = sorted(prefix)
    translated, skips = {}, 0
    for rank in sorted(ranks):
        while skips < len(taken) and taken[skips] <= rank + skips:
            skips += 1
        translated[rank] = rank + skips
    return [translated[rank] for rank in ranks]


def scan_ordinals(stores, window, ordinals, role, decode, keys, cores, accepted, fast=False, target=None):
    from bisect import bisect_right
    from rdkit import Chem

    spans, stops, lo, hi = window
    stats = Counter()
    for offset in ordinals:
        if target is not None and len(accepted) >= target:
            break
        tier_idx = bisect_right(stops, offset) - 1
        tier, start = spans[tier_idx]
        source_row = start + offset - stops[tier_idx]
        mass, off, encoded = stores[tier]
        index_mass, a, b = float(mass[source_row]), int(off[source_row]), int(off[source_row + 1])
        if not (lo <= index_mass <= hi and 0 <= a < b <= len(encoded)):
            raise ValueError(f'Malformed sampled PubChem row: {tier}/{source_row}')
        stats['sampled_rows'] += 1
        literal = encoded[a:b].tobytes().decode('ascii')
        if fast:
            try:
                raw = Chem.MolFromSmiles(literal)
                raw_cores = generic_cores(raw) if raw is not None else ()
            except (RuntimeError, ValueError):
                raw_cores = ()
            if any(sha256(s.encode()).hexdigest() in cores for s in raw_cores):
                # V1 includes every raw generic scaffold in its protected set comparison.
                stats['early_protected_scaffold'] += 1
                stats['protected_identity_or_scaffold'] += 1
                continue
        info = decode(literal)
        if info is None:
            stats['outside_chemistry_scope'] += 1
            continue
        key, aliases, scaffolds, _, actual, _, _, partition = info
        if not isfinite(actual) or not lo <= actual <= hi:
            stats['rdkit_outside_window'] += 1
            continue
        if aliases & keys or scaffolds & cores:
            stats['protected_identity_or_scaffold'] += 1
            continue
        if partition != {ROLE_BIT[role]}:
            stats['other_or_mixed_partition'] += 1
            continue
        if key in accepted:
            stats['official_identity_duplicates'] += 1
            continue
        accepted[key] = (tier, source_row, info)
    return stats


def prefix_signature(accepted):
    from rdkit import DataStructs

    stream = sha256()
    for key, (tier, ordinal, info) in accepted.items():
        stream.update(f'{key}/{tier}/{ordinal}\n'.encode())
        stream.update(DataStructs.BitVectToBinaryText(info[6]))
    return stream.hexdigest()


def adaptive_window(stores, row, role, decode, keys, cores):
    center, accepted, prefix_stats = sample_window_v1(stores, row, role, decode, keys, cores)
    row_id = row['parquet_row']
    if row_id in WINDOW_AUDIT:
        raise ValueError('Window audit encountered a duplicated measured scan')
    v1_accepted = len(accepted)
    v1_sampled = prefix_stats['sampled_rows']
    target = max(DECK_WIDTHS.values()) - 1
    tolerance = row['precursor_mz'] * PPM * 1e-6
    *window, prefix, rng = window_ordinals(stores, center, tolerance, row_id)
    spans, stops, lo, hi = window
    count = stops[-1]
    if count != prefix_stats['index_window_rows'] or v1_sampled > len(prefix):
        raise ValueError('Original window and reconstructed V1 prefix disagree')

    if len(PREFIX_AUDIT) < PREFIX_ANCHORS and v1_sampled:
        replay = {}
        fast_stats = scan_ordinals(stores, window, prefix[:v1_sampled], role, decode, keys, cores, replay, fast=True)
        original, accelerated = prefix_signature(accepted), prefix_signature(replay)
        PREFIX_AUDIT.append(dict(parquet_row=row_id, sampled=v1_sampled, v1_accepted=v1_accepted,
                                 fast_accepted=len(replay), v1_identity_fp_sha256=original,
                                 fast_identity_fp_sha256=accelerated,
                                 early_protected_scaffold=fast_stats['early_protected_scaffold'],
                                 exact=original == accelerated))
    fast = (len(PREFIX_AUDIT) == PREFIX_ANCHORS
            and all(anchor['exact'] for anchor in PREFIX_AUDIT)
            and sum(anchor['v1_accepted'] for anchor in PREFIX_AUDIT) > 0
            and sum(anchor['early_protected_scaffold'] for anchor in PREFIX_AUDIT) > 0)

    extension = Counter()
    if v1_accepted < target and v1_sampled < count:
        if v1_sampled != len(prefix):
            raise ValueError('Underfull V1 prefix did not evaluate all predeclared draws')
        extras = complement_sample(rng, count, prefix, RAW_LIMIT - v1_sampled)
        extension = scan_ordinals(stores, window, extras, role, decode, keys, cores, accepted, fast=fast, target=target)
    total_sampled = v1_sampled + extension['sampled_rows']
    if v1_accepted >= target:
        reason = 'target_in_v1_prefix'
    elif len(accepted) >= target:
        reason = 'target_after_extension'
    elif total_sampled == count:
        reason = 'window_exhausted'
    else:
        reason = 'raw_limit'
    WINDOW_AUDIT[row_id] = dict(parquet_row=row_id, molecule_id=row['molecule_id'],
                                precursor_mz=row['precursor_mz'], neutral_center=center, lo=lo, hi=hi,
                                index_rows=count, index_rows_by_tier={tier: stops[i+1]-stops[i]
                                                                    for i, (tier, _) in enumerate(spans)},
                                v1_sampled_rows=v1_sampled, v1_accepted_negatives=v1_accepted,
                                extension_sampled_rows=extension['sampled_rows'],
                                extension_accepted_negatives=len(accepted)-v1_accepted,
                                accepted_negatives=len(accepted), sampled_rows=total_sampled,
                                acceptance_fraction=len(accepted)/total_sampled if total_sampled else None,
                                stop=reason, fast_extension=bool(extension['sampled_rows'] and fast),
                                extension_counts=dict(extension))
    if len(WINDOW_AUDIT) % 16 == 0:
        recent = list(WINDOW_AUDIT.values())[-16:]
        print(json.dumps(dict(role=role, adaptive_done=len(WINDOW_AUDIT),
                              recent_sampled=sum(w['sampled_rows'] for w in recent),
                              recent_full256=sum(w['accepted_negatives'] >= target for w in recent))), flush=True)
    totals = prefix_stats + extension
    totals.update(accepted_distinct=len(accepted)-totals['accepted_distinct'])
    return center, accepted, totals


def run_adaptive(inputs, out, role, ref, pin, profiles):
    global CAPS

    CAPS = PILOT_CAPS
    make_pool(inputs, out, role, ref, pin, profiles)
    rows = list(WINDOW_AUDIT.values())
    report_path = out / PROOF
    report = json.loads(report_path.read_bytes())
    if len(rows) != report['queries'] or any(w['sampled_rows'] > RAW_LIMIT for w in rows):
        raise ValueError('Adaptive window coverage differs from the deck seal')
    density = out / DENSITY
    target = max(DECK_WIDTHS.values()) - 1
    density.write_text(json.dumps(dict(role=role, target_negatives=target, raw_limit=RAW_LIMIT,
                                       v1_prefix=list(RAW_SAMPLE), v1_source_sha256=V1_SOURCE_SHA,
                                       prespecified_prefix_anchors=PREFIX_ANCHORS, prefix_audit=PREFIX_AUDIT,
                                       windows=rows), indent=2, allow_nan=False) + '\n')
    report['adaptive_sampling'] = dict(raw_limit=RAW_LIMIT, target_negatives=target,
                                       v1_source_sha256=V1_SOURCE_SHA, v1_prefix=list(RAW_SAMPLE),
                                       v1_full256=sum(w['v1_accepted_negatives'] >= target for w in rows),
                                       added_full256=sum(w['v1_accepted_negatives'] < target <= w['accepted_negatives']
                                                         for w in rows),
                                       stop_counts=dict(Counter(w['stop'] for w in rows)),
                                       prefix_anchors_exact=sum(w['exact'] for w in PREFIX_AUDIT),
                                       early_fast_windows=sum(w['fast_extension'] for w in rows),
                                       density=dict(name=DENSITY, sha256=digest(density), bytes=density.stat().st_size))
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def build(out, role, source_ref, source_seal, isolation_source):
    v1_source = Path(v1.__file__).read_bytes()
    if sha256(v1_source).hexdigest() != V1_SOURCE_SHA:
        raise ValueError('Adaptive pilot must start from the frozen V1 filter and candidate source')
    with TemporaryDirectory(prefix='enveda-broad-adaptive-build-') as tmp:
        ancestor = Path(tmp) / 'v1'
        v1.build(ancestor, role, source_ref, source_seal, isolation_source)
        original = (ancestor / 'run.py').read_text()
        metadata = json.loads((ancestor / 'kernel-metadata.json').read_bytes())
    last = ast.parse(original).body[-1]
    if not isinstance(last, ast.Expr) or not isinstance(last.value, ast.Call) or not (
            isinstance(last.value.func, ast.Name) and last.value.func.id == 'make_pool'):
        raise ValueError('Frozen V1 artifact no longer exposes the measured pool invocation')
    call = 'run_adaptive(' + ', '.join(ast.get_source_segment(original, arg) for arg in last.value.args) + ')'
    ancestor_source = ''.join(original.splitlines(keepends=True)[:last.lineno-1]).rstrip()
    constants = ('PILOT_CAPS', 'RAW_LIMIT', 'PREFIX_ANCHORS', 'DENSITY', 'V1_SOURCE_SHA')
    injected = '\n\n'.join((
        '\n'.join(f'{key} = {globals()[key]!r}' for key in constants),
        functions(Path(__file__), ('window_ordinals', 'complement_sample', 'scan_ordinals', 'prefix_signature',
                                    'adaptive_window', 'run_adaptive')),
        'WINDOW_AUDIT, PREFIX_AUDIT = {}, []\nsample_window_v1 = sample_window\nsample_window = adaptive_window',
        call,
    ))
    runtime = ancestor_source + '\n\n' + injected + '\n'
    slug = f'{SLUG}-{role}'
    compile(runtime, slug, 'exec')
    metadata.update(id=f'{v1.OWNER}/{slug}', title=slug)
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(exist_ok=False, parents=True)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=metadata['id'] + '/1', role=role, source_ref=source_ref, source_seal=source_seal,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw.encode()).hexdigest(),
                mounts=metadata['kernel_sources'], datasets=metadata['dataset_sources'],
                artifacts=[v1.PROOF, *v1.OUTPUTS, DENSITY])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--role', required=True, choices=PILOT_CAPS)
    cli.add_argument('--source-ref', required=True)
    cli.add_argument('--source-seal', required=True)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
