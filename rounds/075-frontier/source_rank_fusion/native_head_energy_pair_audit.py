"""Count external control pairs available from the frozen C34 acquisition metadata."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-head-energy-pair-audit'
VERSION = 2
BLIND = 'jiyujia/enveda-075-native-head-training-roster-blind/1'
SEAL = 'native_head_training_blind_seal.json'
RESULT = 'native_head_energy_pair_audit.json'
FIELDS = ('molecule_id', 'spectrum_id', 'instrument_type', 'precursor_mz', 'adduct',
          'collision_energy_orig_units', 'collision_energy_orig', 'collision_energy_ev')
POLICIES = ('original_with_ev', 'original_allow_missing_ev', 'jointly_unrecorded')


def vector(value):
    from math import isfinite

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return ()
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if value is None:
        return ()
    values = value if isinstance(value, (list, tuple)) else [value]
    if not all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in values):
        return None
    return tuple(float(v) for v in values)


def profile(scans, policy):
    entries = []
    for scan in scans:
        unit = scan['collision_energy_orig_units']
        original = vector(scan['collision_energy_orig'])
        ev = vector(scan['collision_energy_ev'])
        if policy == 'jointly_unrecorded':
            if unit not in (None, '', 'unknown') or original != () or ev != ():
                return None
        elif (unit not in ('eV', 'NCE') or not original or ev is None
              or (policy == 'original_with_ev' and not ev)):
            return None
        entries.append(((str(unit), original, ev), scan['precursor_mz'], scan['spectrum_id']))
    entries.sort()
    return tuple(metadata for metadata, _, _ in entries), tuple(mz for _, mz, _ in entries)


def pair_coverage(groups, policy):
    from collections import defaultdict

    by_profile = defaultdict(list)
    for mid, scans in groups.items():
        key = profile(scans, policy)
        if key is not None:
            energies, precursor = key
            by_profile[energies].append((mid, precursor))
    coverage = {cap: 0 for cap in (5, 10, 20)}
    nearest = []
    for batch in by_profile.values():
        for mid, precursor in batch:
            comparable = [(max(1e6 * abs(a - b) / min(a, b) for a, b in zip(precursor, other, strict=True)), donor)
                          for donor, other in batch if donor != mid]
            if not comparable:
                continue
            ppm, donor = min(comparable)
            for cap in coverage:
                coverage[cap] += ppm <= cap
            if ppm <= 10:
                nearest.append(dict(recipient=mid, donor=donor, max_precursor_ppm=ppm))
    return dict(complete_metadata_cases=sum(map(len, by_profile.values())), profiles=len(by_profile),
                nearest_by_precursor_ppm=coverage, within_10ppm=nearest)


def run(inputs, out, binding):
    from collections import Counter, defaultdict
    from hashlib import file_digest
    from math import isfinite

    import pyarrow.parquet as pq

    slug = BLIND.split('/')[1]
    seal_path, = {p.resolve() for p in inputs.rglob(SEAL) if slug in p.parts}
    raw = seal_path.read_bytes()
    seal = json.loads(raw)
    if (sha256(raw).hexdigest() != binding['seal_sha256'] or seal['status'] != 'sealed' or seal['mode'] != 'blind'
            or seal['labels_exported'] is not False or seal['competition_submission'] is not False):
        raise ValueError('Expected the original label-free acquisition seal')
    path = seal_path.with_name('test.parquet')
    with path.open('rb') as f:
        query_pin = file_digest(f, 'sha256').hexdigest()
    if query_pin != seal['outputs'][path.name]['sha256'] or query_pin != binding['query_sha256']:
        raise ValueError('The frozen original spectrum source changed')
    table = pq.read_table(path, columns=list(FIELDS))
    rows = table.to_pylist()
    ids = sorted({row['molecule_id'] for row in rows})
    scans_pin = sha256(''.join(f'{x["molecule_id"]}/{x["spectrum_id"]}\n' for x in rows).encode()).hexdigest()
    if ((len(ids), len(rows)) != (512, 988) or len({x['spectrum_id'] for x in rows}) != 988
            or scans_pin != seal['scans_sha256'] or scans_pin != binding['scans_sha256']
            or any(row['adduct'] != '[M+H]+' or row['instrument_type'] not in ('timsTOF', 'Orbitrap')
                   or not isfinite(row['precursor_mz']) or row['precursor_mz'] <= 0 for row in rows)):
        raise ValueError('The same protonated Main observations are required')
    groups, fields, examples = defaultdict(list), defaultdict(Counter), defaultdict(set)
    for row in rows:
        unit = str(row['collision_energy_orig_units'])
        original = vector(row['collision_energy_orig'])
        ev = vector(row['collision_energy_ev'])
        original_kind = 'invalid' if original is None else 'observed' if original else 'empty'
        ev_kind = 'invalid' if ev is None else 'observed' if ev else 'empty'
        fields[row['instrument_type']][f'{unit}/original_{original_kind}/ev_{ev_kind}'] += 1
        original_raw = row['collision_energy_orig']
        if isinstance(original_raw, str) and len(examples[(row['instrument_type'], unit)]) < 6:
            examples[(row['instrument_type'], unit)].add(original_raw[:100])
        if row['instrument_type'] == 'Orbitrap':
            groups[row['molecule_id']].append(row)
    if len(groups) != 128:
        raise ValueError('The independently scoped Orbitrap role must have 128 measured identities')
    result = dict(status='audited', source=BLIND, source_seal_sha256=binding['seal_sha256'], cases=512,
                  scans=988, external_orbitrap_cases=len(groups), scan_metadata={k: dict(v) for k, v in fields.items()},
                  original_energy_arrow_type=str(table.schema.field('collision_energy_orig').type),
                  original_energy_examples={'/'.join(k): sorted(v) for k, v in examples.items()},
                  parser='Original serialized numeric scalars and arrays are parsed as JSON and retain the stated unit.',
                  policies={policy: pair_coverage(groups, policy) for policy in POLICIES},
                  peaks_read=False, labels_read=False, competition_submission=False,
                  paired_scope='Same external Orbitrap role, observed energy signature and scan count. '
                               'Precursor-only counts are upper bounds until duplicate peak checks.')
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='audited', cases=512, policies={k: v['nearest_by_precursor_ppm']
                                                               for k, v in result['policies'].items()})), flush=True)


def build(out):
    rec = json.loads((REFS / '075-native-head-c34-logits-2026-11-29.json').read_bytes())
    binding = rec['package']['inputs']['blind']
    if binding['ref'] != BLIND:
        raise ValueError('Use the exact frozen Main capture roster')
    image = run_path(str(HERE.parent / 'virtual_np/build.py'))['IMAGE']
    constants = '\n'.join(f'{k} = {globals()[k]!r}' for k in ('BLIND', 'SEAL', 'RESULT', 'FIELDS', 'POLICIES'))
    source = '\n\n'.join(('from hashlib import sha256\nimport json\nfrom pathlib import Path', constants,
                             *(getsource(f) for f in (vector, profile, pair_coverage, run)),
                             f'run(Path("/kaggle/input"), Path("/kaggle/working"), {binding!r})\n'))
    compile(source, SLUG, 'exec')
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[],
                    kernel_sources=[BLIND], competition_sources=[], docker_image=image)
    meta = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_bytes(meta)
    return dict(ref=metadata['id'] + f'/{VERSION}', mounts=[BLIND], runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(meta).hexdigest(), source_seal_sha256=binding['seal_sha256'], output=RESULT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(cli.parse_args().out)))
