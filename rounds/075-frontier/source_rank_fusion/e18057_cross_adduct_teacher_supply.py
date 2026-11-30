"""Package the metadata census for paired native-adduct and protonated teacher views."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from native_head_training_roster import COMPETITION, TRAIN_SHA, checked, digest, mounted
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-cross-adduct-teacher-supply'
SEAL = 'cross_adduct_teacher_supply_seal.json'
MANIFEST = 'cross_adduct_teacher_pairs.jsonl'
H = '[M+H]+'
CHANNELS = (('enveda-180', 'timsTOF'), ('riken', 'Orbitrap'))
SHIFTS = {
    H: 1.007276466621,
    '[M-H]-': -1.007276466621,
    '[M+K]+': 38.9631579064,
    '[M+Na]+': 22.98922070209,
    '[M+NH4]+': 18.03382555335,
    '[M-H2O+H]+': -17.003288217409,
    '[M-2H2O+H]+': -35.013852901439,
    '[M-H2O-H]-': -19.017841150651,
}
ALIASES = {'[M-H4O2+H]+': '[M-2H2O+H]+'}
MODES = {'positive': '+', 'pos': '+', '+': '+', 'negative': '-', 'neg': '-', '-': '-'}
PROFILES = {
    'e18057': ('jiyujia/enveda-075-e180-nonprotonated-select/2', 'labels.parquet',
               'd6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552', 57),
    'e180121': ('jiyujia/enveda-075-e180121-catalog-pool-score/1', 'e180121_score_only_labels.json',
                '10f64f7caaefc607e13644cb566c803adf31f6fa7e48db36a6cde78c382686e6', 121),
}
SEED = 'cross-adduct-teacher-supply/2026-11-30/v1/'
CAP = {'train': 1024, 'validation': 256, 'test': 256}
MAX_CONTROL_DA = 10.
META = ('ingest_lib', 'instrument_type', 'adduct', 'ionization_mode', 'inchikey14', 'normalized_smiles',
        'collision_energy_orig', 'collision_energy_orig_units', 'collision_energy_ev', 'precursor_mz', 'num_peaks')
POLICY = (
    'Use the pinned original competition training file only. Match the same original connectivity and literal '
    'within its own library and instrument label. Require recorded single eV and independent neutral mass '
    'agreement within 10 precursor ppm. Count exact eV pairs separately from pairs within 5 eV and metadata '
    'pairs without usable eV. Allocate roles by connected components of normalized identity, raw/canonical '
    'connectivity and all nonempty generic scaffold forms. Quarantine the components that intersect E18057 or '
    'E180121. Retain only global zero-based train offsets and hashes for capped exact-eV pairs. Try reciprocal '
    'teacher swaps in the same source, instrument, native adduct, role and eV, across components and within '
    '10 Da neutral mass. No spectra or model scores are exported.'
)


def explicit_energy(raw, units, values):
    if units != 'eV' or type(values) is not list or len(values) != 1:
        return None
    try:
        original, normalized = abs(float(raw)), float(values[0])
    except (TypeError, ValueError):
        return None
    if isfinite(original) and isfinite(normalized) and 0 < original and abs(original - normalized) <= 1e-6:
        return original
    return None


def collect(train):
    from collections import Counter, defaultdict

    records = defaultdict(lambda: defaultdict(list))
    raw_counts = defaultdict(Counter)
    for protonated in (False, True):
        offset = 0
        for batch in train.iter_batches(batch_size=32768, columns=list(META)):
            for position, row in enumerate(batch.to_pylist(), offset):
                channel = row['ingest_lib'], row['instrument_type']
                ion = ALIASES.get(row['adduct'], row['adduct'])
                if channel not in CHANNELS or ion not in SHIFTS or (ion == H) != protonated:
                    continue
                tally = raw_counts[channel]
                tally[ion, 'rows'] += 1
                raw, smiles, precursor, peaks = (row[name] for name in ('inchikey14', 'normalized_smiles',
                                                                        'precursor_mz', 'num_peaks'))
                if (not raw or len(raw) != 14 or not smiles or not precursor or not isfinite(precursor)
                        or precursor <= 0 or not peaks or peaks < 4
                        or MODES.get(str(row['ionization_mode']).casefold()) != ion[-1]):
                    tally[ion, 'invalid_metadata'] += 1
                    continue
                key = (*channel, raw, smiles)
                if protonated and key not in records:
                    continue
                energy = explicit_energy(row['collision_energy_orig'], row['collision_energy_orig_units'],
                                         row['collision_energy_ev'])
                records[key][ion].append((position, precursor, energy, peaks))
                tally[ion, 'potential_rows_with_explicit_ev'] += energy is not None
            offset += batch.num_rows
        if offset != train.metadata.num_rows:
            raise ValueError('The original training row offsets no longer reproduce')
    return records, { '/'.join(channel): {f'{ion}/{measure}': count for (ion, measure), count in sorted(tally.items())}
                      for channel, tally in sorted(raw_counts.items())}


def chemistry():
    from collections import Counter
    from functools import lru_cache
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    tautomerize = rdMolStandardize.TautomerEnumerator().Canonicalize

    @lru_cache(maxsize=50000)
    def describe(literal):
        mol = Chem.MolFromSmiles(literal)
        if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
                or any(atom.GetIsotope() for atom in mol.GetAtoms())):
            return None
        Chem.RemoveStereochemistry(mol)
        normalized = tautomerize(mol)
        key, raw = (Chem.MolToInchiKey(value)[:14] for value in (normalized, mol))
        if len(key) != 14 or len(raw) != 14:
            return None
        heavy = tuple(sorted(Counter(atom.GetSymbol() for atom in normalized.GetAtoms()
                                     if atom.GetAtomicNum() > 1).items()))
        cores = frozenset(generic_cores(normalized) | generic_cores(mol))
        return (key, heavy), raw, cores, rdMolDescriptors.CalcMolFormula(mol), rdMolDescriptors.CalcExactMolWt(mol)

    return describe


def excluded_profiles(inputs, describe):
    import pyarrow.parquet as pq

    keys, cores = set(), set()
    for name, (ref, filename, pin, expected) in PROFILES.items():
        path = checked(mounted(inputs, ref, filename), pin)
        if name == 'e18057':
            labels = pq.read_table(path, columns=['truth_smiles', 'truth_key', 'generic_murcko']).to_pylist()
            keys.update(row['truth_key'] for row in labels if row['truth_key'])
            cores.update(row['generic_murcko'] for row in labels if row['generic_murcko'])
            literals = [row['truth_smiles'] for row in labels]
        else:
            labels = list(json.loads(path.read_bytes()).values())
            keys.update(row['raw_connectivity'] for row in labels if row['raw_connectivity'])
            cores.update(row['generic_scaffold'] for row in labels if row['generic_scaffold'])
            literals = [row['smiles'] for row in labels]
        if len(literals) != expected:
            raise ValueError(f'Unexpected held-out roster size in {name}')
        for literal in set(literals):
            value = describe(literal)
            if value is None:
                raise ValueError('An exclusion label no longer resolves')
            identity, raw, families, _, _ = value
            keys.update((identity[0], raw))
            cores.update(families)
    return keys, cores


def typed_pairs(inventory, describe):
    from collections import Counter, defaultdict

    by_identity, counts = {}, Counter()
    for (source, instrument, raw, literal), values in inventory.items():
        if H not in values:
            continue
        counts['same_literal_native_and_protonated'] += 1
        value = describe(literal)
        if value is None:
            counts['invalid_or_out_of_scope_structure'] += 1
            continue
        identity, canonical_alias, cores, formula, mass = value
        member = by_identity.setdefault(identity, dict(aliases=set(), cores=set(), observations=defaultdict(dict)))
        member['aliases'].update((identity[0], raw, canonical_alias))
        member['cores'].update(cores)

        def by_energy(ion):
            eligible = {}
            for offset, precursor, energy, peaks in values[ion]:
                ppm = abs(precursor - mass - SHIFTS[ion]) / precursor * 1e6
                if ppm <= 10.:
                    rank = ppm, -peaks, offset
                    if energy not in eligible or rank < eligible[energy]:
                        eligible[energy] = rank
            return eligible

        protonated = by_energy(H)
        for ion in sorted(values.keys() - {H}):
            native = by_energy(ion)
            if not native or not protonated:
                continue
            channel = source, instrument, ion
            window = member['observations'][channel]
            window['same_literal_mass_checked'] = True
            known = [energy for energy in native if energy is not None]
            possible = [energy for energy in protonated if energy is not None]
            if not known or not possible:
                continue
            window['known_ev_on_both'] = True
            shared = set(known) & set(possible)
            gap = min(abs(left - right) for left in known for right in possible)
            window['within_5ev'] = gap <= 5 or window.get('within_5ev', False)
            if shared:
                entries = window.setdefault('pairs', {})
                for energy in shared:
                    quality = native[energy][0] + protonated[energy][0], native[energy][2], protonated[energy][2]
                    previous = entries.get(energy)
                    if previous is None or quality < previous[0]:
                        entries[energy] = (quality, formula, mass)
    return by_identity, counts


def components(members):
    from collections import defaultdict

    parents = list(range(len(members)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    indices, grouped = {}, defaultdict(list)
    for i, identity in enumerate(members):
        member = members[identity]
        features = [('key', alias) for alias in member['aliases']] + [('core', core) for core in member['cores']]
        for symbol in features:
            previous = indices.setdefault(symbol, i)
            a, b = root(i), root(previous)
            if a != b:
                parents[max(a, b)] = min(a, b)
    for i, identity in enumerate(members):
        grouped[root(i)].append(identity)
    return grouped.values()


def identity_hash(identity):
    return sha256((SEED + json.dumps(identity, separators=(',', ':'))).encode()).hexdigest()


def select(members, grouped, denied_keys, denied_cores):
    from collections import Counter, defaultdict

    coverage, staged, excluded = defaultdict(Counter), defaultdict(list), Counter()
    for group in grouped:
        if any(members[key]['aliases'] & denied_keys or members[key]['cores'] & denied_cores for key in group):
            excluded['components'] += 1
            excluded['identities'] += len(group)
            continue
        identifiers = {identity: identity_hash(identity) for identity in group}
        component = sha256((SEED + '/'.join(sorted(identifiers.values()))).encode()).hexdigest()
        fold = int(component[:8], 16) % 5
        role = ('train', 'train', 'train', 'validation', 'test')[fold]
        for identity in group:
            for channel, observed in members[identity]['observations'].items():
                key = '/'.join((*channel, role))
                tally = coverage[key]
                for field in ('same_literal_mass_checked', 'known_ev_on_both', 'within_5ev'):
                    tally[field] += observed.get(field, False)
                pairs = observed.get('pairs', {})
                tally['exact_ev_identities'] += bool(pairs)
                tally['exact_ev_conditions'] += len(pairs)
                tally['exact_ev_at_least_two'] += len(pairs) >= 2
                if not pairs:
                    continue
                energy = min(pairs, key=lambda value: (abs(value - 40.), value))
                (_, native_row, teacher_row), formula, mass = pairs[energy]
                staged[key].append(dict(identity=identifiers[identity], component=component, role=role, fold=fold,
                                        source=channel[0], instrument=channel[1], native_adduct=channel[2],
                                        collision_ev=energy, neutral_mass=mass, formula=formula,
                                        native_train_row_0based=native_row, teacher_train_row_0based=teacher_row))
    return coverage, staged, excluded


def capped_manifest(staged, coverage):
    from collections import defaultdict

    packed = []
    for name, rows in sorted(staged.items()):
        limit = CAP[name.rsplit('/', 1)[-1]]
        roster = sorted(rows, key=lambda row: row['identity'])[:limit]
        by_energy = defaultdict(list)
        for row in roster:
            row['swapped_teacher_train_row_0based'] = None
            by_energy[row['collision_ev']].append(row)
        matched = same_formula = 0
        for group in by_energy.values():
            order = sorted(group, key=lambda row: (row['neutral_mass'], row['identity']))
            for i, left in enumerate(order):
                if left['swapped_teacher_train_row_0based'] is not None:
                    continue
                for right in order[i + 1:]:
                    if right['neutral_mass'] - left['neutral_mass'] > MAX_CONTROL_DA:
                        break
                    if right['component'] == left['component'] or right['swapped_teacher_train_row_0based'] is not None:
                        continue
                    left['swapped_teacher_train_row_0based'] = right['teacher_train_row_0based']
                    right['swapped_teacher_train_row_0based'] = left['teacher_train_row_0based']
                    matched += 2
                    same_formula += 2 * (left['formula'] == right['formula'])
                    break
        coverage[name].update(exported=len(roster), reciprocal_controls=matched, same_formula_controls=same_formula)
        packed.extend(roster)
    return packed


def census(inputs, out):
    from time import monotonic
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    start = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the competition RDKit release')
    RDLogger.DisableLog('rdApp.*')
    train_path = checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA)
    train = pq.ParquetFile(train_path)
    inventory, raw_counts = collect(train)
    describe = chemistry()
    members, pairing_counts = typed_pairs(inventory, describe)
    denied_keys, denied_cores = excluded_profiles(inputs, describe)
    coverage, staged, excluded = select(members, components(members), denied_keys, denied_cores)
    selected = capped_manifest(staged, coverage)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / MANIFEST
    with manifest.open('w') as file:
        for row in selected:
            file.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    result = dict(status='sealed', competition_submission=False, model_requests=0, metadata_only=True,
                  independent_labels_exported=False, official_train_sha256=TRAIN_SHA, train_rows=train.metadata.num_rows,
                  rdkit=rdBase.rdkitVersion, isolation_profiles=PROFILES, channels=CHANNELS, policy=POLICY,
                  raw_metadata_counts=raw_counts, pairing_counts=dict(pairing_counts), excluded=dict(excluded),
                  coverage={key: dict(stats) for key, stats in sorted(coverage.items())},
                  pairs=len(selected), manifest_file=MANIFEST, manifest_sha256=digest(manifest),
                  elapsed_s=round(monotonic() - start, 3))
    (out / SEAL).write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(dict(pairs=len(selected), excluded=dict(excluded), elapsed_s=result['elapsed_s'])), flush=True)


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    keys = ('COMPETITION', 'TRAIN_SHA', 'SEAL', 'MANIFEST', 'H', 'CHANNELS', 'SHIFTS', 'ALIASES', 'MODES',
            'PROFILES', 'SEED', 'CAP', 'MAX_CONTROL_DA', 'META', 'POLICY')
    runtime = '\n\n'.join((
        'import json, subprocess, sys\nfrom hashlib import file_digest, sha256\nfrom math import isfinite\n'
        'from pathlib import Path\ninputs = Path("/kaggle/input")', common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={globals()[name]!r}' for name in keys),
        functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
        *map(getsource, (digest, mounted, checked, explicit_energy, collect, chemistry, excluded_profiles, typed_pairs,
                         components, identity_hash, select, capped_manifest, census)),
        'census(inputs, Path("/kaggle/working"))\n',
    ))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=[item[0] for item in PROFILES.values()],
                competition_sources=[COMPETITION])
    raw_meta = json.dumps(meta, indent=2, ensure_ascii=False) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw_meta)
    return dict(ref=f'{OWNER}/{SLUG}/1', status='PACKAGED', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw_meta.encode()).hexdigest(), outputs=[SEAL, MANIFEST], timeout_seconds=2400)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False))
