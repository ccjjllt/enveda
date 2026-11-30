"""Materialize separately sealed hard-isomer pairs from the measured fold audit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

import native_hard_isomer_inventory as inventory
import native_reciprocal_pair_prepare as original
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-native-hard-pairs'
OWNERS = ('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating')
MINIMUMS = (0.4, 0.6)
MIN_STRONG_FORMULAS = 50
MIN_STRONG_FIT_PAIRS = 300
SEED = 'native-hard-measured-pairs/2026-11-29/v1/'
SCOPE = ('Authoritative dual-energy archive fold 4 held, with measured protonated timsTOF scans. '
         'Original raw/canonical identity, generic scaffold, and external panel exclusions are preserved. '
         'Candidate comparison conditions on the two observed structures. Selection consumes no held scores.')


def scaffold_components(chemistry):
    parent = {key: key for key in chemistry}
    first = {}

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for key, (aliases, cores, _) in chemistry.items():
        labels = {('id', value) for value in aliases} | {('core', value) for value in cores}
        for token in labels:
            a, b = sorted((root(key), root(first.setdefault(token, key))))
            parent[b] = a
    return {key: root(key) for key in chemistry}


def select_measurements(rows, picked, minimum):
    result = []
    for row in rows:
        if not minimum <= row['model_similarity'] < 1.0:
            continue
        left, right = row['left'], row['right']
        options = []
        for energy in row['energies']:
            a, b = picked.get((left, energy)), picked.get((right, energy))
            if a is None or b is None:
                continue
            _, lo, lm = a
            _, ro, rm = b
            delta = abs(lm - rm)
            if lo != ro and delta <= min(lm, rm) * PPM * 1e-6:
                options.append((abs(energy - 40), 2e6 * delta / (lm + rm), energy, lo, ro, lm, rm))
        if options:
            _, ppm, energy, lo, ro, lm, rm = min(options)
            measurement = (-row['model_similarity'], ppm, (left, lo, lm), (right, ro, rm), row['formula'], energy)
            result.append(dict(row, energies=sorted(option[2] for option in options), measurement=measurement))
    return result


def measured_summary(rows):
    return dict(pairs=len(rows), formulas=len({r['formula'] for r in rows}),
                same_scaffold_pairs=sum(r['same_component'] for r in rows),
                archived_similarity_ge_06=sum(r['similarity'] >= .6 for r in rows),
                model_similarity_ge_06=sum(r['model_similarity'] >= .6 for r in rows),
                energies=dict(Counter(r['measurement'][-1] for r in rows)),
                by_fold=dict(Counter(r['fold'] for r in rows)))


def prepare_hard(inputs, out, pins, audit_pin, role, minimum):
    from rdkit import DataStructs

    start = monotonic()
    audit_path = checked(mounted(inputs, audit_pin['ref'], RESULT), audit_pin['sha256'])
    audit = json.loads(audit_path.read_bytes())
    if (audit['status'] != 'audited' or audit['pins'] != pins['supply']
            or audit['settings']['predeclared_held_fold'] != HELD_FOLD or audit['models_trained'] != 0
            or audit['competition_submission'] is not False):
        raise ValueError('Expected the exact score-free audit of original fold 4')
    observed = read_inventory(inputs, pins)
    if json.loads(json.dumps(observed['exclusion'])) != audit['exclusions'] or observed['audit'] != audit['audit']:
        raise ValueError('Main, external, old-fit or absolute-row exclusions differ from the verified census')
    structures = observed['candidates']
    chemistry = observed['chemistry']
    folds = {key: ('validation' if candidate['fold'] == HELD_FOLD else 'train')
             for key, candidate in structures.items()}
    prospective = {}
    for cutoff in MINIMUMS:
        hold, fit, summary = audited_split(observed, cutoff)
        if json.loads(json.dumps(summary)) != audit['by_threshold'][str(cutoff)]:
            raise ValueError(f'The prospective {cutoff} roles no longer match the authoritative census')
        prospective[cutoff] = dict(train=fit, validation=hold)
    used = {row[side] for cohort in prospective.values() for rows in cohort.values()
            for row in rows for side in ('left', 'right')}
    choices = {(key, energy): [(-observed['metadata'][offset]['num_peaks'], offset, mz) for offset, mz in scans]
               for key in sorted(used) for energy, scans in chemistry[key][2].items()}
    counts = Counter()
    picked, raw = measured_peaks(observed['train'], choices, {key: {'split': folds[key]} for key in used}, counts)
    components = scaffold_components(chemistry)
    measured, summaries = {}, {}
    for cutoff, roles in prospective.items():
        chosen_hold = select_measurements(roles['validation'], picked, cutoff)
        chosen_fit = pick_unique(select_measurements(roles['train'], picked, cutoff), chemistry)
        measured[cutoff] = dict(train=chosen_fit, validation=chosen_hold)
        for rows in measured[cutoff].values():
            for row in rows:
                row['same_component'] = components[row['left']] == components[row['right']]
        summaries[str(cutoff)] = {split: measured_summary(rows) for split, rows in measured[cutoff].items()}

    cohorts = measured[minimum]
    selected = {split: [r['measurement'] for r in rows] for split, rows in cohorts.items()}
    endpoints = {split: {r[0] for _, _, a, b, _, _ in rows for r in (a, b)} for split, rows in selected.items()}
    closure = {}
    for split, keys in endpoints.items():
        if not keys or len(keys) != 2 * len(selected[split]) or any(folds[key] != split for key in keys):
            raise ValueError(f'Broken independently matched spectra or original fold assignment for {split}')
        aliases = {alias for key in keys for alias in chemistry[key][0]}
        cores = {core for key in keys for core in chemistry[key][1]}
        formulas = {r[4] for r in selected[split]}
        offsets = {r[1] for _, _, a, b, _, _ in selected[split] for r in (a, b)}
        closure[split] = (keys, aliases, cores, {components[key] for key in keys}, formulas, offsets)
        if keys & observed['main_denied'] or (split == 'validation' and keys & observed['old_denied']):
            raise ValueError(f'An external panel or prior fitting identity entered {split}')
    if any(train & valid for train, valid in zip(closure['train'], closure['validation'], strict=True)):
        raise ValueError('The measured roles overlap in structure, aliases, generic cores, formula or raw rows')

    by_key = {key: dict(split_group=components[key], neutral_formula=structures[key]['formula'],
                        neutral_exact_mass_da=structures[key]['mass'],
                        morgan_r2_1024=DataStructs.BitVectToBinaryText(observed['fingerprints'][key]))
              for key in endpoints[role]}
    write_role(out, selected[role], by_key, raw, role)
    files = (STRUCTURES, SCANS, PAIRS)
    hashes = {split: sha256(json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
              for split, rows in selected.items()}
    held_formulas = closure['validation'][4]
    result = dict(
        status='sealed', role=role, scope=SCOPE, threshold=minimum, roles=ROLES, seed=SEED,
        channel=[SOURCE, INSTRUMENT, ADDUCT], ppm=PPM, held_fold=HELD_FOLD,
        source_audit=audit_pin, source_archive=pins['supply'], train_sha256=TRAIN_SHA,
        protected_head=pins['head'], external_exclusion=observed['exclusion'],
        cohort_selection='Highest chemistry similarity first with 40 eV preference among exact common measured conditions',
        reciprocal_pairs=len(selected[role]), cohorts=summaries[str(minimum)], by_threshold=summaries,
        prior_fit_formula_overlap=len(held_formulas & observed['old_formulas']),
        held_formula_sha256=sha256('\n'.join(sorted(held_formulas)).encode()).hexdigest(),
        pair_selection_sha256=hashes, absolute_peak_deduplication=counts,
        competition_submission=False, models_trained=0,
        outputs={name: dict(bytes=(out / name).stat().st_size, sha256=digest(out / name)) for name in files},
        seconds=round(monotonic() - start, 3),
    )
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(role=role, threshold=minimum, cohorts=result['cohorts'],
                         by_threshold=summaries, deduplication=counts)), flush=True)


def build(out, role, isolation_source, owner='jiyujia', minimum=None):
    if role not in original.ROLES or owner not in OWNERS or minimum not in (None, *MINIMUMS):
        raise ValueError('Invalid measured role, threshold or authorized Kaggle owner')
    receipt = json.loads((inventory.REFERENCES / '075-native-hard-isomer-inventory-2026-11-29.json').read_bytes())
    if receipt['status'] != 'VERIFIED' or receipt['result']['status'] != 'audited':
        raise ValueError('Wait for the authoritative hard-isomer census')
    strong = receipt['result']['by_threshold']['0.6']
    if minimum is None:
        sufficient = (strong['prospective_held']['formulas'] >= MIN_STRONG_FORMULAS
                      and strong['prospectively_compatible_fit']['disjoint_pairs'] >= MIN_STRONG_FIT_PAIRS)
        minimum = .6 if sufficient else .4
    audit_pin = dict(ref=receipt['ref'], sha256=receipt['result_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    pins, mounts = inventory.inventory_inputs(isolation_source)
    if receipt['result']['pins'] != pins['supply']:
        raise ValueError('Census and stage are using different frozen dual-energy supply')
    mounts.append(audit_pin['ref'])
    constants = {key: getattr(original, key) for key in ('PEAKS', 'ROLES', 'SEAL', 'STRUCTURES', 'SCANS', 'PAIRS')}
    constants.update(SEED=SEED, SCOPE=SCOPE, MINIMUMS=MINIMUMS)
    runtime = '\n\n'.join((
        inventory.inventory_runtime(common),
        '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
        functions(HERE / 'native_reciprocal_pair_prepare.py', ('measured_peaks', 'write_role')),
        functions(Path(__file__), ('scaffold_components', 'select_measurements', 'measured_summary', 'prepare_hard')),
        f'prepare_hard(inputs, Path("/kaggle/working"), {pins!r}, {audit_pin!r}, {role!r}, {minimum!r})\n',
    ))
    slug = f'{SLUG}-m{round(100 * minimum):03d}-{role}'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                    competition_sources=[original.COMPETITION], dataset_sources=[common['WHEEL'] + '/1'],
                    docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', role=role, threshold=minimum, audit=audit_pin,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest(),
                mounts=mounts, outputs=[constants[n] for n in ('STRUCTURES', 'SCANS', 'PAIRS', 'SEAL')])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--role', choices=original.ROLES, required=True)
    cli.add_argument('--owner', choices=OWNERS, default='jiyujia')
    cli.add_argument('--minimum', choices=MINIMUMS, type=float)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
