"""Audit hard same-formula measured pairs on the original frozen candidate supply."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

import native_head_training_roster as roster
import native_reciprocal_pair_prepare as pairs
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-hard-isomer-inventory'
RESULT = 'native_hard_isomer_inventory.json'
SUPPLY_MANIFEST = 'dual_energy_pair_supply.json'
SUPPLY_ROWS = 'dual_energy_training_pairs.jsonl'
ENERGIES = (20, 40, 60)
THRESHOLDS = (0.4, 0.6, 0.7, 0.8)
HELD_FOLD = 4
FIELDS = ('inchikey14', 'normalized_smiles', 'ingest_lib', 'instrument_type', 'adduct', 'ionization_mode',
          'precursor_mz', 'collision_energy_orig_units', 'collision_energy_orig', 'collision_energy_ev', 'num_peaks')


def build_denied(inputs, pins):
    import pyarrow.parquet as pq

    describe = chemistry_description()
    keys, cores, evidence = exclusions(inputs, pins['profiles'], identity_function())
    main = protected_roster(inputs, pins['head'])
    for row in main:
        item = describe(row['truth_smiles'])
        expected = row['official_identity'][0], tuple(tuple(x) for x in row['official_identity'][1])
        if item is None or item[0] != expected:
            raise ValueError('Sealed Main identity changed')
        keys.update((item[0][0], item[1]))
        cores.update(sha256(s.encode()).hexdigest() for s in item[2])
    core_count = len(cores)
    manifest = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    info = json.loads(manifest.read_bytes())
    if info['status'] != 'measured' or info['training_sha256'] != TRAIN_SHA:
        raise ValueError('Different official structure inventory')
    structs_path = checked(manifest.with_name(FILES[0]), info['files'][FILES[0]])
    structures = pq.read_table(structs_path, columns=['molecule_id', 'official_identity', 'split_group',
                                                       'raw_connectivities', 'generic_scaffolds'])
    inventory = {row['molecule_id']: row for row in structures.to_pylist()}
    old_keys, old_cores, old_formulas, fit_evidence = set(), set(), set(), {}
    for key, ref in pins['fits'].items():
        fit_path = checked(mounted(inputs, ref['ref'], ref['manifest']), ref['pin'])
        fit = json.loads(fit_path.read_bytes())
        if (fit['status'] != 'sealed' or fit['role'] != 'train' or fit['inventory_ref'] != INVENTORY
                or fit['inventory_seal_sha256'] != INVENTORY_SEAL or fit['train_sha256'] != TRAIN_SHA
                or fit['outputs'][ref['structures']]['sha256'] != ref['structures_sha256']):
            raise ValueError(f'Old fitting data does not bind official structure inputs: {key}')
        labels = pq.read_table(checked(fit_path.with_name(ref['structures']), ref['structures_sha256']),
                               columns=['molecule_id', 'neutral_formula', 'split_group']).to_pylist()
        for label in labels:
            row = inventory[label['molecule_id']]
            if row['split_group'] != label['split_group']:
                raise ValueError(f'Old fitting role changed scaffold component: {key}')
            old_keys.update((row['official_identity'], *row['raw_connectivities']))
            old_cores.update(row['generic_scaffolds'])
            old_formulas.add(label['neutral_formula'])
        fit_evidence[key] = dict(ref=ref['ref'], identities=len(labels))
    old_core_hashes = set()
    from rdkit import Chem

    for value in old_cores:
        mol = Chem.MolFromSmiles(value)
        if mol is None:
            raise ValueError('Invalid original training scaffold')
        old_core_hashes.update(sha256(s.encode()).hexdigest() for s in {value} | generic_cores(mol))
    evidence.update(main=dict(ref=pins['head']['ref'], cases=len(main), keys=len(keys), cores=core_count),
                    old_fits=fit_evidence, old_fit_keys=len(old_keys), old_fit_cores=len(old_core_hashes),
                    old_fit_formulas=len(old_formulas))
    return describe, keys, cores, old_keys, old_core_hashes, old_formulas, evidence


def audit_structure(candidate, offsets, pool, describe, count):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    key = candidate['key']
    text = candidate['smiles']
    canonical = describe(text)
    if canonical is None or canonical[0][0] != key:
        raise ValueError('Supply canonical identity differs with the sealed RDKit version')
    mol = Chem.MolFromSmiles(text)
    mass = rdMolDescriptors.CalcExactMolWt(mol)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    if not isclose(mass, candidate['mass'], abs_tol=1e-6, rel_tol=0) or formula != candidate['formula']:
        raise ValueError('Supply formula or exact neutral mass drifted')
    aliases = {key, canonical[1]}
    cores = {sha256(s.encode()).hexdigest() for s in canonical[2]}
    verified = defaultdict(list)
    for energy in ENERGIES:
        for offset in sorted(offsets.get(f'{ADDUCT}/{energy}eV', ())):
            row = pool[offset]
            item = describe(row['normalized_smiles'])
            value = row['precursor_mz']
            if (item is None or item[0] != canonical[0] or (row['ingest_lib'], row['instrument_type'], row['adduct'])
                    != (SOURCE, INSTRUMENT, ADDUCT)
                    or str(row['ionization_mode']).casefold() not in ('positive', 'pos', '+')
                    or observed_ev(row) != energy or (row['num_peaks'] or 0) < 5
                    or value is None or not isfinite(value) or value <= PROTON
                    or abs(value - PROTON - mass) > mass * PPM * 1e-6):
                count['invalid_raw_active_rows'] += 1
                continue
            aliases.update((row['inchikey14'], item[1]))
            cores.update(sha256(s.encode()).hexdigest() for s in item[2])
            verified[energy].append((offset, value))
    return aliases, cores, verified


def reachable(chemistry, initial_keys, initial_cores):
    # Traverse alternate scaffold and raw identity aliases within this exact candidate universe.
    graph = defaultdict(list)
    tokens = {key: {('identity', a) for a in value[0]} | {('core', a) for a in value[1]}
              for key, value in chemistry.items()}
    for key, labels in tokens.items():
        for label in labels:
            graph[label].append(key)
    todo = [('identity', a) for a in initial_keys] + [('core', a) for a in initial_cores]
    seen, denied = set(todo), set()
    while todo:
        for key in graph[todo.pop()]:
            if key in denied:
                continue
            denied.add(key)
            for label in tokens[key] - seen:
                seen.add(label)
                todo.append(label)
    return denied


def pick_unique(rows, chemistry):
    selected, used = [], set()
    for row in sorted(rows, key=lambda r: (-r['similarity'], -len(r['energies']), r['left'], r['right'])):
        aliases = chemistry[row['left']][0] | chemistry[row['right']][0]
        if aliases & used:
            continue
        selected.append(row)
        used.update(aliases)
    return selected


def counts(rows, chemistry):
    ids = {r[side] for r in rows for side in ('left', 'right')}
    return dict(edges=len(rows), identities=len(ids), formulas=len({r['formula'] for r in rows}),
                disjoint_pairs=len(pick_unique(rows, chemistry)), exact_positive_energies=dict(Counter(len(r['energies']) for r in rows)),
                same_core_edges=sum(r['shared_core'] for r in rows),
                by_fold=dict(Counter(r['fold'] for r in rows)))


def read_inventory(inputs, pins):
    import pyarrow.parquet as pq
    from rdkit import Chem, DataStructs, RDLogger, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog('rdApp.*')
    src = pins['supply']
    seal_path = checked(mounted(inputs, src['ref'], SUPPLY_MANIFEST), src['sha256'])
    seal = json.loads(seal_path.read_bytes())
    if seal['rdkit'] != rdBase.rdkitVersion or seal['pair_export_count'] != 13450:
        raise ValueError('The original dual-polarity supply differs from the pinned release')
    path = checked(seal_path.with_name(SUPPLY_ROWS), seal['pair_export_sha256'])
    universe = [json.loads(line) for line in path.read_bytes().splitlines()]
    if (len(universe) != 13450 or sum(r['morgan_tanimoto'] >= .6 for r in universe) != 2067
            or sum(len(r['matched_dual_energies']) >= 2 for r in universe) != 9739):
        raise ValueError('The original verified hard-pair census changed')
    suitable = [row for row in universe if THRESHOLDS[0] <= row['morgan_tanimoto'] < 1.0]
    candidates, candidates_offsets = {}, defaultdict(lambda: defaultdict(set))
    for row in suitable:
        for side in ('left', 'right'):
            cand = row[side]
            key = cand['key']
            previous = candidates.setdefault(key, cand)
            if any(previous[k] != cand[k] for k in ('smiles', 'mass', 'formula', 'fold')):
                raise ValueError('One official identity has inconsistent source rows in the frozen supply')
            for condition, offset in cand['train_row_0based'].items():
                if condition.startswith(f'{ADDUCT}/'):
                    candidates_offsets[key][condition].add(offset)
    offsets = {offset for groups in candidates_offsets.values() for group in groups.values() for offset in group}
    train = pq.ParquetFile(checked(mounted(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA))
    if train.metadata.num_rows != seal['metadata_counts']['rows_read']:
        raise ValueError('The original native spectrum archive changed')
    metadata = read_spectra(train, offsets, list(FIELDS))
    if metadata.keys() != offsets:
        raise ValueError('Failed to reconcile all frozen positive raw row offsets')
    describe, main_keys, main_cores, old_keys, old_cores, old_formulas, exclusion = build_denied(inputs, pins)
    audit = Counter(source_pairs=len(suitable), candidate_chemistries=len(candidates), raw_rows_read=len(offsets))
    chemistry = {key: audit_structure(cand, candidates_offsets[key], metadata, describe, audit) for key, cand in candidates.items()}
    fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fingerprints = {key: fp_generator.GetFingerprint(Chem.MolFromSmiles(cand['smiles'])) for key, cand in candidates.items()}
    main_denied = reachable(chemistry, main_keys, main_cores)
    old_denied = reachable(chemistry, old_keys, old_cores)
    audit.update(main_connected_candidates=len(main_denied), old_fit_connected_candidates=len(old_denied))
    usable = []
    for row in suitable:
        left, right = row['left']['key'], row['right']['key']
        left_alias, left_core, lscan = chemistry[left]
        right_alias, right_core, rscan = chemistry[right]
        formula = row['left']['formula']
        if (left_alias & right_alias or formula != row['right']['formula'] or row['fold'] != row['left']['fold']
                or row['fold'] != row['right']['fold']):
            audit['malformed_or_alias_pairs'] += 1
            continue
        common = [energy for energy in sorted(lscan.keys() & rscan.keys())
                  if any(lo != ro and abs(lm - rm) <= min(lm, rm) * PPM * 1e-6
                         for lo, lm in lscan[energy] for ro, rm in rscan[energy])]
        if not common:
            audit['no_exact_positive_common_energy'] += 1
            continue
        similarity_1024 = DataStructs.TanimotoSimilarity(fingerprints[left], fingerprints[right])
        usable.append(dict(left=left, right=right, formula=formula, energies=common, fold=row['fold'],
                           shared_core=bool(left_core & right_core), similarity=row['morgan_tanimoto'],
                           model_similarity=similarity_1024))
    return dict(train=train, seal=seal, metadata=metadata, candidates=candidates, chemistry=chemistry,
                fingerprints=fingerprints, main_denied=main_denied, old_denied=old_denied, old_formulas=old_formulas,
                exclusion=exclusion, audit=audit, usable=usable)


def audited_split(inventory, minimum):
    chemistry = inventory['chemistry']
    hard = [row for row in inventory['usable'] if row['similarity'] >= minimum]
    unexposed = [row for row in hard if {row['left'], row['right']}.isdisjoint(inventory['main_denied'])]
    unexposed_old = [row for row in unexposed if {row['left'], row['right']}.isdisjoint(inventory['old_denied'])]
    hold = pick_unique([row for row in unexposed_old if row['fold'] == HELD_FOLD], chemistry)
    hold_ids = {row[side] for row in hold for side in ('left', 'right')}
    hold_keys = {a for key in hold_ids for a in chemistry[key][0]}
    hold_cores = {a for key in hold_ids for a in chemistry[key][1]}
    held_formula = {row['formula'] for row in hold}
    hold_component = reachable(chemistry, hold_keys, hold_cores)
    compatible_fit = [row for row in unexposed if row['fold'] != HELD_FOLD and row['formula'] not in held_formula
                      and {row['left'], row['right']}.isdisjoint(hold_component)]
    summary = dict(raw_verified=counts(hard, chemistry), external_clean=counts(unexposed, chemistry),
        old_fit_and_external_clean=counts(unexposed_old, chemistry), prospective_held=counts(hold, chemistry),
        strict_old_formula_held=counts([row for row in hold if row['formula'] not in inventory['old_formulas']], chemistry),
        prospective_held_also_above_model_fp_threshold=counts([row for row in hold if minimum <= row['model_similarity'] < 1.0], chemistry),
        prospectively_compatible_fit=counts(compatible_fit, chemistry),
        held_pair_manifest_sha256=sha256(json.dumps(hold, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
    return hold, compatible_fit, summary


def run(inputs, out, pins):
    start = monotonic()
    inventory = read_inventory(inputs, pins)
    prospective = {str(minimum): audited_split(inventory, minimum)[2] for minimum in THRESHOLDS}
    result = dict(status='audited', pins=pins['supply'], scope='Aggregate native measured support only. No peak arrays read or model run.',
                  settings=dict(similarity='archived RDKit Morgan radius 2, fpSize=2048', thresholds=THRESHOLDS,
                                positive_channel=[SOURCE, INSTRUMENT, ADDUCT], exact_observed_energy=ENERGIES,
                                ppm=PPM, predeclared_held_fold=HELD_FOLD), original_selection=inventory['seal']['sampling_note'],
                  exclusions=inventory['exclusion'], audit=inventory['audit'], by_threshold=prospective,
                  competition_submission=False, models_trained=0, seconds=round(monotonic() - start, 3))
    out.mkdir(parents=True, exist_ok=True)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=result['status'], audit=result['audit'], by_threshold=prospective), allow_nan=False), flush=True)


def inventory_inputs(isolation_source):
    release = json.loads((REFERENCES / '075-native-head-training-roster-2026-11-29.json').read_bytes())
    source = isolation_source.read_bytes()
    if release['status'] != 'VERIFIED' or sha256(source).hexdigest() != release['packages']['labels']['runtime_sha']:
        raise ValueError('Use the exact Main and external chemistry exclusion package')
    call = ast.parse(source).body[-1]
    if not isinstance(call, ast.Expr) or not isinstance(call.value, ast.Call) or call.value.func.id != 'run':
        raise ValueError('No fixed external exclusion source found')
    profiles = ast.literal_eval(call.value.args[2])
    head_record = release['verified']['labels']
    for name, spec in profiles.items():
        saved = head_record['seal']['isolation'][name]
        if list(spec[:4]) != [saved[k] for k in ('ref', 'file', 'sha256', 'cases')]:
            raise ValueError(f'External label role changed for {name}')
    head = dict(ref=head_record['ref'], seal_sha256=head_record['seal_sha256'], roster_sha256=head_record['seal']['roster_sha256'])
    supply = json.loads((REFERENCES / '075-dual-energy-pair-supply-2026-11-25.json').read_bytes())
    fit = json.loads((REFERENCES / '075-native-candidate-objective-2026-11-29.json').read_bytes())['input_seals']['train']
    recent = json.loads((REFERENCES / '075-native-reciprocal-assignment-2026-11-29.json').read_bytes())['data']['train']
    if supply['status'] != 'COMPLETE' or recent['seal']['reciprocal_pairs'] != 665 or fit['seal']['role'] != 'train':
        raise ValueError('No authoritative source and old fitting roles')
    early_filename = 'candidate_objective_native_structures.parquet'
    fits = dict(hplus=dict(ref=fit['ref'], manifest='candidate_objective_native_pairs_seal.json', pin=fit['seal_sha256'],
                           structures=early_filename, structures_sha256=fit['seal']['outputs'][early_filename]['sha256']),
                reciprocal=dict(ref=recent['ref'], manifest=pairs.SEAL, pin=recent['sha256'], structures=pairs.STRUCTURES,
                                structures_sha256=recent['seal']['outputs'][pairs.STRUCTURES]['sha256']))
    pins = dict(supply=dict(ref=supply['kernel'], sha256=supply['summary_sha256']), profiles=profiles, head=head, fits=fits)
    mounts = [pins['supply']['ref'], roster.INVENTORY, head['ref'], roster.RIKEN[0],
              *(spec[0] for spec in profiles.values() if spec[0]), *(entry['ref'] for entry in fits.values())]
    return pins, mounts


def inventory_runtime(common):
    constants = {k: globals()[k] for k in ('SUPPLY_MANIFEST', 'SUPPLY_ROWS', 'ENERGIES', 'THRESHOLDS', 'HELD_FOLD',
                                           'FIELDS', 'RESULT')}
    constants.update({k: getattr(roster, k) for k in ('COMPETITION', 'INVENTORY', 'INVENTORY_SEAL', 'TRAIN_SHA', 'FILES', 'RIKEN')})
    constants.update({k: getattr(pairs, k) for k in ('SOURCE', 'INSTRUMENT', 'ADDUCT', 'PROTON', 'PPM')})
    return '\n\n'.join((
        'import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import BytesIO\n'
        'from math import isclose,isfinite\nfrom pathlib import Path\nfrom time import monotonic\ninputs=Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
        functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked', 'read_spectra', 'exclusions')),
        functions(HERE / 'candidate_objective_native_pairs.py', ('protected_roster',)),
        functions(HERE / 'native_head_training_references.py', ('chemistry_description',)),
        functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'native_head_energy_pair_audit.py', ('vector',)),
        functions(HERE / 'native_reciprocal_pair_prepare.py', ('observed_ev',)),
        functions(Path(__file__), ('build_denied', 'audit_structure', 'reachable', 'pick_unique', 'counts',
                                   'read_inventory', 'audited_split')),
    ))


def build(out, isolation_source):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    pins, mounts = inventory_inputs(isolation_source)
    runtime = '\n\n'.join((inventory_runtime(common), functions(Path(__file__), ('run',)),
                          f'run(inputs,Path("/kaggle/working"),{pins!r})\n'))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[roster.COMPETITION],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, outputs=[RESULT], runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
