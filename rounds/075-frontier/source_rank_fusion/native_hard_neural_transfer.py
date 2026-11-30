"""Score the frozen neural fits on independently isolated measured hard isomer pairs."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import native_hard_isomer_inventory as inventory
import native_reciprocal_pair_fit as paired


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-hard-neural-transfer'
ARMS = ('parent', 'cold_per_scan', 'cold_reciprocal', 'warm_per_scan', 'warm_reciprocal')
VIEWS = ('real', 'zero', 'residual')
SCOPE = ('Transfer only the five frozen neural models onto the exact measured 40 eV high-similarity pairs. '
         'Assignment is conditional on the two measured candidate structures. Compare real, zero-spectrum, '
         'and real-minus-zero margins without training or choosing a model on these labels.')


def verify_exclusion(inputs, pins):
    import pyarrow.parquet as pq

    spec = pins['held']
    path = mounted(inputs, spec['ref'], DATA_SEAL)
    seal = load_json(path, spec['sha256'])
    audit_spec = pins['audit']
    census = load_json(mounted(inputs, audit_spec['ref'], AUDIT_FILE), audit_spec['sha256'])
    if (seal['status'] != 'sealed' or seal['role'] != 'validation' or seal['threshold'] != .6
            or seal['source_audit'] != audit_spec or seal['source_archive'] != pins['inventory']['supply']
            or seal['train_sha256'] != TRAIN_SHA or seal['held_fold'] != HELD_FOLD or seal['models_trained'] != 0
            or seal['competition_submission'] is not False
            or (seal['reciprocal_pairs'], seal['cohorts']['validation']['formulas'],
                seal['cohorts']['validation']['same_scaffold_pairs']) != (51, 50, 45)
            or census['status'] != 'audited' or census['exclusions'] != seal['external_exclusion']):
        raise ValueError('The exact measured hard holdout or independently verified source census changed')
    observed = read_inventory(inputs, pins['inventory'])
    prospective, _, census_summary = audited_split(observed, .6)
    if (json.loads(json.dumps(observed['exclusion'])) != census['exclusions']
            or observed['audit'] != census['audit']
            or json.loads(json.dumps(census_summary)) != census['by_threshold']['0.6']):
        raise ValueError('The exact raw alias and generic scaffold exclusion graph changed')

    structures = pq.read_table(check_file(path.with_name(STRUCTURES), seal['outputs'][STRUCTURES]),
                               columns=['molecule_id', 'neutral_formula', 'split']).to_pylist()
    pairs = pq.read_table(check_file(path.with_name(PAIRS), seal['outputs'][PAIRS]),
                          columns=['pair_id', 'structure_a', 'structure_b', 'neutral_formula',
                                   'collision_energy_ev']).to_pylist()
    held_keys = {row['molecule_id'] for row in structures}
    formulas = {row['neutral_formula'] for row in structures}
    measured_keys = set()
    allowed = {(r['left'], r['right'], r['formula']) for r in prospective}
    for row in pairs:
        a, b = (structures[row[k]] for k in ('structure_a', 'structure_b'))
        key = (a['molecule_id'], b['molecule_id'], row['neutral_formula'])
        if key not in allowed or row['collision_energy_ev'] != 40:
            raise ValueError('A measured held endpoint differs from the clean prospective pair census')
        measured_keys.update(key[:2])
    connected = held_keys & observed['old_denied']
    if (len(pairs) != 51 or len(held_keys) != len(structures) or len(held_keys) != 102
            or measured_keys != held_keys or len(formulas) != 50
            or any(row['split'] != 'validation' for row in structures)
            or sha256('\n'.join(sorted(formulas)).encode()).hexdigest() != seal['held_formula_sha256']
            or connected or held_keys & observed['main_denied']):
        raise ValueError('The measured hard holdout enters a prior fitting identity or scaffold closure')

    # The replay recomputes the transitive union of raw/canonical identity and
    # scaffold closures. Disjointness from that union excludes each fit source.
    by_role, combined = {}, set()
    for name, role in pins['inventory']['fits'].items():
        role_path = mounted(inputs, role['ref'], role['manifest'])
        role_seal = load_json(role_path, role['pin'])
        record = role_seal['outputs'][role['structures']]
        if record['sha256'] != role['structures_sha256']:
            raise ValueError('The structure roster bound to an original fit changed')
        frame = pq.read_table(check_file(role_path.with_name(role['structures']), record),
                              columns=['neutral_formula'])
        known = set(frame['neutral_formula'].to_pylist())
        combined.update(known)
        by_role[name] = dict(ref=role['ref'], seal_sha256=role['pin'], identities=len(frame),
                             measured_formula_overlap=len(formulas & known))
    overlap = len(formulas & combined)
    if combined != observed['old_formulas'] or overlap != seal['prior_fit_formula_overlap']:
        raise ValueError('The original fitted candidate sets or measured formula overlap changed')
    isolation = dict(held_identities=len(held_keys), held_formula_count=len(formulas),
                     old_fit_identity_or_scaffold_closure_overlap=len(connected),
                     old_fit_identity_alias_keys=observed['exclusion']['old_fit_keys'],
                     old_fit_generic_scaffold_hashes=observed['exclusion']['old_fit_cores'],
                     union_formula_overlap=overlap, roles=by_role)
    return isolation, {p['pair_id'] for p in pairs}, combined


def run(inputs, out, pins):
    start = monotonic()
    isolation, exact_pairs, prior_formulas = verify_exclusion(inputs, pins)
    fit_path = mounted(inputs, pins['fit']['ref'], FIT_SEAL)
    fit = load_json(fit_path, pins['fit']['sha256'])
    if (fit['train'] != pins['original_train'] or fit['parent'] != pins['parent']
            or fit['train_pairs'] != 665 or set(fit['outputs']) != {arm + '.pt' for arm in ARMS if arm != 'parent'}):
        raise ValueError('Existing neural weights differ from the audited pre-transfer fit')

    score(inputs, out, pins)
    path = out / RESULT
    result = json.loads(path.read_bytes())
    rows = json.loads(check_file(out / ROWS, result['rows']).read_bytes())
    if (len(rows) != 51 or {row['pair_id'] for row in rows} != exact_pairs
            or set(result['metrics']) != set(ARMS) or result['within_pair_shared_scaffold'] != 45):
        raise ValueError('The original scorer did not evaluate all five arms on the exact measured pairs')
    groups = {'same_scaffold': [r for r in rows if r['shared_scaffold']],
              'unseen_formula_in_both_training_roles': [r for r in rows if r['formula'] not in prior_formulas]}
    cohorts = {label: {arm: {v: compare(group, f'{arm}_{v}', None) for v in VIEWS} for arm in ARMS}
               for label, group in groups.items()}
    measured_minus_zero = {arm: compare(rows, f'{arm}_real', f'{arm}_zero') for arm in ARMS}
    result.update(scope=SCOPE, models_trained=0, scored_arms=list(ARMS), isolation=isolation,
                  audit=pins['audit'], original_easy_score=pins['original_easy_score'],
                  cohorts=cohorts, measured_minus_zero=measured_minus_zero, seconds=round(monotonic() - start, 3))
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build(out, isolation_source):
    references = inventory.REFERENCES
    old = json.loads((references / '075-native-reciprocal-assignment-2026-11-29.json').read_bytes())
    hard = json.loads((references / '075-native-hard-pairs-m060-2026-11-29.json').read_bytes())['data']['validation']
    parent = paired.frozen_parent()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    chemistry, mounts = inventory.inventory_inputs(isolation_source)
    expected = dict(ref=old['data']['train']['ref'], sha256=old['data']['train']['sha256'])
    fit = dict(ref=old['ref'], sha256=old['fit_sha256'])
    if (old['status'] != 'VERIFIED' or old['result']['fits'] != fit or old['fit']['train'] != expected
            or old['fit']['parent'] != parent or old['result']['held_pairs'] != 59
            or set(old['result']['metrics']) != set(ARMS)
            or (chemistry['fits']['hplus']['ref'], chemistry['fits']['hplus']['pin'])
                != (paired.warm_start.PARENT_TRAIN, parent['train_sha256'])
            or (chemistry['fits']['reciprocal']['ref'], chemistry['fits']['reciprocal']['pin'])
                != (expected['ref'], expected['sha256'])
            or hard['ref'] != f'jiyujia/{paired.HARD_DATA_PREFIX}-validation/1'):
        raise ValueError('Require the original five neural arms and the exact hard holdout')
    pins = dict(held={name: hard[name] for name in ('ref', 'sha256')}, fit=fit, parent=parent,
                original_train=expected, inventory=chemistry, audit=hard['seal']['source_audit'],
                original_easy_score=dict(ref=old['score_package']['ref'], sha256=old['result_sha256']))
    constants = {name: globals()[name] for name in ('ARMS', 'VIEWS', 'SCOPE')}
    constants.update(AUDIT_FILE=inventory.RESULT)
    constants.update({key: getattr(paired, key) for key in
                      ('DATA_SEAL', 'STRUCTURES', 'SCANS', 'PAIRS', 'FIT_SEAL', 'RESULT', 'ROWS', 'POLICY')})
    constants.update({key: getattr(paired.base, key) for key in
                      ('PEAKS', 'BINS', 'BIN_WIDTH', 'WIDTH', 'FINGERPRINT', 'BATCH', 'SEED')})
    constants.update({key: getattr(paired.warm_start, key) for key in ('PARENT_SEAL', 'PARENT_TRAIN', 'PARENT_WEIGHT')})
    helpers = (paired.base.check_file, paired.base.binned, paired.base.network, paired.base.artifact,
               paired.warm_start.parent_state, paired.load_json, paired.read_pairs, paired.tensors,
               paired.paired_margins, paired.initialize, paired.pair_metrics, paired.compare, paired.score,
               verify_exclusion, run)
    runtime = '\n\n'.join((inventory.inventory_runtime(common), 'from math import fsum\nfrom random import Random',
                           '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                           *(getsource(fn) for fn in helpers), f'run(inputs, Path("/kaggle/working"), {pins!r})\n'))
    compile(runtime, SLUG, 'exec')
    mounts.extend([pins['audit']['ref'], hard['ref'], fit['ref']])
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=mounts,
                competition_sources=[inventory.roster.COMPETITION],
                dataset_sources=[common['WHEEL'] + '/1', parent['ref']], docker_image=paired.base.IMAGE)
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, datasets=meta['dataset_sources'],
                competition=meta['competition_sources'], held=pins['held'], fit=fit,
                outputs=[paired.RESULT, paired.ROWS], runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--isolation-source', type=Path,
                     default=Path('/private/tmp/enveda-native-head-training-roster-1129fresh/labels/run.py'))
    print(json.dumps(build(**vars(cli.parse_args()))))
