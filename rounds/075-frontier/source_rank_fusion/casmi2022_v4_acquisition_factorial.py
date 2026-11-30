"""Build the two missing arms of the sealed CASMI 2022 acquisition factorial."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import casmi2022_holdout_exposure as exposure
import casmi2022_v4_blind_adapter as missing
import casmi2022_v4_native_ce as native
from production_npx import replace_once
from production_v80_c34_depth import serialize
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
PREDICT_SLUGS = {'ev': 'enveda-075-casmi2022-v4-ev-only',
                 'instrument': 'enveda-075-casmi2022-v4-instrument-only'}
SCORE_SLUG = 'enveda-075-casmi2022-v4-acquisition-factorial'
OWNERS = ('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating')
RESULT = 'casmi2022_v4_acquisition_factorial.json'
PAIRED = 'casmi2022_v4_acquisition_factorial.csv'
CE_COLUMNS = ('collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units')


def frozen_controls():
    null = json.loads((REFS / '075-casmi2022-v4-missing-ce-2026-11-29.json').read_bytes())
    both = json.loads((REFS / '075-casmi2022-v4-native-ce-2026-11-29.json').read_bytes())
    audit = json.loads((REFS / '075-casmi2022-native-ce-audit-2026-11-29.json').read_bytes())
    if (null['status'] != both['status'] or both['status'] != audit['status'] or audit['status'] != 'VERIFIED'
            or both['audit_pin'] != audit['result_sha256']
            or both['result']['pins']['control'] != null['result_sha256']
            or both['result']['measured']['eligible_ids_sha256'] != null['result']['eligible_ids_sha256']
            or both['result']['cases'] != null['result']['cases'] or null['result']['cases'] != 42
            or both['prediction']['roster_sha256'] != missing.ROSTER_PIN
            or both['prediction']['measured_ce'] != 172 or both['prediction']['unknown_instrument'] != 5):
        raise ValueError('This factorial requires the matched, independently scored missing and joint controls')
    return null, both, audit


def factor_source():
    source = getsource(native.apply_native_metadata)
    for old, new in (
        ('apply_native_metadata(inputs, panel, work, audit_pin):',
         'apply_native_metadata(inputs, panel, work, audit_pin, factor):\n'
         "    if factor not in ('ev', 'instrument'):\n        raise ValueError('Unknown measured field')"),
        ('        if orbitrap:\n', "        if factor == 'instrument' and orbitrap:\n"),
        ('        if ev is not None:\n', "        if factor == 'ev' and ev is not None:\n"),
        ('        elif nce is not None:\n', "        elif factor == 'ev' and nce is not None:\n"),
        ("    allowed = {'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units', 'instrument_type'}",
         "    if (recorded_ev, recorded_nce, orbitrap) != (172, 0, 172) or any(\n"
         "            (r['ev'] is not None) != r['instrument'] for r in changes.values()):\n"
         "        raise ValueError('The verified source factors must be available on the exact same 172 scans')\n"
         "    applied_ev = recorded_ev if factor == 'ev' else 0\n"
         "    applied_instrument = orbitrap if factor == 'instrument' else 0\n"
         "    allowed = set(CE_COLUMNS) if factor == 'ev' else {'instrument_type'}"),
        ('                  recorded_ev=recorded_ev, recorded_nce=recorded_nce, nce_only=nce_only,\n'
         '                  instrument_verified=orbitrap, changes=changes)',
         '                  factor=factor, source_ev=recorded_ev, source_instrument=orbitrap,\n'
         '                  recorded_ev=applied_ev, recorded_nce=0, nce_only=0,\n'
         '                  instrument_verified=applied_instrument, changes=changes)'),
    ):
        source = replace_once(source, old, new)
    return source


def build_predict(base, out, factor, owner):
    _, both, audit = frozen_controls()
    with TemporaryDirectory() as temp:
        known = Path(temp) / 'both'
        package = native.build_predict(base, known, audit['result_sha256'])
        expected = both['prediction_package']
        if any(package[key] != expected[key] for key in ('notebook_sha256', 'metadata_sha256', 'mounts')):
            raise ValueError('The native acquisition builder no longer regenerates the exact scored joint control')
        book = json.loads((known / 'experiment.ipynb').read_bytes())
        meta = json.loads((known / 'kernel-metadata.json').read_bytes())

    slug = PREDICT_SLUGS[factor]
    setup = ''.join(book['cells'][1]['source'])
    setup = replace_once(setup, getsource(native.apply_native_metadata),
                         f'{CE_COLUMNS=}\n' + factor_source())
    call = f"_measured_join = apply_native_metadata(INPUT, _four_root, ROOT, {audit['result_sha256']!r})"
    setup = replace_once(setup, call, call[:-1] + f', {factor!r})')
    book['cells'][1]['source'] = setup.splitlines(keepends=True)
    last = ''.join(book['cells'][-1]['source'])
    last = replace_once(last, 'native_metadata_sha256=check_file(JOIN),',
                        "native_metadata_sha256=check_file(JOIN), acquisition_factor=_measured_join['factor'],")
    last = replace_once(last,
                        'Exact source mzML collision energy and instrument where verified. Unverified values remain missing.',
                        {'ev': 'Only audited numeric mzML collision energy in eV. Instrument stays missing.',
                         'instrument': 'Only audited mzML instrument category. Collision energy stays missing.'}[factor])
    book['cells'][-1]['source'] = last.splitlines(keepends=True)

    inventory = json.loads((REFS / '075-v80-official-input-custody-2026-11-28.json').read_bytes())['catalog_observation']
    versions = inventory['dataset_versions']
    if (inventory['status'] != 'NO_CATALOG_UPDATE_AFTER_BASELINE_RUN'
            or set(meta['dataset_sources']) != versions.keys()
            or meta['kernel_sources'][0] != inventory['training_kernel']['ref']
            or meta['machine_shape'] != 'NvidiaTeslaT4' or not meta['enable_gpu'] or meta['enable_internet']
            or not meta['is_private'] or meta['model_sources']):
        raise ValueError('Expected the original offline GPU dependencies with a complete catalog version receipt')
    meta['dataset_sources'] = [f"{ref}/{versions[ref]['version']}" for ref in meta['dataset_sources']]
    model_version = inventory['training_kernel']['current_version']
    meta['kernel_sources'][0] += f'/{model_version}'
    meta.update(id=f'{owner}/{slug}', title=slug)
    for i, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{slug}:{i}', 'exec')
    packed = serialize(book)
    if len(packed) >= 1_000_000:
        raise ValueError('The exact replay exceeds Kaggle notebook size')
    raw_metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(packed)
    (out / 'kernel-metadata.json').write_bytes(raw_metadata)
    return dict(ref=meta['id'] + '/1', factor=factor, audit_pin=audit['result_sha256'],
                source_rows_sha256=audit['table_sha256'], roster_sha256=missing.ROSTER_PIN, cases=missing.CASES,
                device='T4x2', private=True, internet=False, competition_submission=False,
                notebook_sha256=sha256(packed).hexdigest(), metadata_sha256=sha256(raw_metadata).hexdigest(),
                bytes=len(packed), mounts=meta['kernel_sources'], datasets=meta['dataset_sources'])


def scaffold_groups(labels, ids):
    from rdkit import Chem, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Scaffold uncertainty must use the exposure audit RDKit version')
    truths = {row['molecule_id']: row['truth_smiles'] for row in labels}
    pending = rdMolStandardize.TautomerEnumerator()
    groups = []
    for mid in ids:
        mol = Chem.MolFromSmiles(truths[mid])
        if mol is None:
            raise ValueError(f'Invalid held structure for uncertainty grouping: {mid}')
        Chem.RemoveStereochemistry(mol)
        cores = generic_cores(mol) | generic_cores(pending.Canonicalize(mol))
        if not cores:
            raise ValueError(f'Held structure lacks an audited generic scaffold: {mid}')
        connected, remainder = [mid], []
        for prior, tokens in groups:
            if tokens & cores:
                connected.extend(prior)
                cores.update(tokens)
            else:
                remainder.append((prior, tokens))
        groups = remainder + [(connected, cores)]
    return [sorted(group) for group, _ in groups]


def summarize(rows, arms, conditions, groups):
    from math import fsum
    from random import Random

    if not rows:
        return dict(cases=0, scaffold_clusters=0, metrics={}, contrasts={})
    ids = {row['molecule_id'] for row in rows}
    groups = [set(group) & ids for group in groups if ids.intersection(group)]
    group_by_id = {mid: i for i, group in enumerate(groups) for mid in group}
    rng = Random(20261130)
    draws = [
        [rng.randrange(len(groups)) for _ in groups]
        for _ in range(4096)
    ]
    sample_counts = [sum(len(groups[i]) for i in draw) for draw in draws]

    def reciprocal(rank):
        return 1 / rank if rank else 0.0

    def paired_interval(values):
        by_group = [[] for _ in groups]
        for row, value in zip(rows, values, strict=True):
            by_group[group_by_id[row['molecule_id']]].append(value)
        totals = [fsum(group) for group in by_group]
        replicates = sorted(fsum(totals[i] for i in draw) / n for draw, n in zip(draws, sample_counts, strict=True))
        return [replicates[102], replicates[3993]]

    def mrrs(arm, level):
        values = [row[f'{level}_{arm}'] for row in rows]
        return dict(mrr25=fsum(map(reciprocal, values)) / len(values), top1=values.count(1),
                    top5=sum(0 < rank <= 5 for rank in values), top25=sum(rank > 0 for rank in values))

    contrasts = (
        ('ev_when_instrument_missing', 'missing', 'ev'),
        ('ev_when_instrument_measured', 'instrument', 'both'),
        ('instrument_when_ev_missing', 'missing', 'instrument'),
        ('instrument_when_ev_measured', 'ev', 'both'),
        ('both_vs_missing', 'missing', 'both'),
    )
    results = {}
    for arm in arms:
        effect = {}
        for name, control, treatment in contrasts:
            if not {control, treatment} <= set(conditions):
                continue
            pairs = [(row[f'{control}_{arm}'], row[f'{treatment}_{arm}']) for row in rows]
            delta = [reciprocal(new) - reciprocal(old) for old, new in pairs]
            effect[name] = dict(delta_mrr25=fsum(delta) / len(delta),
                                scaffold_bootstrap_95=paired_interval(delta),
                                changed_ranks=sum(old != new for old, new in pairs),
                                gained_top1=sum(old != 1 and new == 1 for old, new in pairs),
                                lost_top1=sum(old == 1 and new != 1 for old, new in pairs),
                                gained_top25=sum(not old and bool(new) for old, new in pairs),
                                lost_top25=sum(bool(old) and not new for old, new in pairs))
        if {'ev', 'instrument'} <= set(conditions):
            delta = [fsum(reciprocal(row[f'{level}_{arm}']) * sign
                          for level, sign in (('both', 1), ('ev', -1), ('instrument', -1), ('missing', 1)))
                     for row in rows]
            effect['interaction'] = dict(delta_mrr25=fsum(delta) / len(delta),
                                         scaffold_bootstrap_95=paired_interval(delta))
        results[arm] = effect
    return dict(cases=len(rows), scaffold_clusters=len(groups), contrasts=results,
                metrics={arm: {level: mrrs(arm, level) for level in conditions} for arm in arms})


def score_factorial(inputs, out, pins):
    import csv
    from io import StringIO
    from tempfile import TemporaryDirectory

    global QUERY_PIN, MEASURED_JOIN

    neither = file_for(inputs, pins['missing']['ref'], SCORE_FILE)
    null_score = json.loads(checked(neither, pins['missing']['sha256']))
    native_result = file_for(inputs, pins['both_score']['ref'], COMPARISON)
    native_score = json.loads(checked(native_result, pins['both_score']['sha256']))
    native_join = file_for(inputs, pins['both_prediction']['ref'], JOIN)
    control = json.loads(checked(native_join, pins['both_prediction']['join_sha256']))
    original_query = QUERY_PIN
    eligible = pins['eligible_roster_sha256']
    if (null_score['status'] != 'scored' or native_score['status'] != 'scored'
            or null_score['prediction_seal_sha256'] != pins['missing']['prediction_sha256']
            or native_score['measured']['prediction_seal_sha256'] != pins['both_prediction']['sha256']
            or native_score['missing_control_sha256'] != pins['missing']['sha256']
            or null_score['eligible_ids_sha256'] != eligible
            or native_score['measured']['eligible_ids_sha256'] != eligible
            or control['original_query_sha256'] != original_query or control['source_sha256'] != pins['audit']
            or control['source_rows_sha256'] != pins['audit_rows'] or control['roster_sha256'] != ROSTER_PIN):
        raise ValueError('The frozen neither and joint score receipts do not reconcile')

    null_ranks = list(csv.DictReader(StringIO(checked(neither.with_name(RANKS_FILE), null_score['ranks_sha256']).decode())))
    paired = list(csv.DictReader(StringIO(checked(native_result.with_name(NATIVE_PAIRED), native_score['paired_sha256']).decode())))
    ids = [row['molecule_id'] for row in null_ranks]
    if len(ids) != null_score['cases'] or len(set(ids)) != len(ids) or len(ids) != 42:
        raise ValueError('Expected the exact held out 42-case cohort')
    if ids != [row['molecule_id'] for row in paired]:
        raise ValueError('The original neither and joint held rank tables differ in scope or order')
    controls = ('missing', 'both')
    new_ranks, new_scores = {}, {}
    for level, pin in pins['new'].items():
        path = file_for(inputs, pin['ref'], BLIND_SEAL)
        seal = json.loads(checked(path, pin['sha256']))
        joined = json.loads(checked(path.with_name(JOIN), seal['hashes'][JOIN]))
        if (joined['status'] != 'sealed' or joined['factor'] != level or seal['acquisition_factor'] != level
                or joined['source_ref'] != AUDIT_REF or joined['source_sha256'] != pins['audit']
                or joined['source_rows_sha256'] != pins['audit_rows']
                or joined['original_query_sha256'] != original_query or joined['query_sha256'] != seal['query_sha256']
                or joined['query_sha256'] in (original_query, control['query_sha256'])
                or joined['roster_sha256'] != ROSTER_PIN or joined['cases'] != CASES
                or joined['labels_read'] is not False or joined['competition_submission'] is not False
                or joined['source_ev'] != 172 or joined['source_instrument'] != 172
                or joined['recorded_ev'] != (172 if level == 'ev' else 0)
                or joined['recorded_nce'] != 0 or joined['nce_only'] != 0
                or joined['instrument_verified'] != (172 if level == 'instrument' else 0)
                or joined['changes'] != control['changes']):
            raise ValueError(f'The replay does not use the exact audited {level} field alone')
        QUERY_PIN, MEASURED_JOIN = joined['query_sha256'], joined
        with TemporaryDirectory() as tmp:
            target = Path(tmp)
            grade_holdout(inputs, target, pin['ref'], pin['sha256'], pins['exposure_ref'], pins['exposure'])
            score = json.loads((target / SCORE_FILE).read_bytes())
            ranks = list(csv.DictReader(StringIO(checked(target / RANKS_FILE, score['ranks_sha256']).decode())))
        if (score['status'] != 'scored' or score['eligible_ids_sha256'] != eligible
                or [row['molecule_id'] for row in ranks] != ids
                or score['cases'] != len(ids)):
            raise ValueError(f'{level} independent scoring did not preserve the held case set')
        new_ranks[level], new_scores[level] = ranks, score
    arms = [arm for arm in null_score['metrics']
            if arm in native_score['measured']['metrics'] and all(arm in s['metrics'] for s in new_scores.values())]
    if 'v4' not in arms:
        raise ValueError('The factorial needs a completed matching v4 baseline in every arm')
    conditions = (*controls, *new_ranks.keys())
    labels = list(csv.DictReader(StringIO(checked(file_for(inputs, LABEL_REF, LABEL_FILE), LABEL_PIN).decode())))
    groups = scaffold_groups(labels, ids)
    rows = []
    for i, mid in enumerate(ids):
        change = control['changes'][mid]
        row = dict(molecule_id=mid, measured_ev=change['ev'], instrument=change['instrument'])
        for arm in arms:
            row[f'missing_{arm}'], row[f'both_{arm}'] = int(null_ranks[i][arm]), int(paired[i][f'measured_{arm}'])
            if row[f'missing_{arm}'] != int(paired[i][f'missing_{arm}']):
                raise ValueError(f'Independent neither control rank differs at {mid}/{arm}')
            for level, ranks in new_ranks.items():
                row[f'{level}_{arm}'] = int(ranks[i][arm])
        rows.append(row)

    measured = [row for row in rows if row['measured_ev'] is not None and row['instrument']]
    if len(measured) != 40:
        raise ValueError('The fixed held roster no longer has 40 jointly measured scans')
    unchanged = [row for row in rows if row['measured_ev'] is None and not row['instrument']]
    table = out / PAIRED
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', experiment='verified acquisition fields', conditions=conditions, arms=arms,
                  cases=len(rows), pins=pins, competition_submission=False, new_scores=new_scores,
                  paired_sha256=sha256(table.read_bytes()).hexdigest(), bootstrap_seed=20261130, bootstrap_draws=4096,
                  scaffold_grouping='Connected overlap of exposure-audit generic Murcko cores before and after tautomer normalization',
                  profiles=dict(all=summarize(rows, arms, conditions, groups),
                                jointly_measured=summarize(measured, arms, conditions, groups),
                                unchanged_input=summarize(unchanged, arms, conditions, groups)))
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build_score(out, new, owner):
    null, both, audit = frozen_controls()
    if not new or not set(new) <= PREDICT_SLUGS.keys():
        raise ValueError('Supply at least one complete measured-field prediction ref and seal')
    for level, pin in new.items():
        owners = '|'.join(OWNERS)
        if (not re.fullmatch(rf'({owners})/{PREDICT_SLUGS[level]}/[1-9][0-9]*', pin['ref'])
                or not re.fullmatch('[a-f0-9]{64}', pin['sha256'])):
            raise ValueError(f'Invalid immutable {level} prediction seal')
    pins = dict(
        missing=dict(ref=null['grade_ref'], sha256=null['result_sha256'], prediction_sha256=null['prediction_seal_sha256']),
        both_score=dict(ref=both['score_package']['ref'], sha256=both['result_sha256']),
        both_prediction=dict(ref=both['ref'], sha256=both['prediction_seal_sha256'], join_sha256=both['join_sha256']),
        audit=audit['result_sha256'], audit_rows=audit['table_sha256'], exposure_ref=null['exposure_ref'],
        exposure=null['exposure_sha256'], eligible_roster_sha256=null['result']['eligible_ids_sha256'], new=new,
    )
    grader = getsource(missing.grade_holdout)
    grader = replace_once(grader, "or seal['measured_ce'] or seal['unknown_instrument'] != CASES",
                          "or seal['native_metadata_sha256'] != seal['hashes'][JOIN] "
                          "or seal['measured_ce'] != MEASURED_JOIN['recorded_ev'] "
                          "or seal['unknown_instrument'] != CASES - MEASURED_JOIN['instrument_verified']")
    grader = replace_once(grader, "ce='missing'", "ce=MEASURED_JOIN['factor']")
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('BLIND_SEAL', 'BLIND_PIN', 'BLIND_REF', 'CASES', 'QUERY_PIN', 'ROSTER_PIN', 'PREDICTIONS', 'LABEL_REF',
             'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN', 'EXPOSURE_FILE', 'SCORE_FILE', 'RANKS_FILE')
    constants = {name: getattr(missing, name) for name in names}
    constants.update(AUDIT_REF=native.AUDIT_REF, JOIN=native.JOIN, COMPARISON=native.COMPARISON,
                     NATIVE_PAIRED=native.PAIRED, PAIRED=PAIRED, RESULT=RESULT, MEASURED_JOIN=None)
    runtime = '\n\n'.join((
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'import json, subprocess, sys\nfrom pathlib import Path\ninputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        getsource(native.file_for), getsource(native.checked), getsource(exposure.generic_cores), grader,
        getsource(scaffold_groups), getsource(summarize), getsource(score_factorial),
        f'score_factorial(inputs, Path("/kaggle/working"), {pins!r})',
    ))
    slug = SCORE_SLUG if len(new) == 2 else f'{SCORE_SLUG}-{next(iter(new))}'
    compile(runtime, slug, 'exec')
    refs = [pins['missing']['ref'], pins['both_score']['ref'], pins['both_prediction']['ref'],
            pins['exposure_ref'], missing.LABEL_REF, *(p['ref'] for p in new.values())]
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[common['WHEEL'] + '/1'],
                competition_sources=[], kernel_sources=refs, docker_image=common['IMAGE'])
    raw_metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw_metadata)
    return dict(ref=meta['id'] + '/1', mounts=refs, outputs=[RESULT, PAIRED],
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw_metadata).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='role', required=True)
    predict = commands.add_parser('predict')
    predict.add_argument('--base', type=Path, required=True)
    predict.add_argument('--factor', choices=tuple(PREDICT_SLUGS), required=True)
    score = commands.add_parser('score')
    for level in PREDICT_SLUGS:
        score.add_argument('--' + level, nargs=2, metavar=('REF', 'SEAL_SHA256'))
    for command in (predict, score):
        command.add_argument('--owner', choices=OWNERS, default='jiyujia')
        command.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.role == 'predict':
        packaged = build_predict(args.base, args.out, args.factor, args.owner)
    else:
        new = {level: dict(zip(('ref', 'sha256'), value, strict=True))
               for level in PREDICT_SLUGS if (value := getattr(args, level))}
        packaged = build_score(args.out, new, args.owner)
    print(json.dumps(packaged))
