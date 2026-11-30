"""Replay the public CONGENER terminal cell on frozen, anonymous CASMI 2022 scans."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
from production import definition
from production_npx import replace_once


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-casmi2022-congener'
REF = f'jiyujia/{SLUG}/1'
HEAD_REF = f'jiyujia/{parent.SLUG}/1'
EXPOSURE_REF = 'jiyujia/enveda-075-casmi2022-holdout-exposure/3'
EXPOSURE_PIN = '04949b3b7e2aaf36e890c3c3c2edff11f5091f17a62072dd2a82102bba27ed68'
ELIGIBLE_PIN = 'e4e1eced0999ad7b884a7e40ec89773ce4d8824fc65f2c1e0ae4a4b2b2b1544a'
AUTHOR = 'kozykappa/casmi26-0511-congener/10'
AUTHOR_SHA = '8394047ae58dec55a59b1a4780183966d7f7d330ed6e8232fa149524a79405b9'
TERMINAL_SHA = 'bd37866e4a7a140a5d6d9a302df90fd447912818e1f0269e02373bfc286a560d'
FRAG_SHA = 'eeacdcf0afb173a8b438054d93c30f061df7c9c69d1ae32db3530b2916f2e6a7'
SPECTRAL_SHA = {'_nnet_timecheck': '3200059fcdac7d5c37c438206bd9b3eda7352046c7a5ded2b7cee3e165465725',
                'build_spectra': '3bf934a9e2dc7925f7df029c9ae4583c976ace2d42acab992de3eb60ae8387f3',
                'modified_cosine': '88acb6e7300012905265a423e14e9246e6eddaea1758dd0aa2cfa9ca1c6b08da'}
SEAL = 'casmi2022_congener_seal.json'
PRED = 'casmi2022_congener_predictions.json'
SCORE = 'casmi2022_congener_score.json'
RANKS = 'casmi2022_congener_ranks.csv'
TRACE = ('frozen_candidate_evidence.parquet', 'submission_pre_apex_extlib.csv',
         'submission_pre_uniq.csv', 'submission_pre_aprior.csv', 'submission_before_vt.csv', 'vt_lists.json')
ARMS = ('v4', 'head', 'author_cell', 'strict')
SCOPE = ('The author terminal code is replayed with the measured anonymous CASMI and sealed v4 rankings '
         'in place of its competition inputs. Strict adds the frozen v4 library/APEX target guard, donor '
         'and product absolute precursor mass within 10 ppm, official-identity uniqueness, and the original '
         'row budget. Both retain rank one. The parent B arm is a separate unchanged comparison.')
PROTON = 1.007276466621


def mounted(inputs, ref, name):
    path, = {p.resolve() for p in inputs.rglob(name) if ref.split('/')[1] in p.parts}
    return path


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected bytes for {path.name}')
    return raw


def seal_bytes(path, value):
    raw = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def read_parent(inputs, pin):
    path = mounted(inputs, HEAD_REF, BLIND_SEAL)
    doc = json.loads(checked(path, pin))
    expected = dict(status='sealed', cases=CASES, scans=CASES, query_sha256=QUERY_PIN,
                    roster_sha256=ROSTER_PIN, blind_manifest_sha256=BLIND_PIN, no_labels=True,
                    competition_submission=False, measured_ce=0, unknown_instrument=CASES)
    if any(doc.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected the exact sealed CASMI 2022 measured missing-CE experiment')

    def original(name):
        return checked(path.with_name(name), doc['hashes'][name])

    engine = json.loads(original('v43_execution_receipt.json'))
    executed = json.loads(original('execution_receipt.json'))
    c41 = json.loads(original('v80_nofill_c41_production_receipt.json'))
    head = json.loads(original('v80_dual_margin_receipt.json'))
    rankings = json.loads(original(PREDICTIONS))
    if (len(rankings) != CASES or list(rankings) != sorted(engine['processed_ids'])
            or sha256(''.join(mid + '\n' for mid in rankings).encode()).hexdigest() != ROSTER_PIN
            or engine['processed_test']['sha256'] != QUERY_PIN or not engine['scoring_rerun']
            or engine['placeholder_rows'] or engine['main_errors'] or not executed['is_full_run']
            or executed['processed_molecules'] != CASES or c41['status'] != 'applied'
            or c41['processed'] != CASES or c41['output_sha256'] != doc['hashes']['casmi2022_v4.csv']
            or head['v4_sha256'] != doc['hashes']['casmi2022_v4.csv']
            or head['submission_sha256'] != doc['hashes']['casmi2022_head.csv']
            or head['status'] != doc['head_status'] or any(type(row['guarded']) is not bool for row in rankings.values())
            or sum(row['guarded'] for row in rankings.values()) != doc['actions']['guarded']):
        raise ValueError('Parent baseline, provenance and masked sources do not reconcile')
    for arm, name in (('v4', 'casmi2022_v4.csv'), ('head', 'casmi2022_head.csv')):
        table = list(csv.DictReader(StringIO(original(name).decode())))
        if (len(table) != CASES or [row['molecule_id'] for row in table] != list(rankings)
                or any(row['smiles'].split(';') != rankings[row['molecule_id']][arm] for row in table)):
            raise ValueError(f'Parent CSV and literal slates disagree for {arm}')
    return path.parent, rankings


def strict_mass_ok(smiles, observed, adduct):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    if adduct not in ('[M+H]+', '[M-H]-') or not isfinite(observed) or observed <= 0:
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0:
        return False
    calc = ExactMolWt(mol) + (PROTON if adduct == '[M+H]+' else -PROTON)
    return abs(calc - observed) <= observed * 1e-5


def validate_arm(rows, frozen, arm, identify):
    metrics = Counter(changed=0, reordered=0, added=0, displaced=0, official_duplicate_rows=0)
    for mid, row in rows.items():
        old, new = frozen[mid]['v4'], row[arm]
        if (not 1 <= len(new) <= 25 or not len(set(new)) == len(new) or not all(new)
                or new[0] != old[0] or len(set(new) - set(old)) > 2):
            raise ValueError(f'{arm} changed a protected rank or exceeded its two added structures at {mid}')
        previous = list(map(identify, old))
        observed = list(map(identify, new))
        if None in previous or len(set(previous)) != len(old):
            raise ValueError(f'Parent slate failed official identity uniqueness at {mid}')
        duplicate = None in observed or len(set(observed)) != len(new)
        before, after = set(previous), set(observed) - {None}
        if arm == 'strict' and (duplicate or len(new) != len(old) or (new != old and not frozen[mid]['guarded'])):
            raise ValueError(f'Strict replay changed a protected row or candidate budget at {mid}')
        metrics.update(changed=int(new != old), reordered=int(new != old and before == after),
                       added=len(after - before), displaced=len(before - after), official_duplicate_rows=int(duplicate))
    return dict(metrics)


def check_guard_trace(work, assets, roster, pd):
    needed = set(TRACE[:2])
    after = next((name for name in TRACE[2:5] if name in assets), None)
    if not needed <= assets.keys() or after is None:
        return 'missing_library_or_apex_snapshot'
    for name in (TRACE[1], after):
        with (work / name).open(newline='') as stream:
            reader = csv.DictReader(stream)
            table = list(reader)
        if (reader.fieldnames != ['molecule_id', 'smiles'] or len(table) != len(roster)
                or {row['molecule_id'] for row in table} != set(roster)
                or not all(row['smiles'] and row['smiles'].split(';')[0] for row in table)):
            return f'incomplete_{name}'
    evidence = pd.read_parquet(work / TRACE[0], columns=['molecule_id', 'library_max'])
    library = evidence.astype({'molecule_id': str}).groupby('molecule_id').library_max.max()
    if set(library.index) != set(roster) or not all(isfinite(value) for value in library):
        return 'incomplete_finite_library_evidence'
    return None


def predict(inputs, out, head_pin):
    import pandas as pd
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABEL_FILE)):
        raise ValueError('The CONGENER comparison must run in the isolated official-identity environment')
    source, frozen = read_parent(inputs, head_pin)
    blind = mounted(inputs, BLIND_REF, BLIND_FILE)
    blind_manifest = json.loads(checked(blind, BLIND_PIN))
    query = blind.with_name('test.parquet')
    checked(query, QUERY_PIN)
    spectrum = pd.read_parquet(query)
    if (blind_manifest['labels_exported'] or blind_manifest['cases'] != CASES
            or blind_manifest['outputs']['test.parquet']['sha256'] != QUERY_PIN
            or spectrum.molecule_id.astype(str).tolist() != list(frozen) or len(spectrum) != CASES
            or spectrum.spectrum_id.nunique() != CASES or set(spectrum.adduct) != {'[M+H]+'}
            or set(spectrum.ionization_mode) != {'positive'}):
        raise ValueError('The cross-query spectra do not match the complete sealed opaque roster')

    audit = {}
    with TemporaryDirectory(prefix='casmi-congener-') as directory:
        work = Path(directory)
        assets = {}
        for name in TRACE:
            captured = source / name
            if captured.is_file():
                raw = captured.read_bytes()
                assets[name] = sha256(raw).hexdigest()
                (work / name).write_bytes(raw)
        (work / 'submission.csv').write_bytes((source / 'casmi2022_v4.csv').read_bytes())
        (work / 'test.parquet').symlink_to(query)
        (work / 'frag_rescore.py').write_text(FRAG)
        if sha256(FRAG.encode()).hexdigest() != FRAG_SHA:
            raise ValueError('The pinned author untrained fragment helper differs')
        trace_issue = check_guard_trace(work, assets, frozen, pd)
        if trace_issue is None:
            from time import monotonic

            methods = {'author_cell': lambda deadline: cg_run(str(work), str(work), True, deadline),
                       'strict': lambda deadline: strict_run(str(work), str(work), True, deadline,
                                                            {mid for mid, row in frozen.items() if row['guarded']})}
        else:
            methods = {}
        identify = identity_function()
        rows = {mid: {arm: orig[arm if arm in ('v4', 'head') else 'v4'] for arm in ARMS}
                for mid, orig in frozen.items()}
        for arm in ARMS[2:]:
            if arm not in methods:
                audit[arm] = dict(status='abstained_missing_guard_trace', reason=trace_issue,
                                  trace_files=sorted(assets))
                continue
            try:
                proposals, log = methods[arm](monotonic() + CG_CAP_S)
                writes = cg_apply(str(work), proposals, write=False) if proposals else 0
                if writes != len(proposals) or not proposals.keys() <= rows.keys():
                    raise ValueError('The experimental proposal transaction and changed rows disagree')
                for mid, ranking in proposals.items():
                    rows[mid][arm] = ranking
                coverage = validate_arm(rows, frozen, arm, identify)
            except (KeyError, OSError, RuntimeError, AssertionError, ValueError) as exc:
                for mid in rows:
                    rows[mid][arm] = frozen[mid]['v4']
                audit[arm] = dict(status='abstained_execution', error=f'{type(exc).__name__}: {exc}'[:250])
            else:
                audit[arm] = dict(status='replayed', author_log=log, output_counts=coverage)
    pin = seal_bytes(out / PRED, rows)
    result = dict(status='sealed', cases=CASES, scans=CASES, no_labels=True, new_model_requests=0,
                  competition_submission=False, query_sha256=QUERY_PIN, roster_sha256=ROSTER_PIN,
                  head_ref=HEAD_REF, head_seal_sha256=head_pin, author=AUTHOR, notebook_sha256=AUTHOR_SHA,
                  terminal_sha256=TERMINAL_SHA, fragment_sha256=FRAG_SHA, spectral_sources=SPECTRAL_SHA,
                  source_trace_sha256=assets, scope=SCOPE, rdkit=rdBase.rdkitVersion, arms=audit,
                  predictions_sha256=pin)
    seal_bytes(out / SEAL, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def summarize(rows, arm):
    n = len(rows)
    diffs = [dict(row, paired_delta_rr=(1 / row[arm] if row[arm] else 0.)
                 - (1 / row['v4'] if row['v4'] else 0.)) for row in rows]
    return dict(mrr25=fsum(1 / row[arm] for row in rows if row[arm]) / n,
                delta_vs_v4=fsum(row['paired_delta_rr'] for row in diffs) / n,
                paired_scaffold=paired_scaffold_interval(diffs, 'paired'),
                top1=sum(row[arm] == 1 for row in rows), top5=sum(0 < row[arm] <= 5 for row in rows),
                top25=sum(row[arm] > 0 for row in rows),
                gained_top25=sum(not row['v4'] and row[arm] > 0 for row in rows),
                lost_top25=sum(row['v4'] > 0 and not row[arm] for row in rows))


def score(inputs, out, prediction_pin, head_pin):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog('rdApp.*')
    path = mounted(inputs, REF, SEAL)
    seal = json.loads(checked(path, prediction_pin))
    expected = dict(status='sealed', cases=CASES, scans=CASES, no_labels=True, new_model_requests=0,
                    competition_submission=False, query_sha256=QUERY_PIN, roster_sha256=ROSTER_PIN,
                    head_ref=HEAD_REF, head_seal_sha256=head_pin, author=AUTHOR, notebook_sha256=AUTHOR_SHA,
                    terminal_sha256=TERMINAL_SHA, scope=SCOPE, rdkit='2026.03.3')
    if any(seal.get(k) != value for k, value in expected.items()):
        raise ValueError('The CONGENER prediction scope or public provenance changed')
    _, frozen = read_parent(inputs, head_pin)
    predictions = json.loads(checked(path.with_name(PRED), seal['predictions_sha256']))
    if predictions.keys() != frozen.keys() or any(set(row) != set(ARMS) or any(
            row[arm] != frozen[mid][arm] for arm in ARMS[:2]) for mid, row in predictions.items()):
        raise ValueError('Prediction did not preserve both original baselines')
    identify = identity_function()
    for arm in ARMS[2:]:
        observed = validate_arm(predictions, frozen, arm, identify)
        comparison = seal['arms'][arm]
        if observed.get('changed') and comparison['status'] != 'replayed':
            raise ValueError('An abstained arm changed candidate order')
        if comparison['status'] == 'replayed' and comparison['output_counts'] != observed:
            raise ValueError('The bound candidate-movement counts differ')

    exposure_path = mounted(inputs, EXPOSURE_REF, EXPOSURE_FILE)
    exposure = json.loads(checked(exposure_path, EXPOSURE_PIN))
    if (exposure['status'] != 'AUDITED' or exposure['blind_roster_sha256'] != ROSTER_PIN or exposure['cases'] != CASES
            or exposure['assets']['blind'] != dict(ref=BLIND_REF, manifest_sha256=BLIND_PIN)
            or exposure['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)
            or exposure['eligible_ids']['sha256'] != ELIGIBLE_PIN):
        raise ValueError('Exposure does not bind both exact holdout assets')
    eligible = json.loads(checked(exposure_path.with_name(exposure['eligible_ids']['file']), ELIGIBLE_PIN))
    if not len(eligible) == len(set(eligible)) == 42 or not set(eligible) <= predictions.keys():
        raise ValueError('Expected the frozen 42 exposed-audited target rows')
    label_path = mounted(inputs, LABEL_REF, LABEL_MANIFEST)
    manifest = json.loads(checked(label_path, LABEL_MANIFEST_PIN))
    if (manifest['status'] != 'sealed' or manifest['mode'] != 'labels' or not manifest['labels_exported']
            or manifest['cohort_roster_sha256'] != ROSTER_PIN or manifest['cases'] != CASES
            or manifest['outputs'][LABEL_FILE]['sha256'] != LABEL_PIN):
        raise ValueError('Truth asset does not bind blind CASMI roster')
    labels = list(csv.DictReader(StringIO(checked(label_path.with_name(LABEL_FILE), LABEL_PIN).decode())))
    if [row['molecule_id'] for row in labels] != list(frozen):
        raise ValueError('The held truth file is out of roster order')

    rows, known_truth, eligible_set = [], set(), set(eligible)
    tautomer = rdMolStandardize.TautomerEnumerator()
    for item in labels:
        mid = item['molecule_id']
        if mid not in eligible_set:
            continue
        truth = identify(item['truth_smiles'])
        if truth is None or truth in known_truth:
            raise ValueError(f'The held truth key could not be uniquely identified at {mid}')
        known_truth.add(truth)
        mol = tautomer.Canonicalize(Chem.MolFromSmiles(item['truth_smiles']))
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or f'acyclic:{truth[0]}'
        row = dict(molecule_id=mid, scaffold=scaffold, guarded=frozen[mid]['guarded'])
        keys = {arm: list(map(identify, predictions[mid][arm])) for arm in ARMS}
        old = set(keys['v4'])
        for arm in ARMS:
            row[arm] = keys[arm].index(truth) + 1 if truth in keys[arm] else 0
            if arm in ARMS[2:]:
                now = set(keys[arm]) - {None}
                row[f'{arm}_changed'] = predictions[mid][arm] != frozen[mid]['v4']
                row[f'{arm}_added'] = len(now - old)
                row[f'{arm}_displaced'] = len(old - now)
        rows.append(row)
    table = out / RANKS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    metrics = {arm: summarize(rows, arm) for arm in ARMS}
    movements = {arm: {measure: sum(row[f'{arm}_{measure}'] for row in rows)
                       for measure in ('changed', 'added', 'displaced')} for arm in ARMS[2:]}
    result = dict(status='scored', cases=len(rows), candidates=CASES, competition_submission=False,
                  new_model_requests=0, prediction_ref=REF, prediction_seal_sha256=prediction_pin,
                  head_seal_sha256=head_pin, exposure_sha256=EXPOSURE_PIN, eligible_ids_sha256=ELIGIBLE_PIN,
                  rows_sha256=sha256(table.read_bytes()).hexdigest(), comparison_status=seal['arms'],
                  metrics=metrics, held_candidate_movements=movements)
    seal_bytes(out / SCORE, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def author_bundle(path):
    book = json.loads(checked(path, AUTHOR_SHA))
    terminal = ''.join(book['cells'][25]['source'])
    if sha256(terminal.encode()).hexdigest() != TERMINAL_SHA:
        raise ValueError('Unexpected public terminal code')
    adopted = []
    for node in ast.parse(terminal).body:
        if isinstance(node, ast.Assign) or isinstance(node, ast.FunctionDef) and node.name != 'cg_selftest':
            adopted.append(ast.get_source_segment(terminal, node))
        elif not isinstance(node, (ast.FunctionDef, ast.Try)):
            raise ValueError('Unexpected top-level public terminal code')
    run, = (element for element in adopted if element.startswith('def cg_run('))
    strict = replace_once(run, 'def cg_run(work, comp, live, deadline):',
                          'def strict_run(work, comp, live, deadline, guarded):')
    strict = replace_once(strict, 'key, products, delta = _cg_kit()',
                          '_, products, delta = _cg_kit(); key = identity_function()')
    strict = replace_once(strict, '    pos = te.assign(',
                          '    target_conf = conf | (L.keys() - guarded)\n    pos = te.assign(')
    strict = replace_once(strict, 'weak = {m for m in L if m not in conf', 'weak = {m for m in L if m not in target_conf')
    strict = replace_once(strict, 'dst = [m for m in L if m not in conf', 'dst = [m for m in L if m not in target_conf')
    strict = replace_once(strict, '            for s, tf in products(ident[s0], set(hit)).items():',
                          '            if not strict_mass_ok(ident[s0], ps[j], a):\n'
                          '                continue\n'
                          '            for s, tf in products(ident[s0], set(hit)).items():\n'
                          '                if not strict_mass_ok(s, pq[i], a):\n'
                          '                    continue')
    start = '        pick = [smis[i] for i in o if key(smis[i]) in vt or (fr[i] or 0.0) >= 0.15][:2 if m in weak else 1]'
    strict = replace_once(strict, start,
                          '        eligible = dict()\n'
                          '        for i in o:\n'
                          '            if key(smis[i]) in vt or (fr[i] or 0.0) >= 0.15:\n'
                          '                eligible.setdefault(key(smis[i]), smis[i])\n'
                          '        pick = list(eligible.values())[:2 if m in weak else 1]')
    strict = replace_once(strict, '[:25]\n        if new != cur:', '[:len(cur)]\n        if new != cur:')
    nnet = ''.join(book['cells'][15]['source'])
    for node in ast.parse(nnet).body:
        if isinstance(node, ast.FunctionDef) and node.name in SPECTRAL_SHA:
            code = ast.get_source_segment(nnet, node)
            if sha256(code.encode()).hexdigest() != SPECTRAL_SHA[node.name]:
                raise ValueError(f'Unexpected public spectral helper {node.name}')
            adopted.append(code)
    fragment_body = ''.join(book['cells'][7]['source'])
    fragment, = (ast.literal_eval(n.value) for n in ast.parse(fragment_body).body if isinstance(n, ast.Assign)
                 and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == '_physical')
    if sha256(fragment.encode()).hexdigest() != FRAG_SHA:
        raise ValueError('Unexpected author fragment code')
    return '\n\n'.join([*adopted, strict]), fragment


def build(out, stage, head_seal, author_notebook=None, input_seal=None):
    import re

    pins = [head_seal] + ([input_seal] if stage == 'score' else [])
    if any(not isinstance(pin, str) or not re.fullmatch('[a-f0-9]{64}', pin) for pin in pins):
        raise ValueError('Bind the exact completed parent and, when grading, prediction seal SHA-256')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {key: globals()[key] for key in (
        'REF', 'HEAD_REF', 'EXPOSURE_REF', 'EXPOSURE_PIN', 'ELIGIBLE_PIN', 'AUTHOR', 'AUTHOR_SHA', 'TERMINAL_SHA',
        'FRAG_SHA', 'SPECTRAL_SHA', 'SEAL', 'PRED', 'SCORE', 'RANKS', 'TRACE', 'ARMS', 'SCOPE', 'PROTON')}
    constants.update({key: getattr(parent, key) for key in (
        'BLIND_REF', 'BLIND_FILE', 'BLIND_PIN', 'QUERY_PIN', 'ROSTER_PIN', 'CASES', 'BLIND_SEAL', 'PREDICTIONS',
        'LABEL_REF', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN', 'EXPOSURE_FILE')})
    imports = ('import csv, json, random, subprocess, sys\nfrom collections import Counter, defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\n'
               'from math import fsum, isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    sources = [HEAD_REF, parent.BLIND_REF]
    outputs, slug = [SEAL, PRED], SLUG
    functions = [mounted, checked, seal_bytes, read_parent, validate_arm]
    extra = ''
    if stage == 'predict':
        if author_notebook is None:
            raise ValueError('Provide the exact public /10 notebook for label-free terminal-cell extraction')
        public, frag = author_bundle(author_notebook)
        extra = f'FRAG = {frag!r}\n\n{public}'
        functions.extend([strict_mass_ok, check_guard_trace, predict])
        call = f'predict(inputs, out, {head_seal!r})'
    else:
        slug += '-score'
        sources = [REF, HEAD_REF, EXPOSURE_REF, parent.LABEL_REF]
        outputs = [SCORE, RANKS]
        functions.extend([summarize, score])
        extra = definition(HERE.parent / 'four_arm/retrieval_pilot_score.py', 'paired_scaffold_interval')
        call = f'score(inputs, out, {input_seal!r}, {head_seal!r})'
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
        definition(HERE.parent / 'virtual_np/c39_request_cache.py', 'identity_function'),
        *(getsource(fn) for fn in functions), extra, call))
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False,
                    dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=sources, competition_sources=[],
                    model_sources=[], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', kernel_sources=sources, outputs=outputs,
                metadata_sha256=sha256(raw).hexdigest(), runtime_sha256=sha256(runtime.encode()).hexdigest(),
                no_new_model_forwards=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--head-seal', required=True)
    cli.add_argument('--input-seal')
    cli.add_argument('--author-notebook', type=Path)
    print(json.dumps(build(**vars(cli.parse_args()))))
