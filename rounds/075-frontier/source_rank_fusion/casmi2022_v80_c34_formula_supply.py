"""Transfer equal-budget first-formula offers to the sealed measured CASMI acquisitions."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import zlib

import casmi2022_native_ce_stage_trace as trace
import casmi2022_v4_blind_adapter as panel
from casmi2022_v4_native_ce import file_for
from e18096_v80_c34_formula_supply import native_contract, native_paths
from los_e18057_fpnet_cache import checked, digest, mounted
from mb110_c34_distinct_coarse import write_json
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-v80-c34-formula-supply'
OWNER = 'qingyu1232'
SCORE_OWNER = 'jiyujia'
BLIND_REF = f'{OWNER}/{SLUG}/1'
SCORE_REF = f'{SCORE_OWNER}/{SLUG}-score/1'
MIRROR = 'qingyu1232/enveda-075-casmi2022-holdout-blind/1'
ARCHIVE = 'jiyujia/enveda-075-casmi2022-v4-native-ce/1'
JOIN = 'casmi2022_native_ce_join.json'
SEAL = 'casmi2022_v80_c34_formula_supply_seal.json'
OFFERS = 'casmi2022_v80_c34_formula_offers.json'
LEDGER = 'casmi2022_v80_c34_formula_ledger.zlib'
RESULT = 'casmi2022_v80_c34_formula_supply_grade.json'
POLICY = (
    'Replay the measured metadata variant of the native v80 C34 worker on every anonymous CASMI spectrum. '
    'Require exact neutral target and literal original C34 head and author-key order before admitting offers. '
    'Both arms use the same per-query count of extra first-formula identities, capped at 25. Expansion adds '
    'native-calibrated full fingerprint scores from outside the coarse plus popularity union within the original '
    'mass window. The blind package excludes held IDs, labels, and grading inputs. Separately grade only '
    'the fixed independent 42 using an ordered ledger of hashed competition identities. Offer ranks are '
    'upstream of physical rescoring and terminal insertion.'
)


def roster(ids):
    return sha256(''.join(mid + '\n' for mid in sorted(ids)).encode()).hexdigest()


def identity_pin(identity):
    normalized = json.dumps(identity, ensure_ascii=True, separators=(',', ':'))
    return sha256(normalized.encode()).hexdigest()


def checked_bytes(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Frozen CASMI input differs: {path.name}')
    return raw


def measured_query(inputs, destination, pins):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = file_for(inputs, MIRROR, BLIND_FILE)
    manifest = json.loads(checked_bytes(source, BLIND_PIN))
    raw = checked_bytes(source.with_name('test.parquet'), QUERY_PIN)
    if (manifest['status'], manifest['mode'], manifest['labels_exported'], manifest['cases'],
            manifest['cohort_roster_sha256'], manifest['outputs']['test.parquet']) != (
                'sealed', 'blind', False, CASES, ROSTER_PIN, dict(bytes=len(raw), sha256=QUERY_PIN)):
        raise ValueError('The anonymous acquisition mirror must match the original cohort and immutable query')
    archive = file_for(inputs, ARCHIVE, BLIND_SEAL)
    seal = json.loads(checked_bytes(archive, pins['archive_seal']))
    join = json.loads(checked_bytes(archive.with_name(JOIN), pins['join']))
    if (seal['status'], seal['cases'], seal['scans'], seal['no_labels'], seal['competition_submission'],
            seal['query_sha256'], seal['roster_sha256'], seal['blind_manifest_sha256'], seal['native_metadata_sha256']) != (
                'sealed', CASES, CASES, True, False, pins['measured_query'], ROSTER_PIN, BLIND_PIN, pins['join']):
        raise ValueError('The measured native C34 archived query provenance changed')
    if (join['status'], join['cases'], join['labels_read'], join['competition_submission'],
            join['query_sha256'], join['original_query_sha256'], join['roster_sha256'], join['source_sha256']) != (
                'sealed', CASES, False, False, pins['measured_query'], QUERY_PIN, ROSTER_PIN, pins['audit']):
        raise ValueError('The sealed measured acquisition join no longer binds the same input')
    baseline = pq.read_table(pa.BufferReader(raw))
    rows, changes = baseline.to_pylist(), join['changes']
    ids = [r['molecule_id'] for r in rows]
    if (len(ids) != CASES or roster(ids) != ROSTER_PIN or len(set(ids)) != CASES or set(ids) != changes.keys()
            or len({r['spectrum_id'] for r in rows}) != CASES):
        raise ValueError('The frozen CASMI spectrum and molecule roster changed')
    for row in rows:
        change = changes[row['molecule_id']]
        if row['instrument_type'] != 'unknown' or row['collision_energy_ev'] is not None \
                or change['nce'] is not None or change['instrument'] != (change['ev'] is not None) \
                or (change['ev'] is not None and (not isfinite(change['ev']) or change['ev'] <= 0)):
            raise ValueError('Unexpected measured acquisition overlay')
        if change['instrument']:
            row['instrument_type'] = 'Orbitrap'
            row.update(collision_energy_ev=change['ev'], collision_energy_orig=change['ev'], collision_energy_orig_units='eV')
    if sum(c['instrument'] for c in changes.values()) != 172 or seal['measured_ce'] != 172:
        raise ValueError('Expected all 172 verified original measured eV and instrument rows')
    patched = pa.Table.from_pylist(rows, schema=baseline.schema)
    fields = set(('collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units', 'instrument_type'))
    invariant = [k for k in baseline.column_names if k not in fields]
    if not patched.select(invariant).equals(baseline.select(invariant)):
        raise ValueError('Measured metadata replay altered spectrum content')
    pq.write_table(patched, destination, compression='zstd')
    if not pq.read_table(destination).equals(patched):
        raise ValueError('Measured acquisition materialization altered the sealed overlay')
    stock = json.loads(checked_bytes(archive.with_name('pc_lists.json'), pins['pc']))
    if set(ids) != stock.keys():
        raise ValueError('The measured native C34 roster differs from the replayed acquisitions')
    return stock, sha256(destination.read_bytes()).hexdigest()


def blind(inputs, out, pins, snippets, env):
    from tempfile import TemporaryDirectory
    from time import monotonic

    from rdkit import RDLogger, rdBase
    from rdkit.Chem import MolFromSmiles
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    started = monotonic()
    if (rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob(LABEL_FILE))
            or any(inputs.rglob(EXPOSURE_FILE)) or any(inputs.rglob(STAGE_ROWS))):
        raise ValueError('Blind offer selection requires the metric runtime without any held-side assets')
    RDLogger.DisableLog('rdApp.*')
    model, fold, pool, prior, tier = native_paths(inputs, pins)
    with TemporaryDirectory(prefix='casmi-c34-formula-', dir=out) as folder:
        work = Path(folder)
        query = work / 'test.parquet'
        stock, query_pin = measured_query(inputs, query, pins)
        for name, source in snippets.items():
            (work / name).write_text(source)
        runtime = dict(os.environ, CASMI_POP_DIR=str(prior), CASMI_FPNET_FOLD0=str(fold), PYTHONHASHSEED='0',
                       NUMBA_CACHE_DIR=str(work / 'numba'), **env)
        emitted = work / 'casmi_c34_offers.json'
        subprocess.run([sys.executable, str(work / 'pc_runner.py'), str(model / 'code'), str(model), str(pool),
                        str(tier), str(query), str(emitted), '4'], cwd=work, env=runtime, check=True, timeout=9000)
        output = json.loads(emitted.read_bytes())
    if output.keys() != stock.keys():
        raise ValueError('The exact C34 replay dropped anonymous rows')

    identify = identity_function()
    offers, ledger, counts = {}, {}, Counter()
    for mid, entry in sorted(output.items()):
        old = stock[mid]
        if not isfinite(entry['target']) or not isfinite(old['target']):
            raise ValueError('C34 emitted a nonfinite neutral target')
        reason = ('target_mismatch' if entry['target'] != old['target'] else 'head_mismatch'
                  if entry['pc'] != old['pc'] or entry['pc_keys'] != old['pc_keys'] else 'exact')
        counts[reason] += 1
        ledger[mid] = dict(parity=reason, control=[], expanded=[])
        proposal = entry.get('first_formula')
        if reason != 'exact' or not proposal or not proposal['control']:
            continue
        if not 1 <= len(proposal['control']) == len(proposal['expanded']) <= 25:
            raise ValueError('A query has unequal formula offer counts')
        formula = CalcMolFormula(MolFromSmiles(old['pc'][0]))
        if proposal['formula'] != formula:
            raise ValueError('The supplement did not preserve the frozen C34 first formula')
        baseline_keys = {identify(s) for s in old['pc']}
        for arm in ('control', 'expanded'):
            keys = [identify(record[0]) for record in proposal[arm]]
            if (None in keys or len(keys) != len(set(keys)) or set(keys) & baseline_keys
                    or any(key[0] != record[2] for key, record in zip(keys, proposal[arm], strict=True))):
                raise ValueError('Offer identity representation differs from the detached metric')
            ledger[mid][arm] = [identity_pin(key) for key in keys]
        offers[mid] = proposal

    raw_ledger = json.dumps(ledger, separators=(',', ':'), allow_nan=False).encode()
    compressed = zlib.compress(raw_ledger, level=9)
    (out / LEDGER).write_bytes(compressed)
    seal = dict(status='sealed', role='blind_offer_selection', cases=CASES, scans=CASES, no_labels=True,
                competition_submission=False, policy=POLICY, inputs=pins, exact_heads=counts['exact'],
                target_mismatches=counts['target_mismatch'], head_mismatches=counts['head_mismatch'],
                active=len(offers), equal_budget=sum(len(r['control']) for r in offers.values()),
                outside_scored=sum(r['outside_scored'] for r in offers.values()),
                reconstructed_query_sha256=query_pin, measured_query_bytes_identical=query_pin == pins['measured_query'],
                ledger_sha256=sha256(raw_ledger).hexdigest(), compressed_ledger_sha256=sha256(compressed).hexdigest(),
                compressed_ledger_bytes=len(compressed), offers_sha256=write_json(out / OFFERS, offers),
                elapsed_s=monotonic() - started)
    write_json(out / SEAL, seal)
    print(json.dumps(seal, allow_nan=False), flush=True)


def grade(inputs, out, pins, encoded, submitted_seal):
    import csv
    from io import StringIO

    from rdkit import RDLogger, rdBase
    from rdkit.Chem import MolFromSmiles
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The independently graded identity requires the pinned metric runtime')
    RDLogger.DisableLog('rdApp.*')
    seal_raw = base64.b85decode(submitted_seal)
    seal = json.loads(seal_raw)
    compressed = base64.b85decode(encoded)
    raw = zlib.decompress(compressed)
    if (seal['status'], seal['role'], seal['no_labels'], seal['competition_submission'], seal['policy'],
            seal['cases'], seal['scans'], seal['inputs'], seal['ledger_sha256'], seal['compressed_ledger_sha256'],
            seal['compressed_ledger_bytes']) != (
                'sealed', 'blind_offer_selection', True, False, POLICY, CASES, CASES, pins['blind'],
                sha256(raw).hexdigest(), sha256(compressed).hexdigest(), len(compressed)):
        raise ValueError('The relayed ledger and exact blind receipt disagree')
    ledger = json.loads(raw)
    if (len(ledger) != CASES or roster(ledger) != ROSTER_PIN
            or sum(r['parity'] == 'exact' for r in ledger.values()) != seal['exact_heads']):
        raise ValueError('The preserved blind roster or native parity changed')
    for row in ledger.values():
        if (not len(row['control']) == len(row['expanded']) <= 25
                or (row['parity'] != 'exact' and row['control'])
                or row['parity'] not in {'exact', 'target_mismatch', 'head_mismatch'}
                or any(len(k) != 64 or set(k) - set('0123456789abcdef')
                       for arm in ('control', 'expanded') for k in row[arm])
                or any(len(keys) != len(set(keys)) for keys in (row['control'], row['expanded']))):
            raise ValueError('A blinded membership ledger row has invalid equal-budget rank vectors')
    if (sum(len(r['control']) for r in ledger.values()) != seal['equal_budget']
            or sum(bool(r['control']) for r in ledger.values()) != seal['active']):
        raise ValueError('The blind paired budget changed during relay')

    exposure_path = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    exposure = json.loads(checked_bytes(exposure_path, pins['exposure']))
    held = json.loads(checked_bytes(exposure_path.with_name(exposure['eligible_ids']['file']), pins['eligible']))
    label_path = file_for(inputs, LABEL_REF, LABEL_FILE)
    manifest = json.loads(checked_bytes(label_path.with_name(LABEL_MANIFEST), LABEL_MANIFEST_PIN))
    labels = {r['molecule_id']: r['truth_smiles'] for r in csv.DictReader(StringIO(checked_bytes(label_path, LABEL_PIN).decode()))}
    prior_path = file_for(inputs, pins['stage_grade_ref'], STAGE_ROWS)
    prior = {r['molecule_id']: r for r in csv.DictReader(StringIO(checked_bytes(prior_path, pins['stage_rows']).decode()))}
    terminal_path = file_for(inputs, ARCHIVE, 'casmi2022_v4.csv')
    terminal = {r['molecule_id']: r['smiles'].split(';') for r in csv.DictReader(StringIO(
        checked_bytes(terminal_path, pins['blind']['terminal']).decode()))}
    pc = json.loads(checked_bytes(terminal_path.with_name('pc_lists.json'), pins['blind']['pc']))
    if (exposure['status'] != 'AUDITED' or exposure['eligible_ids']['sha256'] != pins['eligible']
            or exposure['blind_roster_sha256'] != ROSTER_PIN or len(held) != 42 or len(set(held)) != 42
            or set(held) != prior.keys() or not set(held) <= ledger.keys()
            or not labels.keys() == terminal.keys() == pc.keys() == ledger.keys()
            or manifest['mode'] != 'labels' or not manifest['labels_exported']
            or manifest['cohort_roster_sha256'] != ROSTER_PIN):
        raise ValueError('Official independent labels and measured stock are not the fixed CASMI42')

    identify = identity_function()

    @lru_cache(maxsize=1200)
    def neutral_formula(smiles):
        mol = MolFromSmiles(smiles)
        return CalcMolFormula(mol) if mol is not None else None

    rows = {}
    for mid in held:
        truth = identify(labels[mid])
        if truth is None:
            raise ValueError('A verified CASMI identity could not be normalized')
        anchor = identity_pin(truth)
        original_ranks = [next((i for i, s in enumerate(candidates, 1) if identify(s) == truth), 0)
                          for candidates in (pc[mid]['pc'], terminal[mid])]
        if original_ranks != [int(prior[mid][f'measured_{name}']) for name in ('c34_pubchem', 'v4')]:
            raise ValueError('The original measured C34 and terminal ranks do not reproduce')
        scores = {arm: next((i for i, key in enumerate(ledger[mid][arm], 1) if key == anchor), 0)
                  for arm in ('control', 'expanded')}
        formulas = list(dict.fromkeys(filter(None, (neutral_formula(s) for s in pc[mid]['pc']))))[:3]
        truth_formula = neutral_formula(labels[mid])
        formula_rank = next((i for i, formula in enumerate(formulas, 1) if formula == truth_formula), 0)
        rows[mid] = dict(c34_rank=original_ranks[0], terminal_rank=original_ranks[1],
                         previous_source_union=prior[mid]['measured_source_union_present'] == 'True',
                         head_parity=ledger[mid]['parity'], budget=len(ledger[mid]['control']),
                         c34_neutral_formula_rank_top3=formula_rank, **scores)

    missing = [r for r in rows.values() if not r['terminal_rank']]
    absent = [r for r in missing if not r['previous_source_union']]
    if (len(missing), len(absent)) != (19, 12):
        raise ValueError('Original measured terminal and source-union coverage changed')
    arm_hits = {arm: dict(all=sum(bool(r[arm]) for r in rows.values()),
                         terminal_misses=sum(bool(r[arm]) for r in missing),
                         outside_full_source_union=sum(bool(r[arm]) for r in absent),
                         terminal_misses_by_offer_depth={k: sum(0 < r[arm] <= k for r in missing) for k in (1, 5, 10, 25)})
                for arm in ('control', 'expanded')}
    report = dict(status='scored', coverage_only=True, competition_submission=False, policy=POLICY,
                  prediction_ref=BLIND_REF, prediction_seal_sha256=sha256(seal_raw).hexdigest(),
                  cases=len(rows), native_exact_heads=sum(r['head_parity'] == 'exact' for r in rows.values()),
                  active=sum(bool(r['budget']) for r in rows.values()), equal_budget=sum(r['budget'] for r in rows.values()),
                  terminal_misses=len(missing), outside_full_source_union=len(absent), arm_hits=arm_hits,
                  terminal_misses_by_c34_distinct_formula_depth={
                      k: sum(0 < r['c34_neutral_formula_rank_top3'] <= k for r in missing) for k in (1, 2, 3)},
                  expanded_only_terminal_misses=sum(bool(r['expanded']) and not r['control'] for r in missing),
                  expanded_only_outside_full_source_union=sum(bool(r['expanded']) and not r['control'] for r in absent),
                  control_only_terminal_misses=sum(bool(r['control']) and not r['expanded'] for r in missing), rows=rows)
    write_json(out / RESULT, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, allow_nan=False), flush=True)


def experiment_pins(chemistry):
    original = trace.input_pins()
    reach = json.loads((REFS / '075-casmi2022-c34-formula-reachability-2026-11-30.json').read_bytes())
    known = reach['result']['refs']
    measured = known['arms']['measured']
    baseline = original['measured']
    if (reach['status'] != 'VERIFIED' or baseline['ref'] != ARCHIVE or measured['ref'] != ARCHIVE
            or measured['seal'] != baseline['seal'] or known['exposure_ref'] != original['exposure_ref']
            or known['eligible'] != original['eligible'] or chemistry != known['chemistry']):
        raise ValueError('The held cohort or verified historical C34 baseline has changed')
    blind_pins = dict(archive_ref=ARCHIVE, archive_seal=baseline['seal'], measured_query=baseline['query'],
                      join=original['join'], audit=original['audit'], pc=measured['pc'],
                      terminal=measured['terminal'], native_chemistry=chemistry)
    grade_pins = {k: known[k] for k in ('exposure_ref', 'exposure', 'eligible', 'stage_grade_ref', 'stage_rows')}
    return blind_pins, dict(grade_pins, blind=blind_pins)


def build(stage, output, package, ledger=None, seal=None):
    chemistry, assets, snippets, env, original = native_contract(package)
    blind_pins, grade_pins = experiment_pins(chemistry)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('MIRROR', 'ARCHIVE', 'JOIN', 'SEAL', 'OFFERS', 'LEDGER', 'RESULT', 'POLICY', 'BLIND_REF')}
    constants.update({k: getattr(panel, k) for k in ('CASES', 'ROSTER_PIN', 'BLIND_SEAL', 'BLIND_FILE', 'BLIND_PIN',
                                                     'QUERY_PIN', 'LABEL_REF', 'LABEL_FILE', 'LABEL_MANIFEST',
                                                     'LABEL_MANIFEST_PIN', 'LABEL_PIN', 'EXPOSURE_FILE')})
    constants['STAGE_ROWS'] = trace.ROWS
    shared = [functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
              *(getsource(fn) for fn in (checked_bytes, file_for, roster, identity_pin, write_json))]
    if stage == 'blind':
        constants.update(assets)
        procedures = [*(getsource(fn) for fn in (digest, mounted, checked)),
                      getsource(native_paths), getsource(measured_query), getsource(blind),
                      f'blind(inputs,out,{blind_pins!r},{snippets!r},{env!r})']
        owner, name, mounts, datasets, files = OWNER, SLUG, [MIRROR, ARCHIVE], original['dataset_sources'], [SEAL, OFFERS, LEDGER]
    else:
        if not ledger or not seal:
            raise ValueError('The detached grade requires the blind owner’s exact sealed membership ledger')
        artifact = json.loads(seal.read_bytes())
        raw = ledger.read_bytes()
        if (artifact['role'] != 'blind_offer_selection' or artifact['inputs'] != blind_pins
                or len(raw) != artifact['compressed_ledger_bytes'] or sha256(raw).hexdigest() != artifact['compressed_ledger_sha256']):
            raise ValueError('Mismatched exact blind ledger')
        procedures = [getsource(grade), f'grade(inputs,out,{grade_pins!r},{base64.b85encode(raw)!r},{base64.b85encode(seal.read_bytes())!r})']
        owner, name, mounts = SCORE_OWNER, SLUG + '-score', [ARCHIVE, panel.LABEL_REF, grade_pins['exposure_ref'], grade_pins['stage_grade_ref']]
        datasets, files = [common['WHEEL'] + '/1'], [RESULT]
    header = ('from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
              'from math import isfinite\nfrom pathlib import Path\nimport base64,json,os,subprocess,sys,zlib\n'
              'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n'
              'for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"): os.environ[key]="1"')
    source = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                            *shared, *procedures)) + '\n'
    if len(source.encode()) >= 900_000:
        raise ValueError('The sealed Kaggle script exceeds the source relay budget')
    compile(source, name, 'exec')
    meta = dict(id=f'{owner}/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], dataset_sources=datasets,
                kernel_sources=mounts, docker_image=original['docker_image'])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.py').write_text(source)
    (output / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=f"{meta['id']}/1", mounts=mounts, dataset_sources=datasets, outputs=files, pins=blind_pins,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(metadata).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    for key in ('output', 'package', 'ledger', 'seal'):
        parser.add_argument('--' + key, type=Path, required=key in ('output', 'package'))
    print(json.dumps(build(**vars(parser.parse_args()))))
