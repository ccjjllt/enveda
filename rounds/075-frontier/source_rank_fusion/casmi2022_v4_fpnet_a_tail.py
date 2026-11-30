"""Continue the sealed CASMI 2022 B ranking and measure an FPNet-A rank-two transposition."""

import argparse
import ast
import base64
from collections import Counter
import csv
from hashlib import file_digest, sha256
from inspect import getsource
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import re
from runpy import run_path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import zlib

import casmi2022_v4_blind_adapter as parent
import production_v80_dual_margin_fpnet_tail as production
from production import definition
from v4_pc_dual_margin_replay import packed_json


HERE = Path(__file__).resolve().parent
REF = 'jiyujia/enveda-075-casmi2022-v4-fpnet-tail'
VERSION = 2
HEAD_REF = 'jiyujia/enveda-075-casmi2022-v4-missing-ce/1'
HEAD_NOTEBOOK_SHA = '51fc50e4bf83e6d1fa5d2b92a9ffcdd789d162eea13df23745f8072909aa6d21'
SEAL = 'casmi2022_fpnet_tail_seal.json'
PREDICTIONS = 'casmi2022_fpnet_tail_predictions.json'
ASSETS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
KNOWLEDGE = 'dmitriigluzdov/casmi26-natural-product-knowledge-table/10'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_PIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
SOURCE_FILES = ('four_source_lists.json', 'pc_lists.json', 'vt_lists.json',
                'submission_before_vt.csv', 'e004_candidate_inputs.json',
                'final_top5_c41_provenance.json', 'pc_depth_sidecar_receipt.json', 'probe_core2.py')
STAGE_FILES = ('submission_before_vt.csv', 'submission_pre_e180x.csv',
               'submission_pre_npx.csv', 'submission_pre_uniq.csv',
               'submission_pre_aprior.csv', 'submission_pre_apex_extlib.csv')
RANK2_POLICY = 'same_head5_main_only_same_formula_native_cap24_direct_rank2_swap'


def file_pin(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def checked(path, pin):
    if file_pin(path) != pin:
        raise ValueError(f'Unexpected frozen bytes in {path.name}')
    return path


def mounted(inputs, name, ref, folder=None):
    slug = ref.split('/')[1]
    path, = {p.resolve() for p in inputs.rglob(name) if slug in p.parts
             and (folder is None or folder in p.parts)}
    return path


def read_slates(path, roster):
    reader = csv.DictReader(StringIO(path.read_text()))
    rows = list(reader)
    slates = {r['molecule_id']: r['smiles'].split(';') for r in rows}
    if (reader.fieldnames != ['molecule_id', 'smiles'] or len(rows) != len(slates)
            or list(slates) != roster or any(not valid_slate(row) for row in slates.values())):
        raise ValueError(f'Unexpected frozen slate file {path.name}')
    return slates


def valid_slate(literals):
    return isinstance(literals, list) and 1 <= len(literals) <= 25 and all(
        isinstance(s, str) and s and ';' not in s for s in literals)


def matches_pubchem_capture(ranked, raw):
    # C41 may reorder the raw C34 list. The physical request and novelty filter
    # use the untouched C34 capture, and the C41 archive retains its own order.
    if raw is None:
        return not ranked.get('pc', [])
    return (Counter(ranked.get('pc', [])) == Counter(raw['pc'])
            and ranked.get('target') == raw['target'])


def choose_native_rank2(head, v4, shortlist, main, pubchem, identify):
    """Compare original ranks 1–5 in the native shortlist and return a 1-based swap slot."""
    if head[:5] != v4[:5] or len(head) < 3:
        return False, 0
    keys = list(map(identify, shortlist))
    if None in keys or len(set(keys)) != len(keys):
        return False, 0
    ranks = {key: rank for rank, key in enumerate(keys)}
    neutral = formula(head[0])
    if neutral is None:
        return False, 0
    main_keys = set(map(identify, main))
    pubchem_keys = {identify(s) for group in pubchem for s in group}
    eligible = {}
    for slot, candidate in enumerate(head[:5], 1):
        key = identify(candidate)
        if key in ranks and key in main_keys and key not in pubchem_keys:
            rank = ranks[key]
            if formula(candidate) == formula(shortlist[rank]) == neutral:
                eligible[slot] = rank
    if 1 not in eligible or 2 not in eligible or len(eligible) < 3:
        return False, 0
    champion = min(eligible, key=eligible.get)
    return True, champion if champion >= 3 else 0


def read_parent(inputs, pin):
    source = checked(mounted(inputs, BLIND_SEAL, HEAD_REF), pin)
    seal = json.loads(source.read_bytes())
    if (seal['status'] != 'sealed' or seal['cases'] != CASES or seal['scans'] != CASES
            or seal['blind_manifest_sha256'] != BLIND_PIN or seal['query_sha256'] != QUERY_PIN
            or seal['roster_sha256'] != ROSTER_PIN or seal['no_labels'] is not True
            or seal['competition_submission'] is not False or seal['measured_ce'] != 0
            or seal['unknown_instrument'] != CASES):
        raise ValueError('The parent CASMI measured prediction did not fully seal')
    hashes = seal['hashes']
    for name, digest in hashes.items():
        checked(source.with_name(name), digest)
    archive = json.loads(source.with_name(PARENT_PREDICTIONS).read_bytes())
    roster = list(archive)
    execution, outer, c41, b = [json.loads(source.with_name(name).read_bytes()) for name in
                                ('v43_execution_receipt.json', 'execution_receipt.json',
                                 'v80_nofill_c41_production_receipt.json', 'v80_dual_margin_receipt.json')]
    if (len(roster) != CASES or roster != sorted(roster)
            or sha256(''.join(mid + '\n' for mid in roster).encode()).hexdigest() != ROSTER_PIN
            or sorted(execution['processed_ids']) != roster
            or execution['processed_test']['sha256'] != QUERY_PIN or execution['test']['sha256'] != QUERY_PIN
            or not execution['scoring_rerun'] or execution['main_errors'] or execution['placeholder_rows']
            or not outer['is_full_run'] or outer['processed_molecules'] != CASES
            or c41['status'] != 'applied' or c41['processed'] != CASES
            or c41['output_sha256'] != b['v4_sha256'] or b['v4_sha256'] != hashes['casmi2022_v4.csv']
            or b['submission_sha256'] != hashes['casmi2022_head.csv'] or b['status'] != seal['head_status']):
        raise ValueError('The B, C41 and engine receipts do not bind the same full run')
    v4, head = [read_slates(source.with_name(name), roster) for name in
                ('casmi2022_v4.csv', 'casmi2022_head.csv')]
    for mid in roster:
        row = archive[mid]
        if (row['v4'] != v4[mid] or row['head'] != head[mid] or type(row['guarded']) is not bool
                or len(head[mid]) != len(v4[mid])):
            raise ValueError(f'The CSVs and sealed parent rows disagree at {mid}')
    guarded = {mid for mid, row in archive.items() if row['guarded']}
    if len(guarded) != seal['actions']['guarded']:
        raise ValueError('Original library/APEX guard count disagrees')
    ready = (b['status'] == 'applied' and b['processed'] == CASES
             and b['lane_status'].keys() == {'ice', 'gl'}
             and set(b['lane_status'].values()) <= {'ok', 'budget'}
             and sum(b['actions'].values()) == CASES)
    stock_pins = b.get('stock_shadow_sha256_by_query', {})
    if (set(stock_pins) - guarded or any(not re.fullmatch('[a-f0-9]{64}', digest) for digest in stock_pins.values())
            or (not ready and (head != v4 or stock_pins))):
        raise ValueError('Invalid native B stock proof or fallback')
    return source.parent, archive, b, ready


def source_context(inputs, root, work, rows, b):
    blind = checked(mounted(inputs, BLIND_FILE, BLIND_REF), BLIND_PIN)
    query = checked(blind.with_name('test.parquet'), QUERY_PIN)
    manifest = json.loads(blind.read_bytes())
    if (manifest['labels_exported'] or manifest['outputs']['test.parquet']['sha256'] != QUERY_PIN
            or manifest['cases'] != CASES or manifest['cohort_roster_sha256'] != ROSTER_PIN):
        raise ValueError('Missing the exact separately mounted blind input')
    proofs = {name: file_pin(root / name) for name in SOURCE_FILES}
    branches, pc, vt, e004, provenance, sidecar = [
        json.loads((root / name).read_bytes()) for name in (
            'four_source_lists.json', 'pc_lists.json', 'vt_lists.json', 'e004_candidate_inputs.json',
            'final_top5_c41_provenance.json', 'pc_depth_sidecar_receipt.json')]
    stages = {name: read_slates(root / name, list(rows)) for name in STAGE_FILES if (root / name).is_file()}
    if (provenance['file_sha256'] != b['lane_sha256'] or sidecar['status'] != 'exported'
            or sidecar['stock_sha256'] != proofs['pc_lists.json'] or sidecar['original_limit'] != 25
            or sidecar['molecules'] != len(pc) or set(branches) != set(rows)
            or not pc.keys() <= rows.keys() or not vt.keys() <= rows.keys()):
        raise ValueError('Native sources and C34 fail the same-run provenance check')
    for mid, sources in branches.items():
        expected = dict(main=e004['base_tail'][mid][:25], prefusion=e004['prefusion'][mid],
                        engine2=e004['engine2'][mid].get('smiles', []),
                        pubchem=e004['pubchem'][mid].get('pc', []))
        if sources != expected or not matches_pubchem_capture(e004['pubchem'][mid], pc.get(mid)):
            raise ValueError(f'The two native source captures differ at {mid}')
    pool = checked(mounted(inputs, 'pool_meta.parquet', ASSETS, 'casmi26-v2-pool'), POOL_SHA)
    model = checked(mounted(inputs, 'fpnet_0.pt', ASSETS, 'casmi26-v3-models'), MODEL_SHA)
    code = model.parent / 'code'
    checked(pool.with_name('fp_bits.npy'), BITS_SHA)
    for name, digest in V3_HASHES.items():
        checked(code / 'casmi' / name, digest)
    for name in ('pc_lists.json', 'probe_core2.py'):
        (work / name).symlink_to(root / name)
    write_atomic(work / CONTEXT, dict(code=str(code), models=str(model.parent), pool=str(pool.parent),
                                      query=str(query), pc_sha256=proofs['pc_lists.json']))
    proofs.update({name: file_pin(root / name) for name in stages})
    return branches, pc, vt, provenance['library'], stages, proofs, pool


def replay_stock(inputs, root, work, pool, rows, stages, vt, library, stock_pins, missing):
    from rdkit import Chem
    import numpy as np

    prior = next((stages[name] for name in ('submission_pre_npx.csv', 'submission_pre_e180x.csv')
                  if name in stages), None)
    pre_apex = stages.get('submission_pre_apex_extlib.csv')
    if prior is None or pre_apex is None:
        return {}, dict(status='missing_original_stage')
    train, = {p.resolve() for p in inputs.rglob('train.parquet')
              if COMPETITION.lower() in {part.lower() for part in p.parts}}
    checked(train, TRAIN_PIN)
    natural = mounted(inputs, 'natural_products.parquet', KNOWLEDGE)
    tables = work / 'tables'
    tables.mkdir()
    for table in (pool, natural):
        (tables / table.name).symlink_to(table)
    expected_npx = json.loads((root / 'npx_audit.json').read_bytes())
    expected_ex = json.loads((root / 'e180x_audit.json').read_bytes())
    model, feats, natural_keys, observed_npx = npx_train(train, tables, deadline=monotonic() + MAX_SECONDS)
    tier_a, tier_b, observed_ex = ex_sets(train, tables)
    npx_keys = ('train', 'auc_holdout', 'np_examples', 'np_examples_median_p',
                'np_examples_share_p_gt_0_5', 'gate_ok', 'table_keys')
    ex_keys = ('e180', 'other', 'natural', 'tier_a', 'tier_b', 'tables')
    if (expected_npx.get('status') != 'applied' or expected_ex.get('status') != 'applied'
            or any(observed_npx[key] != expected_npx.get(key) for key in npx_keys)
            or any(observed_ex[key] != expected_ex.get(key) for key in ex_keys)):
        return {}, dict(status='training_diagnostics_differ')
    literals = sorted({s for mid in missing for s in prior[mid]})
    usable = [(s, value) for s in literals if (value := feats(s)) is not None]
    probabilities = dict(zip((s for s, _ in usable),
                             model.predict_proba(np.stack([value for _, value in usable]))[:, 1])) if usable else {}
    keyer = ex_keyer()
    recovered = {}
    use_b = expected_ex['use_tier_b']
    for mid in missing:
        prior_row, tower = prior[mid], stages['submission_before_vt.csv'][mid]
        keys = [keyer(s) for s in prior_row]
        if (mid not in vt or len(set(prior_row)) != len(prior_row)
                or ex_reorder(prior_row, keys, tier_a, tier_b, use_b) != tower):
            continue
        in_table = []
        for s in prior_row:
            try:
                mol = Chem.MolFromSmiles(s)
                in_table.append(bool(mol and Chem.MolToInchiKey(mol)[:14] in natural_keys))
            except (ValueError, RuntimeError):
                in_table.append(False)
        perm = npx_reorder(prior_row, [probabilities.get(s) for s in prior_row], in_table)
        by_literal = dict(zip(prior_row, keys, strict=True))
        stock = ex_reorder(perm, [by_literal[s] for s in perm], tier_a, tier_b, use_b)
        pre_uniq = stages.get('submission_pre_uniq.csv', {}).get(mid, stock)
        if library[mid] >= LIBRARY or pre_apex[mid][0] != pre_uniq[0]:
            try:
                stock = merge(stock, align_overlay(vt[mid], tower, stock), {**RULE, 'fill': [3, 8]})
            except (IndexError, KeyError, TypeError, ValueError, RuntimeError):
                continue
        if valid_slate(stock) and len(stock) == len(rows[mid]['head']) and sha256(packed_json(stock)).hexdigest() == stock_pins[mid]:
            recovered[mid] = stock
    return recovered, dict(status='compared', train_sha256=TRAIN_PIN, natural_products_sha256=file_pin(natural),
                           npx_diagnostics={k: observed_npx[k] for k in npx_keys},
                           e180_diagnostics={k: observed_ex[k] for k in ex_keys})


def score_shortlists(work, worker, requests):
    plan, result, script = (work / name for name in ('fpnet_requests.json', 'fpnet_shortlists.json', 'worker.py'))
    pin = write_atomic(plan, dict(context_sha256=file_pin(work / CONTEXT), query_sha256=QUERY_PIN, requests=requests))
    script.write_text(worker)
    subprocess.run([sys.executable, str(script), str(work), str(plan), str(result)], check=True,
                   cwd=work, timeout=MAX_SECONDS)
    response = json.loads(result.read_bytes())
    if (response['status'] != 'scored' or response['request_sha256'] != pin
            or response['lists'].keys() != requests.keys()):
        raise ValueError('FPNet-A did not bind every submitted request')
    return response


def predict(inputs, out, pin, worker):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    root, rows, b, ready = read_parent(inputs, pin)
    if any(inputs.rglob(LABEL_FILE)):
        raise ValueError('Held labels cannot be mounted in this prediction step')
    predictions = {}
    for mid, row in rows.items():
        head = row['head']
        keys = list(map(identify, head))
        if None in keys or len(set(keys)) != len(keys):
            raise ValueError(f'Invalid official identity in sealed B at {mid}')
        predictions[mid] = dict(v4=row['v4'], head=head, head_fpnet=head, guarded=row['guarded'],
                                stock_verified=False, stock=None, requested=False, added=[], native_shortlist=None,
                                head_rank2=head, rank2_comparable=False, rank2_slot=0,
                                failure='head_unavailable' if row['guarded'] and not ready else None)
    proofs, replay, stats = {}, {'status': 'not_needed'}, {}
    unavailable = [name for name in SOURCE_FILES if not (root / name).is_file()] if ready else []
    if unavailable:
        for record in predictions.values():
            if record['guarded']:
                record['failure'] = 'source_archive_incomplete'
        replay = dict(status='source_archive_incomplete', missing_artifacts=unavailable)
    with TemporaryDirectory(prefix='casmi2022-fpnet-tail-') as temp:
        work = Path(temp)
        if ready and not unavailable:
            branches, pc, vt, library, stages, proofs, pool = source_context(inputs, root, work, rows, b)
            stock_pins = b['stock_shadow_sha256_by_query']
            stocks, missing = {}, []
            for mid, record in predictions.items():
                if not record['guarded']:
                    continue
                strength = library.get(mid)
                if type(strength) not in (float, int) or not isfinite(strength) or strength >= LIBRARY:
                    raise ValueError(f'Archived production guard disagrees with library strength at {mid}')
                if mid not in stock_pins:
                    record['failure'] = 'missing_original_stock_digest'
                    continue
                for slate in [record['v4'], record['head'], *(stage[mid] for stage in stages.values())]:
                    if len(slate) == len(record['head']) and sha256(packed_json(slate)).hexdigest() == stock_pins[mid]:
                        stocks[mid] = slate
                        break
                if mid not in stocks:
                    missing.append(mid)
            direct = len(stocks)
            if missing:
                try:
                    extra, replay = replay_stock(inputs, root, work, pool, rows, stages, vt, library, stock_pins, missing)
                    stocks.update(extra)
                except (OSError, KeyError, TypeError, ValueError, RuntimeError, TimeoutError) as error:
                    replay = dict(status='reconstruction_abstained', detail=f'{type(error).__name__}: {str(error)[:220]}')
            replay.update(direct=direct, reconstructed=len(stocks) - direct, awaiting_reconstruction=len(missing))
            requests, blocked = {}, {}
            for mid, record in predictions.items():
                if not record['guarded'] or record['failure']:
                    continue
                old = stocks.get(mid)
                if old is None:
                    record['failure'] = 'stock_digest_not_reproduced'
                    continue
                record.update(stock_verified=True, stock=old)
                if len(record['head']) <= HEAD or mid not in pc:
                    record['failure'] = 'insufficient_tail_or_c34'
                    continue
                source = (*branches[mid].values(), record['head'], old, stages['submission_before_vt.csv'][mid],
                          pc[mid]['pc'], vt.get(mid, {}).get('smiles', []))
                target = pc[mid]['target']
                if (not all(isinstance(v, list) and all(isinstance(s, str) and s for s in v) for v in source)
                        or type(target) not in (int, float) or not isfinite(target) or target <= 0):
                    raise ValueError(f'Invalid original blocklist or target at {mid}')
                blocked[mid] = {identify(s) for group in source for s in group}
                requests[mid] = target
                record['requested'] = True
            response = None
            if requests:
                try:
                    response = score_shortlists(work, worker, requests)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    stats = dict(status='abstained', error=f'{type(error).__name__}: {str(error)[:170]}')
                    for mid in requests:
                        predictions[mid]['failure'] = 'fpnet_worker_failed'
            if response is not None:
                stats = {k: value for k, value in response.items() if k != 'lists'}
                stats['shortlists_sha256'] = sha256(packed_json(response['lists'])).hexdigest()
                for mid, shortlist in response['lists'].items():
                    record = predictions[mid]
                    if not isinstance(shortlist, list) or len(shortlist) > CAP or any(
                            not isinstance(s, str) or not s or ';' in s for s in shortlist):
                        raise ValueError(f'Invalid native shortlist at {mid}')
                    head = record['head']
                    added = novel_prefix(shortlist, blocked[mid], identify, len(head) - HEAD)
                    final = tail_order(head, added)
                    if (len(final) != len(head) or final[:HEAD] != head[:HEAD]
                            or len(set(map(identify, final))) != len(final)):
                        raise ValueError(f'The production tail changed a protected candidate at {mid}')
                    source = branches[mid]
                    comparable, slot = choose_native_rank2(head, record['v4'], shortlist, source['main'],
                                                           (source['pubchem'], pc[mid]['pc']), identify)
                    record.update(head_fpnet=final, added=added, native_shortlist=shortlist,
                                  head_rank2=rank2_order(head, slot), rank2_comparable=comparable, rank2_slot=slot)
    counts = dict(guarded=sum(r['guarded'] for r in predictions.values()),
                  stock_verified=sum(r['stock_verified'] for r in predictions.values()),
                  requested=sum(r['requested'] for r in predictions.values()),
                  changed=sum(bool(r['added']) for r in predictions.values()),
                  inserted=sum(len(r['added']) for r in predictions.values()),
                  shortlisted=sum(r['native_shortlist'] is not None for r in predictions.values()),
                  rank2_comparable=sum(r['rank2_comparable'] for r in predictions.values()),
                  rank2_swaps=sum(bool(r['rank2_slot']) for r in predictions.values()))
    digest = write_atomic(out / PREDICTIONS, predictions)
    seal = dict(status='sealed', cases=CASES, scans=CASES, competition_submission=False, no_labels=True,
                query_sha256=QUERY_PIN, roster_sha256=ROSTER_PIN, head_source_ref=HEAD_REF,
                head_source_seal_sha256=pin, head_source_notebook_sha256=HEAD_NOTEBOOK_SHA,
                predictions_sha256=digest, new_ice_gl_requests=0, head_protected=HEAD, head_ready=ready,
                counts=counts, source_artifacts_sha256=proofs, stock_reconstruction=replay, rank2_policy=RANK2_POLICY,
                worker=stats, assets=[ASSETS, KNOWLEDGE], missing_collision_energy=True,
                unknown_instrument=True, pretrained_checkpoint_exposure='unresolved')
    write_atomic(out / SEAL, seal)
    print(json.dumps({k: seal[k] for k in ('status', 'head_ready', 'counts', 'stock_reconstruction')}), flush=True)


def stock_source(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != HEAD_NOTEBOOK_SHA:
        raise ValueError('Stock reconstruction requires the exact completed CASMI source notebook')
    cells = json.loads(raw)['cells']
    parts = []
    for index, functions in (
        (21, {'npx_train', 'npx_featurizer', 'npx_reorder'}),
        (22, {'ex_sets', 'ex_keyer', 'ex_reorder'}),
    ):
        text = ''.join(cells[index]['source'])
        wanted = set(functions)
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                wanted.remove(node.name)
                parts.append(ast.get_source_segment(text, node))
            if index == 21 and isinstance(node, ast.Assign):
                line = ast.get_source_segment(text, node)
                if re.match(r'^_NPX_[A-Z0-9_]+\s*[,=]', line):
                    parts.append(line)
        if wanted:
            raise ValueError(f'Missing original stock helper definitions: {sorted(wanted)}')
    source = ''.join(cells[23]['source'])
    assignments = {node.targets[0].id: node.value for node in ast.parse(source).body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    rule = ast.literal_eval(assignments['VT_RULE'])
    cfg = {ast.literal_eval(key) for key in assignments['VT_CFG'].keys}
    if rule != {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1,
                'strat': 'notrestpos', 'cmp1': True} or {'NB', 'TAX'} & cfg:
        raise ValueError('The original VT merge policy changed')
    vt_core = base64.b64decode(ast.literal_eval(assignments['_VT_FILES'])['vt_core.py'], validate=True).decode()
    merge, = [node for node in ast.parse(vt_core).body if isinstance(node, ast.FunctionDef) and node.name == 'merge']
    parts.extend((ast.get_source_segment(vt_core, merge), f'RULE = {rule!r}'))
    result = '\n\n'.join(parts)
    compile(result, 'original_casmi_stock.py', 'exec')
    return result


def worker_source():
    names = ('CONTEXT', 'POOL_SHA', 'BITS_SHA', 'HELPER_SHA', 'MODEL_SHA', 'V3_HASHES',
             'POOL_ROWS', 'AUTHOR_PPM', 'NBITS', 'CAP', 'WORKERS')
    virtual = HERE.parent / 'virtual_np'
    code = '\n\n'.join((
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'from math import isfinite\nfrom pathlib import Path\nimport json,sys\nfrom time import monotonic\nfrom rdkit import Chem',
        '\n'.join(f'{name} = {getattr(production, name)!r}' for name in names),
        definition(virtual / 'generate.py', 'heavy_atoms'), definition(virtual / 'generate.py', 'normalize'),
        *(getsource(getattr(production, name)) for name in
          ('file_pin', 'write_atomic', 'initialize_tail_worker', 'rank_tail_window', 'worker')),
        'if __name__ == "__main__":\n    worker(*(Path(p) for p in sys.argv[1:]))\n',
    ))
    compile(code, 'production_fpnet_a_cpu_worker.py', 'exec')
    return code


def build(out, head_seal, head_notebook):
    if not re.fullmatch('[a-f0-9]{64}', head_seal):
        raise ValueError('Expected the confirmed SHA-256 of the parent CASMI /1 prediction seal')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in (
        'REF', 'HEAD_REF', 'HEAD_NOTEBOOK_SHA', 'SEAL', 'PREDICTIONS', 'ASSETS', 'KNOWLEDGE',
        'COMPETITION', 'TRAIN_PIN', 'SOURCE_FILES', 'STAGE_FILES', 'RANK2_POLICY')}
    constants.update({name: getattr(parent, name) for name in (
        'BLIND_SEAL', 'BLIND_PIN', 'BLIND_FILE', 'BLIND_REF', 'QUERY_PIN', 'ROSTER_PIN', 'CASES', 'LABEL_FILE')})
    constants.update(PARENT_PREDICTIONS=parent.PREDICTIONS)
    constants.update({name: getattr(production, name) for name in (
        'CONTEXT', 'POOL_SHA', 'BITS_SHA', 'MODEL_SHA', 'V3_HASHES', 'CAP', 'HEAD', 'LIBRARY', 'MAX_SECONDS')})
    worker = worker_source()
    reconstruction = stock_source(head_notebook)
    code = '\n\n'.join((
        'from collections import Counter\nimport csv\nfrom functools import lru_cache\n'
        'from hashlib import file_digest, sha256\nfrom io import StringIO\nimport json\n'
        'from math import isfinite\nfrom pathlib import Path\nimport re, subprocess, sys\n'
        'from tempfile import TemporaryDirectory\nfrom time import monotonic\ninputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        definition(HERE.parent / 'virtual_np/c39_request_cache.py', 'identity_function'),
        definition(HERE / 'npx_cascade.py', 'align_overlay'),
        *(definition(HERE / 'np60_main_fullwindow_transfer.py', name) for name in ('novel_prefix', 'tail_order')),
        definition(HERE / 'np60_v4_main_head_partitions.py', 'formula'),
        definition(HERE / 'class1_v4_pc_rank2.py', 'rank2_order'),
        *(getsource(f) for f in (packed_json, production.write_atomic, file_pin, checked, mounted, valid_slate,
                                 matches_pubchem_capture, choose_native_rank2, read_slates, read_parent,
                                 source_context, replay_stock, score_shortlists, predict)),
        reconstruction,
        f'predict(inputs, Path("/kaggle/working"), {head_seal!r}, {worker!r})\n',
    ))
    compile(code, REF, 'exec')
    sources = [HEAD_REF, parent.BLIND_REF]
    datasets = [ASSETS, KNOWLEDGE, f'{common["WHEEL"]}/1']
    metadata = dict(id=REF, title=REF.split('/')[1], code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False,
                    dataset_sources=datasets, competition_sources=[COMPETITION], kernel_sources=sources,
                    model_sources=[], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(status='packaged', ref=f'{REF}/{VERSION}', head_source_ref=HEAD_REF, head_source_seal_sha256=head_seal,
                runtime_sha256=file_pin(out / 'run.py'), metadata_sha256=file_pin(meta),
                worker_sha256=sha256(worker.encode()).hexdigest(), stock_code_sha256=sha256(reconstruction.encode()).hexdigest(),
                kernel_sources=sources, dataset_sources=datasets, competition_sources=[COMPETITION],
                outputs=[SEAL, PREDICTIONS], no_labels=True, competition_submission=False, private=True, gpu=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--head-seal', required=True)
    cli.add_argument('--head-notebook', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
