"""Grade immutable NP60 lists written before the GPU run failed to write its receipt."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
import lzma
from pathlib import Path


PREDICTOR = 'ccjjllt/enveda-075-np60-b-fpnet-mask-1129t/1'
SLUG = 'enveda-075-np60-b-fpnet-recover-grade'
ORIGINAL_GRADER = '8d44c4b47dec7b6675d16243c021f2a168dbb6a6b08571ba7a6ad32fa9bbc148'
ORIGINAL_METADATA = 'b2e7944e25fe964aecd4227209a17c071311046bf152c9b774bbc7f4b9ac00ad'
PREDICTOR_SHA = '84abfdc28804420bcd470dad5dafc4c11b82ed9d4361c2a7a6b935bd98f0799c'


def verify_stage_lists(lists, roster, guarded, identify):
    check(all(list(order) == roster for order in lists.values()), 'Recovered stages have distinct query order')
    counts = Counter()
    for mid in roster:
        old, head, final = (lists[stage][mid] for stage in STAGES)
        check(len(old) == len(head) == len(final) and head[:20] == final[:20], 'Changed candidate budget or protected prefix')
        if old != head:
            moved = [i for i, (a, b) in enumerate(zip(old, head, strict=True)) if a != b]
            check(mid in guarded and len(moved) == 2 and moved[0] == 0 and moved[1] in range(1, 5)
                  and old[0] == head[moved[1]] and old[moved[1]] == head[0], 'Invalid recovered B transposition')
            counts['head_rows'] += 1
        if head != final:
            before, after = [list(map(identify, order)) for order in (head, final)]
            additions = set(after) - set(before)
            n = len(additions)
            check(mid in guarded and None not in after and len(set(after)) == len(after) and n > 0
                  and additions == set(after[20:20 + n]) and after[20 + n:] == before[20:len(before) - n],
                  'Invalid recovered FPNet-A tail insertion')
            counts.update(tail_rows=1, tail_insertions=n)
    return dict(head_rows=counts['head_rows'], tail_rows=counts['tail_rows'], tail_insertions=counts['tail_insertions'])


def unpack_archive(work, payload):
    raw = lzma.decompress(base64.b64decode(payload, validate=True))
    offset = 0
    for name, pin in sorted(RECOVERY['files'].items()):
        end = offset + pin['bytes']
        data = raw[offset:end]
        check(len(data) == pin['bytes'] and digest(data) == pin['sha256'], f'Embedded archive digest differs for {name}')
        (work / name).write_bytes(data)
        offset = end
    check(offset == len(raw), 'Unexpected bytes after the sealed archive')


def run_recovered(label_bytes, work):
    import pandas as pd
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    check(not (work / RECEIPT).exists(), 'This recovery is specific to the absent final runtime receipt')
    data = {name: checked(work, name, record['sha256']) for name, record in RECOVERY['files'].items()}
    check(all(len(data[name]) == record['bytes'] for name, record in RECOVERY['files'].items()),
          'Recovered file sizes differ from the immutable output inventory')
    json_names = ('execution_receipt', 'v43_execution_receipt', 'e004_verification', 'four_reference_audit',
                  'four_inner_reference', 'apex_extlib_audit', 'v80_nofill_c41_production_receipt',
                  'v80_dual_margin_receipt', 'v80_fpnet_a_tail_receipt', 'npx_audit', 'e180x_audit', 'np60_vt_receipt')
    run, engine, physical, train, external, apex, c41, b, tail, npx, e180x, vt = (
        json.loads(data[name + '.json']) for name in json_names)
    roster = list(read_slates(data['np60_shared_pre_npx.csv'], 'np60_shared_pre_npx.csv'))
    check(run['is_full_run'] and run['processed_molecules'] == 60 and engine['scoring_rerun']
          and engine['main_errors'] == engine['placeholder_rows'] == 0
          and set(engine['processed_ids']) == set(roster) and len(engine['processed_ids']) == 60
          and engine['test']['sha256'] == engine['processed_test']['sha256'] == PINS['query_sha256']
          and physical['main_rdkit'] == '2026.03.3' and physical['gpu'].splitlines() == ['Tesla T4'] * 2
          and (train, external, apex) == tuple(PINS[k] for k in ('train_reference', 'external_reference', 'apex_source_audit')),
          'The exact T4x2 blind acquisition, complete roster or exclusion proof differs')
    arms = {scope: {stage: f'np60_{scope}_{stage}.csv' for stage in STAGES} for scope in (CONTROL, SENSITIVITY)}
    lists = {scope: {stage: read_slates(data[name], name) for stage, name in names.items()} for scope, names in arms.items()}
    controls = [data[name] for name in arms[CONTROL].values()]
    control_pin = digest(controls[0])
    check(all(value == data['submission.csv'] for value in controls) and c41['status'] == 'applied'
          and npx['status'] == e180x['status'] == 'applied' and npx['weak_no_apex'] == 0
          and npx['molecules'] == e180x['molecules'] == vt['queries'] == c41['rows'] == c41['processed'] == 60
          and not vt['failures'] and b['status'] == 'kept_v4' and tail['status'] == 'kept_B'
          and tail['head_protected'] == 20 and tail['new_ice_gl_requests'] == 0 and tail['replaced_rows'] == 0
          and c41['output_sha256'] == b['v4_sha256'] == b['submission_sha256']
          == tail['input_sha256'] == tail['output_sha256'] == control_pin,
          'Production fallback does not bind the three identical archived controls')
    log_c41, log_b = RECOVERY['sensitivity_c41'], RECOVERY['sensitivity_head']
    sensitivity = arms[SENSITIVITY]
    check(log_c41['status'] == log_b['status'] == 'applied' and log_c41['rows'] == log_b['processed'] == 60
          and log_b['new_model_requests'] == 0
          and log_c41['output_sha256'] == log_b['v4_sha256'] == digest(data[sensitivity['v4']])
          and log_b['submission_sha256'] == digest(data[sensitivity['B']]), 'Live sensitivity rank snapshots disagree with the GPU log')
    guarded = v4_guard_from_work(work, lists[CONTROL]['v4'], dict.fromkeys(roster, False))
    check(len(guarded) == RECOVERY['sensitivity_guarded'], 'Recomputed original eligibility differs from GPU log')
    for mid in set(roster) - guarded:
        check(all(lists[CONTROL][stage][mid] == lists[SENSITIVITY][stage][mid] for stage in STAGES),
              'A source-exclusion sensitivity row escaped original protection')
    counts = {scope: verify_stage_lists(slates, roster, guarded if scope == SENSITIVITY else frozenset(), identify)
              for scope, slates in lists.items()}
    check(counts[SENSITIVITY]['head_rows'] == log_b['actions']['swapped']
          and counts[SENSITIVITY]['tail_rows'] == RECOVERY['sensitivity_tail_applied_rows'],
          'Recomputed sensitivity action counts differ from GPU log')
    slates = {f'{prefix}_{stage}': lists[scope][stage] for prefix, scope in (('control', CONTROL), ('sensitivity', SENSITIVITY))
              for stage in STAGES}
    comparisons = dict(sensitivity_vs_control_v4=('control_v4', 'sensitivity_v4'),
                       sensitivity_B_vs_v4=('sensitivity_v4', 'sensitivity_B'),
                       sensitivity_fpnet_a_vs_B=('sensitivity_B', 'sensitivity_B_fpnet_a'),
                       sensitivity_combined_vs_v4=('sensitivity_v4', 'sensitivity_B_fpnet_a'),
                       sensitivity_vs_control_final=('control_B_fpnet_a', 'sensitivity_B_fpnet_a'))
    check(digest(label_bytes) == LABEL_PIN, 'Independent NP60 label bytes differ')
    labels = pd.read_parquet(BytesIO(label_bytes), columns=['molecule_id', 'truth_smiles', 'truth_key', 'source', 'scaffold'])
    check(len(labels) == 60 and labels.molecule_id.is_unique and labels.truth_key.is_unique
          and set(labels.molecule_id) == set(roster) and not labels.isna().to_numpy().any(), 'Independent score roster differs')
    keyed = labels.set_index('molecule_id')
    rows = []
    for mid in roster:
        label = keyed.loc[mid]
        truth = identify(label['truth_smiles'])
        check(truth and truth[0] == label['truth_key'], 'Archived truth normalization differs')
        ranks = {stage: next((i for i, candidate in enumerate(order[mid], 1) if identify(candidate) == truth), 0)
                 for stage, order in slates.items()}
        rows.append(dict(molecule_id=mid, source=label['source'], scaffold=label['scaffold'],
                         sensitivity_guarded=mid in guarded, **ranks))
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    score = dict(status='scored', scope='Recovered exact terminal GPU output archive, independently graded on CPU',
                 predictor=PREDICTOR, predictor_notebook_sha256=PREDICTOR_PIN, predictor_status=RECOVERY['terminal'],
                 predictor_error=RECOVERY['terminal_error'], predictor_receipt_sha256=None,
                 recovery_evidence_sha256=RECOVERY_SHA, snapshot_sha256={n: digest(data[n]) for names in arms.values() for n in names.values()},
                 labels_sha256=LABEL_PIN, rows_sha256=digest(table.read_bytes()), metric_rdkit=rdBase.rdkitVersion,
                 cases=len(rows), candidate_budget=25, competition_submission=False,
                 pretrained_checkpoint_exposure='unresolved', actions=counts, sensitivity_guarded=len(guarded),
                 overall=metric_summary(rows, slates, comparisons),
                 by_source={source: metric_summary([r for r in rows if r['source'] == source], slates, comparisons)
                            for source in sorted({r['source'] for r in rows})})
    write_json(out / RESULT, score)
    print(json.dumps(score['overall'], allow_nan=False), flush=True)


def build(out, evidence, original, recovered):
    raw = evidence.read_bytes()
    archive = json.loads(raw)
    if (archive['ref'] != PREDICTOR or archive['prediction_notebook_sha256'] != PREDICTOR_SHA
            or archive['terminal'] != 'ERROR' or archive['terminal_error_type'] != 'AttributeError'
            or 'monotonic' not in archive['terminal_error'] or archive['exact_source_cells'] <= 0):
        raise ValueError('The exact pre-receipt failure is required')
    files = []
    for name, pin in sorted(archive['files'].items()):
        if Path(name).name != name or name == 'np60_b_fpnet_masked_replay_receipt.json':
            raise ValueError(f'Unexpected archive path {name}')
        data = (recovered / name).read_bytes()
        if len(data) != pin['bytes'] or sha256(data).hexdigest() != pin['sha256']:
            raise ValueError(f'Downloaded archive digest differs for {name}')
        files.append(data)
    notebook = (recovered / '__notebook__.ipynb').read_bytes()
    if archive['executed_notebook'] != dict(sha256=sha256(notebook).hexdigest(), bytes=len(notebook)):
        raise ValueError('The executed source proof differs')
    payload = base64.b64encode(lzma.compress(b''.join(files)))

    old = (original / 'run.py').read_bytes()
    meta_raw = (original / 'kernel-metadata.json').read_bytes()
    if sha256(old).hexdigest() != ORIGINAL_GRADER or sha256(meta_raw).hexdigest() != ORIGINAL_METADATA:
        raise ValueError('The original independent label scope changed')
    source = old.decode()
    tree = ast.parse(source)
    metric = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'metric_summary')
    call = tree.body[-1]
    if not isinstance(call, ast.Expr) or not isinstance(call.value, ast.Call) or call.value.func.id != 'run':
        raise ValueError('The independent label invocation changed')
    prior = source[:source.index('def verify_lane(')]
    invoke = ast.get_source_segment(source, call.value.args[0])
    bundle = '\n\n'.join(('import lzma\nfrom tempfile import TemporaryDirectory', prior,
                          f'RECOVERY = {archive!r}\nRECOVERY_SHA = {sha256(raw).hexdigest()!r}',
                          ast.get_source_segment(source, metric), getsource(verify_stage_lists),
                          getsource(unpack_archive), getsource(run_recovered),
                          'with TemporaryDirectory(prefix="np60-recovered-") as archive_path:\n'
                          f'    work = Path(archive_path)\n    unpack_archive(work, {payload!r})\n'
                          f'    run_recovered({invoke}, work)\n'))
    bundle_bytes = bundle.encode()
    if len(bundle_bytes) >= 1_000_000:
        raise ValueError('The sealed score script exceeds the Kaggle source limit')
    compile(bundle, SLUG, 'exec')
    meta = json.loads(meta_raw)
    if meta['kernel_sources'] != [PREDICTOR] or meta['competition_sources'] or meta['enable_internet'] or meta['enable_gpu']:
        raise ValueError('Expected the original private offline score inputs')
    meta.update(id=f'ccjjllt/{SLUG}', title=SLUG, kernel_sources=[])
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_bytes(bundle_bytes)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    result = dict(ref=meta['id'] + '/2', mounts=meta['kernel_sources'], outputs=['np60_b_fpnet_masked_gpu_score.json',
                  'np60_b_fpnet_masked_gpu_score_rows.csv'], runtime_sha256=sha256(bundle_bytes).hexdigest(),
                  runtime_bytes=len(bundle_bytes), archive_files=len(files),
                  metadata_sha256=sha256(metadata).hexdigest(), recovery_evidence_sha256=sha256(raw).hexdigest())
    (out / 'recovery_grade_stage.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'evidence', 'original', 'recovered'):
        parser.add_argument('--' + name, required=True, type=Path)
    build(**vars(parser.parse_args()))
