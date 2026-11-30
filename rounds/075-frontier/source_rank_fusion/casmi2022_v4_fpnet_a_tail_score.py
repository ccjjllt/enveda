"""Grade the CASMI 2022 FPNet-A tail and rank-two arms on the separate holdout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v4_blind_adapter as parent
from casmi2022_v4_fpnet_a_tail import RANK2_POLICY, REF, VERSION
from production import definition
from production_v80_dual_margin_fpnet_tail import CAP, LIBRARY


HERE = Path(__file__).resolve().parent
PREDICT_REF = f'{REF}/{VERSION}'
HEAD_REF = f'jiyujia/{parent.SLUG}/1'
EXPOSURE_REF = 'jiyujia/enveda-075-casmi2022-holdout-exposure/3'
EXPOSURE_PIN = '04949b3b7e2aaf36e890c3c3c2edff11f5091f17a62072dd2a82102bba27ed68'
ELIGIBLE_PIN = 'e4e1eced0999ad7b884a7e40ec89773ce4d8824fc65f2c1e0ae4a4b2b2b1544a'
HELD_CASES = 42
HEAD = 20
SEAL = 'casmi2022_fpnet_tail_seal.json'
TAIL_PREDICTIONS = 'casmi2022_fpnet_tail_predictions.json'
RESULT = 'casmi2022_fpnet_tail_score.json'
ROWS = 'casmi2022_fpnet_tail_ranks.csv'
SLUG = 'enveda-075-casmi2022-v4-fpnet-tail-score'
ARMS = ('v4', 'head', 'head_fpnet', 'head_rank2')
HEAD_RECEIPT = 'v80_dual_margin_receipt.json'
SOURCE_EXCLUSIONS = ('four_source_lists.json', 'pc_lists.json', 'vt_lists.json', 'submission_before_vt.csv',
                     'e004_candidate_inputs.json', 'final_top5_c41_provenance.json', 'pc_depth_sidecar_receipt.json')


def mounted(inputs, ref, name):
    path, = {p.resolve() for p in inputs.rglob(name) if ref.split('/')[1] in p.parts}
    return path


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'The frozen bytes differ for {path.name}')
    return raw


def candidate_literals(values):
    return isinstance(values, list) and all(isinstance(s, str) and s and ';' not in s for s in values)


def validate_predictions(predictions, original, shadows, head_ready, source_exclusions, identify):
    if len(predictions) != CASES or list(predictions) != list(original):
        raise ValueError('Continuation and frozen B outputs have different ordered query rosters')
    counts = Counter(dict(guarded=0, stock_verified=0, requested=0, changed=0, inserted=0,
                          shortlisted=0, rank2_comparable=0, rank2_swaps=0))
    orders = {}
    for mid, row in predictions.items():
        frozen = original[mid]
        if (any(row[k] != frozen[k] for k in ('v4', 'head', 'guarded'))
                or any(type(row[k]) is not bool for k in ('guarded', 'stock_verified', 'requested', 'rank2_comparable'))
                or type(row['rank2_slot']) is not int
                or (row['failure'] is not None and not isinstance(row['failure'], str))):
            raise ValueError(f'Different B baseline or invalid continuation flags at {mid}')
        v4, b, augmented, rank2 = (row[arm] for arm in ARMS)
        if (not all(candidate_literals(values) for values in (v4, b, augmented, rank2))
                or not 1 <= len(v4) == len(b) == len(augmented) == len(rank2) <= 25 or augmented[:HEAD] != b[:HEAD]):
            raise ValueError(f'Continuation changed the frozen size or protected positions at {mid}')
        keys = {arm: [identify(s) for s in row[arm]] for arm in ARMS}
        if any(None in items or len(set(items)) != len(items) for items in keys.values()):
            raise ValueError(f'Invalid or repeated official candidate identity at {mid}')
        if set(keys['v4']) != set(keys['head']):
            raise ValueError(f'Frozen B changed the v4 candidate set at {mid}')

        proven, requested = row['stock_verified'], row['requested']
        stock = row.get('stock')
        if proven:
            if (not head_ready or not row['guarded'] or not candidate_literals(stock) or len(stock) != len(b)
                    or sha256(packed_json(stock)).hexdigest() != shadows.get(mid)):
                raise ValueError(f'Author-stock row fails the original B digest at {mid}')
        elif stock is not None:
            raise ValueError(f'Unexpected author-stock list on an unverified query at {mid}')
        if requested and (not proven or len(b) <= HEAD):
            raise ValueError(f'Unproved or ineligible FPNet-A request at {mid}')
        added = row['added']
        if not candidate_literals(added) or len(added) > max(0, len(b) - HEAD) or tail_order(b, added) != augmented:
            raise ValueError(f'Invalid protected tail permutation at {mid}')
        shortlist = row['native_shortlist']
        comparable, slot = False, 0
        if shortlist is not None:
            if (not requested or row['failure'] is not None or not candidate_literals(shortlist)
                    or len(shortlist) > CAP):
                raise ValueError(f'Invalid shortlisted row outside a successful request at {mid}')
            branches, pc, vt, before_vt, e004, library = source_exclusions
            original_lists = branches[mid]
            expected = dict(main=e004['base_tail'][mid][:25], prefusion=e004['prefusion'][mid],
                            engine2=e004['engine2'][mid].get('smiles', []),
                            pubchem=e004['pubchem'][mid].get('pc', []))
            strength = library[mid]
            if (original_lists != expected or not matches_pubchem_capture(e004['pubchem'][mid], pc[mid])
                    or type(strength) not in (int, float) or not isfinite(strength) or strength >= LIBRARY):
                raise ValueError(f'Archived native source or weak-library guard changed at {mid}')
            blocked = (*original_lists.values(), pc[mid]['pc'], vt.get(mid, {}).get('smiles', []), before_vt[mid],
                       b, stock)
            if any(not candidate_literals(values) for values in blocked):
                raise ValueError(f'Invalid original candidate source at {mid}')
            blocked_keys = {identify(s) for values in blocked for s in values}
            if added != novel_prefix(shortlist, blocked_keys, identify, len(b) - HEAD):
                raise ValueError(f'FPNet-A additions do not reproduce the original novelty filter at {mid}')
            comparable, slot = choose_native_rank2(b, v4, shortlist, original_lists['main'],
                                                   (expected['pubchem'], pc[mid]['pc']), identify)
        elif added or (requested and row['failure'] is None):
            raise ValueError(f'FPNet-A shortlist is missing for a successful request at {mid}')
        if (row['rank2_comparable'] != comparable or row['rank2_slot'] != slot or rank2 != rank2_order(b, slot)):
            raise ValueError(f'Rank-two transposition does not reproduce archived source and shortlist ranks at {mid}')

        counts.update(guarded=int(row['guarded']), stock_verified=int(proven), requested=int(requested),
                      changed=int(bool(added)), inserted=len(added), shortlisted=int(shortlist is not None),
                      rank2_comparable=int(comparable), rank2_swaps=int(bool(slot)))
        orders[mid] = keys
    return orders, dict(counts)


def cohort_metrics(rows):
    if not rows:
        return None
    metrics, contrasts = {}, {}
    for arm in ARMS:
        ranks = [row[arm] for row in rows]
        metrics[arm] = dict(mrr25=fsum(1 / rank for rank in ranks if rank) / len(ranks),
                            top1=ranks.count(1), top5=sum(0 < rank <= 5 for rank in ranks),
                            top25=sum(rank > 0 for rank in ranks))
    for before, after in (('v4', 'head'), ('head', 'head_fpnet'), ('v4', 'head_fpnet'), ('head', 'head_rank2')):
        differences = [dict(row, paired_delta_rr=(1 / row[after] if row[after] else 0.)
                            - (1 / row[before] if row[before] else 0.)) for row in rows]
        cutoffs = {k: dict(gained=sum(0 < row[after] <= k and not 0 < row[before] <= k for row in rows),
                           lost=sum(0 < row[before] <= k and not 0 < row[after] <= k for row in rows))
                   for k in (1, 2, 5, 20, 25)}
        contrasts[f'{after}_vs_{before}'] = dict(delta_mrr25=fsum(r['paired_delta_rr'] for r in differences) / len(rows),
                                                  paired_scaffold=paired_scaffold_interval(differences, 'paired'),
                                                  improved=sum(r['paired_delta_rr'] > 0 for r in differences),
                                                  worsened=sum(r['paired_delta_rr'] < 0 for r in differences),
                                                  cutoffs=cutoffs)
    return dict(cases=len(rows), metrics=metrics, contrasts=contrasts)


def score(inputs, out, input_seal, head_seal):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    seal_path = mounted(inputs, PREDICT_REF, SEAL)
    seal = json.loads(checked(seal_path, input_seal))
    fields = dict(status='sealed', cases=CASES, scans=CASES, competition_submission=False, no_labels=True,
                  query_sha256=QUERY_PIN, roster_sha256=ROSTER_PIN, head_source_ref=HEAD_REF,
                  head_source_seal_sha256=head_seal, new_ice_gl_requests=0, head_protected=HEAD, rank2_policy=RANK2_POLICY)
    if any(seal.get(key) != value for key, value in fields.items()) or type(seal.get('head_ready')) is not bool:
        raise ValueError('Expected the exact complete CASMI continuation seal and source scope')
    head_path = mounted(inputs, HEAD_REF, BLIND_SEAL)
    head_manifest = json.loads(checked(head_path, head_seal))
    original = json.loads(checked(head_path.with_name(PREDICTIONS), head_manifest['hashes'][PREDICTIONS]))
    receipt = json.loads(checked(head_path.with_name(HEAD_RECEIPT), head_manifest['hashes'][HEAD_RECEIPT]))
    lane_status = receipt.get('lane_status', {})
    head_applied = (receipt['status'] == 'applied' and receipt.get('processed') == CASES
                    and sum(receipt.get('actions', {}).values()) == CASES
                    and set(lane_status) == {'ice', 'gl'}
                    and all(value in ('ok', 'budget') for value in lane_status.values()))
    if seal['head_ready'] != head_applied:
        raise ValueError('Continuation readiness disagrees with the verified frozen B phase')
    predictions = json.loads(checked(seal_path.with_name(TAIL_PREDICTIONS), seal['predictions_sha256']))
    source_exclusions = None
    shortlists = {mid: row['native_shortlist'] for mid, row in predictions.items() if row['native_shortlist'] is not None}
    worker = seal['worker']
    if shortlists:
        if (worker.get('status') != 'scored' or set(shortlists) != {mid for mid, r in predictions.items() if r['requested']}
                or sha256(packed_json(shortlists)).hexdigest() != worker['shortlists_sha256']
                or sum(map(len, shortlists.values())) != worker['opaque_coverage']['shortlist_members']):
            raise ValueError('The preserved row shortlists do not match the one native FPNet-A worker run')
        proofs = seal['source_artifacts_sha256']
        branches, pc, vt, before_vt, e004, provenance, sidecar = [
            checked(head_path.with_name(name), proofs[name]) for name in SOURCE_EXCLUSIONS]
        branches, pc, vt, e004, provenance, sidecar = map(json.loads, (branches, pc, vt, e004, provenance, sidecar))
        if (set(branches) != set(original) or not pc.keys() <= original.keys() or not vt.keys() <= original.keys()
                or provenance['file_sha256'] != receipt['lane_sha256'] or sidecar['status'] != 'exported'
                or sidecar['stock_sha256'] != proofs['pc_lists.json'] or sidecar['original_limit'] != 25
                or sidecar['molecules'] != len(pc)):
            raise ValueError('Independent score does not bind same-run Main, PubChem and C34 captures')
        source_exclusions = (branches, pc, vt, submission_slates(before_vt), e004, provenance['library'])
    elif worker.get('status') == 'scored':
        raise ValueError('A scored native worker must provide the exact requested shortlist rows')
    orders, counts = validate_predictions(predictions, original, receipt.get('stock_shadow_sha256_by_query', {}),
                                          seal['head_ready'], source_exclusions, identify)
    if any(type(seal['counts'].get(k)) is not int or seal['counts'][k] != v for k, v in counts.items()):
        raise ValueError('Sealed coverage totals disagree with the independently checked full roster')

    # Reuse the original score path to reconcile the full parent round and the exact exposure/label join.
    with TemporaryDirectory(prefix='casmi2022-parent-score-') as temporary:
        folder = Path(temporary)
        grade_holdout(inputs, folder, HEAD_REF, head_seal, EXPOSURE_REF, EXPOSURE_PIN)
        parent_score = json.loads((folder / SCORE_FILE).read_bytes())
        parent_ranks = list(csv.DictReader(io.StringIO((folder / RANKS_FILE).read_text())))
    if (parent_score['cases'] != HELD_CASES or parent_score['eligible_ids_sha256'] != ELIGIBLE_PIN
            or len(parent_ranks) != HELD_CASES):
        raise ValueError('Parent scoring does not reconcile the exact 42 queries')

    labels_path = mounted(inputs, LABEL_REF, LABEL_MANIFEST).with_name(LABEL_FILE)
    labels = {row['molecule_id']: row['truth_smiles']
              for row in csv.DictReader(io.StringIO(checked(labels_path, LABEL_PIN).decode()))}
    tautomer = rdMolStandardize.TautomerEnumerator()
    rows = []
    for frozen in parent_ranks:
        mid = frozen['molecule_id']
        truth = identify(labels[mid])
        slate = predictions[mid]
        ranks = {arm: (keys.index(truth) + 1 if truth in keys else 0) for arm, keys in orders[mid].items()}
        if any(ranks[arm] != int(frozen[arm]) for arm in ('v4', 'head') if arm in frozen):
            raise ValueError(f'The original scorer disagrees with the frozen baseline ranks at {mid}')
        mol = Chem.MolFromSmiles(labels[mid])
        Chem.RemoveStereochemistry(mol)
        cores = generic_cores(mol) | generic_cores(tautomer.Canonicalize(mol))
        if not cores:
            raise ValueError(f'No generic scaffold for an independently eligible label at {mid}')
        scaffold = sha256(min(cores, key=lambda core: (len(core), core)).encode()).hexdigest()
        rows.append(dict(molecule_id=mid, scaffold=scaffold, **ranks, guarded=slate['guarded'],
                         stock_verified=slate['stock_verified'], requested=slate['requested'],
                         changed=bool(slate['added']), inserted=len(slate['added']), failure=slate['failure'],
                         shortlisted=slate['native_shortlist'] is not None, rank2_comparable=slate['rank2_comparable'],
                         rank2_swaps=bool(slate['rank2_slot']), rank2_slot=slate['rank2_slot']))

    table = out / ROWS
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    held_counts = {key: sum(row[key] for row in rows) for key in counts}
    result = dict(status='scored', cases=len(rows), input_cases=CASES, competition_submission=False,
                  prediction_ref=PREDICT_REF, prediction_seal_sha256=input_seal, head_ref=HEAD_REF,
                  head_seal_sha256=head_seal, exposure_ref=EXPOSURE_REF, exposure_sha256=EXPOSURE_PIN,
                  eligible_ids_sha256=ELIGIBLE_PIN, labels_ref=LABEL_REF, rows_sha256=sha256(table.read_bytes()).hexdigest(),
                  head_ready=seal['head_ready'], head_phase_complete=parent_score['head_phase_complete'],
                  full_coverage=counts, held_coverage=held_counts, rank2_policy=RANK2_POLICY,
                  held_failures=dict(Counter(row['failure'] for row in rows if row['failure'])),
                  cohorts=dict(all=cohort_metrics(rows),
                               exact_requested=cohort_metrics([r for r in rows if r['requested']]),
                               exact_completed=cohort_metrics([r for r in rows if r['requested'] and not r['failure']]),
                               rank2_comparable=cohort_metrics([r for r in rows if r['rank2_comparable']])))
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=result['status'], held_coverage=held_counts,
                          metrics=result['cohorts']['all']['metrics']), allow_nan=False), flush=True)


def build(out, input_seal, head_seal):
    if any(not re.fullmatch('[a-f0-9]{64}', pin) for pin in (input_seal, head_seal)):
        raise ValueError('Require the exact SHA-256 seals for both blind prediction stages')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    local_constants = ('PREDICT_REF', 'HEAD_REF', 'EXPOSURE_REF', 'EXPOSURE_PIN', 'ELIGIBLE_PIN', 'HELD_CASES',
                       'HEAD', 'SEAL', 'TAIL_PREDICTIONS', 'RESULT', 'ROWS', 'ARMS', 'HEAD_RECEIPT',
                       'SOURCE_EXCLUSIONS', 'RANK2_POLICY', 'CAP', 'LIBRARY')
    parent_constants = ('BLIND_SEAL', 'BLIND_PIN', 'BLIND_REF', 'CASES', 'QUERY_PIN', 'ROSTER_PIN', 'PREDICTIONS',
                        'LABEL_REF', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE', 'LABEL_PIN',
                        'EXPOSURE_FILE', 'SCORE_FILE', 'RANKS_FILE')
    constants = {key: globals()[key] for key in local_constants}
    constants.update({key: getattr(parent, key) for key in parent_constants})
    runtime = '\n\n'.join((
        'import csv, io, json, random, subprocess, sys\nfrom collections import Counter, defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import sha256\nfrom math import fsum, isfinite\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\ninputs = Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key} = {value!r}' for key, value in constants.items()),
        definition(HERE.parent / 'virtual_np/c39_request_cache.py', 'identity_function'),
        definition(HERE.parent / 'four_arm/retrieval_pilot_score.py', 'paired_scaffold_interval'),
        definition(HERE / 'casmi2022_holdout_exposure.py', 'generic_cores'),
        definition(HERE / 'v4_pc_dual_margin_replay.py', 'packed_json'),
        *(definition(HERE / 'np60_main_fullwindow_transfer.py', key) for key in ('novel_prefix', 'tail_order')),
        definition(HERE / 'np60_v4_main_head_partitions.py', 'formula'),
        definition(HERE / 'class1_v4_pc_rank2.py', 'rank2_order'),
        *(definition(HERE / 'casmi2022_v4_fpnet_a_tail.py', key)
          for key in ('matches_pubchem_capture', 'choose_native_rank2')),
        definition(HERE / 'v80_depth_apply.py', 'submission_slates'),
        definition(HERE / 'casmi2022_v4_blind_adapter.py', 'grade_holdout'),
        *(definition(Path(__file__), key) for key in ('mounted', 'checked', 'candidate_literals',
                                                     'validate_predictions', 'cohort_metrics', 'score')),
        f'score(inputs, Path("/kaggle/working"), {input_seal!r}, {head_seal!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    mounts = [PREDICT_REF, HEAD_REF, EXPOSURE_REF, parent.LABEL_REF]
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, competition_sources=[],
                dataset_sources=[f"{common['WHEEL']}/1"], kernel_sources=mounts, model_sources=[], docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=meta['id'] + '/1', mounts=mounts, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), outputs=[RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--input-seal', required=True)
    cli.add_argument('--head-seal', required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
