"""Bind the optional C34 reserve pass to the completed v4 notebook workspace."""

from collections import Counter
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, time

from v80_depth_apply import commit_depth_scores, submission_slates
from v80_depth_forward import GRACE_SECONDS, read_native, run_depth_models
from v80_depth_primitives import formula, identity_function, spectral_array_bytes
from v80_depth_requests import prepare_depth_requests


def read_json(path):
    return json.loads(path.read_bytes())


def depth_inputs(work):
    stock = (work / 'pc_lists.json').read_bytes()
    depth = (work / 'pc_depth.json').read_bytes()
    seal = read_json(work / 'pc_depth_sidecar_receipt.json')
    if (seal['status'] != 'exported' or seal['stock_sha256'] != sha256(stock).hexdigest()
            or seal['depth_sha256'] != sha256(depth).hexdigest()
            or seal['original_limit'] != 25 or seal['limit'] != 100):
        raise ValueError('The original C34 list or exported tail differs from its receipt')
    head, tail = json.loads(stock), json.loads(depth)
    if head.keys() != tail.keys() or seal['molecules'] != len(tail):
        raise ValueError('The original and exported C34 molecule rosters differ')
    return head, tail, seal['depth_sha256']


def prior_sources(work, wanted):
    inputs = read_json(work / 'e004_candidate_inputs.json')
    before_vt = submission_slates((work / 'submission_before_vt.csv').read_bytes())
    vt = read_json(work / 'vt_lists.json')
    old = {}
    for mid in wanted:
        if any(mid not in scope for scope in (inputs['base_tail'], inputs['prefusion'], inputs['engine2'],
                                              inputs['pubchem'], before_vt, vt)):
            continue
        # Frozen cell 41 truncates BASE to these same 25 rows before final fusion.
        base = inputs['base_tail'][mid]
        engine, pubchem, virtual = inputs['engine2'][mid], inputs['pubchem'][mid], vt[mid]
        if not isinstance(base, list) or any(not isinstance(row, dict) for row in (engine, pubchem, virtual)):
            continue
        sources = (base[:25], inputs['prefusion'][mid], engine.get('smiles'), pubchem.get('pc', []),
                   before_vt[mid], virtual.get('smiles'))
        if all(isinstance(rows, list) for rows in sources):
            old[mid] = [s for rows in sources for s in rows]
    return old


def depth_overlay(work, started, guarded, *, inputs=Path('/kaggle/input')):
    """Apply verified fresh physical evidence under the notebook time limit."""
    deadline = monotonic() + 9 * 3600 - 120 - (time() - started)
    output = work / 'submission.csv'
    report = work / 'v80_depth_production_receipt.json'
    raw = output.read_bytes()
    pin = sha256(raw).hexdigest()
    state = dict(status='kept_v4', input_sha256=pin, output_sha256=pin, guarded=len(guarded))
    begin = monotonic()
    start_models_by = deadline - 2 * (GRACE_SECONDS + 10)
    try:
        if not guarded:
            state['reason'] = 'no_eligible_v4_rows'
        elif begin >= start_models_by:
            state['reason'] = 'insufficient_notebook_time'
        else:
            from pyarrow import parquet

            c41 = read_json(work / 'v80_nofill_c41_production_receipt.json')
            if c41['output_sha256'] != pin:
                raise ValueError('The current CSV differs from the completed v4 stage')
            slates = submission_slates(raw)
            ev = parquet.read_table(work / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'proxy_gl'])
            proxies = {str(row['molecule_id']) for row in ev.to_pylist() if row['proxy_gl']}
            head, depth, depth_pin = depth_inputs(work)
            old = prior_sources(work, guarded)
            ice_in, ice, ice_meta = read_native('ice', work / 'ice_work')
            gl_in, gl, gl_meta = read_native('gl', work / 'gl_work')
            extract = partial(spectral_array_bytes, allow_empty=True)
            identify = identity_function()
            plan = prepare_depth_requests(slates, guarded, head, depth, old, ice_in, gl_in, ice, gl,
                                          identify=identify, formula=formula, spectral_array_bytes=extract,
                                          gl_proxy_mids=proxies, deadline=start_models_by)
            state.update(depth_sha256=depth_pin, requested=len(plan['queries']), anchor_scores='same_forward_batch',
                         original_models={'ice': ice_meta, 'gl': gl_meta},
                         skips=dict(Counter(plan['skipped'].values())))
            if plan['queries']:
                scores, evidence = run_depth_models(plan, work=work, inputs=inputs, deadline=deadline,
                                                    spectral_array_bytes=extract)
                if any(evidence['models'][kind][lib] != old_meta[lib]
                       for kind, old_meta in state['original_models'].items() for lib in ('rdkit', 'torch')):
                    raise ValueError('Supplemental scoring did not use the same model dependencies as v4')
                state.update(evidence)
                state.update(commit_depth_scores(output, pin, plan, scores['ice'], scores['gl'], guarded=guarded,
                                                 identify=identify, formula=formula, deadline=deadline))
            else:
                state['reason'] = 'no_joint_model_requests'
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        if output.read_bytes() != raw:
            raise
        state.update(status='kept_v4', reason=type(exc).__name__, detail=str(exc))
    state['duration_s'] = round(monotonic() - begin, 3)
    report.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n')
    print('C34 depth overlay', state['status'], state.get('counts', {}), flush=True)
    return state
