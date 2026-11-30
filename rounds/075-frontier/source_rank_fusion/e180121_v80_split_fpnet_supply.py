"""Compare split-energy retrieval before C34 proposal truncation on E180121."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import e180121_v80_c41_public_grade as public_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as archive
import e18096_v80_c34_formula_supply as native_paths
from e18096_v80_c41_physical_head import formula
from e18096_v80_native_stage_grade import identity_digest
import los_e18057_fpnet_cache as fpnet
from mb110_c34_distinct_coarse import write_json
from mb110_v80_first_formula_physics import GPU_IMAGE
import production_v80_c34_depth_cpu_parity as native
from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from real_trace_build import functions
from sim_pair_real_blind import file_for, original_slates


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'zhuating'
SLUG = 'enveda-075-e180121-c34-split-fpnet'
BLIND_REF = f'{OWNER}/{SLUG}-blind/1'
OFFER_SEAL = 'e180121_c34_split_fpnet_seal.json'
PLAN = 'e180121_c34_split_fpnet_plan.json'
SCORE = 'e180121_c34_split_fpnet_score.json'
ARMS = ('aggregate', 'measured', 'swapped_energy', 'shifted_peaks')
STOCK = 'koushik_stock.csv'
PRIMARY_BUDGET, MAX_BUDGET = 25, 100
POLICY = (
    'Run the native v80 C34 10 ppm and 5000+200 fingerprint selection once. Require exact archive C34 '
    'head and neutral target parity. Freeze one same-formula supply in the original scored pool after '
    'excluding the original C34 top 100, archived C41 and terminal identities. Compare the original '
    'aggregate calibrated score with worst rank across complete acquisition groups at the lowest and '
    'highest measured eV. Both views use the original within-group per-scan and merged FPNet interface. '
    'Swapped-energy, fixed +0.375 Da fragment shift and 10 ppm paired wrong-peak controls use the same '
    'candidate pool and tie order. Break split-rank ties by summed component rank and then original '
    'aggregate order. Keep all 121 rows, report exactly 25 or a smaller available matched budget, and '
    'measure held-out stock-miss proposal coverage before considering physical inference or a terminal insertion.'
)


def measured_scans(sub):
    spectra = []
    for row in sub.itertuples():
        values = np.atleast_1d(np.asarray(row.collision_energy_ev, dtype=float))
        if (values.shape != (1,) or values[0] not in (20., 40., 60.) or row.adduct != '[M+H]+'
                or row.ionization_mode != 'positive' or row.instrument_type != 'timsTOF'
                or not np.isfinite(row.precursor_mz) or row.precursor_mz <= 0):
            raise ValueError('Anonymous measured single-eV acquisition changed')
        m, intensity = np.asarray(row.ms2_mzs, np.float64), np.asarray(row.ms2_normalized_intensities, np.float64)
        if m.ndim != 1 or m.shape != intensity.shape or not m.size or not (np.isfinite(m).all() and np.isfinite(intensity).all()):
            raise ValueError('Invalid original peaks')
        spectra.append(dict(mz=m, it=intensity, mode=1, adduct=row.adduct, prec=float(row.precursor_mz),
                            ce=float(values[0]), ce_n=1))
    if not 1 <= len(spectra) <= 16:
        raise ValueError('Original acquisition count exceeded the native model limit')
    return spectra


def extremes(spectra):
    energies = sorted({scan['ce'] for scan in spectra})
    if len(energies) < 2:
        return ()
    return tuple(tuple(sorted((s for s in spectra if s['ce'] == energy), key=lambda scan: scan['prec']))
                 for energy in (energies[0], energies[-1]))


def matching_donor(mid, groups, by_case):
    reference = tuple(scan for group in groups for scan in group)
    matches = []
    for possible, levels in by_case.items():
        if possible == mid or tuple(map(len, levels)) != tuple(map(len, groups)):
            continue
        donor = tuple(scan for group in levels for scan in group)
        if any(left['ce'] != right['ce'] for left, right in zip(reference, donor, strict=True)):
            continue
        ppm = max(abs(left['prec'] - right['prec']) / left['prec'] * 1e6
                  for left, right in zip(reference, donor, strict=True))
        if ppm <= 10 and all(not (np.array_equal(left['mz'], right['mz']) and np.array_equal(left['it'], right['it']))
                             for left, right in zip(reference, donor, strict=True)):
            matches.append((ppm, possible))
    return min(matches)[1] if matches else None


def split_vectors(bank, mid, by_case):
    groups = by_case[mid]
    if not groups:
        return {}, None
    shifted = []
    for group in groups:
        scans = []
        for scan in group:
            peaks = scan['mz'] + .375
            valid = (peaks > 0) & (peaks < scan['prec'])
            if not valid.any():
                return {}, None
            scans.append(dict(scan, mz=peaks[valid], it=scan['it'][valid]))
        shifted.append(scans)
    swapped = [[dict(scan, ce=other[0]['ce']) for scan in group] for group, other in zip(groups, groups[::-1], strict=True)]
    views = {'measured': groups, 'swapped_energy': swapped, 'shifted_peaks': shifted}
    donor = matching_donor(mid, groups, by_case)
    if donor:
        views['wrong'] = [[dict(scan, mz=wrong['mz'], it=wrong['it']) for scan, wrong in zip(group, other, strict=True)]
                          for group, other in zip(groups, by_case[donor], strict=True)]
    vectors = {name: np.stack([pc.molecule_logits(bank, group) for group in levels]) for name, levels in views.items()}
    if any(v.shape != (2, pc._W_EXPECTED_BITS) or not np.isfinite(v).all() for v in vectors.values()):
        raise ValueError('Native FPNet returned nonfinite or incomplete acquisition-group logits')
    return vectors, donor


def nominations(smis, indices, ordered, key, packed, head, previous, vectors):
    from rdkit import RDLogger

    if not vectors or not head:
        return dict(reason='no_usable_energy_pair_or_c34_head')
    first = formula(head[0])
    if not first:
        return dict(reason='no_neutral_first_formula')
    RDLogger.DisableLog('rdApp.*')
    identify = _W.get('research_identify')
    if identify is None:
        identify = _W['research_identify'] = identity_function()
    forbidden = set(map(identify, previous))
    pool, top100, representatives = [], [], []
    seen, scored = set(), set()
    for position in ordered:
        k = key(position)
        if not k or k in seen or k in _W['pool_keys']:
            continue
        seen.add(k)
        literal = smis[indices[position]]
        if len(top100) < 100:
            top100.append(literal)
            forbidden.add(identify(literal))
            continue
        if formula(literal) != first:
            continue
        identity = identify(literal)
        if identity is None or identity in forbidden or identity in scored:
            continue
        scored.add(identity)
        pool.append(identity_digest(identity))
        representatives.append(position)
    base = dict(reason='scored' if pool else 'no_same_formula_outside_original_top100', formula=first,
                original_top100=[identity_digest(identify(literal)) for literal in top100], pool=pool)
    if not pool:
        return base
    # Birth order is the unchanged, calibrated C34 aggregate order on the fixed candidates.
    matrix = np.unpackbits(np.stack([packed[i] for i in representatives]), axis=1)[:, :_W_EXPECTED_BITS].astype(np.float32)
    refs = np.arange(len(pool))
    arms, support = {'aggregate': refs[:MAX_BUDGET].tolist()}, {}
    for arm, vec in vectors.items():
        scores = matrix @ vec.T
        ranks = np.argsort(np.argsort(-scores, axis=0, kind='stable'), axis=0, kind='stable') + 1
        worst = ranks.max(axis=1)
        order = np.lexsort((refs, ranks.sum(axis=1), worst))[:MAX_BUDGET]
        arms[arm] = order.tolist()
        support[arm] = worst[order].tolist()
    return dict(base, arms=arms, worst_component_rank=support)


def make_worker(author):
    from production import BASE_SHA

    raw = fpnet.checked(author, BASE_SHA).read_bytes()
    wrapper = fpnet.literals(''.join(json.loads(raw)['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = base64.b64decode(wrapper['FROZEN_B64'], validate=True)
    if sha256(inner).hexdigest() != wrapper['FROZEN_SHA256']:
        raise ValueError('The exact published C34 inner source did not reproduce')
    cells = json.loads(inner)['cells']
    cell = ''.join(cells[34]['source'])
    if sha256(cell.encode()).hexdigest() != fpnet.CELL_PIN:
        raise ValueError('The native C34 source cell changed')
    unit = fpnet.literals(cell, 'CORE', 'V17_PATCH', 'RUNNER')
    env = native.original_environment(''.join(cells[26]['source']))
    if unit['CORE'].count('PC_N1 = 5000\n') != 1 or unit['CORE'].count('PPM = 10.0\n') != 1 or env['CASMI_POP_UNION'] != '200':
        raise ValueError('The native mass window or fingerprint budget changed')
    last = unit['V17_PATCH']
    last = replace_once(last, '    mid, target, z = task\n', '    mid, target, z, vectors, previous = task\n')
    last = replace_once(last, '    fz, idx = [], []\n', '    fz, idx, packed = [], [], []\n')
    last = replace_once(last, '        fz.append(float(fp[bits].astype(np.float32) @ z)); idx.append(int(i))\n',
                        '        selected_bits = fp[bits]\n'
                        '        fz.append(float(selected_bits.astype(np.float32) @ z)); idx.append(int(i))\n'
                        '        if vectors:\n            packed.append(np.packbits(selected_bits))\n')
    last = replace_once(last, "    diag['top_pop'] = float(out_p[0]) if out_p else 0.0\n",
                        "    diag['top_pop'] = float(out_p[0]) if out_p else 0.0\n"
                        "    diag['research'] = nominations(smis, idx, order, key, packed, out, previous, vectors)\n")
    runner = replace_once(unit['RUNNER'], '    import torch, glob\n',
                          '    import torch, glob\n    torch.set_num_threads(4)\n'
                          "    if not torch.cuda.is_available():\n        raise RuntimeError('The exact FPNet replay requires CUDA')\n")
    start, finish = runner.index('        spectra = []\n'), runner.index('        try:\n            z = pc.molecule_logits')
    runner = runner[:start] + '        spectra = grouped[mid]\n' + runner[finish:]
    runner = replace_once(runner, '    for mid, sub in groups:\n',
                          "    grouped = {mid: measured_scans(sub) for mid, sub in groups}\n"
                          "    strata = {mid: extremes(scans) for mid, scans in grouped.items()}\n"
                          "    with open(os.environ['RESEARCH_EXCLUSIONS']) as file:\n        forbidden = json.load(file)\n"
                          '    if grouped.keys() != forbidden.keys():\n        raise ValueError("Proposal roster changed")\n'
                          '    for mid, sub in groups:\n')
    runner = replace_once(runner, '        tasks.append((mid, target, z))\n',
                          '        vectors, donor = split_vectors(bank, mid, strata)\n'
                          "        extra[mid]['wrong_donor'] = donor\n"
                          "        extra[mid]['energy_groups'] = [[group[0]['ce'], len(group)] for group in strata[mid]]\n"
                          '        tasks.append((mid, target, z, vectors, forbidden[mid]))\n')
    runner = replace_once(runner, 'promotion_evidence=d.get(\'promotion_evidence\', {}), **extra[mid])',
                          'research=d.get(\'research\', {}), n_pass2=d[\'n_pass2\'], **extra[mid])')
    marker = "if __name__ == '__main__':"
    worker_header = 'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\nimport json\n'
    worker_helpers = (f'_W_EXPECTED_BITS = {fpnet.N_BITS}\nMAX_BUDGET = {MAX_BUDGET}\n'
                      + functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',))
                      + '\n' + '\n'.join(map(getsource, (formula, identity_digest, nominations))))
    runner_helpers = '\n'.join(map(getsource, (measured_scans, extremes, matching_donor, split_vectors)))
    snippets = {'probe_core2.py': unit['CORE'] + '\n\n' + worker_header + worker_helpers + '\n' + last,
                'pc_runner.py': replace_once(runner, marker, runner_helpers + '\n\n' + marker)}
    for name, script in snippets.items():
        compile(script, name, 'exec')
    return snippets, env


def burden(previous, native_head):
    if not len(native_head['pc']) == len(native_head['pc_keys']) <= 25 or not isinstance(native_head['target'], (float, int)):
        raise ValueError('The original C34 head shape changed')
    return list(dict.fromkeys(previous))


def archived_inputs():
    root, pins = archive_manifest(inputs, CONFIG)

    def native_file(name):
        return checked(root / name, pins[name]).read_bytes()

    stock = original_slates(native_file(STOCK))
    early = json.loads(native_file(CONFIG['early']))['pubchem']
    c34 = json.loads(native_file('pc_lists.json'))
    actions = json.loads(native_file('pc_guard_blind_actions.json'))
    if not len(stock) == CASES or not stock.keys() == c34.keys() == actions.keys() == early.keys():
        raise ValueError('The native archive rosters changed')
    return stock, early, c34, actions, pins[STOCK]


def blind(snippets, env, pins):
    import pyarrow.parquet as pq
    from rdkit import rdBase

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('The exact metric and label-free input are required')
    bridge_path = checked(file_for(inputs, CONFIG['bridge'], 'acquisition_bridge_seal.json'), CONFIG['bridge_pin'])
    bridge = json.loads(bridge_path.read_bytes())
    query = checked(bridge_path.with_name('test.parquet'), CONFIG['query'])
    if (bridge['status'], bridge['cases'], bridge['scans'], bridge['labels_exported'], bridge['competition_submission'],
            bridge['output_sha256']['test.parquet']) != ('BRIDGED', CASES, SCANS, False, False, CONFIG['query']):
        raise ValueError('The exact anonymous acquisition bridge changed')
    stock, early, c34, _, terminal_pin = archived_inputs()
    order = pq.read_table(query, columns=['molecule_id', 'spectrum_id']).to_pydict()
    if len(order['spectrum_id']) != SCANS or len(set(order['spectrum_id'])) != SCANS or set(order['molecule_id']) != stock.keys():
        raise ValueError('The exact anonymous scan inventory changed')
    model, fold, pool, prior, tier = native_paths(inputs, pins)
    exclusions = {mid: burden(stock[mid] + early[mid]['pc'], c34[mid]) for mid in stock}
    with TemporaryDirectory(prefix='e180121-c34-split-', dir=out) as scratch:
        work = Path(scratch)
        for name, code in snippets.items():
            (work / name).write_text(code)
        path = work / 'exclusions.json'
        path.write_text(json.dumps(exclusions, allow_nan=False))
        result = work / 'retrieval.json'
        settings = dict(os.environ, CASMI_POP_DIR=str(prior), CASMI_FPNET_FOLD0=str(fold), PYTHONHASHSEED='0',
                        NUMBA_CACHE_DIR=str(work / 'numba'), RESEARCH_EXCLUSIONS=str(path), **env)
        cmd = [sys.executable, str(work / 'pc_runner.py'), str(model / 'code'), str(model), str(pool), str(tier),
               str(query), str(result), '4']
        subprocess.run(cmd, cwd=work, env=settings, check=True, timeout=3400)
        values = json.loads(result.read_bytes())
    if values.keys() != c34.keys():
        raise ValueError('The native replay omitted an anonymous query')
    plans = {}
    for mid, row in values.items():
        expected = c34[mid]
        if not 0 <= row['n_pass2'] <= 5200 or not isfinite(row['target']):
            raise ValueError('The original 10 ppm C34 fingerprint budget changed')
        exact = (row['pc'], row['pc_keys'], row['target']) == (expected['pc'], expected['pc_keys'], expected['target'])
        research = row['research'] if exact else dict(reason='original_c34_replay_mismatch')
        plans[mid] = dict(**research, head_exact=exact, wrong_donor=row['wrong_donor'],
                          energy_groups=row['energy_groups'], native_fingerprints=row['n_pass2'])
    plan_pin = write_json(out / PLAN, plans)
    seal = dict(status='sealed', cases=CASES, scans=SCANS, no_labels=True, competition_submission=False,
                config=CONFIG, policy=POLICY, device='GPU', terminal_sha256=terminal_pin, plans_sha256=plan_pin,
                original_c34_parity=sum(r['head_exact'] for r in plans.values()),
                verified_retrieval_cases=sum(r.get('reason') == 'scored' for r in plans.values()),
                wrong_pair_candidates=sum('wrong' in r.get('arms', {}) for r in plans.values()),
                reasons=dict(Counter(r.get('reason', 'empty_original_window') for r in plans.values())),
                native_fingerprint_rows=sum(r['native_fingerprints'] for r in plans.values()),
                elapsed_seconds=round(monotonic() - started, 3))
    write_json(out / OFFER_SEAL, seal)
    print(json.dumps(seal, allow_nan=False), flush=True)


def coverage(rows, arm, baseline='aggregate'):
    output = dict(cases=len(rows))
    for limit in (PRIMARY_BUDGET, MAX_BUDGET):
        paired = [(0 < r[arm] <= limit, 0 < r[baseline] <= limit) for r in rows]
        output[f'top{limit}'] = dict(covered=sum(a for a, _ in paired), baseline=sum(b for _, b in paired),
                                    gained=sum(a and not b for a, b in paired), lost=sum(b and not a for a, b in paired),
                                    budget=sum(min(limit, r['pool_size']) for r in rows))
    output['both_energy_groups_top100_in_top25'] = sum(0 < r[arm] <= PRIMARY_BUDGET and
                                                       0 < r['support'].get(arm, 0) <= 100 for r in rows)
    return output


def grade(pin):
    prediction = file_for(inputs, BLIND_REF, OFFER_SEAL)
    seal = json.loads(checked(prediction, pin).read_bytes())
    if (seal['status'], seal['cases'], seal['scans'], seal['no_labels'], seal['competition_submission'], seal['config'],
            seal['policy'], seal['device']) != ('sealed', CASES, SCANS, True, False, CONFIG, POLICY, 'GPU'):
        raise ValueError('Independent scoring requires the exact label-free top-100 nominations')
    stock, early, c34, actions, terminal_pin = archived_inputs()
    plans = json.loads(checked(prediction.with_name(PLAN), seal['plans_sha256']).read_bytes())
    truth, alignment, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                         TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (truth_pin != TRUTH_SHA or alignment != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS,
                                                   ambiguous_scan_signatures=0)
            or not truth.keys() == stock.keys() == plans.keys() or seal['terminal_sha256'] != terminal_pin):
        raise ValueError('The independently qualified candidate, instrument and truth rosters changed')
    expected = json.loads(checked(file_for(inputs, C41['ref'], C41['file']), C41['pin']).read_bytes())
    if (expected['pins']['stock_sha256'], expected['roster_truth_sha256'], expected['matched_stock_orders']) != (
            terminal_pin, truth_pin, CASES):
        raise ValueError('The independently scored terminal stock changed')
    identify = identity_function()
    rows = []
    for mid, slate in stock.items():
        plan, label = plans[mid], truth[mid]
        key = identity_digest(label['identity'])
        pool, original = plan.get('pool', []), plan.get('original_top100', [])
        arms, support = plan.get('arms', {}), plan.get('worst_component_rank', {})
        blocked = {identity_digest(identify(s)) for s in burden(slate + early[mid]['pc'], c34[mid])}
        if (len(pool) != len(set(pool)) or len(original) > 100 or len(pool) + len(original) > 5200
                or set(pool) & (blocked | set(original)) or (pool and (not plan['head_exact'] or len(original) != 100))
                or (original and not {identity_digest(identify(s)) for s in c34[mid]['pc']} <= set(original))
                or (pool and plan['formula'] != formula(c34[mid]['pc'][0]))
                or (pool and set(arms) not in (set(ARMS), set(ARMS) | {'wrong'})) or (not pool and arms)
                or support.keys() != arms.keys() - {'aggregate'}):
            raise ValueError('Detached verification found an ineligible candidate or a changed offer budget')
        stock_keys = [identity_digest(identify(s)) for s in slate]
        donor = truth.get(plan['wrong_donor'])
        paired = ('wrong' in arms and donor is not None and donor['identity'] != label['identity'] and label['scaffold']
                  and donor['scaffold'] and donor['scaffold'] != label['scaffold'])
        row = dict(stock=stock_keys.index(key) + 1 if key in stock_keys else 0, pool_size=len(pool),
                   available=key in pool, paired=bool(paired), support={}, guarded=actions[mid]['guarded_no_apex_weak'])
        for arm in (*ARMS, 'wrong'):
            order = arms.get(arm, [])
            if (arm in arms and (len(order) != min(len(pool), MAX_BUDGET) or len(order) != len(set(order))
                                or not all(type(k) is int and 0 <= k < len(pool) for k in order))):
                raise ValueError('One arm exceeded or changed the fixed proposal budget')
            if arm == 'aggregate' and order != list(range(len(order))):
                raise ValueError('The aggregate arm changed the original C34 order')
            ranks = support.get(arm)
            if ranks is not None and (len(ranks) != len(order) or ranks != sorted(ranks)
                                      or not all(type(r) is int and 1 <= r <= len(pool) for r in ranks)):
                raise ValueError('Cross-acquisition support ranking changed')
            row[arm] = next((i for i, j in enumerate(order, 1) if pool[j] == key), 0)
            if row[arm] and ranks:
                row['support'][arm] = ranks[row[arm] - 1]
        rows.append(row)
    stock_mrr = sum(1 / r['stock'] for r in rows if r['stock']) / CASES
    misses = [r for r in rows if not r['stock']]
    if len(misses) != 15 or not isclose(stock_mrr, expected['metrics']['all']['stock_mrr25'], rel_tol=0., abs_tol=1e-12):
        raise ValueError('The independent terminal ranks or miss count did not reproduce')
    groups = {'all': rows, 'stock_misses': misses, 'guarded_stock_misses': [r for r in misses if r['guarded']]}
    result = dict(status='scored', competition_submission=False, cases=CASES, scans=SCANS, original_rank_parity=CASES,
                  stock_misses=len(misses), stock_mrr25=stock_mrr, blind_seal_sha256=pin, roster_truth_sha256=truth_pin,
                  policy=POLICY, proposal_coverage_only=True, individual_rows_exported=False,
                  groups={name: dict(cases=len(group), exact_same_formula_pool_truth=sum(r['available'] for r in group),
                                     arms={arm: coverage(group, arm) for arm in ARMS},
                                     measured_vs_shift=coverage(group, 'measured', 'shifted_peaks'),
                                     measured_vs_wrong=coverage([r for r in group if r['paired']], 'measured', 'wrong'))
                          for name, group in groups.items()})
    write_json(out / SCORE, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(stage, out, author=None, blind_pin=None):
    config = archive.frozen_config()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    wheel = common['WHEEL'] + '/1'
    mounts = [config['archive'], config['bridge']]
    datasets = [wheel]
    constants = dict(CONFIG=config, ARMS=ARMS, POLICY=POLICY, OFFER_SEAL=OFFER_SEAL, PLAN=PLAN, SCORE=SCORE, STOCK=STOCK,
                     NATIVE_FILES=archive.NATIVE_FILES, BLIND_REF=BLIND_REF, CASES=config['cases'], SCANS=config['scans'],
                     PRIMARY_BUDGET=PRIMARY_BUDGET, MAX_BUDGET=MAX_BUDGET)
    methods = [file_for, original_slates, archive.archive_manifest, burden, archived_inputs, write_json]
    if stage == 'blind':
        if author is None:
            raise ValueError('Provide the exact publicly released original v80 notebook')
        snippets, environment = make_worker(author)
        versions = dict(ASSET=native.ASSET, FOLD=fpnet.FOLD + '/5', POPULARITY=native.POPULARITY)
        original_assets = json.loads((public_grade.REFS / '075-e180121-v80-source-held-zhuating-2026-11-30.json').read_bytes())
        datasets.extend(versions.values())
        if not set(datasets) <= set(original_assets['dataset_sources']) or any(r.split('/')[0] != OWNER for r in mounts):
            raise ValueError('All Z inputs must already be accessible in this exact archived replay')
        pins = dict(native_chemistry=fpnet.literals((FRONTIER / 'virtual_np/score.py').read_text(), 'V3_HASHES')['V3_HASHES'])
        constants.update(**versions, PRIOR_HELPER_SHA=native.PRIOR_HELPER_SHA, POOL_SHA=native.POOL_SHA,
                         CHECKPOINTS=fpnet.CHECKPOINTS, BIT_PIN=fpnet.BIT_PIN)
        preamble = (common['METRIC_BOOTSTRAP'],)
        methods.extend((fpnet.digest, fpnet.mounted, fpnet.checked, native_paths.native_paths, blind))
        body = f'blind({snippets!r}, {environment!r}, {pins!r})'
        image, code_file, files, timeout = GPU_IMAGE, 'experiment.ipynb', [OFFER_SEAL, PLAN], 3600
    else:
        if not blind_pin or len(blind_pin) != 64 or set(blind_pin) - set('0123456789abcdef'):
            raise ValueError('Supply the exact completed blind aggregate SHA-256')
        truth = public_grade.verified_truth()
        previous = archive.verified_c41(config, archive.DEFAULT_C41)
        if previous is None:
            raise ValueError('The detached stock score must already be verified')
        constants.update(C41=previous, TRUTH=truth, TRUTH_SHA=public_grade.TRUTH_SHA)
        mounts.extend((BLIND_REF, previous['ref']))
        datasets.append(truth['compact_ref'])
        preamble = proof.proof_runtime(common, 'public')
        methods.extend((formula, identity_digest, coverage, grade))
        body = f'grade({blind_pin!r})'
        image, code_file, files, timeout = common['IMAGE'], 'run.py', [SCORE], 1200
    declarations = '\n'.join(f'{k} = {v!r}' for k, v in constants.items())
    header = ('from collections import Counter\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
              'from math import isclose,isfinite\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
              'from time import monotonic\nimport csv,json,os,re,subprocess,sys\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")\n'
              'for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[key] = "1"')
    slug = f'{SLUG}-{"blind" if stage == "blind" else "score"}'
    runtime = '\n\n'.join((header, *preamble, declarations, *map(getsource, methods), body)) + '\n'
    compile(runtime, slug, 'exec')
    gpu = stage == 'blind'
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file=code_file, language='python',
                kernel_type='notebook' if gpu else 'script', is_private=True, enable_gpu=gpu,
                enable_internet=False, competition_sources=[], kernel_sources=mounts, dataset_sources=datasets,
                docker_image=image)
    if gpu:
        meta['machine_shape'] = 'NvidiaTeslaT4'
        runtime = json.dumps(dict(nbformat=4, nbformat_minor=5, metadata={'kernelspec': dict(
            name='python3', display_name='Python 3', language='python')}, cells=[dict(
                cell_type='code', id='e180121-c34-split-fpnet', metadata={}, outputs=[], execution_count=None,
                source=runtime.splitlines(keepends=True))]), allow_nan=False) + '\n'
    return write_package(out, meta, runtime.encode(), dict(outputs=files, timeout_seconds=timeout, labels_mounted=not gpu))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--author', type=Path)
    cli.add_argument('--blind-pin')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
