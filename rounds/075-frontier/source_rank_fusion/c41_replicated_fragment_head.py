"""Use replicated candidate-exclusive fragments to arbitrate native C41 versus the terminal head."""

import argparse
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import exp355_terminal_physical as exact
import native_reciprocal_fragment_likelihood as graph
import riken80_v80_c49_reserve as riken_truth
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-c41-replicated-fragment-head'
SEAL = 'c41_replicated_fragment_head_seal.json'
PLAN = 'c41_replicated_fragment_head_plan.json'
RESULT = 'c41_replicated_fragment_head_grade.json'
ARMS = ('stock', 'first_feasible', 'real_any', 'real_replicated', 'shift_replicated',
        'cache_dual', 'real_and_cache')
POLICY = ('Compare the terminal incumbent with the original first five C41 candidates within 10 ppm of every '
          'included protonated acquisition, retaining APEX and strong library protection. Candidate-exclusive '
          'single-cut and same-ring two-cut product hypotheses are compared across the entire frozen competing '
          'set. The same theoretical product mass must be observed at two distinct native eV levels. A '
          'unique challenger needs at least two such masses and must exceed every opponent in count. Compare '
          'a paired signed 0.073 Da shift, any-energy fragment support, first feasible C41 and exact cached '
          'dual-model corroboration. Promote at most one molecule, retain the old head and keep fixed width. '
          'No labels during prediction and no new forward passes or competition submission.')


@lru_cache(maxsize=2048)
def chemistry(literal):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mol = Chem.MolFromSmiles(literal)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
        return None
    mass = CalcExactMolWt(mol)
    return mass + PROTON, tuple(m for m, _ in fragments(literal, CalcMolFormula(mol), mass))


def eligible_scans(scans):
    unique = {}
    for scan in scans:
        energy, parent = scan['ce_ev'], scan['prec']
        if (scan['mode'], scan['adduct'], scan['ce_units']) != ('positive', '[M+H]+', 'eV') or len(energy or ()) != 1:
            continue
        if not isfinite(energy[0]) or not isfinite(parent) or parent <= MIN_FRAGMENT + MIN_LOSS:
            continue
        if len(scan['mz']) != len(scan['it']):
            raise ValueError('Verified acquisition has different product and intensity array widths')
        peaks = sorted(((m, i) for m, i in zip(scan['mz'], scan['it'], strict=True)
                        if isfinite(m) and isfinite(i) and MIN_FRAGMENT <= m <= parent - MIN_LOSS and i > 0),
                       key=lambda row: (-row[1], row[0]))[:64]
        if len(peaks) >= 4:
            unique.setdefault((energy[0], tuple(peaks)), (parent, energy[0], peaks))
    return list(unique.values())


def score_products(candidates, scans, shift):
    evidence = [defaultdict(dict) for _ in candidates]
    for _, energy, peaks in scans:
        scale = fsum(sqrt(intensity) for _, intensity in peaks)
        for mass, intensity in peaks:
            observed = mass + shift
            tolerance = max(.003, 12e-6 * mass)
            hits = []
            for index, (_, fragment_masses) in enumerate(candidates):
                left = bisect_left(fragment_masses, observed - tolerance)
                right = bisect_right(fragment_masses, observed + tolerance)
                if right > left:
                    closest = min(fragment_masses[left:right], key=lambda x: (abs(observed - x), x))
                    hits.append((index, closest))
            if len(hits) == 1:
                index, product = hits[0]
                by_energy = evidence[index][product]
                by_energy[energy] = max(by_energy.get(energy, 0.), sqrt(intensity) / scale)

    def reduce(masses):
        retained = []
        for mass, scores in sorted(masses.items(), key=lambda row: (-len(row[1]), -fsum(row[1].values()), row[0])):
            if all(abs(prior - mass) > max(.006, mass * 24e-6) for prior, _ in retained):
                retained.append((mass, scores))
        return (sum(len(scores) >= 2 for _, scores in retained),
                fsum(max(scores.values()) for _, scores in retained))

    return [reduce(masses) for masses in evidence]


def competition_winner(values, minimum):
    if len(values) < 2:
        return 0
    highest = max(values)
    return values.index(highest) if highest >= minimum and values.count(highest) == 1 else 0


def cache_winner(mid, candidates, lanes, measured):
    gaps = []
    for requests, scores, _ in lanes.values():
        if requests.get(mid, {}).get('spectra') != measured:
            return 0
        values = scores.get(mid, {})
        if candidates[0] not in values or len(values) < 3:
            return 0
        span = float(np.percentile(list(values.values()), 90) - np.percentile(list(values.values()), 10))
        if span <= 0:
            return 0
        gaps.append([(values[smi] - values[candidates[0]]) / span if smi in values else -inf for smi in candidates])
    return competition_winner([min(pair) for pair in zip(*gaps, strict=True)], .05)


def blind(panels):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Exact official chemistry release is required')
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    results, totals, stocks = {}, {}, {}
    for name, panel in panels.items():
        stock, queries, lanes, stocks[name] = archived(panel)
        path = mounted(inputs, panel['ref'], ARCHIVE_SEAL)
        manifest = json.loads(checked(path.with_name(GPU_MANIFEST), panel['gpu']).read_bytes())

        def archived_json(name):
            return json.loads(checked(path.with_name(name), manifest['hashes'][name]).read_bytes())

        origins = archived_json('e004_candidate_inputs.json')['pubchem']
        actions = archived_json('pc_guard_blind_actions.json')
        if stock.keys() != origins.keys() or stock.keys() != actions.keys():
            raise ValueError('The terminal, C41 and guard archives use different query rosters')
        result, counts = {}, Counter()
        for mid, slate in stock.items():
            if not 1 <= len(slate) <= 25 or None in (stock_ids := list(map(identify, slate))) or len(stock_ids) != len(set(stock_ids)):
                raise ValueError('Unresolved or duplicate terminal identity')
            scans = [s for _, s in queries[mid]]
            real = eligible_scans(scans)
            origin = origins[mid]['pc'][:5]
            controls = dict.fromkeys(ARMS, 0)
            # Candidate 0 is stock. A positive choice stores the exact original C41 rank.
            result[mid] = dict(stock=slate, c41=origin, arms=controls, two_native_ev=False, scoreable=False)
            guard = actions[mid]
            if guard['apex_promotion'] is not False or guard['library_max'] is None or guard['library_max'] >= .825:
                counts['protected'] += 1
                continue
            if not real or (head := chemistry(slate[0])) is None:
                counts['no_usable_native_ev'] += 1
                continue
            candidates, ids = [(0, slate[0], head)], {stock_ids[0]}
            for rank, literal in enumerate(origin, 1):
                identity, data = identify(literal), chemistry(literal)
                if identity is None or identity in ids or data is None:
                    continue
                if all(abs(parent - data[0]) <= max(.003, parent * 1e-5) for parent, _, _ in real):
                    candidates.append((rank, literal, data))
                    ids.add(identity)
            if len(candidates) < 2:
                counts['no_feasible_challenger'] += 1
                continue
            controls['first_feasible'] = candidates[1][0]
            if not head[1] or not all(data[1] for _, _, data in candidates):
                counts['unavailable_graph'] += 1
                continue
            result[mid]['scoreable'] = True
            result[mid]['two_native_ev'] = len({energy for _, energy, _ in real}) >= 2
            graph_rows = [data for _, _, data in candidates]
            real_scores = score_products(graph_rows, real, 0.)
            shift = .073 if sha256(mid.encode()).digest()[0] % 2 else -.073
            shift_scores = score_products(graph_rows, real, shift)
            controls['real_any'] = candidates[competition_winner([row[1] for row in real_scores], .02)][0]
            for arm, values in (('real_replicated', real_scores), ('shift_replicated', shift_scores)):
                controls[arm] = candidates[competition_winner([row[0] for row in values], 2)][0]
            controls['cache_dual'] = candidates[cache_winner(mid, [smi for _, smi, _ in candidates], lanes, scans)][0]
            controls['real_and_cache'] = controls['real_replicated'] if controls['real_replicated'] == controls['cache_dual'] else 0
            counts.update(scoreable=1, two_native_ev=result[mid]['two_native_ev'])
        counts.update({arm + '_actions': sum(bool(row['arms'][arm]) for row in result.values()) for arm in ARMS})
        results[name], totals[name] = result, dict(counts)
    plan = write_json(out / PLAN, results)
    report = dict(status='sealed', policy=POLICY, stocks=stocks, counts=totals, panels=panels, plan_sha256=plan,
                  labels_mounted=False, competition_submission=False, new_model_requests=0,
                  runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(seal_sha256=write_json(out / SEAL, report), **report)), flush=True)


def promoted_rank(stock_rank, slot, challenger_correct, width):
    if challenger_correct:
        return 1
    if not stock_rank:
        return 0
    if slot:
        return stock_rank + int(stock_rank < slot)
    return stock_rank + 1 if stock_rank < width else 0


def ranks_for_case(mid, scaffold, old_rank, case, identify, is_true):
    stock = list(map(identify, case['stock']))
    result = dict(molecule_id=mid, scaffold=scaffold, stock=old_rank)
    if set(case['arms']) != set(ARMS) or case['arms']['stock'] or not 0 <= old_rank <= len(stock):
        raise ValueError('Invalid recorded paired plan or independent terminal rank')
    for arm in ARMS[1:]:
        rank = case['arms'][arm]
        if not 0 <= rank <= len(case['c41']):
            raise ValueError('Promotion exceeded the originally sealed C41 budget')
        if rank:
            candidate = identify(case['c41'][rank - 1])
            slot = stock.index(candidate) + 1 if candidate in stock else 0
            challenger_correct = (slot == old_rank) if slot else is_true(candidate, rank)
            result[arm] = promoted_rank(old_rank, slot, challenger_correct, len(stock))
        else:
            result[arm] = old_rank
    return result


def grade(panels, blind_pin, truth_code, riken_pin):
    path = checked(mounted(inputs, BLIND_REF, SEAL), blind_pin)
    seal = json.loads(path.read_bytes())
    if (seal['status'], seal['policy'], seal['panels'], seal['labels_mounted'], seal['competition_submission'],
        seal['new_model_requests']) != ('sealed', POLICY, panels, False, False, 0):
        raise ValueError('Unexpected blind protocol')
    plans = json.loads(checked(path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    original = panels['e18096']
    source = checked(mounted(inputs, original['score'], original['score_name']), original['score_pin'])
    proof = json.loads(source.read_bytes())
    archive = proof['archive']
    if (proof['status'], proof['rows_sha256'], archive['ref'], archive['gpu_archive_sha256'],
        archive['stage_files']['koushik_stock.csv']) != ('scored', original['rank_pin'], original['ref'],
                                                       original['gpu'], seal['stocks']['e18096']):
        raise ValueError('The independent E18096 stock and C41 ranks changed')
    old = list(csv.DictReader(checked(source.with_name(original['rank_name']), original['rank_pin']).read_text().splitlines()))
    identify = identity_function()
    selected = {'e18096': {}, 'riken80': {}}
    for row in old:
        mid, rank, c41_rank = row['molecule_id'], int(row['terminal']), int(row['C41'])
        selected['e18096'][mid] = ranks_for_case(mid, mid, rank, plans['e18096'][mid], identify,
                                                  lambda _, position: position == c41_rank)

    def capture_truth(mid, scaffold, final_rank, reconstructed, rank_at, identify):
        case = plans['riken80'][mid]
        if rank_at(list(map(identify, case['stock']))) != final_rank:
            raise ValueError('Prior independent RIKEN80 terminal rank differs')
        selected['riken80'][mid] = ranks_for_case(mid, scaffold, final_rank, case, identify,
                                                   lambda identity, _: bool(rank_at([identity])))

    with TemporaryDirectory(prefix='c41-fragment-ristock-') as folder:
        scratch = Path(folder)
        exec(compile(truth_code, 'riken_truth_replay.py', 'exec'), dict(replay_out=scratch, capture_truth=capture_truth))
        if digest(scratch / RIKEN_RESULT) != riken_pin:
            raise ValueError('Prior independent RIKEN80 truth replay changed')
    metrics = {}
    for panel, rows in selected.items():
        if rows.keys() != plans[panel].keys() or len(rows) != panels[panel]['cases']:
            raise ValueError('Blind and independent grade do not cover an identical panel')
        cohorts = {'all': list(rows.values()),
                   'two_native_ev': [row for mid, row in rows.items() if plans[panel][mid]['two_native_ev']],
                   'scoreable': [row for mid, row in rows.items() if plans[panel][mid]['scoreable']]}
        metrics[panel] = {name: {arm: summary(group, arm, 'stock') for arm in ARMS}
                          for name, group in cohorts.items() if group}
        for group in metrics[panel].values():
            for item in group.values():
                for hit in item['cutoffs'].values():
                    hit.update(gained=len(hit['gained']), lost=len(hit['lost']))
    report = dict(status='scored', policy=POLICY, counts=seal['counts'], metrics=metrics, blind_sha256=blind_pin,
                  individual_rows_exported=False, new_model_requests=0, competition_submission=False,
                  runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / RESULT, report), **report)), flush=True)


def build(role, out, blind_pin=None, version=1):
    panels = exact.panel_pins()
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    sources = [item[field] for item in panels.values() for field in ('ref', 'bridge')]
    constants = {key: globals()[key] for key in ('SEAL', 'PLAN', 'RESULT', 'POLICY', 'ARMS')}
    runtime = ['import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
               'from itertools import combinations\nfrom bisect import bisect_left,bisect_right\n'
               'from math import fsum,isclose,isfinite,inf,sqrt\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n'
               'import numpy as np\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
               common['METRIC_BOOTSTRAP'], functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
               functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               getsource(exact.write_json)]
    if role == 'blind':
        constants.update({key: getattr(graph, key) for key in ('PROTON', 'ELEMENT_MASS', 'MAX_ATOMS', 'MAX_BRIDGES',
                                                                 'MAX_RING_PAIRS', 'MAX_MASSES', 'MIN_FRAGMENT', 'MIN_LOSS')})
        constants.update(ARCHIVE_SEAL=exact.stage.ARCHIVE_SEAL, GPU_MANIFEST=exact.stage.GPU_MANIFEST,
                         BRIDGE_SEAL=exact.riken.base.BRIDGE_SEAL, SOURCE_SHA=exact.riken.base.V80_SHA, MODELS=('ice', 'gl'))
        runtime.extend((functions(HERE / 'npx_head_protection.py', ('rankings',)),
                        *map(getsource, (exact.native.bridge_scans, exact.native.payload_file, exact.riken.read_lane, exact.archived,
                                         graph.cut_class, graph.disconnect, graph.closed_shell, graph.fragments,
                                         chemistry, eligible_scans, score_products, competition_winner, cache_winner, blind))))
        slug, outputs, entry, competitions = SLUG + '-blind', [SEAL, PLAN], f'blind({panels!r})', []
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Expected the independently read back blind seal digest')
        loss = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
        truth_code, metadata = riken_truth.truth_emitter(loss)
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/{version}', RIKEN_RESULT=riken_truth.truth_source.RESULT)
        runtime.extend((functions(HERE / 'npx_head_protection.py', ('summary',)),
                        *map(getsource, (promoted_rank, ranks_for_case, grade))))
        sources = list(dict.fromkeys((constants['BLIND_REF'], panels['e18096']['score'], *metadata['kernel_sources'])))
        competitions = metadata['competition_sources']
        slug, outputs = SLUG + '-grade', [RESULT]
        entry = f'grade({panels!r}, {blind_pin!r}, {truth_code!r}, {loss["result_sha256"]!r})'
    code = '\n\n'.join((*runtime, '\n'.join(f'{key}={value!r}' for key, value in constants.items()), entry)) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                    kernel_sources=sources, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, metadata, code.encode(), dict(stage=role, device='CPU', outputs=outputs),
                         version=version if role == 'blind' else 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    parser.add_argument('--version', default=1, type=int)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
