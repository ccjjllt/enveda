"""Measure official identity occupancy in frozen literal LOTS Morgan heaps."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from los_parallel_weighted_morgan import HEAP_SEAL, HEAPS, SLATE_SEAL
from los_weighted_morgan_shortlist import ARMS, BUDGET, PROPOSAL_FILE, PROPOSAL_SEAL, ROOT, allocate
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
LIMITS = (100, 250, 500, 1000)
PREFIX = 'jiyujia/enveda-075-los-morgan-parallel-proof/1'
REPORT = 'los_heap_identity_pressure.json'


def structure_keys(batch):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    rows = []
    for literal in batch:
        official = identify(literal)
        mol = Chem.MolFromSmiles(literal) if official is not None else None
        if mol is None:
            rows.append((literal, None, None, None))
        else:
            stereo = Chem.MolToSmiles(mol, isomericSmiles=True)
            Chem.RemoveStereochemistry(mol)
            rows.append((literal, official, Chem.MolToSmiles(mol, isomericSmiles=False), stereo))
    return rows


def occupancy(rows, keys):
    seen, graphs, stereo = {}, set(), set()
    counts = Counter(dict.fromkeys(('slots', 'unique', 'invalid', 'same_isomeric_graph_alias',
                                   'same_nonstereo_graph', 'official_key_only', 'cross_formula_duplicate'), 0))
    for literal, formula in rows:
        counts['slots'] += 1
        identity, graph, isomer = keys[literal]
        if identity is None:
            counts['invalid'] += 1
            continue
        if identity not in seen:
            counts['unique'] += 1
            seen[identity] = formula
        else:
            counts['cross_formula_duplicate'] += seen[identity] != formula
            category = ('same_isomeric_graph_alias' if (identity, isomer) in stereo else
                        'same_nonstereo_graph' if (identity, graph) in graphs else 'official_key_only')
            counts[category] += 1
        graphs.add((identity, graph))
        stereo.add((identity, isomer))
    counts['duplicate'] = counts['slots'] - counts['unique'] - counts['invalid']
    counts['nonempty_groups'] = bool(counts['slots'])
    counts['groups_with_duplicate'] = bool(counts['duplicate'])
    counts['groups_with_full_1000_slots'] = counts['slots'] == BUDGET
    return counts


def prune_formula(rows, keys):
    selected, seen = [], set()
    for row in rows:
        identity = keys[row[2]][0]
        if identity is not None and identity not in seen:
            seen.add(identity)
            selected.append(row)
    return selected


def with_rates(counts):
    return dict(counts, duplicate_fraction=counts['duplicate'] / counts['slots'] if counts['slots'] else None)


def measure(out, spec, proposal_ref, proposal_pin):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from rdkit import rdBase
    from time import monotonic

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact competition chemistry version')
    started = monotonic()
    heap_path = mounted(spec['ref'].split('/')[1], HEAP_SEAL)
    frozen = checked(heap_path, spec['pin'])
    if (frozen['status'] != 'formula_heaps_sealed' or frozen['cases'] != 57 or frozen['budget'] != BUDGET
            or frozen['source_rows'] != spec['rows'] or frozen['inputs']['candidate_ref'] != spec['candidate_ref']
            or frozen['inputs']['candidate_sha256'] != spec['candidate_sha256']
            or frozen['inputs']['proposal_ref'] != proposal_ref or frozen['inputs']['proposal'] != proposal_pin):
        raise ValueError('The rank seal differs from the expected frozen source or proposal')
    heaps = checked(heap_path.with_name(HEAPS), frozen['heaps_sha256'])
    proposal_path = mounted(proposal_ref.split('/')[1], PROPOSAL_SEAL)
    proposal_seal = checked(proposal_path, proposal_pin)
    if proposal_seal['status'] != 'sealed' or proposal_seal['cases'] != len(heaps) or len(heaps) != 57:
        raise ValueError('Changed query census')
    proposals = checked(proposal_path.with_name(PROPOSAL_FILE), proposal_seal['proposal_sha256'])['per_query']
    if set(heaps) != set(proposals):
        raise ValueError('Formula heaps and proposals cover different query IDs')

    literals = set()
    for query, by_formula in heaps.items():
        arms = proposals[query]
        if set(arms) != set(ARMS) or any(len(fs) > 5 or len(fs) != len(set(fs)) for fs in arms.values()):
            raise ValueError('Invalid frozen proposal arm')
        if not by_formula.keys() <= {f for fs in arms.values() for f in fs}:
            raise ValueError('Heap contains an unproposed formula')
        for formula, rows in by_formula.items():
            if not rows or rows != sorted(rows, reverse=True) or len(rows) > BUDGET:
                raise ValueError('Heap priority, capacity or row count differs')
            names = {row[2] for row in rows}
            if len(names) != len(rows) or not all(isinstance(s, str) and s for s in names):
                raise ValueError('Heap literals must already be distinct and nonempty')
            literals.update(names)
    first = monotonic()
    names = sorted(literals)
    batches = (names[i:i+192] for i in range(0, len(names), 192))
    keys = {}
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context('spawn')) as pool:
        for records in pool.map(structure_keys, batches):
            for literal, official, graph, isomer in records:
                keys[literal] = (official, graph, isomer)
    key_seconds = monotonic() - first
    if set(keys) != literals:
        raise ValueError('Incomplete official identity map')

    formula_stats = {k: defaultdict(Counter) for k in LIMITS}
    heap_stats = {k: Counter() for k in LIMITS}
    arm_stats = {arm: Counter() for arm in ARMS}
    arm_refills = {arm: Counter() for arm in ARMS}
    replay = {}
    examples = {}
    for query, by_formula in heaps.items():
        replay[query] = {}
        candidates = {f: [(*row, f) for row in rows] for f, rows in by_formula.items()}
        unique = {f: prune_formula(rows, keys) for f, rows in candidates.items()}
        for formula, rows in candidates.items():
            for k in LIMITS:
                stat = occupancy(((r[2], formula) for r in rows[:k]), keys)
                formula_stats[k][formula].update(stat)
                heap_stats[k].update(stat)
        examples[query] = {}
        for arm, order in proposals[query].items():
            baseline = allocate(candidates, order, BUDGET)
            replay[query][arm] = baseline
            adjusted = allocate(unique, order, BUDGET)
            before = occupancy(((r['smiles'], r['formula']) for r in baseline), keys)
            after = occupancy(((r['smiles'], r['formula']) for r in adjusted), keys)
            arm_stats[arm].update(before)
            arm_refills[arm].update(after)
            difference = after['unique'] - before['unique']
            examples[query][arm] = dict(requested=len(baseline), effective=before['unique'], duplicate=before['duplicate'],
                                        recoverable_within_existing_heaps=difference)
    baseline_digest = sha256((json.dumps(replay, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()).hexdigest()
    if spec['shortlist_pin'] is not None:
        shortlist_seal = checked(heap_path.with_name(SLATE_SEAL), spec['shortlist_pin'])
        if shortlist_seal['shortlist_sha256'] != baseline_digest:
            raise ValueError('Replayed allocation differs from original literal shortlist bytes')

    result = dict(status='measured', scope='Blind heap occupancy only. No structure enumeration, weights, labels or ranking changes.',
                  rank=spec, heaps_sha256=frozen['heaps_sha256'], proposal=proposal_ref, proposal_pin=proposal_pin,
                  source_interval=frozen['interval'], distinct_literals=len(literals), replayed_shortlist_sha256=baseline_digest,
                  original_shortlist_reproduced=spec['shortlist_pin'] is not None,
                  key_seconds=key_seconds, elapsed_seconds=monotonic()-started,
                  definitions=dict(same_isomeric_graph_alias='Same canonical isomeric graph, different literal',
                                   same_nonstereo_graph='Same canonical graph after stereo removal, distinct isomeric graph',
                                   official_key_only='Same official identity, different non-stereochemical graph; includes tautomer merges',
                                   refills='Retain the best Morgan literal for each official key per formula, reallocate same 1,000 slots using only archived rows'),
                  by_heap_limit={k: with_rates(v) for k, v in heap_stats.items()},
                  by_formula={k: {f: with_rates(v) for f, v in sorted(group.items())} for k, group in formula_stats.items()},
                  by_arm={a: dict(baseline=with_rates(before), archived_reserve=with_rates(arm_refills[a]),
                                  additional_effective_slots=arm_refills[a]['unique']-before['unique'],
                                  queries_with_recovery=sum(q[a]['recoverable_within_existing_heaps'] > 0 for q in examples.values()))
                          for a, before in arm_stats.items()},
                  by_query=examples)
    emit(out / REPORT, result)


def build(out, source_kind):
    refs = ROOT / 'data/references'
    if source_kind == 'prefix':
        receipt = json.loads((refs / '075-e180-los-morgan-parallel-proof-2026-11-28.json').read_bytes())
        if (receipt['status'], receipt['proof_status'], receipt['proof']) != ('BYTE_IDENTICAL', 'COMPLETE', PREFIX):
            raise ValueError('The old prefix proof is not sealed')
        rank = receipt['formula_heaps_seal']
        spec = dict(ref=receipt['proof'], pin=receipt['artifact_sha256'][HEAP_SEAL], rows=75295,
                    shortlist_pin=receipt['artifact_sha256'][SLATE_SEAL], candidate_ref=rank['inputs']['candidate_ref'],
                    candidate_sha256=rank['inputs']['candidate_sha256'])
    else:
        receipt = json.loads((refs / '075-e180-los-rank-resolved-shard0-part0-2026-11-28.json').read_bytes())
        if receipt.get('rank_status') != 'COMPLETE' or receipt.get('rank') != 'jiyujia/enveda-075-los-morgan-parallel-5ad84f74b563/1':
            raise ValueError('Full Part0 rank is not approved by the existing verified watcher')
        rank = receipt['rank_seal']
        spec = dict(ref=receipt['rank'], pin=receipt['rank_seal_sha256'], rows=21884712,
                    shortlist_pin=None, candidate_ref=rank['inputs']['candidate_ref'],
                    candidate_sha256=rank['inputs']['candidate_sha256'])
    blind = json.loads((refs / '075-e180-los-blind-formula-prefix-2026-11-28.json').read_bytes())
    proposal_ref, proposal_pin = blind['proposal'], blind['proposal_seal_sha256']
    if (blind['proposal_status'] != 'COMPLETE' or any(not re.fullmatch(r'[a-f0-9]{64}', pin) for pin in
           (spec['pin'], spec['candidate_sha256'], proposal_pin)) or rank['inputs']['proposal'] != proposal_pin):
        raise ValueError('Failed to bind completed rank to blind proposal')

    bootstrap = run_path(str(ROOT / 'rounds/075-frontier/virtual_np/build.py'))
    definitions = '\n'.join(f'{key}={globals()[key]!r}' for key in
                            ('ARMS', 'BUDGET', 'HEAP_SEAL', 'HEAPS', 'SLATE_SEAL', 'PROPOSAL_FILE', 'PROPOSAL_SEAL', 'LIMITS', 'REPORT'))
    h = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ['checked', 'mounted', 'digest', 'emit'])
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ['identity_function'])
    worker = '\n\n'.join((
        'import json\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import sha256\nfrom heapq import heappush\nfrom pathlib import Path', definitions, h, identity,
        *(getsource(fn) for fn in (allocate, structure_keys, occupancy, prune_formula, with_rates, measure)),
        f"if __name__ == '__main__':\n    measure(Path('/kaggle/working'),{spec!r},{proposal_ref!r},{proposal_pin!r})"))
    compile(worker, 'heap_identity_worker.py', 'exec')
    source = f'''import os,subprocess,sys,tempfile
from pathlib import Path
inputs=Path('/kaggle/input')
{bootstrap['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='los-heap-identity-') as stage:
    worker=Path(stage)/'heap_identity_worker.py'
    worker.write_text({worker!r})
    env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,str(worker)],env=env,check=True)
'''
    slug = f'enveda-075-los-heap-identity-{source_kind}'
    compile(source, slug, 'exec')
    mounts = [spec['ref'], proposal_ref]
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=bootstrap['IMAGE'],
                    competition_sources=[], dataset_sources=[bootstrap['WHEEL']], kernel_sources=mounts)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return dict(runtime_sha256=sha256(source.encode()).hexdigest(), mounts=mounts, spec=spec)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source_kind', choices=('prefix', 'part0'))
    cli.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(**vars(cli.parse_args()))))
