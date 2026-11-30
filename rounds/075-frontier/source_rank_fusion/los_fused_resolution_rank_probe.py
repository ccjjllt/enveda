"""Measure one-pass strict resolution plus Morgan ranking on a frozen blind sample."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import los_full_formula_resolution as strict
import los_parallel_weighted_morgan as rank
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-los-fused-resolution-rank-proof'
RESULT = 'los_fused_resolution_rank_result.json'
SAMPLE = 'los_prefix_formula_candidates_seal.json'
ROWS = 75295


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Frozen source splice changed: {old}')
    return text.replace(old, new, 1)


def resolution_with_fingerprints():
    formula = once(getsource(strict.reference_formula), 'def reference_formula(', 'def formula_and_mol(')
    formula = once(formula, 'return "", "invalid_rdkit", 0, False',
                   'return "", "invalid_rdkit", 0, False, None, None')
    formula = once(formula, 'return CalcMolFormula(mol), "nonneutral", fragments, isotopic',
                   'return CalcMolFormula(mol), "nonneutral", fragments, isotopic, None, None')
    formula = once(formula, 'formula = hill(CalcMolFormula(mol))', 'observed = CalcMolFormula(mol)\n    formula = hill(observed)')
    formula = once(formula, 'fragments, isotopic\n', 'fragments, isotopic, mol, observed\n')

    resolve = once(getsource(strict.resolve_batch), 'def resolve_batch(', 'def resolve_with_fingerprints(')
    resolve = once(resolve, '    output = bytearray()', '    output = bytearray()\n    ranked = []')
    resolve = once(resolve, 'formula, status, components, isotopic = reference_formula(literal.decode("ascii"))',
                   'formula, status, components, isotopic, mol, observed = formula_and_mol(literal.decode("ascii"))')
    resolve = once(resolve, 'resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)\n',
                   'resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows, prepared)\n')
    resume = '    return (bytes(output), outcomes, diagnostics, eligible, time.process_time() - started,'
    resolve = once(resolve, resume, '''            # The second pass rejects a raw formula unequal to the strict Hill formula.
            ranked.append((ordinal, formula, literal.decode("ascii"), mol, 0 if observed == formula else 4))
    parsed = monotonic()
    _, _, generator, to_bytes = engine()
    unique = {literal: mol for _, _, literal, mol, status in ranked if status == 0}
    vectors = generator.GetFingerprints(tuple(unique.values()), numThreads=1) if unique else ()
    fingerprinted = monotonic()
    encodings = dict(zip(unique, map(to_bytes, vectors), strict=True))
    packed = b"".join(encodings[literal] for _, _, literal, _, status in ranked if status == 0)
    prepared = (bytes(item[4] for item in ranked), packed, len(unique), parsed - wall,
                fingerprinted - parsed, monotonic() - fingerprinted, time.process_time() - started,
                os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rows = [(ordinal, formula, literal) for ordinal, formula, literal, _, _ in ranked]
    return (bytes(output), outcomes, diagnostics, eligible, time.process_time() - started,''')
    resolve = once(resolve, '    started = time.process_time()', '    started = time.process_time()\n    wall = monotonic()')
    return formula, resolve


def sample_rows(path):
    previous = 0
    for ordinal, formula, literal in stream_rows(path):
        if ordinal <= previous or not literal:
            raise ValueError('Frozen candidate ordinals are not strictly increasing')
        yield ordinal, 'native', formula, literal.encode('ascii')
        previous = ordinal


def ordered_resolution(path, formulas, work, workers):
    batches = iter(bounded_batches(sample_rows(path)))
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        tasks = deque(pool.submit(work, batch, formulas) for batch in islice(batches, workers + 1))
        while tasks:
            result = tasks.popleft().result()
            if following := next(batches, None):
                tasks.append(pool.submit(work, following, formulas))
            yield result


def accumulate(audit, block, outcomes, diagnostics, eligible, cpu, rss, *_):
    audit['sha'].update(block)
    for lane in outcomes:
        audit['outcomes'][lane].update(outcomes[lane])
        audit['diagnostics'][lane].update(diagnostics[lane])
    audit['formula_totals'].update(eligible)
    audit['worker_cpu_seconds'] += cpu
    audit['worker_max_rss_kib'] = max(audit['worker_max_rss_kib'], rss)


def fused_batches(path, formulas, audit, workers, counts):
    for result in ordered_resolution(path, formulas, resolve_with_fingerprints, workers):
        accumulate(audit, *result)
        rows, prepared = result[-2:]
        counts['source_rows'] += len(rows)
        counts['range_rows'] += len(rows)
        if rows:
            counts['last_source_ordinal'] = rows[-1][0]
            yield rows, prepared


def summarize(audit):
    return dict(resolved_tsv_sha256=audit['sha'].hexdigest(),
                strict_outcomes={k: dict(v) for k, v in audit['outcomes'].items()},
                strict_diagnostics={k: dict(v) for k, v in audit['diagnostics'].items()},
                formula_totals=dict(audit['formula_totals']),
                worker_cpu_seconds=audit['worker_cpu_seconds'], worker_max_rss_kib=audit['worker_max_rss_kib'])


def compare(out, pins, expected, older, workers):
    ids, logits, bits, _, proposals, cache = frozen_inputs(pins)
    sample = checked(mounted(pins['candidate_ref'].split('/')[1], SAMPLE), expected['seal'])
    path = mounted(pins['candidate_ref'].split('/')[1], pins['candidate_file'])
    if (sample['status'] != 'sealed' or sample['sha256'] != pins['candidate_sha256']
            or sample['raw_tsv_sha256'] != expected['raw'] or sample['prefix_sha256'] != expected['prefix']
            or sample['totals']['emitted_rows'] != ROWS or digest(path) != pins['candidate_sha256']):
        raise ValueError('The prior sampled archive does not bind these candidate bytes')
    previous = checked(mounted(older['ref'].split('/')[1], HEAP_SEAL), older['seal'])
    if (previous['inputs'] != pins or previous['heaps_sha256'] != older['heaps']
            or previous['cache_array_sha256'] != cache['logits_sha256'] or previous['range_rows'] != ROWS):
        raise ValueError('Archived reference ranks use different rows or spectra')
    formulas = frozenset(formula_routes(ids, proposals))
    if set(sample['by_formula']) != formulas:
        raise ValueError('Sample formula universe differs from the pinned proposals')

    def audit():
        return dict(sha=sha256(HEADER), outcomes={k: Counter() for k in ('native','pending')},
                    diagnostics={k: Counter() for k in ('native','pending')}, formula_totals=Counter(),
                    worker_cpu_seconds=0., worker_max_rss_kib=0)

    control, fused = audit(), audit()
    with TemporaryDirectory(prefix='los-resolve-rank-proof-') as tmp:
        root = Path(tmp)
        resolved = root / 'resolved.tsv.gz'
        started = monotonic()
        with resolved.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=1,mtime=0) as writer:
            writer.write(HEADER)
            for result in ordered_resolution(path, formulas, resolve_batch, workers):
                writer.write(result[0])
                accumulate(control, *result)
        resolve_seconds = monotonic() - started
        control_heaps, control_clock = parallel_heaps(resolved, (1, None), ids, proposals, logits, bits, workers)
        control_elapsed = monotonic() - started
        started = monotonic()
        prepared = lambda counts: fused_batches(path, formulas, fused, workers, counts)
        fused_heaps, fused_clock = parallel_heaps(path, (1, None), ids, proposals, logits, bits, workers, prepared)
        fused_elapsed = monotonic() - started
        control_pins = [emit(root / name, payload) for name, payload in (
            ('control-heaps.json', control_heaps), ('control-slates.json', final_slates(control_heaps, ids, proposals)))]
        fused_pins = [emit(root / name, payload) for name, payload in (
            ('fused-heaps.json', fused_heaps), ('fused-slates.json', final_slates(fused_heaps, ids, proposals)))]

    control, fused = summarize(control), summarize(fused)
    semantic_fields = ('resolved_tsv_sha256', 'strict_outcomes', 'strict_diagnostics', 'formula_totals')
    exact = (all(control[k] == fused[k] for k in semantic_fields)
             and control['resolved_tsv_sha256'] == expected['raw'] and control_pins == fused_pins
             and control_pins == [older['heaps'], older['slates']]
             and control_clock['stats'] == fused_clock['stats']
             and control_clock['stats']['eligible_rows'] == ROWS)
    strict_calls = control['strict_diagnostics']['native']['rdkit_calls']
    fused_calls = fused['strict_diagnostics']['native']['rdkit_calls']
    rank_calls = control_clock['stats']['computed_fingerprints']
    if (strict_calls, fused_calls, rank_calls) != (ROWS, ROWS, ROWS):
        raise ValueError('The frozen probe does not have one distinct parse per eligible candidate per pass')
    emit(out / RESULT, dict(status='byte_identical' if exact else 'disagreement', inputs=pins, sample=expected,
                            reference=older, rows=ROWS, queries=len(ids), arms=len(ids)*len(ARMS),
                            control=control, fused=fused, control_sha256=control_pins, fused_sha256=fused_pins,
                            control_ranking=control_clock, fused_ranking=fused_clock,
                            control_seconds=control_elapsed, control_resolve_seconds=resolve_seconds,
                            fused_seconds=fused_elapsed, control_rdkit_calls=strict_calls+rank_calls,
                            fused_rdkit_calls=fused_calls, workers=workers,
                            scope=('Already eligible sampled rows revalidated as declared formulas. The pinned sample has '
                                   '1,078 accepted fallback-origin rows but carries no per-row lane flags or rejected rows. '
                                   'This timing does not measure complete physical lane verification or full-shard savings.')))


def build(out):
    refs = HERE.parents[2] / 'data/references'
    source = json.loads((refs / '075-e180-los-prefix-candidates-2026-11-28.json').read_bytes())
    reference = json.loads((refs / '075-e180-los-morgan-parallel-proof-2026-11-28.json').read_bytes())
    if source['status'] != 'SHORTLIST_SEALED' or reference['status'] != 'BYTE_IDENTICAL':
        raise ValueError('Require measured sample and original route parity')
    inputs = reference['formula_heaps_seal']['inputs']
    candidate = source['candidate_seal']
    if (inputs['candidate_ref'] != source['candidate'] or inputs['candidate_file'] != candidate['path']
            or inputs['candidate_sha256'] != candidate['sha256'] or candidate['totals']['emitted_rows'] != ROWS):
        raise ValueError('Candidate pins differ between historical runs')
    expected = dict(seal=source['candidate_seal_sha256'], raw=candidate['raw_tsv_sha256'], prefix=candidate['prefix_sha256'])
    older = dict(ref=reference['proof'], seal=reference['artifact_sha256'][rank.HEAP_SEAL],
                 heaps=reference['formula_heaps_seal']['heaps_sha256'], slates=reference['shortlist_seal']['shortlist_sha256'])
    mounts = [inputs['candidate_ref'], inputs['cache_ref'], inputs['proposal_ref'], older['ref']]
    symbols = ('ARMS','ARRAY','BIT_PIN','BUDGET','C34_SEAL','DISPOSITIONS','E180_PINS','HEAP_SEAL','MORGAN_BITS',
               'N_BITS','PROPOSAL_FILE','PROPOSAL_SEAL','QUERY_PIN','ROW_BYTES','SEAL')
    constants = '\n'.join(f'{k}={getattr(rank,k)!r}' for k in symbols)
    strict_constants = '\n'.join(f'{k}={getattr(strict,k)!r}' for k in ('HEADER','BATCH_LITERAL_BYTES'))
    rank_source = once(getsource(rank.parallel_heaps), 'raw_bits, workers):', 'raw_bits, workers, prepared_batches=None):')
    rank_source = once(rank_source, '    batches = candidate_batches(path, interval, routes, counts)\n'
                       '    for rows, prepared in ordered_fingerprints(batches, workers):',
                       '    batches = (ordered_fingerprints(candidate_batches(path, interval, routes, counts), workers)\n'
                       '               if prepared_batches is None else prepared_batches(counts))\n'
                       '    for rows, prepared in batches:')
    strict_batches = once(getsource(strict.bounded_batches), 'len(batch) == BATCH', 'len(batch) == STRICT_BATCH')
    helpers = functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked','mounted','digest','emit','hill'))
    sources = (rank.stream_rows, rank.selected_weights, rank.sparse_scores, rank.keep_candidate, rank.allocate,
               rank.frozen_inputs, rank.engine, rank.candidate_batches, rank.validate_and_fingerprint,
               rank.ordered_fingerprints, rank.formula_routes, rank.final_slates, strict.reference_formula,
               strict.init_worker, strict.resolve_batch, sample_rows, ordered_resolution, accumulate, fused_batches,
               summarize, compare)
    worker = '\n\n'.join((
        'import csv,gzip,json,os,re,resource\nfrom collections import Counter,defaultdict,deque\n'
        'from concurrent.futures import ProcessPoolExecutor\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from heapq import heappush,heapreplace\nfrom itertools import islice\nfrom multiprocessing import get_context\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic,process_time',
        constants, strict_constants,
        f'BATCH={rank.BATCH}\nSTRICT_BATCH={strict.BATCH}\nROWS={ROWS}\nRESULT={RESULT!r}\nSAMPLE={SAMPLE!r}',
        helpers, *(getsource(fn) for fn in sources), strict_batches, rank_source, *resolution_with_fingerprints(),
        f'if __name__ == "__main__":\n    compare(Path("/kaggle/working"),{inputs!r},{expected!r},{older!r},3)',
    ))
    compile(worker, 'los_fused_probe.py', 'exec')
    runtime = run_path(str(HERE.parent / 'virtual_np/build.py'))
    script = f'''import os,subprocess,sys,tempfile
from pathlib import Path
inputs=Path('/kaggle/input')
{runtime['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='los-fused-probe-') as directory:
    path=Path(directory)/'los_fused_probe.py'
    path.write_text({worker!r})
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,str(path)],env=env,check=True)
'''
    compile(script, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out/'run.py').write_text(script)
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=runtime['IMAGE'],
                competition_sources=[], dataset_sources=[runtime['WHEEL']], kernel_sources=mounts)
    (out/'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    return dict(runtime_sha256=sha256(script.encode()).hexdigest(), mounts=mounts, sample=expected, reference=older)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(cli.parse_args().out)))
