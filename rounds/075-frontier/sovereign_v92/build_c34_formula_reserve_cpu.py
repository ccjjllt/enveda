"""Compare blind predicted-formula reservations at the original C34 search budget."""

import argparse
import hashlib
import json
from pathlib import Path

from build_c34_shortlist_trace_cpu import inject
from build_deep_attrition_cpu import REBASE, REBASE_SHA
from build_e217_paired_scan_cpu import PANEL_SOURCES, pick_functions
from build_missing_catalogue_cpu import RUNNER as CATALOGUE, SLUG as MISS_SLUG
from build_negative_c34_complement_cpu import native_c34_bundle, ODDS_RUNNER
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave48-c34-formula-reserve'

RESERVE = r'''
from functools import lru_cache
from itertools import zip_longest
import json


@lru_cache(maxsize=1)
def formula_hints():
    with open(os.environ['EN_C34_FORMULA_HINTS']) as stream:
        return json.load(stream)


def list_at_budget(members, score_cache, smis, pop, z):
    chem, bits = _W['chem'], _W['bits']
    for i in members:
        if i not in score_cache:
            packed = chem.raw_fingerprint(smis[i])
            score_cache[i] = None if packed is None else float(packed[bits].astype(np.float32) @ z)
    members = np.asarray([i for i in members if score_cache[i] is not None], dtype=np.int64)
    if not len(members):
        return []
    fz = np.asarray([score_cache[i] for i in members])
    score = (fz - fz.mean()) / (fz.std() + 1e-9) + _POP_LAM * pop[members]
    accepted = {}
    for local in np.argsort(-score, kind='stable'):
        literal = smis[members[local]]
        key = chem.score_key(literal)
        if key is not None and key not in _W['pool_keys']:
            accepted.setdefault(key, literal)
            if len(accepted) == K:
                break
    return list(accepted.values())


def compare_reserves(base, protected, sc1, valid, formulas, hints, smis, pop, z, indices, scores):
    by_score = lambda i: (-sc1[i], i)
    before = set(map(int, base))
    outside = sorted((int(i) for i in np.flatnonzero(valid) if i not in before), key=by_score)
    removable = sorted((i for i in before if i not in protected), key=by_score, reverse=True)
    available = [[i for i in outside if formulas.get(i) == formula] for formula in hints]
    candidates = [i for row in zip_longest(*available) for i in row if i is not None]
    reserve_size = min(len(base) // 5, len(removable), len(candidates))
    if not reserve_size:
        return dict(swaps=0, formula=[], coarse_tail=[])
    fixed = before - set(removable[:reserve_size])
    seeds = {'formula': candidates[:reserve_size], 'coarse_tail': outside[:reserve_size]}
    cache = dict(zip(indices, scores, strict=True))
    alternatives = {arm: list_at_budget(sorted(fixed | set(added)), cache, smis, pop, z) for arm, added in seeds.items()}
    return dict(swaps=reserve_size, **alternatives)
'''

RUNNER = r'''
from hashlib import file_digest, sha256
from collections import Counter
from tempfile import TemporaryDirectory

ARMS = ('stock_c34', 'formula', 'coarse_tail')
PROTON = 1.007276466621


def freeze(panel, mount, archive, scratch):
    root = find_file(mount, 'koushik_stock.csv').parent
    stock = read_csv_rankings(root / 'koushik_stock.csv')
    before = read_csv_rankings(root / 'submission_before_vt.csv')
    virtual = root / 'vt_lists.json'
    pools = json.loads(virtual.read_bytes()) if virtual.is_file() else {}
    hints, frozen = {}, {}
    for mid, record in archive.items():
        slate = record['slates']['vtchk_v90s2_e1']
        sources = stock[mid], before[mid], (pools.get(mid) or {}).get('smiles', ())
        forms = [formula for _, formula in resolve(slate[:5], sources) if formula]
        hints[mid] = list(dict.fromkeys(forms))[:3]
        maximum = record['meta']['library_max']
        guard = bool(record['meta']['apex_hit'] or maximum is None or maximum >= .825)
        frozen[mid] = dict(stock=slate, guard=guard, formulas=hints[mid])
    hint_path = scratch / 'frozen_formula_hints.json'
    hint_path.write_text(json.dumps(hints, separators=(',', ':')))
    query_path = scratch / 'queries.parquet'
    scans = pd.read_parquet(root / 'effective_query_spectra.parquet')
    if set(scans['molecule_id'].astype(str)) != frozen.keys():
        raise ValueError(f'{panel} frozen ranking and measured spectra disagree')
    scans.to_parquet(query_path, index=False)
    return frozen, hint_path, query_path


def digests(values, exclude):
    available = {}
    for literal in values:
        try:
            key, _ = official_digest_and_scaf(literal)
        except (AssertionError, RuntimeError, ValueError):
            continue
        if key not in exclude:
            available.setdefault(key, None)
    return list(available)


def rank(values, key):
    return values.index(key) + 1 if key in values else 0


def reciprocal(position):
    return 1. / position if position else 0.


def grade(rows):
    if not rows:
        return dict(n=0)
    _, clusters = np.unique([row['scaffold'] for row in rows], return_inverse=True)
    sizes = np.bincount(clusters)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    denom = sizes[draws].sum(axis=1)
    arms = {}
    for arm in ARMS:
        first_ranks = [row['arms'][arm]['recall_rank'] for row in rows]
        delta = np.asarray([row['arms'][arm]['delta'] for row in rows])
        sums = np.bincount(clusters, weights=delta)
        arms[arm] = dict(recall={str(k): sum(0 < r <= k for r in first_ranks) for k in (1, 5, 25, 100)},
                         delta=float(delta.mean()), ci95=np.quantile(sums[draws].sum(axis=1) / denom, [.025, .975]).tolist(),
                         new_top25=sum(row['arms'][arm]['recovered'] for row in rows))
    return dict(n=len(rows), changed_budget=sum(bool(r['reserved']) for r in rows),
                predicted_formula_hits=sum(r['formula_hit'] for r in rows), arms=arms)


rebase_path = find_file(REBASE_MOUNT, 'deep_rebase_baseline_slates.json')
archive = json.loads(checked(rebase_path, BASELINE_PIN).read_bytes())[PANEL]
provenance = {}
with TemporaryDirectory(prefix='c34-formula-reserve-') as folder:
    scratch = Path(folder)
    frozen, hint_path, query_path = freeze(PANEL, PANEL_MOUNT, archive, scratch)
    POP_ENV['EN_C34_FORMULA_HINTS'] = str(hint_path)
    _, native = c34(INPUT, scratch, scratch, query_path, AUTHORED, provenance)
    seal = digest(scratch / 'native_head_c34_original.json')
    print('[c34-formula-reserve] sealed', len(native), seal, flush=True)

truths, _ = labels(PANEL_MOUNT, find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet'))
catalogue = json.loads(checked(find_file(MISS_MOUNT, 'missing_catalogue_report.json'), MISS_PIN).read_bytes())
inside_window = {row['mid'] for row in catalogue['rows'] if row['panel'] == PANEL and row['within_10ppm']}
details = []
for mid, item in frozen.items():
    target, truth_smiles, scaffold = truths[mid]
    candidates = native.get(mid, {})
    base = item['stock']
    alternative = candidates.get('reserve_results', {})
    stock_candidates = candidates.get('pc', [])
    by_arm = {'stock_c34': stock_candidates}
    by_arm.update({arm: alternative[arm] if alternative.get('swaps') else stock_candidates for arm in ARMS[1:]})
    baseline = rank(base, target)
    arms = {}
    for arm, structures in by_arm.items():
        outsiders = digests(structures, set(base))
        amended = base
        if outsiders and not item['guard'] and len(base) >= 5:
            amended = base[:4] + outsiders[:1] + base[4:24]
        after = rank(amended, target)
        arms[arm] = dict(recall_rank=rank(outsiders, target), delta=reciprocal(after) - reciprocal(baseline),
                         recovered=after > 0 and baseline == 0)
    formula = CalcMolFormula(Chem.MolFromSmiles(truth_smiles))
    details.append(dict(mid=mid, scaffold=scaffold, base_rank=baseline, reserved=alternative.get('swaps', 0),
                        formula_hit=formula in item['formulas'], arms=arms))
result = dict(status='SCORED', competition_submission=False, panel=PANEL, n=len(details), prediction_sha256=seal,
              baseline_sha256=BASELINE_PIN, catalogue_report_sha256=MISS_PIN, inputs=provenance,
              slices=dict(all=grade(details), stock_absent=grade([row for row in details if not row['base_rank']]),
                          known_catalogue_misses=grade([row for row in details if row['mid'] in inside_window])),
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'c34_formula_reserve_report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
print('[c34-formula-reserve] done', json.dumps(result['slices']), flush=True)
'''


def modify_worker(code):
    base, marker, source = code['probe_core2.py'].partition('# ---- v17 patch:')
    if not marker:
        raise ValueError('Expected the pinned C34 popularity patch')
    source = inject(source, '    for i, s in enumerate(smis):\n        m = Chem.MolFromSmiles(s)\n        if m is None:\n            continue\n        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True\n    sc1 = E @ z_e',
                    '''    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    hints = formula_hints().get(mid, [])
    formulas = {}
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
        if hints:
            formula = CalcMolFormula(m)
            if formula in hints:
                formulas[i] = formula
    sc1 = E @ z_e''')
    source = inject(source, '    if use_pop and _POP_UNION > 0:\n', '    protected = set()\n    if use_pop and _POP_UNION > 0:\n')
    source = inject(source, '        top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])',
                    '        pop_slots = np.argpartition(-pp, ku - 1)[:ku]\n        protected = set(map(int, pop_slots))\n'
                    '        top1 = np.union1d(top1, pop_slots)')
    final = "    diag['top_pop'] = float(out_p[0]) if out_p else 0.0\n"
    source = inject(source, final, final + "    diag['reserve_results'] = compare_reserves(\n"
                    '        top1, protected, sc1, ok, formulas, hints, smis, pop, z, idx, fz)\n')
    code['probe_core2.py'] = base + marker + source + '\n' + RESERVE
    runner = code['pc_runner.py']
    code['pc_runner.py'] = inject(runner, 'promotion_evidence=d.get(\'promotion_evidence\', {}), **extra[mid])',
                                   'promotion_evidence=d.get(\'promotion_evidence\', {}), '
                                   'reserve_results=d.get(\'reserve_results\', {}), **extra[mid])')


def build(out, control, catalogue_report, panel):
    settings, helpers = native_c34_bundle(control)
    modify_worker(settings['AUTHORED'])
    derive = pick_functions(EXCLUSIVE, ('candidate_identity', 'read_csv_rankings', 'resolve'))
    helpers += '\n\n' + derive + '\n\n' + pick_functions(PHASE6A_RUNNER, ('peak_signature',))
    helpers += '\n\n' + pick_functions(CATALOGUE, ('labels',))
    miss = f'qingyu1232/{MISS_SLUG}/1'
    settings.update(HELPERS=helpers, PANEL=panel, PANEL_MOUNT=PANEL_SOURCES[panel].split('/')[1],
                    REBASE_MOUNT=REBASE.split('/')[1], BASELINE_PIN=REBASE_SHA, MISS_MOUNT=MISS_SLUG,
                    MISS_PIN=hashlib.sha256(catalogue_report.read_bytes()).hexdigest())
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble + RUNNER
    slug = f'{SLUG}-{panel}'
    compile(entry, slug, 'exec')
    compile(helpers, 'formula_reserve_helpers', 'exec')
    for name, source in settings['AUTHORED'].items():
        compile(source, name, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'qingyu1232/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=[settings[key] for key in ('ASSET', 'POPULARITY', 'FOLD', 'WHEEL')]
                + ['aryanawasthiteykik/casmi26-e180-not-in-train/2'], kernel_sources=[REBASE, miss, PANEL_SOURCES[panel]])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--catalogue-report', type=Path, required=True)
    parser.add_argument('--panel', choices=tuple(PANEL_SOURCES), required=True)
    args = parser.parse_args()
    build(args.out, args.control, args.catalogue_report, args.panel)
