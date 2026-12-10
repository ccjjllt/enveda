"""Replay frozen deep-pool scores at equal candidate insertion budgets on Kaggle."""

import argparse
import base64
import importlib.util
import json
import zlib
from pathlib import Path

from build_deep_fragment_retrieval_cpu import RUNNER as DEEP_RUNNER
from build_e217_paired_scan_cpu import EXTERNAL_LABELS, PANEL_SOURCES, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave16-deep-fragment-budget-cpu'
REBASE_SLUG = 'enveda-075-wave20-deep-fragment-rebase-cpu'
FROZEN = 'qingyu1232/enveda-075-wave13-deep-fragment-cpu/2'
FEATURES_SHA = 'e5027b7557af9b55a9c7e767db284a08727eb06b4ebff219578a1a4f186a2dba'
CHECKPOINT = 'qingyu1232/enveda-075-scorer-v90-benchmark/1'
CHECKPOINT_SHA = '6d2c0a5b598a65aa16bb27c3448b6d07e2b3b93d66bce61ad355fc3a7aed23b1'


RUNNER = '''
SLOT = 5
BUDGETS = (0.10, 0.25, 1.0)

feature_file = find_file(FROZEN_MOUNT, 'deep_fragment_features.json')
raw = feature_file.read_bytes()
assert hashlib.sha256(raw).hexdigest() == FEATURES_SHA
rows = json.loads(raw)
del raw
assert len(rows) == 391
original = json.loads(feature_file.with_name('deep_fragment_report.json').read_bytes())
assert original['features_sha256'] == FEATURES_SHA

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items()}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
for row in rows:
    row['truth'], row['scaffold'] = truths[row['panel']][row['mid']]
    row['rank'] = next((i for i, k in enumerate(row['stock'], 1) if k == row['truth']), 0)

groups = {'enveda': [r for r in rows if r['panel'].startswith('e180')],
          'external': [r for r in rows if not r['panel'].startswith('e180')]}
diagnostics = {}
for holdout, learn in (('enveda', 'external'), ('external', 'enveda')):
    exclusion = {(key, r[key]) for r in groups[holdout] for key in ('truth', 'scaffold')}
    fit_rows = [r for r in groups[learn] if all((key, r[key]) not in exclusion for key in ('truth', 'scaffold'))]
    fitted = {}
    for arm in ('neural', 'raw', 'selective'):
        weights, counts = train(fit_rows, arm)
        ref = original['folds'][holdout][arm]
        assert counts == ref['queries_by_panel']
        assert np.allclose(weights, ref['weights'], atol=1e-6, rtol=1e-5), (holdout, arm)
        fitted[arm] = weights
    eligible = []
    for row in groups[holdout]:
        if not row['can_compare']:
            continue
        row['proposals'] = {a: move(row, w, a) for a, w in fitted.items()}
        row['proposals']['wrong'] = move(row, fitted['selective'], 'selective', 'wrong')
        eligible.append(row)
    eligible.sort(key=lambda r: (-r['proposals']['neural'][1], r['panel'], r['mid']))
    diagnostics[holdout] = {
        arm: dict(utility_quantiles=np.quantile([r['proposals'][arm][1] for r in eligible], [0., .5, .9, 1.]).tolist(),
                  challenger_hits=sum(r['truth'] == r['proposals'][arm][0] for r in eligible))
        for arm in ('neural', 'raw', 'selective', 'wrong')
    }
    for fraction in BUDGETS:
        limit = math.ceil(len(eligible) * fraction)
        ids = {(r['panel'], r['mid']) for r in eligible[:limit]}
        for row in groups[holdout]:
            active = (row['panel'], row['mid']) in ids
            row.setdefault('moves', {}).update({f'{arm}_{fraction:g}': row['proposals'][arm][0] if active else None
                                                 for arm in ('neural', 'raw', 'selective', 'wrong')})

res = {}
for slot in (3, 5):
    SLOT = slot
    sections = {**groups, 'all': rows, **{p: [r for r in rows if r['panel'] == p]
                                         for p in ('e180121', 'e18096', 'pluskal64', 'mb110')}}
    res[str(slot)] = {name: evaluate(group) for name, group in sections.items()}
report = dict(status='SCORED', competition_submission=False, n=len(rows), features_sha256=FEATURES_SHA,
              cache_weights_reproduced=True, budget_fractions=BUDGETS, diagnostics=diagnostics,
              groups=res, elapsed_s=time.monotonic() - START)
(OUT / 'deep_fragment_budget_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[deep-budget] DONE', json.dumps({slot: {name: v['arms']['selective_0.25']['delta']
                                              for name, v in group.items() if name in ('enveda', 'external')}
                                       for slot, group in res.items()}), flush=True)
'''


BASELINE_LOAD = '''
import torch
from inference_v90 import ScorerV90

sys.path.insert(0, str(find_file('casmi26-glacier', 'gl_fuse.py').parent))
import gl_fuse

torch.set_num_threads(n_workers)
v90_ckpt = find_file(CHECKPOINT_MOUNT, 'best_validation_model.pt')
with v90_ckpt.open('rb') as handle:
    assert hashlib.file_digest(handle, 'sha256').hexdigest() == CHECKPOINT_SHA
scorer_v90 = ScorerV90(v90_ckpt.parent, checkpoint=v90_ckpt.name, device='cpu')
scorer_v90._mol_cache = v90_mol_cache
'''

BASELINE_EXPORT = '''
        p_out[mid] = dict(meta={'library_max': _r5(pr["lib_max"][mid]),
                                'apex_hit': bool(pr["apex_hit"][mid])},
                          slates={stage: list(dict.fromkeys(smi_digest[s] for s in ranked if s in smi_digest))[:25]
                                  for stage, ranked in (('stock', pr["stock"][mid]),
                                                        ('vtchk_exp355', sl_vtchk_exp355),
                                                        ('vtchk_v90s2_e1', sl_vtchk_v90s2_e1))})
    export_panels[pname] = p_out

assert sum(map(len, export_panels.values())) == 391
payload = json.dumps(export_panels, allow_nan=False, separators=(',', ':')).encode()
(OUT / 'deep_rebase_baseline_slates.json').write_bytes(payload)
print('[deep-rebase] baseline sealed', hashlib.sha256(payload).hexdigest(), flush=True)
'''

REBASE_RUNNER = '''
from collections import Counter

baseline_raw = (OUT / 'deep_rebase_baseline_slates.json').read_bytes()
baseline_sha = hashlib.sha256(baseline_raw).hexdigest()
baseline_panels = json.loads(baseline_raw)
del baseline_raw

SLOT = 5
BASELINES = ('stock', 'vtchk_exp355', 'vtchk_v90s2_e1')
ARMS = ('neural', 'raw', 'selective', 'wrong')


def transport(row, case, stage):
    slate = case['slates'][stage]
    assert len(slate) <= 25 and len(set(slate)) == len(slate)
    present = set(slate)
    rank = next((idx for idx, key in enumerate(slate, 1) if key == row['truth']), 0)
    lib = case['meta']['library_max']
    protected = case['meta']['apex_hit'] or lib is None or lib >= .825
    possible = row['can_compare'] and len(slate) >= SLOT and not protected
    fresh = {key: value for key, value in row['outside'].items() if key not in present}
    moves = {}
    availability = Counter()
    for budget in BUDGETS:
        candidates = {arm: row['moves'][f'{arm}_{budget:g}'] for arm in ARMS}
        common = possible and all(key and key not in present for key in candidates.values())
        for arm, key in candidates.items():
            nominal = possible and key is not None
            availability[f'{arm}_{budget:g}_already_listed'] += int(nominal and key in present)
            moves[f'{arm}_{budget:g}'] = key if nominal and key not in present else None
            moves[f'{arm}_{budget:g}_matched'] = key if common else None
    return dict(row, stock=slate, rank=rank, outside=fresh, can_compare=possible, moves=moves,
                apex_protected=bool(case['meta']['apex_hit']), library_protected=protected,
                already_listed=availability, old_truth_in_new_slate=row['rank'] == 0 and rank > 0)


rebased = {}
sections = {**groups, 'all': rows, **{p: [r for r in rows if r['panel'] == p]
                                      for p in ('e180121', 'e18096', 'pluskal64', 'mb110')}}
for stage in BASELINES:
    stage_rows = {(row['panel'], row['mid']): transport(row, baseline_panels[row['panel']][row['mid']], stage)
                  for row in rows}
    rebased[stage] = {}
    for name, section in sections.items():
        transported = [stage_rows[row['panel'], row['mid']] for row in section]
        summary = evaluate(transported)
        already_listed = Counter()
        for row in transported:
            already_listed.update(row['already_listed'])
        summary.update(already_listed=dict(already_listed),
                       library_protected=sum(row['library_protected'] for row in transported),
                       apex_protected=sum(row['apex_protected'] for row in transported),
                       already_recovered_truth=sum(row['old_truth_in_new_slate'] for row in transported))
        rebased[stage][name] = summary

report = dict(status='SCORED', competition_submission=False, n=len(rows), insertion_rank=SLOT,
              original_features_sha256=FEATURES_SHA, rebuilt_baseline_sha256=baseline_sha,
              rebased_checkpoint_sha256=CHECKPOINT_SHA,
              policy='Reuse fixed Wave-16 proposals and matched base budgets, without refitting on rebased lists',
              stages=rebased, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'deep_fragment_rebase_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[deep-rebase]', json.dumps({stage: {name: result['arms']['selective_1_matched']['delta']
                                        for name, result in summaries.items()
                                        if name in ('enveda', 'external', 'all')}
                                   for stage, summaries in rebased.items()}), flush=True)
'''


def baseline_builder():
    root = Path(__file__).resolve().parent.parent / 'scorer_v90'
    spec = importlib.util.spec_from_file_location('blind_baseline', root / 'pack_five_panel_blind.py')
    blind = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(blind)
    source = blind.BLIND_RUNNER
    setup = source.split('# 6. Import torch AFTER fork pool closes', 1)[0]
    start = setup.index('        ch = _e004_channels(e004, mid)\n')
    end = setup.index('    parity_checks[pname] =', start)
    setup = setup[:start] + '\n' + setup[end:]
    start = source.index('t_score = time.time()')
    end = source.index('        # Extract e004 channels', start)
    loop = source[start:end].replace('for pname in ("e180121", "e18096", "pluskal64", "riken80", "mb110"):', 'for pname in PANELS:')
    panels = {name: cfg for name, cfg in blind.PANELS.items() if name != 'riken80'}
    modules = {name: base64.b64encode(zlib.compress((root / name).read_bytes(), 9)).decode()
               for name in blind.V90_MODULES}
    settings = dict(PANELS=panels, EMBEDDED_MODULES=modules, CHECKPOINT_MOUNT=CHECKPOINT.split('/')[1],
                    CHECKPOINT_SHA=CHECKPOINT_SHA)
    runner = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n'
    runner += setup + BASELINE_LOAD + '\n'
    runner += pick_functions(source, ('rerank_terminal_same_formula',)) + '\n\n' + loop + BASELINE_EXPORT
    compile(runner, 'rebuild_strong_slates', 'exec')
    return runner, [cfg['archive_ref'] for cfg in panels.values()]


def build(out, owner, rebase=False):
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                                           'bind_pluskal_truth', 'bind_mb110_truth'))))
    preamble = DEEP_RUNNER.split("exec(FRAGMENT_MODULE, globals())", 1)[0]
    evaluator = pick_functions(DEEP_RUNNER, ('design', 'train', 'move', 'rr', 'evaluate'))
    mounts = {panel: ref.split('/')[1] for panel, ref in PANEL_SOURCES.items()}
    slug = REBASE_SLUG if rebase else SLUG
    entry = (f'HELPERS = {helpers!r}\nFROZEN_MOUNT = {FROZEN.split("/")[1]!r}\n'
             f'FEATURES_SHA = {FEATURES_SHA!r}\nPANEL_MOUNTS = {mounts!r}\n'
             + preamble + '\n' + evaluator + '\n')
    dataset_sources = ['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2']
    kernel_sources = [FROZEN, *PANEL_SOURCES.values(), *EXTERNAL_LABELS]
    if rebase:
        baseline, archive_refs = baseline_builder()
        entry += f'\nCHECKPOINT_SHA = {CHECKPOINT_SHA!r}\n'
        entry += ("baseline_script = Path('/tmp/enveda_rebuild_strong_slates.py')\n"
                  f"baseline_script.write_text({baseline!r})\n"
                  "subprocess.run([sys.executable, str(baseline_script)], check=True)\n")
        dataset_sources.append('ahmedberatozer/casmi26-glacier/1')
        kernel_sources = list(dict.fromkeys([*kernel_sources, *archive_refs, CHECKPOINT]))
    entry += RUNNER
    if rebase:
        entry += REBASE_RUNNER
    compile(entry, slug, 'exec')
    compile(helpers, 'deep_budget_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=dataset_sources, kernel_sources=kernel_sources)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--owner', default='qingyu1232')
    parser.add_argument('--rebase', action='store_true')
    args = parser.parse_args()
    build(args.out, args.owner, args.rebase)
