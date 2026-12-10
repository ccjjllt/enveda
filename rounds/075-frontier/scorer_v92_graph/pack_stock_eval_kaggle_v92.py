"""Compare GraphSpec and frozen v90 on the same five source-held candidate lists."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sovereign_v92'))
from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, PANEL_SOURCES, RUNNER as PAIR_RUNNER
from build_e217_paired_scan_cpu import SCORER_SOURCE, pick_functions
from build_negative_ion_odds_cpu import RUNNER as ODDS_RUNNER
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave23-graphspec-cpu-stock-eval'
V90_SHA = '6d2c0a5b598a65aa16bb27c3448b6d07e2b3b93d66bce61ad355fc3a7aed23b1'
RIKEN_SOURCE = 'jiyujia/enveda-075-riken-pc-guard-v80-archive/1'
RIKEN_LABELS = 'jiyujia/enveda-075-riken-pc-guard-blind-score/1'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'


RUNNER = r'''
import importlib.util
import pyarrow.compute as _pc
import pyarrow.parquet as pq

torch.set_num_threads(4)


@lru_cache(maxsize=30000)
def identity_formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return '', ''
    formula = CalcMolFormula(mol)
    Chem.RemoveStereochemistry(mol)
    canonical = _TAUT.Canonicalize(mol)
    atoms = defaultdict(int)
    for atom in canonical.GetAtoms():
        if atom.GetAtomicNum() != 1:
            atoms[atom.GetSymbol()] += 1
    payload = json.dumps([Chem.MolToInchiKey(canonical)[:14], sorted(atoms.items())], separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest(), formula


def query_peers(groups):
    exemplars = {mid: (str(scans[0]['adduct']), float(scans[0]['precursor_mz']))
                 for mid, scans in groups.items()
                 if scans and math.isfinite(float(scans[0]['precursor_mz']))}
    peers = {}
    for mid, (adduct, prec) in exemplars.items():
        pool = [(abs(prec - other_prec), peer) for peer, (other_adduct, other_prec) in exemplars.items()
                if peer != mid and other_adduct == adduct]
        if pool:
            peers[mid] = min(pool)[1]
    return peers


def same_formula_order(slate, formulas, scores, query_scale=None):
    ordered = list(slate)
    by_formula = defaultdict(list)
    for index, formula in enumerate(formulas[:5]):
        if formula:
            by_formula[formula].append(index)
    for positions in by_formula.values():
        if len(positions) < 2:
            continue
        group = np.asarray(scores)[:, positions]
        if not np.isfinite(group).all():
            continue
        spread = group.std(axis=1, keepdims=True) if query_scale is None else query_scale
        logits = (group - group.mean(axis=1, keepdims=True)) / np.maximum(1e-6, spread)
        rank = np.argsort(-logits.mean(axis=0), kind='stable')
        for slot, chosen in zip(positions, rank):
            ordered[slot] = slate[positions[chosen]]
    return ordered


def candidate_scale(*scores):
    spreads = []
    for score in scores:
        finite = score[np.isfinite(score)]
        low, high = np.quantile(finite, [.10, .90]) if len(finite) > 1 else (0., 0.)
        spreads.append(max(1e-6, high - low))
    return np.asarray(spreads)[:, None]


def load_models():
    target = find_file(TRAINER_MOUNT, 'best_validation_model.pt')
    v90 = find_file(V90_MOUNT, 'best_validation_model.pt')
    with v90.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == V90_SHA
    with target.open('rb') as stream:
        target_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    bundle = Path('/tmp/enveda_graph_stock_v90')
    bundle.mkdir()
    for name, source in V90_MODULES.items():
        (bundle / name).write_text(source)
    for name in ('best_validation_model.pt', 'config_used.json', 'config.json'):
        source = v90.with_name(name)
        if source.is_file():
            (bundle / name).symlink_to(source)
    return (_load_v90_scorer(bundle, v90.name, 'cpu'),
            _load_v90_scorer(target.parent, target.name, 'cpu'), target_sha)


def freeze(v90, graph):
    rows = []
    for panel, mount in PANEL_MOUNTS.items():
        csv_path = find_file(mount, 'koushik_stock.csv')
        root = csv_path.parent
        stock = _read_csv_rankings(csv_path)
        assert len(stock) == SIZES[panel]
        spectra = root / 'effective_query_spectra.parquet'
        queries = pd.read_parquet(spectra) if spectra.is_file() else _read_ice_queries(root / 'ice_work/ice_in.json')
        groups = {str(mid): group.to_dict('records') for mid, group in queries.groupby('molecule_id', sort=False)}
        peers = query_peers(groups)
        evidence = pd.read_parquet(root / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
        library = evidence.groupby(evidence.molecule_id.astype(str)).library_max.max().to_dict()
        apex_before, apex_after = root / 'submission_pre_apex_extlib.csv', root / 'pc_guard_post_apex.csv'
        before = _read_csv_rankings(apex_before) if apex_before.is_file() else {}
        after = _read_csv_rankings(apex_after) if apex_after.is_file() else {}
        for mid, ranked in stock.items():
            unique = {}
            for smiles in ranked:
                key, formula = identity_formula(smiles)
                if key:
                    unique.setdefault(key, (formula, smiles))
            keys = list(unique)
            forms = [item[0] for item in unique.values()]
            smiles = [item[1] for item in unique.values()]
            lm = float(library.get(mid, float('nan')))
            apex_hit = bool(before.get(mid) and after.get(mid) and before[mid][0] != after[mid][0])
            guarded = apex_hit or not math.isfinite(lm) or lm >= .825
            arms = ('stock', 'v90', 'graph', 'mixed', 'graph_wrong', 'mixed_wrong', 'mixed_margin', 'mixed_margin_wrong')
            slates = dict.fromkeys(arms, keys)
            peer = peers.get(mid)
            if not guarded and len(keys) >= 2:
                v90_real = v90.score_candidates(groups[mid], smiles)
                real = graph.score_candidates(groups[mid], smiles)
                wrong = graph.score_candidates(groups[peer], smiles) if peer else np.full(len(keys), np.nan)
                for arm, scores in (('v90', (v90_real,)), ('graph', (real,)), ('mixed', (v90_real, real)),
                                    ('graph_wrong', (wrong,)), ('mixed_wrong', (v90_real, wrong))):
                    slates[arm] = same_formula_order(keys, forms, scores)
                for arm, scores in (('mixed_margin', (v90_real, real)), ('mixed_margin_wrong', (v90_real, wrong))):
                    slates[arm] = same_formula_order(keys, forms, scores, candidate_scale(*scores))
                if peer is None:
                    slates['mixed_wrong'] = slates['v90']
                    slates['mixed_margin_wrong'] = slates['v90']
            rows.append(dict(panel=panel, mid=mid, slates=slates, guarded=guarded, has_peer=peer is not None,
                             top5_formulas=forms[:5]))
        print('[graph-stock-eval]', panel, len(stock), flush=True)
    payload = json.dumps(rows, allow_nan=False, separators=(',', ':')).encode()
    (OUT / 'graph_stock_blind.json').write_bytes(payload)
    return rows, hashlib.sha256(payload).hexdigest()


def summarize(rows):
    if not rows:
        return dict(n=0)
    rank = {arm: np.asarray([row['ranks'][arm] for row in rows]) for arm in rows[0]['ranks']}
    reciprocal = {arm: 1 / np.where(values > 0, values, np.inf) for arm, values in rank.items()}
    groups = np.unique([row['scaffold'] for row in rows], return_inverse=True)[1]
    sizes = np.bincount(groups)
    draws = np.random.default_rng(20261210).integers(len(sizes), size=(4000, len(sizes)))
    results = {}
    for arm, values in rank.items():
        delta = reciprocal[arm] - reciprocal['stock']
        versus_v90 = reciprocal[arm] - reciprocal['v90']
        sums = np.bincount(groups, weights=versus_v90)
        interval = np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975])
        results[arm] = dict(mrr25=float(reciprocal[arm].mean()), delta_stock=float(delta.mean()),
                            delta_v90=float(versus_v90.mean()), ci95_vs_v90=interval.tolist(),
                            top1=int((values == 1).sum()), top5=int(((values > 0) & (values <= 5)).sum()),
                            new_top1=int(((rank['stock'] != 1) & (values == 1)).sum()),
                            lost_top1=int(((rank['stock'] == 1) & (values != 1)).sum()))
    top5_witnesses = len([row for row in rows if 2 <= row['ranks']['stock'] <= 5])
    eligible = [row for row in rows if row['head_same_formula']]
    return dict(n=len(rows), arms=results, headroom=dict(truth_at_rank_2_to_5=top5_witnesses,
                same_formula_as_head=len(eligible), different_formula_from_head=top5_witnesses - len(eligible),
                same_formula_and_unprotected=sum(not row['guarded'] for row in eligible)))


v90, graph, graph_sha = load_models()
rows, frozen_pin = freeze(v90, graph)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
train_pq = find_file(COMPETITION, 'train.parquet')
riken = {row['mid']: dict(slates=row['slates']) for row in rows if row['panel'] == 'riken80'}
truths = {panel: bind_e180_truth(PANEL_MOUNTS[panel], compact) for panel in ('e180121', 'e18096')}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth(), riken80=bind_riken_truth(riken))
assert len(rows) == 471
for row in rows:
    key, row['scaffold'] = truths[row['panel']][row['mid']]
    row['ranks'] = {arm: slate.index(key) + 1 if key in slate else 0 for arm, slate in row['slates'].items()}
    slot = row['ranks']['stock']
    formulas = row['top5_formulas']
    row['head_same_formula'] = bool(2 <= slot <= 5 and formulas[0] and formulas[slot - 1] == formulas[0])
groups = {panel: [row for row in rows if row['panel'] == panel] for panel in PANEL_MOUNTS}
groups.update(all=rows, enveda=groups['e180121'] + groups['e18096'],
              paired_unprotected=[row for row in rows if row['has_peer'] and not row['guarded']])
report = dict(status='SCORED', competition_submission=False, graph_checkpoint_sha256=graph_sha,
              v90_checkpoint_sha256=V90_SHA, frozen_sha256=frozen_pin, elapsed_s=time.monotonic() - START,
              results={name: summarize(group) for name, group in groups.items()})
(OUT / 'graph_stock_eval_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[graph-stock-eval] DONE', json.dumps(report['results']['enveda']), flush=True)
'''


def build(out, trainer):
    graph_eval = (HERE / 'eval_5panel_v92.py').read_text()
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(graph_eval, ('_read_csv_rankings', '_read_ice_queries', '_load_v90_scorer')),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature', 'bind_e180_truth',
                                                           'bind_pluskal_truth', 'bind_riken_truth', 'bind_mb110_truth'))))
    panels = {**PANEL_SOURCES, **EXTERNAL_PANELS, 'riken80': RIKEN_SOURCE}
    mounts = {panel: ref.split('/')[1] for panel, ref in panels.items()}
    baselines = ('features_v90.py', 'model_v90.py', 'inference_v90.py')
    modules = {name: (HERE.parent / 'scorer_v90' / name).read_text() for name in baselines}
    preamble = ODDS_RUNNER.split('exec(HELPERS, globals())', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    settings = dict(PANEL_MOUNTS=mounts, SIZES=dict(e180121=121, e18096=96, pluskal64=64, mb110=110, riken80=80),
                    TRAINER_MOUNT=trainer.split('/')[1], V90_MOUNT=SCORER_SOURCE.split('/')[1], V90_SHA=V90_SHA,
                    V90_MODULES=modules, COMPETITION=COMPETITION)
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble
    entry += '\n\n' + helpers + '\n' + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                competition_sources=[COMPETITION],
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[*panels.values(), *EXTERNAL_LABELS, RIKEN_LABELS, SCORER_SOURCE, trainer])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trainer', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    build(args.out, args.trainer)
