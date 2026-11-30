"""Fit an isolated, fixed-candidate native-adduct residual against frozen FPNet."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from runpy import run_path


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e180-native-adduct-listwise-probe'
FEATURE_SEAL = 'native_fpnet_features_seal.json'
FEATURE_ARRAY = 'native_fpnet_features.npz'
FEATURE_ROSTER = 'native_fpnet_groups.parquet'
ALLOWED_IDS = 'native_fpnet_allowed_physical_ids.json'
CASE_POOL = 'native_adduct_decoys.parquet'
CASE_SEAL = 'native_adduct_decoys_seal.json'
IONS = ('[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-')
PANELS = {'MB110', 'E18057', 'E180121', 'NP234', 'WHUF'}
N_BITS = 10226
FOLD_MIN = {'train': (64, 8), 'validation': (20, 4)}
DECOYS = 16
FINGERPRINT_COLUMNS = 256
EMBEDDING_COLUMNS = 8
RIDGE = .05
WRONG_MAX_DA = 10.0
SEED = 'E180-native-adduct-listwise/v1'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def verify(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Frozen native-ranking input differs: {path.name}')
    return path


def mounted(inputs, ref, name):
    slug = ref.split('/')[1]
    path, = (p for p in inputs.rglob(name) if slug in p.parts)
    return path


def audited(seal):
    return (set(seal['panel_exclusions']) == PANELS
            and all(set(p) == {'official_identity', 'raw_connectivity', 'nonempty_generic_scaffold'}
                    and all(v == 0 for v in p.values()) for p in seal['panel_exclusions'].values()))


def read_data(inputs, feature_ref, feature_pin, candidate_ref, candidate_pin, shifts):
    import numpy as np
    import pyarrow.parquet as pq

    fpath = verify(mounted(inputs, feature_ref, FEATURE_SEAL), feature_pin)
    dpath = verify(mounted(inputs, candidate_ref, CASE_SEAL), candidate_pin)
    feature, decoys = (json.loads(p.read_bytes()) for p in (fpath, dpath))
    if (feature['status'] != 'sealed' or feature['stage'] != 'full' or decoys['status'] != 'sealed'
            or not audited(feature) or not audited(decoys) or not decoys['fold_disjoint']
            or feature['bits'] != N_BITS or feature['embedding_dim'] != 1024
            or decoys['allowed_physical_ids_sha256'] != feature['output_files'][ALLOWED_IDS]
            or decoys['c34_bits_sha256'] != feature['base_bits_sha256']
            or feature['packed_bitorder'] != 'big' or decoys['packed_bitorder'] != 'big'):
        raise ValueError('Expect five-panel-purged features and hard negatives bound to the same folds and basis')
    roster = pq.read_table(verify(fpath.with_name(FEATURE_ROSTER), feature['output_files'][FEATURE_ROSTER])).to_pylist()
    by_group = {(r['molecule_id'], r['adduct']): i for i, r in enumerate(roster)}
    if len(by_group) != len(roster) or len(roster) != feature['encoded_groups']:
        raise ValueError('Native feature groups must be unique and aligned')
    groups = defaultdict(dict)
    candidate_file = verify(dpath.with_name(CASE_POOL), decoys['output_files'][CASE_POOL])
    size = (N_BITS + 7) // 8
    basis_ref = {}
    for batch in pq.ParquetFile(candidate_file).iter_batches(batch_size=4096):
        for candidate in batch.to_pylist():
            key = candidate['molecule_id'], candidate['adduct']
            row = roster[by_group[key]]
            ident, fp = candidate['candidate_id'], candidate['packed_c34_fp']
            if (not re.fullmatch(r'[0-9a-f]{64}', ident) or ident == row['true_candidate_id']
                    or candidate['split'] != row['split'] or candidate['neutral_formula'] != row['neutral_formula']
                    or not row['truth_in_10ppm'] or len(fp) != size or fp[-1] & 63
                    or candidate['source_tier'] not in {'pc', 'delta_pc', 'growth_pc'} or candidate['source_row'] < 0):
                raise ValueError('Hard negative does not match its frozen native query, fold, or structure basis')
            center = row['measured_neutral_mass_da']
            observed = center + shifts[row['adduct']]
            if not abs(candidate['calc_neutral_mass'] - center) <= observed * 1e-5:
                raise ValueError('Hard negative violates the measured precursor window')
            prior = basis_ref.setdefault(ident, (row['split'], fp))
            if prior != (row['split'], fp) or ident in groups[key]:
                raise ValueError('Repeated hard negative differs in fold/fingerprint or occurs twice in a window')
            groups[key][ident] = fp

    features = verify(fpath.with_name(FEATURE_ARRAY), feature['output_files'][FEATURE_ARRAY])
    with np.load(features, allow_pickle=False) as data:
        logits, emb, truth = data['logit'], data['embedding'], data['true_fp']
    if (logits.shape != (len(roster), N_BITS) or emb.shape != (len(roster), 1024)
            or truth.shape != (len(roster), size) or truth.dtype != np.uint8 or np.any(truth[:, -1] & 63)
            or not np.isfinite(logits).all() or not np.isfinite(emb).all()):
        raise ValueError('Frozen structural/spectral feature arrays are malformed')
    selected, y, packed = [], [], []
    for key, cands in sorted(groups.items()):
        if key[1] not in IONS or len(cands) < DECOYS:
            continue
        i = by_group[key]
        label = roster[i]['true_candidate_id']
        candidates = sorted(cands, key=lambda cid: sha256((SEED + repr(key) + cid).encode()).digest())[:DECOYS]
        candidates = sorted([label, *candidates])
        selected.append(i)
        y.append(candidates.index(label))
        packed.append(b''.join(truth[i].tobytes() if c == label else cands[c] for c in candidates))
    rows = [roster[i] for i in selected]
    census = {}
    for field, (minimum, per_adduct) in FOLD_MIN.items():
        roster_fold = [r for r in rows if r['split'] == field]
        count = {a: len({r['molecule_id'] for r in roster_fold if r['adduct'] == a}) for a in IONS}
        census[field] = dict(identities=len({r['molecule_id'] for r in roster_fold}), per_adduct=count,
                             components=len({r['split_group'] for r in roster_fold}))
        if census[field]['identities'] < minimum or min(count.values()) < per_adduct:
            raise ValueError(f'Complete same-formula candidate groups too few for the fixed contrast: {census}')
    raw = np.frombuffer(b''.join(packed), dtype=np.uint8).reshape(len(rows), DECOYS + 1, size)
    return rows, logits[selected], emb[selected], np.asarray(y), np.unpackbits(raw, count=N_BITS, axis=2, bitorder='big'), census


def train_basis(x, fingerprints, train):
    import numpy as np

    variation = fingerprints[train].mean(axis=1)
    variation = (variation * (1 - variation)).mean(axis=0)
    selected = np.lexsort((np.arange(N_BITS), -variation))[:FINGERPRINT_COLUMNS]
    if variation[selected[-1]] <= 0:
        raise ValueError('The training candidate fingerprints contain too few discriminatory bit positions')
    mean = x[train].mean(0)
    _, singular, vt = np.linalg.svd(x[train] - mean, full_matrices=False)
    scale = singular[:EMBEDDING_COLUMNS] / np.sqrt(train.sum() - 1)
    if scale[-1] <= 1e-6:
        raise ValueError('Frozen spectrum feature directions are rank-deficient')
    frame = vt[:EMBEDDING_COLUMNS].T
    return selected, mean, frame, scale


def fit(base, fingerprint, design, y, weights):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    design = design.astype(np.float64)
    fingerprint = fingerprint.astype(np.float64)
    case = np.arange(len(y))
    shape = (design.shape[1], fingerprint.shape[2])
    weights = weights / weights.sum()

    def objective(coef):
        matrix = coef.reshape(shape)
        score = base + np.einsum('gkb,gb->gk', fingerprint, design @ matrix)
        z = logsumexp(score, axis=1)
        loss = weights @ (z - score[case, y]) + .5 * RIDGE * (coef @ coef)
        prob = np.exp(score - z[:, None])
        prob[case, y] -= 1
        gradient = design.T @ np.einsum('gk,gkb->gb', weights[:, None] * prob, fingerprint)
        return loss, gradient.ravel() + RIDGE * coef

    result = minimize(objective, np.zeros(shape[0] * shape[1]), method='L-BFGS-B', jac=True,
                      options={'maxiter': 120, 'ftol': 1e-9, 'gtol': 1e-6})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f'The fixed listwise objective did not converge: {result.message}')
    return result.x.reshape(shape), dict(iterations=int(result.nit), training_objective=float(result.fun))


def wrong_donors(rows):
    result = {}
    for i, row in enumerate(rows):
        if row['split'] != 'validation':
            continue
        candidates = [(abs(row['measured_neutral_mass_da'] - donor['measured_neutral_mass_da']),
                       donor['molecule_id'], j) for j, donor in enumerate(rows)
                      if donor['split'] == row['split'] and donor['adduct'] == row['adduct']
                      and donor['split_group'] != row['split_group']]
        if candidates:
            distance, _, j = min(candidates)
            if distance <= WRONG_MAX_DA:
                result[i] = j, distance
    return result


def metrics(rows, ranks, base=None):
    import numpy as np

    if not rows:
        return dict(groups=0, identities=0)
    total = Counter(r['molecule_id'] for r in rows)
    w = np.asarray([1. / total[r['molecule_id']] for r in rows])
    val = 1. / ranks
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['split_group']].append(i)
    summary = dict(identities=len(total), groups=len(rows), scaffold_components=len(groups),
                   mrr=float(np.average(val, weights=w)), top={k: int((ranks <= k).sum()) for k in (1, 5, 10)})
    if base is not None:
        delta = (val - 1. / base) * w
        sums = np.asarray([(delta[g].sum(), w[g].sum()) for g in groups.values()])
        sample = np.random.default_rng(1128).integers(len(groups), size=(2000, len(groups)))
        points = sums[sample].sum(1)
        summary['delta_mrr'] = float(delta.sum() / w.sum())
        summary['scaffold_paired_ci95'] = np.quantile(points[:, 0] / points[:, 1], [.025, .975]).tolist()
        summary['paired_top1'] = dict(gains=int(((ranks == 1) & (base != 1)).sum()), losses=int(((ranks != 1) & (base == 1)).sum()))
    return summary


def run(inputs, out, feature_ref, feature_pin, candidate_ref, candidate_pin, shifts):
    import csv
    from time import monotonic
    import numpy as np

    t0 = monotonic()
    rows, logits, embedding, y, raw, census = read_data(inputs, feature_ref, feature_pin, candidate_ref, candidate_pin, shifts)
    train = np.asarray([r['split'] == 'train' for r in rows])
    validation = np.flatnonzero(~train)
    if {r['split_group'] for r, t in zip(rows, train, strict=True) if t} & {
            rows[i]['split_group'] for i in validation}:
        raise ValueError('Train and validation contain the same physical scaffold component')
    ions = np.eye(len(IONS))[[IONS.index(r['adduct']) for r in rows]]
    selected, center, frame, scale = train_basis(embedding, raw, train)
    projected = np.clip(((embedding - center) @ frame) / scale, -5., 5.)
    design = np.column_stack((ions, projected))
    score = np.einsum('gkb,gb->gk', raw, logits)
    base = (score - score.mean(1, keepdims=True)) / np.maximum(1e-6, score.std(1, keepdims=True))
    basis = raw[:, :, selected].astype(np.float32)
    basis -= basis.mean(1, keepdims=True)
    counts = Counter(r['molecule_id'] for r, keep in zip(rows, train, strict=True) if keep)
    weights = np.asarray([1. / counts[r['molecule_id']] for r, keep in zip(rows, train, strict=True) if keep])
    prior, pmeta = fit(base[train], basis[train], ions[train], y[train], weights)
    residual, rmeta = fit(base[train], basis[train], design[train], y[train], weights)
    prior_score = base + np.einsum('gkb,gb->gk', basis, ions @ prior)
    residual_score = base + np.einsum('gkb,gb->gk', basis, design @ residual)
    wrong = wrong_donors(rows)
    wrong_groups = np.asarray(sorted(wrong), dtype=int)
    donor_groups = [wrong[i][0] for i in wrong_groups]
    wrong_design = np.column_stack((ions[wrong_groups], projected[donor_groups]))
    wrong_score = base[wrong_groups] + np.einsum('gkb,gb->gk', basis[wrong_groups], wrong_design @ residual)

    def ranks(arm, label):
        order = np.argsort(-arm, axis=1, kind='stable')
        return np.argmax(order == label[:, None], axis=1) + 1

    ranks_all = {k: ranks(a, y) for k, a in [('c34', score), ('adduct_prior', prior_score), ('spectral_residual', residual_score)]}
    wrong_ranks = ranks(wrong_score, y[wrong_groups])
    vrows = [rows[i] for i in validation]
    arms = {k: metrics(vrows, v[validation], ranks_all['c34'][validation]) for k, v in ranks_all.items()}
    arms['spectral_vs_prior'] = metrics(vrows, ranks_all['spectral_residual'][validation], ranks_all['adduct_prior'][validation])
    paired = [rows[i] for i in wrong_groups]
    m = {k: metrics(paired, rr[wrong_groups], ranks_all['c34'][wrong_groups]) for k, rr in ranks_all.items()}
    m['wrong_spectrum_residual'] = metrics(paired, wrong_ranks, ranks_all['c34'][wrong_groups])
    m['actual_vs_wrong'] = metrics(paired, ranks_all['spectral_residual'][wrong_groups], wrong_ranks)
    distances = np.asarray([distance for _, distance in wrong.values()])
    pairing = dict(covered_groups=len(wrong), total_validation_groups=len(validation), distinct_donors=len(set(donor_groups)),
                   max_allowed_distance_da=WRONG_MAX_DA, median_distance_da=float(np.median(distances)) if len(wrong) else None,
                   maximum_distance_da=float(distances.max()) if len(wrong) else None)
    weights_file = out / 'native_adduct_listwise_weights.npz'
    np.savez_compressed(weights_file, bit_columns=selected, mean=center, axes=frame, std=scale,
                        bias_only_weights=prior, residual_weights=residual, adducts=np.asarray(IONS))
    validation_file = out / 'native_adduct_listwise_validation.csv'
    wrong_table = dict(zip(wrong_groups, wrong_ranks, strict=True))
    with validation_file.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('molecule_id', 'adduct', 'scaffold_group', *ranks_all, 'wrong_spectrum_residual'))
        for i in validation:
            row = rows[i]
            writer.writerow((row['molecule_id'], row['adduct'], row['split_group'],
                             *(arr[i] for arr in ranks_all.values()), wrong_table.get(i, '')))
    result = dict(status='scored', feature_ref=feature_ref, feature_pin=feature_pin, candidate_ref=candidate_ref,
                  candidate_pin=candidate_pin, census=census, negative_budget=DECOYS,
                  spectral_projection_dimensions=EMBEDDING_COLUMNS, fitted_bit_columns=FINGERPRINT_COLUMNS, ridge=RIDGE,
                  optimization=dict(adduct_prior=pmeta, spectral_residual=rmeta), validation=arms,
                  validation_by_adduct={a: {k: metrics([r for r in vrows if r['adduct'] == a],
                      v[[i for i in validation if rows[i]['adduct'] == a]],
                      ranks_all['c34'][[i for i in validation if rows[i]['adduct'] == a]])
                      for k, v in ranks_all.items()} for a in IONS},
                  paired_wrong_spectrum=m, wrong_spectrum_pairing=pairing, seconds=monotonic() - t0,
                  hashes={p.name: digest(p) for p in (weights_file, validation_file)},
                  scope='Fixed same-formula measured-window isomer ranking within E180. Features/pool are isolated from '
                        'external panels; conditional true-formula/positive-present candidate evaluation. Correct-spectrum '
                        'and wrong-spectrum controls preserve the C34 base and candidate set. Ties use frozen candidate ID order.')
    (out / 'native_adduct_listwise_result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def build(out, feature_ref, feature_pin, candidate_ref, candidate_pin):
    refs = feature_ref, candidate_ref
    if any(not re.fullmatch(r'jiyujia/[\w-]+/[1-9]\d*', ref) for ref in refs) or feature_ref == candidate_ref:
        raise ValueError('The probe requires two exact, distinct private Kaggle kernel output versions')
    if any(not re.fullmatch(r'[0-9a-f]{64}', pin) for pin in (feature_pin, candidate_pin)):
        raise ValueError('Both upstream seals require exact SHA-256 values')
    import ast

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    original = (HERE.parent / 'source_rank_fusion/e180_precursor_transfer.py').read_text()
    names = {'PROTON', 'WATER', 'SHIFTS'}
    mass_code = '\n'.join(ast.get_source_segment(original, n) for n in ast.parse(original).body if isinstance(n, ast.Assign)
                          and any(getattr(t, 'id', None) in names for t in n.targets))
    script = Path(__file__).read_text().split('\ndef build(', maxsplit=1)[0]
    env = "import os\nfor k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='4'\n"
    program = env + script + '\n' + mass_code + f'\nrun(Path("/kaggle/input"),Path("/kaggle/working"),{feature_ref!r},{feature_pin!r},{candidate_ref!r},{candidate_pin!r},SHIFTS)\n'
    compile(program, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(program)
    meta = dict(id='jiyujia/' + SLUG, title=SLUG, language='python', kernel_type='script', code_file='run.py',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                kernel_sources=list(refs), dataset_sources=[], competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return sha256(program.encode()).hexdigest()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--feature-ref', required=True)
    cli.add_argument('--feature-pin', required=True)
    cli.add_argument('--candidate-ref', required=True)
    cli.add_argument('--candidate-pin', required=True)
    print(build(**vars(cli.parse_args())))
