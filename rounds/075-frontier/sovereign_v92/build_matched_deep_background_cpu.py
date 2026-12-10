"""Measure v90 deep-pool correction with three separately matched background spectra."""

import argparse
import ast
import base64
import json
from pathlib import Path
import zlib

from build_0531_negative_rrf_notebook import V90_SHA
from build_deep_background_cpu import RESERVOIR_SHA, RUNNER as BACKGROUND, panel_bundle
from build_deep_fragment_retrieval_cpu import DEEP_SOURCE, RUNNER as DEEP_RUNNER
from build_e217_paired_scan_cpu import CKPT, HERE, SCORER_SOURCE, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave29-matched-deep-background-cpu'


RUNNER = r'''
import base64
import zlib

import torch

module_dir = Path('/tmp/enveda_v90_matched_background')
module_dir.mkdir(parents=True, exist_ok=True)
for name, encoded in MODULES.items():
    (module_dir / name).write_bytes(zlib.decompress(base64.b64decode(encoded)))
sys.path.insert(0, str(module_dir))

from features_v90 import parse_adduct, parse_ce, parse_instrument
from inference_v90 import ScorerV90

checkpoint = find_file(CHECKPOINT_MOUNT, CKPT)
with checkpoint.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == CHECKPOINT_SHA
torch.set_num_threads(4)
scorer = ScorerV90(checkpoint.parent, checkpoint=CKPT, device='cpu')

pool_identity = lru_cache(40000)(mol_info)
ARMS = ('raw', 'archive_background', 'matched_background', 'matched_permuted', 'wrong_only', 'retrieval_prior')
DEPTHS = (1, 5, 20)
FRACTIONS = (.25, 1.)
N_DONORS = 3


def query_tables():
    queries = {}
    for panel, mount in PANEL_MOUNTS.items():
        path = find_file(mount, 'effective_query_spectra.parquet', optional=True)
        if path:
            frame = pd.read_parquet(path)
        else:
            frame = query_parquet_from_ice_in(find_file(mount, 'ice_in.json'))
        queries[panel] = {str(mid): qrows_to_v90_specs(rows)[0] for mid, rows in frame.groupby('molecule_id', sort=False)}
    return queries


def scan_metadata(scan):
    aid, _, _, _, sign = parse_adduct(scan['adduct'])
    family = parse_instrument(scan['instrument_type'])
    energy, known, _, _ = parse_ce(scan['collision_energy'])
    masses = np.asarray(scan['ms2_mzs'], dtype=float)
    intensities = np.asarray(scan['ms2_normalized_intensities'], dtype=float)
    valid = np.isfinite(masses) & np.isfinite(intensities) & (masses > 0) & (intensities > 0)
    peaks = masses[valid]
    peak_weights = intensities[valid]
    top = np.argsort(-peak_weights, kind='stable')[:24]
    tokens = frozenset(np.rint(peaks[top] * 100).astype(int))
    return aid, sign, family, energy if known else None, tokens


def donor_bank(queries):
    banks = defaultdict(list)
    for panel, data in queries.items():
        for mid, scans in data.items():
            for index, scan in enumerate(scans):
                aid, sign, family, energy, tokens = scan_metadata(scan)
                if aid > 0 and family > 0 and sign > 0 and len(tokens) >= 6 and math.isfinite(scan['precursor_mz']):
                    banks[aid, family].append((panel, mid, index, scan, energy, tokens))
    return banks


def matched_sets(panel, mid, scans, banks):
    bank_sets = [[] for _ in range(N_DONORS)]
    matches = []
    for scan in scans:
        aid, sign, family, energy, tokens = scan_metadata(scan)
        if sign <= 0 or not tokens or not math.isfinite(scan['precursor_mz']):
            return [], []
        eligible = []
        for peer, other, idx, donor, donor_energy, donor_tokens in banks.get((aid, family), ()):
            if (peer, other) == (panel, mid):
                continue
            distance = abs(donor['precursor_mz'] - scan['precursor_mz'])
            if not .05 <= distance <= 12.:
                continue
            overlap = len(tokens & donor_tokens) / min(len(tokens), len(donor_tokens))
            if overlap >= .85:
                continue
            diff_energy = abs(energy - donor_energy) if energy is not None and donor_energy is not None else 1.
            eligible.append((distance + 10. * diff_energy, distance, peer, other, idx, donor))
        seen = set()
        choices = []
        for _, distance, peer, other, idx, donor in sorted(eligible, key=lambda item: item[:5]):
            if (peer, other) not in seen:
                seen.add((peer, other))
                choices.append((distance, peer, other, idx, donor))
            if len(choices) == N_DONORS:
                break
        if len(choices) != N_DONORS:
            return [], []
        for group, (distance, peer, other, idx, donor) in zip(bank_sets, choices, strict=True):
            group.append({**scan, 'ms2_mzs': donor['ms2_mzs'],
                          'ms2_normalized_intensities': donor['ms2_normalized_intensities']})
            matches.append((distance, peer, other, idx))
    return bank_sets, matches


def score_pool(panel, mid, case, extra, scans, donors):
    is_positive = bool(scans) and all(parse_adduct(scan['adduct'])[-1] > 0 for scan in scans)
    pool = merge_pool(case, extra)
    stock = sorted((c for c in pool if c['stock'] is not None), key=lambda c: c['stock'])
    outside = [c for c in pool if c['stock'] is None]
    row = dict(panel=panel, mid=mid, stock=[c['key'] for c in stock], positive_only=is_positive,
               outside={c['key']: c['depth'] for c in outside}, can_compare=False, candidates=[],
               shortlists={name: [] for name in ARMS}, priority=None)
    library = case['library_max']
    if not is_positive or library is None or not math.isfinite(library) or library >= .825 or len(stock) < 5 or not outside:
        return row
    inputs, matches = matched_sets(panel, mid, scans, donors)
    if not inputs:
        return row

    pool = stock + outside
    anchor = slice(0, len(stock))
    tail = slice(len(stock), None)
    candidates = [c['smiles'] for c in pool]
    real = scaled(np.asarray([c['real'] for c in pool]), anchor)
    old = scaled(np.asarray([c['wrong'] for c in pool]), anchor)
    null = [scorer.score_candidates(group, candidates) for group in inputs]
    scorer._mol_cache.clear()
    if not all(np.isfinite(result).all() for result in null):
        row['nonfinite'] = True
        return row
    center = np.median([scaled(result, anchor)[tail] for result in null], axis=0)
    penalty = .5 * np.clip(center, 0., 2.)
    old_penalty = .5 * np.clip(old[tail], 0., 2.)
    seed = int(hashlib.sha256(f'{panel}/{mid}'.encode()).hexdigest()[:16], 16)
    ids = [c['key'] for c in outside]
    scores = dict(raw=real[tail], archive_background=real[tail] - old_penalty, matched_background=real[tail] - penalty,
                  matched_permuted=real[tail] - np.random.default_rng(seed).permutation(penalty),
                  wrong_only=center, retrieval_prior=[-c['depth'] for c in outside])
    for arm, values in scores.items():
        order = sorted(range(len(outside)), key=lambda i: (-values[i], outside[i]['depth'], ids[i]))[:max(DEPTHS)]
        row['shortlists'][arm] = [ids[i] for i in order]
    row.update(can_compare=True, candidates=ids, priority=float(real[tail].max() - real[:5].max()),
               matches=matches, nearest_mz=[distance for distance, *_ in matches])
    return row


archive = find_file(RESERVOIR_MOUNT, 'b2_deep_v90_raw_scores.json').read_bytes()
assert hashlib.sha256(archive).hexdigest() == RESERVOIR_SHA
pools = json.loads(archive)
queries = query_tables()
banks = donor_bank(queries)
rows = []
for panel, data in queries.items():
    domain = pools['regime1'][panel]
    if set(domain) != set(data):
        raise ValueError(f'{panel} archived spectra and deep candidate rosters differ')
    for mid, case in domain.items():
        extra = pools['regime2_mb110'].get(mid, {}) if panel == 'mb110' else {}
        rows.append(score_pool(panel, mid, case, extra, data[mid], banks))
    print('[matched-deep-background] panel', panel, len(domain),
          sum(r['panel'] == panel and r['can_compare'] for r in rows), flush=True)
assert len(rows) == 391
blind = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
pin = hashlib.sha256(blind).hexdigest()
(OUT / 'matched_deep_background_predictions.json').write_bytes(blind)
print('[matched-deep-background] sealed', pin, flush=True)
all_mz = [distance for row in rows for distance in row.get('nearest_mz', ())]
report = dict(status='SCORED', competition_submission=False, reservoir_sha256=RESERVOIR_SHA, predictions_sha256=pin,
              model_sha256=CHECKPOINT_SHA, n=len(rows), n_matched=sum(bool(r['can_compare']) for r in rows),
              nonfinite=sum(bool(r.get('nonfinite')) for r in rows), median_donor_distance=float(np.median(all_mz)) if all_mz else None,
              donor_policy='Three different query IDs per recipient scan, same modeled ion and instrument family within 12 m/z; preserve target precursor and acquisition metadata.',
              results=grade(rows), elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'matched_deep_background_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
for group in ('all', 'enveda', 'external'):
    d = report['results'][group]
    print('[matched-deep-background] DONE', group, json.dumps(dict(eligible=d['eligible'], shortlist=d['shortlist'],
          slots={slot: {arm: score['delta'] for arm, score in place['arms'].items()}
                 for slot, place in d['placement'].items()})), flush=True)
'''


def build(out):
    helpers, mounts, sources = panel_bundle()
    b2 = HERE.parent / 'phase6_breakthrough' / 'build_b2_deep_v90.py'
    parsed = ast.parse(b2.read_text())
    literals = next(ast.literal_eval(node.value) for node in parsed.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == 'RUNNER' for target in node.targets))
    parsing = pick_functions(literals, ('query_parquet_from_ice_in', 'qrows_to_v90_specs'))
    adducts = next(ast.literal_eval(node.value) for node in ast.parse(literals).body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'ADDUCT_OFFSET' for target in node.targets))
    weights_dir = HERE.parent / 'scorer_v90'
    modules = {name: base64.b64encode(zlib.compress((weights_dir / name).read_bytes(), 9)).decode()
               for name in ('features_v90.py', 'model_v90.py', 'inference_v90.py')}
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, RESERVOIR_MOUNT=DEEP_SOURCE.split('/')[1],
                    RESERVOIR_SHA=RESERVOIR_SHA, CHECKPOINT_MOUNT=SCORER_SOURCE.split('/')[1], CKPT=CKPT,
                    CHECKPOINT_SHA=V90_SHA, MODULES=modules, ADDUCT_OFFSET=adducts)
    preamble = DEEP_RUNNER.split('exec(FRAGMENT_MODULE', 1)[0]
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n'
    entry += preamble + '\n' + parsing + '\n' + pick_functions(BACKGROUND, ('merge_pool', 'scaled', 'grade')) + '\n' + RUNNER
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[*sources, SCORER_SOURCE])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
