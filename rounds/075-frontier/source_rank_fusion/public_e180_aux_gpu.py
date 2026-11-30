"""Fit candidate-aware models on public Enveda-180 measured isomer pairs."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import native_reciprocal_pair_fit as paired


HERE = Path(__file__).resolve().parent
SOURCE = 'royalacecat/casmi26-enveda180-zenodo-ccby4/1'
SOURCE_FILE = 'enveda-180-filtered.parquet'
SOURCE_SHA = 'e578c6f401605cc29250c9c7c93d0016b044f6b8d4dc9c7e05f4adbb9efde256'
RELEASE = 'https://zenodo.org/records/21346580'
LICENSE = 'https://creativecommons.org/licenses/by/4.0/'
SLUGS = {'qingyu1232': ('enveda-public-isomer-hplus', ('[M+H]+',)),
         'zhuating': ('enveda-public-isomer-native-adduct', ('[M-H]-', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+'))}
ALIASES = {'[M+H-H2O]+': '[M-H2O+H]+', '[M+H3N+H]+': '[M+NH4]+'}
MIN_SIMILARITY = 0.15
HARD_SIMILARITY = 0.40
TRAIN_CAP, VALID_CAP = 4096, 480
MAX_NEIGHBORS = 64
RESULT = 'public_e180_aux_gpu_result.json'
ROWS = 'public_e180_aux_gpu_rows.json'


def bucket(value, size):
    return int.from_bytes(sha256(('public-enveda-180/20261129/' + value).encode()).digest()[:8], 'little') % size


def one_recorded_ev(raw, mode):
    if isinstance(raw, (list, tuple)):
        if len(raw) != 1:
            return None
        raw = raw[0]
    if not isinstance(raw, (str, int, float)):
        return None
    value = re.fullmatch(r'\s*([+-]?\d+(?:\.\d+)?)\s*(?:eV)?\s*', str(raw).strip().strip('[]()'), re.I)
    if value is None:
        return None
    energy = float(value.group(1))
    energy = abs(energy) if mode == 'negative' else energy
    return energy if isfinite(energy) and 0 < energy <= 200 else None


def scan_metadata(path, adducts):
    import pyarrow.parquet as pq

    fields = ['inchikey', 'smiles', 'adduct', 'ionmode', 'pepmass', 'collision_energies', 'instrument']
    scans, identities, census = {}, set(), Counter()
    start = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=fields, batch_size=8192):
        for local, raw in enumerate(batch.to_pylist()):
            adduct = ALIASES.get(raw['adduct'], raw['adduct'])
            if adduct not in adducts or raw['instrument'] != 'Bruker timsTOF Pro 2':
                continue
            census['source_adduct_instrument'] += 1
            key = str(raw['inchikey']).split('-', 1)[0]
            if len(key) != 14 or not key.isupper() or not raw['smiles'] or bucket(key, 2):
                continue
            mode = 'positive' if adduct.endswith('+') else 'negative'
            if mode not in str(raw['ionmode']).lower():
                continue
            energy = one_recorded_ev(raw['collision_energies'], mode)
            precursor = raw['pepmass']
            if energy is None or not isinstance(precursor, (int, float)) or not isfinite(precursor) or precursor <= 0:
                continue
            scans.setdefault((key, adduct, energy), (start + local, float(precursor), raw['smiles']))
            identities.add(key)
        start += len(batch)
    census.update(source_rows=start, eligible_metadata_scans=len(scans), sampled_raw_identities=len(identities))
    return scans, census


def collect_edges(scans):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    fingerprints = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT, includeChirality=False)

    @lru_cache(maxsize=16000)
    def describe(smiles):
        m = Chem.MolFromSmiles(smiles)
        if m is None or len(Chem.GetMolFrags(m)) != 1 or Chem.GetFormalCharge(m) != 0 or m.GetNumAtoms() > 128:
            return None
        Chem.RemoveStereochemistry(m)
        canonical = taut.Canonicalize(m)
        a, b = [Chem.MolToInchiKey(x)[:14] for x in (m, canonical)]
        if min(map(len, (a, b))) != 14:
            return None
        scopes = set()
        for x in (m, canonical):
            scaffold = MurckoScaffold.GetScaffoldForMol(x)
            if not scaffold.GetNumAtoms():
                scaffold = x
            scopes.add(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold), isomericSmiles=False))
        return b, frozenset((a, b)), frozenset(scopes), rdMolDescriptors.CalcMolFormula(canonical), fingerprints.GetFingerprint(canonical)

    # Prescreen the published identities by native precursor before computing fingerprints.
    mass_groups = defaultdict(list)
    for (raw, adduct, energy), scan in scans.items():
        mass_groups[adduct, energy].append((scan[1], raw, scan[0], scan[2]))
    matches = {}
    counts = Counter()
    for (adduct, energy), observations in sorted(mass_groups.items()):
        observations.sort()
        for i, (mass, raw, offset, smiles) in enumerate(observations):
            if i + 1 >= len(observations) or observations[i + 1][0] > mass * (1 + 1e-5):
                continue
            left = describe(smiles)
            if left is None:
                continue
            for other_mass, other, other_offset, other_smiles in observations[i + 1:i + 1 + MAX_NEIGHBORS]:
                if other_mass > mass * (1 + 1e-5):
                    break
                if other == raw:
                    continue
                right = describe(other_smiles)
                if right is None or left[0] == right[0] or left[3] != right[3] or left[1] & right[1]:
                    continue
                similarity = DataStructs.TanimotoSimilarity(left[4], right[4])
                counts['exact_chemistry_edges'] += 1
                counts['edges_ge_040'] += similarity >= HARD_SIMILARITY
                if not MIN_SIMILARITY <= similarity < 1:
                    continue
                candidates = sorted(((left[0], frozenset((*left[1], raw)), left[2], offset, left[4]),
                                     (right[0], frozenset((*right[1], other)), right[2], other_offset, right[4])))
                if candidates[0][1] & candidates[1][1]:
                    continue
                key = candidates[0][0], candidates[1][0]
                ppm = (other_mass - mass) / mass * 1e6
                preference = -similarity, ppm, energy, adduct, offset, other_offset
                existing = matches.get(key)
                if existing is None or preference < existing[0]:
                    matches[key] = preference, left[3], candidates, (mass + other_mass) / 2
    counts['distinct_available_pairs'] = len(matches)
    return sorted(matches.values(), key=lambda item: item[0]), counts


def choose_split(edges):
    def choose(role, cap, held_aliases, held_cores):
        chosen, used, per_formula = [], set(held_aliases), Counter()
        for edge in edges:
            _, formula, candidates, _ = edge
            validation_formula = bucket('formula/' + formula, 5) == 0
            if validation_formula != (role == 'held') or per_formula[formula] >= 6:
                continue
            aliases = set().union(*(candidate[1] for candidate in candidates))
            cores = set().union(*(candidate[2] for candidate in candidates))
            if aliases & used or cores & held_cores:
                continue
            used.update(aliases)
            per_formula[formula] += 1
            chosen.append(edge)
            if len(chosen) == cap:
                break
        return chosen

    def scope(rows):
        return (set().union(*(candidate[1] for _, _, pair, _ in rows for candidate in pair)),
                set().union(*(candidate[2] for _, _, pair, _ in rows for candidate in pair)),
                {formula for _, formula, _, _ in rows})

    held = choose('held', VALID_CAP, set(), set())
    held_aliases, held_cores, _ = scope(held)
    train = choose('train', TRAIN_CAP, held_aliases, held_cores)
    if any(a & b for a, b in zip(scope(train), scope(held), strict=True)):
        raise ValueError('Alias, generic scaffold or formula intersects the independent sets')
    return train, held


def get_measurements(path, offsets):
    import numpy as np
    import pyarrow.parquet as pq

    offsets = sorted(offsets)
    result, start = {}, 0
    for batch in pq.ParquetFile(path).iter_batches(columns=['mzs', 'intensities'], batch_size=8192):
        a, b = bisect_left(offsets, start), bisect_left(offsets, start + len(batch))
        for row in offsets[a:b]:
            mz = np.asarray(batch['mzs'][row - start].as_py(), dtype=float)
            strength = np.asarray(batch['intensities'][row - start].as_py(), dtype=float)
            if (mz.ndim == 1 and mz.shape == strength.shape and
                    np.count_nonzero(np.isfinite(mz) & np.isfinite(strength) & (mz > 0) & (strength > 0)) >= 4):
                result[row] = (mz, strength)
        start += len(batch)
        if b == len(offsets):
            break
    return result


def tensorize_edges(edges, scans):
    import numpy as np
    import torch
    from rdkit import DataStructs
    from torch.nn.functional import normalize

    metadata, ids, intensity, bits = [], [], [], []
    for preference, formula, candidates, midpoint in edges:
        if any(x[3] not in scans for x in candidates):
            continue
        vectors, weights = [], []
        for _, _, _, offset, fingerprint in candidates:
            mz, strength = scans[offset]
            v, w = binned(dict(ms2_mzs=mz, ms2_normalized_intensities=strength, precursor_mz=midpoint), precursor=midpoint)
            vectors.append(v)
            weights.append(w)
            values = np.zeros(FINGERPRINT, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fingerprint, values)
            bits.append(values)
        ids.append(vectors)
        intensity.append(weights)
        metadata.append(dict(formula=formula, similarity=-preference[0], ppm=preference[1], ev=preference[2],
                             adduct=preference[3], rows=[x[3] for x in candidates]))
    if not metadata:
        raise ValueError('No measured pairs remain with valid spectra')
    fingerprints = normalize(torch.from_numpy(np.asarray(bits)).to('cuda', dtype=torch.float32), dim=-1)
    positions = torch.arange(2 * len(metadata), device='cuda').reshape(-1, 2)
    return metadata, torch.from_numpy(np.asarray(ids)).to('cuda'), torch.from_numpy(np.asarray(intensity)).to('cuda'), positions, fingerprints


def study(path, out, adducts):
    import torch
    from rdkit import rdBase
    from torch.nn.functional import softplus

    if not torch.cuda.is_available() or rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The predicted environment must provide Kaggle CUDA and pinned RDKit')
    torch.set_num_threads(4)
    start = monotonic()
    scans, census = scan_metadata(path, adducts)
    edges, counts = collect_edges(scans)
    census.update(counts)
    train_edges, held_edges = choose_split(edges)
    print(json.dumps(dict(metadata=dict(census), selected_train=len(train_edges), selected_held=len(held_edges))), flush=True)
    offsets = {c[3] for _, _, pair, _ in (*train_edges, *held_edges) for c in pair}
    measured = get_measurements(path, offsets)
    train, ids, weights, candidates, fps = tensorize_edges(train_edges, measured)
    held, held_ids, held_weights, held_candidates, held_fps = tensorize_edges(held_edges, measured)
    train_count = Counter(r['formula'] for r in train)
    held_count = Counter(r['formula'] for r in held)
    w = torch.tensor([1 / train_count[r['formula']] for r in train], device='cuda')
    history, outputs = {}, {}
    out.mkdir(parents=True, exist_ok=True)
    for objective in ('per_scan', 'reciprocal'):
        torch.manual_seed(SEED)
        rng = torch.Generator().manual_seed(SEED)
        model = network().to('cuda')
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        history[objective] = []
        for _ in range(EPOCHS):
            total = torch.zeros((), device='cuda')
            for index in torch.randperm(len(train), generator=rng).split(BATCH):
                index = index.to('cuda')
                d = paired_margins(model, ids[index], weights[index], candidates[index], fps) / TEMPERATURE
                individual = softplus(-d).mean(dim=-1) if objective == 'per_scan' else softplus(-d.mean(dim=-1))
                value = torch.dot(w[index], individual)
                optimizer.zero_grad(set_to_none=True)
                (value / w[index].sum()).backward()
                optimizer.step()
                total += value.detach()
            history[objective].append(float(total / len(train_count)))
        if not all(isfinite(x) for x in history[objective]):
            raise ValueError('Nonfinite objective loss')
        final = out / f'{objective}.pt'
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, final)
        outputs[final.name] = artifact(final)
        model.eval()
        with torch.inference_mode():
            def margins(values, strengths):
                return paired_margins(model, values, strengths, held_candidates, held_fps)

            real = margins(held_ids, held_weights)
            swapped = margins(held_ids.flip((1,)), held_weights.flip((1,)))
            zero = margins(torch.zeros_like(held_ids), torch.zeros_like(held_weights))
            if not torch.allclose(swapped, -real.flip((1,)), atol=1e-6, rtol=0):
                raise ValueError('The exactly switched peak controls did not reverse the paired differences')
            for r, a, b, c in zip(held, real.tolist(), swapped.tolist(), zero.tolist(), strict=True):
                r[f'{objective}_real'], r[f'{objective}_swap'], r[f'{objective}_zero'] = a, b, c
    metrics = {objective: {view: compare(held, f'{objective}_{view}', None) for view in ('real', 'swap', 'zero')}
               for objective in history}
    hard = [r for r in held if r['similarity'] >= HARD_SIMILARITY]
    hard_metrics = ({objective: {view: compare(hard, f'{objective}_{view}', None) for view in ('real', 'swap', 'zero')}
                     for objective in history} if hard else {})
    row_path = out / ROWS
    row_path.write_text(json.dumps(held, separators=(',', ':'), allow_nan=False) + '\n')
    report = dict(status='scored', publication=RELEASE, license=LICENSE, exact_public_dataset=SOURCE,
                  input_sha256=SOURCE_SHA, gpu=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                  adducts=adducts, seed=SEED, epochs=EPOCHS, seconds=round(monotonic() - start, 3),
                  fit_pairs=len(train), fit_formula_count=len(train_count), held_pairs=len(held), held_formula_count=len(held_count),
                  held_pairs_ge_040=len(hard), eligible_for_comparison=len(train_count) >= 40 and len(held_count) >= 25,
                  disjoint=['raw_and_canonical_identity_aliases', 'generic_scaffold', 'formula'],
                  census=dict(census), losses=history, metrics=metrics, hard_metrics=hard_metrics, weights=outputs,
                  rows=artifact(row_path), competition_submission=False, competition_inputs=[],
                  interpretation='Pairs use two actual measurements and two available candidate identities with a common formula, ion, single recorded eV and a 10 ppm precursor window. Validation measures conditional pair assignment on this public archive.')
    (out / RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def build(owner, out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    slug, adducts = SLUGS[owner]
    base = paired.base
    constants = {key: globals()[key] for key in ('SOURCE', 'SOURCE_FILE', 'SOURCE_SHA', 'RELEASE', 'LICENSE', 'ALIASES',
                 'MIN_SIMILARITY', 'HARD_SIMILARITY', 'TRAIN_CAP', 'VALID_CAP', 'MAX_NEIGHBORS', 'RESULT', 'ROWS')}
    constants.update({key: getattr(base, key) for key in ('PEAKS', 'BINS', 'BIN_WIDTH', 'WIDTH', 'FINGERPRINT', 'BATCH',
                                                          'EPOCHS', 'SEED', 'TEMPERATURE')})
    prelude = ('import json, re, subprocess, sys\nfrom bisect import bisect_left\nfrom collections import Counter, defaultdict\n'
               'from functools import lru_cache\nfrom hashlib import file_digest, sha256\nfrom math import fsum, isfinite\n'
               'from pathlib import Path\nfrom random import Random\nfrom time import monotonic\n'
               'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")')
    helpers = (base.digest, base.mounted, base.binned, base.network, base.artifact, paired.paired_margins, paired.pair_metrics,
               paired.compare, bucket, one_recorded_ev, scan_metadata, collect_edges, choose_split, get_measurements,
               tensorize_edges, study)
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k} = {v!r}' for k, v in constants.items()),
                           *(getsource(f) for f in helpers), 'path=mounted(inputs, SOURCE, SOURCE_FILE)\n'
                           'if digest(path) != SOURCE_SHA:\n    raise ValueError("Exact public source changed")\n'
                           f'study(path, out, {adducts!r})\n'))
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=True, enable_internet=False, machine_shape='NvidiaTeslaT4',
                    competition_sources=[], kernel_sources=[], dataset_sources=[SOURCE, common['WHEEL'] + '/1'],
                    docker_image=base.IMAGE)
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', output=RESULT, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--owner', choices=SLUGS, required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
