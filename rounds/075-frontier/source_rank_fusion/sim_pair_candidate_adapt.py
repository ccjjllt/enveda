"""Build the paired same-formula MaxSim continuation on the sealed adaptation shard."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import sim_pair_fit as baseline
from sim_pair_candidate_inventory import CANDIDATES, REPORT as INVENTORY_SEAL, SLUG as INVENTORY_SLUG


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-sim-pair-candidate-adapt'
SEAL = 'sim_pair_candidate_adapt_seal.json'
ADAPTATION = 'adapt_real.parquet'
INITIAL = 'sim_to_real'
ARMS = ('candidate_hard', 'candidate_permuted')
BATCH, STEPS = 32, 256
LEARNING_RATE, SEED = 1e-4, 751131
SCOPE = (
    'Continue both arms from the same sealed sim-to-real weights. Use only measured spectra and isomers '
    'in the matched adaptation shard. The hard arm uses ECFP4-ranked same-formula negatives. The control '
    'permutes complete negative sets across different-formula queries in the same batch and preserves '
    'the exact per-step negative identity counts. Share positive scans, optimizer setup, update count, '
    'token/scoring architecture and loss. Export original weights for a frozen third comparison. '
    'No benchmark candidates, spectra or labels are mounted for adaptation.'
)


def input_seals(inputs, refs, pins):
    def read(ref, file, sha):
        path = mounted(inputs, ref, file)
        if digest(path) != sha:
            raise ValueError(f'Changed immutable seal in {ref}')
        record = json.loads(path.read_bytes())
        if record['status'] != 'sealed' or record['competition_submission'] is not False:
            raise ValueError(f'Unexpected sealed input from {ref}')
        return path, record

    data_ref, fit_ref, inventory_ref = refs
    data_pin, fit_pin, inventory_pin = pins
    data_path, data = read(data_ref, DATA_SEAL, data_pin)
    fit_path, fit = read(fit_ref, FIT_SEAL, fit_pin)
    inventory_path, inventory = read(inventory_ref, INVENTORY_SEAL, inventory_pin)
    if (data['no_evaluation_mounts'] is not True or fit['model_sha256'] != MODEL_SHA
            or fit['data']['ref'] != data_ref or fit['data']['seal_sha256'] != data_pin
            or fit['data']['inputs'][ADAPTATION] != data['outputs'][ADAPTATION]
            or fit['arms'][INITIAL]['optimizer_updates'] != SOURCE_UPDATES):
        raise ValueError('The frozen checkpoint is not bound to the requested matched adaptation')
    if (inventory['held_truth_exported'] is not False or inventory['output']['file'] != CANDIDATES
            or inventory['source']['ref'] != data['measured_ref']
            or inventory['source']['seal_sha256'] != data['measured_seal_sha256']):
        raise ValueError('The candidate inventory and matched data have different measured origins')
    return ((data_path.with_name(ADAPTATION), data['outputs'][ADAPTATION]),
            checked(fit_path.with_name(f'sim_pair_{INITIAL}.pt'), fit['outputs'][f'sim_pair_{INITIAL}.pt']),
            (inventory_path.with_name(CANDIDATES), inventory['output']))


def candidate_groups(role, adaptation_path, inventory_path, inventory_metadata, negatives):
    from math import isfinite
    import pyarrow.parquet as pq
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    structures, counts = {}, Counter()
    for row in pq.read_table(adaptation_path, columns=['identity', 'smiles']).to_pylist():
        key = row['identity']
        if structures.setdefault(key, row['smiles']) != row['smiles']:
            raise ValueError('The matched adaptation structure changed within one identity')
        counts[key] += 1
    keys = sorted(structures, key=lambda key: (counts[key], key))
    if set(keys) != role.identities or [counts[key] for key in keys] != role.counts.tolist():
        raise ValueError('Candidate identities do not align to the existing adaptation tensors')
    index = {key: row for row, key in enumerate(keys)}

    path = checked(inventory_path, inventory_metadata)
    table = pq.ParquetFile(path)
    if table.metadata.num_rows != inventory_metadata['rows']:
        raise ValueError('Candidate inventory row count changed')
    grouped = defaultdict(list)
    for batch in table.iter_batches(columns=['positive', 'negative', 'pool', 'rank', 'formula', 'tanimoto'],
                                     batch_size=8192):
        for row in batch.to_pylist():
            positive, negative = row['positive'], row['negative']
            if row['pool'] == 'adapt_real' and positive in index and negative in index:
                if (positive == negative or not row['formula'] or row['rank'] < 1
                        or not isfinite(row['tanimoto']) or not 0 <= row['tanimoto'] <= 1):
                    raise ValueError('Invalid measured adaptation candidate pair')
                grouped[positive].append(row)

    def exact_formula(key):
        mol = Chem.MolFromSmiles(structures[key])
        if mol is None or Chem.GetFormalCharge(mol) != 0:
            raise ValueError('Candidate-aware training expects neutral adaptation structures')
        return rdMolDescriptors.CalcMolFormula(mol, True, False)

    roster, chemistry = {}, {}
    for positive, rows in sorted(grouped.items()):
        ordered = sorted(rows, key=lambda row: row['rank'])
        if len({row['rank'] for row in ordered}) != len(ordered) or len({row['negative'] for row in ordered}) != len(ordered):
            raise ValueError('Duplicate rank or identity in one adaptation candidate set')
        if len(ordered) < negatives:
            continue
        slots = ordered[:negatives]
        identities = [positive, *(row['negative'] for row in slots)]
        for key in identities:
            if key not in chemistry:
                chemistry[key] = exact_formula(key)
        formula = chemistry[positive]
        if any(row['formula'] != formula for row in slots) or any(chemistry[k] != formula for k in identities):
            raise ValueError('Verified candidate formula differs from the matched adaptation molecule')
        roster[index[positive]] = (formula, [index[key] for key in identities[1:]])
    return roster, dict(identities=len(keys), paired_any=len(grouped), eligible=len(roster),
                        formulas=len({v[0] for v in roster.values()}))


def assignment_plan(roster, counts, negatives):
    formulas = {index: entry[0] for index, entry in roster.items()}
    capacity = sum(min(BATCH // 2, n) for n in Counter(formulas.values()).values())
    if capacity < BATCH:
        return None
    rng = np.random.default_rng(SEED)
    offset = counts.cumsum() - counts
    next_scan = rng.integers(counts)
    roster_indices = np.array(sorted(roster), dtype=np.int64)
    scans = np.empty((STEPS, BATCH), dtype='<i8')
    candidates = {arm: np.empty((STEPS, BATCH, negatives + 1), dtype='<i8') for arm in ARMS}
    for step in range(STEPS):
        selected, frequency = [], Counter()
        for identity in rng.permutation(roster_indices):
            group = formulas[identity]
            if frequency[group] >= BATCH // 2:
                continue
            selected.append(identity)
            frequency[group] += 1
            if len(selected) == BATCH:
                break
        ordered = sorted(range(BATCH), key=lambda row: formulas[selected[row]])
        donor = np.empty(BATCH, dtype=np.int64)
        donor[ordered] = np.roll(ordered, BATCH // 2)
        if any(formulas[selected[i]] == formulas[selected[j]] for i, j in enumerate(donor)):
            raise ValueError('The batch could not preserve negative marginal counts across distinct formulas')
        hard = np.array([roster[index][1] for index in selected], dtype=np.int64)
        for arm, matrix in zip(ARMS, (hard, hard[donor]), strict=True):
            candidates[arm][step, :, 0] = selected
            candidates[arm][step, :, 1:] = matrix
        scans[step] = offset[selected] + next_scan[selected]
        next_scan[selected] = (next_scan[selected] + 1) % counts[selected]
    return scans, candidates


def train_arm(model, role, scans, candidates, arm):
    torch.manual_seed(SEED + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', init_scale=128., growth_interval=4096)
    targets = torch.zeros(BATCH, dtype=torch.long, device=scans.device)
    started = monotonic()
    window_losses, subtotal = [], torch.zeros((), device=scans.device)
    for step, (indices, structures) in enumerate(zip(scans, candidates, strict=True), 1):
        peak_mask, atom_mask = role.peak_mask[indices], role.atom_mask[structures]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            spectrum = model.encode_spectrum(role.peaks[indices], peak_mask)
            atoms = role.atoms[structures].flatten(0, 1)
            molecules = model.encode_molecule(atoms, atom_mask.flatten(0, 1))
            molecules = molecules.reshape(*structures.shape, *molecules.shape[1:])
            similarities = model.score(spectrum[:, None], molecules, peak_mask[:, None], atom_mask, aligned=True)
            loss = F.cross_entropy(similarities / TEMPERATURE, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        subtotal += loss.detach()
        if step % 64 == 0:
            window_losses.append(float(subtotal / 64))
            subtotal.zero_()
            print(f'{arm} steps={step}/{len(scans)} mean_loss={window_losses[-1]:.6f}', flush=True)
    torch.cuda.synchronize()
    return dict(updates=len(scans), positive_exposures=len(scans) * BATCH,
                negative_exposures=len(scans) * BATCH * (candidates.shape[-1] - 1),
                mean_loss_per_64_steps=window_losses, seconds=monotonic() - started,
                peak_cuda_bytes=torch.cuda.max_memory_allocated())


def run(inputs, out, refs, pins, negatives):
    from shutil import copyfile
    from rdkit import RDLogger, rdBase

    if not torch.cuda.is_available() or rdBase.rdkitVersion != '2026.03.3':
        raise RuntimeError('Expected Kaggle CUDA and the official RDKit build')
    started = monotonic()
    torch.set_num_threads(4)
    RDLogger.DisableLog('rdApp.*')
    device = torch.device('cuda')
    adapt, checkpoint, inventory = input_seals(inputs, refs, pins)
    role = read_role(*adapt, device)
    roster, coverage = candidate_groups(role, adapt[0], *inventory, negatives)
    plan = assignment_plan(roster, role.counts, negatives)
    report = dict(status='insufficient_support', competition_submission=False, scope=SCOPE, model_sha256=MODEL_SHA,
                  source={name: dict(ref=ref, sha256=pin) for name, ref, pin in
                          zip(('matched', 'fit', 'candidate_inventory'), refs, pins, strict=True)},
                  adaptation=coverage, batch_size=BATCH, steps_per_arm=STEPS, negatives_per_query=negatives,
                  learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, temperature=TEMPERATURE, seed=SEED,
                  actual_device=torch.cuda.get_device_name(), arms={}, outputs={})
    if plan is not None:
        scans, choices = plan
        shared_scans = torch.from_numpy(scans).to(device)
        frozen = out / checkpoint.name
        copyfile(checkpoint, frozen)
        initial = torch.load(checkpoint, weights_only=True, map_location='cpu')
        report['batch_plan_sha256'] = dict(positive_scans=sha256(scans.tobytes()).hexdigest(), **{
            name: sha256(matrix.tobytes()).hexdigest() for name, matrix in choices.items()})
        report['support_used'] = dict(positive_identities=int(np.unique(choices[ARMS[0]][:, :, 0]).size),
                                      positive_scans=int(np.unique(scans).size))
        for name, matrix in choices.items():
            torch.cuda.reset_peak_memory_stats()
            model = LateInteraction().to(device)
            model.load_state_dict(initial, strict=True)
            report['arms'][name] = train_arm(model, role, shared_scans, torch.from_numpy(matrix).to(device), name)
            path = out / f'sim_pair_{name}.pt'
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, path)
            report['outputs'][path.name] = dict(bytes=path.stat().st_size, sha256=digest(path))
            del model
        report['outputs'][frozen.name] = dict(bytes=frozen.stat().st_size, sha256=digest(frozen))
        report['status'] = 'sealed'
    report['seconds'] = monotonic() - started
    (out / SEAL).write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def build(out, owner, data_ref, data_pin, fit_ref, fit_pin, inventory_ref, inventory_pin, negatives, notebook=False):
    refs, pins = (data_ref, fit_ref, inventory_ref), (data_pin, fit_pin, inventory_pin)
    data_slug, fit_slug = baseline.PREP_SLUG, baseline.SLUG
    if fit_ref.split('/')[1:2] == [baseline.GLACIER_SLUG]:
        data_slug, fit_slug = baseline.PREP_SLUG + '-glacier-matched', baseline.GLACIER_SLUG
    slugs = (data_slug, fit_slug, INVENTORY_SLUG)
    if (any(not re.fullmatch(rf'(jiyujia|ccjjllt|qingyu1232|zhuating)/{slug}/[1-9][0-9]*', ref)
            for ref, slug in zip(refs, slugs, strict=True))
            or any(not re.fullmatch('[0-9a-f]{64}', pin) for pin in pins) or negatives not in (1, 2, 4, 8)):
        raise ValueError('Provide immutable source versions and SHA-256 seals with a supported fixed candidate count')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    encoder = (HERE / 'sim_pair_encoder.py').read_bytes()
    values = {key: globals()[key] for key in ('CANDIDATES', 'INVENTORY_SEAL', 'SEAL', 'ADAPTATION', 'INITIAL', 'ARMS',
                                             'BATCH', 'STEPS', 'LEARNING_RATE', 'SEED', 'SCOPE')}
    values.update({key: getattr(baseline, key) for key in ('DATA_SEAL', 'FIT_SEAL', 'COLUMNS',
                                                          'TEMPERATURE', 'WEIGHT_DECAY', 'MIN_WARMUP_IDENTITIES', 'N_SCANS_MAX')})
    values.update(MODEL_SHA=sha256(encoder).hexdigest(), SOURCE_UPDATES=baseline.WARMUP_STEPS + baseline.ADAPT_STEPS)
    imports = ('from collections import Counter, defaultdict\nfrom dataclasses import dataclass\n'
               'from hashlib import file_digest, sha256\nimport json, subprocess, sys\nfrom pathlib import Path\n'
               "from time import monotonic\ninputs=Path('/kaggle/input'); out=Path('/kaggle/working')")
    helpers = (baseline.digest, baseline.mounted, baseline.checked, baseline.FitRole, baseline.read_role,
               input_seals, candidate_groups, assignment_plan, train_arm, run)
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'], encoder.decode(),
                           '\n'.join(f'{key}={value!r}' for key, value in values.items()),
                           *(getsource(function) for function in helpers), f'run(inputs, out, {refs!r}, {pins!r}, {negatives})\n'))
    compile(runtime, SLUG, 'exec')
    code_file, kernel_type, package = 'run.py', 'script', runtime.encode()
    if notebook:
        code_file, kernel_type = 'experiment.ipynb', 'notebook'
        kernel = dict(name='python3', display_name='Python 3', language='python')
        cell = dict(id='paired-adaptation', cell_type='code', source=runtime, metadata={}, execution_count=None, outputs=[])
        book = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=kernel), cells=[cell])
        package = (json.dumps(book, indent=2) + '\n').encode()
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file=code_file, language='python', kernel_type=kernel_type,
                    is_private=True, enable_gpu=True, machine_shape='NvidiaTeslaT4', enable_internet=False,
                    kernel_sources=list(refs), dataset_sources=[common['WHEEL'] + '/1'], competition_sources=[],
                    docker_image=baseline.IMAGE)
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'kernel-metadata.json').write_bytes(raw)
    (out / code_file).write_bytes(package)
    return dict(ref=f"{metadata['id']}/1", model_sha256=values['MODEL_SHA'],
                runtime_sha256=sha256(package).hexdigest(), metadata_sha256=sha256(raw).hexdigest(),
                mounts=dict(zip(refs, pins, strict=True)), negatives_per_query=negatives,
                outputs=[SEAL, *(f'sim_pair_{arm}.pt' for arm in (INITIAL, *ARMS))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating'), default='jiyujia')
    parser.add_argument('--negatives', choices=(1, 2, 4, 8), type=int, default=2)
    parser.add_argument('--notebook', action='store_true', help='Package as a Kaggle notebook instead of a script')
    for artifact in ('data', 'fit', 'inventory'):
        parser.add_argument(f'--{artifact}-ref', required=True)
        parser.add_argument(f'--{artifact}-pin', required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
