"""Build the equal-budget Kaggle fit for the paired sim-to-real retrieval pilot."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from time import monotonic


SLUG = 'enveda-075-sim-pair-late-fit'
PREP_SLUG = 'enveda-075-sim-real-equal-match'
GLACIER_SLUG = SLUG + '-glacier'
DATA_SEAL = 'sim_real_equal_match_seal.json'
FIT_SEAL = 'sim_pair_fit_seal.json'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
ROLES = ('warmup_real', 'warmup_synthetic', 'adapt_real')
WEIGHTS = {'real_only': 'sim_pair_real_only.pt', 'sim_to_real': 'sim_pair_sim_to_real.pt'}
COLUMNS = ('spectrum_id', 'identity', 'smiles', 'scaffold', 'mz', 'intensity')
WARMUP_STEPS, ADAPT_STEPS = 512, 256
BATCH = 64
TEMPERATURE = .07
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
SEED = 751130
MIN_WARMUP_IDENTITIES = 4096
N_SCANS_MAX = 3


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def mounted(inputs, ref, name):
    slug = ref.split('/')[1]
    path, = {p.resolve() for p in inputs.rglob(name) if slug in p.parts}
    return path


def checked(path, metadata):
    if metadata['sha256'] != digest(path) or metadata['bytes'] != path.stat().st_size:
        raise ValueError(f'Changed input bytes for {path.name}')
    return path


@dataclass
class FitRole:
    peaks: object
    peak_mask: object
    atoms: object
    atom_mask: object
    counts: object
    identities: set
    scaffolds: set
    statistics: dict


def read_role(path, metadata, device):
    import pyarrow.parquet as pq

    table = pq.read_table(checked(path, metadata), columns=list(COLUMNS))
    grouped = defaultdict(list)
    seen = set()
    for row in table.to_pylist():
        if (any(not isinstance(row[k], str) or not row[k] for k in ('spectrum_id', 'identity', 'smiles', 'scaffold'))
                or row['spectrum_id'] in seen):
            raise ValueError(f'Missing or duplicate identity or scan data in {path.name}')
        grouped[row['identity']].append(row)
        seen.add(row['spectrum_id'])
    if table.num_rows != metadata['rows'] or len(grouped) != metadata['identities']:
        raise ValueError(f'Row and identity counts differ from the seal in {path.name}')

    groups = sorted(grouped.values(), key=lambda rows: (len(rows), rows[0]['identity']))
    counts = np.array([len(rows) for rows in groups], dtype=np.int64)
    minimum = BATCH if path.stem == 'adapt_real' else MIN_WARMUP_IDENTITIES
    if len(groups) < minimum or np.any(counts > N_SCANS_MAX):
        raise ValueError(f'{path.name} has insufficient identities or more than three spectra per identity')
    peaks = np.empty((table.num_rows, MAX_PEAKS, 2), dtype=np.float32)
    peak_mask = np.empty((table.num_rows, MAX_PEAKS), dtype=np.bool_)
    atoms = np.empty((len(groups), MAX_ATOMS, N_ATOM_FEATURES), dtype=np.int64)
    atom_mask = np.empty((len(groups), MAX_ATOMS), dtype=np.bool_)
    cursor = 0
    scaffolds = set()
    for i, group in enumerate(groups):
        smiles, scaffold = group[0]['smiles'], group[0]['scaffold']
        if any(r['smiles'] != smiles or r['scaffold'] != scaffold for r in group):
            raise ValueError(f'An identity has multiple structures or scaffold groups in {path.name}')
        atoms[i], atom_mask[i] = prepare_atoms(smiles)
        scaffolds.add(scaffold)
        for row in sorted(group, key=lambda r: r['spectrum_id']):
            peaks[cursor], peak_mask[cursor] = prepare_peaks(row['mz'], row['intensity'])
            if not peak_mask[cursor].any():
                raise ValueError(f'Training requires measured or simulated peaks in {path.name}')
            cursor += 1
    properties = dict(rows=table.num_rows, identities=len(groups), scaffolds=len(scaffolds),
                      scans_per_identity=dict(Counter(counts.tolist())),
                      max_explicit_atoms=int(atom_mask.sum(axis=1).max()))
    tensors = [torch.from_numpy(x).to(device) for x in (peaks, peak_mask, atoms, atom_mask)]
    return FitRole(*tensors, counts, set(grouped), scaffolds, properties)


def read_data(inputs, data_ref, data_seal_pin, device):
    path = mounted(inputs, data_ref, DATA_SEAL)
    if digest(path) != data_seal_pin:
        raise ValueError('The matched training seal changed')
    seal = json.loads(path.read_bytes())
    files = {f'{role}.parquet' for role in ROLES}
    if seal['status'] != 'sealed' or not files <= set(seal['outputs']):
        raise ValueError('Expected all three roles from the same sealed matched pack')
    data = {role: read_role(path.with_name(f'{role}.parquet'), seal['outputs'][f'{role}.parquet'], device)
            for role in ROLES}
    measured, synthetic, adapt = (data[role] for role in ROLES)
    if not np.array_equal(measured.counts, synthetic.counts):
        raise ValueError('Warmup arms do not have identical identity and scan-count distributions')
    if any((role.identities & adapt.identities) or (role.scaffolds & adapt.scaffolds)
           for role in (measured, synthetic)):
        raise ValueError('The shared measured adaptation role overlaps warmup by identity or scaffold')
    return data, {name: seal['outputs'][name] for name in sorted(files)}


def batch_plan(counts, steps, seed):
    rng = np.random.default_rng(seed)
    offset = np.cumsum(counts) - counts
    next_scan = rng.integers(counts)
    plan = np.empty((steps, 2, BATCH), dtype='<i8')
    filled = 0
    while filled < steps:
        order = rng.permutation(len(counts))
        batches = min(len(order) // BATCH, steps - filled)
        for group in order[:batches * BATCH].reshape((batches, BATCH)):
            scans = offset[group] + next_scan[group]
            plan[filled] = scans, group
            next_scan[group] = (next_scan[group] + 1) % counts[group]
            filled += 1
    return plan


def train_stage(model, optimizer, scaler, role, plan, seed, stage):
    torch.manual_seed(seed)
    started = monotonic()
    loss_sum = torch.zeros((), device=plan.device)
    values = []
    labels = torch.arange(BATCH, device=plan.device)
    for step, (scans, structures) in enumerate(plan, 1):
        peak_mask, atom_mask = role.peak_mask[scans], role.atom_mask[structures]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            spectrum = model.encode_spectrum(role.peaks[scans], peak_mask)
            molecule = model.encode_molecule(role.atoms[structures], atom_mask)
            logits = model.score(spectrum, molecule, peak_mask, atom_mask) / TEMPERATURE
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) * .5
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.detach()
        if step % 64 == 0:
            loss_window = float(loss_sum / 64)
            values.append(loss_window)
            loss_sum.zero_()
            print(f'{stage} steps={step}/{len(plan)} mean_loss={loss_window:.6f}', flush=True)
    torch.cuda.synchronize()
    return dict(steps=len(plan), mean_loss_per_64_steps=values, seconds=monotonic() - started)


def configure():
    return dict(architecture='two-layer peak and atom token encoders', width=WIDTH, layers=N_LAYERS,
                tensor_limits={'peaks': MAX_PEAKS, 'explicit_atoms': MAX_ATOMS},
                score='mean of spectrum-to-atom and atom-to-spectrum masked max cosine similarities',
                negatives='distinct-identity in-batch contrastive', loss='symmetric cross entropy',
                warmup_steps=WARMUP_STEPS, adaptation_steps=ADAPT_STEPS,
                batch_size=BATCH, examples_per_arm=BATCH * (WARMUP_STEPS + ADAPT_STEPS),
                optimizer='AdamW', learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                grad_clip_norm=1., temperature=TEMPERATURE, seed=SEED,
                precision='CUDA autocast float16, float32 score reduction, loss scaling',
                spectrum_inputs=['m/z peak', 'relative peak intensity'],
                molecule_inputs=['explicit atom properties', 'bond-labelled neighbourhood environments'])


def fit(inputs, out, ref, data_pin, model_sha):
    from rdkit import rdBase

    if not torch.cuda.is_available() or rdBase.rdkitVersion != '2026.03.3':
        raise RuntimeError('Expected Kaggle GPU and the pinned official RDKit wheel')
    started = monotonic()
    torch.set_num_threads(4)
    device = torch.device('cuda')
    data, inputs_meta = read_data(inputs, ref, data_pin, device)
    warmup = batch_plan(data['warmup_real'].counts, WARMUP_STEPS, SEED)
    adapt = batch_plan(data['adapt_real'].counts, ADAPT_STEPS, SEED + 1)
    plan_pins = dict(warmup=sha256(warmup.tobytes()).hexdigest(), adaptation=sha256(adapt.tobytes()).hexdigest())
    plan_warmup, plan_adapt = (torch.from_numpy(x).to(device) for x in (warmup, adapt))
    setup_seconds = monotonic() - started

    torch.manual_seed(SEED)
    initial = LateInteraction().state_dict()
    arms, outputs = {}, {}
    out.mkdir(parents=True, exist_ok=True)
    for arm, warmup_role in zip(WEIGHTS, ROLES[:2], strict=True):
        torch.cuda.reset_peak_memory_stats()
        model = LateInteraction().to(device)
        model.load_state_dict(initial, strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler('cuda', init_scale=128., growth_interval=4096)
        warm = train_stage(model, optimizer, scaler, data[warmup_role], plan_warmup, SEED + 2, f'{arm}/warmup')
        final = train_stage(model, optimizer, scaler, data['adapt_real'], plan_adapt, SEED + 3, f'{arm}/adapt')
        path = out / WEIGHTS[arm]
        torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, path)
        outputs[path.name] = dict(sha256=digest(path), bytes=path.stat().st_size)
        arms[arm] = dict(warmup_role=warmup_role, warmup=warm, adaptation=final,
                         optimizer_updates=warm['steps'] + final['steps'],
                         peak_cuda_bytes=torch.cuda.max_memory_allocated())
        del model, optimizer, scaler

    seal = dict(status='sealed', model_sha256=model_sha, configuration=configure(),
                data=dict(ref=ref, seal_sha256=data_pin, inputs=inputs_meta,
                          roles={role: payload.statistics for role, payload in data.items()}),
                batch_plan_sha256=plan_pins, actual_device=torch.cuda.get_device_name(0),
                rdkit=rdBase.rdkitVersion, torch=str(torch.__version__), arms=arms, outputs=outputs,
                setup_seconds=setup_seconds, end_to_end_seconds=monotonic() - started,
                competition_submission=False)
    (out / FIT_SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(json.dumps(seal, allow_nan=False), flush=True)


def build(owner, out, data_ref, data_seal_pin):
    from runpy import run_path

    if (not re.fullmatch(rf'[a-z0-9_]{{2,32}}/{PREP_SLUG}(?:-matched|-glacier-matched)?/[1-9][0-9]*', data_ref)
            or not re.fullmatch('[a-f0-9]{64}', data_seal_pin)):
        raise ValueError('Expected the exact matched data version and SHA-256 of its seal')
    slug = GLACIER_SLUG if data_ref.split('/')[1] == PREP_SLUG + '-glacier-matched' else SLUG
    here = Path(__file__).resolve().parent
    common = run_path(str(here.parent / 'virtual_np/build.py'))
    model = (here / 'sim_pair_encoder.py').read_bytes()
    model_sha = sha256(model).hexdigest()
    source = Path(__file__).read_text().split('\ndef build(', 1)[0]
    paths = "import subprocess, sys\ninputs = Path('/kaggle/input')\nout = Path('/kaggle/working')"
    call = f'fit(inputs, out, {data_ref!r}, {data_seal_pin!r}, {model_sha!r})'
    runtime = '\n\n'.join((model.decode(), source, paths, common['METRIC_BOOTSTRAP'], call)) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=True, enable_internet=False, machine_shape='NvidiaTeslaT4',
                    dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=[data_ref],
                    competition_sources=[], docker_image=IMAGE)
    raw = json.dumps(metadata, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=metadata['id'] + '/1', data_ref=data_ref, data_seal_pin=data_seal_pin,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), model_sha256=model_sha,
                metadata_sha256=sha256(raw.encode()).hexdigest(), outputs=[FIT_SEAL, *WEIGHTS.values()])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--owner', choices=('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating'), default='jiyujia')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--data-ref', required=True)
    cli.add_argument('--data-seal-pin', required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
