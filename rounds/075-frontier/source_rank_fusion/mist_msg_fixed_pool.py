"""Blind, paired release comparison of MassSpecGym-trained ScaledMIST rankers."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import sim_pair_real_blind as frozen
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
ASSET_SLUG = 'enveda-075-mist-msg-paired-assets'
SLUG = 'enveda-075-mist-msg-fixed-pool'
ASSET_REF = f'{OWNER}/{ASSET_SLUG}/3'
REV = '48e339be6535546c87ba4f6b81a0f787c2e4ac40'
CODE = 'mist_author_source.zip'
ASSET_DISK = 'mist_msg_assets_seal.json'
PREDICTIONS = 'mist_msg_fixed_pool_predictions.json'
SEAL = 'mist_msg_fixed_pool_seal.json'
DEPTH_REF = 'jiyujia/enveda-075b-massbank-pubchem-depth/2'
DEPTH_SHA = 'ca1042629166b8935e1f08f726586246c763ee31f64de02865c41a19d5363f24'
SHIFT = .035
MAX_HEAVY_STATES = 200_000
PARAMETERS = 72_296_996
SOURCE_TYPES = {
    'noaug': [('real', 'data/compact/msg/train')],
    'aug': [('simulated', 'data/compact/msg/synthetic'), ('real', 'data/compact/msg/train')],
}
ARMS = ('stock', 'noaug_real', 'noaug_shift', 'aug_real', 'aug_shift')
POLICY = (
    'Author MSG-only real and MSG plus author simulated ScaledMIST EMA releases. Each checkpoint keeps every '
    'literal and scores only the prefix slots with the same formula as the original head. '
    'Lock the terminal head if original protections apply. Also score the historical MassBank C34 same-formula '
    'slots anywhere in its paired 100-deep pool. Pool and anchor formula are identical for all four arms. Apply '
    'a deterministic +35 mDa peak-position shift with identical intensities, retained peaks, precursor and metadata. '
    'Mean continuous Tanimoto across supported original scans, stable original order on ties. The authors changed '
    'optimization and training budget between releases, so this measures checkpoint transfer, not the causal '
    'effect of synthetic spectra. No labels or fitting in blind prediction.'
)


def author_recipes(archive):
    from yaml import safe_load

    root = f'MIST-{REV}/'
    releases = json.loads(archive.read(root + 'configs/releases.json'))
    artifacts = json.loads(archive.read(root + 'src/mist/artifacts.json'))['artifacts']
    recipes, lineage = {}, {}
    for variant, expected_sources in SOURCE_TYPES.items():
        key = f'msg-{variant}'
        filename = f'mist_msg_{variant}.ckpt'
        recipe_name = f'configs/{variant}/msg.yaml'
        published = releases[key]
        artifact = artifacts[key]
        payload = archive.read(root + recipe_name)
        recipe = safe_load(payload)
        data, experiment = recipe['data'], recipe['experiment']
        training = sorted((row['source_type'], row['cache']) for row in data['training_sources'])
        synthetic_molecules = 4_000_000 if variant == 'aug' else 0
        if (published['config'] != recipe_name or published['checkpoint'] != f'checkpoints/{filename}'
                or published['synthetic_molecules'] != synthetic_molecules or artifact['filename'] != filename
                or artifact['sha256'] != CHECKPOINTS[filename][1] or artifact['zenodo_doi'] != '10.5281/zenodo.23303289'
                or data['dataset_name'] != 'msg_all' or training != sorted(expected_sources)
                or data['validation_source']['cache'] != 'data/compact/msg/val'
                or experiment['model_selection_split'] != 'val' or experiment['from_scratch'] is not True
                or experiment['release_filename'] != filename or experiment['parameter_count'] != PARAMETERS
                or 'initialize_from' in recipe['train']):
            raise ValueError(f'Author MSG recipe or release catalog differs: {key}')
        recipes[variant] = recipe
        lineage[variant] = dict(recipe=recipe_name, recipe_sha256=sha256(payload).hexdigest(), from_scratch=True,
                                training=[list(row) for row in training], model_selection_split='val',
                                synthetic_molecules=synthetic_molecules, release_filename=filename)
    return recipes, lineage


def stage(out):
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    with TemporaryDirectory(prefix='mist-msg-public-', dir=out) as scratch:
        tmp = Path(scratch)
        code = download(f'https://codeload.github.com/coleygroup/MIST/zip/{REV}', tmp / CODE, 32 << 20)
        with ZipFile(tmp / CODE) as archive:
            if archive.comment.decode() != REV or code['sha256'] != CODE_SHA:
                raise ValueError('The immutable author source ZIP changed')
            recipes, lineage = author_recipes(archive)
        sources = {CODE: code}
        for name, (size, pin) in CHECKPOINTS.items():
            sources[name] = download(f'https://zenodo.org/api/records/23303289/files/{name}/content',
                                     tmp / name, size, pin)
            print(f'Verified author asset {name}', flush=True)
        checkpoints = {}
        for variant, recipe in recipes.items():
            _, checkpoints[variant] = read_checkpoint(tmp / f'mist_msg_{variant}.ckpt', variant, recipe)
        for name in sources:
            (tmp / name).replace(out / name)
    report = dict(status='verified', no_competition_inputs=True, no_labels=True, competition_submission=False,
                  author_revision=REV, release=23303289, license='MIT', sources=sources,
                  author_training=lineage, checkpoint_inference=checkpoints)
    raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / ASSET_DISK).write_bytes(raw)
    print(json.dumps({'seal_sha256': sha256(raw).hexdigest(), **report}), flush=True)


def digest(path):
    from hashlib import file_digest

    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def assets(inputs, tmp, seal_pin):
    import sys
    from zipfile import ZipFile

    file = file_for(inputs, ASSET_REF, ASSET_DISK)
    seal = json.loads(checked(file, seal_pin))
    if (seal['status'] != 'verified' or seal['author_revision'] != REV or seal['release'] != 23303289
            or seal['license'] != 'MIT' or not seal['no_competition_inputs'] or not seal['no_labels']
            or seal['competition_submission'] or set(seal['sources']) != {CODE, *CHECKPOINTS}):
        raise ValueError('Public-only author assets differ')
    wanted = {name: pin for name, (_, pin) in CHECKPOINTS.items()} | {CODE: CODE_SHA}
    for name, pin in wanted.items():
        path = file.with_name(name)
        row = seal['sources'][name]
        if digest(path) != pin or row['sha256'] != pin or row['bytes'] != path.stat().st_size:
            raise ValueError(f'Author source or checkpoint changed: {name}')
    root = f'MIST-{REV}/src/'
    with ZipFile(file.with_name(CODE)) as archive:
        recipes, lineage = author_recipes(archive)
        if seal['author_training'] != lineage:
            raise ValueError('Sealed author recipe lineage differs')
        for item in archive.infolist():
            if not item.is_dir() and item.filename.startswith(root):
                path = (tmp / 'author' / item.filename).resolve()
                if not path.is_relative_to(tmp.resolve() / 'author' / root):
                    raise ValueError('Author source member escapes its scratch directory')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(item))
    sys.path.insert(0, str(tmp / 'author' / root))
    return file.parent, recipes, seal['checkpoint_inference']


def read_checkpoint(path, variant, recipe):
    from re import fullmatch

    import torch

    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    config = data['config']
    # The author exporter deliberately strips training paths and keeps these inference fields.
    synthetic = variant == 'aug'
    if (data['checkpoint_kind'] != 'mist_ema_release' or config['data'] != {'dataset_name': 'msg_all'}
            or config['experiment'] != dict(release_filename=path.name, parameter_count=PARAMETERS,
                                            synthetic_training=synthetic)
            or config['model'] != recipe['model'] or type(data['step']) is not int or data['step'] <= 0
            or not data['ema_model'] or not fullmatch('[0-9a-f]{64}', data['source_checkpoint_sha256'])):
        raise ValueError(f'Author EMA checkpoint does not match its published MSG recipe: {path.name}')
    return data, dict(step=data['step'], synthetic_training=synthetic,
                      source_checkpoint_sha256=data['source_checkpoint_sha256'],
                      embed_instrument=bool(config['model'].get('embed_instrument', False)))


def model_for(root, variant, recipe, expected):
    from mist.models.scaled_mist import ScaledMIST, count_parameters

    data, meta = read_checkpoint(root / f'mist_msg_{variant}.ckpt', variant, recipe)
    if meta != expected:
        raise ValueError('Mounted author checkpoint differs from its inference seal')
    config = data['config']
    model = ScaledMIST(**config['model'])
    model.load_state_dict(data['ema_model'], strict=True)
    if model.output_size != 4096 or count_parameters(model) != PARAMETERS:
        raise ValueError('Published MSG architecture differs')
    return model.eval(), dict(meta, parameters=count_parameters(model))


def read_cases(inputs, pins, identify):
    source = file_for(inputs, BLIND_REF, BLIND_SEAL)
    seal = json.loads(checked(source, pins['blind_seal']))
    output = seal['output']
    archive = json.loads(checked(source.with_name(output['file']), pins['blind_output']))
    depth = json.loads(checked(file_for(inputs, DEPTH_REF, 'pc_depth.json'), DEPTH_SHA))
    if (seal['status'] != 'sealed' or not seal['no_labels'] or seal['competition_submission']
            or output['sha256'] != pins['blind_output'] or set(archive) != {'mb110', 'casmi42'}
            or len(archive['mb110']) != 110 or len(archive['casmi42']) != 177 or depth.keys() != archive['mb110'].keys()
            or sum(len(q['scans']) for panel in archive.values() for q in panel.values()) != 347):
        raise ValueError('The same-stock measured panels do not match their frozen provenance')
    pools = {}
    for panel, queries in archive.items():
        for mid, q in queries.items():
            if not q['stock'] or any(p < 0 or p >= min(5, len(q['stock'])) for p in q['same_formula_top_five']):
                raise ValueError('A terminal stock or frozen formula position is inconsistent')
            pools[panel, mid, 'terminal'] = q['stock'], q['same_formula_top_five'], q['protected'], q['scans']
            if panel == 'mb110':
                original = depth[mid]['pc']
                keys = [identify(s) for s in original]
                if len(original) != 100 or None in keys:
                    raise ValueError('The frozen C34 pool changed its exact size or official identity')
                retained = {}
                for key, literal in zip(keys, original, strict=True):
                    retained.setdefault(key, literal)
                pool = list(retained.values())
                pools[panel, mid, 'c34'] = pool, None, False, q['scans']
    return pools


def instrument(name, chem_utils):
    name = name.casefold().strip()
    known = {option.casefold(): option for option in chem_utils.instrument_to_type}
    if name in known:
        return known[name]
    if any(item in name for item in ('q exactive', 'orbitrap', 'exploris', 'ltq-ft', 'ltq ft')):
        return 'Orbitrap'
    if any(item in name for item in ('q-tof', 'qtof', 'quadrupole time', 'tims-tof', 'timstof')):
        return 'QTOF'
    if 'fticr' in name or 'ft-icr' in name:
        return 'FTICR (LCMS)'
    return 'Unknown'


def inputs_for_mist(tmp, pools):
    from collections import Counter

    import h5py
    import numpy as np
    from mist.data.data import Spectra
    from mist.utils import chem_utils
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    fingerprints = GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
    entries, specs, repeats, stats = {}, [], {}, Counter()
    with h5py.File(tmp / 'spec_files.hdf5', 'w') as store:
        for key, (pool, frozen_slots, protected, scans) in pools.items():
            head = Chem.MolFromSmiles(pool[0])
            if head is None:
                raise ValueError('Frozen candidate head cannot be parsed')
            formula = rdMolDescriptors.CalcMolFormula(head)
            try:
                dense = chem_utils.formula_to_dense(formula)
            except ValueError:
                stats['unsupported_formula'] += 1
                entries[key] = dict(size=len(pool), reason='unsupported_formula', slots=[], scan_pairs=[])
                continue
            slots, values = [], []
            candidate_slots = list(range(len(pool))) if frozen_slots is None else frozen_slots
            for slot in candidate_slots:
                if protected and slot == 0:
                    continue
                candidate = Chem.MolFromSmiles(pool[slot])
                if candidate is None:
                    raise ValueError('Frozen candidate cannot be parsed')
                if rdMolDescriptors.CalcMolFormula(candidate) == formula:
                    bits = np.zeros(4096, dtype=np.float32)
                    DataStructs.ConvertToNumpyArray(fingerprints.GetFingerprint(candidate), bits)
                    slots.append(slot)
                    values.append(bits)
            enabled = len(slots) >= 2
            heavy = dense.copy()
            heavy[chem_utils.element_to_ind['H']] = 0
            if np.prod(heavy + 1) > MAX_HEAVY_STATES:
                enabled = False
                stats['formula_budget'] += 1
            scan_pairs, families = [], Counter()
            if enabled:
                for row in scans:
                    instrument_name, adduct, unit, _ = row['signature']
                    if adduct not in ('[M+H]+', '[M+Na]+'):
                        stats[f'adduct_abstained/{adduct}'] += 1
                        continue
                    original_peaks = np.asarray(row['peaks'], dtype=np.float64).T
                    mass = row['mass']
                    peaks = original_peaks[(original_peaks[:, 0] <= mass + 1. - SHIFT) & (original_peaks[:, 1] > 0)]
                    if not len(peaks) or not np.isfinite(peaks).all():
                        stats['unusable_scan'] += 1
                        continue
                    device = instrument(instrument_name, chem_utils)
                    families[f'{device}/{adduct}/{unit or "missing"}'] += 1
                    expanded = key[:2], row['id'], formula
                    if expanded not in repeats:
                        repeats[expanded] = len(specs)
                        for shift in (0., SHIFT):
                            name = f'paired_{len(specs):04d}'
                            lines = [f'>parentmass {mass:.12f}', '>ms2']
                            lines.extend(f'{mz+shift:.12f} {signal:.12g}' for mz, signal in peaks)
                            store.create_dataset(name+'.ms', data='\n'.join(lines)+'\n', dtype=h5py.string_dtype('utf-8'))
                            specs.append(Spectra(spectra_name=name, spectra_formula=formula, instrument=device, ionization=adduct))
                    scan_pairs.append(repeats[expanded])
            entries[key] = dict(size=len(pool), slots=slots, bit_vectors=np.asarray(values), scan_pairs=scan_pairs,
                                families=dict(families), formula=formula)
    return entries, specs, dict(stats)


def run(inputs, out, pins):
    from collections import Counter
    from tempfile import TemporaryDirectory
    from time import monotonic

    import numpy as np
    import torch
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3' or torch.cuda.is_available():
        raise ValueError('Expected metric RDKit 2026.03.3 on offline Kaggle CPU')
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    start = monotonic()
    with TemporaryDirectory(prefix='mist-msg-blind-') as directory:
        tmp = Path(directory)
        path, recipes, checkpoint_meta = assets(inputs, tmp, pins['asset_seal'])
        from mist.data.featurizers import PeakFormula

        pools = read_cases(inputs, pins, identity_function())
        entries, specs, stats = inputs_for_mist(tmp, pools)
        feature = PeakFormula(dataset_root=tmp, max_peaks=10, subformula_ppm=20., merge_collision_energies=True)
        by_arm, provenance = {}, {}
        for variant, recipe in recipes.items():
            model, provenance[variant] = model_for(path, variant, recipe, checkpoint_meta[variant])
            results, coverage = [], []
            for offset in range(0, len(specs), 24):
                values, assigned = probabilities(model, feature, specs[offset:offset+24])
                results.extend(values)
                coverage.extend(assigned)
            by_arm[variant] = np.asarray(results), coverage
            del model
            print(f'Encoded {len(results)} paired feature rows with MSG {variant}', flush=True)
        summary, outputs, families = Counter(), {}, Counter()
        for (panel, mid, lane), row in entries.items():
            output = dict(orders={arm: list(range(row['size'])) for arm in ARMS}, slots=row['slots'],
                          n_scan_pairs=len(row['scan_pairs']), coverage=row.get('families', {}))
            summary[f'{panel}/{lane}/cases'] += 1
            if row['scan_pairs']:
                paired = row['scan_pairs']
                matrix = row['bit_vectors']
                output['assigned_actual'] = [by_arm['noaug'][1][i] for i in paired]
                output['assigned_shift'] = [by_arm['noaug'][1][i+1] for i in paired]
                summary[f'{panel}/{lane}/changed_eligible'] += 1
                families.update({f'{panel}/{lane}/{key}': count for key, count in row['families'].items()})
                for variant, (prob, _) in by_arm.items():
                    for idx, spectrum in enumerate(('real', 'shift')):
                        vs = prob[[i+idx for i in paired]]
                        inter = vs @ matrix.T
                        union = vs.sum(axis=1, keepdims=True) + matrix.sum(axis=1) - inter
                        scores = (inter / np.maximum(union, 1e-8)).mean(axis=0)
                        order = output['orders'][f'{variant}_{spectrum}']
                        ranked = sorted(range(len(row['slots'])), key=lambda pos: (-float(scores[pos]), pos))
                        for dst, src in zip(row['slots'], ranked, strict=True):
                            order[dst] = row['slots'][src]
                        summary[f'{panel}/{lane}/{variant}_{spectrum}_changed'] += order != output['orders']['stock']
            else:
                output['abstention'] = row.get('reason', 'insufficient_formula_slots_or_supported_scans')
            output['candidate_order_sha256'] = sha256(json.dumps(pools[panel, mid, lane][0]).encode()).hexdigest()
            outputs.setdefault(panel, {}).setdefault(mid, {})[lane] = output
    if not specs or not summary['mb110/c34/changed_eligible'] or not summary['casmi42/terminal/changed_eligible']:
        raise ValueError('No usable paired measured probes in one of the expected cohorts')
    raw = (json.dumps(outputs, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / PREDICTIONS).write_bytes(raw)
    report = dict(status='sealed', no_labels=True, competition_submission=False, pins=pins, policy=POLICY,
                  model=provenance, summary=dict(summary), assignment_stats=stats, acquisition_scans=dict(families),
                  feature_rows=len(specs), predictions_sha256=sha256(raw).hexdigest(), seconds=monotonic()-start)
    serialized = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / SEAL).write_bytes(serialized)
    print(json.dumps(dict(seal_sha256=sha256(serialized).hexdigest(), **report)), flush=True)


def build(phase, out, asset_seal=None):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    release = run_path(str(HERE.parent / 'frigid/assets.py'))
    noaug_source = HERE.parent / 'formula_fiddle/catalog_mist_noaug_rank.py'
    previous = json.loads((REFS / '075-whuf-catalog-mist-noaug-2026-11-28.json').read_bytes())['assets']
    if previous['code_revision'] != REV or previous['license'] != 'MIT':
        raise ValueError('Use the exact verified author source revision')
    constants = {k: globals()[k] for k in ('REV', 'CODE', 'ASSET_DISK', 'PREDICTIONS', 'SEAL', 'SHIFT',
                                          'SOURCE_TYPES', 'ARMS', 'ASSET_REF', 'POLICY', 'DEPTH_REF', 'DEPTH_SHA',
                                          'MAX_HEAVY_STATES', 'PARAMETERS')}
    constants |= dict(CODE_SHA=previous['code_sha256'], CHECKPOINTS={name: pin for name, pin in release['CHECKPOINTS'].items()
                      if name.startswith('mist_msg')}, BLIND_REF=frozen.REF, BLIND_SEAL=frozen.SEAL, CHUNK=release['CHUNK'])
    prefix = 'from hashlib import sha256\nimport json\nfrom pathlib import Path\n'
    settings = '\n'.join(f'{key} = {v!r}' for key, v in constants.items())
    if phase == 'assets':
        imports = ('from http.client import IncompleteRead\nfrom time import sleep\nfrom urllib.error import URLError\n'
                   'from urllib.request import Request, urlopen\n')
        helpers = functions(HERE.parent / 'frigid/assets.py', ('with_retries', 'open_url', 'copy_bounded', 'download'))
        code = '\n\n'.join((prefix + imports, settings, helpers, getsource(author_recipes), getsource(read_checkpoint), getsource(stage),
                            "stage(Path('/kaggle/working'))\n"))
        slug, mounts, wheels = ASSET_SLUG, [], []
    else:
        source = json.loads((REFS / '075-sim-pair-real-blind-2026-11-30.json').read_bytes())
        if (source['status'] != 'VERIFIED' or source['kernel_status'] != 'COMPLETE' or source['ref'] != frozen.REF
                or not isinstance(asset_seal, str) or len(asset_seal) != 64):
            raise ValueError('Pin the exact verified local public assets and same-owner blind spectra')
        pins = dict(asset_seal=asset_seal, blind_seal=source['result_sha256'], blind_output=source['result']['output']['sha256'])
        more = 'import sys, subprocess\nfrom collections import Counter\nfrom functools import lru_cache\n'
        helpers = (functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   functions(noaug_source, ('probabilities',)), getsource(frozen.checked), getsource(frozen.file_for))
        invocation = f"run(inputs, Path('/kaggle/working'), {pins!r})\n"
        code = '\n\n'.join((prefix + more, settings, "inputs = Path('/kaggle/input')", common['METRIC_BOOTSTRAP'], *helpers,
                            *(getsource(fn) for fn in (digest, author_recipes, assets, read_checkpoint, model_for,
                                                       read_cases, instrument, inputs_for_mist, run)),
                            invocation))
        slug, mounts, wheels = SLUG, [ASSET_REF, frozen.REF, DEPTH_REF], [common['WHEEL'] + '/1']
    compile(code, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=phase == 'assets', kernel_sources=mounts,
                dataset_sources=wheels, competition_sources=[], docker_image=release['IMAGE'])
    metadata = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=ASSET_REF if phase == 'assets' else f'{OWNER}/{SLUG}/1', mounts=mounts,
                runtime_sha256=sha256(code.encode()).hexdigest(),
                meta_sha256=sha256(metadata.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('assets', 'blind'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--asset-seal')
    print(json.dumps(build(**vars(parser.parse_args()))))
