"""Package native-adduct FPNet views from the isolation-audited E180 inventory."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
from runpy import run_path
from time import monotonic
import zlib


INVENTORY = 'jiyujia/enveda-075-e180-native-adduct-train-inventory/1'
MB110 = 'jiyujia/enveda-075b-external-massbank-202611/1'
MB110_PIN = '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
MANIFEST = 'native_fpnet_features_seal.json'
ROSTER = 'native_fpnet_groups.parquet'
FEATURES = 'native_fpnet_features.npz'
PHYSICAL_IDS = 'native_fpnet_allowed_physical_ids.json'
MAIN_IONS = ('[M-H2O+H]+', '[M-2H2O+H]+', '[M+NH4]+', '[M-H2O-H]-')
SEED = 'e180-native-fpnet-features/2026-11-28/v1'
N_BITS = 10226
MAX_SCANS = 16
PILOT_PER_STRATUM = 5
ANCHOR_CASES = 8


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Input pin differs: {path.name}')
    return path


def locate(inputs, name, *scope):
    path, = (p for p in inputs.rglob(name) if all(part in p.parts for part in scope))
    return path


def candidate_id(key):
    return sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()


def purge_massbank(pool, labels):
    from inventory import describe, scope_index

    held_ids, held_raw, held_scaffolds = scope_index(row['truth_smiles'] for row in labels)
    if len(labels) != 110 or len({row['molecule_id'] for row in labels}) != 110 or len(held_ids) != 110:
        raise ValueError('Frozen MassBank roster differs')
    memberships, reasons = {}, Counter()
    excluded = set()
    for row in pool:
        info = describe(row['smiles'])
        if info is None or info[0][0] != row['official_identity']:
            raise ValueError('A physical pool entry does not reconstruct its official identity')
        mid = row['molecule_id']
        ids = info[0]
        raw = set(row['raw_connectivities']) | {info[1], ids[0]}
        scaffolds = (set(row['generic_scaffolds']) | set(info[2])) - {''}
        hits = (ids in held_ids, bool(raw & held_raw), bool(scaffolds & held_scaffolds))
        if any(hits):
            excluded.add(row['split_group'])
            for name, present in zip(('official_identity', 'raw_connectivity', 'nonempty_generic_scaffold'), hits, strict=True):
                reasons[name] += present
        memberships[mid] = (ids, raw, scaffolds, row)
    allowed = {mid: (candidate_id(ids), row) for mid, (ids, _, _, row) in memberships.items()
               if row['split_group'] not in excluded}
    reasons_out = Counter()
    fields = ('official_identity', 'raw_connectivity', 'nonempty_generic_scaffold')
    for mid in allowed:
        ids, raw, scaffolds, _ = memberships[mid]
        for field, collision in zip(fields, (ids in held_ids, bool(raw & held_raw), bool(scaffolds & held_scaffolds)), strict=True):
            reasons_out[field] += collision
    if any(reasons_out.values()) or {row['split'] for _, row in allowed.values()} != {'train', 'validation'}:
        raise ValueError('MassBank exclusion or retained-fold audit failed')
    return allowed, dict(excluded_components=len(excluded), excluded_physical_identities=len(pool) - len(allowed),
                         direct_reasons=dict(reasons), after={f: reasons_out[f] for f in fields})


def as_view(row):
    import numpy as np

    energies = np.atleast_1d(np.asarray(row['collision_energy_ev'], dtype=float))
    if not len(energies) or not np.isfinite(energies).all() or row['ionization_mode'] not in {'positive', 'negative'}:
        raise ValueError('For native training only independently recorded collision energies are accepted')
    return dict(mz=np.asarray(row['ms2_mzs'], np.float64), it=np.asarray(row['ms2_normalized_intensities'], np.float64),
                mode=1 if row['ionization_mode'] == 'positive' else -1, adduct=row['adduct'],
                prec=float(row['precursor_mz']), ce=float(energies.mean()), ce_n=len(energies))


def acquire_models(inputs, provenance, assets, fold_fixed):
    import numpy as np
    import sys
    from rdkit import rdBase

    model = locate(inputs, 'fpnet_0.pt', assets.split('/')[1], 'casmi26-v3-models').parent
    pool = locate(inputs, 'fp_bits.npy', assets.split('/')[1], 'casmi26-v2-pool')
    fold = locate(inputs, 'fpnet_fold0.pt', fold_fixed.split('/')[1])
    for name, pin in provenance['runtime_source_sha256'].items():
        checked(model / 'code' / 'casmi' / name, pin)
    for path in (model / 'fpnet_0.pt', model / 'fpnet_1.pt', fold):
        checked(path, provenance['checkpoints'][path.name])
    bits = np.load(checked(pool, provenance['ordered_bits_sha256']), allow_pickle=False)
    other_bits = np.load(checked(fold.with_name('fp_bits.npy'), provenance['fold_ordered_bits_sha256']), allow_pickle=False)
    if bits.shape != (N_BITS,) or len(np.unique(bits)) != len(bits) or not np.array_equal(bits, other_bits):
        raise ValueError('The original FPNet checkpoints require an identical ordered feature basis')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('FPNet comparison and molecular identities use the fixed competition RDKit')
    sys.path.insert(0, str(model / 'code'))
    from casmi import chem, fpnet

    if not np.issubdtype(bits.dtype, np.integer) or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS:
        raise ValueError('Malformed ordered FPNet feature coordinates')
    bank = fpnet.ModelBank([str(model / 'fpnet_0.pt'), str(model / 'fpnet_1.pt'), str(fold)], device='cpu')
    if len(bank.models) != 3 or any(m.nbits != len(bits) for m in bank.models):
        raise ValueError('Native A, B, and Fold0 checkpoints do not match the fingerprint basis')
    return bank, bits, chem, fpnet


def vectors(groups, bank, fpnet):
    import numpy as np
    import torch

    requests = []
    spans = []
    for scans in groups:
        single, merged = spectrum_views(scans[:MAX_SCANS])
        start = len(requests)
        requests.extend(single)
        pivot = len(requests)
        requests.extend(merged)
        if not start < pivot < len(requests):
            raise ValueError('A frozen spectral group has no individual or merged views')
        spans.append((start, pivot, len(requests)))
    sequence = sorted(range(len(requests)), key=lambda i: len(requests[i]['mz']))
    scores = np.empty((len(requests), N_BITS), dtype=np.float32)
    embeddings = np.empty((len(requests), 2 * bank.models[0].d), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(sequence), 16):
            ids = sequence[start:start + 16]
            args = fpnet.collate([requests[i] for i in ids], 'cpu')
            a, _, embedding = bank.models[0](*args, return_emb=True)
            b, _ = bank.models[1](*args)
            fold, _ = bank.models[2](*args)
            scores[ids] = torch.stack((a, b, fold)).mean(0).cpu().numpy()
            embeddings[ids] = embedding.cpu().numpy()
    if not np.isfinite(scores).all() or not np.isfinite(embeddings).all():
        raise ValueError('Nonfinite frozen FPNet features')
    pooled_logits = np.stack([1.5 * 0.5 * (scores[a:b].mean(0) + scores[b:c].mean(0)) for a, b, c in spans])
    pooled_embeddings = np.stack([0.5 * (embeddings[a:b].mean(0) + embeddings[b:c].mean(0)) for a, b, c in spans])
    return pooled_logits, pooled_embeddings, len(requests)


def check_anchor(inputs, anchor, bank, fpnet):
    import numpy as np
    import pyarrow.parquet as pq

    cache = locate(inputs, 'e18057_c34_query_logits_seal.json', anchor['ref'].split('/')[1])
    seal = json.loads(checked(cache, anchor['seal_sha256']).read_bytes())
    query = locate(inputs, 'test.parquet', anchor['source']['blind'].split('/')[1])
    groups = defaultdict(list)
    for row in pq.read_table(checked(query, anchor['source']['query_sha256'])).to_pylist():
        groups[row['molecule_id']].append(as_view(row))
    if len(groups) != 57 or sum(map(len, groups.values())) != 201 or seal['source'] != anchor['source']:
        raise ValueError('Frozen anonymous E18057 anchor is misaligned')
    path = checked(cache.with_name('e18057_c34_query_logits.npz'), seal['logits_sha256'])
    with np.load(path, allow_pickle=False) as payload:
        roster = list(payload['molecule_id'])
        if len(roster) != 57 or set(roster) != groups.keys():
            raise ValueError('Anchor logits refer to different queries')
        subset = roster[:ANCHOR_CASES]
        result, _, views = vectors([groups[k] for k in subset], bank, fpnet)
        error = np.abs(result - payload['logits'][:ANCHOR_CASES])
    if error.max() > .05 or np.mean(error) > .002:
        raise ValueError('Native C34 feature replay disagrees with the frozen CPU anchor')
    return dict(cases=len(subset), scans=sum(len(groups[k]) for k in subset), views=views,
                max_abs_logit_error=float(error.max()), mean_abs_logit_error=float(error.mean()))


def run(inputs, out, stage, pins, anchor, assets, fold_fixed):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from rdkit import RDLogger

    torch.set_num_threads(4)
    RDLogger.DisableLog('rdApp.*')
    started = monotonic()
    inv = INVENTORY.split('/')[1]
    report = locate(inputs, 'native_training_inventory.json', inv)
    receipt = json.loads(checked(report, pins['inventory_seal']).read_bytes())
    if receipt['file_hashes'] != pins['inventory_files'] or receipt['eligible_native_queries'] != 902:
        raise ValueError('Frozen inventory receipt differs')
    for panel in receipt['output_asset_exclusion_audit'].values():
        if any(panel.values()):
            raise ValueError('Upstream isolation is required for every panel')
    if set(receipt['output_asset_exclusion_audit']) != {'E18057', 'E180121', 'NP234', 'WHUF'}:
        raise ValueError('Expected four explicitly isolated upstream source panels')
    tables = {name: pq.read_table(checked(locate(inputs, name, inv), pin)).to_pylist()
              for name, pin in pins['inventory_files'].items()}
    labels = checked(locate(inputs, 'labels.parquet', MB110.split('/')[1]), MB110_PIN)
    allowed, scope = purge_massbank(tables['native_decoy_pool.parquet'], pq.read_table(labels).to_pylist())
    by_group = defaultdict(list)
    for row in tables['native_training_spectra.parquet']:
        mid = row['molecule_id']
        if mid in allowed:
            if row['split'] != allowed[mid][1]['split']:
                raise ValueError('Spectrum and molecule folds differ')
            by_group[mid, row['adduct']].append(as_view(row))
    windows = {(row['molecule_id'], row['adduct']): row for row in tables['native_training_windows.parquet']
               if row['molecule_id'] in allowed}
    if by_group.keys() != windows.keys() or any(len(scans) != windows[k]['scans'] for k, scans in by_group.items()):
        raise ValueError('A retained native window does not match its real scans')
    selected = sorted(windows)
    if stage == 'pilot':
        strata = defaultdict(list)
        for mid, adduct in selected:
            row = windows[mid, adduct]
            if adduct in MAIN_IONS and row['truth_in_10ppm']:
                strata[row['split'], adduct].append((mid, adduct))
        if len(strata) != 2 * len(MAIN_IONS) or any(len(v) < PILOT_PER_STRATUM for v in strata.values()):
            raise ValueError('Insufficient representative native acquisitions after panel isolation')
        selected = sorted(k for v in strata.values()
                          for k in sorted(v, key=lambda k: sha256((SEED + repr(k)).encode()).digest())[:PILOT_PER_STRATUM])
    bank, bits, chem, fpnet = acquire_models(inputs, anchor['source'], assets, fold_fixed)
    parity = check_anchor(inputs, anchor, bank, fpnet)
    fwd_start = monotonic()
    logits, embedding, views = vectors([by_group[k] for k in selected], bank, fpnet)
    fwd_seconds = monotonic() - fwd_start

    roster, packed = [], []
    positive_bits = {}
    for mid, adduct in selected:
        positive, physical = allowed[mid]
        row = windows[mid, adduct]
        if mid not in positive_bits:
            raw = chem.raw_fingerprint(physical['smiles'])
            if raw is None or np.asarray(raw).shape != (chem.FP_RAW_BITS,):
                raise ValueError('A positive standard has no verified C34 structure fingerprint')
            positive_bits[mid] = np.packbits(raw[bits].astype(np.uint8), bitorder='big')
        packed.append(positive_bits[mid])
        roster.append(dict(molecule_id=mid, adduct=adduct, split=physical['split'], split_group=physical['split_group'],
                           true_candidate_id=positive, neutral_formula=physical['neutral_formula'],
                           neutral_exact_mass_da=physical['neutral_exact_mass_da'],
                           measured_neutral_mass_da=row['measured_neutral_mass_da'], truth_in_10ppm=row['truth_in_10ppm'],
                           scans_available=row['scans'], scans_encoded=min(row['scans'], MAX_SCANS)))
    pq.write_table(pa.Table.from_pylist(roster), out / ROSTER)
    np.savez_compressed(out / FEATURES, logit=logits, embedding=embedding, true_fp=np.stack(packed), bits=bits)
    (out / PHYSICAL_IDS).write_text(json.dumps(sorted(allowed), indent=2) + '\n')
    record = dict(status='sealed', stage=stage, inventory_ref=INVENTORY, mb110_ref=MB110, mb110_sha256=MB110_PIN,
                  input_pins=pins, feature_refs=dict(assets=assets, fold=fold_fixed, anchor=anchor['ref']),
                  base_bits_sha256=anchor['source']['ordered_bits_sha256'], bits=N_BITS, packed_bitorder='big',
                  embedding_dim=embedding.shape[1], model_source=anchor['source'], qb_anchor=parity,
                  panel_exclusions={**receipt['output_asset_exclusion_audit'], 'MB110': scope['after']},
                  mb110_component_filter=scope, allowed_physical_identities=len(allowed),
                  allowed_windows=len(windows), encoded_groups=len(selected), encoded_molecules=len(positive_bits),
                  encoded_views=views, encoded_by_split_adduct=[dict(split=k[0], adduct=k[1], groups=n) for k, n in
                      sorted(Counter((r['split'], r['adduct']) for r in roster).items())],
                  output_files={f: digest(out / f) for f in (ROSTER, FEATURES, PHYSICAL_IDS)},
                  seconds=monotonic() - started, feature_forward_seconds=fwd_seconds,
                  scope='Measured native adduct views, one row per identity/adduct. MB110 labels serve only in the purge. '
                        'The blind E18057 control checks frozen FPNet logits. No new weights or candidate scores are fitted.')
    (out / MANIFEST).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


def build(out, donor, stage):
    import base64

    here = Path(__file__).resolve().parent
    common = run_path(str(here.parent / 'virtual_np/build.py'))
    cache = run_path(str(here.parent / 'source_rank_fusion/los_e18057_fpnet_cache.py'))
    upstream = here.parents[2] / 'data/references'
    inv = json.loads((upstream / '075-e180-native-adduct-train-inventory-2026-11-28.json').read_bytes())
    ref = json.loads((upstream / '075-e18057-c34-query-cache-2026-11-28.json').read_bytes())
    if (inv['status'], inv['job'], ref['status']) != ('INVENTORIED', INVENTORY, 'SEALED'):
        raise ValueError('Feature extraction needs actual completed remote inventory and anchor receipts')
    if inv['result']['eligible_native_spectra'] != 2424 or ref['seal']['vector_shape'] != [57, N_BITS]:
        raise ValueError('Unexpected native train or anchor inventory')
    pins = dict(inventory_seal=inv['result_sha256'], inventory_files=inv['result']['file_hashes'])
    anchor = dict(ref=ref['cache'], seal_sha256=ref['seal_sha256'], source=ref['seal']['source'])
    book = json.loads(donor.read_bytes())
    wrapper = cache['literals'](''.join(book['cells'][4]['source']), 'FROZEN_B64', 'FROZEN_SHA256')
    inner = zlib.decompress(base64.b64decode(wrapper['FROZEN_B64']))
    if sha256(inner).hexdigest() != wrapper['FROZEN_SHA256']:
        raise ValueError('Recorded notebook wrapper changed')
    cell = ''.join(json.loads(inner)['cells'][34]['source'])
    original = cache['function'](cache['literals'](cell, 'CORE')['CORE'], 'molecule_logits')
    if (sha256(cell.encode()).hexdigest(), sha256(original.encode()).hexdigest()) != (
            anchor['source']['native_cell_sha256'], anchor['source']['helper_sha256']):
        raise ValueError('Only the exactly audited original C34 spectrum preprocessing is supported')
    method = ast.parse(original).body[0]
    method.name = 'spectrum_views'
    method.args.args = method.args.args[1:]
    stop = next(i for i, node in enumerate(method.body) if isinstance(node, ast.If)
                and ast.unparse(node.test) == 'not items_s')
    method.body = [*ast.parse('import numpy as np').body, *method.body[1:stop],
                   ast.parse('return items_s, items_m').body[0]]
    worker = Path(__file__).read_text().split('\ndef build(', 1)[0] + '\n' + ast.unparse(method) + '\n'
    compile(worker, 'feature_worker.py', 'exec')
    archive = {'feature_worker.py': common['pack'](worker.encode()),
               'inventory.py': common['pack']((here / 'native_adduct_train_inventory.py').read_bytes()),
               'frozen_identity.py': common['pack']((here / 'select.py').read_bytes())}
    assets = cache['ASSETS'] + '/9'
    fold = cache['FOLD']
    runner = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='native-fpnet-features-') as directory:
    scratch=Path(directory)
    for name,(data,pin) in {archive!r}.items():
        raw=zlib.decompress(base64.b64decode(data))
        if sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (scratch/name).write_bytes(raw)
    sys.path.insert(0, str(scratch))
    from feature_worker import run
    run(inputs,Path('/kaggle/working'),{stage!r},{pins!r},{anchor!r},{assets!r},{fold!r})
"""
    slug = f'enveda-075-e180-native-fpnet-features-{stage}'
    compile(runner, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(runner)
    meta = dict(id='jiyujia/' + slug, title=slug, language='python', kernel_type='script', code_file='run.py',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'], competition_sources=[],
                dataset_sources=[common['WHEEL'], assets, fold],
                kernel_sources=[INVENTORY, MB110, anchor['source']['blind'], anchor['ref']])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(runtime_sha256=sha256(runner.encode()).hexdigest(), stage=stage, sources=meta['kernel_sources'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--donor', type=Path, required=True)
    cli.add_argument('--stage', choices=('pilot', 'full'), default='pilot')
    print(json.dumps(build(**vars(cli.parse_args()))))
