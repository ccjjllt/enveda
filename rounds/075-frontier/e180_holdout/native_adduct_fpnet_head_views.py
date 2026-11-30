"""Freeze three original FPNet heads by measured view and compare fixed native-adduct bags."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from time import monotonic


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e180-native-fpnet-head-views'
SEAL = 'e180_native_fpnet_head_views_seal.json'
EXTERNAL = 'e18057_native_fpnet_head_views.npz'
ROWS = 'native_fpnet_head_view_bag_ranks.json'
HEADS = ('a', 'b', 'fold0')
VIEWS = ('balanced', 'individual_mean', 'merged_mean', 'low_ce', 'high_ce')
ARMS = ('c34', *HEADS, 'individual_mean', 'merged_mean', 'low_ce', 'high_ce')
IONS = ('[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-', '[M+NH4]+')
N_BITS, MAX_SCANS = 10226, 16
WRONG_MAX_DA = 10.0
POLICY = (
    'Reuse the frozen C34 per-scan and merged-spectrum preprocessing, using the same measured adduct, '
    'recorded eV and three original checkpoints. Balanced is the original average of single and merged '
    'views. Lowest and highest mean all scans at the respective observed eV, falling back to balanced '
    'if there is only one measured energy. Select between individual balanced heads and low/high '
    'ensemble views using only the frozen training folds and the identical 17-structure candidate '
    'bags. Score the frozen validation fold and the preexisting nearest same-ion wrong-spectrum '
    'mapping separately. E18057 has anonymous spectra and frozen logits only. Candidate presence in '
    'a labelled bag is conditional and does not measure open retrieval or submission MRR.'
)


def encode_views(groups, bank, fpnet):
    import numpy as np
    import torch

    requests, spans = [], []
    for scans in groups:
        scans = scans[:MAX_SCANS]
        individual, merged = spectrum_views(scans)
        if not individual or not merged or len(individual) != len(scans):
            raise ValueError('Frozen data do not have aligned per-scan and merged views')
        start = len(requests)
        pivot = start + len(individual)
        requests.extend(individual)
        requests.extend(merged)
        energies = np.array([scan['ce'] for scan in scans])
        if not np.isfinite(energies).all():
            raise ValueError('All native view comparisons require real collision energy')
        spans.append((start, pivot, len(requests), energies))
    sequence = sorted(range(len(requests)), key=lambda i: len(requests[i]['mz']))
    model_logits = np.empty((len(sequence), len(HEADS), N_BITS), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(sequence), 16):
            batch = sequence[start:start+16]
            args = fpnet.collate([requests[i] for i in batch], 'cpu')
            raw = torch.stack([model(*args)[0] for model in bank.models], dim=1)
            model_logits[batch] = raw.cpu().numpy()
    if not np.isfinite(model_logits).all():
        raise ValueError('A native FPNet head produced nonfinite logits')
    views = np.empty((len(groups), len(HEADS), len(VIEWS), N_BITS), dtype=np.float32)
    energy_groups = np.empty(len(groups), dtype=np.int16)
    for i, (start, pivot, end, energy) in enumerate(spans):
        single = model_logits[start:pivot]
        individual = single.mean(0)
        merged = model_logits[pivot:end].mean(0)
        balanced = (individual + merged) * .5
        energy_groups[i] = len(np.unique(energy))
        low = single[energy == energy.min()].mean(0) if energy_groups[i] > 1 else balanced
        high = single[energy == energy.max()].mean(0) if energy_groups[i] > 1 else balanced
        views[i] = 1.5 * np.stack((balanced, individual, merged, low, high), axis=1)
    return views, energy_groups, len(requests)


def arm_logits(views):
    """Expose fixed arm names to an independently packaged blind ranker."""
    import numpy as np

    pooled = views.mean(1)
    return np.stack([pooled[:, 0], *(views[:, k, 0] for k in range(3)),
                     *(pooled[:, k] for k in range(1, len(VIEWS)))], axis=1)


def read_blind(inputs, pins, provenance):
    import numpy as np
    import pyarrow.parquet as pq

    manifest = locate(inputs, 'blind_manifest.json', pins['blind'].split('/')[1])
    blind = json.loads(checked(manifest, provenance['query_manifest_sha256']).read_bytes())
    path = locate(inputs, 'e18057_c34_query_logits_seal.json', pins['cache'].split('/')[1])
    cache = json.loads(checked(path, pins['cache_sha256']).read_bytes())
    if ((blind['molecules'], blind['spectra'], blind['with_collision_energy']) != (57, 201, 201)
            or cache['source'] != provenance or cache['vector_shape'] != [57, N_BITS] or cache['status'] != 'sealed'):
        raise ValueError('External E18057 anonymous query or C34 cache receipt changed')
    with np.load(checked(path.with_name('e18057_c34_query_logits.npz'), cache['logits_sha256']), allow_pickle=False) as data:
        ids = data['molecule_id'].tolist()
        logits = data['logits']
        bits = data['selected_raw_bits']
        masses = data['target_mass']
    query = checked(manifest.with_name('test.parquet'), provenance['query_sha256'])
    pooled, by_ion = defaultdict(list), defaultdict(list)
    columns = ('molecule_id', 'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev',
               'ms2_mzs', 'ms2_normalized_intensities')
    for row in pq.read_table(query, columns=list(columns)).to_pylist():
        q, ion = row['molecule_id'], row['adduct']
        view = as_view(row)
        pooled[q].append(view)
        by_ion[q, ion].append(view)
    if len(ids) != 57 or masses.shape != (57,) or any(not np.isfinite(x).all() for x in (masses, logits)) or (
            set(ids) != pooled.keys() or sum(map(len, pooled.values())) != 201 or len(by_ion) != 64):
        raise ValueError('External spectra differ from the frozen anonymous query/C34 alignment')
    return ids, logits, bits, masses, pooled, by_ion


def score_bags(rows, views, fingerprint, answers, energy_groups):
    import numpy as np
    from frozen_bags import metrics, wrong_donors

    arm_inputs = arm_logits(views)
    fp = fingerprint.astype(np.float32)
    scores = np.einsum('gkb,gab->gak', fp, arm_inputs, optimize=True)
    ordering = np.argsort(-scores, axis=2, kind='stable')
    ranks = np.argmax(ordering == answers[:, None, None], axis=2) + 1
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite conditional structure score')
    restricted = ['c34', *HEADS, 'low_ce', 'high_ce']
    chosen, train_metrics = {}, {}
    for ion in IONS:
        use = [i for i, row in enumerate(rows) if row['split'] == 'train' and row['adduct'] == ion]
        train = [rows[i] for i in use]
        counts = Counter(row['molecule_id'] for row in train)
        weights = np.array([1 / counts[row['molecule_id']] for row in train])
        mrr = dict(zip(ARMS, np.average(1. / ranks[use], axis=0, weights=weights).tolist(), strict=True))
        chosen[ion] = max(restricted, key=mrr.__getitem__)
        train_metrics[ion] = dict(identities=len(counts), mrr=mrr)
    chosen_cols = np.array([ARMS.index(chosen[row['adduct']]) for row in rows])
    selected = ranks[np.arange(len(rows)), chosen_cols]
    wrong = wrong_donors(rows)
    receiving = sorted(wrong)
    donating = [wrong[i][0] for i in receiving]
    wrong_score = np.einsum('gkb,gb->gk', fp[receiving], arm_inputs[donating, chosen_cols[receiving]], optimize=True)
    order = np.argsort(-wrong_score, axis=1, kind='stable')
    wrong_rank = dict(zip(receiving, (np.argmax(order == answers[receiving, None], axis=1) + 1).tolist(), strict=True))
    strata = {'all': lambda row: True, **{ion: lambda row, ion=ion: row['adduct'] == ion for ion in IONS}}
    groups = {}
    for label, keep in strata.items():
        use = [i for i, row in enumerate(rows) if row['split'] == 'validation' and keep(row)]
        if not use:
            continue
        paired = [i for i in use if i in wrong_rank]
        paired_rows = [rows[i] for i in paired]
        groups[label] = dict(
            validation={name: metrics([rows[i] for i in use], values[use], ranks[use, 0])
                        for name, values in zip((*ARMS, 'training_selected'), (*ranks.T, selected), strict=True)},
            real_vs_wrong=(metrics(paired_rows, selected[paired], np.array([wrong_rank[i] for i in paired]))
                           if paired else {}),
            paired=len(paired), equal_scan_count_pairs=sum(rows[i]['scans_encoded'] == rows[wrong[i][0]]['scans_encoded']
                                                          for i in paired),
            multiple_energy_groups=int((energy_groups[use] > 1).sum()),
        )
    ledger = {row['molecule_id']+'|'+row['adduct']:
              dict(split=row['split'], adduct=row['adduct'], energy_levels=int(energy_groups[i]),
                   ranks=dict(zip(ARMS, ranks[i].tolist(), strict=True)), training_selected=int(selected[i]),
                   wrong_rank=wrong_rank.get(i), donor=rows[wrong[i][0]]['molecule_id'] if i in wrong else None)
              for i, row in enumerate(rows)}
    return chosen, train_metrics, groups, ledger


def run(inputs, out, pins, provenance):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from rdkit import RDLogger
    from frozen_bags import read_data

    begin = monotonic()
    torch.set_num_threads(4)
    RDLogger.DisableLog('rdApp.*')
    inv = pins['inventory'].split('/')[1]
    inventory = locate(inputs, 'native_training_inventory.json', inv)
    summary = json.loads(checked(inventory, pins['inventory_seal']).read_bytes())
    name = 'native_training_spectra.parquet'
    if summary['file_hashes'][name] != pins['inventory_spectra'] or any(
            any(status.values()) for status in summary['output_asset_exclusion_audit'].values()):
        raise ValueError('Native calibration spectra differ from the isolation-audited inventory')
    rows, archived, _, answers, fingerprints, census = read_data(
        inputs, pins['feature'], pins['feature_seal'], pins['decoys'], pins['decoys_seal'], SHIFTS)
    if len(rows) != 172 or len({(r['molecule_id'], r['adduct']) for r in rows}) != len(rows):
        raise ValueError('The original fixed 172 native-adduct candidate windows changed')
    bag_keys = [(row['molecule_id'], row['adduct']) for row in rows]
    wanted = dict(zip(bag_keys, rows, strict=True))
    spectra = defaultdict(list)
    for row in pq.read_table(checked(locate(inputs, name, inv), pins['inventory_spectra'])).to_pylist():
        key = row['molecule_id'], row['adduct']
        if key in wanted:
            if row['split'] != wanted[key]['split']:
                raise ValueError('A training spectrum moved across the frozen scaffold split')
            spectra[key].append(as_view(row))
    if spectra.keys() != wanted.keys() or any(len(s) != wanted[key]['scans_available'] for key, s in spectra.items()):
        raise ValueError('Fixed native candidate windows do not recover the original measured spectra')

    ids, original, original_bits, masses, pooled, by_ion = read_blind(inputs, pins, provenance)
    bank, bits, _, fpnet = acquire_models(inputs, provenance, pins['assets'], pins['fold'])
    if not np.array_equal(bits, original_bits):
        raise ValueError('The original ordered feature basis differs between the held-out query and native bags')
    calibrated, energies, bag_views = encode_views([spectra[key] for key in bag_keys], bank, fpnet)
    bag_error = np.abs(calibrated[:, :, 0].mean(1) - archived)
    mixed, _, mixed_count = encode_views([pooled[q] for q in ids], bank, fpnet)
    external_error = np.abs(mixed[:, :, 0].mean(1) - original)
    parity = {label: dict(max=float(error.max()), mean=float(error.mean()))
              for label, error in (('fixed_native_bags', bag_error), ('anonymous_e18057', external_error))}
    if any(v['max'] > .05 or v['mean'] > .002 for v in parity.values()):
        raise ValueError(f'The balanced mean of the same three FPNet heads disagrees with the C34 cache: {parity}')
    del mixed, bag_error, external_error
    choices, training, comparison, ledger = score_bags(rows, calibrated, fingerprints, answers, energies)
    (out / ROWS).write_text(json.dumps(ledger, separators=(',', ':'), allow_nan=False) + '\n')

    keys = sorted(by_ion)
    vectors, external_energies, remote_views = encode_views([by_ion[key] for key in keys], bank, fpnet)
    mass = dict(zip(ids, masses, strict=True))
    dominant = {q: min((a for other, a in keys if other == q), key=lambda a: (-len(by_ion[q, a]), a)) for q in ids}
    donors = {}
    for q in ids:
        ion = dominant[q]
        distance, other = min(((abs(mass[q] - mass[donor]), donor) for donor, a in keys if donor != q and a == ion),
                              default=(float('inf'), ''))
        donors[q] = (other, float(distance)) if distance <= WRONG_MAX_DA else ('', None)
    if sum(dominant[q] == '[M+NH4]+' and bool(donors[q][0]) for q in ids) != 13:
        raise ValueError('The controlled external ammonium wrong-spectrum eligibility changed')
    donor_counts = [len(by_ion[donors[q][0], dominant[q]]) if donors[q][0] else 0 for q in ids]
    np.savez_compressed(out / EXTERNAL, heads=np.asarray(HEADS), views=np.asarray(VIEWS), bits=bits, logits=vectors,
                        molecule_id=np.asarray([q for q, _ in keys]), adduct=np.asarray([a for _, a in keys]),
                        scans=np.asarray([len(by_ion[k]) for k in keys]), energy_levels=external_energies,
                        all_ids=np.asarray(ids), target_mass=masses, dominant_adduct=np.asarray([dominant[q] for q in ids]),
                        wrong_id=np.asarray([donors[q][0] for q in ids]),
                        wrong_adduct=np.asarray([dominant[q] if donors[q][0] else '' for q in ids]),
                        wrong_scan_count=np.asarray(donor_counts),
                        wrong_gap_da=np.asarray([donors[q][1] if donors[q][1] is not None else -1. for q in ids]))
    record = dict(status='sealed', cases=57, spectra=201, no_e18057_labels=True, native_bags=len(rows),
                  native_split=census, checkpoint_heads=list(HEADS), views=list(VIEWS), bits=N_BITS,
                  model_calls=dict(native_bag_requests=bag_views, external_parity_requests=mixed_count,
                                   external_native_requests=remote_views), original_model_parity=parity,
                  external_vector_shape=list(vectors.shape), external_wrong_pairs=sum(bool(d[0]) for d in donors.values()),
                  external_same_scan_pairs=sum(n == len(by_ion[q, dominant[q]]) for q,n in zip(ids, donor_counts, strict=True)),
                  external_wrong_source='Same anonymous E18057 acquisition, actual matched adduct, distinct query. '
                                        'Scaffold separation is checkable only in independent scoring.',
                  selector_training_only=choices, selector_training_metrics=training, fixed_bag_holdout=comparison,
                  outputs={name: digest(out / name) for name in (EXTERNAL, ROWS)}, sources=pins, policy=POLICY,
                  seconds=round(monotonic()-begin, 2))
    (out / SEAL).write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: record[key] for key in ('status','cases','original_model_parity','selector_training_only',
                                                 'external_vector_shape','seconds')}), flush=True)


def build(out, donor):
    import native_adduct_fpnet_features as original
    import native_adduct_listwise_probe as bags
    from native_adduct_blind_query_features import spectrum_views_source

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    upstream = run_path(str(HERE.parent / 'source_rank_fusion/los_e18057_fpnet_cache.py'))

    def receipt(stem):
        return json.loads((REFS / f'075-{stem}-2026-11-28.json').read_bytes())

    cache = receipt('e18057-c34-query-cache')
    native = receipt('e180-native-fpnet-features-full')
    decoys = receipt('e180-native-adduct-pubchem-decoy-pool')
    inv = receipt('e180-native-adduct-train-inventory')
    if (cache['status'], native['status'], decoys['status'], inv['status']) != (
            'SEALED', 'SEALED', 'POOL_SEALED', 'INVENTORIED'):
        raise ValueError('Use held-out PubChem bags and independently frozen native and anonymous spectra')
    provenance = cache['seal']['source']
    prior = native['result']
    if (prior['model_source'] != provenance or prior['input_pins']['inventory_seal'] != inv['result_sha256']
            or sha256(donor.read_bytes()).hexdigest() != provenance['donor_notebook_sha256']
            or prior['output_files'][bags.ALLOWED_IDS] != decoys['result']['allowed_physical_ids_sha256']):
        raise ValueError('The frozen donor, native spectra, decoys and original feature run must agree')
    pins = dict(blind=provenance['blind'], cache=cache['cache'], cache_sha256=cache['seal_sha256'],
                inventory=inv['job'], inventory_seal=inv['result_sha256'],
                inventory_spectra=inv['result']['file_hashes']['native_training_spectra.parquet'],
                feature=native['feature'], feature_seal=native['result_sha256'], decoys=decoys['job'],
                decoys_seal=decoys['report_sha256'], assets=prior['feature_refs']['assets'], fold=prior['feature_refs']['fold'])
    mass_source = (HERE.parent / 'source_rank_fusion/e180_precursor_transfer.py').read_text()
    mass_names = {'PROTON', 'WATER', 'SHIFTS'}
    mass = '\n'.join(ast.get_source_segment(mass_source, node) for node in ast.parse(mass_source).body
                     if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) in mass_names for t in node.targets))
    bag_source = Path(bags.__file__).read_text().split('\ndef build(', 1)[0] + f'\nIONS={IONS!r}\n'
    source_names = ('HEADS','VIEWS','ARMS','IONS','N_BITS','MAX_SCANS','WRONG_MAX_DA','SEAL','EXTERNAL','ROWS','POLICY')
    helper = '\n\n'.join(getsource(f) for f in (original.checked, original.locate, original.as_view, original.acquire_models,
                                               digest, encode_views, arm_logits, read_blind, score_bags, run))
    header = ('import json,os,subprocess,sys,tempfile\nfrom collections import Counter,defaultdict\n'
              'from hashlib import file_digest\nfrom pathlib import Path\nfrom time import monotonic\n'
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n")
    call = f'''with tempfile.TemporaryDirectory(prefix='native-fpnet-head-views-') as tmp:
    (Path(tmp)/'frozen_bags.py').write_text({bag_source!r})
    sys.path.insert(0,tmp)
    run(inputs,out,{pins!r},{provenance!r})
'''
    source = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{n}={globals()[n]!r}' for n in source_names),
                           mass, spectrum_views_source(donor, provenance, upstream), helper, call))
    compile(bag_source, 'frozen_bags.py', 'exec')
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out/'run.py').write_text(source)
    meta = dict(id=f'jiyujia/{SLUG}',title=SLUG,language='python',kernel_type='script',code_file='run.py',
                docker_image=common['IMAGE'],is_private=True,enable_gpu=False,enable_internet=False,
                competition_sources=[],dataset_sources=[common['WHEEL'],pins['assets'],pins['fold']],
                kernel_sources=[pins[k] for k in ('blind','cache','inventory','feature','decoys')])
    (out/'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(source.encode()).hexdigest(), mounts=meta['kernel_sources'],
                outputs=[SEAL,EXTERNAL,ROWS])


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--donor', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
