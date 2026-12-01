"""Freeze source-bound MultiMS2 H/Na pairs after a train and APEX peak-copy audit."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import multims2_dual_adduct_census as census
import zenotof_ion_probe as zenotof


HERE = Path(__file__).resolve().parent
ROOT = census.ROOT
SLUG = 'enveda-075-multims2-adduct-copy-holdout'
OUTPUT = 'multims2_adduct_copy_holdout.json'
ROSTER = 'multims2_adduct_blind_pairs.json'
POLICY = (
    'Retain CID pairs at the same author dataset and exact measured energy after excluding peak near-copies '
    'from official training and legally usable APEX. Seen structures are retained for this scan-level '
    'mechanism diagnostic. A matched wrong sodium spectrum must share author dataset and energy, differ in '
    'identity and generic scaffold, and be within 10 Da. Use the genuine sodium precursor for both arms. '
    'Publish only anonymous spectra and aggregate coverage. Labels stay in the public source for separate grading.'
)


def audit(inputs, out, pins):
    from functools import lru_cache
    from gzip import open as gzip_open
    from time import monotonic

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the official normalization toolkit')
    src = file_for(inputs, pins['source'], SOURCE_SEAL)
    seal = json.loads(checked(src, pins['source_pin']).read_bytes())
    if (seal['status'], seal['cid_records'], seal['data_license']) != ('sealed', 35673, 'CC0-1.0'):
        raise ValueError('Unexpected author CID source')
    source = checked(src.with_name(SOURCE_ROWS), seal['cid_sha256'])
    tautomer = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=12000)
    def structure(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
            return None
        Chem.RemoveStereochemistry(mol)
        canonical = tautomer.Canonicalize(mol)
        raw = Chem.MolToInchiKey(mol)[:14]
        identity = Chem.MolToInchiKey(canonical)[:14]
        if len(raw) != 14 or len(identity) != 14:
            return None
        cores = generic_cores(mol) | generic_cores(canonical)
        return raw, identity, CalcExactMolWt(mol), cores

    groups, raw_keys, scaffolds = defaultdict(lambda: defaultdict(list)), defaultdict(set), defaultdict(set)
    counts = Counter()
    with gzip_open(source, 'rt') as rows:
        for line in rows:
            row = json.loads(line)
            ion = row['adduct']
            if ion not in SHIFTS or row['mode'] != 'positive' or len(row['peaks']) < 6:
                continue
            profile = structure(row['smiles'])
            if profile is None:
                continue
            raw, key, neutral, family = profile
            mass = float(row['precursor'])
            if abs(mass - SHIFTS[ion] - neutral) > neutral * 1e-5:
                continue
            counts[ion] += 1
            if row['dataset'] and row['energy']:
                groups[key, row['dataset'], row['energy']][ion].append(row)
                raw_keys[key].add(raw)
                scaffolds[key].update(family)
    groups = {key: ions for key, ions in groups.items() if ions.keys() == SHIFTS.keys()}
    identities = {key for key, _, _ in groups}
    previous = pins['census']
    if dict(counts) != previous['accepted_by_ion'] or (len(groups), len(identities)) != (
            previous['paired_dataset_energy_groups'], previous['paired_identities']):
        raise ValueError('Original pair census differs from the exact archived source')

    train, = [path for path in inputs.rglob('train.parquet') if COMPETITION.lower() in map(str.lower, path.parts)]
    train = checked(train, TRAIN_PIN)
    family_keys = {key for identity in identities for key in (*raw_keys[identity], identity)}
    seen = set()
    for batch in pq.ParquetFile(train).iter_batches(batch_size=131072, columns=['inchikey14']):
        seen.update(family_keys.intersection(batch.column(0).to_pylist()))
    if any(key not in seen and seen.isdisjoint(raw_keys[key]) for key in identities):
        raise ValueError('The original all-seen structure cohort did not reproduce')

    scans, by_group = [], defaultdict(lambda: defaultdict(list))
    for group, ions in sorted(groups.items()):
        ce = measured_energy(group[2])
        if ce is None or ce[1] != 1:
            continue
        for ion, ions_rows in ions.items():
            for row in ions_rows:
                mass = float(row['precursor'])
                peaks = normalize(*zip(*row['peaks']))
                if peaks is None:
                    continue
                mz, intensity = peaks
                if np.count_nonzero(mz < mass - .5) < 6:
                    continue
                by_group[group][ion].append(len(scans))
                scans.append(dict(adduct=ion, prec=mass, ce=ce[0], mz=mz.tolist(), it=intensity.tolist(),
                                  accession=row['accession']))
    copies, copy_trace = near_copies(inputs, scans, train, pins['banks'], pins['array_pins'])
    admitted = {}
    for group, ions in by_group.items():
        kept = {ion: [scans[i] for i in offsets if i not in copies] for ion, offsets in ions.items()}
        if kept.keys() == SHIFTS.keys() and all(kept.values()):
            admitted[group] = {ion: min(values, key=lambda x: (-len(x['mz']), x['accession'])) for ion, values in kept.items()}

    pairs = []
    for (key, dataset, energy), selected in sorted(admitted.items()):
        proton, sodium = selected[PROTON], selected[SODIUM]
        alias = sha256(repr((key, dataset, energy, proton['accession'], sodium['accession'])).encode()).hexdigest()[:24]
        choices = []
        for (other, other_data, other_energy), records in admitted.items():
            donor = records[SODIUM]
            gap = abs(donor['prec'] - sodium['prec'])
            if (other != key and dataset == other_data and energy == other_energy and gap <= 10
                    and scaffolds[key] and scaffolds[other] and scaffolds[key].isdisjoint(scaffolds[other])):
                choices.append((abs(len(donor['mz']) - len(sodium['mz'])), gap, other, donor))
        def anonymous(scan):
            return {k: scan[k] for k in ('adduct', 'prec', 'ce', 'mz', 'it')}
        pair = dict(alias=alias, proton=anonymous(proton), sodium=anonymous(sodium), wrong_sodium=None)
        if choices:
            _, gap, _, donor = min(choices)
            pair.update(wrong_sodium=dict(anonymous(donor), prec=sodium['prec']), donor_gap_da=gap)
        pairs.append(pair)

    pair_sha = output(out / ROSTER, dict(scope='seen_identity_no_peak_copy_detected', pairs=pairs))
    result = dict(status='sealed', source_ref=pins['source'], source_sha256=pins['source_pin'],
                  groups_before_scan_filter=len(groups), seen_identities=len(identities),
                  audited_scans=len(scans), excluded_copy_scans=len(copies), copy_comparisons=dict(copy_trace),
                  reference_sources=dict(Counter(source for sources in copies.values() for source in sources)),
                  paired_groups=len(pairs), paired_identities=len({key for key, _, _ in admitted}),
                  wrong_sodium_pairs=sum(row['wrong_sodium'] is not None for row in pairs),
                  labels_exported=False, competition_submission=False, competition_test_read=False,
                  pair_sha256=pair_sha, policy=POLICY, seconds=monotonic() - started)
    print(json.dumps(dict(aggregate_sha256=output(out / OUTPUT, result), **result), allow_nan=False), flush=True)


def build(out, version=1):
    refs = ROOT / 'data/references'
    source = json.loads((refs / '075-multims2-source-2026-11-30.json').read_bytes())
    pairs = json.loads((refs / '075-multims2-dual-adduct-census-2026-12-01.json').read_bytes())
    if (source['status'], pairs['status'], pairs['source_ref']) != ('VERIFIED_SOURCE', 'VERIFIED_CENSUS', source['ref']):
        raise ValueError('Require the verified author asset and exact pair census')
    banks = json.loads((refs / '075-li2023-plant-mzvault-coverage-2026-11-29.json').read_bytes())['result']['original_apex']
    arrays = json.loads((refs / '075-multims2-mb110-coverage-2026-11-30.json').read_bytes())['result']['source_audit_sha256']
    pins = dict(source=source['ref'], source_pin=source['aggregate_sha256'], census=pairs['result'], banks=banks,
                array_pins={name: arrays[name] for name in ('ext_mz.npy', 'ext_in.npy')})
    packaged = run_path(str(ROOT / 'rounds/075-frontier/virtual_np/build.py'))
    fusion = HERE.parent / 'source_rank_fusion'
    helpers = run_path(str(fusion / 'real_trace_build.py'))['functions']
    constants = {name: getattr(census, name) for name in ('SOURCE_SEAL', 'SOURCE_ROWS')}
    constants.update({name: getattr(census.common, name) for name in ('COMPETITION', 'TRAIN_PIN', 'SHIFTS', 'PROTON', 'SODIUM')})
    constants.update(OUTPUT=OUTPUT, ROSTER=ROSTER, POLICY=POLICY)
    runtime = '\n\n'.join((
        'from collections import Counter, defaultdict\nfrom hashlib import file_digest, sha256\n'
        'import json, sys, subprocess\nfrom pathlib import Path\nimport numpy as np\ninputs=Path("/kaggle/input")',
        packaged['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        helpers(fusion / 'sim_pair_real_blind.py', ('file_for',)),
        helpers(HERE.parent / 'e180_holdout/curate.py', ('normalize', 'near_peaks', 'near_duplicate')),
        *(getsource(method) for method in (census.common.digest, census.common.checked, census.common.generic_cores,
                                           zenotof.measured_energy, zenotof.near_copies, zenotof.output, audit)),
        f'audit(inputs, Path("/kaggle/working"), {pins!r})', '',
    ))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{census.common.OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[census.common.COMPETITION],
                kernel_sources=[pins['source']], dataset_sources=[packaged['WHEEL'] + '/1', *(bank['ref'] for bank in banks.values())],
                docker_image=packaged['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(metadata)
    (out / 'run.py').write_text(runtime)
    return dict(status='PACKAGED', ref=f'{meta["id"]}/{version}', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), private=True, internet=False, device='CPU',
                source=pins['source'], outputs=[OUTPUT, ROSTER], observer_output=OUTPUT,
                competition_submission=False, competition_test_read=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
