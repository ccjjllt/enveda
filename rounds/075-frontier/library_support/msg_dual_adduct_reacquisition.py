"""Measure seen-identity H/Na eligibility after source separation and scan de-duplication."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import msg_dual_adduct_freeze as previous


SLUG = 'enveda-075-msg-dual-adduct-reacquisition'


def family(text):
    token = ''.join(character for character in str(text or '').casefold() if character.isalnum())
    if any(word in token for word in ('orbitrap', 'fticr', 'exactive', 'fouriertransform')) or token == 'ft':
        return 'FT'
    if any(word in token for word in ('tof', 'synapt', 'tims', 'watersxevo')):
        return 'TOF'
    if 'qtrap' in token or 'triplequad' in token or token in {'qqq', 'qqqqtrap'}:
        return 'QQQ'
    if 'iontrap' in token or token in {'it', 'ltq'}:
        return 'IT'
    return None


def freeze(inputs, out, config):
    from bisect import bisect_left, bisect_right
    from collections import Counter, defaultdict
    from functools import lru_cache
    from time import monotonic

    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    asset_path, = (file for file in inputs.rglob(SEAL) if config['ref'].split('/')[1] in file.parts)
    seal = json.loads(checked(asset_path, config['pin']).read_bytes())
    source = pq.read_table(checked(asset_path.with_name(ASSET), seal['peaks_sha256']))
    if (seal['status'], seal['rows'], seal['includes_gnps_records'], source.num_rows) != ('sealed', 54345, False, 54345):
        raise ValueError('Expected the same verified MassSpecGym release')

    @lru_cache(maxsize=30000)
    def chemistry(smiles):
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if molecule is None or len(Chem.GetMolFrags(molecule)) != 1 or Chem.GetFormalCharge(molecule):
            return None
        key = identify(smiles)
        if key is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        return key, Chem.MolToInchiKey(molecule)[:14], CalcExactMolWt(molecule), generic_cores(molecule)

    counts, rejections = Counter(), Counter()
    groups, raw_to_keys, scaffolds = {}, defaultdict(set), defaultdict(set)
    metadata = ('source_id','smiles','precursor_mz','adduct','source_instrument','peak_count')
    for index, row in enumerate(source.select(list(metadata)).to_pylist()):
        ion = row['adduct']
        device = (row['source_instrument'] or '').strip().casefold()
        value = chemistry(row['smiles'])
        if ion not in SHIFTS or not device or row['peak_count'] < 6 or not value:
            continue
        key, raw_key, mass, cores = value
        observed = row['precursor_mz']
        if abs(observed - SHIFTS[ion] - mass) > mass*1e-5:
            continue
        groups.setdefault((key, device), defaultdict(list))[ion].append(((-row['peak_count'],row['source_id']),index,observed))
        scaffolds[key].update(cores)
        raw_to_keys[raw_key].add(key)
        raw_to_keys[key[0]].add(key)
    paired = {(key, device): spectra for (key, device), spectra in groups.items() if spectra.keys() == SHIFTS.keys()}
    keys = {key for key, _ in paired}
    counts.update(mass_valid_paired_groups=len(paired),mass_valid_paired_identities=len(keys))
    if (len(paired),len(keys)) != (911,882):
        raise ValueError('The earlier neutral-mass paired roster did not reproduce')
    raw_key_column = pa.array([raw for raw, values in raw_to_keys.items() if values & keys])
    train_path, = (p for p in inputs.rglob('train.parquet') if COMPETITION.lower() in map(str.lower,p.parts))
    train = pq.ParquetFile(checked(train_path, TRAIN_PIN))
    train_columns = ('inchikey14','normalized_smiles','precursor_mz','adduct','ingest_lib','instrument_type')
    found, exposure = set(), defaultdict(set)
    observed_windows = {ion: np.unique([mz for pair in paired.values() for _,_,mz in pair[ion]]) for ion in SHIFTS}

    def indices(table, windows, include_keys):
        mass = table['precursor_mz'].to_numpy()
        relevant = np.zeros(len(table), dtype=bool)
        known = pc.is_in(table['inchikey14'],value_set=raw_key_column).to_numpy() if include_keys else relevant
        for ion, window in windows.items():
            width = np.maximum(.015, mass*25e-6)
            nearby = np.searchsorted(window,mass-width,'left') < np.searchsorted(window,mass+width,'right')
            matching = pc.fill_null(pc.equal(table['adduct'],ion),False).to_numpy()
            relevant |= matching & (nearby | known)
        return np.flatnonzero(relevant)

    for block in range(train.num_row_groups):
        table = train.read_row_group(block,columns=list(train_columns))
        matching_keys = table.filter(pc.is_in(table['inchikey14'],value_set=raw_key_column))
        for raw_key in set(matching_keys['inchikey14'].to_pylist()):
            found.update(raw_to_keys[raw_key] & keys)
        subset = table.take(pa.array(indices(table,observed_windows,True)))
        for row in subset.to_pylist():
            key = identify(row['normalized_smiles'])
            if key in keys:
                project = ''.join(c for c in str(row['ingest_lib'] or '').casefold() if c.isalnum())
                family_name = family(row['instrument_type'])
                exposure[key,row['adduct']].add((project, family_name))
    counts['seen_training_raw_identity_groups'] = sum(key in found for key,_ in paired)
    admitted = {}
    for (key,device), scans in paired.items():
        if key not in found or family(device) is None:
            rejections['identity_or_public_family_unresolved'] += 1
            continue
        training = set().union(*(exposure[key,ion] for ion in SHIFTS))
        flags = set()
        possible_original_library = False
        for project,instrument in training:
            if not project or instrument is None:
                flags.add('unknown_training_source_or_instrument')
            if 'massspecgym' in project or 'msnlib' in project:
                flags.add('known_same_aggregated_source')
            if instrument == family(device):
                flags.add('same_instrument_family')
            if any(origin in project for origin in ('mona','massbank','gnps','pluskalms2')):
                possible_original_library = True
        rejections.update(flags)
        if not flags:
            counts['instrument_and_direct_label_separated_groups'] += 1
            if possible_original_library:
                rejections['possible_original_massspecgym_source'] += 1
            else:
                admitted[key,device] = scans
    counts['metadata_separated_groups'] = len(admitted)
    counts['metadata_separated_identities'] = len({key for key,_ in admitted})
    print(json.dumps(dict(counts=dict(counts),overlapping_rejection_reasons=dict(rejections))),flush=True)

    peaks = source.select(list(SCAN_COLUMNS)).to_pylist()
    targets = defaultdict(dict)
    for scans in admitted.values():
        for ion, rows in scans.items():
            for _, index, precursor in rows:
                if index in targets[ion]:
                    continue
                row = peaks[index]
                pair = normalize(row[SCAN_COLUMNS[0]],row[SCAN_COLUMNS[1]])
                if pair is not None and len(pair[0]) >= 6:
                    targets[ion][index] = (precursor,pair,near_peaks(*pair,precursor))
    ordered = {ion:sorted((row[0],index) for index,row in members.items()) for ion,members in targets.items()}
    masses = {ion:[mz for mz,_ in values] for ion,values in ordered.items()}
    flagged = set()
    if ordered:
        for block in range(train.num_row_groups):
            table = train.read_row_group(block,columns=['adduct','precursor_mz'])
            relevant = indices(table,{ion:np.asarray(window) for ion,window in masses.items()},False)
            if not len(relevant):
                continue
            rows = train.read_row_group(block,columns=list(SCAN_COLUMNS)).take(pa.array(relevant)).to_pylist()
            for meta, peak in zip(table.take(pa.array(relevant)).to_pylist(),rows,strict=True):
                precursor, ion = meta['precursor_mz'], meta['adduct']
                width = max(.015,precursor*25e-6)
                left,right = bisect_left(masses[ion],precursor-width),bisect_right(masses[ion],precursor+width)
                needed = [index for _,index in ordered[ion][left:right] if index not in flagged]
                if not needed:
                    continue
                scan = normalize(peak[SCAN_COLUMNS[0]],peak[SCAN_COLUMNS[1]])
                if scan is None:
                    continue
                for index in needed:
                    reference, raw, core = targets[ion][index]
                    counts['spectra_compared'] += 1
                    exact = len(raw[0]) == len(scan[0]) and np.allclose(raw[0],scan[0],atol=.0012,rtol=0) and np.allclose(raw[1],scan[1],atol=.00015,rtol=0)
                    if exact or near_duplicate(core,near_peaks(*scan,reference)):
                        flagged.add(index)
                        counts['full_peak_matches' if exact else 'near_cosine_matches'] += 1
    clean = {}
    for (key,device), scans in admitted.items():
        kept = {ion:min(rows) for ion,members in scans.items()
                if (rows:=[item for item in members if item[1] in targets[ion] and item[1] not in flagged])}
        if kept.keys() == SHIFTS.keys():
            clean[key,device] = kept
    counts['copy_and_metadata_separated_groups'] = len(clean)
    counts['copy_and_metadata_separated_identities'] = len({key for key,_ in clean})
    rows = []
    for (key,device), scans in sorted(clean.items()):
        (_,h_id),h_idx,h_mz = scans[PROTON]
        (_,na_id),na_idx,na_mz = scans[SODIUM]
        donor = [value[SODIUM] for (other,label),value in clean.items()
                 if label == device and other != key and scaffolds[key] and scaffolds[other]
                 and scaffolds[key].isdisjoint(scaffolds[other]) and abs(value[SODIUM][2]-na_mz) <= 10
                 and peaks[value[SODIUM][1]] != peaks[na_idx]]
        arms = [('proton',PROTON,h_idx,h_mz),('sodium',SODIUM,na_idx,na_mz)]
        if donor:
            _,other_index,_ = min(donor,key=lambda item:(abs(item[2]-na_mz),item[0]))
            arms.append(('wrong_sodium',SODIUM,other_index,na_mz))
            counts['matched_wrong_sodium_groups'] += 1
        alias = 'm_'+sha256(('msg-reacquisition-h-na/'+h_id+'/'+na_id).encode()).hexdigest()[:24]
        for arm,ion,index,mz in arms:
            rows.append(dict(molecule_id=alias,scope='seen_identity_new_scan',arm=arm,adduct=ion,precursor_mz=mz,
                             device=device,**peaks[index]))
    if rows:
        pq.write_table(pa.Table.from_pylist(rows),out/SPECTRA,compression='zstd')
    result = dict(status='sealed', source_seal_sha256=config['pin'], source_ref=config['ref'], train_sha256=TRAIN_PIN,
                  counts=dict(counts), overlapping_metadata_rejections=dict(rejections), anonymous_scan_rows=len(rows),
                  anonymous_spectra_sha256=digest(out/SPECTRA) if rows else None, labels_exported=False,
                  train_scaffold='Seen official identities. Distinct wrong-sodium donors have disjoint reported generic scaffolds.',
                  scope='Separate instrument-family and source fields in same-identity/same-ion training. Exclude direct MSG/MSnLib labels and known potentially shared MoNA, MassBank, GNPS and Pluskal source labels. Full/near peak checks use all same-ion training within the precursor envelope. Unknown metadata blocks a matched reference; no claim about actual lab provenance or checkpoint-specific exposure.',
                  competition_submission=False, competition_test_read=False, seconds=monotonic()-started)
    (out/OUTPUT).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,allow_nan=False),flush=True)


def build(out, version=1):
    root = previous.ROOT
    source = json.loads((root/'data/references/075-qingyu-harmonized-msg-public-rebuild-2026-11-30.json').read_text())
    if source['status'] != 'VERIFIED':
        raise ValueError('Expected verified upstream acquisition asset')
    common = run_path(str(root/'rounds/075-frontier/virtual_np/build.py'))
    identity = run_path(str(root/'rounds/075-frontier/virtual_np/c39_request_cache.py'))['identity_function']
    curate = root/'rounds/075-frontier/e180_holdout/curate.py'
    helpers = run_path(str(root/'rounds/075-frontier/source_rank_fusion/real_trace_build.py'))['functions']
    pins = dict(ref=source['ref'],pin=source['verified_seal_sha256'])
    constants = ('COMPETITION','TRAIN_PIN','ASSET','SEAL','OUTPUT','SPECTRA','PROTON','SODIUM','SHIFTS','SCAN_COLUMNS')
    code = '\n\n'.join([
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest, sha256\nimport json, subprocess, sys\nimport numpy as np\nfrom pathlib import Path\ninputs=Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], *(f'{name}={getattr(previous,name)!r}' for name in constants),
        helpers(curate,('normalize','near_peaks','near_duplicate')),
        *(getsource(function) for function in (identity, previous.digest, previous.checked, previous.generic_cores, family, freeze)),
        f"freeze(Path('/kaggle/input'),Path('/kaggle/working'),{pins!r})\n",
    ]).encode()
    compile(code,'run.py','exec')
    meta = dict(id=f'{previous.OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[previous.COMPETITION], dataset_sources=[common['WHEEL']+'/1'], kernel_sources=[pins['ref']])
    out.mkdir(parents=True,exist_ok=False)
    raw = (json.dumps(meta,indent=2)+'\n').encode()
    (out/'run.py').write_bytes(code)
    (out/'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f"{meta['id']}/{version}",runtime_sha256=sha256(code).hexdigest(),metadata_sha256=sha256(raw).hexdigest(),
                observer_output=previous.OUTPUT, competition_submission=False, source=pins)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--version',type=int,default=1)
    print(json.dumps(build(**vars(cli.parse_args())),allow_nan=False))
