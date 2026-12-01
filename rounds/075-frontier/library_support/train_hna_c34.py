"""Build disjoint-by-identity panels to compare fixed-pool C34 H/Na recipes."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import msg_dual_adduct_freeze as source
import msg_dual_adduct_grade as score
import msg_dual_adduct_rank as prediction
import riken_fp_uniq as custody


HERE = Path(__file__).resolve().parent
OWNER = source.OWNER
TRAIN_PIN, COMPETITION = source.TRAIN_PIN, source.COMPETITION
PROTON, SODIUM, SHIFTS = source.PROTON, source.SODIUM, source.SHIFTS
SCANS = ['ms2_mzs', 'ms2_normalized_intensities']
FREEZE_SLUG = 'enveda-075-train-hna-c34-freeze'
GRADE_SLUG = 'enveda-075-train-hna-c34-grade'
FREEZE_SEAL, GRADE_SEAL = 'train_hna_c34_freeze.json', 'train_hna_c34_grade.json'
SPECTRA, BINDINGS = source.SPECTRA, 'train_hna_c34_scan_pins.json'
RANK_SEAL, ORDERS = prediction.OUTPUT, prediction.ORDERS
PANEL_SIZE = 96
SCOPE = {('riken', 'qtof'): 'riken_qtof', ('enveda-180', 'timstof'): 'enveda180_timstof'}


def stable(value):
    return sha256(('official-train-c34-hna-v1|' + repr(value)).encode()).hexdigest()


def official_train():
    path, = {p.resolve() for p in inputs.rglob('train.parquet') if COMPETITION.casefold() in map(str.casefold, p.parts)}
    return checked(path, TRAIN_PIN)


def collect_groups(path):
    from collections import defaultdict
    from math import isfinite

    import pyarrow.parquet as pq

    groups = defaultdict(lambda: defaultdict(list))
    metadata = ['inchikey14', 'adduct', 'ionization_mode', 'ingest_lib',
                'instrument_type', 'precursor_mz', 'collision_energy_ev', 'collision_energy_orig_units']
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32768, columns=metadata):
        for position, row in enumerate(batch.to_pylist(), offset):
            instrument = str(row['instrument_type']).casefold().strip()
            scope = SCOPE.get((str(row['ingest_lib']).casefold().strip(), instrument))
            key, ev = row['inchikey14'], row['collision_energy_ev']
            if (scope is None or not key or len(key) != 14 or not ev or len(ev) != 1
                    or ev[0] is None or not isfinite(ev[0]) or ev[0] <= 0
                    or str(row['collision_energy_orig_units']).casefold().strip() != 'ev'):
                continue
            channel = row['adduct'] if str(row['ionization_mode']).casefold().strip() == 'positive' else 'other'
            group = groups[scope, key, float(ev[0])]
            mass = row['precursor_mz']
            if channel not in SHIFTS:
                group['other']
            elif mass is not None and isfinite(mass) and mass > SHIFTS[channel]:
                group[channel].append((position, float(mass)))
        offset += batch.num_rows
    return groups


def selected_scans(path, requested):
    from bisect import bisect_left

    import pyarrow as pa
    import pyarrow.parquet as pq

    file = pq.ParquetFile(path)
    positions = sorted(requested)
    scans, offset, start = {}, 0, 0
    for group in range(file.metadata.num_row_groups):
        end_offset = offset + file.metadata.row_group(group).num_rows
        stop = bisect_left(positions, end_offset, lo=start)
        if stop > start:
            take = positions[start:stop]
            table = file.read_row_group(group, columns=['adduct', 'normalized_smiles', *SCANS])
            rows = table.take(pa.array([position-offset for position in take], type=pa.int64())).to_pylist()
            scans.update(zip(take, rows, strict=True))
        start, offset = stop, end_offset
    if scans.keys() != requested:
        raise ValueError('Official training row positions did not all resolve')
    return scans


def freeze(out):
    from collections import Counter, defaultdict
    from itertools import product

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog('rdApp.*')
    path = official_train()
    groups = collect_groups(path)
    candidate_groups, requested, examined, sampled = [], set(), Counter(), set()
    for (scope, key, energy), group in sorted(groups.items(), key=lambda pair: stable(pair[0])):
        if set(group) != set(SHIFTS) or examined[scope] >= PANEL_SIZE * 8 or (scope, key) in sampled:
            continue
        matching = []
        h = sorted(group[PROTON], key=lambda row: stable(row[0]))[:12]
        na = sorted(group[SODIUM], key=lambda row: stable(row[0]))[:12]
        for left, right in product(h, na):
            a, b = left[1] - SHIFTS[PROTON], right[1] - SHIFTS[SODIUM]
            if abs(a - b) <= a * 1e-5:
                matching.append((left, right))
        if matching:
            examined[scope] += 1
            sampled.add((scope, key))
            candidate_groups.append((scope, energy, matching))
            requested.update(row[0] for pair in matching for row in pair)
    del groups
    scans_by_id = selected_scans(path, requested)

    identify = identity_function()
    panels, used = defaultdict(list), set()
    excluded = defaultdict(Counter)
    for scope, energy, matching in candidate_groups:
        if len(panels[scope]) >= PANEL_SIZE:
            continue
        for pair in matching:
            (h_id, h_mass), (na_id, na_mass) = pair
            proton, sodium = scans_by_id[h_id], scans_by_id[na_id]
            key = identify(proton['normalized_smiles'])
            if key is None or key in used or identify(sodium['normalized_smiles']) != key:
                excluded[scope]['normalized_structure_or_duplicate'] += 1
                continue
            mol = Chem.MolFromSmiles(proton['normalized_smiles'])
            neutral = rdMolDescriptors.CalcExactMolWt(mol)
            expected = (h_mass - SHIFTS[PROTON], na_mass - SHIFTS[SODIUM])
            if max(abs(mass - neutral) for mass in expected) > neutral * 1e-5:
                excluded[scope]['neutral_structure_mass'] += 1
                continue
            def view(record, precursor):
                mz, intensity = (record[column] for column in SCANS)
                if not mz or len(mz) != len(intensity) or sum(m < precursor - .5 and i > 0 for m, i in zip(mz, intensity)) < 6:
                    return None
                return dict(adduct=record['adduct'], precursor_mz=precursor, device=scope,
                            ms2_mzs=mz, ms2_normalized_intensities=intensity, ce_ev=energy)
            h_view, na_view = view(proton, h_mass), view(sodium, na_mass)
            if not h_view or not na_view:
                excluded[scope]['fewer_than_six_product_peaks'] += 1
                continue
            pins = stable(h_id), stable(na_id)
            panels[scope].append((stable(pins)[:24], key, generic_cores(mol), pins, h_view, na_view))
            used.add(key)
            break
    columns = ['molecule_id', 'scope', 'arm', 'adduct', 'precursor_mz', 'device', *SCANS, 'ce_ev']
    rows, bindings, wrong_counts = [], {}, Counter()
    for scope, panel in sorted(panels.items()):
        for alias, key, cores, pins, h, na in panel:
            def add(arm, scan):
                rows.append(dict(molecule_id=alias, scope=scope, arm=arm, **scan))
            add('proton', h)
            add('sodium', na)
            options = []
            for donor_alias, donor_key, donor_cores, _, _, donor in panel:
                gap = abs(na['precursor_mz'] - donor['precursor_mz'])
                if (donor_key != key and cores and donor_cores and not (cores & donor_cores)
                        and donor['ce_ev'] == na['ce_ev'] and gap <= 10 and donor['ms2_mzs'] != na['ms2_mzs']):
                    options.append((abs(len(donor['ms2_mzs']) - len(na['ms2_mzs'])), gap, donor_alias, donor))
            donor_alias = None
            if options:
                _, _, donor_alias, donor = min(options)
                add('wrong_sodium', dict(donor, precursor_mz=na['precursor_mz']))
                wrong_counts[scope] += 1
            bindings[alias] = dict(authentic=pins, wrong_sodium_alias=donor_alias)
    if rows:
        pq.write_table(pa.Table.from_pylist(rows).select(columns), out/SPECTRA, compression='zstd')
    report = dict(status='sealed', train_sha256=TRAIN_PIN, source_counts={s:len(panels[s]) for s in SCOPE.values()},
                  group_exclusions={s:dict(counts) for s,counts in excluded.items()}, candidate_groups=dict(examined),
                  wrong_counts=dict(wrong_counts), anonymous_scan_rows=len(rows),
                  anonymous_spectra_sha256=digest(out/SPECTRA) if rows else None,
                  scan_bindings_sha256=write_json(out/BINDINGS, bindings), labels_exported=False,
                  competition_test_read=False, competition_submission=False,
                  scope='Official-training identities. Equal source, instrument and reported singleton energy with 10 ppm agreement. No injection or checkpoint-exposure claim.')
    write_json(out/FREEZE_SEAL, report)
    print(json.dumps(report), flush=True)


def grade(out, pins):
    from collections import defaultdict

    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    f_path = checked(mounted(FREEZE_SEAL, pins['freeze']['ref'].split('/')[1]), pins['freeze']['pin'])
    r_path = checked(mounted(RANK_SEAL, pins['rank']['ref'].split('/')[1]), pins['rank']['pin'])
    f, r = (json.loads(path.read_bytes()) for path in (f_path, r_path))
    if f['labels_exported'] or r['labels_mounted'] or r['freeze'] != pins['freeze'] or f['train_sha256'] != TRAIN_PIN:
        raise ValueError('Inconsistent rank and anonymous input bindings')
    orders = json.loads(checked(r_path.with_name(ORDERS), r['order_sha256']).read_bytes())
    bindings = json.loads(checked(f_path.with_name(BINDINGS), f['scan_bindings_sha256']).read_bytes())
    if orders.keys() != bindings.keys():
        raise ValueError('Ranked and predeclared identities differ')
    wanted = {token for pair in bindings.values() for token in pair['authentic']}
    identify = identity_function()
    truth = {}
    offset = 0
    for batch in pq.ParquetFile(official_train()).iter_batches(batch_size=65536, columns=['normalized_smiles']):
        for position, smiles in enumerate(batch.column(0).to_pylist(), offset):
            token = stable(position)
            if token in wanted:
                truth[token] = identify(smiles)
        offset += batch.num_rows
    if truth.keys() != wanted:
        raise ValueError('Authentic spectra did not all independently resolve')
    rows, seen = defaultdict(list), set()
    core = ('stock', 'stock_rev', 'h_only', 'na_only', 'separated')
    wrong = (*core, 'stock_wrong', 'separated_wrong')
    for alias, decision in orders.items():
        h, na = bindings[alias]['authentic']
        identity = truth[h]
        if identity is None or identity != truth[na] or identity in seen:
            raise ValueError('Expected one paired official normalized identity per case')
        seen.add(identity)
        target = sha256(repr(identity).encode()).hexdigest()
        paired = bindings[alias]['wrong_sodium_alias'] is not None
        if decision['wrong_sodium_pair'] != paired:
            raise ValueError('Matched control membership changed')
        result = dict(in_pool=target in decision['pool'], paired=paired)
        for arm in wrong if paired else core:
            result[arm] = next((i for i, key in enumerate(decision[arm], 1) if key == target), 0)
        rows[decision['scope']].append(result)
    if {scope: len(rows[scope]) for scope in SCOPE.values()} != f['source_counts']:
        raise ValueError('Grading did not reproduce the declared panel counts')
    report = dict(status='scored', group_metrics={scope: dict(all=summarize(group, core),
                  matched_wrong=summarize([row for row in group if row['paired']], wrong)) for scope, group in rows.items()},
                  hashes=pins, competition_submission=False, competition_test_read=False, individual_rows_exported=False)
    write_json(out/GRADE_SEAL, report)
    print(json.dumps(report), flush=True)


def package(out, role, version=1):
    common = run_path(str(HERE.parent/'virtual_np/build.py'))
    identity = run_path(str(HERE.parent/'virtual_np/c39_request_cache.py'))['identity_function']
    names = ('TRAIN_PIN', 'COMPETITION', 'PROTON', 'SODIUM', 'SHIFTS', 'SCANS', 'FREEZE_SEAL', 'GRADE_SEAL',
             'SPECTRA', 'BINDINGS', 'RANK_SEAL', 'ORDERS', 'PANEL_SIZE', 'SCOPE')
    refs = []
    if role == 'freeze':
        slug, output = FREEZE_SLUG, FREEZE_SEAL
        functions = (collect_groups, selected_scans, source.generic_cores, freeze)
        entry = 'freeze(Path("/kaggle/working"))'
    else:
        slug, output = GRADE_SLUG, GRADE_SEAL
        directory = source.ROOT/'data/references'
        f = json.loads((directory/prediction.TRAIN_HNA_FREEZE).read_bytes())
        r = json.loads((directory/'075-train-hna-c34-rank-2026-12-01.json').read_bytes())
        if (f['status'], r['status']) != ('VERIFIED_SEAL', 'VERIFIED_SEAL'):
            raise ValueError('Require verified freeze and rank receipts')
        f_config = dict(ref=f['ref'], pin=f['aggregate_sha256'], source='official_train_hna', seal=f['observer_output'])
        pins = dict(freeze=f_config, rank=dict(ref=r['ref'], pin=r['aggregate_sha256']))
        refs = [f['ref'], r['ref']]
        functions = (score.summarize, grade)
        entry = f'grade(Path("/kaggle/working"), {pins!r})'
    runtime = '\n\n'.join((
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\nimport json, subprocess, sys\n'
        'from pathlib import Path\ninputs=Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{name}={globals()[name]!r}' for name in names),
        *(getsource(f) for f in (custody.digest, custody.checked, custody.mounted, custody.write_json, identity,
                                 stable, official_train, *functions)),
        entry, '',
    )).encode()
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[COMPETITION], dataset_sources=[common['WHEEL']+'/1'], kernel_sources=refs)
    out.mkdir(parents=True, exist_ok=False)
    data = (json.dumps(meta, indent=2)+'\n').encode()
    (out/'run.py').write_bytes(runtime)
    (out/'kernel-metadata.json').write_bytes(data)
    return dict(ref=f'{OWNER}/{slug}/{version}', observer_output=output, runtime_sha256=sha256(runtime).hexdigest(),
                metadata_sha256=sha256(data).hexdigest(), status='PACKAGED', device='CPU', private=True,
                internet=False, competition_submission=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--role', choices=('freeze', 'grade'), required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--version', type=int, default=1)
    print(json.dumps(package(**vars(cli.parse_args()))))
