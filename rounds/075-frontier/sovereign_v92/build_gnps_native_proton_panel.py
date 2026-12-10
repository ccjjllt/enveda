"""Seal a structurally independent panel with directly measured protonated MS2."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_e217_paired_scan_cpu import pick_functions
from build_gnps_negative_panel import RUNNER as GNPS
from build_msnlib_negative_panel import COMPETITION, RUNNER as MSN, TRAIN_SHA, panel_filter_tools
from build_native_forward_top5_cpu import ROSTER, RUNNER as FORWARD
from run_phase6a_5panel_cpu import CPU_IMAGE

SLUG = 'enveda-075-wave53-gnps-native-proton-panel'
COLLECTIONS = ('GNPS-XENORHABDUS-PHOTORHABDUS-COMPOUNDS-LIBRARY', 'XANTHONES-DB', 'IQAMDB', 'PHENOLICSDB')
ROSTER_PIN = '564550d434bb9d8b1f0bd5d73e66775d9eb80182b2cc046eef22b121b03833c2'

RUNNER = r'''
import hashlib
import math
import numpy as np

CATALOG = 'https://library.gnps2.org/libraries'
ENERGY = re.compile(r'\s*(\d+(?:\.\d+)?)\s*eV\s*', re.I)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def acquisition(raw, slim, record, diagnostics):
    fields = {re.sub(r'[^A-Z0-9]', '', str(key).upper()): value for key, value in raw['metadata'].items()}
    candidates = (fields.get('COLLISIONENERGY'), fields.get('COLLISIONENERGYEV'), slim.get('collision_energy'),
                  record['collision_energy'])
    values = [str(value).strip() for value in candidates if value is not None]
    energy = next((value for value in values if value.lower() not in ('', 'unknown', 'na', 'n/a', 'nan')), '')
    if energy == str(fields.get('COLLISIONENERGYEV')).strip() and re.fullmatch(r'\d+(?:\.\d+)?', energy):
        energy += ' eV'
    if (record['library'] == 'PHENOLICSDB' and re.fullmatch(r'\d+(?:\.\d+)?', energy)
            and float(energy) in (20., 40., 60., 80.)):
        energy += ' eV'
    diagnostics['energy'][energy[:80] or 'missing'] += 1
    diagnostics['instrument'][record['instrument'][:80]] += 1
    return dict(record, collision_energy=energy)


def measured(record, peaks):
    match = ENERGY.fullmatch(record['collision_energy'])
    if not match:
        return None
    intensity = max(value for _, value in peaks)
    row = dict(spectrum_id=f"{record['library']}:{record['usi']}", precursor_mz=record['precursor_mz'],
               adduct='[M+H]+', ionization_mode='positive', instrument_type=record['instrument'],
               base_peak_intensity=intensity, collision_energy_orig=record['collision_energy'],
               collision_energy_orig_units='eV', collision_energy_ev=[float(match[1])],
               ms2_mzs=[mz for mz, _ in peaks], ms2_normalized_intensities=[value / intensity for _, value in peaks])
    return row if scan_condition(row) is not None else None


def collect(directory):
    measured_rows, sources = defaultdict(list), {}
    for library in COLLECTIONS:
        counts, rows, conflicts = Counter(), {}, set()
        diagnostics = dict(energy=Counter(), instrument=Counter())
        full_path, slim_path = directory / 'spectra.json', directory / 'slim.json'
        try:
            full = downloaded(library, 'json', full_path)
            slim = downloaded(library, 'spectra', slim_path)
            index = {r['spectrum_index']: r for r in objects(slim_path)}
            n = 0
            for i, raw in enumerate(objects(full_path)):
                n += 1
                if i not in index:
                    raise ValueError('GNPS full export and slim index differ')
                parsed = project(library, raw, index[i], counts, 'positive')
                if not parsed:
                    continue
                record, peaks = parsed
                record = acquisition(raw, index[i], record, diagnostics)
                row = measured(record, peaks)
                if not row:
                    counts['unsupported_instrument_energy_or_fragments'] += 1
                    continue
                accession = record['usi']
                example = (record['inchikey'][:14], record['smiles'], row)
                if accession in rows and rows[accession] != example:
                    conflicts.add(accession)
                rows[accession] = example
            if len(index) != n:
                raise ValueError('GNPS full export and slim index differ')
            for accession, (key, smiles, row) in rows.items():
                if accession not in conflicts:
                    measured_rows[key, smiles].append(row)
            counts['conflicting_accessions'] = len(conflicts)
            counts['usable_author_condition'] = len(rows) - len(conflicts)
            sources[library] = dict(status='READ', full=full, slim=slim, counts=dict(counts),
                                    metadata={name: dict(frequencies.most_common(25)) for name, frequencies in diagnostics.items()})
        except (URLError, TimeoutError, ValueError) as error:
            sources[library] = dict(status='INCOMPLETE', error=str(error), counts=dict(counts))
        print('[gnps-native-proton] source', library, json.dumps(sources[library]), flush=True)
    return measured_rows, sources


def development_reference():
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    panels = {panel: bind_e180_truth(mount, compact) for panel, mount in PANEL_MOUNTS.items() if panel.startswith('e180')}
    panels.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
    if sum(map(len, panels.values())) != 391:
        raise ValueError('Expected the complete Wave-51 development roster')
    return {item for panel in panels.values() for item in panel.values()}


def isolated(available):
    roster = find_file(ROSTER_MOUNT, 'msg_public_roster_smiles.json')
    train, = (path for path in INPUT.rglob('train.parquet') if path.parent.name.lower() == COMPETITION.lower())
    if digest(train) != TRAIN_SHA or digest(roster) != ROSTER_PIN:
        raise ValueError('Frozen structural reference changed')
    structures = dict(item for key in available if (item := describe_external(key)) is not None)
    aliases = {key: {value['raw_key'], value['raw_rdkit_key'], value['candidate_id']} for key, value in structures.items()}
    targets = (set().union(*aliases.values()), {row['composition'] for row in structures.values()},
               {row['scaffold'] for row in structures.values()} - {''},
               {row['generic'] for row in structures.values()} - {''})
    train_set = unique_enveda(pq.ParquetFile(train))
    msg_set = {('', literal) for literal in json.loads(roster.read_bytes())}
    with ProcessPoolExecutor(max_workers=4, initializer=init_chemistry, initargs=(targets,)) as pool:
        train_keys, _, train_generic, train_bad, _ = scan(pool, sorted(train_set), True)
        msg_keys, _, msg_generic, msg_bad, _ = scan(pool, sorted(msg_set), True)
    development = development_reference()
    dev_ids, dev_scaffolds = (set(column) for column in zip(*development))
    selected = defaultdict(list)
    exclusions = Counter(unresolved_form=len(available) - len(structures))
    for pair, info in structures.items():
        normalized_id, scaffold = official_digest_and_scaf(pair[1])
        if aliases[pair] & train_keys:
            exclusions['training_identity'] += 1
        elif aliases[pair] & msg_keys:
            exclusions['msg_identity'] += 1
        elif normalized_id in dev_ids:
            exclusions['development_identity'] += 1
        elif not info['generic'] or info['generic'] in train_generic | msg_generic | dev_scaffolds:
            exclusions['acyclic_or_reference_scaffold'] += 1
        else:
            for row in available[pair]:
                selected[normalized_id].append((pair[1], scaffold, row))
    return selected, exclusions, dict(train_unreadable=train_bad, msg_unreadable=msg_bad, development=len(development))


def split_outputs(groups):
    queries, labels = [], []
    for index, (identity, choices) in enumerate(sorted(groups.items()), 1):
        by_instrument = defaultdict(dict)
        for literal, scaffold, row in sorted(choices, key=lambda item: item[-1]['spectrum_id']):
            condition = scan_condition(row)
            source = row['spectrum_id'].split(':', 1)[0]
            by_instrument[source, row['instrument_type']].setdefault(condition[3], (literal, scaffold, row))
        source, instrument = max(by_instrument, key=lambda key: (len(by_instrument[key]), key))
        selected = sorted(by_instrument[source, instrument].items())
        samples = selected if len(selected) <= 2 else [selected[0], selected[-1]]
        mid = f'GNPSP{index:04d}'
        literal, scaffold, _ = samples[0][1]
        labels.append(dict(molecule_id=mid, truth_smiles=literal, source=source, generic_scaffold=scaffold))
        queries.extend(dict(molecule_id=mid, **row) for _, (_, _, row) in samples)
    return queries, labels


started = monotonic()
install_rdkit()
init_chemistry()
_TAUT, MurckoScaffold = tautomer, murcko
with TemporaryDirectory(prefix='gnps-native-proton-') as folder:
    available, sources = collect(Path(folder))
groups, exclusions, references = isolated(available) if available else ({}, {}, {})
queries, labels = split_outputs(groups)
outputs = {}
if queries:
    frame = pd.DataFrame(queries)
    scans, donors = measured_scans(frame)
    if not frame.spectrum_id.is_unique or len(scans) != len(labels):
        raise ValueError('Panel contains duplicate acquisitions or unusable conditions')
    donor_count = sum(any(wrong_scan(mid, scan, donors) is not None for scan in members) for mid, members in scans.items())
    frame.to_parquet(OUT / 'gnps_native_proton_queries.parquet', index=False)
    pd.DataFrame(labels).to_parquet(OUT / 'gnps_native_proton_labels.parquet', index=False)
    outputs = dict(query_sha256=digest(OUT / 'gnps_native_proton_queries.parquet'),
                   label_sha256=digest(OUT / 'gnps_native_proton_labels.parquet'), matched_wrong_queries=donor_count)
complete = all(value['status'] == 'READ' for value in sources.values())
status = ('SEALED' if queries else 'NO_ELIGIBLE_STRUCTURES') if complete else 'INCOMPLETE_SOURCE_ACQUISITION'
seal = dict(status=status, competition_submission=False, catalog=CATALOG, sources=sources, references=references,
            train_sha256=TRAIN_SHA, msg_roster_sha256=ROSTER_PIN, raw_structure_forms=len(available), n=len(labels),
            scans=len(queries), scaffolds=len({row['generic_scaffold'] for row in labels}),
            by_source=dict(Counter(row['source'] for row in labels)), exclusions=dict(exclusions),
            elapsed_s=round(monotonic()-started, 3), **outputs)
(OUT / 'gnps_native_proton_panel_seal.json').write_text(json.dumps(seal, indent=2, allow_nan=False)+'\n')
print('[gnps-native-proton] sealed', json.dumps(seal), flush=True)
'''


def build(out):
    helpers, mounts, sources = panel_bundle()
    settings = dict(PANEL_MOUNTS=mounts, COMPETITION=COMPETITION, TRAIN_SHA=TRAIN_SHA,
                    ROSTER_MOUNT=ROSTER.split('/')[1], ROSTER_PIN=ROSTER_PIN, COLLECTIONS=COLLECTIONS)
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n\n'.join((header, MSN.split('def spectra(', 1)[0], panel_filter_tools(), helpers,
                         pick_functions(GNPS, ('number', 'downloaded', 'objects', 'project')),
                         pick_functions(FORWARD, ('scan_condition', 'measured_scans', 'wrong_scan')), RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    competition_sources=[COMPETITION], kernel_sources=[ROSTER, *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
