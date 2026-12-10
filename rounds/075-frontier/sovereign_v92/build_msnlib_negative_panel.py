"""Package an external native MS2 negative-ion panel without candidate-based sampling."""

import argparse
import json
from pathlib import Path
from runpy import run_path

from build_e217_paired_scan_cpu import HERE, RUNNER as PAIR_RUNNER, pick_functions
from build_negative_ion_odds_cpu import PANEL as MASSBANK
from run_phase6a_5panel_cpu import CPU_IMAGE


OWNER = 'qingyu1232'
SLUG = 'enveda-075-wave27-msnlib-negative-panel'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
QUERY_FILE = 'msnlib_negative_queries.parquet'
LABEL_FILE = 'msnlib_negative_labels.parquet'
SEAL = 'msnlib_negative_panel_seal.json'
FILES = {'targetmol': '20250828_targetmol_hts_np_neg_ms2.mgf',
         'enammol': '20241003_enammol_neg_ms2.mgf'}


RUNNER = r'''
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, md5, sha256
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import pyarrow.parquet as pq

INPUT, OUT = Path('/kaggle/input'), Path('/kaggle/working')
ELEMENTS = re.compile(r'([A-Z][a-z]?)([0-9]*)')
CAP_PER_COLLECTION = 64
PROTON_MASS = 1.007276466621


def spectra(path, library, counts):
    with path.open(encoding='utf-8-sig') as stream:
        fields = None
        for raw in stream:
            line = raw.strip()
            if line == 'BEGIN IONS':
                if fields is not None:
                    raise ValueError('Nested spectrum in ' + path.name)
                fields, peaks = {}, []
            elif line == 'END IONS':
                status, record = native_record(fields, len(peaks), path.name, library, 'negative')
                counts[status] += 1
                fields = None
                if record is None or record['adduct'] != '[M-H]-':
                    continue
                error_ppm = abs(record['precursor_mz'] + PROTON_MASS - record['exact_mass']) / record['exact_mass'] * 1e6
                if error_ppm > 10 or len({mz for mz, _ in peaks}) < 4:
                    counts['mass_or_peaks_inconsistent'] += 1
                    continue
                yield record, sorted(peaks)
            elif line and fields is not None:
                if '=' in line:
                    key, value = line.split('=', 1)
                    fields[key.upper().strip()] = value.strip()
                elif float_pair(line):
                    peaks.append(tuple(map(float, line.split()[:2])))
        if fields is not None:
            raise ValueError('Unclosed spectrum in ' + path.name)


def scan_rows(records, targets):
    with ProcessPoolExecutor(max_workers=4, initializer=init_chemistry, initargs=(targets,)) as pool:
        return scan(pool, sorted(records), True)[:4]


def query_row(mid, record, peaks):
    intensity = max(value for _, value in peaks)
    energy = record['collision_energy'] or ''
    ev = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*eV\s*', energy, flags=re.I)
    nce = re.fullmatch(r'\s*(?:NCE\s*)?(\d+(?:\.\d+)?)\s*%\s*', energy, flags=re.I)
    return dict(molecule_id=mid, spectrum_id=f"{record['library']}:{record['raw_file'] or record['usi']}:{record['scan']}",
                precursor_mz=record['precursor_mz'], adduct='[M-H]-', ionization_mode='negative',
                instrument_type=record.get('instrument') or 'unknown', base_peak_intensity=1., collision_energy_orig=energy,
                collision_energy_ev=[float(ev[1])] if ev else [],
                collision_energy_orig_units='eV' if ev else 'NCE' if nce else 'unknown',
                ms2_mzs=[mz for mz, _ in peaks], ms2_normalized_intensities=[value / intensity for _, value in peaks])


def run():
    started = monotonic()
    install_rdkit()
    init_chemistry()
    source, acquired, by_structure = {}, {}, defaultdict(list)
    with TemporaryDirectory(prefix='msnlib-negative-') as directory:
        for library, name in FILES.items():
            path = Path(directory, name)
            source[library] = download(path, PINS[name])
            counts = Counter()
            for record, peaks in spectra(path, library, counts):
                by_structure[record['inchikey'][:14], record['smiles']].append((record, peaks))
            acquired[library] = dict(counts)
            print('[msnlib-negative-panel] downloaded', library, dict(counts), flush=True)
    seal_panel(started, source, acquired, by_structure)


def seal_panel(started, source, acquired, by_structure):
    structures = dict(item for key in by_structure if (item := describe_external(key)) is not None)
    train, = (path for path in INPUT.rglob('train.parquet') if path.parent.name.lower() == COMPETITION.lower())
    assert digest(train) == TRAIN_SHA
    reference = unique_enveda(pq.ParquetFile(train))
    forbidden = pd.read_parquet(find_file(MASSBANK_MOUNT, 'labels.parquet'), columns=['truth_smiles'])
    reference.update(('', value) for value in forbidden.truth_smiles)
    keys_in_raw_train = {key[:14] for key, _ in reference}
    grouped, exclusions = defaultdict(list), Counter()
    survivors = {}
    for key, structure in structures.items():
        aliases = {structure['raw_key'], structure['raw_rdkit_key'], structure['candidate_id']}
        if aliases & keys_in_raw_train:
            exclusions['identity_overlap_raw_key'] += 1
        else:
            survivors[key] = (structure, aliases)
    pending = [row for row, _ in survivors.values()]
    targets = (set().union(*(aliases for _, aliases in survivors.values())), {r['composition'] for r in pending},
               {r['scaffold'] for r in pending} - {''}, {r['generic'] for r in pending} - {''})
    seen_keys, _, seen_core, invalid = scan_rows(reference, targets) if pending else (set(), set(), set(), 0)
    for key, (structure, bare) in survivors.items():
        identity, generic = structure['candidate_id'], structure['generic']
        if bare & seen_keys:
            exclusions['identity_overlap'] += 1
        elif not generic or generic in seen_core:
            exclusions['acyclic_or_scaffold_overlap'] += 1
        else:
            grouped[identity].extend((structure, record, peaks) for record, peaks in by_structure[key])

    print('[msnlib-negative-panel] eligible', len(grouped), dict(exclusions), 'unreadable_references', invalid, flush=True)
    used = set()
    labels, queries = [], []
    ordering = sorted(grouped, key=lambda identity: sha256(('msnlib-v8-negative-holdout/' + identity).encode()).digest())
    for library in FILES:
        kept = 0
        for identity in ordering:
            if kept == CAP_PER_COLLECTION:
                break
            if identity in used:
                continue
            by_energy = {}
            for structure, record, peaks in grouped[identity]:
                if record['library'] != library:
                    continue
                energy = record['collision_energy'] or ''
                preference = (-len(peaks), record['raw_file'] or record['usi'], record['scan'])
                if energy not in by_energy or preference < by_energy[energy][0]:
                    by_energy[energy] = (preference, structure, record, peaks)
            chosen = sorted(by_energy.values(), key=lambda hit: hit[0])[:3]
            if not chosen:
                continue
            used.add(identity)
            kept += 1
            mid = f'N{len(labels) + 1:03d}'
            _, structure, record, _ = chosen[0]
            labels.append(dict(molecule_id=mid, truth_smiles=record['smiles'], source=library,
                               generic_scaffold=structure['generic']))
            for _, _, record, peaks in chosen:
                queries.append(query_row(mid, record, peaks))

    outputs = {}
    if labels:
        frame = pd.DataFrame(queries)
        if not frame.spectrum_id.is_unique:
            raise ValueError('An acquisition appears more than once in the selected native spectra')
        frame.to_parquet(OUT / QUERY_FILE, index=False)
        pd.DataFrame(labels).to_parquet(OUT / LABEL_FILE, index=False)
        outputs = dict(query_sha256=digest(OUT / QUERY_FILE), labels_sha256=digest(OUT / LABEL_FILE))
    seal = dict(status='SEALED' if labels else 'NO_ELIGIBLE_STRUCTURES', competition_submission=False,
                source_record=RECORD, license=LICENSE,
                sources=source, accepted=acquired, n=len(labels), scans=len(queries),
                by_source=dict(Counter(row['source'] for row in labels)), eligible_identities=len(grouped),
                exclusions=dict(exclusions), unreadable_reference_literals=invalid,
                train_sha256=TRAIN_SHA, old_panel=MASSBANK,
                elapsed_s=round(monotonic() - started, 3), **outputs)
    (OUT / SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print('[msnlib-negative-panel] sealed', json.dumps(seal), flush=True)


if __name__ == '__main__':
    run()
'''


def panel_filter_tools():
    panel = (HERE.parent / 'panel' / 'external_massspecgym.py').read_text()
    return pick_functions(panel, ('install_rdkit', 'init_chemistry', 'normalized', 'heavy_composition',
                                  'scaffolds', 'describe_external', 'probe_reference', 'unique_enveda', 'scan'))


def build(out):
    source = HERE.parent / 'library_support' / 'msnlib_catalog_coverage.py'
    pins = run_path(str(source))
    settings = dict(RECORD=pins['RECORD'], ORIGIN=pins['ORIGIN'], FILES=FILES, LICENSE='CC-BY-4.0',
                    PINS={name: pins['MS2_PINS'][name] for name in FILES.values()},
                    MASSBANK=MASSBANK, MASSBANK_MOUNT=MASSBANK.split('/')[1], COMPETITION=COMPETITION,
                    TRAIN_SHA=TRAIN_SHA, QUERY_FILE=QUERY_FILE, LABEL_FILE=LABEL_FILE, SEAL=SEAL)
    source_functions = pick_functions(source.read_text(), ('digest', 'download', 'float_pair', 'native_record'))
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items())
    entry += '\n\n'.join(('', source_functions, panel_filter_tools(), pick_functions(PAIR_RUNNER, ('find_file',)), RUNNER))
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1'], competition_sources=[COMPETITION],
                    kernel_sources=[MASSBANK])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
