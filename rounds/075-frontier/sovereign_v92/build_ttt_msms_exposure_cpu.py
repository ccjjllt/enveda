"""Audit Enveda identity and scaffold overlap with the released TTT adaptation splits."""

import argparse
import hashlib
import json
from pathlib import Path

from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, RUNNER as PAIR, pick_functions
from build_missing_catalogue_cpu import RUNNER as CATALOGUE
from build_ttt_msms_assets_cpu import SLUG as ASSET_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave49-ttt-msms-training-exposure'
SPLIT_FOLDER = 'paper_replication/msms/data_preparation/nplib1-full_split'

RUNNER = r'''
from collections import Counter
from hashlib import file_digest
from zipfile import ZipFile

PROTON = 1.007276466621


def pin(path, expected):
    with path.open('rb') as file:
        if file_digest(file, 'sha256').hexdigest() != expected:
            raise ValueError(f'The fixed author artefact changed: {path.name}')
    return path


def measure_rows(archive, source_commit):
    sets, coverage = {}, {}
    with ZipFile(archive) as bundle:
        for split, expected in SPLIT_PINS.items():
            name = f'MultimodalAnalytical-{source_commit}/{SPLIT_FOLDER}/{split}.txt'
            raw = bundle.read(name)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f'The released NPLIB1 {split} roster changed')
            identities, scaffolds = set(), set()
            unresolved = 0
            entries = [line for line in raw.decode().splitlines() if line.strip()]
            for literal in entries:
                try:
                    identity, scaffold = official_digest_and_scaf(literal)
                except (AssertionError, ValueError, RuntimeError):
                    unresolved += 1
                    continue
                identities.add(identity)
                if not scaffold.startswith('ACYCLIC:'):
                    scaffolds.add(scaffold)
            sets[split] = identities, scaffolds
            coverage[split] = dict(entries=len(entries), identities=len(identities), scaffolds=len(scaffolds), unresolved=unresolved)
    return sets, coverage


def classify(target, smiles, scaffold, sets):
    molecule = Chem.MolFromSmiles(smiles)
    size = molecule.GetNumHeavyAtoms()
    atom_numbers = {atom.GetAtomicNum() for atom in molecule.GetAtoms()}
    by_split = {split: dict(identity=target in ids, scaffold=scaffold in scaffolds)
                for split, (ids, scaffolds) in sets.items()}
    measured_unseen = not scaffold.startswith('ACYCLIC:') and not any(
        flag for split in ('train', 'val') for flag in by_split[split].values())
    # The simulated corpus paper specifies 6–34 heavy atoms and these element classes.
    simulated_size_or_elements_excluded = (not 6 <= size <= 34 or not atom_numbers <= ALLOWED_ELEMENTS)
    return dict(by_split=by_split, measured_unseen=measured_unseen, heavy_atoms=size,
                simulated_size_or_elements_excluded=simulated_size_or_elements_excluded)


def summarize(rows):
    counts = Counter()
    for row in rows:
        for split, flags in row['by_split'].items():
            for kind, flag in flags.items():
                counts[f'{split}_{kind}'] += flag
        counts['measured_identity_and_scaffold_unseen'] += row['measured_unseen']
        counts['outside_simulated_published_size_or_elements'] += row['simulated_size_or_elements_excluded']
        counts['measured_unseen_and_outside_simulated_size_or_elements'] += (
            row['measured_unseen'] and row['simulated_size_or_elements_excluded'])
    return dict(n=len(rows), **counts)


asset = pin(find_file(ASSET_SLUG, 'ttt_msms_assets_report.json'), ASSET_PIN)
manifest = json.loads(asset.read_bytes())
source = pin(asset.with_name('ttt_msms_source.zip'), manifest['files']['ttt_msms_source.zip']['sha256'])
sets, measured_coverage = measure_rows(source, manifest['source_commit'])
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
details = []
for panel, mount in PANEL_MOUNTS.items():
    truth, _ = labels(mount, compact)
    details.extend(dict(panel=panel, mid=mid, **classify(*values, sets)) for mid, values in truth.items())
if len(details) != 217 or sum(row['mid'] in FOCUS for row in details) != 25:
    raise ValueError('The fixed Enveda comparison roster differs')
result = dict(status='AUDITED', competition_submission=False, elapsed_s=round(time.monotonic()-START, 3),
              source_commit=manifest['source_commit'], asset_pin=ASSET_PIN, cohort_pin=COHORT_PIN,
              measured_roster=measured_coverage, simulated_scope='Paper size/element exclusion of the exact identity only. '
              'Simulated corpus membership and scaffold overlap are unresolved.', results=dict(
                  enveda=summarize(details), focus=summarize([r for r in details if r['mid'] in FOCUS]),
                  catalogue_absent=summarize([r for r in details if r['mid'] in ABSENT])), details=details)
(OUT / 'ttt_msms_exposure_report.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
print('[ttt-msms-exposure]', json.dumps(result['results']), flush=True)
'''


def build(out, asset_report, catalogue_report, author_source):
    asset = asset_report.read_bytes()
    catalogue = catalogue_report.read_bytes()
    cohort = json.loads(catalogue)['rows']
    split_pins = {split: hashlib.sha256((author_source / SPLIT_FOLDER / f'{split}.txt').read_bytes()).hexdigest()
                  for split in ('train', 'val', 'test')}
    helpers = '\n\n'.join((pick_functions(PAIR, ('find_file',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature')),
                           pick_functions(CATALOGUE, ('labels',))))
    settings = dict(HELPERS=helpers, ASSET_SLUG=ASSET_SLUG, ASSET_PIN=hashlib.sha256(asset).hexdigest(),
                    COHORT_PIN=hashlib.sha256(catalogue).hexdigest(), SPLIT_FOLDER=SPLIT_FOLDER, SPLIT_PINS=split_pins,
                    ALLOWED_ELEMENTS={1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53, 85, 117},
                    PANEL_MOUNTS={panel: ref.split('/')[1] for panel, ref in PANEL_SOURCES.items()},
                    FOCUS=[row['mid'] for row in cohort], ABSENT=[row['mid'] for row in cohort if not row['target_matches']])
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    entry = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + RUNNER
    compile(entry, SLUG, 'exec')
    compile(helpers, 'exposure_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[f'zhuating/{ASSET_SLUG}/1', *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--asset-report', type=Path, required=True)
    parser.add_argument('--catalogue-report', type=Path, required=True)
    parser.add_argument('--author-source', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.asset_report, args.catalogue_report, args.author_source)
