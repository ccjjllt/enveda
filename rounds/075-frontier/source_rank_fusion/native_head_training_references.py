"""Curate source-masked C34/C41 and APEX references for the measured head roster."""

import argparse
import ast
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory
from textwrap import dedent
from time import monotonic

from native_head_training_roster import COMPETITION, INVENTORY, INVENTORY_SEAL, OWNER, TRAIN_SHA


SLUG = 'enveda-075-native-head-training-references'
ROSTER = 'enveda-075-native-head-training-roster'
GNPS = 'taeyangg4/casmi26-extlib-gnps-full/1'
MASSBANK = 'samartalwar/casmi-2026-spectral-library-massbankharmonized/1'
TRAIN_SOURCES = {'masaryk', 'riken'}
OUTPUT_FILES = {'train.parquet', 'structure_candidates.parquet', 'gnps/ext_meta.parquet',
                'gnps/ext_mz.npy', 'gnps/ext_in.npy', 'massbank/spectra.parquet'}
PANEL_FILES = {'blind': {'test.parquet', 'sample_submission.csv'},
               'labels': {'native_head_training_labels.json'}}
HELD_SOURCE_MARKERS = ('enveda', 'gnps', 'pluskal', 'msv000102122', '20436851', '21346580', 'nist')


def content_lines(values):
    return sha256(''.join(value + '\n' for value in values).encode()).hexdigest()


def verify_panel(inputs, config):
    import pyarrow.parquet as pq

    files, seals = {}, {}
    for mode, (ref, pin) in config.items():
        manifest = checked(mounted(inputs, ref, f'native_head_training_{mode}_seal.json'), pin)
        seal = json.loads(manifest.read_bytes())
        if (seal['status'] != 'sealed' or seal['mode'] != mode or seal['labels_exported'] != (mode == 'labels')
                or seal['new_model_requests'] != 0 or seal['competition_submission'] is not False
                or seal['train_sha256'] != TRAIN_SHA or seal['inventory'] != INVENTORY
                or seal['inventory_seal_sha256'] != INVENTORY_SEAL
                or set(seal['outputs']) != PANEL_FILES[mode]):
            raise ValueError(f'Unexpected native head {mode} manifest')
        seals[mode] = seal
        for name, item in seal['outputs'].items():
            path = checked(manifest.with_name(name), item['sha256'])
            if path.stat().st_size != item['bytes']:
                raise ValueError(f'Unexpected native head {mode} output size')
            files[name] = path
    blind, private = seals['blind'], seals['labels']
    if any(blind[name] != private[name] for name in (
            'cases', 'scans', 'roster_sha256', 'scans_sha256', 'namespace_commitment', 'quotas', 'isolation')):
        raise ValueError('Blind and private rosters disagree')
    labels = json.loads(files['native_head_training_labels.json'].read_bytes())
    with files['sample_submission.csv'].open(newline='') as stream:
        reader = csv.DictReader(stream)
        placeholders = list(reader)
        if reader.fieldnames != ['molecule_id', 'smiles'] or any(r['smiles'] != 'CCO' for r in placeholders):
            raise ValueError('Unexpected blind placeholder schema')
    columns = ['molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode',
               'ms2_mzs', 'ms2_normalized_intensities']
    scans = pq.read_table(files['test.parquet'], columns=columns).to_pandas().rename(
        columns={'ms2_mzs': 'mzs', 'ms2_normalized_intensities': 'intensities'})
    listed = [r['molecule_id'] for r in labels]
    if (sorted(set(listed)) != listed or [r['molecule_id'] for r in placeholders] != listed
            or set(scans.molecule_id) != set(listed) or len(set(scans.spectrum_id)) != len(scans)
            or (len(listed), len(scans)) != (blind['cases'], blind['scans'])
            or content_lines(listed) != blind['roster_sha256']
            or content_lines(f'{r.molecule_id}/{r.spectrum_id}' for r in scans.itertuples(index=False))
            != blind['scans_sha256']
            or set(scans.adduct) != {'[M+H]+'}
            or not {str(value).casefold() for value in scans.ionization_mode} <= {'positive', 'pos', '+'}
            or not all(re.fullmatch(r'm_[0-9a-f]{24}', k) for k in listed)
            or not all(re.fullmatch(r's_[0-9a-f]{24}', k) for k in scans.spectrum_id)):
        raise ValueError('The sealed blind scans do not match the isolated label roster')
    return labels, scans, blind


def forbidden(value):
    name = re.sub('[^a-z0-9]', '', clean_text(value))
    return any(marker in name for marker in HELD_SOURCE_MARKERS)


def chemistry_description():
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    tautomerizer = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=120000)
    def describe(smiles):
        if not isinstance(smiles, str) or not smiles.strip():
            return None
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            heavy = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != 'H').items()))
            Chem.RemoveStereochemistry(mol)
            canonical = tautomerizer.Canonicalize(mol)
            key = Chem.MolToInchiKey(canonical)[:14]
            raw_key = Chem.MolToInchiKey(mol)[:14]
            if len(key) != 14 or len(raw_key) != 14:
                return None
            return (key, heavy), raw_key, generic_cores(mol) | generic_cores(canonical)
        except (ValueError, RuntimeError, TypeError):
            return None

    return describe


def held_groups(inputs, labels, describe):
    from rdkit import Chem
    import pyarrow.parquet as pq

    target, keys, generic = set(), set(), set()
    for row in labels:
        literal = describe(row['truth_smiles'])
        expected = (row['official_identity'][0], tuple(tuple(x) for x in row['official_identity'][1]))
        if literal is None or literal[0] != expected or not literal[2] or row['source'] not in (
                'enveda-180', 'gnps', 'pluskal_ms2'):
            raise ValueError('The held label does not match the stated official identity and measured scope')
        key, raw, cores = literal
        target.add(key)
        keys.update((key[0], raw))
        generic.update(cores)
    if len(target) != len(labels):
        raise ValueError('Duplicate canonical identity in the held roster')
    path = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inventory = json.loads(path.read_bytes())
    name = 'cr1_pilot_structures.parquet'
    if inventory['status'] != 'measured' or inventory['training_sha256'] != TRAIN_SHA:
        raise ValueError('Curated references require the exact official pilot inventory')
    group_columns = ['official_identity', 'smiles', 'split_group', 'raw_connectivities', 'generic_scaffolds']
    rows = pq.read_table(checked(path.with_name(name), inventory['files'][name]), columns=group_columns).to_pylist()
    if len(rows) != 23735:
        raise ValueError('Unexpected frozen pilot population')
    selected = set()
    groups = set()
    for row in rows:
        if row['official_identity'] not in keys:
            continue
        literal = describe(row['smiles'])
        if literal is not None and literal[0] in target:
            selected.add(literal[0])
            groups.add(row['split_group'])
    if selected != target or len(groups) != len(target):
        raise ValueError('Held identities do not resolve to distinct frozen inventory components')
    for row in rows:
        if row['split_group'] not in groups:
            continue
        literal = describe(row['smiles'])
        if literal is None or literal[0][0] != row['official_identity']:
            raise ValueError('Held inventory component contains an unresolvable chemical identity')
        canonical, raw, cores = literal
        keys.update((canonical[0], raw, *row['raw_connectivities']))
        generic.update(cores)
        for scaffold in row['generic_scaffolds']:
            core = Chem.MolFromSmiles(scaffold)
            if core is None:
                raise ValueError('Invalid generic scaffold in held component')
            generic.update({scaffold} | generic_cores(core))
    return keys, generic, len(groups)


class NativeCurator:
    def __init__(self, keys, generic, scans, describe):
        self.keys = keys
        self.generic = generic
        self.spectra = Spectra(scans)
        self.describe = describe

    def chem_reason(self, smiles):
        item = self.describe(smiles)
        if item is None:
            return 'unverifiable_structure'
        canonical, raw, cores = item
        if canonical[0] in self.keys or raw in self.keys:
            return 'held_identity_or_raw_alias'
        if cores & self.generic:
            return 'held_generic_scaffold'
        return None

    def external(self, sources, out):
        import numpy as np
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        a = pq.read_table(sources['a_meta'])
        b = pq.read_table(sources['b_spectra'])
        am = np.load(sources['a_mz'], mmap_mode='r')
        ai = np.load(sources['a_it'], mmap_mode='r')
        build = json.loads(sources['a_build'].read_bytes())
        if (len(a) != 198581 or len(b) != 139744 or am.shape != (len(a), 128) or am.shape != ai.shape
                or build['rows'] != len(a) or 'sqrt(intensity/max)' not in build['format']):
            raise ValueError('The versioned APEX peak arrays and rows do not agree')
        banks = {}
        for group, table in [('gnps', a), ('massbank', b)]:
            frame = table.to_pandas().reset_index(drop=True)
            folder = out / group
            folder.mkdir()
            counts = Counter()
            keep = []
            for row in frame.itertuples():
                if group == 'gnps':
                    library = clean_text(row.source_library)
                    origins = (library, *(getattr(row, name, '') for name in
                                          ('record_id', 'spectrum_id', 'dataset', 'authors', 'source')))
                    traceable = bool(library) and not ('ms2deepscore' in library or 'mona' in library
                                                       or library.endswith(':massbank'))
                    precursor = (float(row.precursor_mz),)
                    smiles, source_excluded = row.normalized_smiles, any(forbidden(v) for v in origins)
                else:
                    source = clean_text(row.source)
                    institution = clean_text(row.source_institution)
                    authors = clean_text(row.authors)
                    traceable = bool(source and (institution or authors))
                    origins = (source, institution, authors, getattr(row, 'record_id', ''),
                               getattr(row, 'spectrum_id', ''), getattr(row, 'dataset', ''))
                    source_excluded = bool(row.is_casmi_subset) or any(forbidden(v) for v in origins)
                    mode = 1 if 'pos' in str(row.ion_mode).lower() else -1
                    precursor = (float(row.exact_mass) + 1.007276 * mode if pd.notna(row.exact_mass) else np.nan,
                                 float(row.precursor_mz) if pd.notna(row.precursor_mz) else np.nan)
                    smiles = row.smiles
                raw_key = str(getattr(row, 'inchikey14', ''))[:14]
                if source_excluded:
                    reason = 'source_exclusion'
                elif not traceable:
                    reason = 'insufficient_acquisition_provenance'
                elif not self.spectra.searched(*precursor):
                    reason = 'outside_query_precursor_windows'
                elif raw_key in self.keys:
                    reason = 'held_identity_or_raw_alias'
                else:
                    reason = self.chem_reason(smiles)
                    if reason is None:
                        if group == 'gnps':
                            mz, intensity = am[row.Index], np.square(ai[row.Index].astype(float))
                        else:
                            mz, intensity = row.mzs, row.intensities
                        reason = self.spectra.copy_reason(mz, intensity, precursor)
                if reason is None:
                    keep.append(row.Index)
                counts[reason or 'retained'] += 1
            if not keep:
                raise ValueError(f'Sanitized APEX {group} bank is empty')
            idx = pa.array(keep, type=pa.int64())
            if group == 'gnps':
                pq.write_table(table.take(idx), folder / 'ext_meta.parquet')
                np.save(folder / 'ext_mz.npy', am[keep])
                np.save(folder / 'ext_in.npy', ai[keep])
            else:
                pq.write_table(table.take(idx), folder / 'spectra.parquet')
            banks[group] = dict(counts)
        return banks


def run(inputs, work, config, source_pins):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The official metric chemistry implementation is required')
    RDLogger.DisableLog('rdApp.*')
    started = monotonic()
    labels, scans, roster = verify_panel(inputs, config)
    describe = chemistry_description()
    keys, generic, groups = held_groups(inputs, labels, describe)
    curator = NativeCurator(keys, generic, scans, describe)
    source_names = {'train': (COMPETITION, 'train.parquet'), 'a_meta': (GNPS, 'ext_meta.parquet'),
                    'a_mz': (GNPS, 'ext_mz.npy'), 'a_it': (GNPS, 'ext_in.npy'), 'a_build': (GNPS, 'BUILD.json'),
                    'b_spectra': (MASSBANK, 'spectra.parquet')}
    sources = {name: checked(mounted(inputs, ref, filename), source_pins[name])
               for name, (ref, filename) in source_names.items()}
    with TemporaryDirectory(prefix='native-head-curator-', dir=work) as directory:
        safe = Path(directory) / 'safe'
        safe.mkdir()
        banks = curator.external(sources, safe)
        train = train_official(curator, sources['train'], safe)
        paths = {str(p.relative_to(safe)): p for p in safe.rglob('*') if p.is_file()}
        if paths.keys() != OUTPUT_FILES:
            raise ValueError('Curated outputs must contain only spectral references and structural supply')
        digests = {name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                   for name, path in sorted(paths.items())}
        report = dict(status='sealed', private=True, competition_submission=False, labels_exported=False,
                      rdkit=rdBase.rdkitVersion, cases=roster['cases'], scans=roster['scans'],
                      roster_sha256=roster['roster_sha256'], scans_sha256=roster['scans_sha256'],
                      blind_ref=config['blind'][0], blind_seal_sha256=config['blind'][1],
                      inputs=dict(competition=COMPETITION, gnps=GNPS, massbank=MASSBANK, source_sha256=source_pins),
                      held_component_count=groups, official_library_sources=sorted(TRAIN_SOURCES),
                      training=train, external=banks, files=digests,
                      scope='Masked measured C34/C41/APEX reference support. Original competition train and '
                            'label assets are absent from intended inference. Full production v4 parity is untested.',
                      source_policy='Official Enveda, GNPS, Pluskal and other mixed or untraceable collections excluded. '
                                    'External source codes are filtered when declared. Undeclared acquisition remains unknown.',
                      structure_policy='All distinct official (inchikey14, normalized_smiles) pairs in corpus order, '
                                       'without query membership, acquisition metadata or labels. This preserves independent '
                                       'structure supply, including structures removed as spectral references.',
                      apex_policy='Original GNPS/MassBank row order, column schemas and row-aligned GNPS arrays. '
                                  'Prior-tested fallback without the optional GNPS ext_mass sidecar. Only banks selected '
                                  'around measured query precursors are exported.',
                      copy_policy='Full spectrum or 1% intensity projection agreement, or sqrt-intensity cosine >=0.98 '
                                  'within max(0.015 Da, 25 ppm) precursor and 0.01 Da fragment matching.',
                      identity_policy='Canonical and raw connectivity keys, known inventory aliases and raw/canonical '
                                      'generic Murcko cores across all held inventory components.',
                      seconds=monotonic() - started)
        (safe / 'curation_manifest.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        safe.rename(work / 'safe')
    print(json.dumps({'status': 'sealed', 'cases': roster['cases'], 'scans': roster['scans'],
                      'retained_apex_rows': {name: counts['retained'] for name, counts in banks.items()},
                      'seconds': report['seconds']}), flush=True)


def build(out, blind_seal, labels_seal, blind_version=1, labels_version=1):
    from real_trace_build import functions

    here = Path(__file__).resolve().parent
    common = run_path(str(here.parent / 'virtual_np/build.py'))
    refs = here.parents[2] / 'data/references'
    previous = json.loads((refs / '075-e180-curated-refs-2026-11-28.json').read_bytes())['jobs']['references']
    source_pins = previous['manifest']['source_sha256']
    if (previous['status'] != 'COMPLETE' or source_pins['train'] != TRAIN_SHA
            or set(source_pins) != {'train', 'a_meta', 'a_mz', 'a_it', 'a_build', 'b_spectra'}):
        raise ValueError('Exact official and APEX provenance from prior curation is required')
    config = {}
    for mode, pin, version in (('blind', blind_seal, blind_version), ('labels', labels_seal, labels_version)):
        if not re.fullmatch('[a-f0-9]{64}', pin or '') or version < 1:
            raise ValueError(f'Pin an exact {mode} roster output and Kaggle version')
        config[mode] = (f'{OWNER}/{ROSTER}-{mode}/{version}', pin)
    baseline = here.parent / 'e180_holdout/curate.py'
    raw = baseline.read_text()
    nodes = ast.parse(raw).body
    spectral = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == 'Spectra')
    curate = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == 'Curator')
    train = next(n for n in curate.body if isinstance(n, ast.FunctionDef) and n.name == 'train')
    own = Path(__file__).read_text()
    own_class = next(n for n in ast.parse(own).body if isinstance(n, ast.ClassDef) and n.name == 'NativeCurator')
    source = 'import csv,json,re,subprocess,sys\nfrom bisect import bisect_left,bisect_right\n' \
             'from collections import Counter,defaultdict\nfrom functools import lru_cache\n' \
             'from hashlib import file_digest,sha256\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory\n' \
             'from time import monotonic\ninputs=Path("/kaggle/input")\n'
    constants = ('COMPETITION', 'GNPS', 'MASSBANK', 'TRAIN_SOURCES', 'TRAIN_SHA', 'INVENTORY',
                 'INVENTORY_SEAL', 'OUTPUT_FILES', 'PANEL_FILES', 'HELD_SOURCE_MARKERS')
    source = '\n\n'.join((source, common['METRIC_BOOTSTRAP'],
                         'import numpy as np\nimport pandas as pd\nimport pyarrow as pa\nimport pyarrow.parquet as pq',
                         '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
                         functions(baseline, ('clean_text', 'normalize', 'near_peaks', 'near_duplicate')),
                         ast.get_source_segment(raw, spectral),
                         dedent('    ' + ast.get_source_segment(raw, train)).replace('def train(', 'def train_official(', 1),
                         functions(here / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
                         functions(here / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                         functions(Path(__file__), ('content_lines', 'verify_panel', 'forbidden',
                                                   'chemistry_description', 'held_groups')),
                         ast.get_source_segment(own, own_class), functions(Path(__file__), ('run',)),
                         f'run(inputs, Path("/kaggle/working"), {config!r}, {source_pins!r})\n'))
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    dataset_sources=[f"{common['WHEEL']}/1", GNPS, MASSBANK], competition_sources=[COMPETITION],
                    kernel_sources=[*(row[0] for row in config.values()), INVENTORY])
    meta = out / 'kernel-metadata.json'
    meta.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=metadata['id'] + '/1', runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(meta.read_bytes()).hexdigest(), artifacts=['safe/curation_manifest.json',
                *[f'safe/{name}' for name in sorted(OUTPUT_FILES)]], mounts=metadata['kernel_sources'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-seal', required=True)
    parser.add_argument('--labels-seal', required=True)
    parser.add_argument('--blind-version', type=int, default=1)
    parser.add_argument('--labels-version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args())), sort_keys=True))
