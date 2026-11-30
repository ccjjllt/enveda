"""Package the private, offline CPU exposure audit for the frozen CASMI 2022 cohort."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
ASSET_RECEIPT = '075-casmi2022-holdout-assets-2026-11-29.json'
OWNER = 'jiyujia'
SLUG = 'enveda-075-casmi2022-holdout-exposure'
RIKEN_REF = 'jiyujia/enveda-075-riken-pc-guard-identity-audit/2'
RIKEN_FILE = 'riken_pc_guard_roster.json'
RIKEN_PIN = '8de577f439e7b154b1a6302bb48b07b937e8801029045b96c185acc1e601caaf'
DEVELOPMENT = (
    ('075-v80-pc-near-factorial-2026-11-28.csv',
     '817db5ab7e863721c4efe31babde7ac7469fbb19a4704d1b43c32ffaf4ac49e0',
     {'np60': 60, 'mb110': 110, 'e18057': 57}),
    ('075-class1-real-stage-replay-2026-11-28.csv',
     '49233baf40001c79b31df447b0c4634f51a378f9f0a3139dec974cdb2ad99ba6', {'class1': 48}),
    ('075-e180121-pubchem-rerank-2026-11-28.csv',
     '42e8358d954bf66c42c8db40574331b5a324db49a39f566c1b54ec65c41d8950', {'e180121': 121}),
)
RESULT = 'casmi2022_holdout_exposure_result.json'
ELIGIBLE = 'casmi2022_holdout_eligible_ids.json'
CHECKSUMS = 'casmi2022_holdout_exposure.sha256'
ACYCLIC = {'', 'acyclic', '__acyclic__'}


def heavy_atoms(mol):
    return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != 'H').items()))


def generic_cores(mol):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold as murcko

    core = murcko.GetScaffoldForMol(mol)
    if not core.GetNumAtoms():
        return set()
    generic = murcko.MakeScaffoldGeneric(core)
    stripped = murcko.GetScaffoldForMol(generic)
    return {Chem.MolToSmiles(m, isomericSmiles=False) for m in (generic, stripped)} - {''}


def audited_assets(config):
    import pyarrow.parquet as pq

    paths, manifest = {}, {}
    for mode, spec in config.items():
        root = spec['ref'].split('/')[1]
        name = f'casmi2022_holdout_{mode}_manifest.json'
        seal = json.loads(checked(mounted(name, root), spec['manifest_sha256']).read_bytes())
        expected = {'test.parquet', 'sample_submission.csv'} if mode == 'blind' else {'casmi2022_holdout_labels.csv'}
        if (seal['status'] != 'sealed' or seal['mode'] != mode or seal['labels_exported'] != (mode == 'labels')
                or set(seal['outputs']) != expected or seal['cases'] != seal['scans']):
            raise ValueError(f'Invalid asset roles in the {mode} manifest')
        for filename, metadata in seal['outputs'].items():
            path = checked(mounted(filename, root), metadata['sha256'])
            if path.stat().st_size != metadata['bytes']:
                raise ValueError(f'Size mismatch for {filename}')
            paths[filename] = path
        manifest[mode] = seal
    blind, labels = manifest['blind'], manifest['labels']
    for key in ('archive', 'namespace_commitment', 'cohort_roster_sha256', 'cases', 'scans', 'census'):
        if blind[key] != labels[key]:
            raise ValueError(f'Blind and label inputs disagree on {key}')
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode']
    scans = pq.read_table(paths['test.parquet'], columns=columns).to_pylist()
    with paths['sample_submission.csv'].open(newline='') as stream:
        sample = list(csv.DictReader(stream))
    with paths['casmi2022_holdout_labels.csv'].open(newline='') as stream:
        truth = list(csv.DictReader(stream))
    ids = [row['molecule_id'] for row in scans]
    if (len(ids) != blind['cases'] or ids != sorted(set(ids))
            or not all(re.fullmatch(r'm_[0-9a-f]{24}', mid) for mid in ids)
            or ids != [row['molecule_id'] for row in sample] or ids != [row['molecule_id'] for row in truth]
            or any(row['smiles'] != 'CCO' for row in sample)
            or len({row['spectrum_id'] for row in scans}) != len(ids)
            or any(row['adduct'] != '[M+H]+' or row['ionization_mode'] != 'positive' for row in scans)
            or sha256(''.join(mid + '\n' for mid in ids).encode()).hexdigest() != blind['cohort_roster_sha256']):
        raise ValueError('Blind, placeholder and answer roster commitments do not reconcile')
    return truth, blind


def development_cores(frozen):
    from rdkit import Chem

    panels = {}
    for name, recorded in frozen.items():
        cores = set()
        for value in recorded:
            if value in ACYCLIC:
                continue
            mol = Chem.MolFromSmiles(value)
            if mol is None:
                raise ValueError(f'Unparseable recorded scaffold in {name}')
            cores.update({value} | generic_cores(mol))
        panels[name] = {sha256(core.encode()).hexdigest() for core in cores}
    riken = json.loads(checked(mounted(RIKEN_FILE, RIKEN_REF.split('/')[1]), RIKEN_PIN).read_bytes())
    cores = {row['scaffold_sha256'] for row in riken['roster'].values()}
    if len(cores) != 80 or riken['cases'] != 80 or not all(re.fullmatch('[0-9a-f]{64}', value) for value in cores):
        raise ValueError('The frozen RIKEN panel does not contain 80 unique scaffold digests')
    panels['riken80'] = cores
    return panels


def official_exposure(path, targets, identify):
    import pyarrow.parquet as pq
    from rdkit import Chem

    train = pq.ParquetFile(path)
    unique = Counter()
    for batch in train.iter_batches(batch_size=65536, columns=['normalized_smiles']):
        unique.update(batch.column(0).to_pylist())
    if sum(unique.values()) != train.metadata.num_rows:
        raise ValueError('Official train structure scan did not exhaust the parquet')
    counts = Counter({'spectrum_rows': train.metadata.num_rows, 'distinct_nonempty_smiles': 0,
                      'missing_normalized_smiles_rows': 0, 'unparseable_nonempty_smiles': 0,
                      'same_composition_smiles': 0, 'unresolved_same_composition_smiles': 0,
                      'matching_smiles': 0, 'matching_spectrum_rows': 0})
    hits, unresolved = set(), set()
    for smiles, occurrences in unique.items():
        if not smiles:
            counts['missing_normalized_smiles_rows'] += occurrences
            continue
        counts['distinct_nonempty_smiles'] += 1
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            counts['unparseable_nonempty_smiles'] += 1
            continue
        composition = heavy_atoms(mol)
        if composition not in targets:
            continue
        counts['same_composition_smiles'] += 1
        key = identify(smiles)
        if key is None:
            counts['unresolved_same_composition_smiles'] += 1
            unresolved.add(composition)
        elif key in targets[composition]:
            hits.add(key)
            counts['matching_smiles'] += 1
            counts['matching_spectrum_rows'] += occurrences
    if counts['missing_normalized_smiles_rows'] or counts['unparseable_nonempty_smiles']:
        unresolved.update(targets)
    return hits, unresolved, dict(counts)


def audit(out, config, frozen, development, runtime_sha):
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    truth, blind = audited_assets(config)
    identify = identity_function()
    canonicalizer = rdMolStandardize.TautomerEnumerator()
    panels = development_cores(frozen)
    targets = defaultdict(set)
    profiles = {}
    for row in truth:
        smiles = row['truth_smiles']
        key = identify(smiles)
        if key is None:
            continue
        mol = Chem.MolFromSmiles(smiles)
        Chem.RemoveStereochemistry(mol)
        cores = generic_cores(mol) | generic_cores(canonicalizer.Canonicalize(mol))
        tokens = {sha256(core.encode()).hexdigest() for core in cores}
        profile = tuple(name for name, stage in panels.items() if tokens & stage)
        targets[key[1]].add(key)
        profiles[row['molecule_id']] = (key, bool(tokens), profile)
    train = checked(mounted('train.parquet', COMPETITION), TRAIN_PIN)
    hits, unresolved, train_counts = official_exposure(train, targets, identify)
    chosen, eligible = set(), []
    exclusions = dict.fromkeys(('invalid_truth', 'train_identity_present', 'train_identity_unresolved',
                                'acyclic', 'development_scaffold_present', 'duplicate_identity',
                                'eligible'), 0)
    overlaps = Counter(dict.fromkeys(panels, 0))
    for row in truth:
        mid = row['molecule_id']
        if mid not in profiles:
            exclusions['invalid_truth'] += 1
            continue
        key, has_scaffold, profile = profiles[mid]
        overlaps.update(profile)
        if key in hits:
            exclusions['train_identity_present'] += 1
        elif key[1] in unresolved:
            exclusions['train_identity_unresolved'] += 1
        elif not has_scaffold:
            exclusions['acyclic'] += 1
        elif profile:
            exclusions['development_scaffold_present'] += 1
        elif key in chosen:
            exclusions['duplicate_identity'] += 1
        else:
            exclusions['eligible'] += 1
            chosen.add(key)
            eligible.append(mid)
    out.mkdir(parents=True, exist_ok=True)
    eligible_pin = write_json(out / ELIGIBLE, eligible)
    result_pin = write_json(out / RESULT, dict(
        status='AUDITED', rdkit=rdBase.rdkitVersion, runtime_sha256=runtime_sha,
        assets=config, source_archive=blind['archive'], blind_roster_sha256=blind['cohort_roster_sha256'],
        official_train=dict(competition=COMPETITION, sha256=TRAIN_PIN, bytes=train.stat().st_size, **train_counts),
        development_scaffolds=development,
        riken_scaffolds=dict(ref=RIKEN_REF, filename=RIKEN_FILE, sha256=RIKEN_PIN, cases=80),
        identity_method='Stereo-free canonical tautomer InChIKey connectivity and heavy-atom composition',
        scaffold_method='Generic Murcko with and without terminal branches, before and after tautomer normalization, '
                        'against recorded development scaffolds and hashed RIKEN scaffolds',
        cases=len(truth), valid_truth_cases=len(profiles), distinct_truth_identities=sum(map(len, targets.values())),
        official_train_matching_identities=len(hits), development_scaffold_case_overlaps=dict(overlaps),
        case_counts_by_first_exclusion=dict(exclusions), eligible_ids=dict(file=ELIGIBLE, sha256=eligible_pin),
        eligibility='Require resolvable truth absent from official training identities and a nonempty scaffold '
                    'absent from the fixed development panels. Keep the first opaque ID per official identity.',
        scope='Exposure to external reference libraries, model pretraining corpora and official train scaffolds '
              'was outside this audit. The roster is for blind evaluation with sealed ranking.',
        new_model_requests=0, competition_submission=False))
    (out / CHECKSUMS).write_text(f'{eligible_pin}  {ELIGIBLE}\n{result_pin}  {RESULT}\n')
    print(json.dumps(dict(result_sha256=result_pin, eligible_ids_sha256=eligible_pin, counts=dict(exclusions))))


def build(out, blind_ref=None, blind_pin=None, labels_ref=None, labels_pin=None):
    from real_trace_build import functions

    receipt = json.loads((REFERENCES / ASSET_RECEIPT).read_bytes())
    config = {}
    for mode, ref, pin in (('blind', blind_ref, blind_pin), ('labels', labels_ref, labels_pin)):
        saved = receipt.get('verified_assets', {}).get(mode, {})
        ref = ref or saved.get('ref') or receipt.get(f'{mode}_ref')
        pin = pin or saved.get('manifest_sha256')
        if (not re.fullmatch(rf'jiyujia/enveda-075-casmi2022-holdout-{mode}/[1-9][0-9]*', ref or '')
                or not re.fullmatch('[0-9a-f]{64}', pin or '')):
            raise ValueError(f'Require the verified version and manifest digest for CASMI 2022 {mode}')
        config[mode] = dict(ref=ref, manifest_sha256=pin)
    frozen, development = {}, {}
    for name, pin, panel_counts in DEVELOPMENT:
        raw = (REFERENCES / name).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f'Different evaluated development scaffold artifact: {name}')
        rows = list(csv.DictReader(StringIO(raw.decode())))
        for panel, count in panel_counts.items():
            cohort = [row for row in rows if row.get('panel', panel) == panel]
            if len(cohort) != count or len({row['molecule_id'] for row in cohort}) != count:
                raise ValueError(f'Different evaluated molecule roster for {panel}')
            frozen[panel] = sorted({row['scaffold'] for row in cohort})
        development[name] = dict(sha256=pin, panel_counts=panel_counts)

    fp = HERE.parent / 'library_support' / 'riken_fp_uniq.py'
    common = run_path(str(HERE.parent / 'virtual_np' / 'build.py'))
    official = run_path(str(fp))
    source = Path(__file__).read_text().split('\ndef build(', 1)[0]
    source = source.replace("HERE = Path(__file__).resolve().parent\n"
                            "REFERENCES = HERE.parents[2] / 'data/references'\n", '')
    source += '\nfrom functools import lru_cache\n'
    source += f"COMPETITION = {official['COMPETITION']!r}\nTRAIN_PIN = {official['TRAIN_PIN']!r}\n"
    source += f"inputs = Path('/kaggle/input')\n\n"
    source += '\n\n' + functions(fp, ['digest', 'mounted', 'checked', 'write_json'])
    source += '\n\n' + functions(HERE.parent / 'virtual_np' / 'c39_request_cache.py', ['identity_function'])
    compile(source, 'exposure.py', 'exec')
    blob, model_pin = common['pack'](source.encode())
    entry = f'''import base64, subprocess, sys, tempfile, zlib
from hashlib import sha256
from pathlib import Path

inputs = Path('/kaggle/input')
{common['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='casmi2022-exposure-') as directory:
    source = zlib.decompress(base64.b64decode({blob!r}))
    if sha256(source).hexdigest() != {model_pin!r}:
        raise ValueError('Audit source hash changed')
    (Path(directory) / 'exposure.py').write_bytes(source)
    sys.path.insert(0, directory)
    from exposure import audit
    audit(Path('/kaggle/working'), {config!r}, {frozen!r}, {development!r},
          sha256(Path(__file__).read_bytes()).hexdigest())
'''
    compile(entry, 'run.py', 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(entry)
    wheel = f"{common['WHEEL']}/1"
    refs = [item['ref'] for item in config.values()] + [RIKEN_REF]
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, language='python', code_file='run.py', kernel_type='script',
                    enable_gpu=False, enable_internet=False, is_private=True, dataset_sources=[wheel],
                    competition_sources=[official['COMPETITION']], kernel_sources=refs, docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(runtime_sha256=sha256(entry.encode()).hexdigest(), runtime_bytes=len(entry.encode()), refs=refs,
                audit_code_sha256=model_pin, assets=config, train_sha256=official['TRAIN_PIN'], wheel=wheel)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-ref')
    cli.add_argument('--blind-pin')
    cli.add_argument('--labels-ref')
    cli.add_argument('--labels-pin')
    print(json.dumps(build(**vars(cli.parse_args())), sort_keys=True))
