"""Audit author HCD training capacity after removing independent single-water-loss holdouts."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mona_waterloss_donor_capacity as mona


SLUG = 'enveda-075-libgen-waterloss-train-cap'
OUTPUT = 'libgen_waterloss_training_capacity.json'
SOURCE = 'HCD_natural_product_library'
TARGET = '[M-H2O+H]+'
PARENT = '[M+H]+'
PROVENANCE = {
    'LibGen': 'https://doi.org/10.1021/acs.analchem.3c02263',
    'MoNA_source_license': 'https://pubchem.ncbi.nlm.nih.gov/source/MassBank%20of%20North%20America%20%28MoNA%29',
    'MoNA_license': 'https://massbank.us/documentation/license',
    'Kaggle_rules': 'https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules',
    'organizer_proprietary_data_exclusion': 'https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991',
    'GNPS_license': 'https://ccms-ucsd.github.io/GNPSDocumentation/spectrumcuration/',
    'official_train_id_schema': 'https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742042',
}


def expolib(inputs, identify, tautomer):
    path = checked(mounted(inputs, EXPO_REF, EXPO_FILE), EXPO_SHA)
    reference = load_entries(path.read_bytes())
    if len(reference) != 2254:
        raise ValueError('Unexpected author ExpoLib roster')
    measured = []
    retained, groups = parse_measured_records(reference, identify, tautomer, measured)
    usable = [(key, raw, cores) for adduct, key, raw, cores, _ in retained if adduct == TARGET]
    selected = [item for item in measured if item['adduct'] == TARGET]
    keys = {key[0] for key, _, _ in usable}
    keys.update(ik for _, raw, _ in usable for ik in raw)
    cores = {sha256(core.encode()).hexdigest() for _, _, variants in usable for core in variants}
    if len(selected) != 103 or len({item['key'] for item in selected}) != 16:
        raise ValueError('The independent ExpoLib positive water-loss roster changed')
    return keys, cores, [item['smiles'] for item in selected], groups[TARGET]


def same_formula(profiles, donors):
    options = defaultdict(dict)
    for identity, (formula, _, scopes) in donors.items():
        options[formula][identity] = scopes
    sizes, distinct_scaffold, exact_formula = [], [], 0
    for identity, (formula, _, scopes) in profiles.items():
        choices = [(other, aliases) for other, aliases in options[formula].items() if other != identity]
        sizes.append(len(choices))
        distinct_scaffold.append(sum(not (scopes & aliases) for _, aliases in choices))
        exact_formula += bool(options[formula])
    return dict(cases=len(profiles), same_formula_donor_formula_covered_cases=exact_formula,
                cases_with_same_formula_distinct_identity=sum(n > 0 for n in sizes),
                cases_with_same_formula_disjoint_scaffold=sum(n > 0 for n in distinct_scaffold),
                distinct_identity_pairs=sum(sizes), disjoint_scaffold_pairs=sum(distinct_scaffold),
                alternatives_per_case=dict(Counter(sizes)))


def descriptors(smiles, identify, tautomer):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    result = {}
    for literal in set(smiles):
        mol = Chem.MolFromSmiles(literal)
        identity, _ = identify(literal)
        Chem.RemoveStereochemistry(mol)
        canonical = tautomer.Canonicalize(mol)
        formula = CalcMolFormula(canonical)
        mass_bin = 50 * int(CalcExactMolWt(canonical) // 50)
        scaffolds = frozenset(generic_cores(mol) | generic_cores(canonical))
        if identity in result and result[identity][:2] != (formula, mass_bin):
            raise ValueError('Normalized held identities disagree on neutral formula')
        old = result.get(identity, (formula, mass_bin, frozenset()))
        result[identity] = (formula, mass_bin, old[-1] | scaffolds)
    return result


def volume(entries):
    return dict(identities=len(entries), formulae=len({item[0] for item in entries.values()}),
                mass_bin_width_da=50, neutral_mass_bins=dict(Counter(item[1] for item in entries.values())),
                acyclic=sum(not item[2] for item in entries.values()),
                generic_scaffolds=len({core for item in entries.values() for core in item[2]}))


def measure(inputs, out, profiles):
    from pyarrow.parquet import ParquetFile, read_table
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    tautomer = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=32768)
    def structure(smiles, key):
        row = {'compound': [{'inchiKey': key, 'metaData': [{'name': 'smiles', 'value': smiles}]}]}
        return verified_structure(row, identify, tautomer)

    denied, denied_scaffolds, isolation = exclusions(inputs, profiles, identify)
    expo_keys, expo_cores, expo_smiles, expo_counts = expolib(inputs, identify, tautomer)
    e180 = profiles['e18057']
    table = checked(mounted(inputs, e180[0], e180[1]), e180[2])
    e180_smiles = [row['truth_smiles'] for row in read_table(table, columns=['truth_smiles', 'primary_adduct']).to_pylist()
                   if row['primary_adduct'] == TARGET]
    if len(e180_smiles) != 21:
        raise ValueError('Expected 21 sealed E18057 single-water-loss cases')
    holdouts = {'e18057': descriptors(e180_smiles, identify, tautomer),
                'expolib': descriptors(expo_smiles, identify, tautomer)}

    inventory_path = checked(mounted(inputs, INVENTORY, 'cr1_official_train_inventory.json'), INVENTORY_SEAL)
    inventory = json.loads(inventory_path.read_bytes())
    inventory_file = checked(inventory_path.with_name(INVENTORY_FILE), inventory['files'][INVENTORY_FILE])
    population = ParquetFile(inventory_file).read(columns=['split', 'split_group', 'molecule_id', 'official_identity',
                                                           'raw_connectivities', 'generic_scaffolds', 'neutral_formula']).to_pylist()
    known_keys = {key for row in population for key in [row['official_identity'], *row['raw_connectivities']]}
    validation = [row for row in population if row['split'] == 'validation']
    val_keys = {key for row in validation for key in [row['official_identity'], *row['raw_connectivities']]}
    val_scaffolds = {core for row in validation for core in row['generic_scaffolds']}
    cr1_train, _, _, _ = reserve_bank(population, 'train', denied | expo_keys, denied_scaffolds | expo_cores)
    structure_controls = {row['official_identity']: (row['neutral_formula'], None, frozenset(row['generic_scaffolds']))
                          for row in cr1_train}

    seal_path = checked(mounted(inputs, ASSET_REF, ASSET_NAME), ASSET_HASH)
    seal = json.loads(seal_path.read_bytes())
    if seal['status'] != 'sealed' or seal['competition_data'] or seal['license']['default'] != 'CC-BY-4.0':
        raise ValueError('The pinned MoNA data license changed')
    spec = seal['sources'][SOURCE]
    asset = checked(seal_path.with_name(spec['archive']), spec['sha256'])
    gates, seen, banned, smiles, licenses = Counter(), {}, set(), [], {}
    with ZipFile(asset) as archive, archive.open(spec['json_member']) as stream:
        for row in rows_from_json(TextIOWrapper(stream, encoding='utf-8')):
            gates['read'] += 1
            scan = qualify(row, SOURCE, gates, structure, denied, denied_scaffolds, val_keys, val_scaffolds)
            if scan is None or not scan[-1] or scan[3] not in (TARGET, PARENT):
                continue
            sid = scan[0]
            if sid in banned:
                continue
            if sid in seen and seen[sid] != scan:
                banned.add(sid)
                del seen[sid]
                continue
            seen[sid] = scan
            smiles.append(metadata(row['compound'][0]['metaData'])['smiles'])
            licenses[sid] = sorted(field_set(row.get('metaData') or (), lambda name: 'licen' in name))
    if gates['read'] != spec['expected_records']:
        raise ValueError('Unexpected pinned LibGen row count')

    scans = unique_spectra(seen.values())
    all_descriptors = descriptors(smiles, identify, tautomer)
    pre = measure_counts(scans, known_keys)[TARGET]
    if (pre['independent_spectra'], pre['parent_loss_pairs_any_energy']) != (50, 16):
        raise ValueError('Prior author-only result failed exact parity')
    retained = [row for row in scans if not {row[1], row[2]} & expo_keys
                and not {sha256(core.encode()).hexdigest() for core in all_descriptors[row[1]][2]} & expo_cores]
    measured = measure_counts(retained, known_keys)[TARGET]
    loss = [row for row in retained if row[3] == TARGET]
    donor_pos = {row[1]: all_descriptors[row[1]] for row in loss}
    parents = defaultdict(set)
    for row in retained:
        if row[3] == PARENT:
            parents[row[1]].add(row[6])
    paired = {row[1]: all_descriptors[row[1]] for row in loss if parents[row[1]] - {row[6]}}
    if len(paired) != measured['parent_loss_pairs_any_energy']:
        raise ValueError('Exact parent+loss pairing does not match frozen assay')
    result = dict(status='measured', license_policy=PROVENANCE, source=ASSET_REF,
                  HCD_original_standards_sha256=spec['sha256'], asset_seal_sha256=ASSET_HASH,
                  admitted_loss_record_licenses=dict(Counter(', '.join(licenses[item[0]]) or 'MoNA default CC BY 4.0'
                                                             for item in loss)),
                  HCD_NIST_scope='Original purchased standards from author HCD archive only. The paper used the NIST '
                                 'bilberry SRM only for separate validation. No NIST spectra, aliases or weights mounted.',
                  GNPS_scope='Official contest train license is separate from GNPS public reference licensing. Official '
                             'rows lack accession and original provenance; no GNPS spectrum is admitted to this assay.',
                  isolation=isolation, expo_author_sha256=EXPO_SHA, expo_measured=expo_counts,
                  expo_prior_full_official_train_exposure=EXPO_PRIOR,
                  original_pairs_and_singles=pre, filtered_pairs_and_singles=measured,
                  actual_positives=volume(donor_pos), paired_positives=volume(paired),
                  measured_wrong_spectrum_controls=same_formula(donor_pos, donor_pos),
                  measured_paired_wrong_spectrum_controls=same_formula(paired, paired),
                  structure_only_controls=same_formula(donor_pos, structure_controls),
                  evaluation_panels={name: dict(distribution=volume(labels),
                                               formula_support=same_formula(labels, donor_pos))
                                     for name, labels in holdouts.items()},
                  no_expo_identity_or_scaffold_survives=True, competition_test_read=False,
                  competition_submission=False, individual_spectra_or_ids_exported=False,
                  holdout_use='Aggregates and exclusion only. No fit or model predictions.')
    (out / OUTPUT).write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n')


def build(out, np60_archive, version):
    from real_trace_build import functions

    here = Path(__file__).resolve().parent
    refs = here.parents[2] / 'data/references'
    expo = json.loads((refs / '075-expolib-author-jsonl-2026-11-30.json').read_bytes())
    prior = json.loads((refs / '075-expolib-ion-holdout-audit-2026-11-30.json').read_bytes())
    if (expo['status'] != 'VERIFIED_ASSET' or prior['status'] != 'VERIFIED_ELIGIBILITY'
            or expo['result']['source_sha256'] != prior['result']['author_sha256']):
        raise ValueError('Expected the fixed ExpoLib author and full competition-train audit artifacts')
    prior_stages = {key: {field: row[field] for field in ('cases', 'spectra')}
                    for key, row in prior['result']['results'].items() if key.startswith(TARGET + '/')}
    expo_source = here.parent / 'library_support'
    with TemporaryDirectory(prefix='libgen-waterloss-base-') as tmp:
        staged = Path(tmp) / 'freeze'
        mona.build(staged, np60_archive, refs / '075-mona-waterloss-author-assets-2026-12-01.json')
        runtime = (staged / 'run.py').read_text()
        metadata = json.loads((staged / 'kernel-metadata.json').read_bytes())
    entry = ast.parse(runtime).body[-1]
    profiles = ast.get_source_segment(runtime, entry.value.args[2])
    code = ''.join(runtime.splitlines(keepends=True)[:entry.lineno - 1])
    constants = dict(OUTPUT=OUTPUT, SOURCE=SOURCE, TARGET=TARGET, PARENT=PARENT, PROVENANCE=PROVENANCE,
                     EXPO_REF=expo['ref'], EXPO_FILE=expo['result']['file'], EXPO_SHA=expo['result']['source_sha256'],
                     EXPO_PRIOR=dict(reference=prior['ref'], seal_sha256=prior['aggregate_sha256'], counts=prior_stages),
                     SHIFTS={**mona.SHIFTS, '[M+NH4]+': 18.03382555335},
                     ALIASES={'[M+H-H2O]+': TARGET, '[M+H3N+H]+': '[M+NH4]+'})
    code += '\n' + '\n'.join(f'{name}={value!r}' for name, value in constants.items()) + '\n'
    code += functions(expo_source / 'expolib_native_ions.py', ['load_entries'])
    code += functions(expo_source / 'expolib_native_holdout.py', ['fields_for', 'first', 'parse_measured_records'])
    code += '\n\n' + '\n\n'.join(getsource(f) for f in (expolib, same_formula, descriptors, volume, measure))
    code += f'\nPROFILES={profiles}\nmeasure(inputs,out,PROFILES)\n'
    compile(code, SLUG, 'exec')
    metadata.update(id=f'{mona.OWNER}/{SLUG}', title=SLUG, competition_sources=[],
                    kernel_sources=[*metadata['kernel_sources'], expo['ref']])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = code.encode()
    config = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(source)
    (out / 'kernel-metadata.json').write_bytes(config)
    return dict(ref=f"{metadata['id']}/{version}", output=OUTPUT, runtime_sha256=sha256(source).hexdigest(),
                metadata_sha256=sha256(config).hexdigest(), mounts=metadata['kernel_sources'], competition_submission=False,
                private=True, internet=False, device='CPU')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--np60-archive', type=Path, default=Path('/private/tmp/enveda-1128-trace-template-np60/run.py'))
    cli.add_argument('--version', type=int, default=2)
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
