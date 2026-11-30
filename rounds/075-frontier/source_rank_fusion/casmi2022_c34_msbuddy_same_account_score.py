"""Rebuild the public external CASMI labels inside Kaggle and grade a sealed blind arm."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import casmi2022_c34_bridge_supply as bridge
import casmi2022_c34_msbuddy_formula_supply as formula
import casmi2022_c34_formula_reachability as reach
import casmi2022_holdout_assets as acquisition
import casmi2022_v4_blind_adapter as panel
import casmi2022_v80_c34_formula_supply as supply
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = supply.OWNER
PUBLIC_SLUG = 'enveda-075-casmi2022-public-grade-asset'
SCORE_SLUG = 'enveda-075-casmi2022-msbuddy-score'
PUBLIC_REF = f'{OWNER}/{PUBLIC_SLUG}/1'
PUBLIC_SEAL = 'casmi2022_public_grade_asset.json'


def prepare_public(inputs, out, release):
    if inputs.exists() and any(inputs.iterdir()):
        raise ValueError('The public CASMI source acquisition cannot have input mounts')
    target = out / ARCHIVE_NAME
    pending = out / (ARCHIVE_NAME + '.part')
    found = download_archive(pending)
    if found != release:
        raise ValueError('Source bytes do not reproduce the original CASMI release')
    pending.replace(target)
    result = dict(status='verified', ref=PUBLIC_REF, source=RECORD, creators=CREATORS, license=LICENSE,
                  archive=found, private=True, competition_submission=False, competition_inputs=False)
    result_hash = write_json(out / PUBLIC_SEAL, result)
    print(json.dumps(dict(result, seal_sha256=result_hash), separators=(',', ':')), flush=True)


def acquisition_key(row):
    return sha256(json.dumps([row[name] for name in BLIND_COLUMNS[2:]],
                             separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def reproduce_labels(inputs, release):
    import pyarrow.parquet as pq

    seal = file_for(inputs, PUBLIC_REF, PUBLIC_SEAL)
    source = json.loads(seal.read_bytes())
    expected = dict(status='verified', ref=PUBLIC_REF, source=RECORD, creators=CREATORS, license=LICENSE,
                    archive=release, private=True, competition_submission=False, competition_inputs=False)
    if source != expected:
        raise ValueError('The public-only CASMI staging witness changed')
    archive = seal.with_name(ARCHIVE_NAME)
    checked(archive, release['sha256'])
    mirror = file_for(inputs, MIRROR, BLIND_FILE)
    original_blind = json.loads(checked(mirror, BLIND_PIN))
    fixture = mirror.with_name('test.parquet')
    checked(fixture, QUERY_PIN)
    mounted_rows = pq.read_table(fixture).to_pylist()
    external_rows, external_labels, _ = public_roster(bytes(32), selected_spectra(archive)[0])
    external_keys = {row['molecule_id']: acquisition_key(row) for row in external_rows}
    anonymous_keys = {acquisition_key(row): row['molecule_id'] for row in mounted_rows}
    if (len(mounted_rows) != CASES or len(anonymous_keys) != CASES or len(external_keys) != CASES
            or set(anonymous_keys) != set(external_keys.values()) or roster(anonymous_keys.values()) != ROSTER_PIN):
        raise ValueError('The official public spectrum records did not match the unchanged blind fixture uniquely')
    for row in external_labels:
        row['molecule_id'] = anonymous_keys[external_keys[row['molecule_id']]]
    external_labels.sort(key=lambda row: row['molecule_id'])
    with TemporaryDirectory(prefix='casmi2022-detached-labels-') as directory:
        csv_path = Path(directory) / LABEL_FILE
        manifest_path = Path(directory) / LABEL_MANIFEST
        write_csv(csv_path, external_labels, LABEL_COLUMNS)
        checked(csv_path, LABEL_PIN)
        original_blind.update(mode='labels', outputs={LABEL_FILE: file_details(csv_path)}, labels_exported=True)
        manifest_path.write_text(json.dumps(original_blind, indent=2, allow_nan=False) + '\n')
        checked(manifest_path, LABEL_MANIFEST_PIN)
    return {row['molecule_id']: row['truth_smiles'] for row in external_labels}


def score(inputs, out, pins):
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The detached score requires the pinned RDKit identity')
    RDLogger.DisableLog('rdApp.*')
    blind_path = file_for(inputs, BLIND, SEAL)
    seal_raw = blind_path.read_bytes()
    seal = json.loads(seal_raw)
    if seal.get('canonical_query_seal_sha256') != pins['canonical_query_seal']:
        raise ValueError('The exact measured query witness changed')
    ledger = verified_ledger(seal_raw, blind_path.with_name(LEDGER).read_bytes(), pins['blind'])
    exposure = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    audit = json.loads(checked(exposure, pins['exposure']))
    held = json.loads(checked(exposure.with_name(audit['eligible_ids']['file']), pins['eligible']))
    if (audit['status'] != 'AUDITED' or audit['cases'] != CASES or audit['blind_roster_sha256'] != ROSTER_PIN
            or audit['eligible_ids']['sha256'] != pins['eligible'] or len(held) != 42 or len(set(held)) != 42
            or audit['assets']['blind'] != dict(ref=ORIGINAL_BLIND_REF, manifest_sha256=BLIND_PIN)
            or audit['assets']['labels'] != dict(ref=LABEL_REF, manifest_sha256=LABEL_MANIFEST_PIN)):
        raise ValueError('The original independent eligibility audit changed')
    labels = reproduce_labels(inputs, pins['public_release'])
    if ledger.keys() != labels.keys() or not set(held) <= labels.keys():
        raise ValueError('Reproduced identities and original held IDs differ from the blind cohort')
    old, _ = old_offers(inputs, dict(old_blind=pins['blind']['old_blind'], prior_seal=pins['blind']['prior_seal']))
    archive_seal = file_for(inputs, pins['blind']['old_blind']['archive_ref'], BLIND_SEAL)
    checked(archive_seal, pins['blind']['old_blind']['archive_seal'])
    native = {name: checked(archive_seal.with_name(name), digest) for name, digest in pins['source_files'].items()}
    source = json.loads(native['four_source_lists.json'])
    evidence = json.loads(native['e004_candidate_inputs.json'])
    terminal = {row['molecule_id']: row['smiles'].split(';') for row in csv.DictReader(
        io.StringIO(native['casmi2022_v4.csv'].decode()))}
    if not terminal.keys() == source.keys() == evidence['pubchem'].keys() == labels.keys():
        raise ValueError('Original source evidence no longer has the exact frozen roster')
    identify, previous = identity_function(), {}
    for mid in held:
        truth = identify(labels[mid])
        if truth is None:
            raise ValueError('Verified public held structure could not be normalized')
        anchor = identity_pin(truth)
        branch = evidence['engine2'].get(mid, {}).get('smiles', [])
        if source[mid]['engine2'] != branch:
            raise ValueError('Original Engine2 published stage disagrees with its source trace')
        union = {identify(smiles) for part in (source[mid]['main'], evidence['pubchem'][mid]['pc'], branch)
                 for smiles in part}
        terminal_rank = next((i for i, smiles in enumerate(terminal[mid], 1) if identify(smiles) == truth), 0)
        previous[mid] = dict(budget=len(old[mid]['expanded']), head_parity=old[mid]['parity'],
                             expanded=next((i for i, key in enumerate(old[mid]['expanded'], 1) if key == anchor), 0),
                             terminal_rank=terminal_rank, previous_source_union=truth in union)
    if any(row['expanded'] for row in previous.values()):
        raise ValueError('The independently observed all-zero original C34 comparator did not reproduce')
    compare_offers(out, seal_raw, ledger, held, labels, previous)
    raw = (out / RESULT).read_bytes()
    result = json.loads(raw)
    summary = {key: result[key] for key in ('status', 'scope', 'competition_submission', 'prediction_ref',
                                            'prediction_seal_sha256', 'cohorts')}
    print(json.dumps(dict(summary, result_sha256=sha256(raw).hexdigest(), graded_cases=len(result['rows']),
                          graded_budget=sum(row['budget'] for row in result['rows'].values())),
                     separators=(',', ':'), allow_nan=False), flush=True)


def build(stage, output):
    refs = supply.REFS
    assets = json.loads((refs / '075-casmi2022-holdout-assets-2026-11-29.json').read_bytes())
    published = assets['verified_assets']['blind']['manifest']['archive']
    if (assets['status'] != 'VERIFIED' or published != assets['verified_assets']['labels']['manifest']['archive']
            or published['bytes'] != acquisition.ARCHIVE_BYTES or published['md5'] != acquisition.ARCHIVE_MD5
            or assets['verified_assets']['labels']['manifest_sha256'] != panel.LABEL_MANIFEST_PIN
            or assets['verified_assets']['blind']['manifest_sha256'] != panel.BLIND_PIN):
        raise ValueError('External CASMI release was not verified')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    if stage == 'public':
        imports = ('from hashlib import md5,sha256\nfrom pathlib import Path\n'
                   'from urllib.request import Request,urlopen\nimport json')
        constants = {k: getattr(acquisition, k) for k in ('RECORD','CREATORS','LICENSE','ARCHIVE_NAME',
                                                           'ARCHIVE_BYTES','ARCHIVE_MD5')}
        constants.update(PUBLIC_REF=PUBLIC_REF, PUBLIC_SEAL=PUBLIC_SEAL)
        sections = (imports, *(f'{k}={v!r}' for k,v in constants.items()), getsource(supply.write_json),
                    getsource(acquisition.download_archive), getsource(prepare_public),
                    f"prepare_public(Path('/kaggle/input'),Path('/kaggle/working'),{published!r})")
        slug, mounts, datasets, outputs = PUBLIC_SLUG, [], [], [PUBLIC_SEAL, acquisition.ARCHIVE_NAME]
    else:
        prior_receipt = json.loads((refs / '075-casmi2022-v80-c34-formula-supply-2026-11-30.json').read_bytes())
        prior = prior_receipt['stages']['blind']['seal']
        fixed, held = supply.experiment_pins(prior['inputs']['native_chemistry'])
        repaired = json.loads((refs / '075-casmi2022-c34-msbuddy-formula-supply-2026-11-30.json').read_bytes())
        canonical = repaired['stages']['canonical_query']
        archive = json.loads((refs / '075-casmi2022-v4-acquisition-stages-2026-11-30.json').read_bytes())
        public_model = json.loads((refs / '075-msbuddy-201-assets-2026-11-29.json').read_bytes())
        if (prior_receipt['status'] != 'VERIFIED' or archive['status'] != 'VERIFIED' or canonical['status'] != 'VERIFIED'
                or canonical['seal']['query_sha256'] != fixed['measured_query'] or prior['inputs'] != fixed):
            raise ValueError('The original C34 input and canonical query must both be verified')
        pins = dict(blind=dict(old_blind=fixed, prior_seal=prior_receipt['stages']['blind']['seal_sha256'],
                               asset_ref=formula.ASSET_REF, asset_pin=public_model['seal_sha256']),
                    canonical_query_seal=canonical['seal']['seal_sha256'], public_release=published,
                    source_files={name: archive['prediction']['sources']['measured']['files'][name]
                                  for name in ('four_source_lists.json','e004_candidate_inputs.json','casmi2022_v4.csv')},
                    **{k: held[k] for k in ('exposure_ref','exposure','eligible')})
        constants = {k: getattr(panel,k) for k in ('CASES','ROSTER_PIN','BLIND_FILE','BLIND_PIN','QUERY_PIN','BLIND_SEAL',
                                                 'LABEL_REF','LABEL_FILE','LABEL_MANIFEST','LABEL_PIN','LABEL_MANIFEST_PIN',
                                                 'EXPOSURE_FILE')}
        constants.update({k: getattr(formula,k) for k in ('ARMS','POLICY','BLIND','SEAL','LEDGER','RESULT')},
                         ORIGINAL_BLIND_REF=panel.BLIND_REF, PUBLIC_REF=PUBLIC_REF, PUBLIC_SEAL=PUBLIC_SEAL,
                         MIRROR=supply.MIRROR, PRIOR_REF=supply.BLIND_REF, PRIOR_SEAL=supply.SEAL,
                         PRIOR_OFFERS=supply.OFFERS, PRIOR_LEDGER=supply.LEDGER)
        public_parser = Path(acquisition.__file__).read_text().split('\ndef package(destination):', 1)[0]
        imports = ('import subprocess,sys,zlib\nfrom functools import lru_cache\n'
                   'inputs=Path("/kaggle/input")')
        runtime = (reach.checked, reach.file_for, supply.roster, supply.identity_pin, supply.write_json,
                   bridge.old_offers, formula.verified_ledger, formula.compare_offers,
                   acquisition_key, reproduce_labels, score)
        sections = (public_parser, 'public_roster=roster', imports, common['METRIC_BOOTSTRAP'],
                    *(f'{k}={v!r}' for k,v in constants.items()),
                    functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                    *(getsource(fn) for fn in runtime),
                    f"score(inputs,Path('/kaggle/working'),{pins!r})")
        slug = SCORE_SLUG
        mounts = [PUBLIC_REF, formula.BLIND, supply.MIRROR, supply.BLIND_REF, supply.ARCHIVE, held['exposure_ref']]
        datasets, outputs = [reach.WHEEL], [formula.RESULT]
    code = '\n\n'.join(sections) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=stage == 'public', competition_sources=[],
                    dataset_sources=datasets, kernel_sources=mounts, docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.py').write_text(code)
    (output / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{OWNER}/{slug}/1', outputs=outputs, mounts=mounts,
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('public','score'))
    cli.add_argument('--output', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
