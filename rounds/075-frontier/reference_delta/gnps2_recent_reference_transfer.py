"""Measure incremental GNPS2 reference retrieval against four sealed terminal panels."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from subprocess import check_output

import gnps2_recent_reference_intake as asset
import multims2_reference_probe as reference


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
ROOT = HERE.parents[2]
REFS = ROOT / 'data/references'
SLUG = 'enveda-075-gnps2-recent-ref'
ASSET_REF = f'{asset.OWNER}/{asset.SLUG}/{asset.VERSION}'
BLIND_SEAL = 'gnps2_recent_reference_blind.json'
EVIDENCE = 'gnps2_recent_reference_opaque.json'
RESULT = 'gnps2_recent_reference_score.json'
RECOVERY_TAG = 'pre-cleanup-2026-12-01-massbank-increment'
RECOVERY_FILE = 'rounds/075-frontier/reference_delta/massbank_increment_transfer.py'
ARMS = ('real', 'shift', 'paired_real', 'paired_wrong')
TIERS = ('standard_independent', 'standard_novel_same_ion', 'all_independent', 'all_novel_same_ion')
ADD = {'[M+H]+': 1.007276466621, '[M-H]-': -1.007276466621, '[M+Na]+': 22.989220702091,
       '[M+K]+': 38.9631579064, '[M+NH4]+': 18.03382555335, '[M+HCOO]-': 44.998202851,
       '[M-H2O+H]+': -17.003288217409, '[M-2H2O+H]+': -35.013852901439,
       '[M-H-H2O]-': -19.017841150651}
POLICY = ('Three direct-source collections from the GNPS2 catalog. Freeze source-list receipts before scoring. '
          'Strict tiers use documented standards with explicitly experimental precursor; broad tiers also '
          'include stated source precursor and separate presumptive multiplex identities. Exclude near copies '
          'of receiving spectra in product and neutral-loss space, then of official train and both APEX banks. '
          'Require the same explicit adduct, normalized identity and 10 ppm + 2 mDa precursor agreement. '
          'Use six-fragment and 0.80 sqrt-intensity cosine with measured, shifted and paired other-scaffold '
          'controls. Grade unchanged-size protected tail and front interventions against exact stock.')


def blind(out, config, asset_pin):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    RDLogger.DisableLog('rdApp.*')
    path = file_for(inputs, ASSET_REF, ASSET_SEAL)
    sealed = json.loads(checked(path, asset_pin))
    if (sealed['status'] != 'sealed' or sealed['license_policy'] != LICENSING or sealed['competition_data']
            or set(sealed['sources']) != set(SOURCE)):
        raise ValueError('Source audit custody differs from pinned GNPS2 release')
    releases = json.loads(checked(path.with_name(ASSET_ROWS), sealed['row_sha256']))
    if len(releases) != sealed['accepted_rows'] or len({row['accession'] for row in releases}) != len(releases):
        raise ValueError('Missing or duplicate source spectrum IDs')
    groups, acquisitions = input_views(config)
    wrong_donors = donor_views(groups)
    receiving = defaultdict(list)
    for (cohort, mid), views in groups.items():
        for scan in views:
            receiving[scan[0]].append((cohort, mid, scan))
    identify = identity_function()
    qualified, strict = {}, set()
    actions, ceiling = defaultdict(lambda: defaultdict(list)), defaultdict(set)
    stats, libraries = Counter(), defaultdict(Counter)
    for row in releases:
        mass, ion = row['precursor'], adduct(row['adduct'])
        possible = [(cohort, mid, scan) for cohort, mid, scan in receiving.get(ion, ())
                    if mass_match(mass, scan[1])]
        if not possible:
            continue
        library = row['library']
        libraries[library]['mass_window'] += 1
        mol, key = Chem.MolFromSmiles(row['smiles']), identify(row['smiles'])
        if (key is None or mol is None or len(Chem.GetMolFrags(mol)) != 1
                or Chem.MolToInchiKey(mol)[:14] != row['raw_key'][:14]
                or not mass_match(mass, CalcExactMolWt(mol) + ADD[ion])):
            libraries[library]['conflicting_structure_or_neutral_mass'] += 1
            continue
        spec = spectrum_view(*zip(*row['peaks'], strict=True), mass)
        if spec is None:
            libraries[library]['unusable_peaks'] += 1
            continue
        if any(near_duplicate(query[2][1], spec[1]) or near_duplicate(
            (query[1] - query[2][1][0], query[2][1][1]), (mass - spec[1][0], spec[1][1]))
                for _, _, query in possible):
            libraries[library]['near_copied_query'] += 1
            continue
        accession = row['accession']
        qualified[accession] = dict(row, key=key, adduct=ion, observed_mz=mass, raw_key=row['raw_key'][:14],
                                    core=spec[1])
        if row['tier'] == 'direct_standard' and row['mass_evidence'] == 'explicit_experimental':
            strict.add(accession)
        libraries[library]['qualified'] += 1
        libraries[library]['strict'] += accession in strict
        hashed = opaque(key)
        for cohort, mid, scan in possible:
            slot = cohort, mid
            ceiling[slot].add((hashed, accession))
            query = scan[2][0]
            arms = {'real': query, 'shift': (query[0] + .073, query[1])}
            donor = wrong_donors.get((cohort, mid, scan[5]))
            if donor:
                wrong = donor[1][0]
                count = min(len(query[0]), len(wrong[0]))
                if count >= MATCH_PEAKS:
                    arms.update(paired_real=limit(query, count), paired_wrong=limit(wrong, count))
            for arm, view in arms.items():
                similarity, aligned = dot(view, spec[0])
                if similarity >= .80 and aligned >= MATCH_PEAKS:
                    actions[slot][arm].append((hashed, similarity, aligned, accession, donor[0] if donor else None))
    present, copies, _ = previous_refs(qualified, identify) if qualified else ({}, {}, {})
    for accession, row in qualified.items():
        libs = libraries[row['library']]
        libs['old_bank_same_ion'] += bool(present.get(accession))
        libs['old_bank_peak_copy'] += bool(copies.get(accession))
    gates = {
        'standard_independent': lambda accession: accession in strict and not copies.get(accession),
        'standard_novel_same_ion': lambda accession: accession in strict and not present.get(accession),
        'all_independent': lambda accession: not copies.get(accession),
        'all_novel_same_ion': lambda accession: not present.get(accession),
    }
    evidence = defaultdict(dict)
    for cohort, mid in groups:
        slot = cohort, mid
        output = {}
        for tier in TIERS:
            eligible = gates[tier]
            no_similarity = sorted({key for key, accession in ceiling[slot] if eligible(accession)})
            orders = {}
            for arm in ARMS:
                offered = sorted((item for item in actions[slot][arm] if eligible(item[3])),
                                 key=lambda item: (-item[1], -item[2], item[0], item[3]))
                unique = {}
                for item in offered:
                    unique.setdefault(item[0], item[4])
                orders[arm] = list(unique.items())[:25]
                stats[f'{cohort}/{tier}/{arm}_action_cases'] += bool(unique)
            stats[f'{cohort}/{tier}/mass_window_cases'] += bool(no_similarity)
            output[tier] = dict(ceiling=no_similarity, arms=orders)
        evidence[cohort][mid] = output
    report = dict(status='sealed', asset_ref=ASSET_REF, asset_pin=asset_pin, policy=POLICY,
                  qualified_references=len(qualified), source_counts={name: dict(v) for name, v in libraries.items()},
                  panel_search=dict(stats), usable_acquisitions=dict(acquisitions),
                  counts={name: len(rows) for name, rows in evidence.items()},
                  evidence_sha256=emit(out / EVIDENCE, evidence), labels_mounted=False, competition_submission=False)
    emit(out / BLIND_SEAL, report)
    print(json.dumps(report), flush=True)


def archived_components():
    archived = check_output(['git', 'show', f'{RECOVERY_TAG}:{RECOVERY_FILE}'], cwd=ROOT, text=True)
    return {node.name: ast.get_source_segment(archived, node) for node in ast.parse(archived).body
            if isinstance(node, ast.FunctionDef)}


def load_receipt(stub, expected, pin):
    receipt = json.loads((REFS / f'075-gnps2-recent-ref-{stub}-2026-12-01.json').read_bytes())
    if receipt['status'] != expected or receipt['aggregate_sha256'] != pin:
        raise ValueError(f'Unverified historical {stub} stage')
    return receipt


def package(out, role, pin, version=1):
    fusion = FRONTIER / 'source_rank_fusion'
    functions = run_path(str(fusion / 'real_trace_build.py'))['functions']
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    archived = archived_components()
    environment = dict(json=json, REFS=REFS)
    exec(archived['configs'], environment)
    config = environment['configs']()
    constants = {name: globals()[name] for name in ('ARMS', 'TIERS', 'POLICY', 'BLIND_SEAL', 'RESULT', 'EVIDENCE', 'ADD')}
    assets = [common['WHEEL'] + '/1']
    competition = []
    helpers = [functions(fusion / 'sim_pair_real_blind.py', ('checked', 'original_slates')),
               functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               getsource(asset.emit), archived['opaque'], archived['file_for']]
    if role == 'blind':
        intake = load_receipt('asset', 'VERIFIED_ASSET', pin)
        if intake['ref'] != ASSET_REF:
            raise ValueError('Unexpected intake job version')
        audit = ast.parse((HERE / 'zenotof_apex.py').read_text())
        pins, = (ast.literal_eval(node.value) for node in audit.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'PINS' for t in node.targets))
        config = {name: {k: v for k, v in record.items() if k in ('query', 'providers')}
                  for name, record in config.items()}
        constants.update(ASSET_REF=ASSET_REF, ASSET_SEAL=asset.ASSET_SEAL, ASSET_ROWS=asset.ASSET_ROWS,
                         LICENSING=asset.LICENSING, SOURCE=asset.SOURCE, APEX=reference.APEX, APEX_PINS=pins,
                         COMP=reference.COMP, TRAIN_PIN=reference.TRAIN_PIN, MATCH_PEAKS=reference.MATCH_PEAKS)
        helpers.extend([functions(FRONTIER / 'e180_holdout/curate.py', ('normalize', 'near_peaks', 'near_duplicate')),
                        functions(FRONTIER / 'library_support/run.py', ('dot',)),
                        *(getsource(fn) for fn in (reference.digest, reference.spectrum, reference.mass_match,
                                                    reference.previous_refs)),
                        *(archived[name] for name in ('adduct', 'spectrum_view', 'input_views', 'donor_views', 'limit')),
                        getsource(blind)])
        mounts = [ASSET_REF, *(record['query'][0] for record in config.values())]
        assets.extend(reference.APEX)
        competition = [reference.COMP]
        output = BLIND_SEAL
    else:
        b = load_receipt('blind', 'VERIFIED_BLIND', pin)
        config = {name: {k: v for k, v in record.items() if k != 'providers'} for name, record in config.items()}
        constants['BLIND_REF'] = b['ref']
        mounts = [b['ref'], *(record[k][0] for record in config.values() for k in ('stock', 'label'))]
        helpers.extend(archived[name] for name in ('grade_truth', 'scaffold_of', 'stock_ranks', 'summarize', 'grade'))
        output = RESULT
    prelude = ('from collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom io import BytesIO, StringIO\nfrom math import isfinite\n'
               'from pathlib import Path\nimport csv, json, re, subprocess, sys\n'
               'import numpy as np\nimport pyarrow.parquet as pq\ninputs=Path("/kaggle/input")')
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'],
                            '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                            *helpers, f'{role}(Path("/kaggle/working"), {config!r}, {pin!r})', '')).encode()
    slug = f'{SLUG}-{role}'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{asset.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                kernel_sources=mounts, dataset_sources=assets, competition_sources=competition)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_bytes(runtime)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=f'{asset.OWNER}/{slug}/{version}', runtime_sha256=sha256(runtime).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), observer_output=output, private=True,
                internet=False, device='CPU', kernel_sources=mounts, dataset_sources=assets,
                competition_sources=competition, truth_mounted=role == 'grade', competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('blind', 'grade'))
    parser.add_argument('--pin', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--version', type=int, default=1)
    print(json.dumps(package(**vars(parser.parse_args()))))
