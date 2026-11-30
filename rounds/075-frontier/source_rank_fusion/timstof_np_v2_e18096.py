"""Qualify and blindly replay the fixed Step B v2 C41 arm on the old, separate E18096 archives."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions
from timstof_np_e180121 import matching_donors
from timstof_np_v2_e180121 import ASSET, ASSET_PINS, load_scorer, spectrum_tensors


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
SLUG = 'enveda-075-timstof-np-v2-e18096'
STEM = 'timstof_np_v2_e18096'
PANEL = 'jiyujia/enveda-075b-e180-d3-fresh-panel/1'
C41 = 'jiyujia/enveda-075b-e180-d3-fresh-c41/1'
PRIOR = 'jiyujia/enveda-075-e180121-catalog-pool-score/1'
FOLDS = 'dmitriigluzdov/casmi26-natural-product-panel-benchmark/10'
COMPACT = 'aryanawasthiteykik/casmi26-e180-not-in-train/2'
PINS = {'panel': '364c51b405e4340df304b2fca7c2529e7079151b67454d0ca732416ff39da66b',
        'c41': '99aeced4e939c2fa2d0dd505bac79723491b3c22ecdb28bffbd0cf0611d9885b',
        'prior': '5bc8d3f093d28f8dd2bb24e0a545c83b081f3ab5301417d00177c2d28e17c16e',
        'folds': '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8',
        'train': '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98',
        'compact': '2d55c117a5a8caf90e2cb660881a9dd361ba6ee378c3fae50e43ed339277c50a'}
SCAN_COLUMNS = ('spectrum_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_ev',
                'ms2_mzs', 'ms2_normalized_intensities')
POLICY = ('Reuse exact archives of independent E18096, their literal C34 first neutral formula and C41 candidate order. '
          'Require identity and raw connectivity disjointness from E180121 and the full official train. '
          'Keep original rank 1 and ranks 6–25 fixed. Sort slots 2–5 sharing the first C34 formula by '
          'mean measured scan-to-candidate cosine using exact Step B v2 SWA. Ties use original order. '
          'Wrong controls transplant peak lists from matched measured acquisitions only. '
          'No tuning, candidate expansion, full-slate sorting or competition submission.')


def load_partition(include_provenance=False):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdMolDescriptors

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Eligibility requires the official identity runtime')
    RDLogger.DisableLog('rdApp.*')
    panel = mounted(PANEL.split('/')[1], 'e180_fresh_d3_panel_summary.json')
    panel_summary = checked(panel, PINS['panel'])
    archive = mounted(C41.split('/')[1], 'e180_fresh_d3_c41_summary.json')
    archived = checked(archive, PINS['c41'])['all96']['c41']
    if (panel_summary['selected_structures'], panel_summary['selected_scans'], archived['n']) != (96, 241, 96):
        raise ValueError('Unexpected frozen E18096 population')
    labels_path = panel.with_name('e180_fresh_d3_panel.parquet')
    scans_path = panel.with_name('e180_scan_pipeline_queries_ce.parquet')
    candidates_path = archive.with_name('e180_fresh_d3_c41_locked.jsonl')
    label_rows = pq.read_table(labels_path).to_pylist()
    candidates = [json.loads(r) for r in candidates_path.read_text().splitlines()]
    scans = pq.read_table(scans_path).to_pylist()
    label_by_key, candidates_by_key = ({r['query']: r for r in rows} for rows in (label_rows, candidates))
    raw_groups = defaultdict(list)
    for r in scans:
        raw_groups[r['molecule_id']].append(r)
    if not (len(label_by_key) == len(candidates_by_key) == 96 and len(scans) == 241
            and label_by_key.keys() == candidates_by_key.keys() == raw_groups.keys()
            and len({r['spectrum_id'] for r in scans}) == len(scans)):
        raise ValueError('E18096 snapshots have different historical IDs')

    fold_panel = mounted(FOLDS.split('/')[1], 'panel.parquet')
    folds_file = fold_panel.with_name('casmi26-identity-disjoint-validation-folds') / 'structures.parquet'
    if digest(folds_file) != PINS['folds'] or json.loads(folds_file.with_name('SUMMARY.json').read_bytes())['train_sha256'] != PINS['train']:
        raise ValueError('The fixed official train identity index changed')
    folds = pq.read_table(folds_file, columns=['inchikey14', 'scorer_key', 'scaffold']).to_pydict()
    train_keys = (set(folds['inchikey14']) | set(folds['scorer_key'])) - {None, ''}
    train_scaffolds = {generic_scaffold(s) for s in set(folds['scaffold']) if s}
    if None in train_scaffolds:
        raise ValueError('The official training scaffold scope is incomplete')
    train_scaffolds.discard('')
    compact_file = mounted(COMPACT.split('/')[1], 'e180_not_in_train.parquet')
    if digest(compact_file) != PINS['compact']:
        raise ValueError('The E180 reference release changed')
    compact = pq.read_table(compact_file, columns=['smiles', 'ik14']).to_pylist()

    prior_path = mounted(PRIOR.split('/')[1], 'e180121_score_only_labels_seal.json')
    prior = checked(prior_path, PINS['prior'])
    prior_truth = checked(prior_path.with_name('e180121_score_only_labels.json'), prior['label_sha256'])
    if (prior['status'], len(prior_truth), prior['compact_sha256']) != ('sealed', 121, PINS['compact']):
        raise ValueError('The first test panel is not fully pinned')
    identify = identity_function()
    prior_keys, prior_scaffolds = set(), set()
    for r in prior_truth.values():
        prior_keys.update((r['official_identity'][0], r['raw_connectivity']))
        prior_scaffolds.add(describe(r['smiles'])[3])
    prior_scaffolds.discard('')

    @lru_cache(maxsize=4000)
    def formula(smiles):
        m = Chem.MolFromSmiles(smiles)
        return hill(rdMolDescriptors.CalcMolFormula(m)) if m is not None and Chem.GetFormalCharge(m) == 0 else None

    groups, cases, truth, stock_ranks = {}, {}, {}, []
    excluded, energies = Counter(), Counter()
    for offset, row in enumerate(sorted(label_rows, key=lambda r: r['cohort_order']), 1):
        key = row['query']
        origin = compact[row['selected_compact_row']]
        target = identify(origin['smiles'])
        profile = describe(origin['smiles'])
        if target is None or profile is None or target[0] != key or origin['ik14'] != row['raw_key']:
            raise ValueError('A fresh source identity does not match its official normalization')
        source = candidates_by_key[key]
        before = [r['smiles'] for r in source['candidates']]
        baseline = [r['smiles'] for r in source['baseline_order']]
        identities = list(map(identify, baseline))
        if not before or len(baseline) > 25 or None in identities or Counter(identities) != Counter(map(identify, before)):
            raise ValueError('Frozen C41 candidate membership changed')
        stock_ranks.append(next((i for i, item in enumerate(identities, 1) if item == target), 0))
        raw_group = raw_groups[key]
        raw_keys = {compact[r['compact_row']]['ik14'] for r in raw_group} | {row['raw_key'], key}
        if raw_keys & train_keys or raw_keys & prior_keys:
            excluded['training_or_e180121_identity'] += 1
            continue
        eligible = []
        for r in raw_group:
            ce = r['collision_energy_ev']
            text = re.sub(r'\s*eV\s*$', '', str(r['collision_energy_orig']), flags=re.I).strip('[]() ')
            literals = re.split(r'[,;\s]+', text)
            declared = {float(v) for v in literals} if all(re.fullmatch(r'\d+(?:\.\d+)?', v) for v in literals) else set()
            if (r['adduct'] != '[M+H]+' or r['ionization_mode'] != 'positive' or r['instrument_type'] != 'timsTOF'
                    or r['collision_energy_orig_units'] != 'eV' or r['collision_energy_status'] != 'exact_single_ev'
                    or len(ce) != 1 or ce[0] not in (20, 40, 60) or set(ce) != declared
                    or not isfinite(r['precursor_mz']) or r['precursor_mz'] <= 1.007276466621
                    or len(r['ms2_mzs']) < 4 or len(r['ms2_mzs']) != len(r['ms2_normalized_intensities'])):
                excluded['invalid_or_non_native_scan'] += 1
                continue
            eligible.append(r)
            energies[ce[0]] += 1
        if not eligible:
            excluded['no_valid_measured_scans'] += 1
            continue
        alias = f'E96_{offset:04d}'
        groups[alias] = []
        for index, scan in enumerate(sorted(eligible, key=lambda r: (r['collision_energy_ev'][0], r['precursor_mz'], r['spectrum_id'])), 1):
            groups[alias].append({k: scan[k] for k in SCAN_COLUMNS} | {'spectrum_id': f'{alias}_{index:02d}'})
        first = next((f for s in before if (f := formula(s)) is not None), None)
        if first is None:
            raise ValueError('Archived C34 has no neutral first formula')
        cases[alias] = dict(c41=baseline, positions=[i for i, s in enumerate(baseline) if formula(s) == first and 0 < i < 5])
        scaffold = profile[3]
        truth[alias] = dict(identity=target, scaffold=scaffold, expected_rank=stock_ranks[-1],
                            prior_scaffold_disjoint=bool(scaffold and scaffold not in prior_scaffolds),
                            train_scaffold_disjoint=bool(scaffold and scaffold not in train_scaffolds))
        if include_provenance:
            truth[alias].update(source_query=key, first_formula=first)
    rank_audit = dict(mrr25=sum(1 / r for r in stock_ranks if r) / 96, top1=sum(r == 1 for r in stock_ranks),
                      recall25=sum(r > 0 for r in stock_ranks))
    if any(abs(rank_audit[key] - archived[key]) > 1e-12 for key in rank_audit):
        raise ValueError('The metric runtime did not reproduce the original full E18096 C41 summary')
    audit = dict(excluded=dict(excluded), scan_eV=dict(energies), original_c41=rank_audit,
                 source_hashes={p.name: digest(p) for p in (labels_path, scans_path, candidates_path)},
                 prior_scaffold_disjoint=sum(r['prior_scaffold_disjoint'] for r in truth.values()),
                 both_scaffold_disjoint=sum(r['prior_scaffold_disjoint'] and r['train_scaffold_disjoint'] for r in truth.values()))
    if not truth:
        raise ValueError('No eligible independent E18096 query remains')
    return groups, cases, truth, audit


def qualify():
    groups, cases, truth, audit = load_partition()
    pin = emit(out / f'{STEM}_blind_inputs.json', dict(groups=groups, cases=cases))
    seal = dict(status='sealed', stage='qualification', policy=POLICY, pins=PINS, cases=len(truth),
                scans=sum(map(len, groups.values())), audit=audit, no_labels=True, competition_submission=False,
                output_sha256=pin)
    emit(out / f'{STEM}_qualification_seal.json', seal)
    print(json.dumps(seal), flush=True)


def protected_order(stock, positions, scores):
    if len(scores) != len(stock) or not all(isfinite(v) for v in scores):
        raise ValueError('Published scorer did not cover every candidate')
    order = list(range(len(stock)))
    for dest, source in zip(positions, sorted(positions, key=lambda i: (-scores[i], i)), strict=True):
        order[dest] = source
    return order


def predict(qualified, release_pin):
    import torch
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180_fresh_d3_panel.parquet')) \
            or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Transfer prediction requires only the anonymous qualification release')
    RDLogger.DisableLog('rdApp.*')
    qfile = mounted(qualified.split('/')[1], f'{STEM}_qualification_seal.json')
    seal = checked(qfile, release_pin)
    bundle = checked(qfile.with_name(f'{STEM}_blind_inputs.json'), seal['output_sha256'])
    groups, candidates = bundle['groups'], bundle['cases']
    if (seal['stage'], seal['policy'], seal['pins'], seal['no_labels'], seal['cases'], seal['scans']) != (
            'qualification', POLICY, PINS, True, len(groups), sum(map(len, groups.values()))):
        raise ValueError('The anonymous qualification differs from the locked scope')
    model, features, cfg, _ = load_scorer('cpu')
    donors = matching_donors(groups)
    outcomes = {}
    with torch.inference_mode():
        for key, case in candidates.items():
            stock, slots = case['c41'], case['positions']
            groups_by_arm = {'measured': groups[key]}
            donor = donors.get(key)
            if donor:
                groups_by_arm['wrong'] = [dict(row, ms2_mzs=other['ms2_mzs'],
                                               ms2_normalized_intensities=other['ms2_normalized_intensities'])
                                         for row, other in zip(groups[key], groups[donor['id']], strict=True)]
            fingerprints, ok = features.multifp_batch(stock)
            if fingerprints.shape != (len(stock), cfg['fp_bits']) or not ok.all():
                raise ValueError('The model could not fingerprint the fixed C41 slate')
            structures = model.encode_molecules(torch.as_tensor(fingerprints))
            arms = {}
            for arm, scans in groups_by_arm.items():
                valid, tensors = spectrum_tensors(scans, features, cfg['max_peaks'], 'cpu')
                if tensors is None or valid != [r['spectrum_id'] for r in scans]:
                    raise ValueError('The native model did not encode every qualified scan')
                result, _ = model.encode_spectra(*tensors)
                scores = (result @ structures.T).mean(dim=0).cpu().tolist()
                arms[arm] = dict(scores=scores, order=protected_order(stock, slots, scores))
            outcomes[key] = dict(donor=donor, arms=arms)
    pin = emit(out / f'{STEM}_predictions.json', outcomes)
    report = dict(status='sealed', stage='prediction', policy=POLICY, assets=ASSET_PINS, cases=len(outcomes),
                  scans=seal['scans'], paired=len(donors), prediction_sha256=pin, qualification_pin=release_pin,
                  qualification_sha256=seal['output_sha256'], no_labels=True, competition_submission=False)
    emit(out / f'{STEM}_prediction_seal.json', report)
    print(json.dumps(report), flush=True)


def grade(predicted, blind_pin):
    import csv

    pfile = mounted(predicted.split('/')[1], f'{STEM}_prediction_seal.json')
    seal = checked(pfile, blind_pin)
    outcomes = checked(pfile.with_name(f'{STEM}_predictions.json'), seal['prediction_sha256'])
    groups, candidates, truth, audit = load_partition()
    if (seal['stage'], seal['policy'], seal['assets'], seal['no_labels'], seal['cases'], seal['scans']) != (
            'prediction', POLICY, ASSET_PINS, True, len(truth), sum(map(len, groups.values()))) or outcomes.keys() != truth.keys():
        raise ValueError('Sealed predictions and private independent score roster differ')
    raw = json.dumps(dict(groups=groups, cases=candidates), ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
    if sha256(raw.encode()).hexdigest() != seal['qualification_sha256']:
        raise ValueError('Independent grading did not reproduce the qualification release bytes')
    identify = identity_function()
    donors = matching_donors(groups)
    rows = []
    for key, label in truth.items():
        case, outcome = candidates[key], outcomes[key]
        donor = donors.get(key)
        if set(outcome['arms']) != ({'measured', 'wrong'} if donor else {'measured'}) or outcome['donor'] != donor:
            raise ValueError('Wrong spectrum assignment changed under independent scoring')
        keys = list(map(identify, case['c41']))
        ranks = {'stock': next((i for i, item in enumerate(keys, 1) if item == label['identity']), 0), 'wrong': None}
        for arm, result in outcome['arms'].items():
            order = protected_order(case['c41'], case['positions'], result['scores'])
            if order != result['order']:
                raise ValueError('Sealed model rank is incompatible with its fixed slot permutation')
            ranks[arm] = next((i for i, slot in enumerate(order, 1) if keys[slot] == label['identity']), 0)
        if ranks['stock'] != label['expected_rank'] or any(
                (ranks['stock'] == 1, 0 < ranks['stock'] <= 5, ranks['stock'] > 0) != (r == 1, 0 < r <= 5, r > 0)
                for r in ranks.values() if r is not None):
            raise ValueError('Protected replay changed a stock invariant')
        rows.append(dict(molecule_id=key, scaffold=label['scaffold'] or key, donor=donor['id'] if donor else None,
                         gap_ppm=donor['max_gap_ppm'] if donor else None,
                         same_scaffold=bool(donor and label['scaffold'] and truth[donor['id']]['scaffold'] == label['scaffold']),
                         scaffold_disjoint_e180121=label['prior_scaffold_disjoint'],
                         scaffold_disjoint_both=label['prior_scaffold_disjoint'] and label['train_scaffold_disjoint'],
                         **ranks))
    scopes = {
        'all_eligible': rows,
        'e180121_scaffold_disjoint': [r for r in rows if r['scaffold_disjoint_e180121']],
        'train_and_e180121_scaffold_disjoint': [r for r in rows if r['scaffold_disjoint_both']],
        'paired_distinct_scaffold': [r for r in rows if r['donor'] and not r['same_scaffold']],
        'paired_distinct_scaffold_at_10ppm': [r for r in rows if r['donor'] and not r['same_scaffold'] and r['gap_ppm'] <= 10],
    }
    reports = {}
    for name, group in scopes.items():
        if not group:
            reports[name] = dict(cases=0)
            continue
        comparisons = [('measured', 'stock'), ('stock', 'stock')]
        if name.startswith('paired'):
            comparisons += [('measured', 'wrong'), ('wrong', 'stock')]
        reports[name] = dict(cases=len(group), comparisons={f'{a}_vs_{b}': summary(group, a, b) for a, b in comparisons})
    table = out / f'{STEM}_rows.csv'
    with table.open('w', newline='') as stream:
        columns = [key for key in rows[0] if key != 'scaffold']
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status='scored', blind_ref=predicted, blind_seal_sha256=blind_pin, rows_sha256=digest(table),
                  policy=POLICY, eligibility=audit, reports=reports, competition_submission=False)
    emit(out / f'{STEM}_result.json', report)
    print(json.dumps(report), flush=True)


def build(output, phase, owner, source=None, pin=None):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    wheel = common['WHEEL'] + '/1'
    label_mounts = [PANEL, C41, PRIOR]
    label_datasets = [wheel, FOLDS, COMPACT]
    if phase != 'qualify' and (not source or not re.fullmatch(r'[a-z0-9_-]+/[a-z0-9_-]+/[1-9]\d*', source)
                               or not re.fullmatch(r'[0-9a-f]{64}', pin or '')):
        raise ValueError('Prediction and score require an exact prior release and SHA-256')
    if phase == 'qualify':
        mounts, datasets, body = label_mounts, label_datasets, ['qualify()']
    elif phase == 'predict':
        mounts, datasets, body = [source, ASSET], [wheel], [f'predict({source!r}, {pin!r})']
    else:
        mounts, datasets, body = [*label_mounts, source], label_datasets, [f'grade({source!r}, {pin!r})']
    constants = ('ASSET', 'ASSET_PINS', 'STEM', 'PANEL', 'C41', 'PRIOR', 'FOLDS', 'COMPACT', 'PINS', 'SCAN_COLUMNS', 'POLICY')
    header = ('from collections import Counter, defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
              'import json, re, subprocess, sys\nfrom math import isfinite\nfrom pathlib import Path\n'
              'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")')
    utilities = [functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit', 'hill')),
                 functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',))]
    if phase != 'predict':
        utilities += ['from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                      'from rdkit.Chem.MolStandardize import rdMolStandardize\n'
                      'TAUT = rdMolStandardize.TautomerEnumerator()',
                      functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe')),
                      getsource(load_partition)]
    if phase != 'qualify':
        utilities += [getsource(matching_donors), getsource(protected_order)]
    features = {'qualify': [qualify], 'predict': [load_scorer, spectrum_tensors, predict], 'score': [grade]}
    if phase == 'score':
        utilities += [functions(HERE / 'npx_head_protection.py', ('summary',))]
    slug = f'{SLUG}-{phase}'
    code = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k} = {globals()[k]!r}' for k in constants),
                        *utilities, *map(getsource, features[phase]), *body)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=datasets, kernel_sources=mounts,
                docker_image=run_path(str(FRONTIER / 'marlin/build.py'))['IMAGE'])
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.py').write_text(code)
    (output / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], phase=phase, mounts=mounts, datasets=datasets, runtime_sha256=sha256(code.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('qualify', 'predict', 'score'), required=True)
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--source')
    parser.add_argument('--pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
