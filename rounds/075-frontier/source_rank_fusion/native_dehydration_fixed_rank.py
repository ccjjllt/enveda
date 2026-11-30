"""Benchmark frozen native-ion models on the independent PubChem width audit."""

import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
from inspect import getsource
import json
from math import fsum, isfinite
from pathlib import Path
from random import Random
from time import monotonic


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-native-dehydration-fixed-rank'
ROLE = 'validation'
SOURCE = 'enveda-180'
INSTRUMENT = 'timsTOF'
ORIGIN = 'july'
ADDUCT = '[M-H2O+H]+'
PPM = 10
BUDGET = 64
FULL_N = 23
PAIR_N = 11
WINDOW_N = 26
SCAN_N = 70
BOOTSTRAPS = 4000
MODELS = ('hplus', 'adapt_head')
VIEWS = ('real', 'zero', 'wrong', 'real_minus_zero', 'wrong_minus_zero')
ADAPTED = 'adapt_head.pt'
RESULT = 'native_dehydration_fixed_rank_result.json'
ROWS = 'native_dehydration_fixed_rank_scans.json'


def load_checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Frozen source manifest changed: {path.name}')
    return json.loads(path.read_bytes())


def load_inputs(inputs, pins):
    import pyarrow.parquet as pq

    width_path = mounted(inputs, pins['width_ref'], WIDTH_SEAL)
    width = load_checked(width_path, pins['width'])
    role_path = mounted(inputs, pins['data_ref'], DATA_SEAL)
    role = load_checked(role_path, pins['data'])
    if (width['status'] != 'sealed' or width['role'] != ROLE or width['measured_ref'] != pins['data_ref']
            or width['measured_sha256'] != pins['data'] or width['guard_sha256'] != pins['guard']
            or width['catalogue'] != pins['catalogue'] or width['catalogue_arrays'] != pins['catalogue_arrays']
            or width['queries'] != WINDOW_N or width['measured_identities'] != WINDOW_N
            or width['measured_scans'] != SCAN_N or width['ppm'] != PPM
            or width['adduct'] != ADDUCT or width['source'] != SOURCE or width['instrument'] != INSTRUMENT
            or width['model_requests'] != 0 or width['competition_submission'] is not False
            or width['width_including_known_positive'][str(BUDGET)] !=
            {'mass': WINDOW_N, 'same_formula': FULL_N, 'same_formula_with_wrong': PAIR_N}
            or role['status'] != 'sealed' or role['role'] != ROLE or role['ppm'] != PPM
            or role['models_trained'] != 0 or role['competition_submission'] is not False
            or role['outputs'] != pins['data_outputs'] or width['outputs'] != pins['width_outputs']):
        raise ValueError('Width and held spectra do not bind the same independently sealed role')
    windows = json.loads(check_file(width_path.with_name(WINDOWS), width['outputs'][WINDOWS]).read_bytes())
    negatives = pq.read_table(check_file(width_path.with_name(NEGATIVES), width['outputs'][NEGATIVES])).to_pylist()
    structures = pq.read_table(check_file(role_path.with_name(STRUCTURES), role['outputs'][STRUCTURES])).to_pylist()
    queries = pq.read_table(check_file(role_path.with_name(QUERIES), role['outputs'][QUERIES])).to_pylist()
    structures.sort(key=lambda row: row['structure_index'])
    if (len(windows) != WINDOW_N or len({row['molecule_id'] for row in windows}) != WINDOW_N
            or len(negatives) != width['candidate_rows'] or len(structures) != role['structures']
            or len(queries) != role['rows'] or len({row['parquet_row'] for row in queries}) != len(queries)
            or any(row['structure_index'] != i or row['split'] != ROLE for i, row in enumerate(structures))
            or any(row['split'] != ROLE or not 0 <= row['structure_index'] < len(structures)
                   or row['molecule_id'] != structures[row['structure_index']]['molecule_id'] for row in queries)):
        raise ValueError('Unexpected candidate or spectrum census in the immutable sources')
    return windows, negatives, structures, queries, role['supported_adducts'][ADDUCT]


def peak_signature(row):
    import numpy as np

    mz = np.asarray(row['ms2_mzs'], dtype='<f8')
    intensity = np.asarray(row['ms2_normalized_intensities'], dtype='<f8')
    order = np.lexsort((intensity, mz))
    return sha256(np.array([mz.size], dtype='<i8').tobytes() + mz[order].tobytes() + intensity[order].tobytes()).digest()


def score_plan(windows, negatives, structures, queries, shift):
    def native(row):
        return (row['acquisition_source'], row['instrument_type'], row['scan_origin'], row['adduct']) == (
            SOURCE, INSTRUMENT, ORIGIN, ADDUCT)

    def tie_key(mid, key):
        return sha256(f'dehydration-fixed-rank-v1/{mid}/{key}'.encode()).digest()

    by_case = defaultdict(list)
    same_formula = defaultdict(list)
    by_offset = {row['parquet_row']: row for row in queries}
    for row in queries:
        if native(row):
            by_case[row['molecule_id']].append(row)
    for row in negatives:
        if row['same_formula_deck']:
            same_formula[row['molecule_id']].append(row)
    if set(by_case) != {row['molecule_id'] for row in windows} or sum(map(len, by_case.values())) != SCAN_N:
        raise ValueError('Measured native single-dehydration coverage differs from the width seal')

    entries, deck_pins = [], {}
    for window in windows:
        mid = window['molecule_id']
        scans = by_case[mid]
        selected = by_offset[window['parquet_row']]
        if (selected not in scans or selected['spectrum_id'] != window['spectrum_id']
                or selected['precursor_mz'] != window['precursor_mz'] or len(scans) != window['scans']
                or sum(row['wrong_spectrum_parquet_row'] is not None for row in scans) != window['paired_wrong_scans']):
            raise ValueError(f'Physical precursor or donor coverage changed for {mid}')
        decoys = same_formula[mid]
        if len(decoys) != min(window['same_formula'], BUDGET - 1):
            raise ValueError(f'Frozen same-formula deck width differs for {mid}')
        if len(decoys) < BUDGET - 1:
            continue
        index = selected['structure_index']
        positive = structures[index]
        candidates = [(row['official_identity'], row['morgan_r2_1024'], row['neutral_da']) for row in decoys]
        candidates.append((positive['official_identity'], positive['morgan_r2_1024'], positive['neutral_exact_mass_da']))
        if (window['split_group'] != positive['split_group']
                or len({key for key, _, _ in candidates}) != BUDGET
                or any(not key or not isinstance(bits, bytes) or len(bits) != FINGERPRINT // 8
                       or not isfinite(mass) or abs(mass - window['center']) > window['tolerance'] + 1e-9
                       for key, bits, mass in candidates)
                or any(row['formula'] != positive['neutral_formula'] or not row['physical_smiles']
                       or not row['canonical_smiles'] or not row['tier'] or row['source_row'] < 0 for row in decoys)):
            raise ValueError(f'Expected one held positive and 63 distinct physical same-formula decoys at {mid}')
        candidates.sort(key=lambda item: tie_key(mid, item[0]))
        fingerprint_bytes = b''.join(bits for _, bits, _ in candidates)
        deck_pins[mid] = sha256(b''.join(tie_key(mid, key) for key, _, _ in candidates) + fingerprint_bytes).hexdigest()
        positive_slot = next(i for i, item in enumerate(candidates) if item[0] == positive['official_identity'])
        for query in scans:
            mz = query['precursor_mz']
            if query['structure_index'] != index or not isfinite(mz) or mz <= 0:
                raise ValueError(f'Malformed native scan for {mid}')
            donor = by_offset.get(query['wrong_spectrum_parquet_row'])
            ce = energy_key(query['collision_energy_ev'])
            matched_ppm = None
            if query['wrong_spectrum_parquet_row'] is not None:
                if (donor is None or not native(donor) or donor['molecule_id'] == mid
                        or structures[donor['structure_index']]['split_group'] == positive['split_group']
                        or energy_key(donor['collision_energy_ev']) != ce or peak_signature(query) == peak_signature(donor)
                        or abs(donor['precursor_mz'] - mz) > mz * PPM * 1e-6 + 1e-9):
                    raise ValueError(f'Exact held wrong-spectrum donor is not matched at {query["spectrum_id"]}')
                matched_ppm = abs(donor['precursor_mz'] - mz) / mz * 1e6
            info = dict(molecule_id=mid, spectrum_id=query['spectrum_id'], positive_slot=positive_slot + 1,
                        representative=query['spectrum_id'] == window['spectrum_id'],
                        within_10ppm=sum(abs(mass - mz + shift) <= mz * PPM * 1e-6 + 1e-9
                                        for _, _, mass in candidates),
                        donor_spectrum_id=donor['spectrum_id'] if donor else None, donor_distance_ppm=matched_ppm,
                        donor_energy_recorded=bool(ce) if donor else None,
                        positive_fingerprint_duplicates=sum(bits == positive['morgan_r2_1024']
                                                            for _, bits, _ in candidates) - 1)
            if info['representative'] and info['within_10ppm'] != BUDGET:
                raise ValueError(f'Representative spectrum no longer supports its original PubChem deck at {mid}')
            entries.append((query, donor, fingerprint_bytes, info))
    if len(deck_pins) != FULL_N or len({r['molecule_id'] for q, d, f, r in entries if d is not None}) != PAIR_N:
        raise ValueError('The 23 full-width queries or 11 paired native identities changed')
    return entries, deck_pins


def get_models(inputs, pins):
    import torch

    fit_path = mounted(inputs, pins['fit_ref'], FIT_SEAL)
    fit = load_checked(fit_path, pins['fit'])
    if (fit['status'] != 'sealed' or fit['scope'] != 'fit_only' or fit['data_ref'] != pins['fit_data_ref']
            or fit['data_sha256'] != pins['fit_data'] or fit['data_sha256'] == pins['data']
            or fit['parent_ref'] != pins['parent_ref'] or fit['parent_sha256'] != pins['parent']
            or fit['parent_train_sha256'] != pins['parent_train'] or ADDUCT not in fit['ion_map']
            or fit['competition_submission'] is not False or fit['outputs'][ADAPTED] != pins['adapted_weight']):
        raise ValueError('The head adapter did not fit the exact training-only role and frozen H+ model')
    model = network()
    model.load_state_dict(parent_state(inputs, pins['parent_ref'], pins['parent'], pins['parent_train']), strict=True)
    yield 'hplus', model.eval(), None
    model = adaptation(fit['ion_map'])
    weight_path = check_file(fit_path.with_name(ADAPTED), fit['outputs'][ADAPTED])
    model.load_state_dict(torch.load(weight_path, map_location='cpu', weights_only=True), strict=True)
    yield 'adapt_head', model.eval(), fit['ion_map'][ADDUCT]


def measure(inputs, entries, pins):
    import numpy as np
    import torch
    from torch.nn.functional import normalize

    torch.set_num_threads(4)
    records = [info for _, _, _, info in entries]
    candidates = np.frombuffer(b''.join(bits for _, _, bits, _ in entries), dtype=np.uint8)
    candidates = torch.from_numpy(np.unpackbits(candidates.reshape(len(entries), BUDGET, -1), axis=2, bitorder='little'))
    candidates = normalize(candidates.float(), dim=-1)
    real_ids, real_peaks = zip(*(binned(query) for query, _, _, _ in entries), strict=True)
    real = torch.from_numpy(np.stack(real_ids)), torch.from_numpy(np.stack(real_peaks))
    zero = tuple(torch.zeros_like(tensor) for tensor in real)
    pairs = [(i, query, donor) for i, (query, donor, _, _) in enumerate(entries) if donor is not None]
    pair_indices = [i for i, _, _ in pairs]
    wrong_ids, wrong_peaks = zip(*(binned(donor, precursor=query['precursor_mz']) for _, query, donor in pairs), strict=True)
    wrong = torch.from_numpy(np.stack(wrong_ids)), torch.from_numpy(np.stack(wrong_peaks))

    def rank(record, label, scores):
        position = record['positive_slot'] - 1
        if scores.shape != (BUDGET,) or not np.isfinite(scores).all():
            raise ValueError(f'Invalid cosine vector for {label}')
        order = sorted(range(BUDGET), key=lambda slot: (-scores[slot], slot))
        record[label] = order.index(position) + 1
        record[label + '_score_ties'] = int(np.count_nonzero(scores == scores[position])) - 1

    for arm, model, ion in get_models(inputs, pins):
        def scores(tokens, shapes):
            args = (*tokens, torch.full((len(shapes),), ion, dtype=torch.long)) if ion is not None else tokens
            logits = model(*args)
            return torch.einsum('nd,nkd->nk', normalize(logits.sigmoid(), dim=-1), shapes).numpy()

        with torch.inference_mode():
            compared_real = scores(real, candidates)
            compared_zero = scores(zero, candidates)
            compared_wrong = scores(wrong, candidates[pair_indices])
        for i, record in enumerate(records):
            rank(record, arm + '_real', compared_real[i])
            rank(record, arm + '_zero', compared_zero[i])
            rank(record, arm + '_real_minus_zero', compared_real[i] - compared_zero[i])
        for j, i in enumerate(pair_indices):
            rank(records[i], arm + '_wrong', compared_wrong[j])
            rank(records[i], arm + '_wrong_minus_zero', compared_wrong[j] - compared_zero[i])
    return records


def score_summary(rows):
    def rr(rank):
        return 1 / rank if rank <= 25 else 0.

    cases = defaultdict(list)
    for row in rows:
        cases[row['molecule_id']].append(row)

    def summary(name):
        grouped = [[row[name] for row in scans if name in row] for scans in cases.values()]
        grouped = [ranks for ranks in grouped if ranks]
        if not grouped:
            return None
        n = len(grouped)
        return dict(identities=n, scans=sum(map(len, grouped)),
                    mrr25=fsum(fsum(rr(rank) for rank in ranks) / len(ranks) for ranks in grouped) / n,
                    top1=fsum(sum(rank == 1 for rank in ranks) / len(ranks) for ranks in grouped) / n,
                    top25=fsum(sum(rank <= 25 for rank in ranks) / len(ranks) for ranks in grouped) / n)

    def contrast(new, old):
        matched = [[rr(row[new]) - rr(row[old]) for row in scans if new in row and old in row]
                   for scans in cases.values()]
        matched = [values for values in matched if values]
        if not matched:
            return None
        delta = [fsum(values) / len(values) for values in matched]
        n = len(delta)
        random = Random(20261129)
        distribution = sorted(fsum(random.choices(delta, k=n)) / n for _ in range(BOOTSTRAPS))
        trim = BOOTSTRAPS // 40
        return dict(identities=n, scans=sum(map(len, matched)), delta_mrr25=fsum(delta) / n,
                    identity_ci95=[distribution[trim], distribution[-1 - trim]])

    metrics, contrasts = {}, {}
    for model in MODELS:
        for view in VIEWS:
            name = f'{model}_{view}'
            result = summary(name)
            if result:
                metrics[name] = result
            if model == 'adapt_head':
                result = contrast(name, f'hplus_{view}')
                if result:
                    contrasts[f'{name}_vs_hplus'] = result
        for new, old in (('real', 'wrong'), ('real', 'zero'), ('wrong', 'zero'),
                         ('real_minus_zero', 'wrong_minus_zero'), ('real_minus_zero', 'real')):
            result = contrast(f'{model}_{new}', f'{model}_{old}')
            if result:
                contrasts[f'{model}_{new}_vs_{old}'] = result
    return dict(identities=len(cases), scans=len(rows), metrics=metrics, contrasts=contrasts)


def run(inputs, out, pins):
    started = monotonic()
    entries, decks = score_plan(*load_inputs(inputs, pins))
    rows = measure(inputs, entries, pins)
    paired = [row for row in rows if row['donor_spectrum_id']]
    cohorts = {'all_full_decks': rows, 'representative': [row for row in rows if row['representative']],
               'exact_scan_mass_window': [row for row in rows if row['within_10ppm'] == BUDGET],
               'paired': paired, 'paired_recorded_ce': [row for row in paired if row['donor_energy_recorded']],
               'paired_exact_scan_mass_window': [row for row in paired if row['within_10ppm'] == BUDGET]}
    out.mkdir(parents=True, exist_ok=True)
    table = out / ROWS
    table.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    result = dict(status='scored', split=ROLE, adduct=ADDUCT, cases=FULL_N, paired_cases=PAIR_N, pool_size=BUDGET,
                  positives_per_pool=1, candidate_source='Original representative-scan PubChem deck, held constant across scans and models.',
                  tie_policy='Fixed pseudonym and official-identity digest, independent of model and true slot.',
                  residual='Each candidate cosine minus its own same-model zero-spectrum cosine before ranking.',
                  scope='Known-true candidate supplied. Conditional mechanism diagnostic, not natural candidate recall or public leaderboard.',
                  sources=pins, deck_sha256=decks, models=list(MODELS), cohorts={name: score_summary(value) for name, value in cohorts.items()},
                  rows=artifact(table), seconds=round(monotonic() - started, 3), models_trained=0, competition_submission=False)
    (out / RESULT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({name: v['scans'] for name, v in result['cohorts'].items()}), flush=True)


def build(out):
    import native_candidate_objective_fit as base
    from native_candidate_objective_nonh_pairs import energy_key
    import native_nonh_pubchem_width as width
    import native_objective_nonh_fit as adapted

    widths = json.loads((REFERENCES / '075-native-dehydration-pubchem-width-2026-11-29.json').read_bytes())
    prior = json.loads((REFERENCES / '075-native-objective-nonh-2026-11-29.json').read_bytes())
    held, fitted = prior['data'][ROLE], prior['fit']
    deck, parent = widths['results'][ROLE], prior['parent']
    if (widths['status'] != prior['status'] or widths['status'] != 'VERIFIED'
            or deck['ref'] != f'{OWNER}/{width.SLUG}-{ROLE}/1'
            or held['ref'] != f'{OWNER}/{adapted.DATA_PREFIX}-{ROLE}/1'
            or fitted['ref'] != f'{OWNER}/{adapted.FIT_SLUG}/1' or parent['ref'] != adapted.PARENT_DATASET
            or held['sha256'] != deck['result']['measured_sha256']):
        raise ValueError('Only exact verified validation deck and existing frozen model receipts may be combined')
    pins = dict(width_ref=deck['ref'], width=deck['sha256'], data_ref=held['ref'], data=held['sha256'],
                guard=widths['guard_sha256'], catalogue=deck['result']['catalogue'], catalogue_arrays=deck['result']['catalogue_arrays'],
                width_outputs=deck['result']['outputs'], data_outputs=held['seal']['outputs'],
                fit_ref=fitted['ref'], fit=fitted['sha256'], fit_data_ref=prior['data']['train']['ref'],
                fit_data=prior['data']['train']['sha256'], adapted_weight=fitted['seal']['outputs'][ADAPTED],
                parent_ref=parent['ref'], parent=parent['sha256'], parent_train=parent['train_sha256'])
    own = ('ROLE', 'SOURCE', 'INSTRUMENT', 'ORIGIN', 'ADDUCT', 'PPM', 'BUDGET', 'FULL_N', 'PAIR_N', 'WINDOW_N', 'SCAN_N',
           'BOOTSTRAPS', 'MODELS', 'VIEWS', 'ADAPTED', 'RESULT', 'ROWS')
    constants = {name: globals()[name] for name in own}
    constants.update({name: getattr(base, name) for name in ('PEAKS', 'BINS', 'BIN_WIDTH', 'WIDTH', 'FINGERPRINT')})
    constants.update({name: getattr(adapted, name) for name in ('DATA_SEAL', 'STRUCTURES', 'QUERIES', 'FIT_SEAL',
                                                                'PARENT_SEAL', 'PARENT_WEIGHT', 'PARENT_TRAIN')})
    constants.update({name: getattr(width, name) for name in ('WIDTH_SEAL', 'WINDOWS', 'NEGATIVES')})
    helpers = [base.digest, base.artifact, base.mounted, base.check_file, base.binned, base.network,
               adapted.adaptation, adapted.parent_state, energy_key]
    methods = [load_checked, load_inputs, peak_signature, score_plan, get_models, measure, score_summary, run]
    imports = ('from collections import defaultdict\nfrom hashlib import file_digest, sha256\nimport json\n'
               'from math import fsum, isfinite\nfrom pathlib import Path\nfrom random import Random\nfrom time import monotonic')
    runtime = '\n\n'.join((imports, '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                          *(getsource(fn) for fn in helpers + methods),
                          f'run(Path("/kaggle/input"), Path("/kaggle/working"), {pins!r})\n'))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[pins['parent_ref']], kernel_sources=[pins[x] for x in ('width_ref', 'data_ref', 'fit_ref')],
                docker_image=base.IMAGE)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    encoded = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(encoded)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(encoded).hexdigest(), kernel_sources=meta['kernel_sources'],
                dataset_sources=meta['dataset_sources'], outputs=[RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    print(json.dumps(build(**vars(cli.parse_args()))))
