"""Separate PubChem catalogue absence from shortlist losses on E217 misses."""

import argparse
import json
from pathlib import Path

from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_deep_fragment_budget_cpu import FEATURES_SHA, FROZEN
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, RUNNER as PAIR, pick_functions
from build_negative_ion_odds_cpu import RUNNER as ODDS, WIDE_PRIOR
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave38-missing-catalogue'

RUNNER = r'''
from collections import Counter

STAGE = 'vtchk_v90s2_e1'
PROTON = 1.007276466621


def labels(panel, compact):
    frame = pd.read_parquet(find_file(panel, 'effective_query_spectra.parquet'))
    observed, signature = {}, set()
    for mid, group in frame.groupby('molecule_id', sort=False):
        observed[str(mid)] = [peak_signature(row.precursor_mz, row.ms2_mzs, row.ms2_normalized_intensities)
                              for row in group.itertuples()]
        signature.update(observed[str(mid)])
    book = pd.read_parquet(compact, columns=['adduct', 'mode', 'precursor_mz', 'mzs', 'intensities', 'smiles'])
    known = defaultdict(dict)
    for row in book.itertuples():
        if row.adduct != '[M+H]+' or row.mode != 'positive':
            continue
        pin = peak_signature(row.precursor_mz, row.mzs, row.intensities)
        if pin in signature:
            key, scaffold = official_digest_and_scaf(row.smiles)
            known[pin][key] = (row.smiles, scaffold)
    result = {}
    for mid, slots in observed.items():
        keys = set.intersection(*(set(known.get(pin, {})) for pin in slots))
        if len(keys) != 1:
            raise ValueError(f'Unable to independently bind exact Enveda label {mid}')
        key, = keys
        text, scaffold = known[slots[0]][key]
        result[mid] = (key, text, scaffold)
    masses = defaultdict(list)
    for row in frame.itertuples():
        if row.adduct in ('[M+H]+', '[M+H]1+') and math.isfinite(row.precursor_mz) and row.precursor_mz > PROTON:
            masses[str(row.molecule_id)].append(float(row.precursor_mz) - PROTON)
    return result, masses


def window(mass_index, center, ppm):
    width = center * ppm * 1e-6
    return np.searchsorted(mass_index, [center - width, center + width])


def in_catalogue(store, digest, truth, observed):
    mass, offsets, smiles, citations, papers = store
    molecule = Chem.MolFromSmiles(truth)
    exact = ExactMolWt(molecule)
    expected_formula = CalcMolFormula(molecule)
    low, high = window(mass, exact, 20.)
    same_formula, exact_matches, unreadable = 0, [], 0
    for i in range(low, high):
        start, stop = map(int, offsets[i:i+2])
        if stop <= start:
            unreadable += 1
            continue
        try:
            literal = bytes(smiles[start:stop]).decode('ascii', errors='strict')
            candidate = Chem.MolFromSmiles(literal)
            if candidate is None:
                unreadable += 1
                continue
            if CalcMolFormula(candidate) != expected_formula:
                continue
            same_formula += 1
            if official_digest_and_scaf(literal)[0] == digest:
                exact_matches.append(i)
        except (AssertionError, ValueError, RuntimeError, UnicodeError):
            unreadable += 1
    info = dict(mass_da=exact, formula=expected_formula, exact_window_rows=int(high - low), unreadable=unreadable,
                same_formula=same_formula, target_matches=len(exact_matches), observed_ppm=None, within_10ppm=False,
                observed_window_rows=0, best_citation_rank=None, best_mass_rank=None)
    if observed:
        center = float(np.median(observed))
        info['observed_ppm'] = abs(center - exact) * 1e6 / exact
        lower, upper = window(mass, center, 10.)
        info['observed_window_rows'] = int(upper - lower)
        eligible = [i for i in exact_matches if lower <= i < upper]
        if eligible:
            info['within_10ppm'] = True
            indexes = np.arange(lower, upper)
            citation = np.nan_to_num(citations[lower:upper].astype(float)) + .5 * np.nan_to_num(papers[lower:upper].astype(float))
            distance = np.abs(mass[lower:upper].astype(float) - center)
            matches = set(eligible)
            for name, ordered in (('best_citation_rank', np.lexsort((distance, -citation))),
                                  ('best_mass_rank', np.lexsort((-citation, distance)))):
                info[name] = next(j for j, source in enumerate(indexes[ordered], 1) if source in matches)
    return info


def snapshot_presence(path, mid, digest):
    if not path.is_file():
        return None
    record = json.loads(path.read_bytes()).get(mid)
    if not isinstance(record, dict):
        return None
    matches = []
    for rank, literal in enumerate(record.get('pc', ()), 1):
        try:
            hit, _ = official_digest_and_scaf(literal)
        except (AssertionError, RuntimeError, ValueError):
            continue
        if hit == digest:
            matches.append(rank)
    return dict(n=len(record.get('pc', ())), rank=min(matches) if matches else None)


features = {(row['panel'], row['mid']): row for row in read_pin(FEATURE_MOUNT, 'deep_fragment_features.json', FEATURES_SHA)}
archive = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
pubchem = open_pubchem()
details = []
for panel, mount in PANEL_MOUNTS.items():
    truths, masses = labels(mount, compact)
    choices = archive[panel]
    if set(truths) != set(choices):
        raise ValueError('Enveda label and candidate roster mismatch')
    root = find_file(mount, 'koushik_stock.csv').parent
    for mid, entry in choices.items():
        target, text, _ = truths[mid]
        source = features[(panel, mid)]
        if target in entry['slates'][STAGE] or target in source['stock'] or target in source['outside']:
            continue
        checked = in_catalogue(pubchem, target, text, masses[mid])
        details.append(dict(panel=panel, mid=mid, **checked,
                            archived_c34=snapshot_presence(root / 'pc_lists.json', mid, target)))
    print('[missing-catalogue]', panel, len(details), flush=True)
if len(details) != 25:
    raise ValueError(f'Expected Wave-31 exact Enveda miss cohort, reproduced {len(details)}')
counts = Counter()
for case in details:
    if not case['target_matches']:
        counts['no_exact_target_within_theoretical_20ppm'] += 1
        counts['formula_but_no_target'] += case['same_formula'] > 0
    elif case['within_10ppm']:
        counts['target_in_observed_10ppm'] += 1
    else:
        counts['target_catalogued_outside_observed_10ppm'] += 1
    c34 = case['archived_c34']
    if c34 is not None:
        counts['archived_c34_available'] += 1
        counts['archived_c34_has_target'] += c34['rank'] is not None
report = dict(status='SCORED', competition_submission=False, rebase_sha256=REBASE_SHA, feature_sha256=FEATURES_SHA,
              catalogue=PRIOR, catalogue_rows=len(pubchem[0]), n=len(details), counts=dict(counts), rows=details,
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'missing_catalogue_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[missing-catalogue] final', json.dumps(dict(counts)), flush=True)
'''


def build(out):
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature'))))
    mounts = {name: ref.split('/')[1] for name, ref in PANEL_SOURCES.items()}
    conf = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FEATURE_MOUNT=FROZEN.split('/')[1], FEATURES_SHA=FEATURES_SHA,
                REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA, PRIOR=WIDE_PRIOR,
                PRIOR_MOUNT=WIDE_PRIOR.split('/')[1])
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    shared = '\n'.join((pick_functions(ATTRITION, ('read_pin',)), pick_functions(ODDS, ('open_pubchem',))))
    source = '\n'.join(f'{k} = {v!r}' for k, v in conf.items()) + '\n' + preamble + shared + '\n' + RUNNER
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2', WIDE_PRIOR],
                kernel_sources=[REBASE, FROZEN, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(source), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    build(parser.parse_args().out)
