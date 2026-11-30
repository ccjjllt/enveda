"""Audit CASMI42 distinct-formula reachability in the exact C34 PubChem mass stores."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import casmi2022_native_ce_stage_trace as trace
import casmi2022_v4_blind_adapter as panel
from casmi2022_v4_native_ce import checked, file_for
from los_e18057_fpnet_cache import literals
from production_v80_c34_depth_cpu_parity import ASSET, POPULARITY, POOL_SHA, PRIOR_HELPER_SHA, WHEEL
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-casmi2022-c34-formula-reachability'
RESULT = 'casmi2022_c34_formula_reachability.json'
PPM = 10.
POLICY = (
    'Detached coverage audit on the fixed CASMI 42. Reuse literal C34 and terminal candidate orders from '
    'both native acquisition archives. Inspect the original C34 tier/delta/growth storage within its '
    'original neutral ±10 ppm mass window. Count only author-eligible records matching the competition '
    'truth identity in each prefix of the original C34 distinct formula order. Distinguish terminal misses and '
    'identities outside the original source union. No model inference, ranking, or output candidate lists.'
)


def stores(inputs, pins):
    import sys

    import numpy as np
    import pyarrow.parquet as pq

    helper = file_for(inputs, POPULARITY, 'aligned_public_priors.py')
    checked(helper, PRIOR_HELPER_SHA)
    root = helper.parent
    tier, = {p.resolve().parent for p in root.rglob('pc_mass.npy') if p.parent.name == 'casmi26-pubchem-tier'}
    result = {}
    for name, directory, prefix in (('tier', tier, 'pc'), ('delta', root, 'delta_pc'), ('growth', root, 'growth_pc')):
        mass, offset, buffer = [np.load(directory / f'{prefix}_{suffix}.npy', mmap_mode='r', allow_pickle=False)
                                for suffix in ('mass', 'off', 'smiles')]
        if (mass.ndim != 1 or len(mass) == 0 or offset.shape != (len(mass) + 1,) or buffer.ndim != 1
                or int(offset[0]) != 0 or int(offset[-1]) != len(buffer)):
            raise ValueError(f'Unexpected original {name} sorted catalog layout')
        result[name] = mass, offset, buffer
    asset_slug = ASSET.split('/')[1]
    chem_path, = {p.resolve() for p in inputs.rglob('chem.py') if asset_slug in p.parts
                  and 'casmi26-v3-models' in p.parts and p.parent.name == 'casmi'}
    package = chem_path.parent
    for name, digest in pins['chemistry'].items():
        checked(package / name, digest)
    sys.path.insert(0, str(package.parent))
    from casmi import chem

    pool, = {p.resolve() for p in inputs.rglob('pool_meta.parquet') if asset_slug in p.parts
             and 'casmi26-v2-pool' in p.parts}
    if file_sha(pool) != POOL_SHA:
        raise ValueError('The original C34 main-library exclusion pool differs')
    keys = set(pq.read_table(pool, columns=['key'])['key'].to_pylist())
    return result, chem.score_key, keys


def file_sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def window_rows(arrays, target):
    import numpy as np

    width = target * PPM * 1e-6
    for name, (mass, offset, buffer) in arrays.items():
        lo = int(np.searchsorted(mass, target - width, 'left'))
        hi = int(np.searchsorted(mass, target + width, 'right'))
        if lo >= hi:
            continue
        starts = offset[lo:hi + 1]
        first = int(starts[0])
        raw = bytes(buffer[first:int(starts[-1])])
        for a, b in zip(starts[:-1], starts[1:], strict=True):
            yield name, raw[int(a) - first:int(b) - first].decode('ascii')


def distinct_formulas(candidates, depth):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    formulas = {}
    for candidate in candidates:
        molecule = Chem.MolFromSmiles(candidate)
        if molecule is not None:
            formula = CalcMolFormula(molecule)
            formulas.setdefault(formula, len(formulas) + 1)
            if len(formulas) == depth:
                break
    return formulas


def inspect_window(arrays, target, formulas, truth, identify, normalize, blocked, head_keys):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    offers = {rank: 0 for rank in formulas.values()}
    sightings, eligible, new = set(), set(), set()
    count = 0
    for name, literal in window_rows(arrays, target):
        count += 1
        molecule = Chem.MolFromSmiles(literal)
        rank = formulas.get(CalcMolFormula(molecule)) if molecule is not None else None
        if rank is None:
            continue
        offers[rank] += 1
        if identify(literal) != truth:
            continue
        sightings.add((rank, name))
        native = normalize(literal)
        if native and native not in blocked:
            eligible.add((rank, name))
            if native not in head_keys:
                new.add((rank, name))
    return dict(window_rows=count, formula_rows=offers, raw_truth_catalog=sorted(sightings),
                author_eligible_truth=sorted(eligible), eligible_not_c34_native=sorted(new))


def grade(inputs, out, pins):
    import csv
    from io import StringIO
    from math import isfinite
    from time import monotonic

    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula, CalcExactMolWt

    began = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise RuntimeError('Coverage requires the pinned Kaggle competition identity runtime')
    RDLogger.DisableLog('rdApp.*')
    exposure_file = file_for(inputs, pins['exposure_ref'], EXPOSURE_FILE)
    exposure = json.loads(checked(exposure_file, pins['exposure']))
    held = json.loads(checked(exposure_file.with_name(exposure['eligible_ids']['file']), pins['eligible']))
    label_file = file_for(inputs, LABEL_REF, LABEL_FILE)
    manifest = json.loads(checked(label_file.with_name(LABEL_MANIFEST), LABEL_MANIFEST_PIN))
    labels = {r['molecule_id']: r['truth_smiles'] for r in csv.DictReader(StringIO(checked(label_file, LABEL_PIN).decode()))}
    previous_file = file_for(inputs, pins['stage_grade_ref'], STAGE_ROWS)
    previous = {r['molecule_id']: r for r in csv.DictReader(StringIO(checked(previous_file, pins['stage_rows']).decode()))}
    if (exposure['status'] != 'AUDITED' or exposure['eligible_ids']['sha256'] != pins['eligible']
            or exposure['blind_roster_sha256'] != ROSTER_PIN or len(held) != 42 or set(held) != previous.keys()
            or not set(held) <= labels.keys() or len(labels) != CASES or manifest['mode'] != 'labels'
            or manifest['cohort_roster_sha256'] != ROSTER_PIN or not manifest['labels_exported']):
        raise ValueError('The fixed holdout or independent official comparator changed')
    identify = identity_function()
    binaries, normalize, blocked = stores(inputs, pins)
    rows = {mid: {} for mid in held}
    for arm, config in pins['arms'].items():
        c34_file = file_for(inputs, config['ref'], 'pc_lists.json')
        sealed = json.loads(checked(c34_file.with_name(BLIND_SEAL), config['seal']))
        pool = json.loads(checked(c34_file, config['pc']))
        raw_order = checked(c34_file.with_name('casmi2022_v4.csv'), config['terminal']).decode()
        terminal = {r['molecule_id']: r['smiles'].split(';') for r in csv.DictReader(StringIO(raw_order))}
        if (sealed['status'] != 'sealed' or sealed['no_labels'] is not True or sealed['cases'] != CASES
                or sealed['roster_sha256'] != ROSTER_PIN or sealed['hashes']['casmi2022_v4.csv'] != config['terminal']
                or not pool.keys() == terminal.keys() == labels.keys()):
            raise ValueError(f'The exact parent archive or roster differs for {arm}')
        for mid in held:
            literal = labels[mid]
            truth = identify(literal)
            molecule = Chem.MolFromSmiles(literal)
            source = pool[mid]
            pc, native = source['pc'], source['pc_keys']
            candidate_keys = list(map(identify, pc))
            final_keys = list(map(identify, terminal[mid]))
            if not truth or molecule is None or len(pc) != len(native) or not 1 <= len(final_keys) <= 25:
                raise ValueError('The independent metric or archived slates failed to align')
            pc_rank = next((i for i, key in enumerate(candidate_keys, 1) if key == truth), 0)
            final_rank = next((i for i, key in enumerate(final_keys, 1) if key == truth), 0)
            if (pc_rank, final_rank) != tuple(int(previous[mid][f'{arm}_{k}']) for k in ('c34_pubchem', 'v4')):
                raise ValueError(f'Frozen {arm} C34 and terminal ranks do not reproduce')
            evident = previous[mid][f'{arm}_source_union_present'] == 'True'
            target = float(source['target'])
            proposals = distinct_formulas(pc, pins['formula_depth'])
            valid_target = isfinite(target) and target > 0
            observed_error = 1e6 * (CalcExactMolWt(molecule) - target) / target if valid_target else None
            record = dict(c34_rank=pc_rank, terminal_rank=final_rank, source_union=evident,
                          available_formulas=len(proposals), raw_truth_formula_rank=proposals.get(CalcMolFormula(molecule)),
                          raw_truth_error_ppm=observed_error, searched=not final_rank and bool(proposals) and valid_target,
                          window_rows=0, formula_rows={}, raw_truth_catalog=[], author_eligible_truth=[],
                          eligible_not_c34_native=[])
            if record['searched']:
                record.update(inspect_window(binaries, target, proposals, truth, identify, normalize, blocked, set(native)))
            rows[mid][arm] = record
    summary = {}
    for arm in pins['arms']:
        cases = [v[arm] for v in rows.values()]
        misses = [r for r in cases if not r['terminal_rank']]
        prefixes = {}
        for depth in range(1, pins['formula_depth'] + 1):
            eligible = [r for r in misses if any(rank <= depth for rank, _ in r['author_eligible_truth'])]
            added = [r for r in eligible if not r['c34_rank']
                     and any(rank <= depth for rank, _ in r['eligible_not_c34_native'])]
            prefixes[depth] = dict(
                misses_with_raw_formula_match=sum(0 < (r['raw_truth_formula_rank'] or 0) <= depth for r in misses),
                raw_formula_rows=sum(count for r in misses for rank, count in r['formula_rows'].items() if rank <= depth),
                misses_with_author_eligible_truth=len(eligible), misses_new_for_c34=len(added),
                misses_new_for_original_source_union=sum(not r['source_union'] for r in added),
            )
        summary[arm] = dict(cases=len(cases), terminal_misses=len(misses), original_c34_hits=sum(bool(r['c34_rank']) for r in cases),
                            original_source_union_hits=sum(r['source_union'] for r in cases),
                            misses_with_raw_mass_within_10ppm=sum(r['raw_truth_error_ppm'] is not None
                                and abs(r['raw_truth_error_ppm']) <= PPM for r in misses),
                            misses_searched=sum(r['searched'] for r in misses),
                            window_rows_searched=sum(r['window_rows'] for r in misses),
                            distinct_formula_prefixes=prefixes)
    report = dict(status='audited', refs=pins, scope=POLICY, summary=summary, rows=rows,
                  competition_submission=False, new_model_requests=0, elapsed_s=monotonic() - began)
    (out / RESULT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary), flush=True)


def build(out):
    receipt = json.loads((REFS / '075-casmi2022-v4-acquisition-stages-2026-11-30.json').read_bytes())
    if receipt['status'] != 'VERIFIED' or receipt['result']['official_v4_reproduced'] is not True:
        raise ValueError('The paired official stage comparison is not verified')
    existing = trace.input_pins()
    sources = receipt['prediction']['sources']
    arms = {name: dict(ref=row['source_ref'], seal=existing[name]['seal'], pc=row['files']['pc_lists.json'],
                      terminal=row['files']['casmi2022_v4.csv']) for name, row in sources.items()}
    if any(arms[name]['ref'] != existing[name]['ref'] for name in arms):
        raise ValueError('The original paired archive refs differ')
    chemistry = literals((HERE.parent / 'virtual_np/score.py').read_text(), 'V3_HASHES')['V3_HASHES']
    pins = dict(formula_depth=3, arms=arms, exposure_ref=existing['exposure_ref'], exposure=existing['exposure'], eligible=existing['eligible'],
                stage_grade_ref=receipt['grade_ref'], stage_rows=receipt['result']['rows_sha256'], chemistry=chemistry)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('ASSET', 'POPULARITY', 'POOL_SHA', 'PRIOR_HELPER_SHA', 'PPM', 'RESULT', 'POLICY')}
    constants.update({k: getattr(panel, k) for k in ('LABEL_REF', 'LABEL_MANIFEST', 'LABEL_MANIFEST_PIN', 'LABEL_FILE',
                                                     'LABEL_PIN', 'EXPOSURE_FILE', 'ROSTER_PIN', 'CASES', 'BLIND_SEAL')})
    constants['STAGE_ROWS'] = trace.ROWS
    source = '\n\n'.join((
        'from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import file_digest,sha256\n'
        'import json,subprocess,sys\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(fn) for fn in (checked, file_for, file_sha, stores, window_rows, distinct_formulas, inspect_window, grade)),
        f'grade(inputs,out,{pins!r})\n',
    ))
    compile(source, SLUG, 'exec')
    refs = [*(arm['ref'] for arm in arms.values()), pins['stage_grade_ref'], pins['exposure_ref'], panel.LABEL_REF]
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=refs,
                dataset_sources=[ASSET, POPULARITY, WHEEL], competition_sources=[], docker_image=common['IMAGE'])
    metadata = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(metadata)
    return dict(ref=f'{OWNER}/{SLUG}/2', mounts=refs, candidates=meta['dataset_sources'], pins=pins, output=RESULT,
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(metadata.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out)))
