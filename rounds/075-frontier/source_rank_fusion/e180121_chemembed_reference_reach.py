"""Measure exact E180121 candidate reach of the published ChemEmbed index."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_public_grade as reference_grade
import e180121_v80_public_truth_proof as proof
import e180121_v80_split_acquisition as original
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = original.OWNER
ASSET_REF = f'{OWNER}/enveda-075-chemembed-public-assets/1'
ASSET_SEAL = 'chemembed_public_assets_seal.json'
INDEX = 'chemembed_reference_mol2vec_300d_520k.parquet'
INDEX_SHA = '41a88ef1c84e3f0bec2babfb6cac8941ae4fc37168622a94676a3e9c6c753df0'
INDEX_ROWS = 520083
PROTON = 1.007276466621
SLUG = 'enveda-075-e180121-chemembed-reference-reach'
REPORT = 'e180121_chemembed_reference_reach.json'
REACH_POLICY = (
    'Evaluate the published ChemEmbed v1.0.1 reference catalog on all 121 frozen E180121 protonated queries. '
    'For each query use the median acquired precursor and retain catalog structures within 10 ppm of their '
    'RDKit-recomputed protonated exact mass. Grade canonical truth separately against exact terminal stock '
    'and C41 PubChem leads. Compare with the first and first five absent-from-stock structures sorted by '
    'mass error. A catalog hit is an oracle reach count before any spectrum-model scoring. Export aggregates only.'
)


def catalog(index_root):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(checked(index_root / INDEX, INDEX_SHA))
    fields = ['smile', 'Precursormz', 'inchikey']
    if table.metadata.num_rows != INDEX_ROWS or not set(fields) <= set(table.schema_arrow.names):
        raise ValueError('Unexpected public ChemEmbed table')
    data = table.read(columns=fields)
    rows = [(float(mass), literal) for mass, literal in zip(
        data['Precursormz'].to_pylist(), data['smile'].to_pylist(), strict=True)
        if mass is not None and isfinite(mass) and mass > 0 and isinstance(literal, str) and literal]
    rows.sort()
    raw_keys = {key[:14] for key in data['inchikey'].to_pylist() if isinstance(key, str) and len(key) >= 14}
    return [mass for mass, _ in rows], rows, raw_keys


def window(index, masses, precursor, identify):
    from rdkit.Chem import rdMolDescriptors

    radius = precursor * 1e-5
    padding = .001
    lo = bisect_left(masses, precursor - radius - padding)
    hi = bisect_right(masses, precursor + radius + padding)
    candidates = {}
    for _, literal in index[lo:hi]:
        key = identify(literal)
        if key is None:
            continue
        molecule = Chem.MolFromSmiles(literal)
        if molecule is None or len(Chem.GetMolFrags(molecule)) != 1 or Chem.GetFormalCharge(molecule):
            continue
        error = abs(rdMolDescriptors.CalcExactMolWt(molecule) + PROTON - precursor)
        if error <= radius:
            candidates[key] = min(error, candidates.get(key, float('inf')))
    return [key for key, _ in sorted(candidates.items(), key=lambda item: (item[1], item[0]))]


def run(asset_pin):
    asset_path = checked(mounted(inputs, ASSET_REF, ASSET_SEAL), asset_pin)
    asset = json.loads(asset_path.read_bytes())
    if asset['status'] != 'sealed' or asset['competition_submission'] is not False:
        raise ValueError('The public-only source asset was not sealed')
    query = read_acquisitions(inputs, CONFIG['bridge'], CONFIG['bridge_pin'])
    truth, binding, truth_pin = read_public_assignment(inputs, CONFIG['bridge'], CONFIG['bridge_pin'],
                                                       TRUTH['compact_ref'], TRUTH['compact_sha256'])
    if (truth_pin != TRUTH_SHA or binding['exact_compact_scan_bindings'] != SCANS
            or binding['ambiguous_scan_signatures'] != 0):
        raise ValueError('Independent E180121 identity proof failed')
    directory, pins = archive_manifest(inputs, CONFIG)
    stock = original_slates(checked(directory / 'koushik_stock.csv', pins['koushik_stock.csv']).read_bytes())
    early = json.loads(checked(directory / CONFIG['early'], pins[CONFIG['early']]).read_bytes())['pubchem']
    action = 'pc_guard_blind_actions.json'
    actions = json.loads(checked(directory / action, pins[action]).read_bytes())
    if not (query.keys() == truth.keys() == stock.keys() == actions.keys() and truth.keys() <= early.keys()):
        raise ValueError('Archive and scoring rosters differ')
    masses, index, raw_keys = catalog(asset_path.parent)
    locate = identity_function()
    counts = Counter()
    widths, reciprocals = [], []
    for mid, acquisitions in sorted(query.items()):
        identities = list(map(locate, stock[mid]))
        answer = truth[mid]['identity']
        in_stock = answer in identities
        in_early = answer in set(map(locate, early[mid]['pc']))
        guarded = actions[mid]['guarded_no_apex_weak'] is True
        precursor = median(scan['precursor_mz'] for scan in acquisitions)
        candidates = window(index, masses, precursor, locate)
        outsider = [key for key in candidates if key not in identities]
        available = answer in candidates
        widths.append(len(candidates))
        counts.update(stock_hit=in_stock, any_catalog_hit=available, stock_misses=not in_stock,
                      raw_connectivity_misses=not in_stock and truth[mid]['raw_connectivity'] in raw_keys,
                      guarded_misses=not in_stock and guarded, reachable_misses=not in_stock and available,
                      reachable_guarded_misses=not in_stock and available and guarded,
                      reachable_misses_absent_c41=not in_stock and not in_early and available,
                      mass_only_top1_misses=not in_stock and answer in outsider[:1],
                      mass_only_top5_misses=not in_stock and answer in outsider[:5])
        reciprocals.append(1.0 / (identities.index(answer) + 1) if in_stock else 0.)
    mrr = fsum(reciprocals) / CASES
    if counts['stock_misses'] != 15 or not isclose(mrr, .6984893813041602, rel_tol=0, abs_tol=1e-12):
        raise ValueError('Original independent terminal ranks were not reproduced')
    result = dict(status='scored', competition_submission=False, policy=REACH_POLICY, cases=CASES,
                  scans=SCANS, stock_misses=counts['stock_misses'], original_rank_parity=CASES,
                  stock_mrr25=mrr, counts=dict(counts), index_rows=INDEX_ROWS, valid_index_rows=len(index),
                  index_sha256=INDEX_SHA, median_window_candidates=median(widths),
                  guarded_rank6_oracle_increment=counts['reachable_guarded_misses'] / (6 * CASES),
                  asset_seal_sha256=asset_pin, roster_truth_sha256=truth_pin,
                  labels_exported=False, individual_rows_exported=False, model_requests=0)
    (out / REPORT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(out, asset_pin):
    if not re.fullmatch('[a-f0-9]{64}', asset_pin):
        raise ValueError('A completed ChemEmbed asset seal is required')
    config = original.frozen_config()
    pins = reference_grade.verified_truth()
    shared = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(CONFIG=config, NATIVE_FILES=original.NATIVE_FILES,
                     ASSET_REF=ASSET_REF, ASSET_SEAL=ASSET_SEAL, INDEX=INDEX,
                     INDEX_SHA=INDEX_SHA, INDEX_ROWS=INDEX_ROWS, PROTON=PROTON, REPORT=REPORT,
                     TRUTH=pins, TRUTH_SHA=reference_grade.TRUTH_SHA, REACH_POLICY=REACH_POLICY)
    source = '\n\n'.join((
        *proof.proof_runtime(shared, 'public'),
        'import csv,re\nfrom io import StringIO\nfrom math import fsum,isclose,isfinite\n'
        'from bisect import bisect_left,bisect_right\nfrom statistics import median\nout=Path("/kaggle/working")',
        original.declarations(constants),
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'original_slates')),
        *map(getsource, (original.archive_manifest, catalog, window, run)),
        f'run({asset_pin!r})',
    )) + '\n'
    compile(source, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[ASSET_REF, config['bridge'], config['archive']],
                dataset_sources=[shared['WHEEL'] + '/1', pins['compact_ref']], docker_image=shared['IMAGE'])
    return write_package(out, meta, source.encode(), dict(outputs=[REPORT], labels_mounted=True, timeout_seconds=1200))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('grade',))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--asset-pin', required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.asset_pin), ensure_ascii=False))
