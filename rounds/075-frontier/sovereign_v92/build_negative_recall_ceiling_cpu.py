"""Audit which stage loses exact structures on the frozen negative-ion panel."""

import argparse
import ast
import json
from pathlib import Path

from build_0531_negative_rrf_replay import POOL, WIDE_PRIOR, runtime_source
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_negative_c34_complement_cpu import RUNNER as C34
from build_negative_scaffold_fusion_cpu import C34_TOP100_SHA, PANEL, PANEL_SHA, SLUG as WIDE_SLUG, WIDE_REPORT_SHA
from build_negative_ion_odds_cpu import RUNNER as POOLS
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave98-negative-recall-ceiling'

RUN = r'''
from collections import Counter


def read_sealed(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected file digest: {path.name}')
    return data


def pool_match(smiles, key, formula, parent, ppm):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or CalcMolFormula(mol) != formula:
        return False
    if abs(float(ExactMolWt(mol)) - parent) > parent * ppm * 1e-6:
        return False
    return mol_info(smiles)[0] == key


def full_window_match(parent, ppm, key, formula):
    mass, offsets, smis, _, _ = full_pool
    tolerance = parent * ppm * 1e-6
    low, high = np.searchsorted(mass, [parent-tolerance, parent+tolerance])
    for idx in range(int(low), int(high)):
        start, stop = int(offsets[idx]), int(offsets[idx+1])
        if not 1 <= stop-start <= 2400:
            continue
        literal = bytes(smis[start:stop]).decode('ascii')
        if pool_match(literal, key, formula, parent, ppm):
            return True
    return False


def audit_case(item):
    mid, parent, truth_smiles = item
    key, formula, mass = mol_info(truth_smiles)
    shift_ppm = abs(mass-parent) * 1e6 / parent
    tolerance = parent * 15e-6
    smis, _, indexed_mass, order = compact_pool
    low, high = np.searchsorted(indexed_mass, [parent-tolerance, parent+tolerance])
    compact = any(pool_match(str(smis[i]), key, formula, parent, 15) for i in order[low:high])
    candidates, raw_count = candidate_window(full_pool, parent, tolerance)
    prefiltered = any(pool_match(literal, key, formula, parent, 15) for literal, _ in candidates)
    full_15 = prefiltered or full_window_match(parent, 15, key, formula)
    full_30 = full_15 or full_window_match(parent, 30, key, formula)
    lists = stored[mid]['arms']
    if raw_count != stored[mid]['window_rows']:
        raise ValueError(f'PubChem window differs from Wave-91 at {mid}.')
    exact_c34 = c34_digests((native.get(mid) or {}).get('pc', []))
    return dict(c34_top25=key in lists['c34'], c34_deep=key in exact_c34,
                wide_top25=key in lists['wide'], compact_15ppm=compact, pubchem_prefilter_15ppm=prefiltered,
                candidate_union_15ppm=compact or prefiltered, full_pubchem_15ppm=full_15,
                full_pubchem_30ppm=full_30, ppm_error_gt15=shift_ppm > 15., ppm_error_gt30=shift_ppm > 30.)


def summarize(rows):
    return dict(n=len(rows), reached={name: sum(row[name] for row in rows) for name in rows[0]},
                lost_at_prefilter=sum(row['full_pubchem_15ppm'] and not row['candidate_union_15ppm'] for row in rows),
                lost_at_wide_ranking=sum(row['candidate_union_15ppm'] and not row['wide_top25'] for row in rows))


panel_path = find_file(PANEL_MOUNT, 'negative_scaffold_panel.json')
panel = json.loads(read_sealed(panel_path, PANEL_SHA))
pins = panel['output_sha256']
report_path = find_file(WIDE_MOUNT, 'negative_scaffold_fusion_report.json')
wide = json.loads(read_sealed(report_path, WIDE_REPORT_SHA))
orders_path = report_path.with_name('negative_scaffold_fusion_blind.json')
stored = {row['mid']: row for row in json.loads(read_sealed(orders_path, wide['predictions_sha256']))}
native = json.loads(read_sealed(report_path.with_name('native_head_c34_original.json'), C34_TOP100_SHA))
query_path = panel_path.with_name('pipeline_queries.parquet')
read_sealed(query_path, pins['pipeline_queries.parquet'])
queries = pd.read_parquet(query_path, columns=['molecule_id','adduct','precursor_mz'])
if set(queries['adduct']) != {'[M-H]-'}:
    raise ValueError('Expected only singly deprotonated spectra.')
parents = queries.groupby('molecule_id')['precursor_mz'].median() + PROTON
labels_path = panel_path.with_name('labels.parquet')
read_sealed(labels_path, pins['labels.parquet'])
labels = pd.read_parquet(labels_path, columns=['molecule_id','truth_smiles'])
if len(labels) != 35 or set(labels['molecule_id']) != set(parents.index) or set(stored) != set(parents.index):
    raise ValueError('The frozen prediction, acquisition and label rosters differ.')
work = [(row.molecule_id, float(parents[row.molecule_id]), row.truth_smiles) for row in labels.itertuples(index=False)]
compact_pool, full_pool = grab_pool(), open_pubchem()
with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1), mp_context=get_context('fork')) as pool:
    results = list(pool.map(audit_case, work))
missing = [row for row in results if not row['c34_top25']]
report = dict(status='AUDITED', competition_submission=False, predictions_modified=False,
              panel_sha256=PANEL_SHA, source_report_sha256=WIDE_REPORT_SHA,
              source_predictions_sha256=wide['predictions_sha256'], c34_original_sha256=C34_TOP100_SHA,
              all=summarize(results), c34_misses=summarize(missing), elapsed_s=round(time.monotonic()-START,3))
data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode()
(OUT/'negative_recall_ceiling_report.json').write_bytes(data)
print('[negative-recall-ceiling] complete', hashlib.sha256(data).hexdigest(), flush=True)
'''


def build(out):
    base = ast.parse(runtime_source())
    helpers = ast.literal_eval(base.body[0].value)
    adducts = Path(__file__).resolve().parents[1] / 'multi_adduct' / 'production_multi_adduct_interface.py'
    proton = next(ast.literal_eval(node.value) for node in ast.parse(adducts.read_text()).body
                  if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PROTON' for t in node.targets))
    settings = dict(HELPERS=helpers, PANEL_MOUNT=PANEL.split('/')[1], WIDE_MOUNT=WIDE_SLUG,
                    POOL_MOUNT=POOL.split('/')[1], PRIOR_MOUNT=WIDE_PRIOR.split('/')[1],
                    PANEL_SHA=PANEL_SHA, WIDE_REPORT_SHA=WIDE_REPORT_SHA, C34_TOP100_SHA=C34_TOP100_SHA,
                    PUBCHEM_CITATION_BUDGET=384, PUBCHEM_MASS_BUDGET=128, PROTON=proton)
    preamble = '\n'.join(f'{key} = {value!r}' for key, value in settings.items())
    libraries = (pick_functions(POOLS, ('grab_pool','open_pubchem','candidate_window')),
                 pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',)), pick_functions(C34, ('c34_digests',)))
    entry = '\n'.join((preamble, DEEP.split('exec(FRAGMENT_MODULE', 1)[0], *libraries, RUN))
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out/'run.py').write_text(entry)
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    competition_sources=[], dataset_sources=['metric/rdkit-2026-3-3-wheel/1', POOL, WIDE_PRIOR],
                    kernel_sources=[PANEL, f'zhuating/{WIDE_SLUG}/2'])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    build(parser.parse_args().out)
