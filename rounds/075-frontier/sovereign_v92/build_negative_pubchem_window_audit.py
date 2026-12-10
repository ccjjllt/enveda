"""Locate the newly recovered Wave-18 truth structures relative to a 10 ppm window."""

import argparse
import json
from pathlib import Path

from build_e217_paired_scan_cpu import HERE, RUNNER as PAIR_RUNNER, pick_functions
from build_negative_ion_odds_cpu import PANEL, RUNNER as ODDS_RUNNER, WIDE_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave21-negative-pubchem-window-cpu'
FROZEN_SOURCE = f'zhuating/{WIDE_SLUG}/1'
FROZEN_SHA = '9afca2764099535954e9f39eed38537cb27b9fa1423addc1aa29eef52d5e88be'

RUNNER = '''
from collections import Counter

frozen_path = find_file(FROZEN_MOUNT, 'negative_ion_odds_frozen.json')
raw = frozen_path.read_bytes()
assert hashlib.sha256(raw).hexdigest() == FROZEN_SHA
rows = json.loads(raw)
assert len(rows) == 47 and all(row['pure_negative'] for row in rows)
panels = pd.read_parquet(find_file(PANEL_MOUNT, 'pipeline_queries.parquet'),
                         columns=['molecule_id', 'precursor_mz', 'adduct'])
labels = pd.read_parquet(find_file(PANEL_MOUNT, 'labels.parquet')).set_index('molecule_id',
                                                                            verify_integrity=True)
query_masses = {}
for mid, group in panels.groupby('molecule_id', sort=False):
    selected = [neutral_mass_from_adduct(p, a) for p, a in zip(group.precursor_mz, group.adduct)
                if canon_adduct(a) in VERIFIED_NEG_PHYSCHEM_WEIGHTS]
    query_masses[str(mid)] = float(np.median([mass for mass in selected if mass is not None]))

summary = defaultdict(Counter)
for row in rows:
    label = labels.loc[row['mid']]
    key, _ = official_digest_and_scaf(label.truth_smiles)
    parent = query_masses[row['mid']]
    assert math.isfinite(parent) and parent > 0
    ppm = abs(ExactMolWt(Chem.MolFromSmiles(label.truth_smiles)) - parent) / parent * 1e6
    band = 'within_10ppm' if ppm <= 10 else '10_to_15ppm' if ppm <= 15 else 'beyond_15ppm'
    group = ('compact' if key in row['compact_pool']
             else 'pubchem_added' if key in row['pool'] else 'unrecovered')
    bucket = summary[group]
    bucket['n'] += 1
    bucket[band] += 1
    bucket['unseen_scaffold'] += int(label.scaffold_tier == 'generic_absent_in_enveda')
    stock = row['arms']['stock']
    rank = stock.index(key) + 1 if key in stock else 0
    bucket[f'{band}_stock_top5'] += int(0 < rank <= 5)
    bucket[f'{band}_stock_top25'] += int(0 < rank <= 25)

assert sum(summary[group]['n'] for group in ('compact', 'pubchem_added')) == 32
assert summary['compact']['n'] == 7
report = dict(status='SCORED', competition_submission=False, frozen_sha256=FROZEN_SHA,
              n=len(rows), reference_window_ppm=10, wide_window_ppm=15,
              method='Absolute truth mass error from the Wave-18 measured neutral mass estimator',
              scope='Window geometry; production C34 filtering and ranks are not replayed',
              groups={group: dict(counts) for group, counts in summary.items()},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'negative_pubchem_window_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[negative-window]', json.dumps(report), flush=True)
'''


def build(out):
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',))))
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    ion_module = (HERE.parent / 'multi_adduct' / 'production_multi_adduct_interface.py').read_text()
    preamble += '\nexec(ION_MODULE, globals())\n'
    settings = dict(HELPERS=helpers, ION_MODULE=ion_module, FROZEN_MOUNT=FROZEN_SOURCE.split('/')[1],
                    FROZEN_SHA=FROZEN_SHA, PANEL_MOUNT=PANEL.split('/')[1])
    entry = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + RUNNER
    compile(entry, SLUG, 'exec')
    compile(ion_module, 'production_multi_adduct_interface.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1'], kernel_sources=[PANEL, FROZEN_SOURCE])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    build(parser.parse_args().out)
