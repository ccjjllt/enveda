"""Prepare anonymous MassBank and Pluskal queries for the same Sanpier ranking chain."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from build_0531_held_input import INDEX, INDEX_SHA, RUNNER as E217
from build_e217_paired_scan_cpu import EXTERNAL_LABELS, EXTERNAL_PANELS, RUNNER as PAIR, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave156-mass-spectra-held-external'
SIZES = {'mb110': 110, 'pluskal64': 64}
LABELS = '''
pluskal = find_file('native-head-training-roster-labels', 'native_head_training_labels.json')
massbank = find_file('external-massbank-202611', 'labels.parquet')
truths = {
    'pluskal64': {str(row['molecule_id']): row['truth_smiles'] for row in json.loads(pluskal.read_bytes())
                 if row.get('source') == 'pluskal_ms2'},
    'mb110': {str(mid): smi for mid, smi in pd.read_parquet(
        massbank, columns=['molecule_id', 'truth_smiles']).itertuples(index=False, name=None)},
}
expected = {'mb110': 110, 'pluskal64': 64}
assert {panel: len(entries) for panel, entries in truths.items()} == expected
queries, blocked = [], set()
for panel, mount in PANEL_MOUNTS.items():
    query = pd.read_parquet(find_file(mount, 'effective_query_spectra.parquet'))
    query = query.loc[:, schema.names].copy()
    query_ids = query.molecule_id.astype(str)
    assert set(query_ids) == set(truths[panel])
    blocked.update(structure(smi) for smi in truths[panel].values())
    query['molecule_id'] = query_ids.map(lambda mid: alias(panel, mid))
    query['spectrum_id'] = query.spectrum_id.map(lambda sid: alias(panel + ':scan', str(sid)))
    queries.append(query)
query = pd.concat(queries, ignore_index=True)
assert query.molecule_id.nunique() == sum(expected.values()) and query.spectrum_id.is_unique
sizes = expected
'''


def build(out):
    start = E217.index('queries, wanted =')
    end = E217.index('mask = dict(', start)
    runner = E217[:start] + LABELS + E217[end:]
    runner = runner.replace("sources=['enveda180'], block_acyclic=any(not scaf for _, scaf in blocked)",
                            "sources=['massbank', 'pluskal', 'msnlib'], block_acyclic=False")
    runner = runner.replace('dataset=COMPACT,', 'label_sources=LABEL_SOURCES,')
    ref = (Path(__file__).resolve().parents[1] / 'four_arm/baseline/reference_mask.py').read_text()
    settings = dict(HELPERS=pick_functions(PAIR, ('find_file',)), INDEX_SHA=INDEX_SHA, PANEL_SOURCES=EXTERNAL_PANELS,
                    PANEL_MOUNTS={p: src.split('/')[1] for p, src in EXTERNAL_PANELS.items()},
                    LABEL_SOURCES=EXTERNAL_LABELS,
                    REFERENCE_MASK=ref.replace("Path('/tmp/four_arm_comp')", "Path('/kaggle/working')"))
    source = ''.join(f'{k} = {v!r}\n' for k, v in settings.items()) + runner
    compile(source, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id='qingyu1232/' + SLUG, title=SLUG, language='python', kernel_type='script', code_file='run.py',
                enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True, docker_image=CPU_IMAGE,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', INDEX],
                kernel_sources=[*EXTERNAL_PANELS.values(), *EXTERNAL_LABELS])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(source.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(**vars(parser.parse_args()))
