"""Package the blinded Enveda-180 input and reference isolation for Sanpier v1."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from build_e217_paired_scan_cpu import PANEL_SOURCES, RUNNER as PAIR_RUNNER, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave150-mass-spectra-held-input'
COMPACT = 'aryanawasthiteykik/casmi26-e180-not-in-train/2'
INDEX = 'dmitriigluzdov/casmi26-natural-product-panel-benchmark'
INDEX_SHA = '7c16c4968a15956e94eba58e3ff94d4a6c2f6899b10a2f2824047601a46bd6c8'


RUNNER = '''
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
wheel, = (path for path in INPUT.rglob('rdkit-2026.3.3-*.whl') if tag in path.name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)], check=True)
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

assert rdkit.__version__ == '2026.03.3'
RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
exec(HELPERS, globals())


def file_digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def alias(panel, identifier):
    payload = f'enveda-075-0531-held-v1:{panel}:{identifier}'.encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def structure(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    assert mol is not None
    Chem.RemoveStereochemistry(mol)
    mol = _TAUT.Canonicalize(mol)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    generic = MurckoScaffold.MakeScaffoldGeneric(core)
    return Chem.MolToInchiKey(mol)[:14], Chem.MolToSmiles(generic)


raw, = {p.resolve() for p in INPUT.rglob('train.parquet')
        if p.parent.name.lower() == 'enveda-casmi26-molecule-id-mass-spectra'}
comp = raw.parent
schema = pq.ParquetFile(comp / 'test.parquet').schema_arrow
queries, wanted = [], set()
sizes = Counter()
for panel, mount in PANEL_MOUNTS.items():
    query = pd.read_parquet(find_file(mount, 'effective_query_spectra.parquet'))
    query = query.loc[:, schema.names].copy()
    signatures = query.apply(lambda r: peak_signature(r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities), axis=1)
    assert signatures.notna().all()
    wanted.update(signatures)
    query['peak_signature'] = signatures
    query['molecule_id'] = query.molecule_id.map(lambda mid: alias(panel, str(mid)))
    query['spectrum_id'] = query.spectrum_id.map(lambda sid: alias(panel + ':scan', str(sid)))
    sizes[panel] = query.molecule_id.nunique()
    queries.append(query)
assert sizes == {'e180121': 121, 'e18096': 96}
query = pd.concat(queries, ignore_index=True)
assert query.molecule_id.nunique() == 217 and query.spectrum_id.is_unique

compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
matches = {}
cols = ['adduct', 'mode', 'precursor_mz', 'mzs', 'intensities', 'smiles']
for batch in pq.ParquetFile(compact).iter_batches(batch_size=8192, columns=cols):
    for adduct, mode, precursor, mz, intensity, smi in zip(*(c.to_pylist() for c in batch.columns)):
        if adduct == '[M+H]+' and mode == 'positive':
            pin = peak_signature(precursor, mz, intensity)
            if pin in wanted:
                matches.setdefault(pin, set()).add(structure(smi))

blocked = set()
for _, series in query.groupby('molecule_id').peak_signature:
    consensus = set.intersection(*(matches.get(pin, set()) for pin in series))
    assert len(consensus) == 1
    blocked.update(consensus)
assert blocked
mask = dict(keys=sorted({hashlib.sha256(key.encode()).hexdigest() for key, _ in blocked}),
            scaffolds=sorted({hashlib.sha256(scaf.encode()).hexdigest() for _, scaf in blocked if scaf}),
            sources=['enveda180'], block_acyclic=any(not scaf for _, scaf in blocked))
(OUT / 'mask.json').write_text(json.dumps(mask, separators=(',', ':')))
pq.write_table(pa.Table.from_pandas(query[schema.names], schema=schema, preserve_index=False), OUT / 'test.parquet')
pd.DataFrame({'molecule_id': sorted(query.molecule_id.unique()), 'smiles': 'CCO'}).to_csv(
    OUT / 'sample_submission.csv', index=False)

index = find_file('casmi26-natural-product-panel-benchmark', 'structures.parquet')
assert file_digest(index) == INDEX_SHA
reference_scope = {}
exec(REFERENCE_MASK, reference_scope)
counts = reference_scope['filter_train'](comp / 'train.parquet', index)
assert counts['source'] > 0 and 0 < counts['retained'] < counts['total']
outputs = ('test.parquet', 'sample_submission.csv', 'train.parquet', 'mask.json',
           'blocked_raw.json', 'blocked_scorer.json')
report = dict(status='BLINDED_REFERENCE_INPUT', cases_by_panel=sizes, scans=len(query),
              held_keys=len(mask['keys']), held_scaffolds=len(mask['scaffolds']),
              source_patterns=mask['sources'], block_acyclic=mask['block_acyclic'], dataset=COMPACT,
              panel_sources=PANEL_SOURCES, structure_index_sha256=INDEX_SHA, counts=counts,
              outputs={name: file_digest(OUT / name) for name in outputs})
(OUT / 'held_input_receipt.json').write_text(json.dumps(report, indent=2) + '\\n')
print(json.dumps(report), flush=True)
'''


def build(out, owner):
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(PHASE6A_RUNNER, ('peak_signature',))))
    mask = (Path(__file__).resolve().parents[1] / 'four_arm/baseline/reference_mask.py').read_text()
    definitions = dict(HELPERS=helpers, INDEX_SHA=INDEX_SHA, COMPACT=COMPACT, PANEL_SOURCES=PANEL_SOURCES,
                       PANEL_MOUNTS={p: ref.split('/')[1] for p, ref in PANEL_SOURCES.items()},
                       REFERENCE_MASK=mask.replace("Path('/tmp/four_arm_comp')", "Path('/kaggle/working')"))
    source = ''.join(f'{name} = {value!r}\n' for name, value in definitions.items()) + RUNNER
    compile(source, SLUG, 'exec')
    compile(helpers, 'held_query_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, docker_image=CPU_IMAGE,
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                dataset_sources=['metric/rdkit-2026-3-3-wheel/1', COMPACT, INDEX],
                kernel_sources=list(PANEL_SOURCES.values()))
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(source.encode()).hexdigest(), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--owner', choices=('zhuating', 'qingyu1232'), default='zhuating')
    build(**vars(parser.parse_args()))
