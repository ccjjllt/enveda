"""Stage two complete public PubChem catalogues without any benchmark inputs."""

import argparse
import ast
import json
from pathlib import Path

from build_e217_paired_scan_cpu import pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave74-pubchem-bulk-assets'
SOURCE = Path(__file__).resolve().parents[1] / 'source_rank_fusion/los_pubchem_origin_witness.py'
NAMES = ('CID-InChI-Key.gz', 'CID-SMILES.gz')

RUNNER = r'''
out = Path('/kaggle/working')
with requests.Session() as session:
    snapshots = {name: snapshot(session, name) for name in NAMES}
    for name, metadata in snapshots.items():
        target = out / name
        recorded = dict(metadata)
        with target.open('wb') as stream:
            for block in archive_chunks(session, name, metadata, recorded):
                stream.write(block)
        if target.stat().st_size != recorded['compressed_bytes']:
            raise ValueError(f'Incomplete public asset {name}')
        snapshots[name] = recorded
        print('[pubchem-bulk-assets]', name, json.dumps(recorded), flush=True)
manifest = dict(status='MATERIALIZED', competition_inputs=False, competition_submission=False, files=snapshots)
(out / 'pubchem_bulk_assets.json').write_text(json.dumps(manifest, indent=2) + '\n')
'''


def build(out):
    source = SOURCE.read_text()
    origin = next(ast.literal_eval(node.value) for node in ast.parse(source).body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == 'BASE' for target in node.targets))
    preamble = 'from hashlib import sha256\nimport json\nfrom pathlib import Path\nimport time\nimport requests'
    helpers = pick_functions(source, ('snapshot', 'archive_chunks'))
    code = '\n'.join((preamble, f'BASE = {origin!r}\nNAMES = {NAMES!r}', helpers, RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=True,
                    enable_tpu=False, docker_image=CPU_IMAGE, dataset_sources=[], kernel_sources=[],
                    competition_sources=[])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
