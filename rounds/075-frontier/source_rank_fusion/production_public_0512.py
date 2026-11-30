"""Package the exact published Ishan 0.512 notebook with versioned inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from pluskal_v80_acquisition_archive import write_package


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
PUBLIC_REF = 'ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence/1'
PUBLIC_SHA256 = '13b9660a2acce12c39f34fe5b84bed6d6d7ec5d88805343ed4572a165bc1f897'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
SLUG = 'enveda-075-public-0512-parent-spectrum'
BASELINE = '075-v80-archived-pooled-head-production-live-2026-11-30.json'
PARENT_IDS = 'ishankarnick/casmi26-vtpid/1'


def versioned_inputs(public, pinned):
    if (pinned['author_ref'] != PUBLIC_REF or not pinned['dataset_sources'] or not pinned['kernel_sources']
            or any(re.fullmatch(r'[a-z0-9-]+/[a-z0-9-]+/[1-9][0-9]*', input_ref) is None
                   for input_ref in (*pinned['dataset_sources'], *pinned['kernel_sources']))):
        raise ValueError('The author notebook requires an explicit version for every source')
    baseline = json.loads((REFS / BASELINE).read_bytes())
    dataset_refs = pinned['dataset_sources']
    if (len(dataset_refs) != 16 or len(set(dataset_refs)) != 16 or PARENT_IDS not in dataset_refs
            or [item.rsplit('/', 1)[0] for item in dataset_refs] != public['dataset_data_sources']
            or [item.rsplit('/', 1)[0] for item in pinned['kernel_sources']] != public['kernel_data_sources']
            or not set(baseline['dataset_sources']) <= set(dataset_refs)
            or baseline['kernel_sources'] != pinned['kernel_sources']):
        raise ValueError('The published input set must preserve the verified v80 releases and add only vtpid/1')
    return dataset_refs, pinned['kernel_sources']


def prepare(source, public_metadata, inputs, owner, out):
    raw = source.read_bytes()
    public = json.loads(public_metadata.read_bytes())
    if ((sha256(raw).hexdigest(), len(raw)) != (PUBLIC_SHA256, 937274)
            or (public['ref'], public['metadata_current_version'], public['source_sha256'], public['status'])
            != (PUBLIC_REF, 1, PUBLIC_SHA256, 'COMPLETE') or public['competition_sources'] != [COMPETITION]
            or public['image'] != IMAGE or public['machine_shape'] != 'NvidiaTeslaT4' or public['internet']):
        raise ValueError('Expected the unmodified published /1 source and matching notebook metadata')
    pinned = json.loads(inputs.read_bytes())
    datasets, kernels = versioned_inputs(public, pinned)
    cells = json.loads(raw)['cells']
    if len(cells) != 31 or any(cell['cell_type'] != 'code' for cell in cells):
        raise ValueError('The original published /1 cell sequence changed')
    setup, mode = (''.join(cells[index]['source']) for index in (0, 1))
    if "COMMIT_MODE = 'smoke'" not in setup or 'KAGGLE_IS_COMPETITION_RERUN' not in mode or 'RUN_PIPELINE = IS_RERUN' not in mode:
        raise ValueError('Expected the author smoke branch and the original hidden full run')
    for index, cell in enumerate(cells):
        compile(''.join(cell['source']), f'{PUBLIC_REF}:{index}', 'exec')
    metadata = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='experiment.ipynb', language='python',
                    kernel_type='notebook', is_private=True, enable_gpu=True, machine_shape='NvidiaTeslaT4',
                    enable_internet=False, competition_sources=[COMPETITION], kernel_sources=kernels,
                    dataset_sources=datasets, docker_image=IMAGE)
    return write_package(out, metadata, raw, dict(author_ref=PUBLIC_REF, author_source_sha256=PUBLIC_SHA256,
                         inputs_record_sha256=sha256(inputs.read_bytes()).hexdigest(), source_changes=0,
                         author_commit_mode='smoke', output='submission.csv'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--public-metadata', type=Path, required=True)
    cli.add_argument('--inputs', type=Path, required=True)
    cli.add_argument('--owner', required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(prepare(**vars(cli.parse_args())), ensure_ascii=False, allow_nan=False))
