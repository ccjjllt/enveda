"""Package the exact 0.511 entry with only the VT bulk fill removed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from production import BASE_SHA, META_SHA
from production_npx import replace_once
from production_v80_c32_ce_guard import CUSTODY, pin_mounts
from production_v80_nofill_c41 import STOCK_REF, UPSTREAM, VT_FILL, vt_rule


SLUG = 'enveda-075-v80-vt-score-only'
FAST_MODE = "COMMIT_MODE = 'fast'"
SMOKE_MODE = "COMMIT_MODE = 'smoke'"


def build(source, metadata, out, owner='jiyujia', validation_smoke=False, pin_inputs=False):
    original = source.read_bytes()
    settings = metadata.read_bytes()
    if (sha256(original).hexdigest(), sha256(settings).hexdigest()) != (BASE_SHA, META_SHA):
        raise ValueError('Expected the exact audited public 0.511 notebook and metadata')

    stock = json.loads(original)
    before = [''.join(cell['source']) for cell in stock['cells']]
    last = len(before) - 1
    rule = vt_rule(before[last])
    if rule.pop('fill') != [3, 8] or rule['mode'] != 'score' or rule['kmax'] != 1:
        raise ValueError('Expected the original score-mode VT rule and bulk fill range')

    expected = before.copy()
    expected[last] = replace_once(expected[last], VT_FILL, '')
    candidate = replace_once(original, VT_FILL.encode(), b'')
    changed_cells = [last]
    slug = SLUG
    if validation_smoke:
        expected[0] = replace_once(expected[0], FAST_MODE, SMOKE_MODE)
        candidate = replace_once(candidate, FAST_MODE.encode(), SMOKE_MODE.encode())
        changed_cells.insert(0, 0)
        slug += '-smoke'

    book = json.loads(candidate)
    actual = [''.join(cell['source']) for cell in book['cells']]
    if actual != expected or vt_rule(actual[last]) != rule:
        raise ValueError('Notebook edits exceed the declared VT and optional smoke changes')
    if len(candidate) >= 1_000_000:
        raise ValueError('Notebook exceeds the observed Kaggle upload limit')
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), slug, 'exec')

    options = json.loads(settings)
    if pin_inputs:
        pin_mounts(options, json.loads(CUSTODY.read_bytes())['catalog_observation'])
    options.pop('id_no')
    options.update(id=f'{owner}/{slug}', title=slug, code_file='experiment.ipynb', is_private=True)
    package_metadata = (json.dumps(options, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(candidate)
    (out / 'kernel-metadata.json').write_bytes(package_metadata)
    return dict(status='PACKAGED', ref=options['id'] + '/1', source=UPSTREAM, source_sha256=BASE_SHA,
                source_metadata_sha256=META_SHA, official_control=STOCK_REF, official_control_score='0.511',
                runtime_sha256=sha256(candidate).hexdigest(), metadata_sha256=sha256(package_metadata).hexdigest(),
                notebook_bytes=len(candidate), changed_original_cells=changed_cells, validation_smoke=validation_smoke,
                vt_rule=rule, original_mounts_preserved=True, original_versions_pinned=pin_inputs,
                kernel_sources=options['kernel_sources'], dataset_sources=options['dataset_sources'], new_model_requests=0,
                outputs=['submission.csv'], competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'metadata', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--validation-smoke', action='store_true')
    parser.add_argument('--pin-inputs', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
