"""Combine the verified positive- and negative-ion overlays on their shared baseline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


SLUG = 'enveda-075-wave63-0531-polarity-combined'
FORWARD_SHA = 'b281acfc83fcbf16ceba19a7d04656b9b64551d1dcc2cb09b612dc2459065c79'
NEGATIVE_SHA = '34e724ecbe119d77063cf4442a602c9cfb1166d8dc108320a2cb54fec29ba5ab'

AUDIT = r'''
def _enveda_polarity_audit(base, after_positive):
    import csv
    import hashlib
    import io
    import json
    from pathlib import Path

    root = Path(ROOT)
    final = (root / 'submission.csv').read_bytes()
    positive = json.loads((root / 'forward_utility_submission_audit.json').read_bytes())
    negative = json.loads((root / 'negative_rrf_submission_audit.json').read_bytes())
    hashes = [hashlib.sha256(payload).hexdigest() for payload in (base, after_positive, final)]
    if hashes != [positive['base_sha256'], positive['final_sha256'], negative['after_sha256']]:
        raise ValueError('Overlay output hashes disagree')
    if negative['before_sha256'] != hashes[1]:
        raise ValueError('Negative overlay did not start from the positive-overlay output')

    def ranks(payload):
        reader = csv.DictReader(io.StringIO(payload.decode('utf-8')))
        rows = {row['molecule_id']: row['smiles'] for row in reader}
        if reader.fieldnames != ['molecule_id', 'smiles']:
            raise ValueError('Unexpected ranking columns in combined replay')
        return rows

    first, middle, last = map(ranks, (base, after_positive, final))
    if list(first) != list(middle) or list(middle) != list(last):
        raise ValueError('Overlay changed the competition molecule roster')
    positive_changes = {mid for mid in first if first[mid] != middle[mid]}
    negative_changes = {mid for mid in middle if middle[mid] != last[mid]}
    if (positive_changes & negative_changes or len(positive_changes) != positive['applied']
            or len(negative_changes) != negative.get('applied', 0)):
        raise ValueError('Overlay polarity or change counts disagree')
    report = dict(status='verified', rerun=bool(IS_RERUN), rows=len(last), base_sha256=hashes[0],
                  after_positive_sha256=hashes[1], final_sha256=hashes[2], positive_status=positive['status'],
                  negative_status=negative['status'], positive_applied=len(positive_changes),
                  negative_applied=len(negative_changes))
    (root / 'polarity_combined_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print('[polarity-combined]', json.dumps(report), flush=True)


_enveda_polarity_audit(_enveda_polarity_base, _enveda_polarity_after_positive)
'''


def load_overlay(directory, expected_sha, cell_id):
    metadata = json.loads((directory / 'kernel-metadata.json').read_bytes())
    payload = (directory / metadata['code_file']).read_bytes()
    if sha256(payload).hexdigest() != expected_sha:
        raise ValueError(f'Unexpected packaged notebook: {directory}')
    note = json.loads(payload)
    positions = [i for i, cell in enumerate(note['cells']) if cell.get('id') == cell_id]
    if positions != [42]:
        raise ValueError(f'Unexpected overlay position: {cell_id}')
    return note, metadata, note['cells'].pop(42)['source']


def build(forward, negative, out):
    note, meta, positive_cell = load_overlay(forward, FORWARD_SHA, 'forward-utility')
    negative_note, negative_meta, negative_cell = load_overlay(negative, NEGATIVE_SHA, 'negative-rrf-overlay')
    if note['cells'] != negative_note['cells'] or meta['competition_sources'] != negative_meta['competition_sources']:
        raise ValueError('The two overlays use different base pipelines')
    snapshot = "from pathlib import Path as _PolarityPath\n_enveda_polarity_{} = (_PolarityPath(ROOT) / 'submission.csv').read_bytes()"
    entry = '\n'.join((snapshot.format('base'), positive_cell, snapshot.format('after_positive'), negative_cell, AUDIT))
    compile(entry, 'polarity_combined_overlay', 'exec')
    note['cells'].insert(42, dict(id='polarity-combined', cell_type='code', metadata={}, execution_count=None,
                                 outputs=[], source=entry))
    payload = json.dumps(note, ensure_ascii=False, separators=(',', ':')).encode()
    if len(payload) >= 1_000_000:
        raise ValueError(f'Combined Kaggle notebook exceeds the source limit: {len(payload)} bytes')
    meta.update(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.ipynb', is_private=True, enable_internet=False)
    meta['dataset_sources'] = negative_meta['dataset_sources']
    meta['kernel_sources'] = list(dict.fromkeys([*meta['kernel_sources'], *negative_meta['kernel_sources']]))
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.ipynb').write_bytes(payload)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta['id'], len(payload), out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--forward', type=Path, required=True)
    cli.add_argument('--negative', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    build(**vars(cli.parse_args()))
