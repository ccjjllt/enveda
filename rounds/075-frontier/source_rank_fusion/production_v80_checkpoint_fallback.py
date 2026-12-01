"""Prepare the independently rebuilt .512 notebook with the audited VT checkpoint fallback."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
import production_v80_parent_multirebuilt as serial
from production_v80_checkpoint_smoke_replay import CHECKPOINTS, REF


SLUG = 'enveda-075-v80-parent-checkpoint-fallback'


def observed_vt_checkpoint(work, submission):
    for name in VT_LATER_CHECKPOINTS:
        path = os.path.join(work, name)
        if not os.path.isfile(path):
            continue
        try:
            rows = pd.read_csv(path, dtype=str, keep_default_na=False)
            if (list(rows.columns) != ['molecule_id', 'smiles'] or not rows.molecule_id.equals(submission.molecule_id)
                    or not all(rows.smiles)):
                raise ValueError('Unexpected checkpoint roster or schema')
        except (ValueError, OSError, TypeError) as error:
            print(f'[vt] checkpoint fallback skipped {name}: {type(error).__name__}', flush=True)
            return {}
        changed = sum(a.split(';')[0] != b.split(';')[0] for a, b in zip(rows.smiles, submission.smiles, strict=True))
        print(f'[vt] checkpoint fallback {name}: {changed} heads differ from pre-VT', flush=True)
        return dict(zip(rows.molecule_id, rows.smiles, strict=True))
    return {}


def build(base, out, owner):
    references = serial.singleton.REFS
    previous = json.loads((references / '075-v80-parent-multirebuilt-smoke-2026-11-30.json').read_bytes())
    validation = json.loads((references / '075-e180121-vt-checkpoint-fallback-2026-11-30.json').read_bytes())
    smoke = json.loads((references / '075-v80-checkpoint-smoke-replay-2026-11-30.json').read_bytes())
    if ((previous['ref'], previous['status'], previous['kaggle_status']) != (REF, 'VERIFIED_SMOKE', 'COMPLETE')
            or validation['status'] != 'VERIFIED_SCORE' or smoke['status'] != 'VERIFIED_SHADOW'
            or smoke['result']['exact_visible_stock'] != 400 or smoke['result']['source'] != REF):
        raise ValueError('Expected the exact .512 replay and independent checkpoint score')
    with TemporaryDirectory(prefix='enveda-parent-checkpoint-') as scratch:
        origin = Path(scratch) / 'original'
        proof = serial.build(base, 'qingyu1232', origin)
        if proof['runtime_sha256'] != previous['runtime_sha256']:
            raise ValueError('The rerun base differs from the verified .512 source')
        book = json.loads((origin / 'experiment.ipynb').read_bytes())
        metadata = json.loads((origin / 'kernel-metadata.json').read_bytes())
    cell = book['cells'][30]
    source = ''.join(cell['source'])
    helper = f'VT_LATER_CHECKPOINTS = {CHECKPOINTS[1:]!r}\n\n\n' + getsource(observed_vt_checkpoint) + '\n\n'
    source = replace_once(source, 'def _vt_overlay(is_rerun):', helper + 'def _vt_overlay(is_rerun):')
    anchor = "            if cur:\n"
    source = replace_once(source, anchor,
                          "            if VT_RULE.get('cmp1') and not cur:\n"
                          "                cur = observed_vt_checkpoint(work, sub)\n" + anchor)
    compile(source, SLUG, 'exec')
    cell['source'] = source.splitlines(keepends=True)
    notebook = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if len(notebook) >= 1_000_000:
        raise ValueError('The checkpoint overlay exceeds the notebook source limit')
    metadata.update(id=f'{owner}/{SLUG}', title=SLUG)
    return write_package(out, metadata, notebook, dict(
        baseline_ref=REF, changed_original_cells=[30], baseline_runtime_sha256=previous['runtime_sha256'],
        checkpoint_smoke_receipt=smoke['aggregate_sha256'], e180121_grade_sha256=validation['grade_sha256'],
        published_parent_index_used=False, outputs=[serial.OUTPUT, 'submission.csv']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--owner', default='zhuating')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
