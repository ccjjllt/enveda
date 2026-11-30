"""Replay the validated C34 and FPNet-A merge alongside the original v4 output."""

import argparse
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

from casmi2022_v4_two_tail import merge_tail
import production_v80_dual_margin_fpnet_tail as fpnet
from production_npx import replace_once
from production_v80_c34_depth import archived_literal, patch_runner, patch_selection, serialize
from production_v80_c34_forward import stage_source


SLUG = 'enveda-075-v80-two-tail-shadow'


def capture_depth(book, expected):
    cell = book['cells'][4]
    outer = ''.join(cell['source'])
    encoded_token, encoded = archived_literal(outer, 'FROZEN_B64')
    pin_token, pin = archived_literal(outer, 'FROZEN_SHA256')
    decoded = zlib.decompress(base64.b64decode(encoded, validate=True))
    if pin != expected or sha256(decoded).hexdigest() != expected:
        raise ValueError('Expected the exact B and FPNet-A inner notebook')
    inner = json.loads(decoded)
    slot = inner['cells'][34]
    source = ''.join(slot['source'])
    _, core = archived_literal(source, 'CORE')
    if core.count('K = 25\n') != 1:
        raise ValueError('The unchanged C34 candidate prefix changed')
    for name, apply in (('V17_PATCH', patch_selection), ('RUNNER', patch_runner)):
        token, value = archived_literal(source, name)
        modified = apply(value)
        compile(modified, f'{SLUG}:{name}', 'exec')
        source = replace_once(source, token, repr(modified))
    compile(source, f'{SLUG}:inner34', 'exec')
    slot['source'] = source.splitlines(keepends=True)
    updated = json.dumps(inner, ensure_ascii=False, separators=(',', ':')).encode()
    new_pin = sha256(updated).hexdigest()
    payload = base64.b64encode(zlib.compress(updated, 9)).decode()
    cell['source'] = replace_once(replace_once(outer, encoded_token, repr(payload)), pin_token, repr(new_pin)).splitlines(keepends=True)
    return new_pin


def write_shadow(work, v4, base, fpnet_raw, c34_raw, guarded):
    import csv
    from io import StringIO

    def sha(raw):
        return sha256(raw).hexdigest()

    def read(filename):
        return json.loads((work / filename).read_bytes())

    def parse(bytes_):
        reader = csv.DictReader(StringIO(bytes_.decode('utf-8-sig')))
        rows = list(reader)
        slates = {r['molecule_id']: r['smiles'] for r in rows}
        if reader.fieldnames != ['molecule_id', 'smiles'] or not rows or len(rows) != len(slates):
            raise ValueError('Unexpected shadow submission signature')
        return slates

    b = read('v80_dual_margin_receipt.json')
    f = read('v80_fpnet_a_tail_receipt.json')
    c = read('v80_depth_production_receipt.json')
    if (b['v4_sha256'] != sha(v4) or b['submission_sha256'] != sha(base)
            or f['input_sha256'] != sha(base) or f['output_sha256'] != sha(fpnet_raw)
            or c['input_sha256'] != sha(v4) or c['output_sha256'] != sha(c34_raw)):
        raise ValueError('The three same-run receipts do not bind their ordering stages')
    original, B, FP, C34 = map(parse, (v4, base, fpnet_raw, c34_raw))
    if not list(original) == list(B) == list(FP) == list(C34):
        raise ValueError('Two-tail shadow changed the original query order')
    proposed = c.get('changed', {}) if c['status'] == 'applied' else {}
    if (any(mid not in guarded for mid in proposed)
            or any(mid not in guarded and (B[mid] != original[mid] or FP[mid] != original[mid]) for mid in original)):
        raise ValueError('A strong or APEX-protected query changed')
    identify = identity_function()
    candidate = {}
    for mid in original:
        if mid not in guarded:
            if C34[mid] != original[mid]:
                raise ValueError('C34 changed a strong, APEX-protected or placeholder query')
            candidate[mid] = original[mid]
            continue
        original_slate, b_slate, fpnet_slate = (slates[mid].split(';') for slates in (original, B, FP))
        proposal = proposed.get(mid, {}).get('nominee')
        depth_order = original_slate if proposal is None else original_slate[:5] + [proposal] + original_slate[5:-1]
        if C34[mid] != ';'.join(depth_order):
            raise ValueError('C34 changed from the verified v4 nominee at rank six')
        if proposal is None and B[mid] == FP[mid]:
            candidate[mid] = B[mid]
            continue
        combined = merge_tail(b_slate, fpnet_slate, proposal, identify)
        keys = set(map(identify, combined))
        if None in keys or len(keys) != len(combined) or combined[:20] != b_slate[:20]:
            raise ValueError('Two-tail shadow changed the protected prefix or introduced duplicate identities')
        candidate[mid] = ';'.join(combined)
    if candidate == original:
        payload = v4
    else:
        handle = StringIO(newline='')
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('molecule_id', 'smiles'))
        writer.writerows(candidate.items())
        payload = handle.getvalue().encode()
    (work / 'submission_two_tail_shadow.csv').write_bytes(payload)
    result = dict(status='shadow', v4_sha256=sha(v4), b_sha256=sha(base), fpnet_sha256=sha(fpnet_raw),
                  c34_sha256=sha(c34_raw), output_sha256=sha(payload), rows=len(candidate), protected_ranks=20,
                  c34_nominees=len(proposed), changed_from_b=sum(candidate[mid] != B[mid] for mid in candidate),
                  changed_from_fpnet=sum(candidate[mid] != FP[mid] for mid in candidate), competition_submission=False)
    (work / 'v80_two_tail_shadow.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)


def build(base, out):
    with TemporaryDirectory(prefix='enveda-two-tail-shadow-build-') as tmp:
        stage = Path(tmp) / 'fpnet'
        anchored = fpnet.build(base, stage)
        book = json.loads((stage / 'experiment.ipynb').read_bytes())
        meta = json.loads((stage / 'kernel-metadata.json').read_bytes())
    inner = capture_depth(book, anchored['inner_sha256'])
    b, tail = book['cells'][-2:]
    tail_source = ''.join(tail['source'])
    name = 'live_fpnet_tail(Path(\'/kaggle/working\'), NB_T0)'
    baseline_anchor = '_two_tail_b = _two_tail_path.read_bytes()\n' + name
    tail_source = replace_once(tail_source, name, baseline_anchor)
    depth, depth_code = stage_source()
    code = '\n'.join((
        'from pathlib import Path',
        'from hashlib import sha256',
        '_two_tail_work = Path("/kaggle/working")',
        '_two_tail_path = _two_tail_work / "submission.csv"',
        '_two_tail_v4 = _two_tail_path.read_bytes()',
        '\ntry:',
        ''.join('    ' + line for line in depth.splitlines(keepends=True)),
        '    _two_tail_c34 = _two_tail_path.read_bytes()',
        'finally:',
        '    _two_tail_path.write_bytes(_two_tail_v4)',
    ))
    # The original B and FPNet stages share globals. Run both cells before restoring the true v4 CSV.
    close = '\n\n'.join((getsource(merge_tail), getsource(write_shadow),
                         'write_shadow(_two_tail_work, _two_tail_v4, _two_tail_b, _two_tail_path.read_bytes(), '
                         '_two_tail_c34, _v4_guarded)'))
    combined = '\n\n'.join((''.join(b['source']), tail_source, close))
    # Notebook code uses global declarations; a try block preserves their original module scope.
    combined = (code + '\ntry:\n' + ''.join('    ' + line + '\n' for line in combined.splitlines())
                + 'finally:\n    _two_tail_path.write_bytes(_two_tail_v4)\n')
    b['source'] = combined.splitlines(keepends=True)
    book['cells'].pop()
    for index, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}:{index}', 'exec')
    notebook = serialize(book)
    if len(notebook) >= 1_000_000:
        raise ValueError('The composed Kaggle notebook exceeds the source-size limit')
    meta.update(id=f'jiyujia/{SLUG}', title=SLUG)
    options = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(notebook)
    (out / 'kernel-metadata.json').write_bytes(options)
    return dict(ref=meta['id'] + '/1', bytes=len(notebook), notebook_sha256=sha256(notebook).hexdigest(),
                metadata_sha256=sha256(options).hexdigest(), fpnet_parent_sha256=anchored['notebook_sha256'],
                inner_sha256=inner, depth_code_sha256=depth_code, output='submission_two_tail_shadow.csv',
                competition_submission=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
