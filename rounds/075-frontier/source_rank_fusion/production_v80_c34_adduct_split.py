"""Prepare a Kaggle comparison changing only C34's merged FPNet views."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from production_v80_c34_depth import archived_literal


SLUG = 'enveda-075-v80-c34-adduct-split'
PROTON_SODIUM_SLUG = 'enveda-075-v80-c34-proton-sodium-split'
REFS = Path(__file__).resolve().parents[3] / 'data/references'
BASE_RECEIPT = '075-v80-parent-parallel-qing-smoke-2026-11-30.json'
SOURCE_RECEIPT = '075-v80-fpnet-adduct-merge-source-2026-12-01.json'
ARCHIVE_CELL, C34_CELL, VT_CELL = 5, 34, 30
OUTPUT = 'c34_adduct_split.json'


def patch_core(core, proton_sodium_only=False):
    function, = (node for node in ast.parse(core).body if isinstance(node, ast.FunctionDef)
                 and node.name == 'molecule_logits')
    original = ast.get_source_segment(core, function)
    start = original.index('    items_m = []\n')
    stop = original.index('    if not items_s:', start)
    merged = """    items_m = []
    for md in (1, -1):
        by_adduct = {}
        for scan in spectra:
            if scan['mode'] == md:
                by_adduct.setdefault(scan['adduct'], []).append(scan)
        for ad, grp in sorted(by_adduct.items(), key=lambda item: str(item[0])):
            mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
            prec = float(np.median([s['prec'] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s['ce'] for s in grp if s['ce'] is not None and not np.isnan(s['ce'])]
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                                n_merged=min(sum(max(1, int(s.get('ce_n', 1))) for s in grp), 8), mode=float(md)))
"""
    updated = original[:start] + merged + original[stop:]
    line = '    zm, _ = bank.logits_el(items_m)\n'
    updated = replace_once(updated, line, line + """    modes = np.asarray([item['mode'] for item in items_m])
    if len(items_m) != len(set(modes)):
        # Each polarity still has one contribution to the original merged-model average.
        zm = np.stack([zm[modes == md].mean(0) for md in (1, -1) if np.any(modes == md)])
""")
    if proton_sodium_only:
        separated = replace_once(updated, 'def molecule_logits(', 'def molecule_logits_separated(')
        updated = original + '\n\n\nmolecule_logits_stock = molecule_logits\n\n\n' + separated + """


def use_proton_sodium_split(spectra):
    return (all(scan['mode'] == 1 for scan in spectra)
            and {scan['adduct'] for scan in spectra} == {'[M+H]+', '[M+Na]+'})


def molecule_logits(bank, spectra):
    if use_proton_sodium_split(spectra):
        return molecule_logits_separated(bank, spectra)
    return molecule_logits_stock(bank, spectra)
"""
    core = replace_once(core, original, updated)
    compile(core, f'{SLUG}:probe_core2.py', 'exec')
    return core


def patch_runner(runner, proton_sodium_only=False):
    runner = replace_once(runner, '    tasks, extra = [], {}\n', '    tasks, extra = [], {}\n'
                          '    counts = dict(scored=0, mixed_adduct_within_polarity=0, proton_and_sodium=0)\n')
    runner = replace_once(runner, '        tol = target * 10e-6\n', """        positive = {s['adduct'] for s in spectra if s['mode'] == 1}
        negative = {s['adduct'] for s in spectra if s['mode'] == -1}
        counts['scored'] += 1
        counts['mixed_adduct_within_polarity'] += len(positive) > 1 or len(negative) > 1
        counts['proton_and_sodium'] += {'[M+H]+', '[M+Na]+'}.issubset(positive)
        tol = target * 10e-6
""")
    if proton_sodium_only:
        runner = replace_once(runner, '    groups = list(te.groupby',
                              "    counts.update(split_attempted=0, split_scored=0, fallback_scored=0)\n"
                              '    groups = list(te.groupby')
        runner = replace_once(runner, '        spectra = spectra[:16]\n',
                              '        spectra = spectra[:16]\n'
                              '        split_triggered = pc.use_proton_sodium_split(spectra)\n'
                              "        counts['split_attempted'] += split_triggered\n")
        runner = replace_once(runner, "        counts['scored'] += 1\n",
                              "        counts['scored'] += 1\n"
                              "        counts['split_scored'] += split_triggered\n"
                              "        counts['fallback_scored'] += not split_triggered\n")
    stock = "    json.dump(res, open(OUT, 'w'))\n"
    runner = replace_once(runner, stock, stock +
                          f"    with open(os.path.join(os.path.dirname(OUT), {OUTPUT!r}), 'w') as report:\n"
                          "        json.dump(counts, report, indent=2)\n")
    compile(runner, f'{SLUG}:pc_runner.py', 'exec')
    return runner


def patch_archive(outer, evidence, proton_sodium_only=False):
    source_token, encoded = archived_literal(outer, 'FROZEN_B64')
    digest_token, original_pin = archived_literal(outer, 'FROZEN_SHA256')
    frozen = base64.b64decode(encoded, validate=True)
    if sha256(frozen).hexdigest() != original_pin or original_pin != evidence['frozen_inner_notebook_sha256']:
        raise ValueError('The frozen inner notebook differs from the published source audit')
    inner = json.loads(frozen)
    cell = inner['cells'][C34_CELL]
    body = ''.join(cell['source'])
    core_token, core = archived_literal(body, 'CORE')
    runner_token, runner = archived_literal(body, 'RUNNER')
    c34 = evidence['sites']['c34']
    if (sha256(core.encode()).hexdigest(), sha256(runner.encode()).hexdigest()) != (c34['module_sha256'], c34['runner_sha256']):
        raise ValueError('Expected the exact published C34 worker')
    updated_core = patch_core(core, proton_sodium_only)
    updated = replace_once(body, core_token, repr(updated_core))
    updated = replace_once(updated, runner_token, repr(patch_runner(runner, proton_sodium_only)))
    compile(updated, f'{SLUG}:inner{C34_CELL}', 'exec')
    cell['source'] = updated.splitlines(keepends=True)
    payload = json.dumps(inner, ensure_ascii=False, separators=(',', ':')).encode()
    inner_pin = sha256(payload).hexdigest()
    outer = replace_once(outer, source_token, repr(base64.b64encode(payload).decode('ascii')))
    outer = replace_once(outer, digest_token, repr(inner_pin))
    compile(outer, f'{SLUG}:outer{ARCHIVE_CELL}', 'exec')
    return outer, inner_pin, sha256(updated_core.encode()).hexdigest()


def allow_visible_index_changes(source):
    validator, = (node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == 'verify_visible')
    if len(validator.args) != 3 or not ast.literal_eval(validator.args[2]):
        raise ValueError('Expected the original visible-only VT index validator')
    original = ast.get_source_segment(source, validator)
    argument = ast.get_source_segment(source, validator.args[2])
    # A changed C34 ranking can route an additional molecule to VT. Retain roster and output checks.
    patched = replace_once(source, original, replace_once(original, argument, '{}'))
    compile(patched, f'{SLUG}:visible-verifier', 'exec')
    return patched


def build(base, out, owner, proton_sodium_only=False):
    baseline = json.loads((REFS / BASE_RECEIPT).read_bytes())
    evidence = json.loads((REFS / SOURCE_RECEIPT).read_bytes())
    raw, meta = ((base / name).read_bytes() for name in ('experiment.ipynb', 'kernel-metadata.json'))
    if (sha256(raw).hexdigest(), sha256(meta).hexdigest()) != (baseline['runtime_sha256'], baseline['metadata_sha256']):
        raise ValueError('Use the pinned four-worker baseline code and mounts')
    book, metadata = json.loads(raw), json.loads(meta)
    if metadata['enable_internet'] or not metadata['is_private'] or not metadata['enable_gpu']:
        raise ValueError('Expected private offline GPU notebook metadata')
    cell = book['cells'][ARCHIVE_CELL]
    source, inner_pin, core_pin = patch_archive(''.join(cell['source']), evidence, proton_sodium_only)
    cell['source'] = source.splitlines(keepends=True)
    changed_outer = [ARCHIVE_CELL]
    if not proton_sodium_only:
        vt = book['cells'][VT_CELL]
        vt['source'] = allow_visible_index_changes(''.join(vt['source'])).splitlines(keepends=True)
        changed_outer.append(VT_CELL)
    notebook = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if len(notebook) >= 1_000_000:
        raise ValueError('The C34 comparison exceeds the Kaggle notebook source limit')
    slug = PROTON_SODIUM_SLUG if proton_sodium_only else SLUG
    metadata.update(id=f'{owner}/{slug}', title=slug)
    receipt = dict(baseline_ref=baseline['ref'],
                   baseline_runtime_sha256=baseline['runtime_sha256'], patched_inner_sha256=inner_pin,
                   patched_c34_core_sha256=core_pin, changed_outer_cells=changed_outer,
                   changed_inner_cells=[C34_CELL],
                   outputs=[OUTPUT, 'submission.csv', 'submission_before_vt.csv', 'vt_parent_multirebuilt.json'])
    if proton_sodium_only:
        receipt.update(c34_scope='Positive-only spectra with exactly the proton and sodium adduct types',
                       vt_change=None)
    else:
        receipt['vt_change'] = 'visible-only expected index counts'
    return write_package(out, metadata, notebook, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=('ccjjllt', 'qingyu1232', 'zhuating', 'jiyujia'), default='ccjjllt')
    parser.add_argument('--proton-sodium-only', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
