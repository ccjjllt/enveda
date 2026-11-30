"""Compare C34 energy fallbacks on the immutable E180121 candidate pool."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import e180121_fpnet_acquisition as original


SLUG = 'enveda-075-e180121-fpnet-energy-marginal'
STEM = 'e180121_fpnet_energy_marginal'
VIEWS = ('native', 'missing', 'permuted', 'fixed25', 'fixed40', 'marginal')
POLICY = (
    'Freeze E180121 C41 candidate order, measured peaks, adduct, precursor, instrument and scan order. '
    'Adopt already sealed native, missing and within-molecule permutation ranks from the identical public C34 '
    'three-checkpoint helper. Blindly rerun that helper with every scan encoded at 25, 20, 40 or 60 eV. '
    'Compare fixed25, fixed40 and the uniform mean of molecule logits at 20/40/60 eV against the missing token. '
    'The three-point grid is a fixed sensitivity design, not an estimate of the recorded collision energy. '
    'Compare full scores and a fixed protected same-formula rank 2–5 permutation. No learned priors or new candidates.'
)
EXPOSURE = original.EXPOSURE + ' This is a timsTOF [M+H]+ study of complete eV loss; the result does not establish transfer to Orbitrap or to the original C32 ranker.'


def archived_scores(inputs, reference, pins):
    previous_path = mounted(inputs, 'e180121_fpnet_acquisition_seal.json', reference['ref'].split('/')[1])
    previous_seal = json.loads(checked(previous_path, reference['seal']).read_bytes())
    if (previous_seal['status'] != 'sealed' or previous_seal['pins'] != pins['inputs']
            or previous_seal['no_labels'] is not True or previous_seal['competition_submission'] is not False
            or (previous_seal['cases'], previous_seal['scans']) != (CASES, SCANS)):
        raise ValueError('The archived acquisition benchmark and exact input custody differ')
    path = previous_path.with_name('e180121_fpnet_acquisition_predictions.json')
    return json.loads(checked(path, previous_seal['predictions_sha256']).read_bytes())


def energy_fallback_scores(bank, spectra, fingerprints):
    vectors = {}
    for value in (20., 25., 40., 60.):
        assumed = [dict(scan, ce=value, ce_n=1) for scan in spectra]
        vectors[value] = molecule_logits(bank, assumed)
        if vectors[value].shape != (N_BITS,) or not np.isfinite(vectors[value]).all():
            raise ValueError('The fixed collision energy produced invalid candidate features')
    arms = {'fixed25': vectors[25.], 'fixed40': vectors[40.],
            'marginal': (vectors[20.] + vectors[40.] + vectors[60.]) / 3.}
    return {arm: [float(fp @ feature) if fp is not None else None for fp in fingerprints]
            for arm, feature in arms.items()}


def replace_once(program, old, new):
    if program.count(old) != 1:
        raise ValueError('The acquisition builder changed its expected program layout')
    return program.replace(old, new, 1)


def build(out, donor, owner='jiyujia', prediction_ref=None, prediction_seal=None):
    receipt_path = original.REFS / '075-e180121-fpnet-acquisition-2026-11-30.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'VERIFIED' or receipt['prediction']['no_labels'] is not True:
        raise ValueError('Expected the independently verified acquisition reference')
    reference = {'ref': receipt['prediction_ref'], 'seal': receipt['prediction_seal_sha256']}
    grade = prediction_ref is not None or prediction_seal is not None
    if grade and (not re.fullmatch(r'[a-z0-9][a-z0-9_-]+/' + SLUG + r'/[1-9][0-9]*', prediction_ref or '')
                  or not re.fullmatch('[a-f0-9]{64}', prediction_seal or '')):
        raise ValueError('Pass an exact fallback prediction ref and seal together')

    # Reuse the original builder's extraction of the candidate capsule, helper and exact score labels.
    with TemporaryDirectory(prefix='enveda-fpnet-energy-') as scratch:
        stage = Path(scratch) / 'original'
        prior = original.build(stage, donor, owner, prediction_ref=reference['ref'] if grade else None,
                               prediction_seal=reference['seal'] if grade else None)
        program = (stage / 'run.py').read_text()
        meta = json.loads((stage / 'kernel-metadata.json').read_text())
    new_pins = dict(inputs=prior['pins'], reference=reference, grid=[20., 40., 60.])
    for name, before, after in [('STEM', original.STEM, STEM), ('VIEWS', original.VIEWS, VIEWS),
                                 ('POLICY', original.POLICY, POLICY), ('EXPOSURE', original.EXPOSURE, EXPOSURE)]:
        program = replace_once(program, f'{name} = {before!r}', f'{name} = {after!r}')
    if grade:
        call = next(n for n in ast.parse(program).body if isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                    and n.value.func.id == 'grade')
        args = [ast.literal_eval(x) if not isinstance(x, ast.Name) else x.id for x in call.value.args]
        program = replace_once(program, ast.get_source_segment(program, call),
                               f'grade(inputs, out, {new_pins!r}, {prediction_ref!r}, {prediction_seal!r}, {args[-1]!r})')
        program = replace_once(program, "    if slate.keys() != predictions.keys() or slate.keys() != truth.keys():",
                               "    archived = archived_scores(inputs, pins['reference'], pins)\n"
                               "    if archived.keys() != slate.keys() or slate.keys() != predictions.keys() or slate.keys() != truth.keys():")
        program = replace_once(program, '        orders = slot_orders(record[\'scores\'], eligible)',
                               "        if any(record['scores'][view] != archived[q]['scores'][view] for view in "
                               "('native', 'missing', 'permuted')):\n"
                               "            raise ValueError('A sealed anchor score changed')\n"
                               "        orders = slot_orders(record['scores'], eligible)")
        program = replace_once(program, "for left, right in (('native', 'missing'), ('native', 'permuted'), ('missing', 'permuted'))]",
                               "for left, right in (('native', 'missing'), ('fixed25', 'missing'), ('fixed40', 'missing'), "
                               "('marginal', 'missing'), ('marginal', 'fixed25'), ('marginal', 'fixed40'), ('native', 'marginal'))]")
        program = replace_once(program, "primary='all/full_native_vs_full_missing'", "primary='all/full_marginal_vs_full_missing'")
        meta['kernel_sources'] += [prediction_ref]
    else:
        program = replace_once(program, f'predict(inputs, out, {prior["pins"]!r})', f'predict(inputs, out, {new_pins!r})')
        program = replace_once(program, '    records = {}\n', "    archived = archived_scores(inputs, pins['reference'], pins)\n"
                               "    if archived.keys() != slate.keys():\n"
                               "        raise ValueError('The archived cohort differs')\n    records = {}\n")
        start = program.index('        vector = molecule_logits(bank, spectra)\n')
        stop = program.index('        if len(records) % 25 == 0:\n', start)
        program = program[:start] + '''        anchors = archived[q]
        eligible = [i for i in case['positions'] if 0 < i < 5]
        if (anchors['scan_ids'], anchors['measured_ev'], anchors['permuted_ev'], anchors['eligible']) != (
                ids, native, permuted, eligible):
            raise ValueError('The previously sealed scan or slot view changed')
        bank_bits = [fingerprint(smiles) for smiles in case['c41']]
        scores = {**anchors['scores'], **energy_fallback_scores(bank, spectra, bank_bits)}
        records[q] = dict(anchors, scores=scores, orders=slot_orders(scores, eligible))
''' + program[stop:]
        meta['kernel_sources'] += [reference['ref']]
    name = 'grade' if grade else 'predict'
    prefix = f'def {name}(inputs, out, pins'
    helpers = getsource(archived_scores) + ('\n\n' + getsource(energy_fallback_scores) if not grade else '')
    program = replace_once(program, prefix, helpers + '\n\n' + prefix)
    slug = SLUG + ('-score' if grade else '')
    meta.update(id=f'{owner}/{slug}', title=slug)
    compile(program, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    metadata = json.dumps(meta, indent=2) + '\n'
    (out / 'run.py').write_text(program)
    (out / 'kernel-metadata.json').write_text(metadata)
    artifacts = [f'{STEM}_result.json', f'{STEM}_rows.csv'] if grade else [
        f'{STEM}_seal.json', f'{STEM}_predictions.json']
    return dict(ref=meta['id'] + '/1', inputs=meta['kernel_sources'], assets=meta['dataset_sources'],
                device='CPU', competition_submission=False, artifacts=artifacts, policy=POLICY,
                pins=new_pins, runtime_sha256=sha256(program.encode()).hexdigest(),
                metadata_sha256=sha256(metadata.encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--donor', type=Path, default=Path('/private/tmp/enveda-1128-e18057-confirm/gpu/experiment.ipynb'))
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--prediction-ref')
    parser.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
