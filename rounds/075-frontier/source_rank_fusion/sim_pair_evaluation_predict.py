"""Blind matched-compute fingerprint-free retrieval on frozen measured candidate lists."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from sim_pair_fit import GLACIER_SLUG as GLACIER_FIT_SLUG, SLUG as FIT_SLUG
from sim_pair_real_blind import REF as BLIND_REF, SEAL as BLIND_SEAL, SPECTRA, checked, file_for


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-sim-pair-eval-predict'
CANDIDATE_SLUG = 'enveda-075-sim-pair-candidate-eval-predict'
GLACIER_SLUG = SLUG + '-glacier'
FIT_SEAL = 'sim_pair_fit_seal.json'
SEAL = 'sim_pair_evaluation_prediction_seal.json'
PREDICTION = 'sim_pair_evaluation_predictions.json'
ARMS = ('real_only', 'sim_to_real')
CANDIDATE_ARMS = ('sim_to_real', 'candidate_hard', 'candidate_permuted')
PANELS = {'mb110': 110, 'casmi42': 177}
VIEWS = ('real', 'wrong', 'zero')


def order(stock, positions, scores):
    destination = stock.copy()
    source = sorted(positions, key=lambda i: (-scores[i], i))
    for slot, index in zip(positions, source, strict=True):
        destination[slot] = index
    return destination


def score_panels(panels, fit_path, fit):
    from rdkit import RDLogger

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    RDLogger.DisableLog('rdApp.*')

    @lru_cache(maxsize=12_000)
    def atom_tokens(literal):
        try:
            return prepare_atoms(literal)
        except (ValueError, RuntimeError, TypeError):
            return None

    def tensors(values):
        return tuple(torch.from_numpy(np.stack(items)) for items in zip(*values, strict=True))

    def scans(rows):
        prepared = []
        for row in rows:
            try:
                prepared.append(prepare_peaks(*row['peaks']))
            except ValueError:
                prepared.append(None)
        return prepared

    results = {}
    score_inputs = {}
    zero_scan = prepare_peaks([], [])
    for panel, cases in panels.items():
        results[panel] = {}
        scan_bank = {mid: scans(case['scans']) for mid, case in cases.items()}
        for mid, case in cases.items():
            stock = case['stock']
            atoms = list(map(atom_tokens, stock))
            support = [i for i, value in enumerate(atoms) if value is not None]
            original = scan_bank[mid]
            use = [i for i, row in enumerate(original) if row is not None]
            donor = case['donor']
            wrong = scan_bank[donor['id']] if donor else None
            if donor and (len(wrong) != len(original) or any(wrong[i] is None for i in use) or not use):
                donor = None
            if not use:
                support = []
            if donor and donor['id'] == mid:
                raise ValueError('Wrong-spectrum input has the identical query identifier')
            tags = {name: case[name] for name in ('stock', 'same_formula_top_five', 'protected')}
            results[panel][mid] = dict(tags, donor=donor, scoreable=support, orders={'stock': list(range(len(stock)))})
            if support:
                views = {'real': tensors([original[i] for i in use]), 'zero': tensors([zero_scan])}
                if donor:
                    views['wrong'] = tensors([wrong[i] for i in use])
                score_inputs[(panel, mid)] = (tensors([atoms[i] for i in support]), views)

    for arm in ARMS:
        name = f'sim_pair_{arm}.pt'
        weights = fit['outputs'][name]
        model_path = fit_path.with_name(name)
        if model_path.stat().st_size != weights['bytes']:
            raise ValueError('The fit weight size differs from its seal')
        raw = checked(model_path, weights['sha256'])
        model = LateInteraction().eval()
        model.load_state_dict(torch.load(BytesIO(raw), weights_only=True, map_location='cpu'), strict=True)
        with torch.inference_mode():
            for panel, cases in results.items():
                for mid, case in cases.items():
                    stock = case['orders']['stock']
                    support = case['scoreable']
                    inputs = score_inputs.get((panel, mid))
                    if inputs:
                        (atom_input, atom_mask), views = inputs
                        encoded = model.encode_molecule(atom_input, atom_mask)
                    for kind in VIEWS:
                        if kind == 'wrong' and not case['donor']:
                            raw_order = guarded = None
                        elif not inputs:
                            raw_order = guarded = stock.copy()
                        else:
                            matrix, mask = views[kind]
                            spectrum = model.encode_spectrum(matrix, mask)
                            values = model.score(spectrum, encoded, mask, atom_mask).mean(0).tolist()
                            if len(values) != len(support) or not all(isfinite(v) for v in values):
                                raise FloatingPointError('Late interaction returned an invalid candidate score')
                            if kind == 'zero' and any(values):
                                raise ValueError('Blank peaks returned a molecule-dependent score')
                            scores = dict(zip(support, values, strict=True))
                            raw_order = order(stock, support, scores)
                            allowed = [i for i in case['same_formula_top_five'] if i in scores]
                            guarded = (order(stock, allowed, scores) if not case['protected'] and 0 in allowed
                                       else stock.copy())
                        case['orders'][f'{arm}_{kind}_raw'] = raw_order
                        case['orders'][f'{arm}_{kind}_guarded'] = guarded
    return results


def blind_predict(inputs, out, blind_pin, fit_ref, fit_pin):
    fp = file_for(inputs, fit_ref, FIT_SEAL)
    fit = json.loads(checked(fp, fit_pin))
    if (fit['status'] != 'sealed' or fit['model_sha256'] != MODEL_SHA
            or set(fit['outputs']) != {f'sim_pair_{arm}.pt' for arm in ARMS}):
        raise ValueError('The paired fit does not match the exact encoders')
    source = file_for(inputs, BLIND_REF, BLIND_SEAL)
    blind = json.loads(checked(source, blind_pin))
    if (blind['status'] != 'sealed' or blind['no_labels'] is not True or blind['competition_submission']
            or blind['new_model_requests'] or blind['output']['file'] != SPECTRA):
        raise ValueError('Expected the exact blind roster with no labels')
    raw = checked(source.with_name(SPECTRA), blind['output']['sha256'])
    panels = json.loads(raw)
    if len(raw) != blind['output']['bytes'] or {key: len(value) for key, value in panels.items()} != PANELS:
        raise ValueError('Unexpected remaining candidate case count')
    result = score_panels(panels, fp, fit)
    counts = {name: dict(cases=len(cases), scoreable=sum(bool(r['scoreable']) for r in cases.values()),
                         strict_wrong=sum(bool(r['donor'] and r['donor']['strict']) for r in cases.values()),
                         broad_wrong=sum(bool(r['donor'] and not r['donor']['strict']) for r in cases.values()))
              for name, cases in result.items()}
    encoded = (json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / PREDICTION).write_bytes(encoded)
    seal = dict(status='sealed', blind={'ref': BLIND_REF, 'sha256': blind_pin}, fit={'ref': fit_ref, 'sha256': fit_pin},
                output={'file': PREDICTION, 'sha256': sha256(encoded).hexdigest(), 'bytes': len(encoded)},
                counts=counts, no_labels=True, competition_submission=False)
    (out / SEAL).write_text(json.dumps(seal, indent=2, allow_nan=False) + '\n')
    print(json.dumps(counts), flush=True)


def build(out, blind_pin, fit_ref, fit_pin, candidate_adaptation=False):
    fit_slug, slug = FIT_SLUG, SLUG
    if candidate_adaptation:
        from sim_pair_candidate_adapt import SEAL as ADAPT_SEAL, SLUG as ADAPT_SLUG

        fit_slug, slug = ADAPT_SLUG, CANDIDATE_SLUG
    elif fit_ref.split('/')[1:2] == [GLACIER_FIT_SLUG]:
        fit_slug, slug = GLACIER_FIT_SLUG, GLACIER_SLUG
    if (not re.fullmatch(rf'(jiyujia|ccjjllt|qingyu1232|zhuating)/{fit_slug}/[1-9]\d*', fit_ref)
            or not all(re.fullmatch('[0-9a-f]{64}', pin) for pin in (fit_pin, blind_pin))):
        raise ValueError('Expected both completed immutable inputs')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    model = (HERE / 'sim_pair_encoder.py').read_bytes()
    values = {k: globals()[k] for k in ('BLIND_REF', 'BLIND_SEAL', 'SPECTRA', 'FIT_SEAL', 'SEAL', 'PREDICTION',
                                       'ARMS', 'PANELS', 'VIEWS')}
    if candidate_adaptation:
        values.update(FIT_SEAL=ADAPT_SEAL, ARMS=CANDIDATE_ARMS)
    values['MODEL_SHA'] = sha256(model).hexdigest()
    source = '\n\n'.join((
        "import os,json,subprocess,sys\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom io import BytesIO\n"
        "from math import isfinite\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{key}={value!r}' for key, value in values.items()),
        model.decode(), *(getsource(fn) for fn in (checked, file_for, order, score_panels, blind_predict)),
        f'blind_predict(inputs,out,{blind_pin!r},{fit_ref!r},{fit_pin!r})\n',
    ))
    compile(source, slug, 'exec')
    metadata = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=[BLIND_REF, fit_ref],
                    competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f"{metadata['id']}/1", outputs=[SEAL, PREDICTION], model_sha256=values['MODEL_SHA'],
                runtime_sha256=sha256(source.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest(),
                mounts=metadata['kernel_sources'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blind-pin', required=True)
    parser.add_argument('--fit-ref', required=True)
    parser.add_argument('--fit-pin', required=True)
    parser.add_argument('--candidate-adaptation', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args()))))
