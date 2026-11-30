"""Replay the sealed Main five on individual measured spectra and matched wrong peaks."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-native-head-main-scans'
SOURCE_REF = 'jiyujia/enveda-075-native-head-main-c41/1'
MAIN_SEAL = '21593fc771447d9b181daa54596da064edc0e5f3baf9aa6f4a18a641b66bd204'
SEAL = 'native_head_main_scan_seal.json'
PREDICTIONS = 'native_head_main_scan_predictions.json'
DETAILS = 'native_head_main_scan_evidence.json'
ARMS = ('stock', 'aggregate', 'single_mean', 'replicated', 'wrong_replicated')
LANES = ('ice', 'gl')
LIBRARY, MATCH_PPM, MARGIN = .825, 10., .05
POLICY = (
    'The sealed Main stock and top five physical candidates are unchanged. A swap only uses an original '
    'same-formula contender and unique official identities in a weak-library row with at least two distinct '
    'measured peak arrays. Normalize margins by the p90-p10 span of common top-five model scores. Require '
    'a margin of at least 0.05 in both model aggregates, both means of single-scan normalized margins, '
    'or every distinct scan and both models, respectively. An exact-energy, same-device and adduct donor '
    'within 10 ppm can replace the peaks only. The Main archive does not include an APEX stage.'
)


def peak_signature(scan):
    peaks = list(zip(scan['mz'], scan['it'], strict=True))
    if not peaks or any(not isfinite(mz) or not isfinite(it) for mz, it in peaks):
        raise ValueError('An original accepted scan has invalid peak evidence')
    return sha256(json.dumps(sorted(peaks), separators=(',', ':')).encode()).hexdigest()


def energy_signature(scan):
    ev, original, unit = scan['ce_ev'], scan['ce_orig'], scan['ce_units']
    if (not isinstance(unit, str) or unit.strip().casefold() in {'', 'unknown', 'none', 'na'}
            or not isinstance(ev, list) or not ev or not all(finite(value) for value in ev)):
        return None
    return json.dumps([ev, str(original), unit], separators=(',', ':'), allow_nan=False)


def distinct_scans(request):
    unique = {}
    for scan in request['spectra']:
        if (scan['adduct'] != '[M+H]+' or scan['mode'] != 'positive'
                or not isfinite(scan['prec']) or scan['prec'] <= 0):
            raise ValueError('A native physical request departed from the measured H+ scope')
        unique.setdefault(peak_signature(scan), scan)
    return tuple(sorted(unique.items(), key=lambda item: (
        item[1]['instrument'], energy_signature(item[1]) or '', item[1]['prec'], item[0])))


def wrong_scans(spectra):
    profiles = defaultdict(list)
    for mid, scans in spectra.items():
        profile = tuple((s['adduct'], s['instrument'], energy_signature(s)) for _, s in scans)
        if len(profile) >= 2 and all(row[-1] is not None for row in profile):
            profiles[profile].append(mid)
    donors = {}
    for members in profiles.values():
        for mid in members:
            candidates = []
            recipient = spectra[mid]
            for other in members:
                donor = spectra[other]
                if mid == other or {pin for pin, _ in recipient} & {pin for pin, _ in donor}:
                    continue
                pairs = list(zip(recipient, donor, strict=True))
                gaps = [1e6 * abs(s['prec'] - t['prec']) / s['prec'] for (_, s), (_, t) in pairs]
                if max(gaps) <= MATCH_PPM:
                    candidates.append((max(gaps), sum(gaps), other))
            if candidates:
                max_gap, _, other = min(candidates)
                pairs = zip(recipient, spectra[other], strict=True)
                donors[mid] = (other, max_gap, [dict(s, mz=t['mz'], it=t['it']) for (_, s), (_, t) in pairs])
    return donors


def normalized_gaps(stock, scores):
    import numpy as np

    common = [i for i, s in enumerate(stock[:5]) if all(finite(scores[m].get(s)) for m in LANES)]
    if len(common) < 2 or common[0] != 0:
        return {}
    values = np.array([[scores[m][stock[i]] for m in LANES] for i in common])
    lo, hi = np.quantile(values, [.10, .90], axis=0)
    if not all(hi > lo):
        return {}
    gaps = np.clip((values - values[0]) / (hi - lo), -5., 5.)
    return {i: list(map(float, value)) for i, value in zip(common, gaps, strict=True)}


def compare(eligible, views, combine):
    choices = []
    for slot in eligible:
        scores = [view.get(slot) for view in views]
        if not scores or any(score is None for score in scores):
            continue
        margin = min(combine(values) for values in zip(*scores, strict=True))
        if margin >= MARGIN:
            choices.append((margin, -slot))
    return -max(choices)[1] if choices else 0


def mean(values):
    return sum(values) / len(values)


def prepare(rows, requests, original, identify):
    spectra = {mid: distinct_scans(item) for mid, item in requests.items()}
    donors = wrong_scans(spectra)
    cases, plan, evidence = {}, [], {}
    for mid, row in sorted(rows.items()):
        request = requests.get(mid)
        score = {m: original[m].get(mid, {}) for m in LANES}
        case = make_case(mid, row, 'main', request, score, identify)
        scans = spectra.get(mid, ())
        if request and request['cands'] != case['stock'][:5]:
            raise ValueError(f'Single-scan request would change the fixed Main five at {mid}')
        library = row['library_similarity']
        guarded = not finite(library) or library >= LIBRARY
        eligible = [i for i in case['gaps'] if i and case['formulas'][i] == case['formulas'][0]
                    and case['formulas'][0]] if len(scans) >= 2 and not guarded else []
        donor = donors.get(mid) if eligible else None
        cases[mid] = dict(stock=case['stock'], slots=dict.fromkeys(ARMS, 0), eligible=eligible,
                          n_spectra=len(scans), n_energies=len({energy_signature(s) for _, s in scans} - {None}),
                          wrong_donor=donor[0] if donor else None, library_guard=guarded)
        if not eligible:
            continue
        view_scans = {'real': [s for _, s in scans], 'wrong': donor[2] if donor else []}
        views = {kind: [f'{mid}_{kind}_{i}' for i in range(len(values))] for kind, values in view_scans.items()}
        for kind, values in view_scans.items():
            plan.extend(dict(mid=view_id, spectra=[scan], cands=request['cands'])
                        for view_id, scan in zip(views[kind], values, strict=True))
        cases[mid]['slots']['aggregate'] = compare(eligible, [case['gaps']], min)
        evidence[mid] = dict(views=views, original_peak_sha256=[pin for pin, _ in scans],
                             wrong_peak_sha256=[peak_signature(s) for s in view_scans['wrong']],
                             wrong_max_ppm=donor[1] if donor else None, aggregate=case['gaps'])
    return cases, plan, evidence


def predict(inputs, out, source):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(any(inputs.rglob(name)) for name in ('native_head_training_labels.json',
            'native_head_fit_labels.json', 'native_head_validation_labels.json')):
        raise ValueError('A label file is visible inside the single-scan predictor')
    rows, requests, original, original_pin = read_native(inputs, source)
    if len(requests) != 512 or sum(len(row['spectra']) for row in requests.values()) != 988:
        raise ValueError('The exact measured Main physical request population is incomplete')
    cases, jobs, evidence = prepare(rows, requests, original, identity_function())
    if not jobs:
        raise ValueError('No independent scan comparisons within the frozen Main five')
    with TemporaryDirectory(prefix='main-scan-forward-') as directory:
        work = Path(directory)
        wire = json.dumps(jobs).encode()
        request = work / 'request.json'
        request.write_bytes(wire)
        queries = {mid: dict(spectra_sha256=sha256(raw).hexdigest())
                   for mid, raw in spectral_array_bytes(request).items()}
        plan = dict(request_bytes=wire, queries=queries)
        packages = mounted_models(inputs)
        _claw_preseed_site(str(packages['ice']), str(work / 'ice_site'))
        scores, models = run_depth_models(plan, work=work, inputs=inputs, deadline=monotonic() + 7200,
                                          spectral_array_bytes=spectral_array_bytes)
    for mid, record in evidence.items():
        case = cases[mid]
        record['gaps'] = {kind: [normalized_gaps(case['stock'], {m: scores[m][vid] for m in LANES})
                                for vid in views] for kind, views in record['views'].items()}
        real, wrong = (record['gaps'][kind] for kind in ('real', 'wrong'))
        case['slots'].update(single_mean=compare(case['eligible'], real, mean),
                             replicated=compare(case['eligible'], real, min),
                             wrong_replicated=compare(case['eligible'], wrong, min))
    prediction_pin = write_json(out / PREDICTIONS, cases)
    evidence_pin = write_json(out / DETAILS, evidence)
    counts = dict(two_distinct=sum(r['n_spectra'] >= 2 for r in cases.values()), eligible=len(evidence),
                  wrong_matched=sum(bool(r['wrong_donor']) for r in cases.values()),
                  requests=len(jobs), physical_candidates=sum(len(job['cands']) for job in jobs),
                  actions={arm: sum(bool(r['slots'][arm]) for r in cases.values()) for arm in ARMS})
    seal = dict(status='sealed', competition_submission=False, labels_exported=False, cases=512, scans=988,
                source_ref=source['ref'], source_seal_sha256=source['pin'], roster_sha256=source['blind']['roster_sha256'],
                original_request_sha256=original_pin, prediction_sha256=prediction_pin, evidence_sha256=evidence_pin,
                arms=list(ARMS), policy=POLICY, coverage=counts, models=models)
    write_json(out / SEAL, seal)
    print(json.dumps(counts), flush=True)


def build(out):
    from native_head_main_c41 import BASE, authored, definition, exact

    receipt = json.loads((REFS / '075-native-head-main-listwise-2026-11-29.json').read_bytes())
    if receipt['native_ref'] != SOURCE_REF or receipt['native_seal_sha256'] != MAIN_SEAL:
        raise ValueError('The native Main source differs from the pinned roster')
    custody = dict(receipt['native_seal']['blind'])
    custody['pin'] = custody.pop('seal_sha256')
    source = dict(ref=SOURCE_REF, pin=MAIN_SEAL, blind=custody, stem='native_head_main_c41',
                  native_dir='native_head_main_c41_native', custody='blind')
    blocks, base_meta, _ = authored(BASE)
    code = dict(blocks)
    scratch = HERE.parent / 'virtual_np'
    common = run_path(str(scratch / 'build.py'))
    worker = exact((HERE / 'v80_depth_forward.py').read_text(), 'from v80_depth_apply import finite_score',
                   'from math import isfinite\n\ndef finite_score(x):\n    return type(x) in (int, float) and isfinite(x)')
    constants = ('SEAL', 'PREDICTIONS', 'DETAILS', 'ARMS', 'LANES', 'LIBRARY', 'MATCH_PPM', 'MARGIN', 'POLICY')
    runtime = '\n\n'.join((
        'import json, subprocess, sys, glob, os\nfrom collections import defaultdict, Counter\n'
        'from functools import lru_cache\nfrom hashlib import file_digest, sha256\nfrom math import isfinite\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE / 'native_head_listwise.py', ('finite', 'ids_hash', 'read_native', 'make_case')),
        functions(scratch / 'c39_request_cache.py', ('identity_function', 'write_json')),
        functions(scratch / 'build_final_native_outsider_mb110_depth50.py', ('spectral_array_bytes',)),
        definition(code[26], 'simulator_rdkit_wheel'), code[41],
        functions(Path(__file__), ('peak_signature', 'energy_signature', 'distinct_scans', 'wrong_scans',
                                   'normalized_gaps', 'compare', 'mean', 'prepare', 'predict')),
        'HEAD = 5\nwith TemporaryDirectory(prefix="main-scan-worker-") as directory:\n'
        f'    Path(directory, "worker.py").write_text({worker!r})\n'
        '    sys.path.insert(0, directory)\n    from worker import mounted_models, run_depth_models\n'
        f'    predict(inputs, out, {source!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta = dict(id='jiyujia/' + SLUG, title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=['dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9', common['WHEEL'] + '/1'],
                kernel_sources=[SOURCE_REF], model_sources=[], machine_shape='NvidiaTeslaT4',
                docker_image=base_meta['docker_image'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256((out / 'kernel-metadata.json').read_bytes()).hexdigest(),
                kernel_sources=meta['kernel_sources'], dataset_sources=meta['dataset_sources'],
                output=[SEAL, PREDICTIONS, DETAILS])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args().out)))
