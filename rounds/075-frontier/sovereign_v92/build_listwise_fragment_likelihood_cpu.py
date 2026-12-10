"""Test spectrum likelihood relative to the other candidates in a frozen slate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_e217_paired_scan_cpu import pick_functions
from build_listwise_fragment_response_cpu import SLUG as RESPONSE_SLUG


SLUG = 'enveda-075-wave85-listwise-fragment-likelihood'
RESPONSE_PACKAGE_SHA = 'c2ff6491e4cb77756d26e6dc489724105fb9f0263d81aab1ab537e5fe6db6dfa'
RESPONSE_RECEIPT_SHA = '6f5c7181a81ecefed6216c826924062cf5f795ae587954a9d60b8c1b80f032d8'

LIKELIHOOD = r'''
CANDIDATE_WEIGHT = .75
BACKGROUND = 1e-4


def probabilities(spectrum, precursor, size):
    vector = fragment_vector(spectrum, precursor, size)
    total = float(vector.sum())
    return vector / total if total > 0. else vector


def peak_likelihood(scans, theoretical, parents):
    result = []
    for observed, candidates, precursor in zip(scans, theoretical, parents, strict=True):
        size = int(precursor / BIN_WIDTH) + 2
        profiles = np.asarray([probabilities(spectrum, precursor, size) for spectrum in candidates])
        average = profiles.mean(axis=0)
        # A peak absent from every prediction affects each candidate equally.
        log_ratio = np.log1p(CANDIDATE_WEIGHT * (profiles - average) / (average + BACKGROUND))
        result.append(log_ratio @ probabilities(observed, precursor, size))
    return np.mean(result, axis=0).tolist()


def score_likelihoods(jobs, predictions, verified):
    scores = {}
    for job in jobs:
        key = job['panel'], job['mid']
        anchor = verified.get(key)
        if anchor is None:
            continue
        scans = job['measured']
        parents = [scan[2] for scan in scans]
        theoretical = [[predictions[condition] for condition in group] for group in job['conditions']]
        if len(anchor['real']) != len(job['rivals']) or any(candidate is None for group in theoretical for candidate in group):
            raise ValueError(f'The Wave-83 candidate or spectrum alignment changed at {key}')
        result = dict(real=peak_likelihood([scan[-1] for scan in scans], theoretical, parents))
        if 'wrong' in anchor:
            donor = job['donor']
            if donor is None or donor[2] != anchor['donor']:
                raise ValueError(f'The Wave-83 matched spectra changed at {key}')
            result.update(donor=donor[2], wrong=peak_likelihood(donor[-2:], theoretical, parents))
        scores[key] = result
    if scores.keys() != verified.keys():
        raise ValueError('The verified Wave-83 candidate set and the new scores differ')
    return scores
'''

CACHED = r'''
condition_bytes = json.dumps(requests, separators=(',', ':'), allow_nan=False).encode()
if hashlib.sha256(condition_bytes).hexdigest() != CONDITION_PIN:
    raise ValueError('The ordering of the original 2,062 prediction conditions changed')
response_report = load_pinned(RESPONSE_MOUNT, 'listwise_fragment_response_report.json', RESPONSE_REPORT_PIN)
verified_rows = load_pinned(RESPONSE_MOUNT, 'listwise_fragment_response_blind.json', RESPONSE_FEATURE_PIN)
with gzip.open(find_file(RESPONSE_MOUNT,'listwise_fragment_response_predictions.json.gz'), 'rb') as archive:
    spectra = archive.read()
spectra_digest = hashlib.sha256(spectra).hexdigest()
if (spectra_digest != SPECTRA_PIN or spectra_digest != response_report['spectra_sha256']
        or hashlib.sha256(condition_bytes).hexdigest() != response_report['conditions_sha256']):
    raise ValueError('The Wave-83 prediction archive diverged from the verified receipt')
predictions = dict(zip(requests, json.loads(spectra), strict=True))
verified = {(row['panel'], row['mid']): row for row in verified_rows}
if len(verified) != 206:
    raise ValueError('The Wave-83 verified spectra changed')
measured = score_likelihoods(jobs, predictions, verified)
parity = response_report['parity']
runtime = dict(reused='qingyu1232/' + RESPONSE_MOUNT + '/2', inference_requests=0,
               candidate_weight=CANDIDATE_WEIGHT, background=BACKGROUND)
features = [dict(panel=panel, mid=mid, **value) for (panel, mid), value in measured.items()]
blind = json.dumps(features, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_fragment_likelihood_blind.json').write_bytes(blind)
print('[fragment-likelihood] sealed', len(features), hashlib.sha256(blind).hexdigest(), flush=True)
'''


def build(out, response, receipt):
    raw = (response / 'run.py').read_bytes()
    if sha256(raw).hexdigest() != RESPONSE_PACKAGE_SHA:
        raise ValueError('Expected the exact Wave-83 v2 package')
    archived = json.loads(receipt.read_bytes())
    if archived['ref'] != f'qingyu1232/{RESPONSE_SLUG}/2' or archived['report_sha256'] != RESPONSE_RECEIPT_SHA:
        raise ValueError('Expected the verified Wave-83 v2 receipt')
    source = raw.decode()
    initial = source[:source.index('\ndef response(low_high,')]
    metrics = pick_functions(source, ('response_features', 'decisions')).replace('response', 'likelihood')
    planning = source[source.index('\narchive = read_pin(REBASE_MOUNT,'):source.index('\npredicted, runtime = author_spectra(INPUT, requests)')]
    reporting = source[source.index('\nfor row in frozen:\n'):].replace('response', 'likelihood')
    settings = dict(RESPONSE_MOUNT=RESPONSE_SLUG, RESPONSE_REPORT_PIN=RESPONSE_RECEIPT_SHA,
                    RESPONSE_FEATURE_PIN=archived['feature_sha256'], SPECTRA_PIN=archived['spectra_sha256'],
                    CONDITION_PIN=archived['conditions_sha256'])
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n'.join((header, initial, metrics, LIKELIHOOD, planning, CACHED, reporting))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = json.loads((response / 'kernel-metadata.json').read_bytes())
    metadata.update(id=f'qingyu1232/{SLUG}', title=SLUG)
    metadata['kernel_sources'] += [f'qingyu1232/{RESPONSE_SLUG}/2']
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('out', 'response', 'receipt'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    build(**vars(parser.parse_args()))
