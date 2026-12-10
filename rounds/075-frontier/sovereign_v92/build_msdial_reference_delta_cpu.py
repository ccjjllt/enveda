"""Measure the author MS-DIAL standard kit against frozen Enveda rankings."""

import argparse
import json
from pathlib import Path

from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, RUNNER as PAIR, pick_functions
from build_missing_catalogue_cpu import RUNNER as CATALOGUE
from build_native_forward_top5_cpu import NATIVE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave88-msdial-reference-delta'
ROOT = Path(__file__).resolve().parents[1]

RUN = r'''
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import md5, sha256
import re
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

PROTON = 1.007276466621
IONS = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.9892207}
FILES = {
    'pos': ('MSMS-Public_experimentspectra-pos-VS19.msp', 'a7d8c104f0e9efdd4d9049cf3c27314f'),
    'neg': ('MSMS-Public_experimentspectra-neg-VS19.msp', '09fc2df5300a38deeda32a2ba3bf55e4'),
}
RECORD = '13261737'
COPIES = []
EXCLUDED = re.compile(r'\b(?:nist|casmi|enveda|evenda|in[- ]?silico|predicted|consensus|merged)\b', re.I)
ACCESSION = re.compile(r'\b(?:MSBNK-[\w.-]+|CCMSLIB\d+|MSV\d+|mzspec:[^\s;"]+|10\.\d{4,9}/[^\s;"]+)\b', re.I)
LINKS = re.compile(r'https?://[^\s;"]+', re.I)


def adduct(value):
    return re.sub(r'\]1([+-])$', r']\1', re.sub(r'\s+', '', str(value or '')))


def download(path, expected):
    url = f'https://zenodo.org/api/records/{RECORD}/files/{path.name}/content'
    digest, strong = md5(usedforsecurity=False), sha256()
    with urlopen(Request(url, headers={'User-Agent': 'MS-DIAL-standard-kit-retrieval'}), timeout=90) as response:
        with path.open('wb') as out:
            for block in iter(lambda: response.read(1 << 20), b''):
                if out.tell() + len(block) > 350_000_000:
                    raise ValueError(f'MSP file exceeds known transfer size: {path.name}')
                digest.update(block)
                strong.update(block)
                out.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected Zenodo checksum: {path.name}')
    return dict(url=url, bytes=path.stat().st_size, md5=expected, sha256=strong.hexdigest())


def records(path):
    fields, spectra, remaining = {}, [], 0
    with path.open(encoding='utf-8-sig', errors='replace') as stream:
        for raw in stream:
            line = raw.strip()
            if not line:
                continue
            key, sep, value = line.partition(':')
            if remaining:
                x, y, *_ = line.split()
                spectra.append((float(x), float(y)))
                remaining -= 1
                if not remaining:
                    yield fields, spectra
                    fields, spectra = {}, []
            elif sep:
                key = key.strip().lower().replace(' ', '')
                fields[key] = value.strip()
                if key in ('numpeaks', 'numpeak'):
                    remaining = int(value)
                    if not remaining:
                        fields, spectra = {}, []
    if remaining:
        raise ValueError(f'Incomplete MSP record: {path.name}')


@lru_cache(maxsize=16000)
def structure(text):
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    key, _ = official_digest_and_scaf(text)
    return (key, ExactMolWt(mol)) if key else None


def query_views(archive):
    views = defaultdict(list)
    for panel, mount in PANELS.items():
        frame = pd.read_parquet(find_file(mount, 'effective_query_spectra.parquet'))
        for row in frame.itertuples(index=False):
            form, precursor = adduct(row.adduct), float(row.precursor_mz)
            if form not in IONS or not math.isfinite(precursor):
                continue
            mid = str(row.molecule_id)
            state = archive[panel][mid]['meta']
            spectrum = np.asarray(row.ms2_mzs), np.asarray(row.ms2_normalized_intensities)
            COPIES.append((precursor, *peaks(*spectrum, precursor)))
            mass, intensity = peaks(*spectrum, precursor)
            if len(mass) < 8 or state['library_max'] is None or state['library_max'] >= .825 or state['apex_hit']:
                continue
            views[form].append((precursor, panel, mid, spectrum))
    return {form: sorted(values, key=lambda value: value[:3]) for form, values in views.items()}


def measure(path, views, leaders):
    counts, headers, origin_examples = Counter(), Counter(), {}
    axes = {form: [row[0] for row in matches] for form, matches in views.items()}
    for ordinal, (fields, fragments) in enumerate(records(path), 1):
        counts['records'] += 1
        headers.update(fields.keys())
        trace = ' '.join(fields.get(field, '') for field in (
            'comment', 'comments', 'database', 'source', 'db#', 'spectrumid', 'reference', 'splash', 'filename'))
        if EXCLUDED.search(trace):
            counts['excluded_source'] += 1
            continue
        source = ACCESSION.search(trace)
        if source:
            family = source[0].split('-')[0].split(':')[0].split('/')[0]
            counts['source_accession'] += 1
            origin_examples.setdefault(family[:20], source[0][:160])
        for link in LINKS.findall(trace):
            host = link.split('/')[2] if len(link.split('/')) >= 3 else ''
            if host:
                counts[f'link_host:{host.lower()[:64]}'] += 1
        form = adduct(fields.get('precursortype') or fields.get('adduct'))
        if form not in axes or len(fragments) < 8:
            continue
        try:
            precursor = float(fields.get('precursormz') or 'nan')
        except ValueError:
            continue
        if not math.isfinite(precursor):
            continue
        axis = axes[form]
        low, high = bisect_left(axis, precursor * .99999), bisect_right(axis, precursor * 1.00001)
        if low == high:
            continue
        counts['matched_mass_windows'] += 1
        text = fields.get('smiles', '').strip('"')
        try:
            identity = structure(text) if text else None
        except (AssertionError, RuntimeError, ValueError):
            identity = None
        if identity is None or abs(identity[1] + IONS[form] - precursor) > precursor * 1e-5:
            counts['missing_structure_or_mass_disagreement'] += 1
            continue
        candidate, _ = identity
        spectrum = tuple(np.asarray(fragments).T)
        if copied_spectrum(precursor, *spectrum):
            counts['near_copy'] += 1
            continue
        if len(peaks(*spectrum, precursor)[0]) < 8:
            continue
        counts['scored_reference_spectra'] += 1
        counts['scored_traceable_spectra'] += int(source is not None)
        scope = ('experimental', 'with_accession') if source else ('experimental',)
        for mass, panel, mid, query in views[form][low:high]:
            for arm, measured in (('real', query), ('shift', (query[0] + .073, query[1]))):
                score = entropy_similarity(measured, spectrum, mass)
                if score is None:
                    continue
                for tier in scope:
                    candidates = leaders[panel, mid, tier, arm]
                    if candidate not in candidates or score > candidates[candidate][0]:
                        candidates[candidate] = (score, path.name, ordinal, source[0] if source else None)
    return dict(counts=counts, headers=headers, accession_examples=origin_examples)


def apply(order, ranked):
    if not ranked or ranked[0][1][0] < .85 or (len(ranked) > 1 and ranked[0][1][0] - ranked[1][1][0] < .10):
        return order
    key = ranked[0][0]
    return ([key] + [other for other in order if other != key])[:25]


def rr(order, key):
    return 1. / (1 + order.index(key)) if key in order else 0.


archive = read_pin(REBASE_MOUNT,'deep_rebase_baseline_slates.json', REBASE_SHA)
views = query_views(archive)
leaders = defaultdict(dict)
source_reports = {}
with TemporaryDirectory(prefix='msdial-reference-') as scratch:
    for name, checksum in FILES.values():
        path = Path(scratch) / name
        source_reports[name] = dict(file=download(path, checksum), **measure(path, views, leaders))
        path.unlink()
        print('[msdial-reference-delta] measured', name, source_reports[name]['counts'], flush=True)

tally = defaultdict(Counter)
predictions = []
for panel, mount in PANELS.items():
    for mid, state in archive[panel].items():
        base = state['slates']['vtchk_v90s2_e1']
        scopes = {}
        for tier in ('experimental', 'with_accession'):
            scopes[tier] = {}
            for arm in ('real', 'shift'):
                ranked = sorted(leaders[panel, mid, tier, arm].items(), key=lambda kv: (-kv[1][0], kv[0]))
                scopes[tier][arm] = dict(order=apply(base, ranked), candidates=ranked)
        predictions.append(dict(panel=panel, mid=mid, base=base, scopes=scopes))
payload = json.dumps(predictions, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'msdial_reference_predictions.json').write_bytes(payload)
pin = sha256(payload).hexdigest()
print('[msdial-reference-delta] sealed', pin, flush=True)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truth = {name: labels(mount, compact)[0] for name, mount in PANELS.items()}
for row in predictions:
    panel, mid, base = row['panel'], row['mid'], row['base']
    key = truth[panel][mid][0]
    for tier, ranks in row['scopes'].items():
        for arm, details in ranks.items():
            order = details['order']
            delta = rr(order, key) - rr(base, key)
            for group in (panel, 'enveda'):
                stats = tally[f'{group}:{tier}:{arm}']
                stats['n'] += 1
                stats['truth_in_reference_candidates'] += key in dict(details['candidates'])
                stats['eligible_reference_candidates'] += len(details['candidates'])
                stats['changed'] += order != base
                stats['top1_fixed'] += base[0] != key and order[0] == key
                stats['top1_broken'] += base[0] == key and order[0] != key
                stats['mrr_delta_sum'] += delta
for stats in tally.values():
    stats['mrr_delta'] = stats['mrr_delta_sum'] / stats['n']
report = dict(status='SCORED', competition_submission=False, author_record=RECORD, rebase_sha256=REBASE_SHA,
              predictions_sha256=pin, source_reports=source_reports, query_spectra={k: len(v) for k, v in views.items()},
              result=tally, elapsed_s=round(time.monotonic() - START, 3))
data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode()
(OUT / 'msdial_reference_report.json').write_bytes(data)
print('[msdial-reference-delta] complete', sha256(data).hexdigest(), flush=True)
'''


def build(out):
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature'))))
    settings = dict(HELPERS=helpers, REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA,
                    PANELS={panel: ref.split('/')[1] for panel, ref in PANEL_SOURCES.items()})
    mask = (ROOT / 'four_arm/baseline/reference_mask.py').read_text()
    code = '\n'.join(('\n'.join(f'{k} = {v!r}' for k, v in settings.items()), preamble,
                      pick_functions(ATTRITION, ('read_pin',)), pick_functions(CATALOGUE, ('labels',)),
                      pick_functions(mask, ('peaks', 'copied_spectrum')),
                      pick_functions(NATIVE.split('\ndef native_scores(', 1)[0], ('entropy_similarity',)), RUN))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=CPU_IMAGE,
                    competition_sources=[],
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[REBASE, *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
