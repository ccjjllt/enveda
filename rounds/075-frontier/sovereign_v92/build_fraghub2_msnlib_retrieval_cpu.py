"""Measure source-held MSnLib retrieval from the FragHub2 release before label binding."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from build_deep_attrition_cpu import REBASE_SHA
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, RUNNER as PAIR, pick_functions
from build_fraghub2_release_cpu import FILES, RECORD, SLUG as RELEASE
from build_missing_catalogue_cpu import RUNNER as CATALOGUE
from build_native_forward_top5_cpu import NATIVE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave78-fraghub2-msnlib-retrieval'
ROOT = Path(__file__).resolve().parents[1]

RUNNER = r'''
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import file_digest
from io import TextIOWrapper
import base64
import csv
import re
import zlib
from zipfile import ZipFile


PROTON = 1.007276466621
ADDUCTS = {'[M+H]+': ('positive', PROTON), '[M-H]-': ('negative', -PROTON)}
BLOCKED = re.compile('enveda|evenda|casmi|nist|pseudo|merged|consensus', re.I)
DIRECT_USI = re.compile(r'mzspec:[^\s;]+:(?:scan|index):\d+', re.I)
MSNLIB_NAMES = {'msnlib', 'msnlibpositive', 'msnlibnegative'}
META_FIELDS = ('DATABASE_NAME','FILENAME','PREDICTED','MSLEVEL','PRECURSORMZ','PRECURSORTYPE',
               'SMILES','IONMODE','PEAKS_LIST','SPECTRUMID','COMMENT')
COPIES = []


def adduct(text):
    return re.sub(r'\]1([+-])$', r']\1', re.sub(r'\s+', '', text or ''))


def peak_array(text):
    if text.lstrip().startswith('['):
        raw = np.asarray(json.loads(text), dtype=float)
    else:
        raw = np.asarray([list(map(float, row.split())) for row in re.split(r'[;\n]+', text) if row.strip()])
    if raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all():
        raise ValueError('Unexpected two-column fragment list')
    return raw.T


def add_views(panel_mounts, archive):
    views = defaultdict(list)
    COPIES.clear()
    for panel, mount in panel_mounts.items():
        frame = pd.read_parquet(find_file(mount, 'effective_query_spectra.parquet'))
        for r in frame.itertuples(index=False):
            form = adduct(r.adduct)
            if form not in ADDUCTS or not math.isfinite(float(r.precursor_mz)):
                continue
            mid = str(r.molecule_id)
            if mid not in archive[panel]:
                raise ValueError('Archived query has no frozen slate')
            mz = float(r.precursor_mz)
            raw = (np.asarray(r.ms2_mzs, dtype=float), np.asarray(r.ms2_normalized_intensities, dtype=float))
            x, y = raw
            keep = np.isfinite(x) & np.isfinite(y) & (x >= 20.) & (x < mz - .5) & (y > 0)
            if keep.sum() < 4:
                continue
            order = np.argsort(-y[keep], kind='stable')[:120]
            views[form].append((mz, panel, mid, (x[keep][order], y[keep][order])))
            COPIES.append((mz, *peaks(*raw, mz)))
    for rows in views.values():
        rows.sort(key=lambda row: row[:3])
    return views


@lru_cache(maxsize=20_000)
def structure(text):
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    return official_digest_and_scaf(text)[0], ExactMolWt(mol)


def scan(path, info, views, leaders):
    counts, origins, sources, unsupported = Counter(), Counter(), Counter(), Counter()
    axes = {form: [ref[0] for ref in rows] for form, rows in views.items()}
    with ZipFile(path) as archive:
        with archive.open(info['member']) as member, TextIOWrapper(member, encoding='utf-8-sig', newline='') as stream:
            csv.field_size_limit(16 << 20)
            reader = csv.DictReader(stream, delimiter=info['delimiter'])
            if list(reader.fieldnames) != info['columns'] or not set(META_FIELDS) <= set(reader.fieldnames):
                raise ValueError('The ranked source metadata schema is not the official staged export')
            for row in reader:
                db = row['DATABASE_NAME'] or '<missing>'
                origins[db] += 1
                db_key = re.sub(r'[^a-z0-9]', '', db.lower())
                if db_key not in MSNLIB_NAMES:
                    continue
                source = (row['FILENAME'] or '').replace('\\', '/').rsplit('/', 1)[-1]
                sources[source] += 1
                sid = row['SPECTRUMID'] or ''
                comment = row['COMMENT'] or ''
                trace = ' '.join((source, sid, comment))
                if BLOCKED.search(trace) or not DIRECT_USI.search(trace):
                    counts['non_native_or_no_single_scan_usi'] += 1
                    continue
                predicted = (row['PREDICTED'] or '').strip().lower()
                level = (row['MSLEVEL'] or '').strip().lower()
                if predicted not in ('false', '0', 'no') or level not in ('2', 'ms2'):
                    counts['not_confirmed_experimental_ms2'] += 1
                    continue
                form = adduct(row['PRECURSORTYPE'])
                if form not in axes or (row['IONMODE'] or '').lower().strip() != ADDUCTS[form][0]:
                    counts['unsupported_adduct'] += 1
                    continue
                try:
                    precursor = float(row['PRECURSORMZ'])
                except (ValueError, TypeError):
                    counts['invalid_precursor'] += 1
                    continue
                if not math.isfinite(precursor) or precursor <= 25.:
                    counts['invalid_precursor'] += 1
                    continue
                axis = axes[form]
                nearby = views[form][bisect_left(axis, precursor * (1. - 1e-5)):
                                     bisect_right(axis, precursor * (1. + 1e-5))]
                if not nearby:
                    counts['outside_all_query_windows'] += 1
                    continue
                try:
                    candidate = structure(row['SMILES'])
                    pair = peak_array(row['PEAKS_LIST'])
                except (AssertionError, RuntimeError, ValueError, TypeError) as exc:
                    unsupported[type(exc).__name__] += 1
                    continue
                if candidate is None or abs(candidate[1] + ADDUCTS[form][1] - precursor) > precursor * 1e-5:
                    counts['structure_mass_mismatch'] += 1
                    continue
                if copied_spectrum(precursor, *pair):
                    counts['near_copy'] += 1
                    continue
                counts['scored_reference_spectra'] += 1
                for mass, panel, mid, query in nearby:
                    for arm, measured in (('real',query), ('shift',(query[0] + .073,query[1]))):
                        score = entropy_similarity(measured, pair, mass)
                        if score is None:
                            continue
                        candidates = leaders[arm][panel, mid]
                        previous = candidates.get(candidate[0])
                        if previous is None or score > previous[0]:
                            candidates[candidate[0]] = (score, sid, source)
    return dict(rows=sum(origins.values()), origins=dict(origins), msnlib_files=dict(sources.most_common(30)),
                msnlib_counts=dict(counts), unsupported=dict(unsupported))


def top_hit(candidates):
    if not candidates:
        return None
    ordered = sorted(candidates.items(), key=lambda item: (-item[1][0], item[0]))
    key, (score, accession, source) = ordered[0]
    margin = score - (ordered[1][1][0] if len(ordered) > 1 else 0.)
    return dict(key=key, score=score, margin=margin, accession=accession, file=source,
                eligible=score >= .90 and margin >= .08)


def rank_value(order, truth):
    return 1. / (order.index(truth) + 1) if truth in order else 0.


def apply_candidate(order, hit, slot):
    suffix = [key for key in order if key != hit['key']]
    suffix.insert(min(slot, len(suffix)), hit['key'])
    return suffix[:25]


asset = find_file(ASSET_SLUG, 'fraghub2_release_report.json')
manifest_raw = asset.read_bytes()
manifest = json.loads(manifest_raw)
if (manifest['status'] != 'MATERIALIZED' or manifest['record'] != RECORD
        or manifest['competition_inputs'] or set(manifest['files']) != set(FILES)):
    raise ValueError('The upstream public release manifest differs')
archive_raw = zlib.decompress(base64.b64decode(ARCHIVE_B64))
if hashlib.sha256(archive_raw).hexdigest() != ARCHIVE_PIN:
    raise ValueError('Historical candidate slate digest differs')
archive = json.loads(archive_raw)
views = add_views(PANELS, archive)
leaders = {arm: defaultdict(dict) for arm in ('real','shift')}
sources = {}
for name, (md5, _) in FILES.items():
    info = manifest['files'][name]
    path = asset.with_name(name)
    with path.open('rb') as handle:
        digest = file_digest(handle, 'sha256').hexdigest()
    if info['md5'] != md5 or path.stat().st_size != info['compressed_bytes'] or digest != info['sha256']:
        raise ValueError(f'Mounted source differs from the official release: {name}')
    sources[name] = scan(path, info, views, leaders)
    print('[fraghub2-retrieval] source', name, json.dumps(sources[name]), flush=True)
roster = [(panel, mid) for panel in PANELS for mid in archive[panel]]
if len(roster) != 217:
    raise ValueError('Expected the fixed two-fold Enveda benchmark')
blind = {(panel, mid): {arm: top_hit(hits[panel, mid]) for arm, hits in leaders.items()} for panel, mid in roster}
payload = json.dumps([dict(panel=p, mid=m, **blind[p,m]) for p,m in roster],
                     sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'fraghub2_msnlib_retrieval_blind.json').write_bytes(payload)
print('[fraghub2-retrieval] sealed', hashlib.sha256(payload).hexdigest(), flush=True)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
labels_by_panel = {panel: labels(mount, compact)[0] for panel, mount in PANELS.items()}
grades = defaultdict(Counter)
for panel, mid in roster:
    case = archive[panel][mid]
    old = case['slates']['vtchk_v90s2_e1']
    truth = labels_by_panel[panel][mid][0]
    library = case['meta']['library_max']
    protected = library is None or library >= .825 or case['meta']['apex_hit']
    for cohort in (panel, 'enveda'):
        stats = grades[cohort]
        stats['n'] += 1
        base = rank_value(old, truth)
        stats['base_rr'] += base
        for arm, hit in blind[panel, mid].items():
            stats[arm + '_available'] += hit is not None
            stats[arm + '_true_first'] += bool(hit and hit['key'] == truth)
            stats[arm + '_new_truth'] += bool(hit and hit['key'] == truth and not base)
            if hit is None or not hit['eligible'] or protected:
                continue
            stats[arm + '_qualified'] += 1
            for slot in (0,4):
                proposed = rank_value(apply_candidate(old, hit, slot), truth)
                stats[f'{arm}_rank{slot + 1}_delta'] += proposed - base
for stats in grades.values():
    for key in ['base_rr', *(f'{arm}_rank{slot}_delta' for arm in ('real','shift') for slot in (1,5))]:
        stats[key] /= stats['n']
report = dict(status='SCORED', competition_submission=False, votes_sha256=hashlib.sha256(payload).hexdigest(),
              release_sha256=hashlib.sha256(manifest_raw).hexdigest(), rebase_sha256=REBASE_SHA, source_reports=sources,
              grades={key: dict(value) for key,value in grades.items()}, elapsed_s=round(time.monotonic()-START, 3))
(OUT / 'fraghub2_msnlib_retrieval_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[fraghub2-retrieval] complete', json.dumps(report['grades']), flush=True)
'''


def compact_archive(baseline):
    original = baseline.read_bytes()
    if sha256(original).hexdigest() != REBASE_SHA:
        raise ValueError('Expected the independently archived Wave-20 baseline')
    panels = json.loads(original)
    replay = {panel: {mid: dict(meta={key: row['meta'][key] for key in ('library_max', 'apex_hit')},
                               slates={'vtchk_v90s2_e1': row['slates']['vtchk_v90s2_e1']})
                      for mid, row in panels[panel].items()} for panel in PANEL_SOURCES}
    if sum(map(len, replay.values())) != 217:
        raise ValueError('Expected just the 217 historical Enveda evaluations')
    return json.dumps(replay, separators=(',', ':'), allow_nan=False).encode()


def build(out, baseline):
    raw = compact_archive(baseline)
    mask = (ROOT / 'four_arm/baseline/reference_mask.py').read_text()
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature'))))
    settings = dict(HELPERS=helpers, ASSET_SLUG=RELEASE, RECORD=RECORD, FILES=FILES, REBASE_SHA=REBASE_SHA,
                    ARCHIVE_PIN=sha256(raw).hexdigest(), ARCHIVE_B64=base64.b64encode(zlib.compress(raw, 9)).decode(),
                    PANELS={p: ref.split('/')[1] for p, ref in PANEL_SOURCES.items()})
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    code = '\n'.join((header, preamble, pick_functions(CATALOGUE, ('labels',)),
                      pick_functions(mask, ('peaks','copied_spectrum')),
                      pick_functions(NATIVE.split('\ndef native_scores(', 1)[0], ('entropy_similarity',)), RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    enable_tpu=False, docker_image=CPU_IMAGE, competition_sources=[],
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[f'zhuating/{RELEASE}/1', *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    build(**vars(parser.parse_args()))
