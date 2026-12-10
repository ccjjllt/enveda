"""Test measured single-scan MSnLib spectra under the same held-out retrieval protocol."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib

from build_deep_attrition_cpu import REBASE_SHA
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, RUNNER as PAIR, pick_functions
from build_fraghub2_msnlib_retrieval_cpu import ROOT, RUNNER as REPLAY, compact_archive
from build_missing_catalogue_cpu import RUNNER as CATALOGUE
from build_msnlib_direct_assets_cpu import SLUG as ASSETS, SOURCE as AUTHOR
from build_native_forward_top5_cpu import NATIVE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave81-msnlib-direct-retrieval'

RUNNER = r'''
import base64
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import file_digest
from math import isfinite
import re
import zlib

PROTON = 1.007276466621
ADDUCTS = {'[M+H]+': ('positive', PROTON), '[M-H]-': ('negative', -PROTON)}
COPIES = []


def mgf(path, polarity, counts):
    fields = None
    with path.open(encoding='utf-8-sig') as stream:
        for raw in stream:
            line = raw.strip()
            if line == 'BEGIN IONS':
                if fields is not None:
                    raise ValueError(f'Nested spectrum in {path.name}')
                fields, peaks = {}, []
            elif line == 'END IONS':
                if fields is None:
                    raise ValueError(f'Unexpected closing spectrum in {path.name}')
                status, record = native_record(fields, len(peaks), path.name, path.stem, polarity)
                counts[status] += 1
                fields = None
                if record is not None:
                    yield record, peaks
            elif line and fields is not None:
                if '=' in line:
                    key, value = line.split('=', 1)
                    fields[key.upper().strip()] = value.strip()
                elif float_pair(line):
                    peaks.append(tuple(map(float,line.split()[:2])))
    if fields is not None:
        raise ValueError(f'Unexpected end of spectrum in {path.name}')


def scan_native(path, polarity, views, leaders, near_copies):
    counts = Counter()
    axes = {form:[item[0] for item in rows] for form,rows in views.items()}
    for record, fragments in mgf(path, polarity, counts):
        form = adduct(record['adduct'])
        if form not in axes or ADDUCTS[form][0] != polarity:
            counts['outside_native_proton_or_deproton_protocol'] += 1
            continue
        prec = record['precursor_mz']
        axis = axes[form]
        nearby = views[form][bisect_left(axis,prec * (1. - 1e-5)):bisect_right(axis,prec * (1. + 1e-5))]
        if not nearby:
            counts['outside_query_windows'] += 1
            continue
        shift = ADDUCTS[form][1]
        if abs(record['exact_mass'] + shift - prec) > prec * 1e-5:
            counts['recorded_mass_mismatch'] += 1
            continue
        try:
            candidate = structure(record['smiles'])
        except (AssertionError, RuntimeError, ValueError):
            candidate = None
        if candidate is None or abs(candidate[1] + shift - prec) > prec * 1e-5:
            counts['structure_mass_mismatch'] += 1
            continue
        pair = np.asarray(fragments,dtype=float).T
        if copied_spectrum(prec,*pair):
            counts['near_copy'] += 1
            for _, panel, mid, _ in nearby:
                near_copies[panel, mid].add(candidate[0])
            continue
        counts['scored_reference_spectra'] += 1
        sid = record['usi'] or f"{record['raw_file']}:{record['scan']}"
        for mass, panel, mid, query in nearby:
            for arm, measured in (('real',query),('shift',(query[0] + .073,query[1]))):
                score = entropy_similarity(measured,pair,mass)
                if score is None:
                    continue
                hits = leaders[arm][panel,mid]
                old = hits.get(candidate[0])
                if old is None or score > old[0]:
                    hits[candidate[0]] = (score,sid,path.name)
    return dict(counts)


asset = find_file(ASSET_SLUG,'msnlib_direct_assets.json')
manifest_raw = asset.read_bytes()
manifest = json.loads(manifest_raw)
if (manifest['status'] != 'MATERIALIZED' or manifest['record'] != RECORD or manifest['competition_inputs']
        or set(manifest['files']) != set(PINS)):
    raise ValueError('Expected the complete author source manifest')
raw = zlib.decompress(base64.b64decode(ARCHIVE_B64))
if hashlib.sha256(raw).hexdigest() != ARCHIVE_PIN:
    raise ValueError('Historical candidate slate digest differs')
archive = json.loads(raw)
views = add_views(PANELS, archive)
leaders = {arm:defaultdict(dict) for arm in ('real','shift')}
near_copies = defaultdict(set)
sources = {}
for name,(size,md5) in PINS.items():
    path = asset.with_name(name)
    prior = manifest['files'][name]
    with path.open('rb') as handle:
        file_sha = file_digest(handle,'sha256').hexdigest()
    if prior['md5'] != md5 or prior['bytes'] != size or path.stat().st_size != size or file_sha != prior['sha256']:
        raise ValueError(f'Mounted source differs from published file manifest: {name}')
    polarity = 'positive' if name.endswith('_pos_ms2.mgf') else 'negative'
    sources[name] = scan_native(path,polarity,views,leaders,near_copies)
    print('[msnlib-direct-retrieval] native',name,json.dumps(sources[name]),flush=True)
library_orders = []
for panel in PANELS:
    for mid in archive[panel]:
        rankings = {arm: sorted(ids[panel,mid],key=lambda key: (-ids[panel,mid][key][0],key))
                    for arm,ids in leaders.items()}
        library_orders.append(dict(panel=panel,mid=mid,near_copy_excluded=sorted(near_copies[panel,mid]),**rankings))
library_payload = json.dumps(library_orders,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()
(OUT/'msnlib_direct_retrieval_universe.json').write_bytes(library_payload)
print('[msnlib-direct-retrieval] sealed universe',hashlib.sha256(library_payload).hexdigest(),flush=True)
'''

REPORT = r'''
coverage = defaultdict(Counter)
for row in library_orders:
    panel, mid = row['panel'], row['mid']
    truth = labels_by_panel[panel][mid][0]
    baseline = archive[panel][mid]['slates']['vtchk_v90s2_e1']
    for fold in (panel,'enveda'):
        tally = coverage[fold]
        tally['n'] += 1
        tally['truth_near_copy_excluded'] += truth in row['near_copy_excluded']
        for arm in ('real','shift'):
            order = row[arm]
            tally[f'{arm}_candidate_identity_pairs'] += len(order)
            tally[f'{arm}_truth_covered'] += truth in order
            tally[f'{arm}_truth_covered_new'] += truth in order and truth not in baseline
            tally[f'{arm}_truth_top5'] += truth in order[:5]
            tally[f'{arm}_truth_top25'] += truth in order[:25]
report = dict(status='SCORED',competition_submission=False,release_sha256=hashlib.sha256(manifest_raw).hexdigest(),
              rebase_sha256=REBASE_SHA,votes_sha256=hashlib.sha256(payload).hexdigest(),files=sources,
              universe_sha256=hashlib.sha256(library_payload).hexdigest(),
              coverage={key:dict(value) for key,value in coverage.items()},
              grades={key:dict(value) for key,value in grades.items()},elapsed_s=round(time.monotonic()-START,3))
(OUT/'msnlib_direct_retrieval_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('[msnlib-direct-retrieval] complete',json.dumps(report['grades']),flush=True)
'''


def build(out, baseline):
    archive = compact_archive(baseline)
    source = run_path(str(AUTHOR))
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf','peak_signature'))))
    settings = dict(HELPERS=helpers,ASSET_SLUG=ASSETS,RECORD=source['RECORD'],PINS=source['MS2_PINS'],
                    REBASE_SHA=REBASE_SHA,ARCHIVE_PIN=sha256(archive).hexdigest(),
                    ARCHIVE_B64=base64.b64encode(zlib.compress(archive,9)).decode(),
                    PANELS={p:ref.split('/')[1] for p,ref in PANEL_SOURCES.items()})
    head = '\n'.join(f'{key} = {value!r}' for key,value in settings.items())
    preamble = DEEP.split('exec(FRAGMENT_MODULE',1)[0].replace('_TAUT.SetMaxTautomers(256)\n','')
    mask = (ROOT/'four_arm/baseline/reference_mask.py').read_text()
    helpers = '\n'.join((pick_functions(CATALOGUE,('labels',)),
                         pick_functions(mask,('peaks','copied_spectrum')),
                         pick_functions(NATIVE.split('\ndef native_scores(',1)[0],('entropy_similarity',)),
                         pick_functions(AUTHOR.read_text(),('native_record','float_pair')),
                         pick_functions(REPLAY,('adduct','add_views','structure','top_hit','rank_value','apply_candidate'))))
    grade = REPLAY[REPLAY.index('\nroster = '):REPLAY.index('\nreport = dict(')]
    grade = grade.replace('fraghub2_msnlib_retrieval_blind.json','msnlib_direct_retrieval_blind.json').replace(
        '[fraghub2-retrieval]','[msnlib-direct-retrieval]')
    code = '\n'.join((head,preamble,helpers,RUNNER,grade,REPORT))
    compile(code,SLUG,'exec')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(code)
    metadata = dict(id=f'zhuating/{SLUG}',title=SLUG,code_file='run.py',language='python',kernel_type='script',is_private=True,
                    enable_gpu=False,enable_internet=False,enable_tpu=False,docker_image=CPU_IMAGE,competition_sources=[],
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1','aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[f'zhuating/{ASSETS}/1',*PANEL_SOURCES.values()])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(metadata['id'],len(code),out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    build(**vars(parser.parse_args()))
