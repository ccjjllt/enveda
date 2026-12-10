"""Match historical catalogue misses against the staged public PubChem release offline."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, RUNNER as PAIR, pick_functions
from build_missing_catalogue_cpu import RUNNER as CATALOGUE
from build_pubchem_bulk_assets_cpu import NAMES, SLUG as ASSETS
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave75-pubchem-bulk-coverage'

RUNNER = r'''
from collections import Counter
import gzip
from hashlib import file_digest
import re

PROTON = 1.007276466621


def scan(path, visit):
    rows, previous = 0, 0
    with gzip.open(path, 'rb') as archive:
        for line in archive:
            cid_text, sep, payload = line.rstrip(b'\n').partition(b'\t')
            if not sep or not cid_text.isdigit():
                raise ValueError(f'Malformed public record in {path.name}')
            cid = int(cid_text)
            if cid <= previous:
                raise ValueError(f'Unordered public records in {path.name}')
            visit(cid, payload)
            previous = cid
            rows += 1
            if rows % 25_000_000 == 0:
                print('[pubchem-bulk-coverage]', path.name, rows, flush=True)
    if rows < 100_000_000:
        raise ValueError(f'Unexpectedly small public catalogue: {path.name}')
    return dict(rows=rows, last_cid=previous)


manifest_file = find_file(ASSET_SLUG, 'pubchem_bulk_assets.json')
manifest_raw = manifest_file.read_bytes()
manifest = json.loads(manifest_raw)
if (manifest['status'] != 'MATERIALIZED' or manifest['competition_inputs']
        or set(manifest['files']) != set(NAMES)):
    raise ValueError('Expected two staged benchmark-independent public archives')
paths = {name: manifest_file.with_name(name) for name in NAMES}
for name, path in paths.items():
    asset = manifest['files'][name]
    with path.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    if digest != asset['compressed_sha256'] or path.stat().st_size != asset['compressed_bytes']:
        raise ValueError(f'Mounted archive does not reproduce its publisher readback: {name}')

prefixes, targets = defaultdict(set), {}
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
for panel, mount in PANEL_MOUNTS.items():
    truth, masses = labels(mount, compact)
    for case in CASES[panel]:
        mid = case['mid']
        ident, text, _ = truth[mid]
        mol = Chem.MolFromSmiles(text)
        if mol is None or CalcMolFormula(mol) != case['formula'] or not masses[mid]:
            raise ValueError(f'Historical formula or measured mass changed for {mid}')
        Chem.RemoveStereochemistry(mol)
        for variant in (mol, _TAUT.Canonicalize(mol)):
            prefix = Chem.MolToInchiKey(variant)[:14]
            if not re.fullmatch('[A-Z]{14}', prefix):
                raise ValueError(f'Unresolved identity prefix for {mid}')
            prefixes[prefix.encode()].add(mid)
        targets[mid] = dict(panel=panel, key=ident, center=float(np.median(masses[mid])), **case)

nominated, found, joins = {}, defaultdict(list), set()
by_case = Counter()


def read_key(cid, payload):
    _, sep, key = payload.rpartition(b'\t')
    owners = prefixes.get(key[:14]) if sep else None
    if owners:
        nominated[cid] = owners
        by_case.update(owners)


def read_smiles(cid, payload):
    owners = nominated.get(cid)
    if not owners:
        return
    joins.add(cid)
    try:
        text = payload.decode('ascii')
        key, _ = official_digest_and_scaf(text)
        structure = Chem.MolFromSmiles(text)
        mass = ExactMolWt(structure)
        formula = CalcMolFormula(structure)
    except (AssertionError, RuntimeError, ValueError, UnicodeError):
        return
    for mid in owners:
        target = targets[mid]
        if key == target['key'] and formula == target['formula']:
            ppm = abs(mass - target['center']) * 1e6 / target['center']
            found[mid].append(dict(cid=cid, ppm=ppm))


scans = {NAMES[0]: scan(paths[NAMES[0]], read_key), NAMES[1]: scan(paths[NAMES[1]], read_smiles)}
details = [dict(mid=mid, panel=row['panel'], formula=row['formula'], prior_match=row['target_matches'] > 0,
                prefix_candidates=by_case[mid], exact_matches=found[mid],
                in_10ppm=any(hit['ppm'] <= 10. for hit in found[mid])) for mid, row in targets.items()]
counts = {}
for group, control in (('missing', False), ('controls', True)):
    rows = [row for row in details if row['prior_match'] == control]
    counts[group] = dict(n=len(rows), identities=sum(bool(row['exact_matches']) for row in rows),
                         in_10ppm=sum(row['in_10ppm'] for row in rows))
report = dict(status='AUDITED_REFERENCE', competition_submission=False, prefix_filter_lower_bound=True,
              source=manifest['files'], input_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
              trace_report_sha256=TRACE_SHA, counts=counts, scans=scans, joined_cids=len(joins),
              nominated_cids=len(nominated), rows=details, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'pubchem_bulk_coverage_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[pubchem-bulk-coverage] complete', json.dumps(counts), flush=True)
'''


def build(out, trace):
    source = json.loads(trace.read_bytes())
    if source['ref'] != 'qingyu1232/enveda-075-wave38-missing-catalogue/1' or source['status'] != 'SCORED':
        raise ValueError('Expected the verified Wave-38 trace')
    cases = {}
    for panel in PANEL_SOURCES:
        rows = [row for row in source['rows'] if row['panel'] == panel]
        misses = [row for row in rows if not row['target_matches']]
        controls = sorted((row for row in rows if row['within_10ppm']),
                          key=lambda row: sha256(('pubchem-reference/' + row['mid']).encode()).digest())[:2]
        cases[panel] = [{key: row[key] for key in ('mid', 'formula', 'target_matches')} for row in misses + controls]
    if sum(map(len, cases.values())) != 11 or sum(not row['target_matches'] for group in cases.values()
                                                for row in group) != 7:
        raise ValueError('Expected seven historical misses and four positive controls')
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature'))))
    settings = dict(HELPERS=helpers, ASSET_SLUG=ASSETS, TRACE_SHA=source['report_sha256'], NAMES=NAMES,
                    PANEL_MOUNTS={p: ref.split('/')[1] for p, ref in PANEL_SOURCES.items()}, CASES=cases)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    header = '\n'.join(f'{key} = {value!r}' for key, value in settings.items())
    code = '\n'.join((header, preamble, pick_functions(CATALOGUE, ('labels',)), RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    enable_tpu=False, docker_image=CPU_IMAGE, competition_sources=[],
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[f'qingyu1232/{ASSETS}/1', *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    build(**vars(parser.parse_args()))
