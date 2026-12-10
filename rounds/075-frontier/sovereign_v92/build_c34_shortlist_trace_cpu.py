"""Identify the C34 selection stage that drops the 25 audited catalogue misses."""

import argparse
import hashlib
import json
from pathlib import Path

from build_e217_paired_scan_cpu import PANEL_SOURCES, pick_functions
from build_missing_catalogue_cpu import RUNNER as CATALOGUE, SLUG as CATALOGUE_SLUG
from build_negative_c34_complement_cpu import native_c34_bundle, ODDS_RUNNER
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave44-c34-shortlist-trace'

RUNNER = r'''
import gzip
from collections import Counter
from hashlib import file_digest, sha256
from tempfile import TemporaryDirectory
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

PROTON = 1.007276466621

def position(indices, matches):
    return next((rank for rank, i in enumerate(indices, 1) if i in matches), None)


def trace_result(trace, native, mid, truth, score_key, compact_keys):
    target_key, target_smiles, _ = truth
    target_formula = CalcMolFormula(Chem.MolFromSmiles(target_smiles))
    name = sha256(str(mid).encode()).hexdigest()
    path = trace / f'{name}.catalogue.json.gz'
    if not path.is_file():
        return dict(mid=mid, stage='missing_trace')
    with gzip.open(path, 'rt') as stream:
        window = json.load(stream)
    matches = set()
    for i, literal in enumerate(window):
        try:
            mol = Chem.MolFromSmiles(literal)
            if mol is not None and CalcMolFormula(mol) == target_formula and official_digest_and_scaf(literal)[0] == target_key:
                matches.add(i)
        except (AssertionError, RuntimeError, ValueError):
            continue
    with np.load(trace / f'{name}.selection.npz', allow_pickle=False) as stages:
        pass1, union, full, raw, final = (stages[name] for name in ('pass1', 'union', 'full', 'raw', 'final'))
        if any(np.size(indices) and not (int(indices.min()) >= 0 and int(indices.max()) < len(window))
               for indices in (pass1, union, full, raw, final)):
            raise ValueError(f'Out-of-range stage index for {mid}')
        r1, r2, rf, rp = (position(order, matches) for order in (pass1, union, raw, final))
        valid_matches = [score_key(window[i]) for i in matches.intersection(full)]
        all_compact = bool(valid_matches) and all(key in compact_keys for key in valid_matches)
        shortlist = native[mid]['pc']
        retained = []
        for literal in shortlist:
            try:
                retained.append(official_digest_and_scaf(literal)[0])
            except (AssertionError, RuntimeError, ValueError):
                retained.append(None)
        end = position(retained, {target_key})
        if not matches:
            stage = 'no_match_in_native_window'
        elif r2 is None:
            stage = 'pass1_or_popularity_cut'
        elif rf is None:
            stage = 'full_fingerprint_unavailable'
        elif end is None and all_compact:
            stage = 'compact_pool_exclusion'
        elif end is None and not any(valid_matches):
            stage = 'missing_native_identity'
        elif end is None:
            stage = 'below_500_or_identity_deduplication'
        elif end > 25:
            stage = 'below_25'
        else:
            stage = 'top25_recovered_on_replay'
        return dict(mid=mid, stage=stage, candidates=len(window), exact_matches=len(matches), passes=[len(pass1), len(union), len(full)],
                    pass1_rank=r1, pass1_member=r1 is not None, union_member=r2 is not None,
                    raw_full_rank=rf, popularity_adjusted_rank=rp, normalized_shortlist_rank=end,
                    native_mass_da=native[mid]['target'])


catalogue_path = find_file(CATALOGUE_MOUNT, 'missing_catalogue_report.json')
scope = json.loads(checked(catalogue_path, CATALOGUE_PIN).read_bytes())
selected = {panel: {row['mid'] for row in scope['rows'] if row['panel'] == panel} for panel in PANEL_MOUNTS}
columns = ('molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode',
           'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities')
inputs = []
for panel, mount in PANEL_MOUNTS.items():
    scans = pd.read_parquet(find_file(mount, 'effective_query_spectra.parquet'), columns=list(columns))
    inputs.append(scans[scans['molecule_id'].astype(str).isin(selected[panel])])
queries = pd.concat(inputs, ignore_index=True)
if queries['molecule_id'].nunique() != 25 or not queries['spectrum_id'].is_unique:
    raise ValueError('Exact Wave-38 query roster could not be reproduced')

provenance = {}
with TemporaryDirectory(prefix='c34-cutoff-audit-') as folder:
    scratch = Path(folder)
    trace = scratch / 'trace'
    trace.mkdir()
    query_file = scratch / 'queries.parquet'
    queries.to_parquet(query_file, index=False)
    POP_ENV['EN_C34_TRACE_DIR'] = str(trace)
    _, native = c34(INPUT, scratch, scratch, query_file, AUTHORED, provenance)
    native_pin = digest(scratch / 'native_head_c34_original.json')
    print('[c34-shortlist-trace] sealed candidate lists', len(native), native_pin, flush=True)
    compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
    authors = mounted(INPUT, 'fpnet_0.pt', ASSET.split('/')[1], 'casmi26-v3-models').parent / 'code'
    sys.path.insert(0, str(authors))
    from casmi.chem import score_key
    native_pool = mounted(INPUT, 'pool_meta.parquet', ASSET.split('/')[1], 'casmi26-v2-pool')
    compact_keys = set(pd.read_parquet(native_pool, columns=['key'])['key'])
    details = []
    for panel, mount in PANEL_MOUNTS.items():
        truth, _ = labels(mount, compact)
        for mid in sorted(selected[panel]):
            detail = trace_result(trace, native, mid, truth[mid], score_key, compact_keys)
            details.append(dict(panel=panel, **detail))

report = dict(status='SCORED', competition_submission=False, catalogue_report_sha256=CATALOGUE_PIN,
              authored_shortlist_sha256=native_pin, query_rows=len(queries), n=len(details),
              stages=dict(Counter(row['stage'] for row in details)),
              c34_pretrained_assets=provenance, rows=details, elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'c34_shortlist_trace_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[c34-shortlist-trace] counts', json.dumps(report['stages']), flush=True)
'''


def inject(source, before, after):
    if source.count(before) != 1:
        raise ValueError('The pinned C34 selection code changed')
    return source.replace(before, after, 1)


def trace_code(source):
    source = inject(source, '\nK = 100\n', '\nK = 500\n')
    union = '    if use_pop and _POP_UNION > 0:\n'
    source = inject(source, union, '    pass1 = top1[np.argsort(-sc1[top1], kind="stable")]\n' + union)
    anchor = "    diag['n_listed'] = len(out)\n    diag['promotion_evidence']"
    save = '''    import gzip
    import json
    from hashlib import sha256
    from pathlib import Path
    trace = Path(os.environ['EN_C34_TRACE_DIR'])
    name = sha256(str(mid).encode()).hexdigest()
    with gzip.open(trace / f'{name}.catalogue.json.gz', 'wt', compresslevel=3) as stream:
        json.dump(list(smis), stream, separators=(',', ':'))
    np.savez_compressed(trace / f'{name}.selection.npz', pass1=pass1, union=top1, full=idx,
                        raw=idx[np.argsort(-fz, kind='stable')], final=idx[order])
'''
    return inject(source, anchor, save + anchor)


def build(out, control, catalogue_report):
    raw = catalogue_report.read_bytes()
    scope = json.loads(raw)
    if scope['status'] != 'SCORED' or scope['n'] != 25 or scope['counts']['target_in_observed_10ppm'] != 18:
        raise ValueError('Expected the completed 25-query catalogue diagnostic')
    settings, helpers = native_c34_bundle(control)
    settings['AUTHORED']['probe_core2.py'] = trace_code(settings['AUTHORED']['probe_core2.py'])
    helpers += '\n\n' + pick_functions(PHASE6A_RUNNER, ('peak_signature',)) + '\n\n' + pick_functions(CATALOGUE, ('labels',))
    settings.update(HELPERS=helpers, CATALOGUE_MOUNT=CATALOGUE_SLUG, CATALOGUE_PIN=hashlib.sha256(raw).hexdigest(),
                    PANEL_MOUNTS={key: ref.split('/')[1] for key, ref in PANEL_SOURCES.items()})
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n' + preamble + RUNNER
    compile(entry, SLUG, 'exec')
    compile(helpers, 'trace_helpers', 'exec')
    compile(settings['AUTHORED']['probe_core2.py'], 'probe_core2.py', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    meta = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=[settings[key] for key in ('ASSET', 'POPULARITY', 'FOLD', 'WHEEL')]
                + ['aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                kernel_sources=[f'qingyu1232/{CATALOGUE_SLUG}/1', *PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--catalogue-report', type=Path, required=True)
    args = parser.parse_args()
    build(args.out, args.control, args.catalogue_report)
