"""Package the full original C41 order as a guarded terminal overlay on v80."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
import production_v80_archived_pooled_head as h1
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'zhuating'
SLUG = 'enveda-075-v80-c41-precedence'
RESULT = 'c41_precedence_production_receipt.json'
SHADOW = 'c41_precedence_production_shadow.csv'
DOMAIN = ('timsTOF', '[M+H]+', 'positive', 'ev')
ENERGIES = (20, 40, 60)


def submission_pin(work, pipeline_done):
    if pipeline_done:
        try:
            return artifact_hash(work / 'submission.csv')
        except OSError:
            return None
    return None


def in_c41_domain(scans):
    if not scans:
        return False
    for _, scan in scans:
        original = native_key(scan)
        ev = scan['ce_ev']
        if (original is None or original[0] != DOMAIN or original[1] not in ENERGIES
                or not isinstance(ev, (list, tuple)) or list(ev) != [original[1]]):
            return False
    return True


def c41_first_order(stock, c41, identify):
    if not isinstance(c41, list) or len(c41) > 25 or any(
            not isinstance(literal, str) or not literal or ';' in literal for literal in c41):
        return stock, 'invalid_c41'
    stock_keys = list(map(identify, stock))
    c41_keys = list(map(identify, c41))
    if None in stock_keys or len(set(stock_keys)) != len(stock_keys) or None in c41_keys:
        return stock, 'invalid_identity'
    if len(set(c41_keys)) < 5:
        return stock, 'short_c41'
    literals = {}
    for key, literal in zip(c41_keys + stock_keys, c41 + stock, strict=True):
        literals.setdefault(key, literal)
    return list(literals.values())[:len(stock)], 'eligible'


def finish_c41_precedence(work, comp, sample_ids, started, full, native, observed, post_apex, vt_clean,
                          before_npx, after_npx, shadow):
    import pyarrow.parquet as pq

    began = monotonic()
    target = work / 'submission.csv'
    report = dict(status='kept_stock', scoring_rerun=full, validation_only=shadow, new_model_requests=0)

    def time_left():
        return monotonic() - began < 90 and time() - started < 9 * 3600 - 120

    def read(name):
        return json.loads((work / name).read_bytes())

    try:
        original = target.read_bytes()
        report['stock_sha256'] = sha256(original).hexdigest()
        if not (native and isinstance(observed, dict) and post_apex and vt_clean and time_left()
                and before_npx and after_npx):
            raise ValueError('Incomplete native pipeline, APEX, NPX capture or VT execution')
        if any(artifact_hash(work / name) != pin for name, pin in native.items()):
            raise ValueError('Same-run native artifacts changed after capture')

        run, engine, verify = (read(name) for name in ('execution_receipt.json', 'v43_execution_receipt.json',
                                                       'e004_verification.json'))
        processed_ids = engine['processed_ids']
        processed = set(processed_ids)
        stock = original_slates(original)
        prior_apex = original_slates((work / 'submission_pre_apex_extlib.csv').read_bytes())
        after_apex = original_slates(post_apex)
        pre_vt = original_slates((work / 'submission_before_vt.csv').read_bytes())
        early = read('e004_candidate_inputs.json')['pubchem']
        c41_pin = native['e004_candidate_inputs.json']
        if ((run['source_sha256'], run['is_full_run'], run['processed_molecules']) != (UPSTREAM, full, len(processed))
                or engine['scoring_rerun'] is not full or engine['main_errors'] or not processed
                or len(processed) != len(processed_ids) or processed != early.keys()
                or list(stock) != list(sample_ids) or not processed <= stock.keys()
                or (full and (processed != stock.keys() or engine['placeholder_rows']))
                or not stock.keys() == prior_apex.keys() == after_apex.keys() == pre_vt.keys()
                or verify['main_rdkit'] != '2026.03.3'
                or verify['hashes']['e004_candidate_inputs.json'] != c41_pin):
            raise ValueError('Invalid original v80, scoring roster or native C41 file')

        stages = {stage: read(f'{stage}_audit.json')['status'] for stage in ('npx', 'e180x', 'uniq')}
        npx = stages['npx']
        if (stages['uniq'] != 'applied' or stages['e180x'] != 'applied'
                or not (npx == 'applied' or (npx == 'gate failed: original bytes kept' and before_npx == after_npx))):
            raise ValueError('Original downstream stage execution is incomplete')
        vt = read('vt_lists.json')
        if not isinstance(vt, dict) or not vt.keys() <= stock.keys():
            raise ValueError('Invalid VT score roster')
        apex = read('apex_extlib_audit.json')
        if (not observed.keys() <= stock.keys() or apex['molecules'] != len(stock)
                or apex['promoted'] != sum(observed.values())
                or any(type(flag) is not bool or flag != (prior_apex[mid][0] != after_apex[mid][0])
                       for mid, flag in observed.items())):
            raise ValueError('Verified APEX evidence disagrees with stage lists')

        query = comp / 'test.parquet'
        query_pin = artifact_hash(query)
        if query_pin != engine['test']['sha256'] or (full and engine['processed_test']['sha256'] != query_pin):
            raise ValueError('Native and original competition query material differ')
        measured = measured_scans(query, processed)
        effective = measured_scans(work / 'effective_query_spectra.parquet', processed)
        if measured.keys() != processed or effective.keys() != processed:
            raise ValueError('Incomplete original query spectra')
        evidence = pq.read_table(work / 'frozen_candidate_evidence.parquet',
                                 columns=['molecule_id', 'processed', 'library_max']).to_pandas()
        strength = evidence.loc[evidence.processed].groupby('molecule_id').library_max.max().to_dict()
        identify = identity_function()
        counts, coverage, changes = Counter(), Counter(), {}
        for mid in processed_ids:
            if not time_left():
                raise TimeoutError('Insufficient original scoring runtime for the terminal overlay')
            native_domain = in_c41_domain(measured[mid])
            coverage['measured_tims_protonated_ev'] += native_domain
            reference = strength.get(mid)
            if observed.get(mid) is not False or not finite_score(reference) or reference >= .825:
                counts['protected_apex_or_library'] += 1
                continue
            if npx == 'applied' and vt.get(mid) is None:
                counts['incomplete_vt_row'] += 1
                continue
            if not native_domain or measured[mid] != effective[mid]:
                counts['protected_acquisition'] += 1
                continue
            entry = early[mid]
            slates = entry.get('pc') if isinstance(entry, dict) else None
            decision, reason = c41_first_order(stock[mid], slates, identify)
            counts[reason] += 1
            if decision != stock[mid]:
                if len(decision) != len(stock[mid]):
                    raise ValueError('Unexpected change to the stock candidate width')
                changes[mid] = len(decision)
                stock[mid] = decision

        report.update(status='no_changes', processed=len(processed), rows=len(stock), counts=dict(counts),
                      coverage=dict(coverage), changes=changes, c41_sha256=c41_pin, native_sha256=native,
                      query_sha256=query_pin, stage_status=stages, npx_stock_sha256=[before_npx, after_npx])
        if changes:
            stream = StringIO(newline='')
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('molecule_id', 'smiles'))
            writer.writerows((mid, ';'.join(slate)) for mid, slate in stock.items())
            payload = stream.getvalue().encode('utf-8')
            destination = target if full and not shadow else work / SHADOW
            with NamedTemporaryFile(dir=work, prefix='.c41-precedence-', delete=False) as temporary:
                scratch = Path(temporary.name)
                try:
                    temporary.write(payload)
                    temporary.close()
                    if not time_left() or target.read_bytes() != original:
                        raise ValueError('The original submission or runtime budget changed before publication')
                    scratch.replace(destination)
                finally:
                    scratch.unlink(missing_ok=True)
            report.update(status='applied' if destination == target else 'shadow',
                          candidate_sha256=sha256(payload).hexdigest())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError, IndexError) as error:
        report.update(status='kept_stock', changes={}, reason=f'{type(error).__name__}: {str(error)[:150]}')
    finally:
        try:
            report['submission_sha256'] = artifact_hash(target)
            report['seconds'] = round(monotonic() - began, 3)
            (work / RESULT).write_text(json.dumps(report, allow_nan=False) + '\n')
        except OSError as error:
            print('C41 precedence receipt unavailable:', type(error).__name__, flush=True)
        print({key: value for key, value in report.items() if key not in ('changes', 'native_sha256')}, flush=True)


def verified_panel(panel):
    version = 1 if panel == 'e180121' else 2
    score_stage = 'score' if version == 1 else 'score-v2'
    blind, grade = (json.loads((REFS / f'075-{panel}-c41-precedence-{stage}-2026-11-30.json').read_bytes())
                    for stage in ('blind', score_stage))
    cases, scans = (121, 299) if panel == 'e180121' else (96, 241)
    owner = OWNER if panel == 'e180121' else 'ccjjllt'
    stem = f'{owner}/enveda-075-{panel}-c41-precedence'
    observed, scored = blind['result'], grade['result']
    if ((blind['ref'], blind['status'], blind['kaggle_status'], grade['ref'], grade['status'], grade['kaggle_status'])
            != (stem + '/1', 'VERIFIED_BLIND', 'COMPLETE', f'{stem}-score/{version}', 'VERIFIED_SCORE', 'COMPLETE')
            or (observed['status'], observed['panel'], observed['cases'], observed['scans'], observed['no_labels'],
                observed['new_model_requests'], observed['competition_submission'])
            != ('sealed', panel, cases, scans, True, 0, False)
            or (scored['status'], scored['panel'], scored['cases'], scored['scans'], scored['original_rank_parity'],
                scored['blind_seal_sha256'], scored['new_model_requests'], scored['competition_submission'])
            != ('scored', panel, cases, scans, cases, blind['aggregate_sha256'], 0, False)):
        raise ValueError(f'Expected the exact held-out C41 blind and independent score for {panel}')
    result = scored['groups']['all']['metrics']['c41_first_vs_stock']
    if result['delta_mrr25'] <= 0:
        raise ValueError(f'No measured full C41 gain on {panel}')
    return dict(ref=grade['ref'], pin=grade['aggregate_sha256'], delta_mrr25=result['delta_mrr25'])


def build(source, metadata, out, candidate=False):
    panels = ('e180121', 'e18096') if candidate else ('e180121',)
    proofs = {panel: verified_panel(panel) for panel in panels}
    original = [''.join(cell['source']) for cell in json.loads(source.read_bytes())['cells']]
    with TemporaryDirectory() as folder:
        base = Path(folder) / 'base'
        h1.build(source, metadata, base, OWNER, candidate)
        book = json.loads((base / 'experiment.ipynb').read_bytes())
        settings = json.loads((base / 'kernel-metadata.json').read_bytes())
    slug = SLUG if candidate else SLUG + '-shadow'
    cells = book['cells']
    npx = functions(Path(__file__), ('submission_pin',))
    npx = (npx + '\n_c41_before_npx = submission_pin(ROOT, PIPELINE_DONE)\n\n' + original[21]
           + '\n_c41_after_npx = submission_pin(ROOT, PIPELINE_DONE)\n')
    runtime = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import sha256\nfrom io import StringIO\nfrom math import isfinite\n'
        'from pathlib import Path\nfrom tempfile import NamedTemporaryFile\nfrom time import monotonic,time',
        '\n'.join(f'{key} = {globals()[key]!r}' for key in ('DOMAIN', 'ENERGIES', 'RESULT', 'SHADOW')),
        f'PHYSICAL_FIELDS = {h1.PHYSICAL_FIELDS!r}\nUPSTREAM = {h1.UPSTREAM!r}',
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
        functions(HERE / 'sim_pair_real_blind.py', ('original_slates',)),
        functions(HERE / 'v80_split_acquisition_physics.py', ('native_key',)),
        functions(HERE / 'production_v80_archived_pooled_head.py', ('measured_scans',)),
        functions(Path(__file__), ('in_c41_domain', 'c41_first_order', 'finish_c41_precedence')),
        'finish_c41_precedence(ROOT, COMP, SAMPLE_IDS, NB_T0, IS_RERUN, _pooled_native, '
        'globals().get("_v4_apex"), _pooled_post_apex, _pooled_vt_clean, _c41_before_npx, '
        f'_c41_after_npx, {not candidate!r})',
    )) + '\n'
    for index, code in ((21, npx), (24, runtime)):
        compile(code, f'{slug}:{index}', 'exec')
        cells[index]['source'] = code.splitlines(keepends=True)
    cells[-1]['id'] = 'v80-c41-precedence'
    changed = [i for i, cell in enumerate(cells[:-1]) if ''.join(cell['source']) != original[i]]
    content = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if changed != ([7, 15, 21, 23] if candidate else [0, 7, 15, 21, 23]) or len(content) >= 1_000_000:
        raise ValueError('The observed capture hooks or Kaggle notebook size changed')
    settings.update(id=f'{OWNER}/{slug}', title=slug)
    return write_package(out, settings, content, dict(source_ref=h1.PARENT, source_sha256=h1.PARENT_SHA256,
                         original_inner_sha256=h1.UPSTREAM, changed_original_cells=changed,
                         validation_only=not candidate, notebook_bytes=len(content), proofs=proofs,
                         new_model_requests=0, outputs=[RESULT, 'submission.csv', SHADOW]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'metadata', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--candidate', action='store_true', help='Apply only in a true competition rerun')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
