"""Package a shadow-first, zero-forward head swap on the exact public v80."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
from production_v80_c32_ce_guard import CUSTODY, pin_mounts
from production_v80_c45_terminal import META_SHA256, PARENT, PARENT_SHA256, UPSTREAM
from production_v80_guarded_npx import patch_apex
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-v80-archived-pooled-head'
RESULT = 'archived_pooled_production_receipt.json'
SHADOW = 'archived_pooled_production_shadow.csv'
MODELS = ('ice', 'gl')
STAGES = ('execution_receipt.json', 'v43_execution_receipt.json', 'e004_verification.json',
          'e004_candidate_inputs.json', 'frozen_candidate_evidence.parquet', 'effective_query_spectra.parquet')
NATIVE_FILES = tuple(f'{name}_work/{name}_{suffix}' for name in MODELS
                     for suffix in ('in.json', 'out.json', 'out.json.meta.json'))
PHYSICAL_FIELDS = (('mz', 'ms2_mzs'), ('it', 'ms2_normalized_intensities'), ('prec', 'precursor_mz'),
                   ('adduct', 'adduct'), ('mode', 'ionization_mode'), ('instrument', 'instrument_type'),
                   ('ce_ev', 'collision_energy_ev'), ('ce_orig', 'collision_energy_orig'),
                   ('ce_units', 'collision_energy_orig_units'))


def artifact_hash(path):
    with path.open('rb') as raw:
        return file_digest(raw, 'sha256').hexdigest()


def capture_native(work, pipeline_done):
    if not pipeline_done:
        return None
    try:
        return {name: artifact_hash(work / name) for name in (*STAGES, *NATIVE_FILES)}
    except OSError:
        return None


def capture_apex(work, observed):
    if not isinstance(observed, dict):
        return None
    try:
        return (work / 'submission.csv').read_bytes()
    except OSError:
        return None


def measured_scans(path, processed):
    import pyarrow.parquet as pq

    columns = ['molecule_id', 'spectrum_id', *(column for _, column in PHYSICAL_FIELDS)]
    spectra, seen = defaultdict(list), set()
    for row in pq.read_table(path, columns=columns).to_pylist():
        mid, sid = str(row['molecule_id']), row['spectrum_id']
        if mid not in processed:
            continue
        if sid is None or sid in seen:
            raise ValueError('The effective query roster has repeated or missing scan IDs')
        seen.add(sid)
        spectra[mid].append((sid, {key: row[column] for key, column in PHYSICAL_FIELDS}))
    return dict(spectra)


def archived_pooled_head_slot(slate, early, measured, lanes, guarded, identify):
    from numpy import quantile

    if not guarded:
        return 0, 'protected'
    selected = selected_scans(measured)
    if not selected or selected != measured:
        return 0, 'no_exact_pooled_acquisitions'
    full = [scan for _, scan in measured]
    if any(request.get('spectra') != full for request, _ in lanes):
        return 0, 'no_exact_lane'
    ice, gl = (scores for _, scores in lanes)
    common = sorted(ice.keys() & gl.keys())
    identities = list(map(identify, slate))
    if len(common) < 5 or None in identities or len(set(identities)) != len(slate):
        return 0, 'no_original_common_scores'
    head = slate[0]
    composition = formula(head)
    if head not in common or composition is None:
        return 0, 'no_early_supported_challenge'
    early_ranks = {identity: slot for slot, literal in reversed(list(enumerate(early[:5], 1)))
                   if (identity := identify(literal)) is not None}
    incumbent_rank = early_ranks.get(identities[0], 6)
    choices = [slot for slot in range(2, min(5, len(slate)) + 1) if slate[slot - 1] in common
               and formula(slate[slot - 1]) == composition
               and early_ranks.get(identities[slot - 1], 6) < incumbent_rank]
    if not choices:
        return 0, 'no_early_supported_challenge'
    lo, hi = quantile([[score[literal] for literal in common] for score in (ice, gl)], [.1, .9], axis=1)
    spans = [float(value) for value in hi - lo]
    if any(not isfinite(span) or span <= 0 for span in spans):
        return 0, 'no_original_common_scores'
    gaps = {slot: min((score[slate[slot - 1]] - score[head]) / span
                     for score, span in zip((ice, gl), spans, strict=True)) for slot in choices}
    best = max(gaps, key=lambda slot: (gaps[slot], -slot))
    return (best, 'swap') if gaps[best] >= .05 else (0, 'no_dual_margin')


def finish_archived_pooled(work, comp, sample_ids, started, full, native, observed, post_apex, vt_clean, shadow):
    import pyarrow.parquet as pq

    began = monotonic()
    target = work / 'submission.csv'
    report = dict(status='kept_stock', new_model_requests=0, scoring_rerun=full, validation_only=shadow)

    def time_left():
        return monotonic() - began < 90 and time() - started < 9 * 3600 - 120

    try:
        original = target.read_bytes()
        report['stock_sha256'] = sha256(original).hexdigest()
        if not (native and isinstance(observed, dict) and post_apex and vt_clean and time_left()):
            raise ValueError('No complete original pipeline, APEX, VT and remaining runtime')
        if any(artifact_hash(work / name) != pin for name, pin in native.items()):
            raise ValueError('Same-run frozen source artifacts changed after capture')

        def read(name):
            return json.loads((work / name).read_bytes())

        run = read('execution_receipt.json')
        engine = read('v43_execution_receipt.json')
        verification = read('e004_verification.json')
        processed_ids = engine['processed_ids']
        processed = set(processed_ids)
        stock = original_slates(original)
        prior_apex = original_slates((work / 'submission_pre_apex_extlib.csv').read_bytes())
        after_apex = original_slates(post_apex)
        pre_vt = original_slates((work / 'submission_before_vt.csv').read_bytes())
        early = read('e004_candidate_inputs.json')['pubchem']
        if ((run['source_sha256'], run['is_full_run'], run['processed_molecules']) != (UPSTREAM, full, len(processed))
                or engine['scoring_rerun'] is not full or engine['main_errors'] or not processed
                or len(processed) != len(processed_ids) or processed != early.keys()
                or list(stock) != list(sample_ids) or not processed <= stock.keys()
                or (full and (processed != stock.keys() or engine['placeholder_rows']))
                or not stock.keys() == prior_apex.keys() == after_apex.keys() == pre_vt.keys()
                or verification['main_rdkit'] != '2026.03.3'
                or verification['hashes']['e004_candidate_inputs.json'] != native['e004_candidate_inputs.json']):
            raise ValueError('The exact inner v80, stock CSV or early C34 roster changed')
        if read('npx_audit.json')['status'] not in ('applied', 'gate failed: original bytes kept') or (
                read('e180x_audit.json')['status'] != 'applied' or read('uniq_audit.json')['status'] != 'applied'):
            raise ValueError('An original downstream lane did not complete')
        apex = read('apex_extlib_audit.json')
        if (not observed.keys() <= stock.keys() or apex['molecules'] != len(stock)
                or apex['promoted'] != sum(observed.values())
                or any(type(flag) is not bool or flag != (prior_apex[mid][0] != after_apex[mid][0])
                       for mid, flag in observed.items())):
            raise ValueError('The verified APEX evidence disagrees with immediate stage lists')
        query = comp / 'test.parquet'
        if artifact_hash(query) != engine['test']['sha256']:
            raise ValueError('The physical queries differ from the original competition input')
        measured = measured_scans(query, processed)
        effective = measured_scans(work / 'effective_query_spectra.parquet', processed)
        if measured.keys() != processed or effective.keys() != processed:
            raise ValueError('The effective original physical scan roster is incomplete')
        table = pq.read_table(work / 'frozen_candidate_evidence.parquet',
                              columns=['molecule_id', 'processed', 'library_max']).to_pandas()
        active = table.loc[table.processed].groupby('molecule_id').library_max.max().to_dict()
        if active.keys() != processed:
            raise ValueError('The original library maximum is unavailable for the processed roster')
        processed_stock = {mid: stock[mid] for mid in processed_ids}
        lanes = [read_lane(work, model, processed_stock) for model in MODELS]
        for model, lane in zip(MODELS, lanes, strict=True):
            meta = read(f'{model}_work/{model}_out.json.meta.json')
            if verification['stages'][model] != meta or any(native[name] != pin for name, pin in lane[2]['hashes'].items()):
                raise ValueError('A native H1 score lane does not match the original worker')

        identify = identity_function()
        changes, counts = {}, Counter()
        for mid in processed_ids:
            if not time_left():
                raise TimeoutError('Insufficient time to complete the candidate overlay')
            strength = active[mid]
            guarded = observed.get(mid) is False and finite_score(strength) and strength < .825
            if guarded and measured[mid] != effective[mid]:
                counts['no_effective_scan_parity'] += 1
                continue
            entry = early[mid]
            pc = entry.get('pc', []) if isinstance(entry, dict) else None
            if not isinstance(pc, list) or len(pc) > 25 or any(not isinstance(s, str) or not s or ';' in s for s in pc):
                counts['invalid_c34_candidates'] += 1
                continue
            evidence = [(requests.get(mid, {}), scores.get(mid, {})) for requests, scores, _ in lanes]
            slot, reason = archived_pooled_head_slot(stock[mid], pc, measured[mid], evidence, guarded, identify)
            counts[reason] += 1
            if slot:
                slate = stock[mid]
                slate[0], slate[slot - 1] = slate[slot - 1], slate[0]
                changes[mid] = slot
        report.update(status='no_changes', processed=len(processed), rows=len(stock), counts=dict(counts),
                      changes=changes, native_sha256=native)
        if changes:
            stream = StringIO(newline='')
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('molecule_id', 'smiles'))
            writer.writerows((mid, ';'.join(slate)) for mid, slate in stock.items())
            payload = stream.getvalue().encode('utf-8')
            destination = target if full and not shadow else work / SHADOW
            with NamedTemporaryFile(dir=work, prefix='.archived-pooled-', delete=False) as stream:
                scratch = Path(stream.name)
                try:
                    stream.write(payload)
                    stream.close()
                    if not time_left() or target.read_bytes() != original:
                        raise ValueError('The stock bytes or remaining runtime changed before publication')
                    scratch.replace(destination)
                finally:
                    scratch.unlink(missing_ok=True)
            report.update(status='applied' if destination == target else 'shadow',
                          candidate_sha256=sha256(payload).hexdigest())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError, IndexError) as error:
        report.update(status='kept_stock', changes={}, reason=f'{type(error).__name__}: {str(error)[:140]}')
    finally:
        try:
            report['submission_sha256'] = artifact_hash(target)
            report['seconds'] = round(monotonic() - began, 3)
            (work / RESULT).write_text(json.dumps(report, allow_nan=False) + '\n')
        except OSError as error:
            print('Archived pooled receipt unavailable:', type(error).__name__, flush=True)
        print({key: val for key, val in report.items() if key not in ('changes', 'native_sha256')}, flush=True)


def build(source, metadata, out, owner, candidate=False):
    raw, meta = source.read_bytes(), metadata.read_bytes()
    if (sha256(raw).hexdigest(), sha256(meta).hexdigest()) != (PARENT_SHA256, META_SHA256):
        raise ValueError('Expected the exact original author v80 notebook and mount list')
    book, settings = json.loads(raw), json.loads(meta)
    cells = book['cells']
    original = [''.join(cell['source']) for cell in cells]
    if len(cells) != 24 or settings['id'] + '/1' != PARENT:
        raise ValueError('Original author cell layout or notebook reference differs')
    slug = SLUG if candidate else SLUG + '-shadow'

    def put(index, code):
        compile(code, f'{slug}:{index}', 'exec')
        cells[index]['source'] = code.splitlines(keepends=True)

    if not candidate:
        put(0, replace_once(original[0], "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'"))
    imports = 'from hashlib import file_digest\n'
    constants = '\n'.join(f'{key} = {globals()[key]!r}' for key in ('STAGES', 'NATIVE_FILES'))
    capture = functions(Path(__file__), ('artifact_hash', 'capture_native'))
    put(7, original[7] + '\n\n' + imports + constants + '\n' + capture +
        '\n_pooled_native = capture_native(ROOT, PIPELINE_DONE)\n')
    apex_capture = functions(Path(__file__), ('capture_apex',))
    put(15, patch_apex(original[15]) + '\n\n' + apex_capture +
        '\n_pooled_post_apex = capture_apex(ROOT, globals().get("_v4_apex"))\n')
    vt = replace_once(original[23], '\n\n_vt_rerun =', '\n    return bad\n\n\n_vt_rerun =')
    put(23, replace_once(vt, 'try:\n    _vt_overlay(_vt_rerun)\n',
                         '_pooled_vt_clean = False\ntry:\n    _pooled_vt_clean = _vt_overlay(_vt_rerun) == 0\n'))
    runtime = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom math import isfinite\n'
        'from pathlib import Path\nfrom tempfile import NamedTemporaryFile\nfrom time import monotonic,time',
        '\n'.join(f'{key} = {globals()[key]!r}' for key in ('MODELS', 'PHYSICAL_FIELDS', 'RESULT', 'SHADOW', 'UPSTREAM')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        functions(HERE / 'e18096_v80_c41_physical_head.py', ('formula',)),
        functions(HERE / 'v80_depth_apply.py', ('finite_score',)),
        functions(HERE / 'sim_pair_real_blind.py', ('original_slates',)),
        functions(HERE / 'riken_pc_dual_margin_replay.py', ('read_lane',)),
        functions(HERE / 'v80_split_acquisition_physics.py', ('native_key', 'selected_scans')),
        functions(Path(__file__), ('measured_scans', 'archived_pooled_head_slot', 'finish_archived_pooled')),
        'finish_archived_pooled(ROOT, COMP, SAMPLE_IDS, NB_T0, IS_RERUN, _pooled_native, '
        f'globals().get("_v4_apex"), _pooled_post_apex, _pooled_vt_clean, {not candidate!r})',
    )) + '\n'
    compile(runtime, slug, 'exec')
    cells.append(dict(id='v80-archived-pooled-head', cell_type='code', metadata={}, outputs=[], execution_count=None,
                      source=runtime.splitlines(keepends=True)))
    unchanged = [i for i, cell in enumerate(cells[:-1]) if ''.join(cell['source']) != original[i]]
    if unchanged != ([7, 15, 23] if candidate else [0, 7, 15, 23]):
        raise ValueError('Notebook edits exceed the proposed capture and terminal hooks')
    content = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if len(content) >= 1_000_000:
        raise ValueError('Notebook exceeds the observed Kaggle upload limit')
    pin_mounts(settings, json.loads(CUSTODY.read_bytes())['catalog_observation'])
    settings.pop('id_no')
    settings.update(id=f'{owner}/{slug}', title=slug, code_file='experiment.ipynb', is_private=True)
    return write_package(out, settings, content, dict(
        source_ref=PARENT, source_sha256=PARENT_SHA256, original_inner_sha256=UPSTREAM,
        notebook_bytes=len(content), changed_original_cells=unchanged, validation_only=not candidate,
        new_model_requests=0, outputs=[RESULT, 'submission.csv'], dataset_sources=settings['dataset_sources']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'metadata', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--owner', choices=('qingyu1232', 'zhuating', 'ccjjllt', 'jiyujia'), required=True)
    cli.add_argument('--candidate', action='store_true', help='Apply only in a true competition rerun')
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
