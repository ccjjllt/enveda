"""Stage the frozen C45 then FT rule as one isolated cell on the exact v80 entry."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import production_v80_c45_terminal as c45
from real_trace_build import functions
import riken_v80_ft_terminal_transfer as ft


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-v80-c45-ft-terminal'
RESULT = 'c45_ft_terminal_runtime.json'
SHADOW = 'c45_ft_terminal_shadow.csv'
FT_QUERY_ALIASES = ('esi-qft', 'lc-esi-qft', 'lc-esi-itft')
FT_SECONDS = 240


def expected_c45_input(work, full):
    def read(name):
        return json.loads((work / name).read_bytes())

    c45 = read(C45_RESULT)
    engine = read('v43_execution_receipt.json')
    processed = set(engine['processed_ids'])
    status = c45['status']
    if (status not in ('no_changes', 'shadow', 'applied') or c45['scoring_rerun'] is not full
            or status in ('shadow', 'applied') and (status == 'applied') is not full
            or engine['scoring_rerun'] is not full or engine['main_errors'] or not processed
            or len(engine['processed_ids']) != len(processed) or (full and engine['placeholder_rows'])
            or any(read(f'{stage}_audit.json')['status'] != 'applied' for stage in ('npx', 'e180x'))):
        raise ValueError('Expected completed native stages and the C45 result')
    name = C45_SHADOW if status == 'shadow' else 'submission.csv'
    raw = (work / name).read_bytes()
    pin = c45['submission_sha256'] if status == 'no_changes' else c45['candidate_sha256']
    stock = rankings(raw)
    if (sha256(raw).hexdigest() != pin or not processed <= stock.keys() or not c45['changes'].keys() <= processed
            or (full and processed != stock.keys()) or engine['output_rows'] != len(stock)):
        raise ValueError('The completed C45 input or roster changed')
    return stock, c45['changes'], processed, name, pin, engine.get('train', {})


def acquisition_queries(comp, processed, eligible, time_left):
    global COPIES, PANEL
    PANEL = comp
    COPIES = []
    query = defaultdict(list)
    supported, unsupported = set(), set()
    columns = ('molecule_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', *SCANS_COLUMNS)
    table = pq.ParquetFile(comp / 'test.parquet')
    for batch in table.iter_batches(columns=list(columns), batch_size=1024):
        time_left()
        for row in batch.to_pylist():
            device = norm(row['instrument_type'])
            mid, mass = str(row['molecule_id']), row['precursor_mz']
            if mid not in processed:
                continue
            if ('tims' in device or not (device in FT_QUERY_ALIASES or is_ft(device))
                    or row['adduct'] != ADDUCT or norm(row['ionization_mode']) != 'positive'
                    or not isinstance(mass, (int, float)) or not math.isfinite(mass) or mass <= 40):
                unsupported.add(mid)
                continue
            supported.add(mid)
            COPIES.append((mass, *original_mask_peaks(*(row[k] for k in SCANS_COLUMNS), mass)))
            if mid in eligible:
                spectrum = peaks(row, True)
                if spectrum is not None:
                    query[mid].append((mass, spectrum))
    return {mid: rows for mid, rows in query.items() if mid not in unsupported}, len(supported - unsupported)


def replayable_routes(work, stock, changes, eligible, library, rule, time_left):
    import vt_core

    if (rule.get('strat') != 'notrestpos' or rule.get('cmp1') is not True or rule.get('kmax') != 1
            or rule.get('fill') != [3, 8] or rule.get('noext') or rule.get('probe') or rule.get('nbonly')):
        raise ValueError('The original VT route changed')
    raw_scores = json.loads((work / 'vt_lists.json').read_bytes())
    prior = rankings((work / 'submission_before_vt.csv').read_bytes())
    apex = rankings((work / 'submission_pre_apex_extlib.csv').read_bytes())
    uniq = work / 'submission_pre_uniq.csv'
    route = rankings(uniq.read_bytes()) if uniq.is_file() else prior
    if not eligible <= (prior.keys() & apex.keys() & route.keys()):
        raise ValueError('Missing original stage ranks for an eligible molecule')
    complete = set()
    for mid in eligible & raw_scores.keys():
        time_left()
        original = stock[mid][:]
        slot = changes.get(mid)
        if slot is not None:
            if type(slot) is not int or not 2 <= slot <= min(5, len(original)):
                raise ValueError('Invalid audited C45 transposition')
            original[0], original[slot - 1] = original[slot - 1], original[0]
        active = library[mid] >= LOCK or apex[mid][0] != route[mid][0]
        if (vt_core.merge(prior[mid], raw_scores[mid], rule) if active else prior[mid]) == original:
            complete.add(mid)
    return complete


def finish_ft(work, comp, started, verified_apex, full, rule):
    from tempfile import NamedTemporaryFile

    began = monotonic()
    report = dict(status='kept_c45', scoring_rerun=full, new_model_requests=0, changes=0)
    elapsed = report['phase_seconds'] = {}
    phase, phase_start = 'route', began
    deadline = min(began + FT_SECONDS, started + 9 * 3600 - 120)
    final = work / 'submission.csv'

    def time_left():
        if monotonic() >= deadline:
            raise TimeoutError('Insufficient time to complete measured FT retrieval')

    def next_phase(name):
        nonlocal phase, phase_start
        now = monotonic()
        elapsed[phase] = round(now - phase_start, 3)
        phase, phase_start = name, now

    class DeadlineBatches:
        def __init__(self, table):
            self.table = table

        def iter_batches(self, **options):
            for batch in self.table.iter_batches(**options):
                time_left()
                yield batch

    try:
        time_left()
        initial = final.read_bytes()
        stock, c45_changes, processed, c45_file, c45_pin, train_receipt = expected_c45_input(work, full)
        report['c45_sha256'] = c45_pin
        library = json.loads((work / C45_CAPTURE).read_bytes())
        eligible = v4_eligible(processed, library, verified_apex)
        if eligible:
            evidence = pd.read_parquet(work / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
            archived = evidence.groupby(evidence.molecule_id.astype(str)).library_max.max().to_dict()
            eligible = {mid for mid in eligible if archived.get(mid) == library[mid]}
        report['weak_without_apex'] = len(eligible)
        if not eligible:
            report['status'] = 'no_actions'
            return

        queries, supported = acquisition_queries(comp, processed, eligible, time_left)
        complete = replayable_routes(work, stock, c45_changes, queries.keys(), library, rule, time_left)
        queries = {mid: queries[mid] for mid in complete}
        report.update(measured_ft=supported, eligible_ft=len(queries), usable_scans=sum(map(len, queries.values())))
        if not queries:
            report['status'] = 'no_actions'
            return

        train_file = comp / 'train.parquet'
        if comp.name.lower() != COMPETITION.lower():
            raise ValueError('Expected the native official training table')
        next_phase('train_attestation')
        mounted_train = train_file.resolve(strict=True)
        if (train_receipt.get('sha256') == TRAIN_SHA and isinstance(train_receipt.get('path'), str)
                and mounted_train == Path(train_receipt['path']).resolve()
                and mounted_train.is_relative_to(Path('/kaggle/input'))
                and train_receipt.get('bytes') == mounted_train.stat().st_size):
            report['train_attestation'] = 'engine_receipt'
        else:
            digest = sha256()
            with train_file.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    time_left()
                    digest.update(block)
            if digest.hexdigest() != TRAIN_SHA:
                raise ValueError('The pinned official FT train table changed')
            report['train_attestation'] = 'streamed'
        next_phase('index')
        train = DeadlineBatches(pq.ParquetFile(train_file))
        identify, counts = identity_function(), Counter()
        bank = index_ft(train, queries, identify, counts)
        masses = {offset: mass for by_id in bank.values() for refs in by_id.values()
                  for _, offset, mass, *_ in refs}
        next_phase('fetch_and_copy_mask')
        measured = {}
        for i, row in fetch(train, masses, SCANS_COLUMNS).items():
            time_left()
            masked = copied_spectrum(masses[i], *(row[key] for key in SCANS_COLUMNS))
            counts['native_mask_removed'] += masked
            measured[i] = None if masked else peaks(dict(row, precursor_mz=masses[i]), False)

        next_phase('rank')
        actions = Counter()
        for mid, spectra in queries.items():
            time_left()
            original = stock[mid]
            hits = ranked_ft(spectra, bank[mid], measured, counts)
            if not hits or hits[0]['score'] < .72:
                continue
            nominee = hits[0]
            target = 1 if nominee['score'] >= .80 else 2
            if nominee['smiles'] in original[:target]:
                continue
            keys = list(map(identify, original))
            if None in keys or len(keys) != len(set(keys)):
                counts['invalid_original_identity'] += 1
                continue
            changed = terminal(original, nominee, target, identify)
            after = list(map(identify, changed))
            if len(changed) != len(original) or None in after or len(after) != len(set(after)):
                raise ValueError('FT changed candidate budget or official identity uniqueness')
            if changed != original:
                stock[mid] = changed
                actions[str(target)] += 1

        report.update(status='no_actions', counters=dict(counts), changed_by_target=dict(actions))
        if not actions:
            return
        next_phase('transaction')
        output = StringIO(newline='')
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(('molecule_id', 'smiles'))
        writer.writerows((mid, ';'.join(slate)) for mid, slate in stock.items())
        payload = output.getvalue().encode()
        with NamedTemporaryFile(dir=work, prefix='.c45-ft-', delete=False) as stream:
            scratch = Path(stream.name)
            try:
                stream.write(payload)
                stream.close()
                time_left()
                if final.read_bytes() != initial or sha256((work / c45_file).read_bytes()).hexdigest() != c45_pin:
                    raise ValueError('C45 output changed before the FT transaction')
                scratch.replace(final if full else work / SHADOW)
            finally:
                scratch.unlink(missing_ok=True)
        report.update(status='applied' if full else 'shadow', changes=sum(actions.values()),
                      candidate_sha256=sha256(payload).hexdigest())
    except Exception as exc:
        report.update(status='kept_c45', reason=f'{type(exc).__name__}: {str(exc)[:200]}')
    finally:
        elapsed[phase] = round(monotonic() - phase_start, 3)
        try:
            if final.is_file():
                report['submission_sha256'] = sha256(final.read_bytes()).hexdigest()
            report['seconds'] = round(monotonic() - began, 3)
            (work / RESULT).write_text(json.dumps(report, allow_nan=False) + '\n')
        except OSError as exc:
            print(f'C45 FT receipt unavailable: {type(exc).__name__}', flush=True)
        print(report, flush=True)


def build(source, metadata, out, owner):
    with TemporaryDirectory() as stage:
        base = Path(stage) / 'c45'
        receipt = c45.build(source, metadata, base, owner, fast=True)
        book = json.loads((base / 'experiment.ipynb').read_bytes())
        options = json.loads((base / 'kernel-metadata.json').read_bytes())
    bank = run_path(str(ft.SUPPORT / 'learned_peak_pairs.py'))
    cfg = dict(RESULT=RESULT, SHADOW=SHADOW, FT_QUERY_ALIASES=FT_QUERY_ALIASES, FT_SECONDS=FT_SECONDS,
               C45_CAPTURE=c45.CAPTURE, C45_RESULT=c45.RESULT, C45_SHADOW=c45.SHADOW, LOCK=c45.LOCK,
               ADDUCT=ft.ADDUCT, META_COLUMNS=ft.META_COLUMNS, NEUTRAL_SHIFT={ft.ADDUCT: -1.007276},
               **{name: bank[name] for name in ('TRAIN_SHA', 'COMPETITION', 'SEED', 'MAX_REFS', 'MAX_ALTERNATIVES',
                                               'TOL', 'SCANS_COLUMNS')})
    native_mask = functions(HERE.parent / 'four_arm/baseline/reference_mask.py', ('peaks', 'copied_spectrum'))
    native_mask = re.sub(r'\bpeaks\(', 'original_mask_peaks(', native_mask)
    ranked = getsource(ft.ranked_ft)
    # Identical fingerprints still veto. The 0.95/min-count veto already covers the 0.97/max-count veto.
    old = 'if copy(query, ref) or (core >= .95 and matched >= .70 * min(len(query[2]), len(ref[2]))):'
    if ranked.count(old) != 1:
        raise ValueError('The previously scored FT copy rule changed')
    ranked = ranked.replace(old, 'if query[4] == ref[4] or (core >= .95 and matched >= .70 * min(len(query[2]), len(ref[2]))):')
    runtime = '\n\n'.join((
        'import csv,json,math\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
        'from hashlib import sha256\nfrom io import StringIO\nfrom pathlib import Path\n'
        'from time import monotonic\nimport numpy as np\nimport pandas as pd\nimport pyarrow.parquet as pq',
        '\n'.join(f'{name}={value!r}' for name, value in cfg.items()),
        f'BANK_SOURCES=frozenset({sorted(bank["BANK_SOURCES"])!r})',
        functions(HERE / 'npx_head_protection.py', ('rankings',)),
        functions(HERE / 'production_v80_guarded_npx.py', ('v4_eligible',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)), native_mask,
        functions(ft.SUPPORT / 'run.py', ('norm', 'peaks', 'dot')),
        functions(ft.SUPPORT / 'learned_peak_pairs.py', ('code_hash', 'is_ft', 'fetch', 'matches')),
        getsource(ft.index_ft), ranked,
        *(getsource(fn) for fn in (ft.terminal, expected_c45_input, acquisition_queries, replayable_routes, finish_ft)),
    ))
    compile(runtime, SLUG, 'exec')
    tail = ('_c45_ft_scope = {"__name__": "_c45_ft_terminal"}\n'
            f'exec({runtime!r}, _c45_ft_scope)\n'
            '_c45_ft_scope["finish_ft"](Path("/kaggle/working"), COMP, _c45_started,\n'
            '                           globals().get("_v4_apex"), IS_RERUN, VT_RULE)\n')
    compile(tail, SLUG + ':cell', 'exec')
    book['cells'].append(dict(id='c45-ft-terminal', cell_type='code', metadata={}, outputs=[], execution_count=None,
                              source=tail.splitlines(keepends=True)))
    code = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(code) >= 1_000_000 or options['enable_internet'] or options['competition_sources'] != [cfg['COMPETITION']]:
        raise ValueError('Expected the exact offline competition input and size budget')
    options.update(id=f'{owner}/{SLUG}', title=SLUG)
    meta = (json.dumps(options, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(meta)
    return dict(ref=options['id'] + '/1', c45_notebook_sha256=receipt['notebook_sha256'],
                notebook_sha256=sha256(code).hexdigest(), metadata_sha256=sha256(meta).hexdigest(),
                notebook_bytes=len(code), extra_cells=1, outputs=[RESULT, SHADOW, 'submission.csv'],
                train_sha256=cfg['TRAIN_SHA'], bank_sources=sorted(bank['BANK_SOURCES']),
                validation_only=True, new_model_requests=0)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'metadata', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--owner', default='qingyu1232', choices=('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating'))
    print(json.dumps(build(**vars(cli.parse_args()))))
