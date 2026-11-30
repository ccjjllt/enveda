"""Blind FT retrieval and guarded terminal replay on the archived RIKEN80 stock."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import pc_guard_blind_score as prior
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SUPPORT = HERE.parent / 'library_support'
SLUG = 'enveda-075-riken-v80-ft-terminal'
SEAL = 'riken_v80_ft_terminal_seal.json'
PREDICTIONS = 'riken_v80_ft_terminal_predictions.json'
RESULT = 'riken_v80_ft_terminal_result.json'
ROWS = 'riken_v80_ft_terminal_rows.csv'
POLICY = (
    'Independent source-held retrieval on the exact measured-source-suppressed RIKEN80 v80 stock. '
    'Use positive same-adduct FT references from the five official FT study bank sources. Reject original '
    'source-mask copies, FT study copy matches and core cosine >= .95 with >= 70% of the smaller core aligned. '
    'At most four sampled '
    'references per metric identity and 25 ranked identities. Permit terminal rank 1 at cosine >= .80 or '
    'rank 2 at cosine >= .72 only with finite original library_max < .825 and confirmed original APEX '
    'non-promotion. Never displace the rank 1 candidate in the separate rank-2-only arm.'
)
CASES, SCANS = 80, 212
ADDUCT = '[M+H]+'
META_COLUMNS = ('ingest_lib', 'instrument_type', 'normalized_smiles', 'adduct', 'precursor_mz', 'num_peaks')


def frozen_stock(config):
    path = mounted(config['archive_ref'].split('/')[1], ARCHIVE_SEAL)
    seal = json.loads(payload(path, config['archive_pin']))
    gpu = json.loads(payload(path.with_name(ARCHIVE), config['gpu_pin']))
    if (seal['status'] != 'sealed' or gpu['status'] != 'sealed' or gpu['source_sha256'] != V80
            or seal['gpu_archive_sha256'] != config['gpu_pin'] or seal['query_sha256'] != config['query_pin']
            or gpu['query_sha256'] != config['query_pin'] or seal['bridge_sha256'] != config['bridge_pin']
            or (seal['cases'], seal['scans']) != (CASES, SCANS) or (gpu['cases'], gpu['scans']) != (CASES, SCANS)
            or seal['new_model_requests'] or seal['stock_last'] is not True or 'Tesla T4' not in gpu['device']):
        raise ValueError('Unexpected native archive')

    def read(name):
        return payload(path.with_name(name), gpu['hashes'][name])

    stock, before, after = [rankings(read(name)) for name in (STOCK, PRE, POST)]
    apex, actions, predictions = [json.loads(read(name)) for name in (APEX, ACTIONS, 'pc_guard_blind_predictions.json')]
    pool = pq.read_table(BytesIO(read(LIBRARY)), columns=['molecule_id', 'library_max']).to_pandas()
    library = pool.groupby('molecule_id')['library_max'].max().to_dict()
    observed = apex['observed']
    if (len(stock) != CASES or any(r.keys() != stock.keys() for r in (before, after, actions, predictions))
            or not library.keys() <= stock.keys() or not observed.keys() <= stock.keys()
            or apex['verified_both_sources'] is not True or apex['original_audit']['molecules'] != CASES
            or apex['original_audit']['promoted'] != sum(observed.values())):
        raise ValueError('Original APEX or library coverage differs')
    route = {}
    for mid, slate in stock.items():
        flag, reference = observed.get(mid), library.get(mid)
        reference = float(reference) if reference is not None and math.isfinite(reference) else None
        actionable = flag is False and reference is not None and reference < .825
        eligible = actionable and actions[mid]['complete_stages']
        if (mid in observed and (type(flag) is not bool or flag != (before[mid][0] != after[mid][0]))
                or actions[mid]['apex_promotion'] is not flag or actions[mid]['library_max'] != reference
                or actions[mid]['guarded_no_apex_weak'] is not actionable or predictions[mid]['stock'] != slate
                or predictions[mid]['eligible'] is not eligible):
            raise ValueError(f'Individual archived route differs at {mid}')
        route[mid] = dict(eligible=eligible, apex_promotion=flag, library_max=reference)
    return stock, before, after, route, gpu['hashes'][STOCK]


def physical_queries(config, stock):
    global COPIES
    path = mounted(config['bridge_ref'].split('/')[1], 'acquisition_bridge_seal.json')
    bridge = json.loads(payload(path, config['bridge_pin']))
    if (bridge['status'] != 'BRIDGED' or (bridge['cases'], bridge['scans']) != (CASES, SCANS)
            or bridge['output_sha256']['test.parquet'] != config['query_pin']):
        raise ValueError('Unexpected anonymous positive FT bridge')
    rows = pq.read_table(BytesIO(payload(path.with_name('test.parquet'), config['query_pin'])),
                         columns=['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz', *SCANS_COLUMNS]).to_pylist()
    if (len(rows) != SCANS or {r['molecule_id'] for r in rows} != stock.keys()
            or any(r['adduct'] != ADDUCT or norm(r['ionization_mode']) != 'positive'
                   or not math.isfinite(r['precursor_mz']) or r['precursor_mz'] <= 40 for r in rows)):
        raise ValueError('Changed anonymous FT scan roster')
    queries = {mid: [] for mid in stock}
    COPIES = []
    for row in rows:
        COPIES.append((row['precursor_mz'], *original_mask_peaks(
            row['ms2_mzs'], row['ms2_normalized_intensities'], row['precursor_mz'])))
        spectrum = peaks(row, True)
        if spectrum is not None:
            queries[row['molecule_id']].append((row['precursor_mz'], spectrum))
    return queries


def index_ft(train, queries, identify, counters):
    import pyarrow as pa
    import pyarrow.compute as pc
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    @lru_cache(maxsize=15000)
    def structure(smiles):
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if molecule is None or len(Chem.GetMolFrags(molecule)) != 1 or Chem.GetFormalCharge(molecule):
            return None
        key = identify(smiles)
        return (key, CalcExactMolWt(molecule)) if key is not None else None

    windows = sorted({(mass, mid) for mid, spectra in queries.items() for mass, _ in spectra})
    masses = np.asarray([mass for mass, _ in windows])
    bank = {mid: defaultdict(list) for mid in queries}
    sources = pa.array(sorted(BANK_SOURCES))
    offset = 0
    for batch in train.iter_batches(batch_size=32768, columns=list(META_COLUMNS)):
        p = batch.column('precursor_mz').to_numpy(zero_copy_only=False)
        adduct = batch.column('adduct').to_numpy(zero_copy_only=False)
        source = pc.is_in(batch.column('ingest_lib'), value_set=sources).to_numpy(zero_copy_only=False)
        lo = np.searchsorted(masses, (p - .002) / (1. + 1e-5), 'left')
        hi = np.searchsorted(masses, (p + .002) / (1. - 1e-5), 'right')
        indices = np.flatnonzero(source & np.isfinite(p) & (adduct == ADDUCT) & (lo < hi))
        for i, row in zip(indices.tolist(), batch.take(indices).to_pylist(), strict=True):
            device = norm(row['instrument_type'])
            if (row['num_peaks'] or 0) < 4 or 'tims' in device or not is_ft(device):
                continue
            smiles = row['normalized_smiles']
            info = structure(smiles)
            if info is None:
                continue
            key, neutral = info
            index = offset + i
            entry = (code_hash(f'reference/{SEED}/{index}'), index, p[i], smiles, row['ingest_lib'], device)
            for mid in {mid for mass, mid in windows[lo[i]:hi[i]]
                        if abs(neutral - mass - NEUTRAL_SHIFT[ADDUCT]) <= max(.003, neutral * 1e-5)}:
                refs = bank[mid][key]
                refs.append(entry)
                refs.sort()
                del refs[MAX_REFS:]
                counters['matched_source_rows'] += 1
        offset += len(batch)
    counters['indexed_metric_identities'] = sum(len(records) for records in bank.values())
    return bank


def ranked_ft(spectra, candidates, measured, counters):
    hits = []
    for key, refs in candidates.items():
        nominees = []
        for _, offset, precursor, smiles, source, device in refs:
            ref = measured[offset]
            if ref is None:
                counters['unusable_reference'] += 1
                continue
            near_copy = False
            alignment = []
            for mass, query in spectra:
                core, matched = dot(query, ref, core=True)
                if copy(query, ref) or (core >= .95 and matched >= .70 * min(len(query[2]), len(ref[2]))):
                    near_copy = True
                    break
                if abs(mass - precursor) <= mass * 1e-5 + .002:
                    aligned = matches(query, ref)
                    if len(aligned) >= 4:
                        alignment.append((float(sum(v[0] for v in aligned)), len(aligned)))
            if near_copy:
                counters['near_copy_removed'] += 1
            elif alignment:
                score, n = max(alignment)
                nominees.append((score, n, -offset, smiles, source, device))
            else:
                counters['below_four_matches'] += 1
        if nominees:
            score, n, neg_offset, smiles, source, device = max(nominees)
            hits.append((-score, key, n, -neg_offset, smiles, source, device))
    return [dict(score=-score, aligned=n, official_row=offset, smiles=smiles, source=source, device=device)
            for score, _, n, offset, smiles, source, device in sorted(hits)[:MAX_ALTERNATIVES]]


def terminal(stock, candidate, target, identify):
    if not candidate or not target:
        return stock
    key = identify(candidate['smiles'])
    keys = list(map(identify, stock))
    if key in keys[:target]:
        return stock
    chosen = stock[keys.index(key)] if key in keys else candidate['smiles']
    slate = [value for value, old in zip(stock, keys, strict=True) if old != key]
    slate.insert(target - 1, chosen)
    return slate[:len(stock)]


def predict(out, config):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    stock, before, after, route, stock_pin = frozen_stock(config)
    queries = physical_queries(config, stock)
    train = pq.ParquetFile(source_train(inputs))
    identify, counters = identity_function(), Counter()
    bank = index_ft(train, queries, identify, counters)
    masses = {offset: mass for by_id in bank.values() for refs in by_id.values()
              for _, offset, mass, *_ in refs}
    measured = {}
    for i, row in fetch(train, masses, SCANS_COLUMNS).items():
        masked = copied_spectrum(masses[i], *(row[key] for key in SCANS_COLUMNS))
        counters['native_mask_removed'] += masked
        measured[i] = None if masked else peaks(dict(row, precursor_mz=masses[i]), False)
    records = {}
    for mid, slate in stock.items():
        ft = ranked_ft(queries[mid], bank[mid], measured, counters)
        leader = ft[0] if ft else None
        target = rank2 = 0
        if route[mid]['eligible'] and leader:
            target = 1 if leader['score'] >= .80 else 2 if leader['score'] >= .72 else 0
            rank2 = 2 if leader['score'] >= .72 else 0
        treatment = terminal(slate, leader, target, identify)
        second = terminal(slate, leader, rank2, identify)
        before_keys, after_keys, stock_keys = (set(map(identify, v[mid])) for v in (before, after, stock))
        for entry in ft:
            key = identify(entry['smiles'])
            entry.update(in_pre_apex=key in before_keys, in_post_apex=key in after_keys, in_stock=key in stock_keys)
        if (second[0] != slate[0] or not route[mid]['eligible'] and (treatment != slate or second != slate)
                or len(treatment) != len(slate) or len(second) != len(slate)):
            raise ValueError(f'Protected rank or budget changed at {mid}')
        records[mid] = dict(**route[mid], ft=ft, terminal=treatment, rank2_only=second,
                            target=target, usable_scans=len(queries[mid]))
    pin = dump(out / PREDICTIONS, records)
    dump(out / SEAL, dict(status='sealed', policy=POLICY, config=config, stock_sha256=stock_pin,
                          predictions_sha256=pin, cases=CASES, scans=SCANS, usable_scans=sum(map(len, queries.values())),
                          train_sha256=TRAIN_SHA, bank_sources=sorted(BANK_SOURCES), counters=dict(counters),
                          eligible=sum(row['eligible'] for row in records.values()),
                          guarded_changes=sum(r['terminal'] != stock[k] for k, r in records.items()),
                          rank2_only_changes=sum(r['rank2_only'] != stock[k] for k, r in records.items()),
                          ft_nonempty=sum(bool(r['ft']) for r in records.values()), no_labels=True,
                          new_model_requests=0, competition_submission=False))


def grade_ft(out, options, prediction_slug, prediction_pin, config):
    import csv
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    panel, labels, query_pin, audited_pin = read_roster(
        options['query_ref'], options['query_pin'], options['expected'], options['bridge_ref'], options['bridge_pin'])
    _, stock, _, originals = read_predictions(
        options['blind_ref'], options['blind_pin'], options['bridge_pin'], query_pin, audited_pin, panel)
    path = mounted(FT_SEAL, prediction_slug)
    seal = checked_json(path, prediction_pin)
    if (seal['status'] != 'sealed' or seal['config'] != config or seal['policy'] != POLICY
            or (seal['cases'], seal['scans']) != (80, 212) or seal['train_sha256'] != TRAIN_PIN
            or seal['no_labels'] is not True or seal['new_model_requests'] or seal['competition_submission']):
        raise ValueError('Wrong independently sealed FT predictions')
    decisions = checked_json(path.with_name(FT_PREDICTIONS), seal['predictions_sha256'])
    archive_path = mounted(BLIND_SEAL, options['blind_ref'].split('/')[1])
    gpu = checked_json(archive_path.with_name(ARCHIVE), config['gpu_pin'])
    actions = checked_json(archive_path.with_name(ACTIONS), gpu['hashes'][ACTIONS])
    if decisions.keys() != panel.keys() or seal['stock_sha256'] != gpu['hashes'][STOCK]:
        raise ValueError('Wrong anonymous roster or original stock')
    path = mounted(RESULT, config['grade_ref'].split('/')[1])
    earlier = checked_json(path, config['grade_pin'])
    if earlier['rows_sha256'] != config['grade_rows_pin'] or earlier['blind_seal_sha256'] != config['archive_pin']:
        raise ValueError('Original independent score archive differs')
    with checked(path.with_name(ROWS), config['grade_rows_pin']).open(newline='') as handle:
        baseline = {r['molecule_id']: r for r in csv.DictReader(handle)}
    if baseline.keys() != panel.keys():
        raise ValueError('Original scored roster differs')
    identify = identity_function()
    pairs = []
    arms = ('stock', 'ft_only', 'terminal', 'rank2_only')
    for mid in sorted(panel):
        case, original = decisions[mid], originals[mid]
        if (case['eligible'] is not original['eligible'] or case['apex_promotion'] is not actions[mid]['apex_promotion']
                or case['library_max'] != actions[mid]['library_max']):
            raise ValueError(f'Prediction used a different native guard at {mid}')
        ft = case['ft']
        if (any(r['source'] not in seal['bank_sources'] or r['aligned'] < 4 or not 0 <= r['score'] <= 1.000000001
                for r in ft) or [r['score'] for r in ft] != sorted((r['score'] for r in ft), reverse=True)):
            raise ValueError(f'Invalid FT candidate evidence at {mid}')
        lead = ft[0] if ft else None
        target = 0 if not lead or not case['eligible'] else 1 if lead['score'] >= .80 else 2 if lead['score'] >= .72 else 0
        rank2 = 2 if target else 0
        if (case['target'] != target or case['terminal'] != terminal(stock[mid], lead, target, identify)
                or case['rank2_only'] != terminal(stock[mid], lead, rank2, identify)
                or case['rank2_only'][0] != stock[mid][0]):
            raise ValueError(f'Guarded intervention or preservation differs at {mid}')
        sequences = dict(stock=stock[mid], ft_only=[r['smiles'] for r in ft],
                         terminal=case['terminal'], rank2_only=case['rank2_only'])

        def rank(slate):
            keys = checked_slate(slate, identify, mid) if slate else []
            return next((n for n, (key, formula) in enumerate(keys, 1)
                         if f"{key}|{','.join(f'{atom}{count}' for atom, count in formula)}" == labels[mid][0]), 0)

        ranks = {arm: rank(sequences[arm]) for arm in arms}
        if (int(baseline[mid]['stock']) != ranks['stock']
                or baseline[mid]['scaffold'] != panel[mid]['scaffold_sha256']):
            raise ValueError(f'Original official rank differs at {mid}')
        true_ft = ft[ranks['ft_only'] - 1] if ranks['ft_only'] else None
        pairs.append(dict(molecule_id=mid, scaffold=panel[mid]['scaffold_sha256'], **ranks,
                          eligible=case['eligible'], terminal_changed=case['terminal'] != stock[mid],
                          rank2_changed=case['rank2_only'] != stock[mid], ft_hits=len(ft),
                          true_ft_source=true_ft['source'] if true_ft else None,
                          true_ft_in_native_pre_apex=true_ft['in_pre_apex'] if true_ft else None,
                          true_ft_in_native_post_apex=true_ft['in_post_apex'] if true_ft else None,
                          true_ft_in_native_stock=true_ft['in_stock'] if true_ft else None))
    table = out / FT_ROWS
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, list(pairs[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(pairs)
    groups = dict(all=pairs, eligible=[r for r in pairs if r['eligible']],
                  protected=[r for r in pairs if not r['eligible']])
    write_json(out / FT_RESULT, dict(
        status='scored', policy=POLICY, prediction_seal_sha256=prediction_pin,
        original_stock_rank_parity=len(pairs), prediction_seal=seal, rows_sha256=digest(table),
        observed_ft_true_not_in_stock=sum(r['true_ft_in_native_stock'] is False for r in pairs),
        observed_ft_true_not_in_pre_apex=sum(r['true_ft_in_native_pre_apex'] is False for r in pairs),
        true_ft_reference_sources=dict(Counter(r['true_ft_source'] for r in pairs if r['true_ft_source'])),
        metrics={k: {arm: summary(rs, arm, 'stock') for arm in arms} if rs else None for k, rs in groups.items()},
        competition_submission=False, new_model_requests=0))


def package(stage, out, owner, prediction_pin=None):
    archive = json.loads((prior.REFS / '075-riken-pc-guard-v80-archive-2026-11-29.json').read_bytes())
    bridge = json.loads((prior.REFS / '075-riken-pc-guard-acquisition-bridge-2026-11-29.json').read_bytes())
    if archive['status'] != 'SCORED' or bridge['status'] != 'BRIDGED' or archive['bridge'] != bridge['kernel']:
        raise ValueError('Expected the scored v80 archive and its exact anonymous bridge')
    cfg = dict(archive_ref=archive['gpu_ref'], archive_pin=archive['blind_seal_sha256'],
               gpu_pin=archive['blind_seal']['gpu_archive_sha256'], bridge_ref=bridge['kernel'],
               bridge_pin=bridge['seal_sha256'], query_pin=archive['query_sha256'],
               grade_ref=archive['grade_ref'], grade_pin=archive['result_sha256'],
               grade_rows_pin=archive['result']['rows_sha256'])
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    if stage == 'predict':
        base = run_path(str(SUPPORT / 'learned_peak_pairs.py'))
        constants = {k: globals()[k] for k in ('POLICY', 'SEAL', 'PREDICTIONS', 'CASES', 'SCANS', 'ADDUCT', 'META_COLUMNS')}
        constants.update(V80=archive['v80_source_sha256'], ARCHIVE_SEAL=prior.BLIND_SEAL,
                         ARCHIVE=prior.ARCHIVE, STOCK=prior.STOCK, PRE=prior.PRE_APEX, POST=prior.POST_APEX,
                         APEX=prior.APEX, ACTIONS=prior.ACTIONS, LIBRARY=prior.LIBRARY,
                         **{k: base[k] for k in ('TRAIN_SHA', 'COMPETITION', 'SEED', 'MAX_REFS', 'MAX_ALTERNATIVES',
                                                  'TOL', 'SCANS_COLUMNS')})
        declarations = '\n'.join(f'{k}={v!r}' for k, v in constants.items())
        native_mask = functions(HERE.parent / 'four_arm/baseline/reference_mask.py', ('peaks', 'copied_spectrum'))
        native_mask = re.sub(r'\bpeaks\(', 'original_mask_peaks(', native_mask)
        runtime = '\n\n'.join((
            'import csv,json,math,os,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import sha256,file_digest\n'
            'from io import BytesIO,StringIO\nfrom pathlib import Path\n'
            'import numpy as np\nimport pyarrow.parquet as pq\n'
            'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
            common['METRIC_BOOTSTRAP'], declarations, "NEUTRAL_SHIFT={'[M+H]+': -1.007276}",
            f'BANK_SOURCES=frozenset({sorted(base["BANK_SOURCES"])!r})',
            functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'rankings', 'dump')),
            functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            native_mask,
            functions(SUPPORT / 'run.py', ('norm', 'peaks', 'dot', 'copy')),
            functions(SUPPORT / 'learned_peak_pairs.py', ('file_sha', 'pin', 'source_train', 'code_hash', 'is_ft', 'fetch', 'matches')),
            *(getsource(fn) for fn in (frozen_stock, physical_queries, index_ft, ranked_ft, terminal, predict)),
            f'predict(out,{cfg!r})'))
        metadata = dict(docker_image=common['IMAGE'], competition_sources=[base['COMPETITION']],
                        dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=[cfg['archive_ref'], cfg['bridge_ref']])
        slug, outputs = SLUG, [SEAL, PREDICTIONS]
    elif re.fullmatch(r'[0-9a-f]{64}', prediction_pin or ''):
        with TemporaryDirectory() as tmp:
            old = Path(tmp) / 'grade'
            prior.build(old, cfg['archive_ref'], cfg['archive_pin'])
            runtime = (old / 'run.py').read_text()
            metadata = json.loads((old / 'kernel-metadata.json').read_bytes())
        metadata['kernel_sources'] += [f'{owner}/{SLUG}/1', cfg['grade_ref']]
        slug, outputs = SLUG + '-score', [RESULT, ROWS]
        start, anchor, tail = runtime.partition('with tempfile.TemporaryDirectory(prefix=')
        if not anchor or tail.count('    grade(out,') != 1:
            raise ValueError('Original detached truth bootstrap changed')
        tail = tail.replace('    grade(out,', '    grade_ft(out,', 1)
        options = tail.rstrip().removesuffix(')')
        declarations = dict(POLICY=POLICY, FT_SEAL=SEAL, FT_PREDICTIONS=PREDICTIONS, FT_ROWS=ROWS, FT_RESULT=RESULT)
        runtime = '\n\n'.join((start, '\n'.join(f'{k}={v!r}' for k, v in declarations.items()),
                               getsource(terminal), getsource(grade_ft),
                               anchor + options + f',{SLUG!r},{prediction_pin!r},{cfg!r})'))
    else:
        raise ValueError('Detached grading requires the sealed blind prediction digest')
    metadata.update(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False)
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{owner}/{slug}/1', config=cfg, mounts=metadata['kernel_sources'], outputs=outputs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--owner', choices=('qingyu1232', 'zhuating'), required=True)
    cli.add_argument('--prediction-pin')
    print(json.dumps(package(**vars(cli.parse_args()))))
