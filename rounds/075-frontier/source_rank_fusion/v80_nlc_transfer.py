"""Replay Samarth Mishra's public NLC A/B before the sealed native VT merge."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import v80_parent_spectrum_fixed as measured
import v80_vt_score_only_diagnostic as native
import v80_vt_score_only_grade as detached


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-v80-nlc-transfer'
BLIND_VERSION = 2
BLIND = f'{OWNER}/{SLUG}-blind/{BLIND_VERSION}'
SEAL = 'v80_nlc_transfer_seal.json'
ORDERS = 'v80_nlc_transfer_digest_orders.json'
RESULT = 'v80_nlc_transfer_score.json'
PUBLIC = 'samarthmishra208/casmi26-41a-nlc-ranks2to25/2'
PUBLIC_B = 'samarthmishra208/casmi26-41b-nlc-rank1/2'
NOTEBOOK_PINS = ('856a53396db094939f9dc2fba6e8d9820fb8a573332fffb64fa104184b622378',
                 '2d4c590ab322ff222d2139d24ca24d6fa8ee8554a2ab50f722fd408720191362')
CELL_PINS = ('3bc03ea50a64a3896583cc0cabdbbd4f73583b760adc6ad4d16b3a91231e9d4a',
             '7d0e98302c86bbd069149de8cb88f6f524b13907796fb275825a038b7c51fa62')
ARMS = ('stock', 'pre_vt', 'score_only', 'a', 'a_control', 'b', 'b_control',
        'a_no_fill', 'a_control_no_fill', 'b_no_fill', 'b_control_no_fill')
CONTRASTS = (('a', 'a_control'), ('b', 'b_control'), ('b', 'a'), ('a_no_fill', 'score_only'),
             ('b_no_fill', 'score_only'), ('a_no_fill', 'a_control_no_fill'),
             ('b_no_fill', 'b_control_no_fill'), ('b_no_fill', 'a_no_fill'))
POLICY = (
    'Reproduce both fixed native v80 terminal files byte for byte. Graft the exact public NLC scoring '
    'and A/B rerank functions before the native VT merge and reuse its archived channel candidates '
    'and scores. Align incumbent scores by literal structure and recalculate the route when the '
    'archive has no pre-UNIQ comparator. The NLC implementations differ only by a rank-one switch. '
    'Use the original NLC protection expression on archived library_max and the literal pre-APEX '
    'and NLC input heads, with byte-verified pre-APEX evidence. Preserve the matching baseline '
    'when a route change lacks its archived channel score. Compare real scans with '
    'a different anonymous measurement matched for every scan by acquisition and 10 ppm, when '
    'available. Otherwise, preserve the author peak and scan mask and intensities with one '
    'deterministic signed 0.375 Da shift of all eligible loss variants. Compare the original merge '
    'and its no-fill variant at the original budgets. Detach truth and export only digests from blind.'
)
COLUMNS = ('molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ionization_mode', 'instrument_type',
           'collision_energy_orig', 'collision_energy_orig_units', 'ms2_mzs', 'ms2_normalized_intensities')
ACQUISITION_FIELDS = (*COLUMNS, 'collision_energy_ev', 'base_peak_intensity')


def published_functions(author, author_b):
    cells = []
    books = []
    for path, book_pin, cell_pin in zip((author, author_b), NOTEBOOK_PINS, CELL_PINS, strict=True):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != book_pin:
            raise ValueError('The exact public NLC notebook differs')
        book = json.loads(raw)['cells']
        code = ''.join(book[37]['source'])
        if sha256(code.encode()).hexdigest() != cell_pin or book[37]['cell_type'] != 'code':
            raise ValueError('The original NLC cell differs')
        books.append([''.join(cell['source']) for cell in book if cell['cell_type'] == 'code'])
        cells.append(code)
    if (len(books[0]) != len(books[1]) or sum(a != b for a, b in zip(*books, strict=True)) != 1
            or cells[0].replace('NLC_RANK1 = False', 'NLC_RANK1 = True') != cells[1]):
        raise ValueError('The author A and B versions should differ by one switch')
    code = cells[0]
    end = next(node.lineno - 1 for node in ast.parse(code).body
               if isinstance(node, ast.FunctionDef) and node.name == '_nlc_apply')
    prefix = '\n'.join(code.splitlines()[:end]).strip()
    compile(prefix, 'published_nlc.py', 'exec')
    return prefix


def exact_scans(panel):
    seal = checked_json(locate(panel['bridge_ref'], 'acquisition_bridge_seal.json'), panel['bridge_sha256'])
    if (seal['status'], seal['cases'], seal['scans'], seal['output_sha256']['test.parquet']) != (
            'BRIDGED', panel['cases'], panel['scans'], panel['query_sha256']):
        raise ValueError('The anonymous measured bridge does not bind the native archive')
    path = checked(locate(panel['bridge_ref'], 'test.parquet'), panel['query_sha256'])
    parquet = pq.ParquetFile(path)
    if (parquet.schema_arrow.names != seal['input_fields'] or set(seal['input_fields']) != set(ACQUISITION_FIELDS)
            or seal.get('labels_exported', False) is not False):
        raise ValueError('The sealed bridge must contain only the original anonymous acquisition fields')
    table = parquet.read(columns=list(COLUMNS)).to_pandas()
    if (len(table) != panel['scans'] or table.molecule_id.nunique() != panel['cases']
            or not table.spectrum_id.is_unique or not np.isfinite(table.precursor_mz.to_numpy()).all()):
        raise ValueError('The measured panel has a changed scan roster')
    return {mid: frame.reset_index(drop=True) for mid, frame in table.groupby('molecule_id', sort=True)}


def acquisition_signature(row):
    energy = re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\s*(?:eV|NCE|%)?', str(row.collision_energy_orig).strip(), re.I)
    device, units = (str(getattr(row, key)).strip().casefold() for key in
                     ('instrument_type', 'collision_energy_orig_units'))
    if not energy or device in ('', 'nan', 'none') or units in ('', 'nan', 'none'):
        return None
    return str(row.adduct), str(row.ionization_mode).strip().casefold(), device, units, float(energy[1]) // 10


def organized(frame):
    return sorted(((acquisition_signature(row), float(row.precursor_mz), str(row.spectrum_id), row.Index)
                   for row in frame.itertuples()), key=lambda row: (str(row[0]), row[1], row[2]))


def distinct_scans(recipient, donor):
    left, right = (_nlc_array(row.ms2_mzs) for row in (recipient, donor))
    left, right = (np.sort(array[np.isfinite(array)]) for array in (left, right))
    if not len(left) or not len(right):
        return False
    if len(left) > len(right):
        left, right = right, left
    above = np.searchsorted(right, left)
    distance = np.minimum(np.abs(left - right[np.minimum(above, len(right) - 1)]),
                          np.abs(left - right[np.maximum(above - 1, 0)]))
    return np.count_nonzero(distance <= NLC_TOL_DA) < .90 * len(left)


def control(mid, rosters, profiles, real):
    target = profiles[mid]
    options = []
    if real and all(item[0] is not None for item in target):
        recipient = rosters[mid]
        for other, source in profiles.items():
            if mid == other or len(source) != len(target):
                continue
            pairs = list(zip(target, source, strict=True))
            if any(a[0] != b[0] or abs(a[1] - b[1]) > a[1] * 10e-6 for a, b in pairs):
                continue
            donor = rosters[other]
            if not all(distinct_scans(recipient.iloc[a[3]], donor.iloc[b[3]]) for a, b in pairs):
                continue
            delta = max(abs(a[1] - b[1]) / a[1] * 1e6 for a, b in pairs)
            swapped = recipient.copy()
            assignments = sorted((a[3], b[3]) for a, b in pairs)
            for name in COLUMNS[-2:]:
                swapped[name] = [donor.iloc[position][name] for _, position in assignments]
            specs = _nlc_spectra(swapped)
            if len(specs) == len(real):
                options.append((delta, other, specs))
    if options:
        ppm, donor, scans = min(options, key=lambda option: option[:2])
        return scans, dict(kind='wrong', donor=donor, ppm=ppm)
    shift = .375 if int(sha256(str(mid).encode()).hexdigest()[0], 16) % 2 == 0 else -.375
    return [(tol, it, variants + shift) for tol, it, variants in real], dict(kind='shift', donor=None, ppm=None)


def author_ranks(slate, scans, protect):
    global NLC_RANK1

    scores, strength = nlc_scores(scans, slate)
    if scores is None:
        return slate, slate, False, False
    NLC_RANK1 = False
    a, _ = nlc_rerank(slate, scores, strength, protect)
    NLC_RANK1 = True
    b, swapped = nlc_rerank(slate, scores, strength, protect)
    if sorted(a) != sorted(slate) or sorted(b) != sorted(slate):
        raise ValueError('The public reranker changed the fixed pre-VT candidates')
    return a, b, True, swapped


def variant_record(record, prior, slate):
    if prior == slate:
        return record
    slots = {structure: position for position, structure in enumerate(prior)}
    if len(slots) != len(prior) or set(slots) != set(slate):
        raise ValueError('The virtual tier needs an exact bijection of incumbents')
    if any(len(record[field]) != len(prior) for field in ('tower_keys', 'tower_fz')):
        raise ValueError('The sealed virtual-tier incumbent arrays have a different width')
    return {**record, **{field: [record[field][slots[structure]] for structure in slate]
                         for field in ('tower_keys', 'tower_fz')}}


def replay(out, panels):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    ledger, reports = {}, {}
    for name, panel in panels.items():
        before, stock, records, active, strong, _flags, actions = verify_panel(panel)
        mount = panel['ref'].split('/')[1]
        seal = checked_json(mounted(BLIND_SEAL, mount), panel['seal_sha256'])
        gpu = checked_json(mounted(ARCHIVE, mount), seal['gpu_archive_sha256'])
        pre_apex = archived_rankings(checked(mounted(PRE_APEX, mount), gpu['hashes'][PRE_APEX]), stock)
        rosters = exact_scans(panel)
        if not before.keys() == stock.keys() == rosters.keys() == pre_apex.keys():
            raise ValueError('Original, pre-APEX and measured rosters must agree exactly')
        profiles = {mid: organized(frame) for mid, frame in rosters.items()}
        identify = identity_function()
        cases, counts = {}, Counter()
        counts.update(dict(wrong_controls=0, shifted_controls=0, real_diagnostic=0, control_diagnostic=0,
                           real_rank1_swaps=0, control_rank1_swaps=0, real_route_changes=0,
                           control_route_changes=0, changed_route_missing_cache=0, width_abstentions=0,
                           pre_vt_real_a_reorders=0, pre_vt_real_b_reorders=0))
        changes = Counter(dict.fromkeys(ARMS, 0))
        no_fill = {key: value for key, value in RULE.items() if key != 'fill'}
        for mid, original in stock.items():
            prior = before[mid]
            positive = all(str(mode).strip().casefold().startswith('pos') for mode in rosters[mid].ionization_mode)
            if not positive:
                raise ValueError('Expected the verified positive-acquisition-only VT panels')
            record = records.get(mid)
            raw_real = _nlc_spectra(rosters[mid])
            raw_control, pairing = control(mid, rosters, profiles, raw_real)
            library = actions[mid]['library_max']
            protect = (library is not None and library >= NLC_LIB_TAU) or pre_apex[mid][0] != prior[0]
            a, b, seen, swap = author_ranks(prior, raw_real, protect)
            a_ctrl, b_ctrl, ctrl_seen, ctrl_swap = author_ranks(prior, raw_control, protect)
            counts.update(wrong_controls=pairing['kind'] == 'wrong', shifted_controls=pairing['kind'] == 'shift',
                          real_diagnostic=seen, control_diagnostic=ctrl_seen, real_rank1_swaps=swap,
                          control_rank1_swaps=ctrl_swap)

            def route(slate):
                return ((mid in active) if gpu['used_author_pre_uniq']
                        else strong[mid] or pre_apex[mid][0] != slate[0])

            used = (mid in active)
            if route(prior) != used:
                raise ValueError('Author NLC route did not reproduce the sealed archive')
            counts.update(real_route_changes=route(b) != used, control_route_changes=route(b_ctrl) != used,
                          changed_route_missing_cache=record is None and (route(b) != used or route(b_ctrl) != used))

            def after(slate, rule, comparator):
                routed = route(slate)
                if record is None and routed != used:
                    return comparator
                result = merge(slate, variant_record(record, prior, slate), rule) if routed and record is not None else slate
                if len(result) != len(original):
                    counts['width_abstentions'] += 1
                    return comparator
                return result

            if len(prior) != len(original):
                raise ValueError('This panel has no verified same-width pre-VT endpoint')
            score_only = after(prior, no_fill, original)
            arms = dict(stock=original, pre_vt=prior, score_only=score_only)
            for arm, slate in (('a', a), ('a_control', a_ctrl), ('b', b), ('b_control', b_ctrl)):
                arms[arm] = after(slate, RULE, original)
                arms[arm + '_no_fill'] = after(slate, no_fill, score_only)
            orders = {arm: [identity_digest(key) for key in keys(slate, identify)] for arm, slate in arms.items()}
            counts['pre_vt_real_a_reorders'] += a != prior
            counts['pre_vt_real_b_reorders'] += b != prior
            changes.update(arm for arm in ARMS if orders[arm] != orders['stock'])
            cases[mid] = dict(orders=orders, **pairing)
        ledger[name] = cases
        reports[name] = {**panel, 'stock_csv_byte_parity': True, 'actions': dict(changes), 'counts': dict(counts)}
    raw = (json.dumps(ledger, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / ORDERS).write_bytes(raw)
    report = dict(status='sealed', policy=POLICY, arms=list(ARMS), author_refs=[PUBLIC, PUBLIC_B],
                  author_notebooks=list(NOTEBOOK_PINS), author_cells=list(CELL_PINS),
                  cases=sum(panel['cases'] for panel in reports.values()), panels=reports, no_labels=True,
                  new_model_requests=0, orders_sha256=sha256(raw).hexdigest(),
                  individual_structures_exported=False, competition_submission=False)
    (out / SEAL).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def score_panel(orders, truth, panel, disjoint):
    if orders.keys() != truth.keys() or len(truth) != panel['cases']:
        raise ValueError('Detached truth and blinded orders have different cases')
    rows, actions = [], Counter(dict.fromkeys(ARMS, 0))
    paired = Counter()
    for mid, record in sorted(orders.items()):
        candidate, scaffold, original, before = truth[mid]
        target = identity_digest(candidate)
        arms, kind = record['orders'], record['kind']
        donor, ppm = record['donor'], record['ppm']
        if (set(arms) != set(ARMS) or kind not in ('shift', 'wrong')
                or (kind == 'shift' and (donor is not None or ppm is not None))
                or (kind == 'wrong' and (donor not in truth or donor == mid or truth[donor][0] == candidate
                                         or not 0 <= ppm <= 10.))):
            raise ValueError('The paired control does not match the frozen rule or independent identity')
        row = dict(molecule_id=mid, scaffold=scaffold, control=kind)
        for arm, slate in arms.items():
            if (not 1 <= len(slate) == len(arms['stock']) <= 25 or len(set(slate)) != len(slate)
                    or any(not re.fullmatch(r'[a-f0-9]{64}', key) for key in slate)):
                raise ValueError('A blind arm changed budget or has invalid candidate digests')
            row[arm] = next((index for index, key in enumerate(slate, 1) if key == target), 0)
            actions[arm] += slate != arms['stock']
        if row['stock'] != original or row['pre_vt'] != before:
            raise ValueError('Official-identity stock and pre-VT ranks did not reproduce independently')
        rows.append(row)
        paired[kind] += 1
    if (dict(actions) != panel['actions'] or paired['wrong'] != panel['counts']['wrong_controls']
            or paired['shift'] != panel['counts']['shifted_controls']):
        raise ValueError('Blind contrast change or control counts differ')

    def assess(records):
        metrics = {}
        for arm, compare in (*((arm, 'stock') for arm in ARMS), *CONTRASTS):
            stats = summary(records, arm, compare)
            stats['cutoffs'] = {key: dict(count=value['count'], gained=len(value['gained']), lost=len(value['lost']))
                                for key, value in stats['cutoffs'].items()}
            metrics[f'{arm}_vs_{compare}'] = stats
        return metrics

    by_control = {kind: [row for row in rows if row['control'] == kind] for kind in paired}
    groups = dict(all=assess(rows), **{kind: assess(group) for kind, group in by_control.items()})
    if disjoint:
        groups['both_scaffold_disjoint'] = assess([row for row in rows if row['molecule_id'] in disjoint])
    return dict(cases=len(rows), stock_rank_parity=len(rows), pre_vt_rank_parity=len(rows),
                groups=groups, controls=dict(paired))


def build_blind(out, author, author_b):
    panels = measured.panel_inputs()
    with TemporaryDirectory(prefix='enveda-nlc-vt-') as scratch:
        package = Path(scratch) / 'stock'
        native.build(package)
        source = (package / 'run.py').read_text()
        meta = json.loads((package / 'kernel-metadata.json').read_bytes())
    setup = source[:source.index('\ndef diagnose_panel(')]
    constants = {key: globals()[key] for key in
                 ('SEAL', 'ORDERS', 'ARMS', 'POLICY', 'PUBLIC', 'PUBLIC_B', 'NOTEBOOK_PINS', 'CELL_PINS',
                  'COLUMNS', 'ACQUISITION_FIELDS')}
    body = '\n\n'.join((setup, 'import re, pyarrow.parquet as pq',
                         '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                         published_functions(author, author_b),
                         *map(getsource, (measured.locate, exact_scans, acquisition_signature, organized, distinct_scans,
                                          control, author_ranks, variant_record, replay)),
                         f'replay(out, {panels!r})')) + '\n'
    compile(body, SLUG, 'exec')
    mounts = list(dict.fromkeys(panel[key] for panel in panels.values() for key in ('ref', 'bridge_ref')))
    meta.update(id=BLIND.rsplit('/', 1)[0], title=SLUG + '-blind', kernel_sources=mounts)
    return write_package(out, meta, body.encode(), dict(device='CPU', labels_mounted=False, outputs=[SEAL, ORDERS],
                         author_notebooks=list(NOTEBOOK_PINS), author_cells=list(CELL_PINS), new_model_requests=0),
                         version=BLIND_VERSION)


def build_grade(out, blind_pin):
    if not re.fullmatch(r'[a-f0-9]{64}', blind_pin):
        raise ValueError('Expected a verified, exact blind report SHA-256')
    panels = measured.panel_inputs()
    riken = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    e180 = json.loads((REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
    if riken['status'] != 'VERIFIED_RETROSPECTIVE' or e180['status'] != 'VERIFIED':
        raise ValueError('Expected verified independent stock and pre-VT ranks')
    riken_code, e180_code, prior = detached.verified_replays(riken, e180)
    grade = getsource(detached.grade)
    check = "    if seal != cfg['blind']:\n"
    guard = ("    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or seal['arms'] != list(ARMS)\n"
             "            or seal['author_notebooks'] != list(NOTEBOOK_PINS) or seal['author_cells'] != list(CELL_PINS)\n"
             "            or seal['no_labels'] is not True or seal['new_model_requests'] != 0\n"
             "            or seal['individual_structures_exported'] or seal['competition_submission']\n"
             "            or seal['panels'].keys() != cfg['panels'].keys()\n"
             "            or any(panel['stock_csv_byte_parity'] is not True or any(panel[k] != v\n"
             "                   for k, v in cfg['panels'][name].items()) for name, panel in seal['panels'].items())):\n")
    score = ("        raw = read_raw_pre_vt(inputs, panel, identify) if panel['strata']['budget_abstentions_pre_vt'] else None\n"
             "        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint, raw)")
    if grade.count(check) != 1 or grade.count(score) != 1:
        raise ValueError('The original verified scoring entry changed')
    grade = grade.replace(check, guard).replace(score, "        reports[name] = score_panel(ledger[name], truth, panel, disjoint)")
    output = "orders_sha256=seal['orders_sha256'], panels=reports, new_model_requests=0,"
    if grade.count(output) != 1:
        raise ValueError('The verified independent score report changed')
    grade = grade.replace(output, output + "\n                  cases=sum(p['cases'] for p in reports.values()),")
    cfg = dict(blind_sha256=blind_pin, panels=panels, riken_result_file=detached.riken.RESULT,
               riken_result_sha256=riken['result_sha256'], e180_label_inputs=e180['result']['archive']['label_inputs'],
               e180_grade=dict(ref=e180['ref'], result_file=detached.e180.RESULT, rows_file=detached.e180.ROWS,
                               result_sha256=e180['result_sha256'], rows_sha256=e180['result']['rows_sha256']))
    constants = ('ARMS', 'BLIND', 'SEAL', 'ORDERS', 'RESULT', 'CONTRASTS', 'POLICY', 'NOTEBOOK_PINS', 'CELL_PINS')
    body = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory',
        '\n'.join(f'{key}={globals()[key]!r}' for key in constants),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (detached.exact_input, detached.riken_identity, detached.identity_digest, score_panel)),
        grade, f'grade(Path("/kaggle/input"),Path("/kaggle/working"),{cfg!r},{riken_code!r},{e180_code!r})',
    )) + '\n'
    compile(body, SLUG, 'exec')
    assets = {key: list(dict.fromkeys(value for package in prior for value in package[key]))
              for key in ('kernel_sources', 'dataset_sources', 'competition_sources')}
    assets['kernel_sources'].extend((BLIND, e180['ref']))
    meta = dict(id=f'{OWNER}/{SLUG}-score', title=SLUG + '-score', code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                docker_image=prior[0]['docker_image'], **assets)
    return write_package(out, meta, body.encode(), dict(device='CPU', outputs=[RESULT], labels_mounted_only_in_grade=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    blind = stages.add_parser('blind')
    blind.add_argument('--author', type=Path, required=True)
    blind.add_argument('--author-b', type=Path, required=True)
    blind.set_defaults(assemble=build_blind)
    grade = stages.add_parser('grade')
    grade.add_argument('--blind-pin', required=True)
    grade.set_defaults(assemble=build_grade)
    for stage in (blind, grade):
        stage.add_argument('--out', type=Path, required=True)
    arguments = vars(parser.parse_args())
    arguments.pop('stage')
    build = arguments.pop('assemble')
    print(json.dumps(build(**arguments), allow_nan=False))
