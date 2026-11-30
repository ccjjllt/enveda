"""Grade the independently sealed VT score-only contrasts on Kaggle CPU."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import e18096_v80_native_stage_grade as e180
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
import riken_v80_terminal_loss_map as riken
from riken_v80_vt_tail_detached_grade import inject


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
BLIND = 'jiyujia/enveda-075-v80-vt-score-only-blind/1'
SLUG = 'enveda-075-v80-vt-score-only-grade'
SEAL = 'v80_vt_score_only_blind_seal.json'
ORDERS = 'v80_vt_score_only_digest_orders.json'
RESULT = 'v80_vt_score_only_grade.json'
ARMS = ('stock', 'score_only', 'pre_vt', 'score_only_protected', 'pre_vt_protected')


def exact_input(inputs, ref, filename, pin):
    slug = ref.split('/')[1].casefold()
    matches = [path for path in inputs.rglob(filename)
               if slug in {part.casefold() for part in path.parts}]
    if len(matches) != 1:
        raise ValueError(f'Expected a unique {filename} in the exact mounted source {ref}')
    path = matches[0]
    with path.open('rb') as source:
        if file_digest(source, 'sha256').hexdigest() != pin:
            raise ValueError(f'The pinned input digest differs for {filename}')
    return path


def riken_identity(label):
    key, formula = label.split('|', 1)
    pairs = [re.fullmatch(r'([A-Z][a-z]?)([1-9][0-9]*)', field) for field in formula.split(',')]
    if not re.fullmatch('[A-Z]{14}', key) or any(match is None for match in pairs):
        raise ValueError('The independently reconstructed RIKEN metric identity is malformed')
    return key, [(match[1], int(match[2])) for match in pairs]


def identity_digest(identity):
    return sha256(json.dumps(identity, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def read_raw_pre_vt(inputs, panel, identify):
    path = exact_input(inputs, panel['ref'], 'submission_before_vt.csv', panel['pre_vt_sha256'])
    with path.open(newline='') as source:
        rows = list(csv.DictReader(source))
    orders = {row['molecule_id']: [None if key is None else identity_digest(key)
                                  for key in map(identify, row['smiles'].split(';'))] for row in rows}
    if len(orders) != len(rows) or len(rows) != panel['cases']:
        raise ValueError('The pinned pre-VT file has an invalid cohort roster')
    return orders


def summarize_panel(orders, truth, panel, disjoint, raw_pre_vt):
    if orders.keys() != truth.keys() or len(truth) != panel['cases']:
        raise ValueError('Frozen VT orders and detached truth do not share the exact roster')
    if raw_pre_vt is not None and raw_pre_vt.keys() != truth.keys():
        raise ValueError('Raw pre-VT ranks and sealed terminal orders have different rosters')
    rows, actions, abstentions = [], Counter(), 0
    for mid, by_arm in sorted(orders.items()):
        candidate, scaffold, stock, pre_vt = truth[mid]
        if set(by_arm) != set(ARMS):
            raise ValueError('The frozen VT order lacks an original control or diagnostic arm')
        target = identity_digest(candidate)
        row = dict(molecule_id=mid, scaffold=scaffold)
        for arm in ARMS:
            keys = by_arm[arm]
            if (not isinstance(keys, list) or not 1 <= len(keys) == len(by_arm['stock']) <= 25
                    or len(set(keys)) != len(keys) or any(not re.fullmatch('[a-f0-9]{64}', key) for key in keys)):
                raise ValueError('Invalid official identity digest or ranking budget')
            row[arm] = next((position for position, key in enumerate(keys, 1) if key == target), 0)
            actions[arm] += keys != by_arm['stock']
        actual = row['pre_vt']
        if raw_pre_vt is not None:
            original = raw_pre_vt[mid]
            width_matches = len(original) == len(by_arm['stock'])
            if by_arm['pre_vt'] != (original if width_matches else by_arm['stock']):
                raise ValueError('The pre-VT contrast did not follow its frozen budget rule')
            actual = next((position for position, key in enumerate(original, 1) if key == target), 0)
            abstentions += not width_matches
        if row['stock'] != stock or actual != pre_vt:
            raise ValueError('A frozen stock or pre-VT order failed the previous independent rank check')
        rows.append(row)
    if dict(actions) != panel['actions'] or abstentions != panel['strata']['budget_abstentions_pre_vt']:
        raise ValueError('Frozen digest-order changes or budget abstentions differ from the blind aggregate')

    def report(subset):
        selected = [row for row in rows if row['molecule_id'] in subset]
        results = {}
        for arm in ARMS:
            stats = summary(selected, arm, 'stock')
            stats['cutoffs'] = {key: dict(count=value['count'], gained=len(value['gained']), lost=len(value['lost']))
                               for key, value in stats['cutoffs'].items()}
            stats['digest_order_changes'] = sum(orders[row['molecule_id']][arm] != orders[row['molecule_id']]['stock']
                                               for row in selected)
            results[arm] = stats
        return results

    groups = {'all': report(truth.keys())}
    if disjoint:
        groups['both_scaffold_disjoint'] = report(disjoint)
    return dict(cases=len(rows), stock_rank_parity=len(rows), pre_vt_rank_parity=len(rows),
                pre_vt_budget_abstentions=abstentions, groups=groups)


def grade(inputs, out, cfg, riken_code, e180_code):
    path = exact_input(inputs, BLIND, SEAL, cfg['blind_sha256'])
    seal = json.loads(path.read_bytes())
    if seal != cfg['blind']:
        raise ValueError('The external VT plan differs from its observed independent seal')
    ledger = json.loads(exact_input(inputs, BLIND, ORDERS, seal['orders_sha256']).read_bytes())
    if ledger.keys() != seal['panels'].keys():
        raise ValueError('The frozen ledger has another set of panels')

    riken_truth = {}

    def capture(mid, scaffold, stock, pre_vt, expected):
        if mid in riken_truth:
            raise ValueError('The detached RIKEN truth roster is duplicated')
        riken_truth[mid] = (riken_identity(expected), scaffold, stock, pre_vt)

    with TemporaryDirectory(prefix='v80-vt-independent-truth-') as folder:
        namespace = dict(replay_out=Path(folder), capture_vt_truth=capture)
        exec(compile(riken_code, 'riken_vt_truth.py', 'exec'), namespace)
        control = Path(folder) / cfg['riken_result_file']
        if sha256(control.read_bytes()).hexdigest() != cfg['riken_result_sha256']:
            raise ValueError('The detached RIKEN label replay differs from the prior verified byte digest')

    namespace = {}
    exec(compile(e180_code, 'e18096_vt_truth.py', 'exec'), namespace)
    groups, _, labels, audit = namespace['load_partition']()
    if (audit['source_hashes'] != cfg['e180_label_inputs'] or audit['excluded']
            or (len(labels), sum(map(len, groups.values())), audit['both_scaffold_disjoint'],
                audit['prior_scaffold_disjoint']) != (96, 241, 7, 74) or groups.keys() != labels.keys()):
        raise ValueError('The original independent E18096 qualification did not reproduce')
    original = cfg['e180_grade']
    path = exact_input(inputs, original['ref'], original['result_file'], original['result_sha256'])
    previous = json.loads(path.read_bytes())
    if previous['rows_sha256'] != original['rows_sha256'] or previous['archive']['ref'] != seal['panels']['e18096']['ref']:
        raise ValueError('The prior E18096 ranks are bound to a different archive')
    with exact_input(inputs, original['ref'], original['rows_file'], original['rows_sha256']).open(newline='') as source:
        rank_rows = list(csv.DictReader(source))
    ranks = {row['molecule_id']: (int(row['terminal']), int(row['pre_VT'])) for row in rank_rows}
    if len(rank_rows) != len(labels) or ranks.keys() != labels.keys():
        raise ValueError('The independently scored E18096 rank roster differs')
    e180_truth = {mid: (row['identity'], row['scaffold'] or mid, *ranks[mid]) for mid, row in labels.items()}
    e180_disjoint = {mid for mid, row in labels.items()
                     if row['train_scaffold_disjoint'] and row['prior_scaffold_disjoint']}
    identify = namespace['identity_function']()
    reports = {}
    for name, truth, disjoint in (('riken80', riken_truth, set()), ('e18096', e180_truth, e180_disjoint)):
        panel = seal['panels'][name]
        raw = read_raw_pre_vt(inputs, panel, identify) if panel['strata']['budget_abstentions_pre_vt'] else None
        reports[name] = summarize_panel(ledger[name], truth, panel, disjoint, raw)
    result = dict(status='scored', blind_ref=BLIND, blind_sha256=cfg['blind_sha256'],
                  orders_sha256=seal['orders_sha256'], panels=reports, new_model_requests=0,
                  individual_rows_exported=False, competition_submission=False)
    raw = (json.dumps(result, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(raw)
    print(json.dumps(dict(result_sha256=sha256(raw).hexdigest(), **result), allow_nan=False), flush=True)


def verified_replays(riken_receipt, e180_receipt):
    with TemporaryDirectory(prefix='v80-vt-detached-code-') as temporary:
        root = Path(temporary)
        packages = (riken.build(root / 'riken'), e180.build(root / 'e180'))
        sources = [(root / name / 'run.py').read_text() for name in ('riken', 'e180')]
        metadata = [json.loads((root / name / 'kernel-metadata.json').read_bytes()) for name in ('riken', 'e180')]
    originals = (riken_receipt, e180_receipt['package'])
    for package, prior in zip(packages, originals, strict=True):
        if any(package[key] != prior[key] for key in ('ref', 'runtime_sha256', 'metadata_sha256')):
            raise ValueError('A prior verified truth replay cannot be reproduced byte-for-byte')
    marker = "            raise ValueError('Detached endpoint ranks did not reproduce exactly')\n"
    riken_code = inject(sources[0], (
        ('out=Path("/kaggle/working")', 'out=replay_out'),
        (marker, marker + "        capture_vt_truth(mid, scaffold, final_rank, ranks['pre_vt'], expected)\n"),
    ))
    e180_code, separator, _ = sources[1].rpartition('\nscore(')
    if not separator:
        raise ValueError('The original E18096 detached score entry changed')
    return riken_code, e180_code, metadata


def build(out):
    frozen = json.loads((REFS / '075-v80-vt-score-only-blind-2026-11-30.json').read_bytes())
    blind = frozen['result']
    riken_receipt = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    e180_receipt = json.loads((REFS / '075-e18096-v80-native-stage-score-2026-11-30.json').read_bytes())['stages']['grade']
    r_mask, e_mask = riken_receipt['result'], e180_receipt['result']
    if (frozen['ref'] != BLIND or frozen['status'] != 'VERIFIED_BLIND' or frozen['kaggle_status'] != 'COMPLETE'
            or blind['status'] != 'sealed' or blind['no_labels'] is not True or blind['competition_submission']
            or blind['new_model_requests'] != 0 or set(blind['arms']) != set(ARMS)
            or riken_receipt['status'] != 'VERIFIED_RETROSPECTIVE' or e180_receipt['status'] != 'VERIFIED'
            or set(blind['panels']) != {'riken80', 'e18096'}):
        raise ValueError('Expected the frozen VT replay and verified prior independent controls')
    inputs = {'riken80': (r_mask['archive_ref'], r_mask['query_sha256'], r_mask['cases'], 212),
              'e18096': (e_mask['archive']['ref'], e_mask['archive']['query_sha256'], e_mask['cases'], e_mask['scans'])}
    for key, expected in inputs.items():
        panel = blind['panels'][key]
        if (tuple(panel[name] for name in ('ref', 'query_sha256', 'cases', 'scans')) != expected
                or panel['stock_csv_byte_parity'] is not True):
            raise ValueError('The blinded VT replay differs from a verified underlying archive')
    riken_code, e180_code, prior = verified_replays(riken_receipt, e180_receipt)
    cfg = dict(blind_sha256=frozen['aggregate_sha256'], blind=blind, riken_result_file=riken.RESULT,
               riken_result_sha256=riken_receipt['result_sha256'], e180_label_inputs=e_mask['archive']['label_inputs'],
               e180_grade=dict(ref=e180_receipt['ref'], result_file=e180.RESULT, rows_file=e180.ROWS,
                               result_sha256=e180_receipt['result_sha256'], rows_sha256=e_mask['rows_sha256']))
    entry = '\n\n'.join((
        'import csv,json,re\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory',
        '\n'.join(f'{key}={globals()[key]!r}' for key in ('ARMS', 'BLIND', 'SEAL', 'ORDERS', 'RESULT')),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        *map(getsource, (exact_input, riken_identity, identity_digest, read_raw_pre_vt, summarize_panel, grade)),
        f'grade(Path("/kaggle/input"),Path("/kaggle/working"),{cfg!r},{riken_code!r},{e180_code!r})',
    )) + '\n'
    compile(entry, SLUG, 'exec')
    assets = {key: list(dict.fromkeys(value for item in prior for value in item[key]))
              for key in ('kernel_sources', 'dataset_sources', 'competition_sources')}
    assets['kernel_sources'].extend((BLIND, e180_receipt['ref']))
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=prior[0]['docker_image'], **assets)
    return write_package(out, meta, entry.encode(), dict(device='CPU', outputs=[RESULT], labels_mounted_only_in_grade=True))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
