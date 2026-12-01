"""Attribute terminal H/Na rank changes on the independently labeled 32-pair panel."""

import argparse
from base64 import b64encode
import csv
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path
from zlib import compress

import multims2_v80_terminal_grade as terminal


HERE = Path(__file__).resolve().parent
REFS = terminal.ROOT / 'data/references'
SLUG = 'enveda-075-multims2-v80-stage-attribution'
OUTPUT = 'multims2_v80_stage_attribution.json'
SEAL = 'multims2_v80_c34_terminal_seal.json'
STAGE_FILES = ('pc_lists.json', 'eng_lists.json', 'e004_candidate_inputs.json', 'four_source_lists.json',
               'baseline_submission.csv', 'submission_before_vt.csv', 'submission.csv')
MAIN_STAGES = ('C34', 'C41', 'C45', 'pre_VT', 'terminal')
DONORS = ('prefusion', 'engine2', 'C34', 'C41', 'base_tail', 'fusion_overflow')
WIDTHS = dict.fromkeys((*MAIN_STAGES, 'prefusion', 'main'), 25) | dict(engine2=40, base_tail=60, fusion_overflow=15)


def original_slates(raw):
    table = csv.DictReader(StringIO(raw.decode()))
    rows = list(table)
    slates = {r['molecule_id']: r['smiles'].split(';') for r in rows}
    if (table.fieldnames != ['molecule_id', 'smiles'] or len(slates) != len(rows)
            or any(not 1 <= len(values) <= 25 or not all(values) for values in slates.values())):
        raise ValueError('Unexpected 25-slot submission format')
    return slates


def collect(scratch, receipts):
    inputs, slates = {}, {}
    aliases = None
    for arm, receipt in receipts.items():
        def read(name):
            return (scratch / f'{arm.replace("_", "-")}__{name}').read_bytes()

        raw = read(SEAL)
        if sha256(raw).hexdigest() != receipt['aggregate_sha256'] or json.loads(raw) != receipt['result']:
            raise ValueError(f'Terminal seal mismatch in {arm}')
        known = receipt['result']['observed_hashes']
        source = {name: read(name) for name in STAGE_FILES}
        files = {name: sha256(raw).hexdigest() for name, raw in source.items()}
        if any(files[name] != known[name] for name in files.keys() & known.keys()):
            raise ValueError(f'Terminal input changed in {arm}')
        inputs[arm] = dict(ref=receipt['ref'], seal_sha256=receipt['aggregate_sha256'],
                           sealed_files={n: files[n] for n in STAGE_FILES if n in known},
                           exact_version_files={n: files[n] for n in STAGE_FILES if n not in known})

        pc, eng, e004, four = (json.loads(source[n]) for n in STAGE_FILES[:4])
        if (e004['engine2'] != eng or any({k: row[name] for k, row in four.items()} != slate
                for name, slate in (('prefusion', e004['prefusion']),
                    ('engine2', {k: row['smiles'] for k, row in eng.items()}),
                    ('pubchem', {k: row['pc'] for k, row in e004['pubchem'].items()})))):
            raise ValueError(f'The independently archived stage copies disagree in {arm}')
        tables = dict(C34={k: row['pc'] for k, row in pc.items()},
                      C41={k: row['pc'] for k, row in e004['pubchem'].items()},
                      engine2={k: row['smiles'] for k, row in eng.items()}, main={k: row['main'] for k, row in four.items()},
                      **{name: e004[name] for name in ('prefusion', 'base_tail', 'fusion_overflow')})
        for stage, file in zip(MAIN_STAGES[2:], STAGE_FILES[4:], strict=True):
            tables[stage] = original_slates(source[file])
        for stage, rows in tables.items():
            if aliases is None:
                aliases = set(rows)
            if (rows.keys() != aliases or len(rows) != 32 or any(not re.fullmatch('[a-f0-9]{24}', key) for key in rows)
                    or any(not isinstance(row, list) or len(row) > WIDTHS[stage]
                           or any(not isinstance(s, str) or not s or ';' in s for s in row) for row in rows.values())):
                raise ValueError(f'Unexpected anonymous stage slate in {arm}/{stage}')
        slates[arm] = tables
    return inputs, json.dumps(slates, separators=(',', ':')).encode()


def rank(values, identity):
    return next((i for i, value in enumerate(values, 1) if value == identity), 0)


def rr(position):
    return 1.0 / position if position else 0.0


def rank_summary(before, after):
    delta = [rr(b) - rr(a) for a, b in zip(before, after, strict=True)]
    bootstrap = np.random.default_rng(20261201).integers(0, len(delta), (4000, len(delta)))
    return dict(mrr25=float(np.mean([rr(x) if x <= 25 else 0 for x in after])),
                rank_histogram={str(k): after.count(k) for k in sorted(set(after))},
                rank_gain=sum(d > 0 for d in delta), rank_loss=sum(d < 0 for d in delta),
                delta_reciprocal_rank=float(np.mean(delta)),
                paired_identity_ci95=np.quantile(np.asarray(delta)[bootstrap].mean(axis=1), [.025, .975]).tolist(),
                top={k: dict(count=sum(0 < pos <= k for pos in after),
                             gained=sum(0 < b <= k and not 0 < a <= k for a, b in zip(before, after)),
                             lost=sum(0 < a <= k and not 0 < b <= k for a, b in zip(before, after))) for k in (1, 5, 25)})


def protected_report(stages, labels, baseline):
    report = dict(missing_terminal_donor_visibility={}, oracle={}, last_slot_policies={})
    wide_stages = [stages[d] for d in (*DONORS, 'main', 'C45', 'pre_VT')]
    available = [any(label in source[i] for source in wide_stages) for i, label in enumerate(labels)]
    for donor in (*DONORS, 'main', 'C45', 'pre_VT'):
        report['missing_terminal_donor_visibility'][donor] = sum(
            a == 0 and label in donor_row for a, label, donor_row in zip(baseline, labels, stages[donor], strict=True))
    report['terminal_missing'] = sum(a == 0 for a in baseline)
    report['terminal_missing_visible_in_any_archive'] = sum(a == 0 and b for a, b in zip(baseline, available, strict=True))

    def oracle(keep, with_recovery):
        after = [keep + 1 if a > keep or (a == 0 and with_recovery and b and len(v) == 25) else a
                 for a, b, v in zip(baseline, available, stages['terminal'], strict=True)]
        return rank_summary(baseline, after)

    for keep in (1, 5, 20, 24):
        report['oracle'][str(keep)] = dict(reorder_only=oracle(keep, False), archived_recovery=oracle(keep, True))

    for label, donor, support in (('C34', 'C34', None), ('C41', 'C41', None),
                                  ('overflow', 'fusion_overflow', None),
                                  ('overflow_engine2', 'fusion_overflow', 'engine2')):
        altered = []
        for i, row in enumerate(stages['terminal']):
            acceptable = set(stages[support][i]) if support else set(stages[donor][i])
            candidate = next((x for x in stages[donor][i] if x is not None and x not in row and x in acceptable), None)
            altered.append(row[:24] + [candidate] if len(row) == 25 and candidate is not None else row)
        report['last_slot_policies'][label] = dict(changed=sum(a != b for a, b in zip(stages['terminal'], altered)),
            **rank_summary(baseline, [rank(row, label) for row, label in zip(altered, labels, strict=True)]))
    return report


def grade(out, pins, sources, payload_pin, encoded):
    from base64 import b64decode
    from rdkit import RDLogger
    from zlib import decompress

    RDLogger.DisableLog('rdApp.*')
    bridge_path = checked(mounted('acquisition_bridge_seal.json', pins['bridge']['ref'].split('/')[1]), pins['bridge']['pin'])
    locked = checked(mounted(pins['freeze']['seal'], pins['freeze']['ref'].split('/')[1]), pins['freeze']['pin'])
    asset_path = checked(mounted(SOURCE_SEAL, pins['asset']['ref'].split('/')[1]), pins['asset']['pin'])
    bridge, asset = (json.loads(path.read_bytes()) for path in (bridge_path, asset_path))
    roster = json.loads(checked(locked.with_name(pins['freeze']['roster']), pins['freeze']['roster_pin']).read_bytes())
    if (bridge['status'], bridge['cases'], bridge['scans'], bridge['labels_exported'], bridge['competition_test_read'],
            bridge['scope'], roster['scope'], asset['data_license']) != ('BRIDGED', 32, 64, False, False, SCOPE, SCOPE, 'CC0-1.0'):
        raise ValueError('Unexpected source-held bridge or author data')
    labels, _, _ = bind_truth(checked(asset_path.with_name(SOURCE_ROWS), asset['cid_sha256']), roster['pairs'])
    chosen = {}
    for alias, identity in sorted(labels.items()):
        chosen.setdefault(identity, alias)
    aliases = sorted(chosen.values())
    sample = checked(bridge_path.with_name('sample_submission.csv'), bridge['output_sha256']['sample_submission.csv'])
    if len(aliases) != 32 or set(aliases) != set(original_slates(sample.read_bytes())):
        raise ValueError('Author labels and frozen sample roster differ')

    raw = decompress(b64decode(encoded, validate=True))
    if sha256(raw).hexdigest() != payload_pin:
        raise ValueError('Projected stage payload failed its integrity check')
    payload = json.loads(raw)
    identify = identity_function()
    labels = [labels[key] for key in aliases]
    tables, ranks, results = {}, {}, {}
    for arm, slates in payload.items():
        if any(entries.keys() != set(aliases) for entries in slates.values()):
            raise ValueError('A source stage does not address the frozen author roster')
        tables[arm] = table = {s: [list(map(identify, entries[k])) for k in aliases] for s, entries in slates.items()}
        ranks[arm] = observed = {s: [rank(row, label) for row, label in zip(rows, labels, strict=True)] for s, rows in table.items()}
        results[arm] = dict(
            stages={s: rank_summary(observed[s], observed[s]) for s in table},
            stage_transitions={f'{a}_to_{b}': rank_summary(observed[a], observed[b])
                               for a, b in zip(MAIN_STAGES[:-1], MAIN_STAGES[1:], strict=True)},
            protected=protected_report(table, labels, observed['terminal']))
        if results[arm]['stages']['terminal']['top'][1]['count'] != 27 or abs(
                results[arm]['stages']['terminal']['mrr25'] - .8898809523809523) > 1e-12:
            raise ValueError('Final score does not match the previously verified terminal grade')

    paired = {}
    for stage, before in tables['stock'].items():
        after = tables['proton_only'][stage]
        paired[stage] = dict(
            changed_order=sum(a != b for a, b in zip(before, after)),
            changed_members=sum(set(a) != set(b) for a, b in zip(before, after)),
            changed_heads=sum(a[:1] != b[:1] for a, b in zip(before, after)),
            **rank_summary(ranks['stock'][stage], ranks['proton_only'][stage]))

    record = dict(status='scored', cases=32, scans=64, pinned_inputs=pins, stage_sources=sources,
                  stage_payload_sha256=payload_pin, results=results, proton_only_vs_stock=paired,
                  labels_exported=False, individual_rows_exported=False, competition_submission=False,
                  official_test_read=False, new_model_requests=0)
    write_json(out / OUTPUT, record)
    print('MULTIMS2_V80_STAGE_ATTRIBUTION', record['cases'], record['status'], flush=True)


def package(out, stage_dir, owner):
    stock, proton = (REFS / f'075-multims2-v80-c34-terminal-{arm}-2026-12-01.json' for arm in ('stock', 'proton-only'))
    pins = terminal.terminal_pins(stock, proton)
    sources, payload = collect(stage_dir, {arm: json.loads(path.read_bytes()) for arm, path in
                                          (('stock', stock), ('proton_only', proton))})
    common = run_path(str(HERE.parent/'virtual_np/build.py'))
    helpers = run_path(str(HERE.parent/'source_rank_fusion/real_trace_build.py'))['functions']
    identity = run_path(str(HERE.parent/'virtual_np/c39_request_cache.py'))['identity_function']
    custody, multi = terminal.custody, terminal.multi
    declarations = dict(SOURCE_SEAL=multi.census.SOURCE_SEAL, SOURCE_ROWS=multi.census.SOURCE_ROWS,
                        SCOPE=multi.prediction.MULTIMS2_SCOPE, OUTPUT=OUTPUT, MAIN_STAGES=MAIN_STAGES, DONORS=DONORS)
    packed = b64encode(compress(payload, 9)).decode()
    pin = sha256(payload).hexdigest()
    code = '\n\n'.join((
        'from collections import Counter,defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from io import StringIO\nfrom pathlib import Path\nimport csv,json,subprocess,sys\nimport numpy as np\ninputs=Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k,v in declarations.items()),
        helpers(HERE.parent/'e180_holdout/curate.py', ('normalize',)),
        *(getsource(f) for f in (custody.digest, custody.checked, custody.mounted, custody.write_json, identity, original_slates,
                                 multi.measured_energy, multi.peak_key, multi.bind_truth, rank, rr, rank_summary,
                                 protected_report, grade)),
        f'grade(Path("/kaggle/working"),{pins!r},{sources!r},{pin!r},{packed!r})', '',
    )).encode()
    receipt = terminal.write_package(out, SLUG, owner, code, OUTPUT, common['IMAGE'],
                                     [pins[name]['ref'] for name in ('bridge', 'asset', 'freeze')], [common['WHEEL']+'/1'])
    return dict(receipt, pinned_inputs=pins, stage_sources=sources, stage_payload_sha256=pin, runtime_bytes=len(code))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage-dir', type=Path, required=True)
    parser.add_argument('--owner', default='qingyu1232')
    print(json.dumps(package(**vars(parser.parse_args()))))
