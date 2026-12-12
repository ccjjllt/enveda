"""Score the sealed Wave-149 predictions without regenerating candidates."""

import argparse
import base64
from hashlib import sha256
import json
import lzma
from pathlib import Path


RUNTIME_SHA = 'fa0b0a5a9dff17b04296ea69a8bfaf1441bf76a0210cacddc6accb8e8e079e2f'
PREDICTION_SHA = '4f1c5fb371030df0162f32705207e8b8d1346d37d27cbbb81459bd56c467c91b'


GRADE = '''
def paired_delta(rows, orders, truth, indices, real, wrong, slots):
    values, groups = [], []
    for i in indices:
        row = rows[i]
        gold, scaffold = truth[row['panel'], row['mid']]
        real_order = orders[i]['orders'][real]
        wrong_order = orders[i]['orders'][wrong]
        if len(real_order) < len(slots) or len(wrong_order) < len(slots):
            continue
        actual = rr(placed(row['base'], real_order, slots), gold)
        control = rr(placed(row['base'], wrong_order, slots), gold)
        values.append(actual - control)
        groups.append(scaffold)
    if not values:
        return dict(cases=0)
    _, block = np.unique(groups, return_inverse=True)
    size = np.bincount(block)
    delta = np.bincount(block, weights=values)
    draw = np.random.default_rng(1492026).integers(len(size), size=(4000, len(size)))
    boot = delta[draw].sum(axis=1) / size[draw].sum(axis=1)
    return dict(cases=len(values), delta_mrr25=float(np.mean(values)), ci95=np.quantile(boot, [.025,.975]).tolist())


def main():
    blind = lzma.decompress(base64.b85decode(SEALED_PREDICTIONS))
    assert hashlib.sha256(blind).hexdigest() == PREDICTION_SHA
    predictions = json.loads(blind)
    rows = load_external()
    assert len(rows) == len(predictions) == 174
    for row, pred in zip(rows, predictions, strict=True):
        if pred is not None:
            assert not row['protected'] and set(pred['orders']['anchor']).isdisjoint(row['base'])
    gold = truth_only()
    results = {}
    for name in EXTERNAL:
        ids = [i for i, row in enumerate(rows) if row['panel'] == name]
        all_rows = evaluate(rows, predictions, gold, ids)
        want, misses = BASELINES[name]
        assert abs(all_rows['base_mrr25'] - want) < 1e-12 and all_rows['misses'] == misses
        matched = []
        for i in ids:
            proposal = predictions[i]
            if proposal and proposal['donor']:
                original = gold[name, rows[i]['mid']]
                control = gold[name, proposal['donor']]
                if all(a != b for a, b in zip(original, control, strict=True)):
                    matched.append(i)
        results[name] = dict(all=all_rows,
                             pure_h=evaluate(rows, predictions, gold, [i for i in ids if rows[i]['pure_h']]),
                             matched=evaluate(rows, predictions, gold, matched),
                             real_vs_wrong={lane: {'+'.join(map(str, slots)): paired_delta(
                                 rows, predictions, gold, matched, 'paired_'+lane, 'wrong_'+lane, slots)
                                 for slots in SLOTS} for lane in ('fragment', 'merge')})
    report = dict(status='SCORED', competition_submission=False, test_read=False,
                  prediction_ref='qingyu1232/enveda-075-wave149-external-fragment-transfer/1',
                  predictions_sha256=PREDICTION_SHA, stock_sha256=REBASE_PIN, v90_sha256=MODEL_PIN,
                  shortlist_budget=TOP_K, targets=sum(row is not None for row in predictions),
                  results=results, elapsed_s=round(time.monotonic()-START, 3))
    content = json.dumps(report, sort_keys=True, indent=2, allow_nan=False).encode()
    (OUT/'external_fragment_report.json').write_bytes(content)
    print('[external-fragments]', hashlib.sha256(content).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
'''


def build(package, blind, out):
    raw, predictions = (package / 'run.py').read_bytes(), blind.read_bytes()
    if sha256(raw).hexdigest() != RUNTIME_SHA or sha256(predictions).hexdigest() != PREDICTION_SHA:
        raise ValueError('Expected exact Wave-149 v1 source and sealed output')
    original = raw.decode().split('\ndef main():')[0]
    unused = ('V90_MODULES = ', 'EN_ORDERS_B85 = ')
    original = ''.join(line for line in original.splitlines(keepends=True) if not line.startswith(unused))
    old = 'recall={str(k):sum(start[j]==0 and key in lane[:k]'
    if original.count(old) != 1:
        raise ValueError('Recall count source differs')
    original = original.replace(old, 'recall={str(k):sum(bool(start[j]==0 and key in lane[:k])')
    bundle = base64.b85encode(lzma.compress(predictions)).decode()
    source = (f'import lzma\nPREDICTION_SHA = {PREDICTION_SHA!r}\nSEALED_PREDICTIONS = {bundle!r}\n'
              + original + GRADE)
    compile(source, 'wave149-grade', 'exec')
    if len(source.encode()) >= 1_000_000:
        raise ValueError('Kaggle source exceeds the size limit')
    meta = json.loads((package / 'kernel-metadata.json').read_bytes())
    meta['kernel_sources'] = [ref for ref in meta['kernel_sources'] if 'scorer-v90-benchmark' not in ref]
    meta['dataset_sources'] = [ref for ref in meta['dataset_sources'] if 'pubchem-popularity-prior' not in ref]
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], sha256(source.encode()).hexdigest(), len(source.encode()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('package', 'blind', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    build(**vars(parser.parse_args()))
