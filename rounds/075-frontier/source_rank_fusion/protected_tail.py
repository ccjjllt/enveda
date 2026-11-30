"""Measure whether the C41 shortlist can recover missing structures within a fixed final budget."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from pc_positions import GRADE_SHA, PARENT, ROSTER_SHA, from_archive, mounted

SLUG = 'enveda-075-pubchem-protected-tail'
ARMS = ('stock', 'last_five_new', 'first_five_locked_rrf')


def last_five_new(stock, pc):
    present = set(stock)
    fresh = [item for item in dict.fromkeys(pc) if item not in present]
    n = min(5, max(0, len(stock) - 20), len(fresh))
    return stock[:-n] + fresh[:n] if n else stock.copy()


def propose(stock, pc, stock_ranks, pc_ranks):
    present = set(stock)
    tail = last_five_new(stock, pc)
    # Match the previously frozen equal-source RRF and break ties by stock then C41.
    sr = {item: pos for pos, item in stock_ranks.items()}
    pr = {item: pos for pos, item in pc_ranks.items()}
    def priority(item):
        a = 3 / (2 + sr[item]) if item in sr else 0
        b = 3 / (2 + pr[item]) if item in pr else 0
        return (-(a + b), sr.get(item, 99), pr.get(item, 99))
    head = stock[:5]
    rest = sorted((present | set(pc)) - set(head), key=priority)
    locked = (head + rest)[:len(stock)]
    if tail[:20] != stock[:20] or locked[:5] != head:
        raise ValueError('A protected prefix moved')
    if any(len(set(arm)) != len(stock) or len(arm) != len(stock) for arm in (tail, locked)):
        raise ValueError('Invalid candidate budget')
    return dict(stock=stock, last_five_new=tail, first_five_locked_rrf=locked)


def run():
    out = Path('/kaggle/working')
    original = json.loads(mounted('heldout_ranks.json', ROSTER_SHA).read_bytes())
    if {p: len(rows) for p, rows in original.items()} != {'NP60': 60, 'MB110': 110, 'E180': 121}:
        raise ValueError('Unexpected source roster')
    frozen = {}
    for panel, cohort in original.items():
        frozen[panel] = {}
        for mid, arms in cohort.items():
            stock, sr = from_archive(arms['stock'])
            pc, pr = from_archive(arms['pc'])
            if list(sorted(sr)) != list(range(1, len(stock) + 1)) or max(pr, default=0) > 25:
                raise ValueError('Unexpected archived ranks')
            frozen[panel][mid] = dict(arms=propose(stock, pc, sr, pr), pc_by_rank=pr)
    seal = out / 'protected_tail_predictions.json'
    seal.write_text(json.dumps(frozen, separators=(',', ':')) + '\n')

    with mounted('source_rank_rows.csv', GRADE_SHA).open(newline='') as f:
        observed = {(r['panel'], r['molecule_id']): r for r in csv.DictReader(f)}
    panels = {}
    per_query = []
    for panel, cases in json.loads(seal.read_bytes()).items():
        rows = []
        for mid, case in cases.items():
            old = observed[panel, mid]
            stock, pc = int(old['stock']), int(old['pc'])
            orders = case['arms']
            original_hit = orders['stock'][stock - 1] if stock else None
            source_hit = case['pc_by_rank'][str(pc)] if pc else None
            if original_hit and source_hit and original_hit != source_hit:
                raise ValueError('Official source identities disagree')
            truth = original_hit or source_hit
            if bool(truth) != (old['union_contains_truth'] == 'True'):
                raise ValueError('Unexpected source union')
            row = dict(panel=panel, molecule_id=mid, pc=pc)
            for name, order in orders.items():
                row[name] = order.index(truth) + 1 if truth in order else 0
                row[name + '_changed'] = order != orders['stock']
            rows.append(row)
        per_query.extend(rows)
        panels[panel] = {}
        for arm in ARMS:
            rr = sum(1/r[arm] for r in rows if r[arm]) / len(rows)
            metrics = dict(mrr25=rr, changed=sum(r[arm + '_changed'] for r in rows))
            for k in (1, 5, 25):
                gained = [r['molecule_id'] for r in rows if 0 < r[arm] <= k and not 0 < r['stock'] <= k]
                lost = [r['molecule_id'] for r in rows if 0 < r['stock'] <= k and not 0 < r[arm] <= k]
                metrics['top' + str(k)] = dict(count=sum(0 < r[arm] <= k for r in rows), gained=gained, lost=lost)
            panels[panel][arm] = metrics
    path = out / 'protected_tail_rows.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_query[0]))
        writer.writeheader()
        writer.writerows(per_query)
    report = dict(status='scored', panels=panels, roster_sha256=ROSTER_SHA, original_ranks_sha256=GRADE_SHA,
                  predictions_sha256=sha256(seal.read_bytes()).hexdigest(), per_query_sha256=sha256(path.read_bytes()).hexdigest(),
                  scope='Retrospective development, known C43 loss in MB110 and whole-list RRF domain differences. No thresholds or identities fitted. Primary replaces up to five lowest ranks beyond rank 20 with first previously absent C41 structures. Secondary protects first five then uses previously frozen equal-source RRF.')
    (out / 'protected_tail_summary.json').write_text(json.dumps(report, indent=2) + '\n')


def build(out):
    import inspect
    from runpy import run_path
    template = run_path(str(Path(__file__).resolve().parents[1] / 'virtual_np/build.py'))
    src = Path(__file__).read_text()
    shared = f'PARENT={PARENT!r}\nROSTER_SHA={ROSTER_SHA!r}\nGRADE_SHA={GRADE_SHA!r}\n'
    shared += inspect.getsource(mounted) + '\n' + inspect.getsource(from_archive)
    src = src[:src.index('\ndef build(out):')].replace(
        'from pc_positions import GRADE_SHA, PARENT, ROSTER_SHA, from_archive, mounted', shared) + '\nrun()\n'
    compile(src, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(src)
    meta = dict(id='jiyujia/' + SLUG, title=SLUG, code_file='run.py', kernel_type='script',
                language='python', is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[], dataset_sources=[], kernel_sources=['jiyujia/' + PARENT + '/1'],
                docker_image=template['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(**vars(parser.parse_args()))
