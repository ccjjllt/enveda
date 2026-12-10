"""Evaluate corroborated C34 top-100 insertions on the frozen negative panel."""

import argparse
import json
from pathlib import Path

from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import RUNNER as PAIR, pick_functions
from build_negative_c34_complement_cpu import RUNNER as C34
from build_negative_scaffold_fusion_cpu import PANEL, SLUG as WIDE_SLUG
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave93-negative-deep-support'
PANEL_SHA = '2b14dc3bdff768be59e661fd6a4923b0137499537b239211f04a15d2169143f6'
WIDE_REPORT_SHA = '525ed486d0430fd172f8c9c544d8e06db03ee059d7696b60860bf5322f40e0ff'
C34_TOP100_SHA = '2b03841afcd1fd68385e7e9bb7bd0900e151a0e00b508cfa085ef87ef5a45dbc'

RUN = r'''
from collections import Counter


def read_sealed(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'The frozen input differs: {path.name}')
    return data


def new_items(order, incumbent):
    return [key for key in order if key not in incumbent]


def insert(order, key, slot):
    if key is None:
        return order
    offset = slot - 1
    return (order[:offset] + [key] + order[offset:])[:25]


def first_supported(items, support):
    return next((key for key in items if key in support), None)


def rank(order, key):
    return order.index(key) + 1 if key in order else 0


def grade(rows, truth, seed=932026):
    gold = [truth[row['mid']] for row in rows]
    scores, report = {}, {}
    for arm in rows[0]['arms']:
        ranks = [rank(row['arms'][arm], key) for row, key in zip(rows, gold, strict=True)]
        scores[arm] = np.asarray([1. / value if value else 0. for value in ranks])
        changed = sum(row['arms'][arm] != row['arms']['head5'] for row in rows)
        report[arm] = dict(mrr25=float(scores[arm].mean()), changed=changed, top1=ranks.count(1),
                           top5=sum(0 < value <= 5 for value in ranks), top25=sum(value > 0 for value in ranks))
    indices = np.random.default_rng(seed).integers(len(rows), size=(4000, len(rows)))
    def difference(a, b):
        delta = scores[a] - scores[b]
        return dict(delta=float(delta.mean()), ci95=np.quantile(delta[indices].mean(axis=1), [.025,.975]).tolist(),
                    improved=int(np.count_nonzero(delta > 0)), harmed=int(np.count_nonzero(delta < 0)))
    for arm in scores.keys() - {'head5'}:
        report[arm].update(difference(arm, 'head5'))
    gaps = {'deep_slot2_vs_unfiltered': difference('deep_slot2', 'unfiltered_slot2')}
    if 'wrong_slot2' in scores:
        gaps['deep_slot2_vs_wrong'] = difference('deep_slot2', 'wrong_slot2')
        gaps['deep_slot5_vs_wrong'] = difference('deep_slot5', 'wrong_slot5')
    return dict(n=len(rows), results=report, comparisons=gaps)


wide_path = find_file(WIDE_MOUNT, 'negative_scaffold_fusion_report.json')
wide_raw = read_sealed(wide_path, WIDE_REPORT_SHA)
wide = json.loads(wide_raw)
if wide['status'] != 'SCORED' or wide['panel_sha256'] != PANEL_SHA:
    raise ValueError('Expected the exact sealed scaffold-held source panel.')
blind = read_sealed(wide_path.with_name('negative_scaffold_fusion_blind.json'),wide['predictions_sha256'])
original = read_sealed(wide_path.with_name('native_head_c34_original.json'), C34_TOP100_SHA)
native = json.loads(original)
plans, paired = [], []
for row in json.loads(blind):
    mid, arms = row['mid'], row['arms']
    head = arms['head5']
    literals = (native.get(mid) or {}).get('pc', [])
    if c34_digests(literals[:25]) != arms['c34']:
        raise ValueError(f'C34 top-25 order differs from archived predictions at {mid}.')
    deep = set(c34_digests(literals)) - set(arms['c34'])
    outsider = new_items(arms['wide'], head)
    chosen = first_supported(outsider, deep)
    unfiltered = outsider[0] if chosen else None
    decisions = dict(head5=head, wide=arms['wide'], deep_slot2=insert(head,chosen,2),
                     deep_slot5=insert(head,chosen,5), unfiltered_slot2=insert(head,unfiltered,2))
    plans.append(dict(mid=mid, arms=decisions, choice=chosen, supported=[key for key in outsider if key in deep]))
    if chosen and 'wide_wrong' in arms:
        wrong = first_supported(new_items(arms['wide_wrong'],head),deep)
        if wrong:
            matched = dict(decisions, wrong_slot2=insert(head,wrong,2), wrong_slot5=insert(head,wrong,5))
            paired.append(dict(mid=mid, arms=matched, choice=chosen, wrong=wrong))
sealed=json.dumps(dict(all=plans, paired=paired),sort_keys=True,separators=(',', ':'),allow_nan=False).encode()
(OUT/'negative_deep_support_blind.json').write_bytes(sealed)
pin=hashlib.sha256(sealed).hexdigest()
print('[negative-deep-support] sealed',pin,flush=True)

panel_path = find_file(PANEL_MOUNT,'negative_scaffold_panel.json')
panel = json.loads(read_sealed(panel_path,PANEL_SHA))
labels_path=panel_path.with_name('labels.parquet')
read_sealed(labels_path,panel['output_sha256']['labels.parquet'])
labels=pd.read_parquet(labels_path)
truth={str(row.molecule_id):official_digest_and_scaf(row.truth_smiles)[0] for row in labels.itertuples(index=False)}
if set(truth) != {row['mid'] for row in plans}:
    raise ValueError('Frozen predictions and labels have different rosters.')
coverage=Counter(
    'correct_novel_choice' if truth[row['mid']] == row['choice'] else 'other_novel_choice'
    for row in plans if row['choice'] is not None
)
coverage.update(dict(wide_novel_truth_available=sum(truth[row['mid']] in new_items(row['arms']['wide'],row['arms']['head5'])
                                                    for row in plans),
                     deep_supported_truth_available=sum(truth[row['mid']] in row['supported'] for row in plans),
                     c34_top100_truth_available=sum(key in c34_digests((native.get(mid) or {}).get('pc',[]))
                                                    for mid,key in truth.items())))
report=dict(status='SCORED',competition_submission=False,predictions_sha256=pin,source_sha256=wide['predictions_sha256'],
            source_report_sha256=hashlib.sha256(wide_raw).hexdigest(),c34_top100_sha256=hashlib.sha256(original).hexdigest(),
            panel_sha256=PANEL_SHA,coverage=coverage,all=grade(plans,truth),paired=grade(paired,truth) if paired else None,
            elapsed_s=round(time.monotonic()-START,3))
data=json.dumps(report,indent=2,sort_keys=True,allow_nan=False).encode()
(OUT/'negative_deep_support_report.json').write_bytes(data)
print('[negative-deep-support] complete',hashlib.sha256(data).hexdigest(),flush=True)
'''


def build(out, wide_version):
    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',))))
    settings = dict(HELPERS=helpers, WIDE_MOUNT=WIDE_SLUG, PANEL_MOUNT=PANEL.split('/')[1], PANEL_SHA=PANEL_SHA,
                    WIDE_REPORT_SHA=WIDE_REPORT_SHA, C34_TOP100_SHA=C34_TOP100_SHA)
    preamble = '\n'.join(f'{key} = {value!r}' for key,value in settings.items())
    runtime = DEEP.split('exec(FRAGMENT_MODULE',1)[0]
    entry = '\n'.join((preamble, runtime, pick_functions(C34, ('c34_digests',)), RUN))
    compile(entry, SLUG, 'exec')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(entry)
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    competition_sources=[], dataset_sources=['metric/rdkit-2026-3-3-wheel/1'],
                    kernel_sources=[PANEL, f'zhuating/{WIDE_SLUG}/{wide_version}'])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--wide-version',required=True,type=int)
    args=parser.parse_args()
    build(args.out,args.wide_version)
