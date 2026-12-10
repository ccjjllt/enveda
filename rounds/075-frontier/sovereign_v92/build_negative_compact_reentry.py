"""Reuse the TIC experiment's scores to audit compact-pool re-entry at slot five."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from build_negative_scaffold_fusion_cpu import WIDE_REPORT_SHA


BASE_RUNTIME_SHA = '2d6c42a975eda5dd2d3ce3aca58f25f7f294cd6f62d535a65202f5ad908de7ab'
WIDE_SOURCE = 'zhuating/enveda-075-wave91-negative-scaffold-fusion/2'

SETUP = r'''
def wide_parent():
    path = find_file(WIDE_MOUNT, 'negative_scaffold_fusion_report.json')
    source = json.loads(pinned_file(path, WIDE_REPORT_SHA).read_bytes())
    roster = pinned_file(path.with_name('negative_scaffold_fusion_blind.json'), source['predictions_sha256'])
    if source['status'] != 'SCORED' or source['panel_sha256'] != PANEL_SHA:
        raise ValueError('Wave-91 did not score the frozen acquisition panel.')
    return {row['mid']: row['arms']['head5'] for row in json.loads(roster.read_bytes())}


def add_at_five(stock, offer):
    if len(stock) < 5:
        return stock
    candidate = next((key for key in offer if key not in stock), None)
    return (stock[:4]+[candidate]+stock[4:])[:25] if candidate else stock


def compact_choices(stock, values, keys, records, compact_keys, parent):
    outside_compact = set(keys)-compact_keys
    full_compact = rerank(values['full'],keys,records,outside_compact,parent)
    expanded = rerank(values['full'],keys,records,set(),parent)
    mass_only = sorted(compact_keys & records.keys(),key=lambda key:(abs(records[key][3]-parent),-records[key][2],key))
    options = dict(head5=stock, compact_order=full_compact, expanded_order=expanded,
                   compact_slot5=add_at_five(stock,full_compact),
                   full_slot5=add_at_five(stock,expanded), mass_slot5=add_at_five(stock,mass_only))
    if 'wrong' in values:
        wrong = rerank(values['wrong'],keys,records,outside_compact,parent)
        options['wrong_slot5'] = add_at_five(stock,wrong)
    return options


def compact_report(cases, truth):
    names = ('head5','compact_order','expanded_order','compact_slot5','full_slot5','mass_slot5')
    def result(rows, arms):
        scores = {arm:np.asarray([reciprocal(row['compact'][arm],truth[row['mid']]) for row in rows]) for arm in arms}
        stats = {}
        for arm, values in scores.items():
            orders = [row['compact'][arm] for row in rows]
            labels = [truth[row['mid']] for row in rows]
            stats[arm] = dict(mrr25=float(values.mean()),**bootstrap(values-scores['head5']),
                              changed=sum(a!=row['compact']['head5'] for a,row in zip(orders,rows,strict=True)),
                              top1=sum(a[:1]==[key] for a,key in zip(orders,labels,strict=True)),
                              top5=sum(key in a[:5] for a,key in zip(orders,labels,strict=True)),
                              top25=sum(key in a for a,key in zip(orders,labels,strict=True)))
        return dict(n=len(rows),arms=stats,scores=scores)

    all_rows = result(cases,names)
    del all_rows['scores']
    matched = [row for row in cases if 'wrong_slot5' in row['compact']
               and all(row['compact'][arm]!=row['compact']['head5']
                       for arm in ('compact_slot5','full_slot5','mass_slot5','wrong_slot5'))]
    paired = result(matched,(*names,'wrong_slot5')) if matched else None
    if paired:
        scores = paired.pop('scores')
        paired['compact_vs_controls'] = {name:bootstrap(scores['compact_slot5']-scores[name])
                                         for name in ('full_slot5','mass_slot5','wrong_slot5')}
    return dict(all=all_rows,matched=paired)
'''


def splice(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f'Unexpected TIC entry point: {original}')
    return source.replace(original, replacement, 1)


def build(base, output):
    original = (base/'run.py').read_bytes()
    if sha256(original).hexdigest() != BASE_RUNTIME_SHA:
        raise ValueError('The frozen TIC program has changed.')
    runtime = original.decode()
    runtime = f'WIDE_REPORT_SHA={WIDE_REPORT_SHA!r}\nWIDE_MOUNT={WIDE_SOURCE.split("/")[1]!r}\n'+runtime
    runtime = splice(runtime, "panel_path=find_file(PANEL_MOUNT,'negative_scaffold_panel.json')", SETUP+
                     "\nstock_head5=wide_parent()\npanel_path=find_file(PANEL_MOUNT,'negative_scaffold_panel.json')")
    runtime = splice(runtime, 'cases,parity=[],None',
                     "if set(stock_head5)!=set(groups):\n    raise ValueError('Wave-91 roster differs from TIC roster.')\ncases,parity=[],None")
    runtime = splice(runtime, '    cases.append(dict(mid=mid,arms=arms,',
                     '    compact_views=compact_choices(stock_head5[mid],values,keys,records,existing,parent)\n'
                     '    cases.append(dict(mid=mid,arms=arms,compact=compact_views,')
    runtime = splice(runtime, '            stage_seconds=',
                     '            compact_reentry=compact_report(cases,truth), c34_parent_sha256=WIDE_REPORT_SHA,\n'
                     '            stage_seconds=')
    compile(runtime, 'negative-spectrum-tic', 'exec')
    metadata = json.loads((base/'kernel-metadata.json').read_text())
    metadata['kernel_sources'].append(WIDE_SOURCE)
    output.mkdir(parents=True, exist_ok=False)
    (output/'run.py').write_text(runtime)
    (output/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    build(args.base,args.out)
