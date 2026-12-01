"""Score a head-locked front-five replay of sealed Exp355 real and shifted orders."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import exp355_terminal_e180121_fresh as e121
import exp355_terminal_fresh as e96
import exp355_terminal_riken_fresh as riken
from pluskal_v80_acquisition_archive import write_package


PANELS = {'e180121': e121, 'e18096': e96, 'riken80': riken}
REFERENCES = Path(__file__).resolve().parents[3] / 'data/references'
OUTPUT = 'exp355_front_five_grade.json'
POLICY = (
    'Freeze rank one. Reuse exact paired candidate orders, preserving their formula slots. For changed '
    'orbits require a real arm inversion over stock that the opposite arm does not reproduce. Allow adjacent '
    'swaps within each orbit only when the earlier slot is one of positions 2–5. Score the symmetric shift '
    'control, real head-locked replay, and archived original arms. Use no parameter fit or new forwards.'
)
PAIRS = (('stock', 'stock'), ('real', 'stock'), ('shift', 'stock'), ('head_locked', 'stock'),
         ('front_real', 'stock'), ('front_shift', 'stock'), ('front_real', 'front_shift'),
         ('front_real', 'head_locked'), ('front_real', 'real'))


def front_five(case):
    orders = case['orders']
    stock, real, shift = (orders[name] for name in ('stock', 'real', 'shift'))
    if stock != list(range(len(stock))) or any(sorted(order) != stock for order in (real, shift)):
        raise ValueError('Every proposed arm must be an exact permutation of the stock list')
    if not case.get('exact', True) and (real != stock or shift != stock):
        raise ValueError('Unmatched source cases must preserve stock')
    inverse = [{value: i for i, value in enumerate(order)} for order in (real, shift)]
    components, seen = [], set()
    for index in stock:
        if index in seen:
            continue
        pending, component = [index], set()
        while pending:
            i = pending.pop()
            if i in component:
                continue
            component.add(i)
            pending.extend((real[i], shift[i]))
        seen.update(component)
        components.append(sorted(component))

    head_locked = real.copy()
    if components:
        head_orbit = components[0]
        values = [real[i] for i in head_orbit if real[i] != 0]
        for slot, candidate in zip(head_orbit[1:], values, strict=True):
            head_locked[slot] = candidate
        head_locked[0] = 0

    def local(positive, opposite):
        order = stock.copy()
        for orbit in components:
            unlocked = [i for i in orbit if i > 0]
            # Each swap strictly increases inversions of the stock order.
            for _ in unlocked:
                changed = False
                for a, b in zip(unlocked, unlocked[1:]):
                    if a >= 5:
                        break
                    earlier, later = order[a], order[b]
                    if earlier < later and positive[later] < positive[earlier] and opposite[earlier] < opposite[later]:
                        order[a], order[b] = later, earlier
                        changed = True
                if not changed:
                    break
        return order

    result = dict(orders, head_locked=head_locked, front_real=local(*inverse), front_shift=local(*reversed(inverse)))
    for key in ('head_locked', 'front_real', 'front_shift'):
        order = result[key]
        if sorted(order) != stock or (order and order[0] != 0):
            raise ValueError('The replay must preserve stock membership and the original head')
    return {**case, 'orders': result}


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'The detached grading template changed at {before!r}')
    return source.replace(before, after)


def build(panel, out, version=1):
    upstream = PANELS[panel]
    evidence = json.loads((REFERENCES / f'075-{panel}-exp355-terminal-fresh-2026-12-01.json').read_bytes())
    blind, old_grade = evidence['blind'], evidence['grade']
    if (evidence['status'] != 'VERIFIED_SCORE' or not blind['readback_source_matches']
            or not old_grade['readback_source_matches'] or old_grade['result']['blind_sha256'] != blind['result_sha256']):
        raise ValueError('The two prior stages must bind the exact anonymous paired artifact independently')
    if (blind['kaggle_status'], old_grade['kaggle_status']) != ('COMPLETE', 'COMPLETE'):
        raise ValueError('Both upstream versions must be complete')
    if old_grade['result'].get('individual_rows_exported') or old_grade['result'].get('competition_submission'):
        raise ValueError('Expected the prior aggregate-only independent result')
    with TemporaryDirectory(prefix='exp355-front-five-template-') as work:
        tmp = Path(work) / 'prior'
        extra = {'grade_owner': 'zhuating'} if panel == 'e18096' else {}
        upstream.build('grade', tmp, blind['result_sha256'], **extra)
        metadata = json.loads((tmp / 'kernel-metadata.json').read_bytes())
        source = (tmp / metadata['code_file']).read_text()
    if blind['ref'] not in metadata['kernel_sources']:
        raise ValueError('The grading template no longer reads the exact paired input')
    tree = ast.parse(source)
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'grade')
    begin, end = func.lineno - 1, func.end_lineno
    lines = source.splitlines(keepends=True)
    grade = ''.join(lines[begin:end])
    array = 'result' if panel == 'e18096' else 'frozen'
    assign = next(node for node in func.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == array for t in node.targets))
    before_grade = ''.join(lines[begin:assign.end_lineno])
    grade = replace_once(grade, before_grade,
                         before_grade + f'    {array} = {{mid: front_five(case) for mid, case in {array}.items()}}\n')
    if panel != 'e18096':
        grade = replace_once(grade, "set(arms) != {'stock', 'real', 'shift'}", 'set(arms) != set(FRONT_ARMS)')
    grade = replace_once(grade, "pairs = (('stock', 'stock'), ('real', 'stock'), ('shift', 'stock'), ('real', 'shift'))",
                         'pairs = FRONT_PAIRS')
    marker = '    print(json.dumps(dict(result_sha256='
    entity = 'payload' if panel == 'e18096' else 'report'
    checks = (
        f'    for name, (mrr, cutoffs) in UPSTREAM.items():\n'
        f"        measured = {entity}['metrics']['all'][name]\n"
        f"        if abs(measured['mrr25'] - mrr) > 1e-12 or tuple(measured['cutoffs'][k]['count'] for k in (1, 5, 25)) != cutoffs:\n"
        f"            raise ValueError('Prior independent top-k and MRR did not reproduce')\n"
        f"    {entity}.update(replay_policy=FRONT_POLICY, panel_id=PANEL_ID, upstream_score_sha256=UPSTREAM_PIN)\n"
    )
    grade = replace_once(grade, marker, checks + marker)
    lines[begin:end] = [getsource(front_five) + '\n\n' + grade]
    source = ''.join(lines)
    # Change the final filename, preserving the upstream seal and paired orders paths.
    name = 'SCORE_RESULT' if panel == 'e180121' else 'RESULT'
    source = replace_once(source, f'{name}={upstream.RESULT!r}', f'{name}={OUTPUT!r}')
    prior = old_grade['result']['metrics']['all']
    scores = {arm: (prior[arm]['mrr25'], tuple(prior[arm]['cutoffs'][k]['count'] for k in ('1', '5', '25')))
              for arm in ('stock_vs_stock', 'real_vs_stock', 'shift_vs_stock')}
    const = dict(UPSTREAM=scores, UPSTREAM_PIN=old_grade['result_sha256'], PANEL_ID=panel,
                 FRONT_PAIRS=PAIRS, FRONT_POLICY=POLICY,
                 FRONT_ARMS=('stock', 'real', 'shift', 'head_locked', 'front_real', 'front_shift'))
    lines = source.splitlines(keepends=True)
    body = ast.parse(source).body[-1]
    if not isinstance(body, ast.Expr):
        raise ValueError('The original exact score entry changed')
    lines.insert(body.lineno - 1, ''.join(f'{key}={value!r}\n' for key, value in const.items()))
    runtime = ''.join(lines)
    slug = f'enveda-075-{panel}-exp355-front-five'
    owner = metadata['id'].split('/')[0]
    metadata.update(id=f'{owner}/{slug}', title=slug)
    compile(runtime, slug, 'exec')
    return write_package(out, metadata, runtime.encode(),
                         dict(stage='grade', panel=panel, device='CPU', outputs=[OUTPUT],
                              input_seal=blind['result_sha256'], upstream_score_sha256=old_grade['result_sha256']),
                         version=version)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('panel', choices=PANELS)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
