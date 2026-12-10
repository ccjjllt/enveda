"""Measure whether archived ICEBERG and GLACIER margins improve same-formula ranking."""

import argparse
import json
from pathlib import Path

from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import pick_functions
from build_listwise_energy_cpu import LISTWISE_PIN, RUNNER as ENERGY
from build_native_forward_listwise_cpu import RUNNER as SLATE, SLUG as LISTWISE_SLUG
from build_native_forward_residual_cpu import RUNNER as RESIDUAL
from build_native_forward_utility_cpu import FORWARD_PIN, FORWARD_SLUG, RUNNER as UTILITY, VOTES_PIN, VOTES_SLUG
from build_top5_complement_cpu import RUNNER as COMPLEMENT
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave65-listwise-forward-margins'

RUNNER = r'''
from collections import Counter


def margins_features(rows, mode):
    x, mask = slate_features(rows, mode)
    values = np.zeros((*mask.shape, len(VOTE_NAMES)))
    for i, row in enumerate(rows):
        if row['rivals']:
            values[i, :len(row['rivals'])] = row['forward_margins']
    return np.concatenate((x, values), axis=-1), mask


def archive_margins(panels, votes):
    inputs, counts = {}, {}
    for panel, mount in PANEL_MOUNTS.items():
        root = find_file(mount, 'koushik_stock.csv').parent
        stock = read_csv_rankings(root / 'koushik_stock.csv')
        previous = read_csv_rankings(root / 'submission_before_vt.csv')
        virtual = predictions(root / 'vt_lists.json')
        paths = dict(ice=root / 'ice_work/ice_out.json', glacier=root / 'gl_work/gl_out.json')
        raw = {name: predictions(path) for name, path in paths.items()}
        inputs[panel] = {name: hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                         for name, path in paths.items()}
        coverage = Counter()
        for row in panels[panel]:
            frozen = votes[(panel, row['mid'])]
            if frozen['slate'] != row['stock']:
                raise ValueError('The sealed votes and author spectrum scores use different candidate lists')
            row.update(votes=frozen['votes'], guarded=frozen['guarded'], forward_margins=[])
            if not row['rivals']:
                continue
            mid = row['mid']
            keys = [row['stock'][slot] for slot in row['rivals']]
            candidates = resolve(keys, (stock[mid], previous[mid], (virtual.get(mid) or {}).get('smiles', ())))
            per_model = []
            for model in VOTE_NAMES:
                available = raw[model].get(mid, {})
                if physical_vote(keys, candidates, available) != row['votes'][model]:
                    raise ValueError(f'Archived vote did not reproduce: {panel}/{mid}/{model}')
                scores = physical_score_map(keys, candidates, available)
                head = scores.get(keys[0])
                per_model.append([scores[key] - head if head is not None and key in scores else 0. for key in keys])
                coverage[model] += head is not None and any(key in scores for key in keys[1:])
            row['forward_margins'] = list(zip(*per_model, strict=True))
        counts[panel] = dict(coverage)
    return inputs, counts


def compare(rows, training, paired):
    mode = 'paired_real' if paired else 'real'
    base = fit_slate(training, mode)
    margins = fit_slate(training, mode, encode=margins_features)
    base_ranking = rank_swaps(rows, mode, base, slate_features)
    expanded_ranking = rank_swaps(rows, mode, margins, margins_features)
    budget = math.ceil(len(rows) * FRACTION)
    result = dict(base=select(base_ranking, budget), margins=select(expanded_ranking, budget),
                  base_positive=select(base_ranking, budget, True), margins_positive=select(expanded_ranking, budget, True))
    used = len(result['margins_positive'])
    result['base_at_margins_budget'] = select(base_ranking, used)
    if paired:
        wrong = rank_swaps(rows, 'wrong', margins, margins_features)
        result.update(margins_wrong=select(wrong, budget), margins_wrong_at_positive_budget=select(wrong, used))
    return result


rows = load_pinned(FORWARD_MOUNT, 'native_forward_top5_blind.json', FORWARD_PIN)
vote_rows = load_pinned(VOTES_MOUNT, 'top5_model_complement_blind.json', VOTES_PIN)
baseline = load_pinned(LISTWISE_MOUNT, 'native_forward_listwise_moves.json', LISTWISE_PIN)
votes = {(row['panel'], row['mid']): row for row in vote_rows}
if len(rows) != 391 or len(votes) != 391:
    raise ValueError('Expected the same 391 sealed evaluation cases')
panels = {name: [row for row in rows if row['panel'] == name] for name in FOLDS}
input_hashes, coverage = archive_margins(panels, votes)
bind(rows)
panels['enveda'] = panels['e180121'] + panels['e18096']
if len({row['mid'] for row in panels['enveda']}) != 217:
    raise ValueError('Expected distinct Enveda development queries')
plans = {}
for name, paired in (('standalone', False), ('paired', True)):
    plans[name] = {}
    for panel, training_panels in FOLDS.items():
        held = panels[panel]
        blocked_id, blocked_scaffold = ({row[key] for row in held} for key in ('target', 'scaffold'))
        training = [row for origin in training_panels for row in panels[origin] if eligible(row, paired)
                    and row['target'] not in blocked_id and row['scaffold'] not in blocked_scaffold]
        queries = [row for row in held if eligible(row, paired)]
        moves = compare(queries, training, paired)
        if moves['base_positive'] != baseline[name][panel]['slate_positive']:
            raise ValueError(f'Base model did not reproduce the fixed {name} decisions for {panel}')
        plans[name][panel] = moves
    plan = plans[name]
    plan['enveda'] = {arm: plan['e180121'][arm] | plan['e18096'][arm] for arm in plan['e180121']}

sealed = json.dumps(plans, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
(OUT / 'listwise_forward_margins_moves.json').write_bytes(sealed)
contrasts = dict(margins_vs_base=('margins','base'), margins_vs_base_positive=('margins_positive','base_positive'),
                 margins_vs_equal_base=('margins_positive','base_at_margins_budget'))
paired_contrasts = contrasts | dict(margins_real_vs_wrong=('margins','margins_wrong'),
                                    margins_positive_real_vs_wrong=('margins_positive','margins_wrong_at_positive_budget'))
results = {name: {panel: grade(panels[panel], moves, paired_contrasts if name == 'paired' else contrasts)
                  for panel, moves in plan.items()} for name, plan in plans.items()}
report = dict(status='SCORED', competition_submission=False, physical_hashes=input_hashes, coverage=coverage,
              baseline_moves_sha256=LISTWISE_PIN, prediction_sha256=hashlib.sha256(sealed).hexdigest(),
              results=results, elapsed_s=round(time.monotonic()-START, 3))
(OUT / 'listwise_forward_margins_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print('[listwise-forward-margins]', json.dumps({name: result['enveda'] for name, result in results.items()}), flush=True)
'''


def build(out):
    helpers, mounts, sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, FORWARD_MOUNT=FORWARD_SLUG, VOTES_MOUNT=VOTES_SLUG,
                    FORWARD_PIN=FORWARD_PIN, VOTES_PIN=VOTES_PIN, VOTE_NAMES=('ice', 'glacier'),
                    LISTWISE_MOUNT=LISTWISE_SLUG, LISTWISE_PIN=LISTWISE_PIN)
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    utility = UTILITY[UTILITY.index('FRACTION ='):UTILITY.index('\ndef load_pinned')]
    slate = SLATE[:SLATE.index('\ndef slate_features')]
    shared = '\n'.join((pick_functions(RESIDUAL, ('bind', 'position')), utility, slate,
                        pick_functions(UTILITY, ('load_pinned', 'eligible', 'grade')),
                        pick_functions(SLATE, ('slate_features', 'fit_slate', 'slate_probabilities', 'slate_gain', 'select')),
                        pick_functions(EXCLUSIVE, ('candidate_identity', 'resolve', 'read_csv_rankings')),
                        pick_functions(COMPLEMENT, ('predictions', 'physical_score_map', 'physical_vote')),
                        pick_functions(ENERGY, ('rank_swaps',))))
    header = '\n'.join(f'{name} = {value!r}' for name, value in settings.items())
    code = '\n'.join((header, preamble, shared, RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[f'qingyu1232/{FORWARD_SLUG}/1', f'qingyu1232/{VOTES_SLUG}/1',
                                    f'qingyu1232/{LISTWISE_SLUG}/2', *sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(code), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
