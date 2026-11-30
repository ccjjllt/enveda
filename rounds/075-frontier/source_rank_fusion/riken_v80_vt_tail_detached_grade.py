"""Package detached scoring of the two frozen strong-library VT tail rescues."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import riken_v80_terminal_loss_map as truth_source
import riken_v80_vt_loss_attribution as attribution


SLUG = 'enveda-075-riken-v80-vt-tail-detached-grade'
RESULT = 'riken_v80_vt_tail_detached_grade.json'
ARMS = ('stock', 'strong_fill_tail', 'strong_fill_tail_c45_top5')
POLICY = (
    'Retrospective scoring of two pre-frozen VT rank-25 rescues on the exact RIKEN80 v80 archive. '
    'An observed false APEX promotion and a strong original library are required. '
    'Both rescues retain the first 24 original terminal positions. '
    'All cases were previously studied. A source-held archive from a separate panel is required for confirmation.'
)


def grade(out, cfg, attribution_code, truth_code):
    def capture_plan(plan, stock, strong, strong_no_apex):
        replay.update(plan=plan, stock=stock, strong=strong, strong_no_apex=strong_no_apex)

    with TemporaryDirectory(prefix='riken-vt-tail-score-') as directory:
        scratch = Path(directory)
        blind_out, truth_out = scratch / 'blind', scratch / 'truth'
        blind_out.mkdir()
        truth_out.mkdir()
        replay = {}
        blind = dict(replay_out=blind_out, capture_plan=capture_plan)
        exec(compile(attribution_code, 'attribution_replay.py', 'exec'), blind)
        attribution_path = blind['mounted'](cfg['attribution_file'], cfg['attribution_ref'].split('/')[1])
        sealed = blind['checked'](attribution_path, cfg['attribution_sha256']).read_bytes()
        if (blind_out / cfg['attribution_file']).read_bytes() != sealed:
            raise ValueError('Full label-free attribution bytes did not reproduce')
        manifest = json.loads(sealed)
        plan, stock, strong, strong_no_apex = (
            replay[key] for key in ('plan', 'stock', 'strong', 'strong_no_apex'))
        plan_pin = sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if (manifest['status'] != 'verified' or manifest['no_labels'] is not True
                or manifest['stock_csv_byte_parity'] is not True
                or manifest['input']['ref'] != cfg['archive_ref']
                or manifest['input']['query'] != cfg['query_sha256']
                or manifest['frozen_action_plan_sha256'] != plan_pin
                or plan_pin != cfg['frozen_action_plan_sha256']
                or len(plan) != cfg['cases'] or plan.keys() != stock.keys()
                or len(strong) != cfg['strong_cases'] or len(strong_no_apex) != cfg['strong_no_apex_cases']
                or not strong_no_apex <= strong <= plan.keys()):
            raise ValueError('Frozen attribution plan or its scope did not reproduce')

        actions = {arm: {mid for mid, slates in plan.items() if slates[arm] != stock[mid]}
                   for arm in ARMS[1:]}
        for arm, changed in actions.items():
            if (manifest['contrasts'][arm]['literal_changes'] != len(changed) or changed - strong_no_apex
                    or any(len(plan[mid][arm]) != 25 or plan[mid][arm][:24] != stock[mid][:24]
                           for mid in changed)):
                raise ValueError('A frozen arm changed a protected case, prefix or budget')

        rows, fallbacks = {}, set()

        def capture_truth(mid, scaffold, final_rank, reconstructed, rank_at, identify):
            if mid in rows or mid not in plan:
                raise ValueError('Recovered truth roster differs from the blind action plan')
            stock_rank = rank_at(list(map(identify, stock[mid])))
            if stock_rank != final_rank:
                raise ValueError('The previous independent terminal rank did not reproduce')
            ranks = {arm: rank_at(list(map(identify, plan[mid][arm]))) for arm in ARMS[1:]}
            rows[mid] = dict(molecule_id=mid, scaffold=scaffold, stock=stock_rank, **ranks)
            if reconstructed:
                fallbacks.add(mid)

        truth = dict(replay_out=truth_out, capture_truth=capture_truth)
        exec(compile(truth_code, 'truth_replay.py', 'exec'), truth)
        prior = (truth_out / cfg['truth_file']).read_bytes()
        if (sha256(prior).hexdigest() != cfg['truth_sha256'] or rows.keys() != plan.keys()
                or len(fallbacks) != cfg['truth_reconstructed']):
            raise ValueError('Independent truth or its verified loss-map bytes changed')

    def table(members):
        selected = [rows[mid] for mid in sorted(members)]
        output = {}
        for arm in ARMS:
            metrics = truth['summary'](selected, arm, 'stock')
            metrics['cutoffs'] = {k: dict(count=v['count'], gained=len(v['gained']), lost=len(v['lost']))
                                  for k, v in metrics['cutoffs'].items()}
            metrics['actions'] = len(actions[arm] & members) if arm in actions else 0
            output[arm] = metrics
        return output

    result = dict(status='scored', scope=POLICY, cases=len(rows), strong_cases=len(strong),
                  strong_no_apex_cases=len(strong_no_apex),
                  attribution_ref=cfg['attribution_ref'], attribution_sha256=cfg['attribution_sha256'],
                  archive_ref=cfg['archive_ref'], query_sha256=cfg['query_sha256'],
                  stock_csv_byte_parity=True, stock_rank_parity_cases=len(rows),
                  frozen_action_plan_sha256=plan_pin, loss_map_sha256=cfg['truth_sha256'],
                  truth_reconstructed=len(fallbacks), groups={'all': table(rows.keys()),
                                                               'strong': table(strong),
                                                               'strong_no_apex': table(strong_no_apex)},
                  new_model_requests=0, competition_submission=False, individual_rows_exported=False)
    data = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(data)
    print(json.dumps(dict(result_sha256=sha256(data).hexdigest(), **result), allow_nan=False), flush=True)


def inject(source, replacements):
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f'Original replay observation point changed: {old!r}')
        source = source.replace(old, new)
    return source


def verified_replays(author, blind, loss):
    with TemporaryDirectory(prefix='riken-vt-tail-code-') as folder:
        blind_path, truth_path = (Path(folder) / name for name in ('attribution', 'truth'))
        blind_package = attribution.build(blind_path, author)
        truth_package = truth_source.build(truth_path)
        sources = [(path / 'run.py').read_bytes() for path in (blind_path, truth_path)]
        truth_meta = json.loads((truth_path / 'kernel-metadata.json').read_bytes())
    for source, package, receipt in zip(sources, (blind_package, truth_package), (blind, loss), strict=True):
        if (package['ref'] != receipt['ref']
                or sha256(source).hexdigest() != receipt['runtime_sha256']
                or package['metadata_sha256'] != receipt['metadata_sha256']):
            raise ValueError('Static replay does not match the verified Kaggle version')

    out_marker = 'out=Path("/kaggle/working")'
    blind_code = inject(sources[0].decode(), (
        (out_marker, 'out=replay_out'),
        ('    exact_output, plan = {}, {}',
         '    exact_output, plan, strong_cases, strong_no_apex = {}, {}, set(), set()'),
        ('        plan[mid] = controls',
         '        plan[mid] = controls\n        if stratum == "strong":\n'
         '            strong_cases.add(mid)\n            if observed_apex is False:\n'
         '                strong_no_apex.add(mid)'),
        ('    (out / RESULT).write_bytes(data)',
         '    (out / RESULT).write_bytes(data)\n    capture_plan(plan, final, strong_cases, strong_no_apex)'),
        ("    print(json.dumps(dict(status='verified', result_sha256=sha256(data).hexdigest(), strata=result['strata'],\n"
         "                          contrasts=result['contrasts']), allow_nan=False), flush=True)\n", ''),
    ))
    marker = "        if (ranks['stage12'], ranks['final']) != (early_rank, final_rank):\n"
    assertion = "            raise ValueError('Detached endpoint ranks did not reproduce exactly')\n"
    truth_code = inject(sources[1].decode(), (
        (out_marker, 'out=replay_out'),
        (marker + assertion, marker + assertion +
         '        capture_truth(mid, scaffold, final_rank, mid in fallback, rank_at, identify)\n'),
        ("    print(json.dumps(dict(status='scored', result_sha256=pin, stage12_to_final=result['stage12_to_final'],\n"
         "                          terminal_arms=result['terminal_arms']), allow_nan=False), flush=True)\n", ''),
    ))
    compile(blind_code, 'attribution_replay.py', 'exec')
    compile(truth_code, 'truth_replay.py', 'exec')
    return blind_code, truth_code, truth_meta


def build(out, author):
    refs = attribution.archived.REFS
    blind = json.loads((refs / '075-riken-v80-vt-loss-attribution-2026-11-30.json').read_bytes())
    loss = json.loads((refs / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    manifest = blind.get('result', {})
    recovered = loss['result']
    if (blind['status'] != 'VERIFIED' or blind.get('kaggle_status') != 'COMPLETE'
            or blind['ref'] != 'jiyujia/' + attribution.SLUG + '/1'
            or manifest.get('status') != 'verified' or manifest.get('policy') != attribution.POLICY
            or manifest.get('no_labels') is not True or manifest.get('stock_csv_byte_parity') is not True
            or manifest.get('competition_submission') is not False or manifest.get('new_model_requests') != 0
            or manifest.get('individuals_exported') is not False
            or loss['status'] != 'VERIFIED_RETROSPECTIVE' or loss['kernel_status'] != 'COMPLETE'
            or recovered['truth_reconstructed'] != 1 or recovered['truth_from_endpoint_ranks'] != 79
            or manifest['input']['ref'] != recovered['archive_ref']
            or manifest['input']['query'] != recovered['query_sha256']
            or manifest['cases'] != recovered['cases'] or manifest['cases'] != 80):
        raise ValueError('Expected the exact verified attribution and independent RIKEN80 loss-map receipts')
    pin, plan_pin, truth_pin = (blind['aggregate_sha256'], manifest['frozen_action_plan_sha256'], loss['result_sha256'])
    if any(not re.fullmatch(r'[a-f0-9]{64}', value) for value in (pin, plan_pin, truth_pin)):
        raise ValueError('Invalid pinned remote attribution or truth digest')
    blind_code, truth_code, meta = verified_replays(author, blind, loss)
    strong_no_apex = recovered['apex_observed'] - recovered['apex_promoted'] - recovered['weak_no_apex']
    if manifest['strata']['strong']['cases'] != 39 or strong_no_apex != 15:
        raise ValueError('The frozen strong-library and known APEX strata differ')
    cfg = dict(attribution_ref=blind['ref'], attribution_file=attribution.RESULT, attribution_sha256=pin,
               archive_ref=recovered['archive_ref'], query_sha256=recovered['query_sha256'],
               frozen_action_plan_sha256=plan_pin, truth_file=truth_source.RESULT, truth_sha256=truth_pin,
               cases=80, strong_cases=39, strong_no_apex_cases=strong_no_apex, truth_reconstructed=1)
    entry = '\n\n'.join((
        'from hashlib import sha256\nimport json\nfrom pathlib import Path\nfrom tempfile import TemporaryDirectory',
        '\n'.join(f'{k}={globals()[k]!r}' for k in ('RESULT', 'ARMS', 'POLICY')),
        getsource(grade),
        f'grade(Path("/kaggle/working"), {cfg!r}, {blind_code!r}, {truth_code!r})',
    )) + '\n'
    compile(entry, 'run.py', 'exec')
    meta.update(id='jiyujia/' + SLUG, title=SLUG)
    meta['kernel_sources'].append(blind['ref'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', mounts=meta['kernel_sources'], outputs=[RESULT],
                attribution_sha256=pin, plan_sha256=plan_pin, truth_sha256=truth_pin,
                runtime_sha256=sha256(entry.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--author', type=Path, default=attribution.AUTHOR)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
