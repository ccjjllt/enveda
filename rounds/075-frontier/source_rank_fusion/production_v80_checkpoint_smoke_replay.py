"""Replay only the VT checkpoint selector on the verified .512 smoke outputs."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

from pluskal_v80_acquisition_archive import write_package
from production_public_0512 import IMAGE, PUBLIC_SHA256, REFS


SLUG = 'enveda-075-v80-checkpoint-smoke-replay'
REF = 'qingyu1232/enveda-075-v80-parent-multirebuilt/1'
REPORT = 'v80_checkpoint_smoke_replay.json'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
STOCK = 'submission.csv'
BEFORE = 'submission_before_vt.csv'
PRE_APEX = 'submission_pre_apex_extlib.csv'
CHECKPOINTS = ('submission_pre_uniq.csv', 'submission_pre_npx.csv', 'submission_pre_e180x.csv')


def visible_probe(root, out, expected_sha):
    import pandas as pd

    reports = list(root.rglob('vt_parent_multirebuilt.json'))
    if len(reports) != 1 or REF.split('/')[1] not in reports[0].parts:
        raise ValueError('Expected only the exact qingyu parent rebuild archive')
    source = reports[0].parent
    original = json.loads(reports[0].read_bytes())
    if original['visible']['observed_sha256'] != expected_sha or original['published_parent_index_used'] is not False:
        raise ValueError('The original smoke seal changed')
    if any(sha256((source / name).read_bytes()).hexdigest() != pin for name, pin in expected_sha.items()):
        raise ValueError('A frozen smoke-stage CSV changed')

    def load(name):
        return pd.read_csv(source / name, dtype=str, keep_default_na=False)

    before, stock, pre_apex = map(load, (BEFORE, STOCK, PRE_APEX))
    if len(before) != 400 or before.molecule_id.duplicated().any():
        raise ValueError('Expected the original visible roster')

    def slate_map(frame):
        if list(frame.columns) != ['molecule_id', 'smiles'] or not frame.molecule_id.equals(before.molecule_id):
            raise ValueError('A checkpoint uses a different roster or CSV schema')
        if not all(frame.smiles):
            raise ValueError('Observed an empty candidate slate')
        return dict(zip(frame.molecule_id, frame.smiles, strict=True))

    candidates, apex, final = map(slate_map, (before, pre_apex, stock))
    available = [name for name in CHECKPOINTS if (source / name).is_file()]
    checkpoint = {name: slate_map(load(name)) for name in available}
    pre_uniq, selected = CHECKPOINTS[0], available[0] if available else None
    historical = checkpoint.get(pre_uniq, candidates)
    proposed = checkpoint.get(selected, candidates)
    test = [path for path in root.rglob('test.parquet') if COMP.casefold() in {name.casefold() for name in path.parts}]
    if len(test) != 1:
        raise ValueError('Expected the public visible competition spectrum table')
    scan = pd.read_parquet(test[0], columns=['molecule_id', 'ionization_mode'])
    if set(scan.molecule_id) != set(candidates):
        raise ValueError('Public visible spectra do not share the original roster')
    positive = scan.assign(p=scan.ionization_mode.astype(str).str.lower().str.startswith('pos')).groupby('molecule_id').p.all().to_dict()
    evidence = pd.read_parquet(source / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    library = evidence.groupby('molecule_id').library_max.max().to_dict()
    records = json.loads((source / 'vt_lists.json').read_bytes())
    if len(records) != 12 or not records.keys() <= candidates.keys():
        raise ValueError('Expected 12 archived VT score lists')

    def routed(mid, heads):
        return (library.get(mid, 0.) >= .825 or not positive.get(mid, False)
                or apex[mid].split(';')[0] != heads[mid].split(';')[0])

    def order(mid, use):
        literal = candidates[mid]
        if not use or mid not in records:
            return literal
        result = merge([s for s in literal.split(';') if s][:25], records[mid], RULE)
        if not 1 <= len(result) <= 25 or any(not s or ';' in s for s in result):
            raise ValueError('Unexpected shadow candidate list')
        return ';'.join(result)

    scopes = {'visible': {}, 'with_vt_scores': {}}
    for name, roster in (('visible', candidates), ('with_vt_scores', records)):
        flags = [(routed(mid, historical), routed(mid, proposed)) for mid in roster]
        proposed_orders = {}
        for mid, (previous, alternate) in zip(roster, flags, strict=True):
            if order(mid, previous) != final[mid]:
                raise ValueError('The no-change branch did not reproduce the exact visible .512 result')
            proposed_orders[mid] = order(mid, alternate)
        scopes[name] = dict(cases=len(roster), original_routed=sum(a for a, _ in flags),
                            new_routed=sum(b for _, b in flags), route_off=sum(a and not b for a, b in flags),
                            route_on=sum(b and not a for a, b in flags),
                            changed_lists=sum(proposed_orders[mid] != final[mid] for mid in roster),
                            changed_heads=sum(proposed_orders[mid].split(';')[0] != final[mid].split(';')[0] for mid in roster))

    result = dict(status='verified', source=REF, old_checkpoint=pre_uniq if pre_uniq in available else BEFORE,
                  fallback_checkpoint=selected or BEFORE, available_checkpoints=available, exact_visible_stock=400,
                  no_labels=True, model_requests=0, competition_submission=False, scopes=scopes)
    (out / REPORT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(author, out):
    raw = author.read_bytes()
    receipt = json.loads((REFS / '075-v80-parent-multirebuilt-smoke-2026-11-30.json').read_bytes())
    if (sha256(raw).hexdigest() != PUBLIC_SHA256 or (receipt['ref'], receipt['status'], receipt['kaggle_status'])
            != (REF, 'VERIFIED_SMOKE', 'COMPLETE')):
        raise ValueError('Use the exact published notebook and independently rebuilt smoke')
    code = ''.join(json.loads(raw)['cells'][30]['source'])
    values = {key.id: node.value for node in ast.parse(code).body if isinstance(node, ast.Assign)
              for key in node.targets if isinstance(key, ast.Name) and key.id in ('VT_RULE', '_VT_FILES')}
    rule = ast.literal_eval(values['VT_RULE'])
    if (rule['kmax'], rule['strat'], rule['cmp1']) != (1, 'notrestpos', True):
        raise ValueError('Unexpected exact VT selector')
    core = base64.b64decode(ast.literal_eval(values['_VT_FILES'])['vt_core.py'], validate=True).decode()
    merge, = (ast.get_source_segment(core, node) for node in ast.parse(core).body
              if isinstance(node, ast.FunctionDef) and node.name == 'merge')
    expected = receipt['result']['visible']['observed_sha256']
    constants = {name: globals()[name] for name in ('REF', 'REPORT', 'COMP', 'STOCK', 'BEFORE', 'PRE_APEX', 'CHECKPOINTS')}
    constants['RULE'] = rule
    runtime = '\n\n'.join(('import json\nfrom pathlib import Path\nfrom hashlib import sha256',
                           '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                           merge, getsource(visible_probe),
                           f'visible_probe(Path("/kaggle/input"), Path("/kaggle/working"), {expected!r})')) + '\n'
    compile(runtime, SLUG, 'exec')
    settings = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_internet=False, enable_gpu=False, kernel_sources=[REF],
                    dataset_sources=[], competition_sources=[COMP], docker_image=IMAGE)
    return write_package(out, settings, runtime.encode(), dict(device='CPU', no_labels=True, model_requests=0,
                         author_merge_sha256=sha256(merge.encode()).hexdigest(), outputs=[REPORT]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--author', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
