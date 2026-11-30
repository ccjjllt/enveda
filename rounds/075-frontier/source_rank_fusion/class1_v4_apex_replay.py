"""Package a label-free CPU replay of the authored Class1 APEX transaction."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from textwrap import indent
import zlib

from production_v80_guarded_npx import patch_apex
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GPU_REF = 'jiyujia/enveda-075-0511-class1-native-top5/1'
QUERY_REF = 'jiyujia/enveda-075-class1-query-only/1'
NOTEBOOK = ROOT / 'artifacts/075-frontier/class1-0511-jiyujia/gpu/experiment.ipynb'
NOTEBOOK_SHA = 'ec40cad4608a3ba3189d0f4f3910a92a7a60334667b9747154cc2a1cf2f3e022'
QUERY_SHA = 'aef188a4c89e5c0ec4dea361f793557edd51950fdbbbf33823b727fc5429f09c'
LIBRARY_A = 'taeyangg4/casmi26-extlib-gnps-full/1'
LIBRARY_B = 'samartalwar/casmi-2026-spectral-library-massbankharmonized/1'
SLUG = 'enveda-075-class1-v4-apex-replay'
PRE_APEX = 'submission_pre_apex_extlib.csv'
PRE_VT = 'submission_before_vt.csv'
AUDIT = 'apex_extlib_audit.json'
COUNTS = 'class1_apex_reference_counts.json'
EVIDENCE = 'frozen_candidate_evidence.parquet'
GPU_SEAL = 'class1_koushik_seal.json'
OBSERVED = 'class1_v4_apex_observed.json'
REPLAY = 'class1_v4_apex_rankings.csv'
SEAL = 'class1_v4_apex_seal.json'
AUDIT_FIELDS = ('molecules', 'hits', 'promoted', 'tier2_hits', 'tier2_moved', 'mass_rejected')


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def replay_head_control(parent, read):
    # The intervening P5/FR stages preserve both heads. Any later reordering needs its original pre-stage snapshot.
    for layer, snapshot in LATER:
        if (parent / snapshot).is_file():
            return snapshot, rankings(read(snapshot))
        if not no_change(json.loads(read(layer + '_audit.json'))):
            raise ValueError(f'Cannot recover original APEX heads past {layer}')
    return PRE_VT, rankings(read(PRE_VT))


def replay(out, directory, gpu_pin, apex_code, library_pins):
    import pandas as pd
    import pyarrow.parquet as pq
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Apex replay requires the same RDKit version as the original GPU job')
    gpu_path = mounted(GPU_REF.split('/')[1], GPU_SEAL)
    gpu = json.loads(payload(gpu_path, gpu_pin))
    if (gpu['status'] != 'sealed' or gpu['queries'] != 48 or gpu['queries_sha256'] != QUERY_SHA
            or gpu['virtual']['failures'] != 0 or 'Tesla T4' not in gpu['device']):
        raise ValueError('The mounted GPU artifact is not the sealed 48-query Class1 run')
    query = mounted(QUERY_REF.split('/')[1], 'class1_anonymous_queries.parquet')
    (directory / 'test.parquet').write_bytes(payload(query, QUERY_SHA))
    ids = pq.read_table(query, columns=['molecule_id'])['molecule_id'].to_pylist()
    if len(ids) != 184 or len(set(ids)) != 48:
        raise ValueError('Unexpected Class1 query roster')

    hashes = {}

    def read(name):
        raw = payload(gpu_path.with_name(name), gpu['hashes'].get(name))
        hashes[name] = sha256(raw).hexdigest()
        return raw

    working = directory / 'replay'
    working.mkdir()
    seed = read(PRE_APEX)
    original = rankings(seed)
    snapshot, anchors = replay_head_control(gpu_path.parent, read)
    before_vt = rankings(read(PRE_VT))
    if set(original) != set(ids) or anchors.keys() != original.keys() or before_vt.keys() != original.keys():
        raise ValueError('Sealed Class1 inputs have different query rosters')
    (working / 'submission.csv').write_bytes(seed)
    evidence = read(EVIDENCE)
    (working / EVIDENCE).write_bytes(evidence)
    library = pd.read_parquet(working / EVIDENCE, columns=['molecule_id', 'library_max'])
    if set(library['molecule_id'].astype(str)) != original.keys():
        raise ValueError('Library confidence must cover the original query roster')

    # Expose the same two measured libraries to the original recursive input lookups.
    references = directory / 'references'
    a = references / LIBRARY_A.split('/')[1]
    b = references / LIBRARY_B.split('/')[1]
    a.mkdir(parents=True)
    b.mkdir()
    source_hashes = {}
    for name, pin in library_pins.items():
        target = b if name == 'spectra.parquet' else a
        source = mounted(target.name, name)
        source_hashes[name] = digest(source)
        if source_hashes[name] != pin:
            raise ValueError(f'Unexpected bytes for original APEX library file: {name}')
        (target / name).symlink_to(source)
    optional_mass = [p for p in inputs.rglob('ext_mass.parquet') if a.name in p.parts]
    if optional_mass:
        source, = optional_mass
        source_hashes[source.name] = digest(source)
        (a / source.name).symlink_to(source)

    sys.path.insert(0, str(directory))
    import four_reference_mask

    scope = {'COMP': directory, '_four_mask': four_reference_mask}
    exec(apex_code, scope)
    dispositions = scope['_apex_extlib_overlay'](work=str(working), inp=str(references))
    ranks_raw = (working / 'submission.csv').read_bytes()
    replayed = rankings(ranks_raw)
    if (replayed.keys() != original.keys() or any(order[:2] != anchors[mid][:2] for mid, order in replayed.items())
            or digest(working / PRE_APEX) != hashes[PRE_APEX]):
        raise ValueError('Replayed APEX top two or pre-transaction bytes differ from the original run')
    changes = {mid: order[0] != original[mid][0] for mid, order in replayed.items()}
    source_counts = json.loads(read(COUNTS))
    if source_counts != json.loads((working / COUNTS).read_bytes()):
        raise ValueError('Replayed Class1 external-reference filter retained a different set size')
    original_audit = gpu_path.with_name(AUDIT)
    replay_audit = working / AUDIT
    audit = None
    if source_counts['retained'] > 0:
        audit = json.loads(read(AUDIT))
        reproduced = json.loads(replay_audit.read_bytes())
        if (any(type(audit[field]) is not int or audit[field] != reproduced[field] for field in AUDIT_FIELDS)
                or audit['molecules'] != 48 or audit['promoted'] != sum(changes.values())):
            raise ValueError('Replayed APEX aggregate counters differ from the original run')
    elif source_counts['retained'] != 0 or original_audit.exists() or replay_audit.exists() or any(changes.values()):
        raise ValueError('The original Class1 zero-reference case did not preserve APEX heads')

    verified = isinstance(dispositions, dict)
    observed = dispositions if verified else {}
    if (not observed.keys() <= changes.keys() or any(type(value) is not bool or value != changes[mid]
            for mid, value in observed.items()) or (verified and sum(observed.values()) != sum(changes.values()))):
        raise ValueError('v4 source verification and observed APEX dispositions disagree with the replayed heads')
    observed_pin = dump(out / OBSERVED, dict(observed=observed, both_sources_verified=verified))
    (out / REPLAY).write_bytes(ranks_raw)
    report = dict(status='sealed', queries=48, spectra=184, gpu_ref=GPU_REF, gpu_seal_sha256=gpu_pin,
                  queries_sha256=QUERY_SHA, observed_sha256=observed_pin, rankings_sha256=sha256(ranks_raw).hexdigest(),
                  source_sha256=NOTEBOOK_SHA, apex_cell_sha256=sha256(apex_code.encode()).hexdigest(),
                  input_sha256=hashes, library_sha256=source_hashes, head_control=snapshot,
                  matched_original_heads=len(replayed), audit=audit, retained_references=source_counts['retained'],
                  both_sources_verified=verified, observed_queries=len(observed), observed_promotions=sum(observed.values()),
                  missing_dispositions=len(replayed) - len(observed), new_model_requests=0)
    dump(out / SEAL, report)
    print(report, flush=True)


def build(out, gpu_seal):
    if re.fullmatch(r'[a-f0-9]{64}', gpu_seal) is None:
        raise ValueError('Require the exact SHA-256 of the private Class1 GPU output seal')
    notebook = NOTEBOOK.read_bytes()
    if sha256(notebook).hexdigest() != NOTEBOOK_SHA:
        raise ValueError('The frozen Class1 GPU notebook differs from the exact /1 source')
    cells = json.loads(notebook)['cells']
    setup, apex = (''.join(cells[index]['source']) for index in (1, 15))
    entropy = run_path(str(HERE.parent / 'library_support/entropy_apex_build.py'))
    if sha256(apex.encode()).hexdigest() != entropy['CELL_SHA']:
        raise ValueError('The original Class1 APEX cell differs from the audited library replay')
    blobs, = (ast.literal_eval(node.value) for node in ast.parse(setup).body if isinstance(node, ast.Assign)
              and getattr(node.targets[0], 'id', None) == '_four_blobs')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    bundled = {}
    for name in ('mask.json', 'four_reference_mask.py'):
        encoded, pin = blobs[name]
        raw = zlib.decompress(base64.b85decode(encoded))
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f'Frozen mask bytes differ: {name}')
        if name == 'four_reference_mask.py':
            anchor = b"PANEL = Path('/tmp/four_arm_comp')"
            if raw.count(anchor) != 1:
                raise ValueError('The original Class1 mask path is ambiguous')
            raw = raw.replace(anchor, b'PANEL = Path(__file__).parent')
        bundled[name] = common['pack'](raw)
    apex = patch_apex(apex)
    tree = ast.parse(apex)
    names = {'verified_v4_apex', '_apex_extlib_overlay'}
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in definitions} != names:
        raise ValueError('Could not isolate the v4-instrumented authored Class1 APEX stage')
    apex_code = '\n\n'.join(ast.get_source_segment(apex, node) for node in definitions)
    compile(apex_code, 'class1-v4-apex', 'exec')
    route = HERE / 'vt_apex_route_transfer.py'
    later = next(
        ast.literal_eval(node.value) for node in ast.parse(route.read_bytes()).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'LATER')
    constants = ('GPU_REF', 'QUERY_REF', 'NOTEBOOK_SHA', 'QUERY_SHA', 'LIBRARY_A', 'LIBRARY_B', 'PRE_APEX', 'PRE_VT',
                 'AUDIT', 'COUNTS', 'EVIDENCE', 'GPU_SEAL', 'OBSERVED', 'REPLAY', 'SEAL', 'AUDIT_FIELDS')
    start = f'''with tempfile.TemporaryDirectory(prefix='class1-v4-apex-') as tmp:
    directory = Path(tmp)
    for name, (encoded, pin) in {bundled!r}.items():
        raw = zlib.decompress(base64.b64decode(encoded))
        if sha256(raw).hexdigest() != pin:
            raise ValueError('Packaged Class1 mask bytes differ')
        (directory / name).write_bytes(raw)
'''
    runtime = '\n\n'.join((
        'import base64,csv,json,subprocess,sys,tempfile,zlib\nfrom hashlib import file_digest,sha256\n'
        "from io import StringIO\nfrom pathlib import Path\ninputs=Path('/kaggle/input')",
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{key}={globals()[key]!r}' for key in constants), f'LATER={later!r}',
        functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'rankings', 'dump')),
        functions(route, ('no_change',)),
        *(getsource(fn) for fn in (digest, replay_head_control, replay)),
        start + indent(f"replay(Path('/kaggle/working'), directory, {gpu_seal!r}, {apex_code!r}, {entropy['PINS']!r})", '    '),
    ))
    compile(runtime, SLUG, 'exec')
    mounts = [GPU_REF, QUERY_REF]
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    dataset_sources=[common['WHEEL'], LIBRARY_A, LIBRARY_B],
                    kernel_sources=mounts, competition_sources=[])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    pin = sha256(runtime.encode()).hexdigest()
    return dict(runtime_sha256=pin, kernel_sources=mounts, mounts=mounts, gpu_seal_sha256=gpu_seal)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--gpu-seal', required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
