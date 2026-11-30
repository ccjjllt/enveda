"""Replay public VT0 transformations and audit independently recovered parent IDs on Kaggle."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-v80-parent-index-audit'
OUTPUT = 'v80_parent_index_audit.json'
ASSETS = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
VT = 'ishankarnick/casmi26-vt0/1'
PID = 'ishankarnick/casmi26-vtpid/1'
ROWS = 47_702_392
SAMPLE = {True: 192, False: 64}
SEED = 20261130


def locate(root, filename, scope):
    matches = [path for path in root.rglob(filename) if scope in path.parts]
    if len(matches) != 1:
        raise ValueError(f'Expected one {filename} in {scope}')
    return matches[0]


def select_rows(parent_counts):
    rng = np.random.default_rng(SEED)
    rows = {singleton: set() for singleton in SAMPLE}
    for _ in range(512):
        for raw in rng.integers(0, ROWS, size=512):
            index = int(raw)
            count = int(parent_counts[index])
            if count < 1:
                raise ValueError('The public VT row has no parent')
            singleton = count == 1
            if len(rows[singleton]) < SAMPLE[singleton]:
                rows[singleton].add(index)
        if all(len(rows[singleton]) == count for singleton, count in SAMPLE.items()):
            return sorted(rows[True] | rows[False])
    raise ValueError('Could not fill the fixed sample')


def product_parents(text, mask, names, reactions, deltas, pool_masses, parent_texts, parent_ids):
    candidate = Chem.MolFromSmiles(text)
    if candidate is None or mask < 1 or mask >> len(names):
        raise ValueError('Invalid released product or transform bits')
    target_mass = rdMolDescriptors.CalcExactMolWt(candidate)
    canonical = Chem.MolToSmiles(candidate, isomericSmiles=False)
    possible = defaultdict(set)
    for bit, name in enumerate(names):
        if mask & (1 << bit):
            for delta in deltas[name]:
                center = target_mass - delta
                start, end = np.searchsorted(pool_masses, (center - .0002, center + .0002))
                for index in range(int(start), int(end)):
                    possible[index].add(name)
    literal, normalized = set(), set()
    for index, rules in possible.items():
        parent = Chem.MolFromSmiles(parent_texts[index])
        if parent is None:
            continue
        for name in sorted(rules):
            for product, *_ in reactions[name]((parent,), 0):
                try:
                    Chem.SanitizeMol(product)
                    if Chem.MolToSmiles(product, isomericSmiles=False) != canonical:
                        continue
                    pid = int(parent_ids[index])
                    normalized.add(pid)
                    if Chem.MolToSmiles(product) == text:
                        literal.add(pid)
                except (RuntimeError, ValueError):
                    continue
    return sorted(literal), sorted(normalized), sum(map(len, possible.values()))


def audit(root, out):
    RDLogger.DisableLog('rdApp.*')
    scope = VT.split('/')[1]
    files = {key: locate(root, f'vt_{key}.npy', scope) for key in ('off', 'smiles', 'tfmask', 'npar')}
    names_path = locate(root, 'vt_tf_names.json', scope)
    names = json.loads(names_path.read_bytes())
    if not isinstance(names, list) or len(names) != 45 or len(set(names)) != 45:
        raise ValueError('Expected the published list of 45 distinct transform names')
    arrays = {key: np.load(path, mmap_mode='r', allow_pickle=False) for key, path in files.items()}
    offsets = arrays['off']
    if (offsets.shape != (ROWS + 1,) or any(arrays[key].shape != (ROWS,) for key in ('tfmask', 'npar'))
            or int(offsets[0]) != 0 or int(offsets[-1]) != len(arrays['smiles'])):
        raise ValueError('Released candidate rows are misaligned')
    _, derive = public_source(locate(root, 'derive.py', 'casmi26-v4b-models'))
    pool_path = locate(root, 'pool_meta.parquet', 'casmi26-v2-pool')
    if file_hash(pool_path) != POOL_SHA256:
        raise ValueError('Expected the verified public pool')
    pool = pq.read_table(pool_path, columns=['pid', 'mass', 'smiles', 'train_sid'])
    masses = pool['mass'].to_numpy()
    pids = pool['pid'].to_numpy()
    if len(pool) != POOL_ROWS or np.any(np.diff(masses) < 0) or len(set(pids)) != POOL_ROWS:
        raise ValueError('Pool rows must have unique IDs and be sorted by mass')
    parent_texts = pool['smiles'].to_pylist()
    train_pids = {pid for pid, sid in zip(pids, pool['train_sid'].to_pylist(), strict=True)
                  if sid is not None and sid >= 0}
    deltas = {}
    for name in names:
        elements = derive._TRANSFORMS[name][1]
        corrected = DELTA_CORRECTIONS.get(name, elements)
        deltas[name] = sorted({derive._delta_mass(elements), derive._delta_mass(corrected)})
    reactions = {name: derive._rxn(name).RunReactants for name in names}
    reconstructed = []
    for index in select_rows(arrays['npar']):
        left, right = (int(value) for value in offsets[index:index + 2])
        text = bytes(arrays['smiles'][left:right]).decode('ascii')
        parents = product_parents(text, int(arrays['tfmask'][index]), names, reactions, deltas,
                                  masses, parent_texts, pids)
        reconstructed.append((index, int(arrays['npar'][index]), *parents))
    frozen = sha256(json.dumps(reconstructed, separators=(',', ':')).encode()).hexdigest()

    public_pid_path = locate(root, 'vt_pid.npy', PID.split('/')[1])
    public_ids = np.load(public_pid_path, mmap_mode='r', allow_pickle=False)
    if public_ids.shape != (ROWS,) or public_ids.dtype != np.dtype('<i4'):
        raise ValueError('Released parent array does not align with VT0')
    sections = {}
    for singleton, count in SAMPLE.items():
        selected = [record for record in reconstructed if (record[1] == 1) == singleton]
        counts = {'rows': count, 'published_with_training_link': 0, 'parent_transform_trials': 0}
        modes = {mode: Counter() for mode in ('literal', 'nonisomeric')}
        for index, expected_count, literal, normalized, trials in selected:
            parent = int(public_ids[index])
            counts['published_with_training_link'] += parent in train_pids
            counts['parent_transform_trials'] += trials
            for mode, candidates in zip(modes.values(), (literal, normalized), strict=True):
                mode['with_parent'] += bool(candidates)
                mode['released_parent_found'] += parent in candidates
                mode['parent_count_matches'] += len(candidates) == expected_count
                mode['unambiguous_released_parent'] += candidates == [parent]
                mode['with_training_link'] += any(pid in train_pids for pid in candidates)
        sections['singleton' if singleton else 'multiple'] = {**counts, **modes}
    result = dict(status='audited', algorithm='reverse exact product mass and replay released transform bits',
                  pool=ASSETS, candidate_release=VT, parent_release=PID, seed=SEED, rows=sum(SAMPLE.values()),
                  rdkit=rdBase.rdkitVersion, reconstructed_sha256=frozen,
                  released_parent_sha256=file_hash(public_pid_path), transform_order_sha256=file_hash(names_path),
                  released_parent_opened_after_reconstruction=True, individual_rows_exported=False,
                  competition_submission=False, sections=sections)
    (out / OUTPUT).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


def build(out):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    origin = (HERE.parent / 'virtual_np/generate.py').read_text()
    helpers = []
    for node in ast.parse(origin).body:
        if isinstance(node, ast.FunctionDef) and node.name in {'public_source', 'file_hash'}:
            helpers.append(ast.get_source_segment(origin, node))
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') in
                {'SOURCE_HASHES', 'POOL_SHA256', 'POOL_ROWS', 'DELTA_CORRECTIONS'} for t in node.targets):
            helpers.append(ast.get_source_segment(origin, node))
    names = ('OUTPUT', 'ASSETS', 'VT', 'PID', 'ROWS', 'SAMPLE', 'SEED')
    header = ('import json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from hashlib import sha256\nfrom pathlib import Path\ninputs=Path("/kaggle/input")')
    libraries = 'import numpy as np\nimport pyarrow.parquet as pq\nfrom rdkit import Chem,RDLogger,rdBase\nfrom rdkit.Chem import rdMolDescriptors'
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], libraries,
        '\n'.join(f'{key}={globals()[key]!r}' for key in names), *helpers,
        *map(getsource, (locate, select_rows, product_parents, audit)), 'audit(inputs,Path("/kaggle/working"))')) + '\n'
    compile(runtime, SLUG, 'exec')
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=[], dataset_sources=[ASSETS, VT, PID, common['WHEEL']+'/1'],
                    docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(dict(ref=f'{metadata["id"]}/1', output=OUTPUT)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
