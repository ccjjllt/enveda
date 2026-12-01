"""Rebuild Ishan's singleton and minimum-PID multi-parent index in the native VT overlay."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from pluskal_v80_acquisition_archive import write_package
from production_npx import replace_once
import production_v80_parent_rebuilt as singleton
import v80_parent_teacher_fill as teacher
from v80_parent_index_windows_grade import checked


SLUG = 'enveda-075-v80-parent-multirebuilt'
OUTPUT = 'vt_parent_multirebuilt.json'
AUDIT = '075-v80-parent-multiple-audit-2026-11-30.json'
AUDIT_SHA256 = 'ab10350b6f85b157fb80f6af5b01c431b2118838d93ac7652beb6107c7b30dc7'
BENCH_SLUG = 'enveda-075-v80-parent-multirebuilt-bench'
BENCH_OUTPUT = 'vt_parent_multirebuilt_bench.json'


def minimum_literal_parent(text, mask, names, reactions, deltas, masses, pids, parse_parent):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    candidate = Chem.MolFromSmiles(text)
    if candidate is None or mask < 1 or mask >> len(names):
        raise ValueError('Invalid released product or transform bits')
    target = rdMolDescriptors.CalcExactMolWt(candidate)
    by_parent = {}
    while mask:
        bit = mask & -mask
        name = names[bit.bit_length() - 1]
        for delta in deltas[name]:
            center = target - delta
            start, stop = np.searchsorted(masses, (center - .0002, center + .0002))
            for pos in range(int(start), int(stop)):
                by_parent.setdefault(pos, set()).add(name)
        mask ^= bit
    for position in sorted(by_parent, key=pids.__getitem__):
        parent = parse_parent(position)
        if parent is None:
            continue
        for name in sorted(by_parent[position]):
            for product, *_ in reactions[name]((parent,), 0):
                try:
                    Chem.SanitizeMol(product)
                    # Exact canonical literal equality also implies the audit's non-isomeric equality.
                    if Chem.MolToSmiles(product) == text:
                        return int(pids[position])
                except (RuntimeError, ValueError):
                    continue
    return None


def recover_minimums(root, windows_path, destination):
    from time import monotonic

    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    contract = load_public_contract()
    scope = VT.split('/')[1]
    names = locate(root, 'vt_tf_names.json', scope)
    paths = {name: locate(root, f'vt_{name}.npy', scope) for name in ('mass', 'off', 'smiles', 'npar', 'tfmask')}
    if (rdBase.rdkitVersion != '2026.03.3' or contract['file_hash'](names) != TRANSFORM_ORDER_SHA256
            or contract['file_hash'](paths['mass']) != VT_MASS_SHA256):
        raise ValueError('Unexpected VT0 or metric wheel versions')
    mass, offsets, smiles, counts, masks = (np.load(path, mmap_mode='r', allow_pickle=False) for path in paths.values())
    if (mass.shape != counts.shape or mass.shape != masks.shape or mass.shape != (ROWS,)
            or offsets.shape != (ROWS + 1,) or int(offsets[0]) != 0 or int(offsets[-1]) != len(smiles)):
        raise ValueError('Malformed aligned VT0 arrays')
    names = json.loads(names.read_bytes())
    windows = archived_windows(mass, json.loads(windows_path.read_bytes()))
    ranges = merge_ranges((item['first_row'], item['stop_row']) for panel in windows.values() for item in panel)
    multi = [first + int(i) for first, stop in ranges for i in np.flatnonzero(counts[first:stop] > 1)]
    pool_file = locate(root, 'pool_meta.parquet', 'casmi26-v2-pool')
    if contract['file_hash'](pool_file) != contract['POOL_SHA256']:
        raise ValueError('Unexpected public parent pool')
    pool = pq.read_table(pool_file, columns=['pid', 'mass', 'smiles', 'train_sid'])
    masses, pids = (pool[key].to_numpy() for key in ('mass', 'pid'))
    if (len(pool) != contract['POOL_ROWS'] or not np.isfinite(masses).all() or np.any(masses <= 0)
            or np.any(np.diff(masses) < 0) or pids.dtype.kind not in 'iu' or np.any(pids < 0)
            or np.any(pids > np.iinfo(np.int32).max) or np.unique(pids).size != len(pool)):
        raise ValueError('Malformed public parent pool axes')
    parent_smiles = pool['smiles'].to_pylist()
    linked = {int(pid) for pid, sid in zip(pids, pool['train_sid'].to_pylist(), strict=True)
              if sid is not None and sid >= 0}
    _, derive = contract['public_source'](locate(root, 'derive.py', 'casmi26-v4b-models'))
    reactions = {name: derive._rxn(name).RunReactants for name in names}
    deltas = {}
    for name in names:
        elements = derive._TRANSFORMS[name][1]
        corrected = contract['DELTA_CORRECTIONS'].get(name, elements)
        deltas[name] = sorted({derive._delta_mass(elements), derive._delta_mass(corrected)})

    @lru_cache(maxsize=2048)
    def parse_parent(position):
        return Chem.MolFromSmiles(parent_smiles[position])

    pairs = []
    for row in multi:
        first, stop = map(int, offsets[row:row + 2])
        text = bytes(smiles[first:stop]).decode('ascii')
        parent = minimum_literal_parent(text, int(masks[row]), names, reactions, deltas, masses, pids, parse_parent)
        if parent is not None:
            pairs.append((row, parent))
    result = dict(multiple_parent_rows=len(multi), multiple_recovered=len(pairs),
                  multiple_training_linked=sum(pid in linked for _, pid in pairs),
                  multiple_unresolved=len(multi) - len(pairs), seconds=round(monotonic() - started, 3))
    destination.write_text(json.dumps({'pairs': pairs, 'result': result}, separators=(',', ':'), allow_nan=False))


def extend_parent_ids(windows, path, budget):
    import subprocess
    import numpy as np

    # A failed or time-limited multi pass cannot erase the already-verified singleton channel.
    result_path = path.with_name(RESULT)
    report = json.loads(result_path.read_bytes())
    multi_path = windows.with_name('multi.json')
    try:
        if budget <= 0:
            raise subprocess.TimeoutExpired('multi-parent reverse replay', budget)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--multiple', str(windows), str(multi_path)],
                       check=True, timeout=budget)
        result = json.loads(multi_path.read_bytes())
        pairs = np.asarray(result['pairs'], dtype=np.int64).reshape(-1, 2)
        counts = result['result']
        if (counts['multiple_parent_rows'] != report['multiple_parent_rows'] or len(pairs) != counts['multiple_recovered']
                or np.any(pairs[:, 0] < 0) or np.any(pairs[:, 0] >= ROWS) or np.any(np.diff(pairs[:, 0]) <= 0)
                or np.any(pairs[:, 1] < 0) or np.any(pairs[:, 1] > np.iinfo(np.int32).max)):
            raise ValueError('Multi-parent replay does not align with existing singleton windows')
        ids = np.load(path, mmap_mode='r+', allow_pickle=False)
        if np.any(ids[pairs[:, 0]] != -1):
            raise ValueError('Multi-parent replay would overwrite a singleton decision')
        ids[pairs[:, 0]] = pairs[:, 1]
        ids.flush()
        report.update(multiple_status='reconstructed', multiple=counts)
    except subprocess.TimeoutExpired:
        report.update(multiple_status='budget_exhausted', multiple=None)
    except subprocess.CalledProcessError:
        report.update(multiple_status='worker_failed', multiple=None)
    report.update(multiple_time_budget_seconds=budget, deterministic_multiple_rule='minimum literal PID across the full pool')
    path.with_name(MULTI_OUTPUT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('independent VT parents with multi', json.dumps(report, allow_nan=False), flush=True)


def verify_visible(output, expected, expected_singleton):
    from hashlib import sha256
    from pathlib import Path

    root = Path('/kaggle/working')
    path = root / output
    report = json.loads(path.read_bytes())
    verified = {name: sha256((root / name).read_bytes()).hexdigest() for name in expected}
    rows = pd.read_csv(root / 'submission.csv', dtype=str, keep_default_na=False)
    before = pd.read_csv(root / 'submission_before_vt.csv', dtype=str, keep_default_na=False)
    records = json.loads((root / 'vt_lists.json').read_bytes())
    if (len(rows) != 400 or list(rows.columns) != ['molecule_id', 'smiles'] or rows['molecule_id'].duplicated().any()
            or not rows['molecule_id'].equals(before['molecule_id'])
            or not rows['smiles'].apply(lambda slate: 1 <= len(slate.split(';')) <= 25 and all(slate.split(';'))).all()
            or len(records) != 12 or report['published_parent_index_used'] is not False
            or any(report[key] != value for key, value in expected_singleton.items())):
        raise ValueError('Visible pipeline shape or verified singleton coverage changed')
    report['visible'] = dict(rows=len(rows), vt_queries=len(records), positive_parent_queries=sum(
        any(score > 0 for score in value.get('ps', ())) for value in records.values()),
        observed_sha256=verified, exact_author_csv={name: verified[name] == digest for name, digest in expected.items()},
        changed_slates=int((rows['smiles'] != before['smiles']).sum()),
        changed_heads=int((rows['smiles'].str.split(';').str[0] != before['smiles'].str.split(';').str[0]).sum()))
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def patch_overlay(source, expected, expected_singleton):
    source, _ = singleton.patch_vt(source)
    (node,) = [statement.value for statement in ast.parse(source).body if isinstance(statement, ast.Assign)
               and any(getattr(name, 'id', '') == '_VT_FILES' for name in statement.targets)]
    old = ast.get_source_segment(source, node)
    modules = ast.literal_eval(old)
    bridge = base64.b64decode(modules['vt_parent_rebuilt.py'], validate=True).decode()
    bridge = replace_once(bridge, '    from tempfile import TemporaryDirectory\n',
                          '    from tempfile import TemporaryDirectory\n    from time import monotonic\n\n'
                          '    started = monotonic()\n')
    anchor = '                       check=True, timeout=time_budget)\n'
    bridge = replace_once(bridge, anchor, anchor + '        extend_parent_ids(windows, path, time_budget - (monotonic() - started))\n')
    before, marker, _ = bridge.partition("\nif __name__ == '__main__':\n")
    if not marker:
        raise ValueError('Existing singleton script entry changed')
    bridge = '\n\n'.join((before, f'MULTI_OUTPUT={OUTPUT!r}', *map(getsource, (minimum_literal_parent,
                              recover_minimums, extend_parent_ids)),
                           "if __name__ == '__main__':\n"
                           "    if sys.argv[1] == '--multiple':\n"
                           "        recover_minimums(Path('/kaggle/input'), Path(sys.argv[2]), Path(sys.argv[3]))\n"
                           "    else:\n"
                           "        run_parent_rebuild(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))\n"))
    compile(bridge, 'vt_parent_rebuilt.py', 'exec')
    modules['vt_parent_rebuilt.py'] = base64.b64encode(bridge.encode()).decode()
    source = replace_once(source, old, repr(modules))
    source += ('\n\n' + getsource(verify_visible) + '\n\nif not _vt_rerun:\n'
               f'    verify_visible({OUTPUT!r}, {expected!r}, {expected_singleton!r})\n')
    compile(source, 'published_vt_multi_overlay', 'exec')
    return source, sha256(bridge.encode()).hexdigest()


def build(base, owner, out):
    raw, meta_raw = ((base / filename).read_bytes() for filename in ('experiment.ipynb', 'kernel-metadata.json'))
    original = json.loads((singleton.REFS / singleton.BASE_RECEIPT).read_bytes())
    single = json.loads((singleton.REFS / '075-v80-parent-rebuilt-smoke-v2-2026-11-30.json').read_bytes())
    audit = json.loads((singleton.REFS / AUDIT).read_bytes())
    audit_counts = audit['result']['groups']['all']['counts']
    if ((sha256(raw).hexdigest(), sha256(meta_raw).hexdigest()) != (singleton.PUBLIC_SHA256, original['metadata_sha256'])
            or single['status'] != 'VERIFIED_SMOKE' or single['result']['published_parent_index_used'] is not False
            or audit['aggregate_sha256'] != AUDIT_SHA256 or audit['status'] != 'VERIFIED_AUDIT'
            or audit_counts['comparable_parent_choices'] != audit['result']['groups']['all']['tie_matches']['min_pid']):
        raise ValueError('Expected the exact public, singleton and independent multi-parent audit sources')
    book, meta = json.loads(raw), json.loads(meta_raw)
    if (len(book['cells']) != 31 or meta['dataset_sources'].count(singleton.PARENT_IDS) != 1
            or not meta['enable_gpu'] or not meta['is_private'] or meta['enable_internet']):
        raise ValueError('Original published source package changed')
    expected = {name: original['result']['artifacts_sha256'][name] for name in ('submission_before_vt.csv', 'submission.csv')}
    expected_singleton = {key: single['result'][key] for key in ('active_windows', 'union_rows', 'singleton_rows',
                                                               'multiple_parent_rows', 'matched_rows')}
    cell = book['cells'][30]
    code, bridge_sha = patch_overlay(''.join(cell['source']), expected, expected_singleton)
    cell['source'] = code.splitlines(keepends=True)
    content = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if len(content) >= 1_000_000:
        raise ValueError('Rebuilt notebook exceeds the Kaggle source limit')
    meta.update(id=f'{owner}/{SLUG}', title=SLUG,
                dataset_sources=[ref for ref in meta['dataset_sources'] if ref != singleton.PARENT_IDS])
    return write_package(out, meta, content, dict(author_source_sha256=singleton.PUBLIC_SHA256,
                         independent_multi_audit_sha256=AUDIT_SHA256, changed_author_cells=[30],
                         parent_reconstruction_sha256=bridge_sha, published_parent_index_used=False,
                         outputs=[OUTPUT, 'vt_lists.json', 'submission.csv']))


def benchmark(root, out, cfg):
    from tempfile import TemporaryDirectory
    from time import monotonic

    import numpy as np

    windows_path = locate(root, cfg['windows_file'], cfg['windows_ref'].split('/')[1])
    windows = json.loads(checked(windows_path, cfg['windows_sha256']))
    if windows['no_labels'] is not True or windows['active_windows'] != 83 or windows['multiple_parent_rows'] != 3180:
        raise ValueError('Unexpected archived active VT windows')
    tasks = [(row['alias_sha256'], row['target_mass'], None, None, None, True)
             for panel in windows['windows'].values() for row in panel]
    scope = VT.split('/')[1]
    vt_dir = locate(root, 'vt_mass.npy', scope).parent
    with TemporaryDirectory(prefix='vt-multi-benchmark-') as directory:
        directory = Path(directory)
        started = monotonic()
        ids_path = rebuild_parent_ids(tasks, vt_dir, directory / 'vt_lists.json', {}, 900.)
        runtime = round(monotonic() - started, 3)
        report = json.loads((directory / MULTI_OUTPUT).read_bytes())
        if (report['published_parent_index_used'] is not False or report['multiple_status'] != 'reconstructed'
                or report['active_windows'] != len(tasks) or report['union_rows'] != windows['union_rows']):
            raise ValueError('The independently timed pass did not reconstruct both stages on the exact windows')
        parent_ids = np.load(ids_path, mmap_mode='r', allow_pickle=False)
        counts = np.load(vt_dir / 'vt_npar.npy', mmap_mode='r', allow_pickle=False)
        multi, single = [], {}
        for first, stop in windows['union_ranges']:
            for offset in np.flatnonzero(parent_ids[first:stop] >= 0):
                row = first + int(offset)
                pid = int(parent_ids[row])
                if counts[row] == 1:
                    single[row] = pid
                else:
                    multi.append([row, pid])
        # Open the reference coordinates after the timed index is sealed.
        original_teacher = locate(root, cfg['teacher_seal'], cfg['teacher_ref'].split('/')[1])
        release = json.loads(checked(original_teacher, cfg['teacher_sha256']))
        coordinates = json.loads(checked(original_teacher.with_name(cfg['teacher_coordinates']), release['coordinates_sha256']))
        original_single = json.loads(checked(windows_path.with_name(cfg['single_index']), windows['index_sha256']))
        single_matched = single == {int(row): pid for row, pid in original_single.items()}
        minimum_matched = multi == coordinates['minimum']
        if not single_matched or not minimum_matched or len(multi) != 3173 or report['multiple']['multiple_unresolved'] != 7:
            raise ValueError('The faster production route did not reproduce the archived independent assignments')
    result = dict(status='verified', no_labels=True, competition_submission=False, rows_exported=False,
                  production_bridge_sha256=cfg['production_bridge_sha256'], windows_ref=cfg['windows_ref'],
                  benchmark_seconds=runtime, singleton_assignments=len(single), minimum_assignments=len(multi),
                  exact_singleton_index=single_matched, exact_minimum_index=minimum_matched, report=report)
    (out / BENCH_OUTPUT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build_benchmark(smoke, out):
    import v80_parent_index_windows as archived

    book = json.loads((smoke / 'experiment.ipynb').read_bytes())
    cell = ''.join(book['cells'][30]['source'])
    (node,) = [statement.value for statement in ast.parse(cell).body if isinstance(statement, ast.Assign)
               and any(getattr(name, 'id', '') == '_VT_FILES' for name in statement.targets)]
    bundle = ast.literal_eval(node)
    bridge = base64.b64decode(bundle['vt_parent_rebuilt.py'], validate=True).decode()
    bridge_hash = sha256(bridge.encode()).hexdigest()
    blind = json.loads((singleton.REFS / '075-v80-parent-index-windows-blind-2026-11-30.json').read_bytes())
    reference = json.loads((singleton.REFS / teacher.INDEX_RECEIPT).read_bytes())
    if (blind['status'] != 'VERIFIED_BLIND' or reference['status'] != 'VERIFIED_BLIND'
            or reference['result']['multiple_audit_sha256'] != AUDIT_SHA256
            or reference['result']['source_windows_sha256'] != blind['aggregate_sha256']):
        raise ValueError('Require the frozen independent multi- and singleton comparisons')
    cfg = dict(windows_file=archived.SEAL, windows_ref=blind['ref'], windows_sha256=blind['aggregate_sha256'],
               teacher_ref=reference['ref'], teacher_seal=teacher.INDEX_SEAL, teacher_coordinates=teacher.COORDINATES,
               teacher_sha256=reference['aggregate_sha256'], single_index=archived.INDEX, production_bridge_sha256=bridge_hash)
    common = run_path(str(Path(archived.HERE).parent / 'virtual_np/build.py'))
    prefix, marker, dispatch = bridge.partition("\nif __name__ == '__main__':\n")
    if not marker:
        raise ValueError('Unexpected standalone production bridge entry')
    dispatch = replace_once(dispatch, "    if sys.argv[1] == '--multiple':\n",
                            f"    if len(sys.argv) == 1:\n        benchmark(Path('/kaggle/input'), Path('/kaggle/working'), {cfg!r})\n"
                            "    elif sys.argv[1] == '--multiple':\n")
    source = '\n\n'.join(('import sys, subprocess\nfrom pathlib import Path\ninputs=Path("/kaggle/input")',
                            common['METRIC_BOOTSTRAP'], prefix, f'BENCH_OUTPUT={BENCH_OUTPUT!r}',
                            getsource(checked), getsource(benchmark), marker + dispatch))
    compile(source, BENCH_SLUG, 'exec')
    meta = dict(id=f'jiyujia/{BENCH_SLUG}', title=BENCH_SLUG, code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[], kernel_sources=[blind['ref'], reference['ref']],
                dataset_sources=[archived.ASSETS, archived.VT, common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, source.encode(), dict(production_bridge_sha256=bridge_hash,
                         only_index_comparison=True, outputs=[BENCH_OUTPUT]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sources = cli.add_mutually_exclusive_group(required=True)
    sources.add_argument('--base', type=Path)
    sources.add_argument('--bench', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--owner', choices=('ccjjllt', 'qingyu1232', 'zhuating', 'jiyujia'), default='qingyu1232')
    args = cli.parse_args()
    result = build_benchmark(args.bench, args.out) if args.bench else build(args.base, args.owner, args.out)
    print(json.dumps(result, allow_nan=False))
