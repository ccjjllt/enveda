"""Measure conditional recall of the native C34 and v90 PubChem shortlists."""

import argparse
import ast
import base64
import hashlib
import json
import lzma
import zlib
from pathlib import Path

from build_e217_paired_scan_cpu import HERE, RUNNER as PAIR_RUNNER, pick_functions
from build_negative_ion_odds_cpu import PANEL, RUNNER as ODDS_RUNNER
from build_negative_pubchem_window_audit import FROZEN_SHA, FROZEN_SOURCE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER

SLUG = 'enveda-075-wave22-negative-c34-complement-cpu'
GRADE_SLUG = 'enveda-075-wave22-negative-c34-complement-grade'
ARCHIVE_SOURCE = f'zhuating/{SLUG}/2'
COMPACT_SOURCE = 'zhuating/enveda-075-wave14-negative-ion-odds-cpu/1'
COMPACT_SHA = '7838e672f72961356d772d12275cb109a43f923bdf7f327180729a41f30ddb61'
OUTER_CELL_SHA = '5a955edb251c69d3fe49d86568bf3930bc60a64c9fa8c17aa0293553ff545aae'
INNER_SHA = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'


RUNNER = '''
from hashlib import file_digest, sha256
from tempfile import TemporaryDirectory
from rdkit.Chem.Descriptors import ExactMolWt

ASSET_SLUG = ASSET.split('/')[1]


def load_frozen(mount, pin):
    path = find_file(mount, 'negative_ion_odds_frozen.json')
    rows = json.loads(checked(path, pin).read_bytes())
    data = {row['mid']: row for row in rows}
    assert len(data) == len(rows) == 47
    return data


def rrf(c34, v90, width):
    scores = defaultdict(float)
    for slate in (c34[:width], v90[:width]):
        for rank, key in enumerate(slate, 1):
            scores[key] += 1 / (10 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))[:width]


def append_unique(first, second, width):
    return list(dict.fromkeys((*first, *second)))[:width]


def c34_digests(smiles):
    identities = []
    for value in smiles:
        try:
            identity, _ = official_digest_and_scaf(value)
        except (RuntimeError, ValueError):
            continue
        if identity:
            identities.append(identity)
    return list(dict.fromkeys(identities))


def freeze(query_path, frozen, compact):
    columns = ('molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode',
               'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities')
    queries = pd.read_parquet(query_path, columns=list(columns))
    queries['molecule_id'] = queries['molecule_id'].astype(str)
    queries = queries[queries.molecule_id.isin(frozen)].copy()
    assert set(queries.molecule_id) == set(frozen) == set(compact)
    assert queries.spectrum_id.is_unique and not queries.empty
    assert set(queries.ionization_mode) == {'negative'}
    with TemporaryDirectory(prefix='native-negative-c34-') as directory:
        scratch = Path(directory)
        test = scratch / 'queries.parquet'
        queries.to_parquet(test, index=False)
        published_query_pin = digest(test)
        if ARCHIVED:
            raw = zlib.decompress(base64.b64decode(ARCHIVED))
            assert sha256(raw).hexdigest() == ARCHIVE_SHA
            authored = json.loads(raw)
            provenance = dict(archived_ref=ARCHIVE_SOURCE, archived_sha256=ARCHIVE_SHA)
        else:
            provenance = {}
            _, authored = c34(INPUT, OUT, scratch, test, AUTHORED, provenance)
    assert authored.keys() <= frozen.keys()
    by_molecule = []
    for mid, wave18 in frozen.items():
        original = authored.get(mid) or {}
        c34_native = original.get('pc', [])
        assert len(c34_native) <= 100
        c34_top25 = c34_digests(c34_native[:25])
        c34_top100 = c34_digests(c34_native)
        wave14 = compact[mid]['arms']['stock']
        seen = set(wave18['compact_pool'])
        v90_new = [key for key in wave18.get('shortlist', ()) if key not in seen][:25]
        c34_new = [key for key in c34_top25 if key not in seen]
        combined_new = rrf(c34_new, v90_new, 25)
        c34_compact = append_unique(wave14[:4], c34_new, 25)
        v90_compact = append_unique(wave14[:4], v90_new, 25)
        mix_compact = append_unique(wave14[:4], combined_new, 25)
        reserved = append_unique(c34_new[:20], v90_new, 25)
        by_molecule.append(dict(
            mid=mid, neutral_target=original.get('target'), compact_pool=wave18['compact_pool'],
            wide_stock=wave18['arms']['stock'], c34_top100=c34_top100, wave18_pool=wave18['pool'],
            missing_v90_shortlist='shortlist' not in wave18,
            slates=dict(compact=wave14, c34=c34_top25, c34_outside=c34_new, v90_outside=v90_new,
                        outside_rrf=combined_new, outside_reserve5=reserved, c34_compact=c34_compact,
                        v90_compact=v90_compact, rrf_compact=mix_compact)))
    raw = json.dumps(by_molecule, allow_nan=False, separators=(',', ':')).encode()
    (OUT / 'negative_c34_complement_frozen.json').write_bytes(raw)
    frozen_pin = sha256(raw).hexdigest()
    print('[negative-c34] sealed before truth', frozen_pin, 'native rows', len(authored), flush=True)
    return by_molecule, frozen_pin, published_query_pin, provenance


def summarize(rows):
    if not rows:
        return dict(n=0)
    scores = {}
    for arm in (*rows[0]['slates'], 'wide_stock'):
        ranks = [row['ranks'][arm] for row in rows]
        scores[arm] = dict(mrr25=sum(1 / rank for rank in ranks if rank) / len(ranks),
                           top1=sum(rank == 1 for rank in ranks), top5=sum(0 < rank <= 5 for rank in ranks),
                           top25=sum(rank > 0 for rank in ranks))
    reaches = {'both': 0, 'c34_only': 0, 'v90_only': 0, 'neither': 0}
    for row in rows:
        c34_hit, v90_hit = row['ranks']['c34_outside'] > 0, row['ranks']['v90_outside'] > 0
        reach = {(True, True): 'both', (True, False): 'c34_only',
                 (False, True): 'v90_only', (False, False): 'neither'}[c34_hit, v90_hit]
        reaches[reach] += 1
    return dict(n=len(rows), arms=scores, outside_overlap=reaches,
                c34_top100=sum(row['c34_top100_hit'] for row in rows),
                c34_target_within_10ppm=sum(row['c34_target_within_10ppm'] for row in rows),
                wide_pool=sum(row['in_wide_pool'] for row in rows),
                missing_v90_shortlist=sum(row['missing_v90_shortlist'] for row in rows),
                native_rows=sum(row['neutral_target'] is not None for row in rows))


wave18 = load_frozen(FROZEN_MOUNT, FROZEN_SHA)
wave14 = load_frozen(COMPACT_MOUNT, COMPACT_SHA)
query_path = find_file(PANEL_MOUNT, 'pipeline_queries.parquet')
rows, pin, query_pin, provenance = freeze(query_path, wave18, wave14)
label_path = find_file(PANEL_MOUNT, 'labels.parquet')
labels = pd.read_parquet(label_path).set_index('molecule_id', verify_integrity=True)
for row in rows:
    label = labels.loc[row['mid']]
    key, _ = official_digest_and_scaf(label.truth_smiles)
    row['in_compact_pool'] = key in row['compact_pool']
    row['in_wide_pool'] = key in row['wave18_pool']
    row['c34_top100_hit'] = key in row['c34_top100']
    target = row['neutral_target']
    exact = ExactMolWt(Chem.MolFromSmiles(label.truth_smiles))
    row['c34_target_within_10ppm'] = bool(target and abs(exact - target) / target <= 10e-6)
    row['unseen_enveda_scaffold'] = label.scaffold_tier == 'generic_absent_in_enveda'
    slates = {**row['slates'], 'wide_stock': row['wide_stock']}
    row['ranks'] = {arm: slate.index(key) + 1 if key in slate else 0 for arm, slate in slates.items()}
cohorts = {'all': rows, 'outside_compact': [row for row in rows if not row['in_compact_pool']],
           'unseen_enveda_scaffold': [row for row in rows if row['unseen_enveda_scaffold']]}
report = dict(status='SCORED', competition_submission=False, inference_cpu=True,
              query_sha256=query_pin, frozen_c34_and_fusion_sha256=pin,
              wave18_sha256=FROZEN_SHA, wave14_ref=COMPACT_SOURCE, wave14_sha256=COMPACT_SHA, c34_assets=provenance,
              source_cell_sha256=C34_SHA, results={group: summarize(values) for group, values in cohorts.items()},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'negative_c34_complement_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print('[negative-c34] DONE', json.dumps(report['results']['outside_compact']), flush=True)
'''


def literals(source, names):
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in names:
                found[target.id] = ast.literal_eval(node.value)
    return {name: found[name] for name in names}


def authored_code(path, env_extractor, cell_pin):
    cells = json.loads(path.read_bytes())['cells']
    outer = ''.join(cells[7]['source'])
    decoder = next(node.args[0].value for node in ast.walk(ast.parse(outer))
                   if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr == 'b85decode' and isinstance(node.args[0], ast.Constant))
    decoded = lzma.decompress(base64.b85decode(decoder))
    assert hashlib.sha256(decoded).hexdigest() == OUTER_CELL_SHA
    packed = literals(decoded, ('FROZEN_B64', 'FROZEN_SHA256'))
    inner = base64.b64decode(packed['FROZEN_B64'], validate=True)
    assert hashlib.sha256(inner).hexdigest() == packed['FROZEN_SHA256'] == INNER_SHA
    cells = json.loads(inner)['cells']
    stage = ''.join(cells[34]['source'])
    assert hashlib.sha256(stage.encode()).hexdigest() == cell_pin
    functions = literals(stage, ('CORE', 'V17_PATCH', 'RUNNER'))
    core = functions['CORE']
    assert core.count('\nK = 25\n') == 1
    core = core.replace('\nK = 25\n', '\nK = 100\n', 1)
    return {'pc_runner.py': functions['RUNNER'], 'probe_core2.py': core + functions['V17_PATCH']}, env_extractor(
        ''.join(cells[26]['source']))


def native_c34_bundle(control):
    root = HERE.parent / 'source_rank_fusion'
    parity = (root / 'production_v80_c34_depth_cpu_parity.py').read_text()
    cache = (root / 'los_e18057_fpnet_cache.py').read_text()
    native = (root / 'native_head_c34_c41.py').read_text()
    settings = literals(parity, ('ASSET', 'POPULARITY', 'WHEEL', 'POOL_SHA', 'PRIOR_HELPER_SHA'))
    settings.update(literals(cache, ('FOLD', 'CELL_PIN', 'CHECKPOINTS', 'BIT_PIN')))
    settings.update(literals(native, ('C34_WORKERS',)))
    settings.update(literals((HERE.parent / 'virtual_np/score.py').read_text(), ('V3_HASHES',)))
    env_scope = {'ast': ast}
    exec(pick_functions(parity, ('original_environment',)), env_scope)
    code, env = authored_code(control, env_scope['original_environment'], settings['CELL_PIN'])
    for name, source in code.items():
        compile(source, name, 'exec')
    helpers = '\n\n'.join((pick_functions(PAIR_RUNNER, ('find_file',)),
                           pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',)),
                           pick_functions(cache, ('digest', 'mounted', 'checked')),
                           pick_functions(native, ('edge_signature', 'c34'))))
    settings.update(AUTHORED=code, POP_ENV=env, C34_SECONDS=7200, C34_SHA=settings['CELL_PIN'])
    settings['FOLD'] += '/5'
    return settings, helpers


def build(out, control, archive=None):
    settings, helpers = native_c34_bundle(control)
    archive_bytes = archive.read_bytes() if archive else b''
    archive_sha = hashlib.sha256(archive_bytes).hexdigest() if archive_bytes else None
    if archive_bytes and len(json.loads(archive_bytes)) != 47:
        raise ValueError('The archived C34 output must contain the exact 47-query roster')
    settings.update(HELPERS=helpers, ARCHIVED=base64.b64encode(zlib.compress(archive_bytes, 9)).decode() if archive_bytes else '',
                    ARCHIVE_SHA=archive_sha, ARCHIVE_SOURCE=ARCHIVE_SOURCE,
                    PANEL_MOUNT=PANEL.split('/')[1],
                    FROZEN_MOUNT=FROZEN_SOURCE.split('/')[1], FROZEN_SHA=FROZEN_SHA,
                    COMPACT_MOUNT=COMPACT_SOURCE.split('/')[1], COMPACT_SOURCE=COMPACT_SOURCE, COMPACT_SHA=COMPACT_SHA)
    preamble = ODDS_RUNNER.split('pool_identity =', 1)[0].replace('import torch\n', '')
    entry = '\n'.join(f'{name} = {value!r}' for name, value in settings.items()) + '\n' + preamble + RUNNER
    slug = GRADE_SLUG if archive_bytes else SLUG
    compile(entry, slug, 'exec')
    compile(helpers, 'negative_c34_helpers', 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    datasets = [settings['WHEEL']] if archive_bytes else [settings[k] for k in ('ASSET', 'POPULARITY', 'FOLD', 'WHEEL')]
    meta = dict(id=f'zhuating/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                dataset_sources=datasets,
                kernel_sources=[PANEL, COMPACT_SOURCE, FROZEN_SOURCE])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta['id'], out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    build(args.out, args.control, args.archive)
