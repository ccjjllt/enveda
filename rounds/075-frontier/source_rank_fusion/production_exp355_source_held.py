"""Replay the attributable Exp355 pipeline on the sealed E180121 holdout."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
from tempfile import TemporaryDirectory

import e180121_v80_bridge_exact_mirror as bridge
import e180121_v80_c41_public_grade as public
import e180121_v80_c41_physical_head as measured
import e180121_v80_public_truth_proof as proof
import production_exp355_producer_alias as producer
from pc_guard_riken_stage import mask_apex, mount_source
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
OWNER = measured.OWNER
SLUG = 'enveda-075-e180121-exp355-full'
BRIDGE_REF = f'{OWNER}/{bridge.original.BRIDGE}/1'
SEAL = 'e180121_exp355_full_seal.json'
RESULT = 'e180121_exp355_full_grade.json'
BEFORE = 'exp355_before_terminal.csv'
AFTER = 'exp355_after_terminal.csv'
POLICY = ('Run the attributable original Exp355 independently on the exact E180121 measured acquisitions '
          'with the same source and near-copy filters as the held-out v80 archive. Use the exact '
          'original Popwenman producer checkpoint for both terms and preserve all original weights. '
          'Seal the candidate lists on each side of the terminal physical layer. Detach aggregation '
          'against the exact independently proven public scan truth. No competition submission.')


def seal_run(expected):
    from rdkit import rdBase

    before, after = (pd.read_csv(ROOT / name, dtype=str, keep_default_na=False) for name in (BEFORE, 'submission.csv'))
    if (not PIPELINE_DONE or not IS_RERUN or rdBase.rdkitVersion != '2026.03.3'
            or len(SAMPLE_IDS) != 121 or before.molecule_id.tolist() != SAMPLE_IDS
            or after.molecule_id.tolist() != SAMPLE_IDS):
        raise ValueError('The attributable full holdout pipeline did not complete for every identity')
    old = [text.split(';') for text in before.smiles]
    new = [text.split(';') for text in after.smiles]
    if any(not (a and 0 < len(a) <= 25 and all(a)) or Counter(a) != Counter(b) for a, b in zip(old, new)):
        raise ValueError('The terminal physical layer changed the holdout candidate membership')
    if not (ROOT / 'submission_before_vt.csv').is_file():
        raise ValueError('The attributable VT scorer did not run')
    snapshots = {name: path for name, path in (
        (BEFORE, ROOT / BEFORE), (AFTER, ROOT / AFTER),
        ('pre_vt', ROOT / 'submission_before_vt.csv'), ('references', ROOT / 'four_reference_audit.json'),
    )}
    (ROOT / AFTER).write_bytes((ROOT / 'submission.csv').read_bytes())
    terminal = {model: dict(scored=len(returns), metadata=json.loads(
        (ROOT / f'{model}_work/{model}_out.json.meta.json').read_bytes()))
        for model, returns in (('ice', _ice_out), ('gl', _gl_out))}
    if any(not entry['scored'] for entry in terminal.values()):
        raise ValueError('The terminal physical model did not produce scores')
    publication = dict(expected, status='sealed', labels_mounted=False, competition_submission=False,
                       outputs={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in snapshots.items()},
                       format_cases=len(SAMPLE_IDS), terminal_scoring=terminal,
                       terminal_moves=sum(a != b for a, b in zip(old, new)),
                       terminal_rank1_moves=sum(a[0] != b[0] for a, b in zip(old, new)))
    data = (json.dumps(publication, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (ROOT / SEAL).write_bytes(data)
    print(json.dumps(dict(seal_sha256=hashlib.sha256(data).hexdigest(), **publication)), flush=True)
    (ROOT / 'submission.csv').unlink()


def build_probe(out, source, metadata):
    verified, _ = bridge.qualified_bridge()
    receipt = json.loads((bridge.original.REFERENCES / '075-e180121-v80-acquisition-bridge-zhuating-2026-11-30.json').read_bytes())
    if (receipt['ref'], receipt['status'], receipt['aggregate_sha256'], receipt['result']) != (
            BRIDGE_REF, 'VERIFIED_BRIDGE', bridge.BRIDGE_PIN, verified['result']):
        raise ValueError('The exact anonymous acquisition bridge is not verified on this owner')
    if not receipt['kaggle_status'] == 'COMPLETE' or receipt['competition_submission']:
        raise ValueError('The verified E180121 bridge is unavailable')
    with TemporaryDirectory(prefix='exp355-held-source-') as temp:
        root = Path(temp) / 'producer'
        base = producer.build(root, source, metadata)
        meta = json.loads((root / 'kernel-metadata.json').read_bytes())
        book = json.loads((root / 'experiment.ipynb').read_bytes())
    masks = run_path(str(HERE.parent / 'final_native_top5_production/build_koushik.py'))['masks']

    def edit(index, old, new):
        masks.set_cell(book, index, masks.rewrite(masks.cell(book, index), old, new))

    def fix_references(inner):
        old = 'or reference_mask.copied_spectrum(prec, x, y)):'
        new = "or reference_mask.copied_spectrum(prec, r['ms2_mzs'], r['ms2_normalized_intensities'])):"
        masks.set_cell(inner, 36, masks.rewrite(masks.cell(inner, 36), old, new))

    bootstrap = masks.route_engine(book, bundle_index=7, driver_index=8, patch_inner=fix_references,
                                   allow_empty_extension=True)
    setup = masks.cell(book, 4)
    start, stop = setup.index('COMP = next('), setup.index('_ids = pd.read_parquet(COMP')
    edit(4, setup[start:stop], mount_source(masks, bootstrap, bridge.BRIDGE_PIN, receipt['result'],
                                           bridge_slug=bridge.original.BRIDGE, blocked_sources=bridge.original.SOURCE_MASK))
    edit(4, "RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'",
         "assert IS_RERUN and not os.getenv('KAGGLE_IS_COMPETITION_RERUN')\nRUN_PIPELINE = True")
    edit(16, "pd.read_parquet(COMP / 'train.parquet', columns=['inchikey14'])",
         "pd.read_parquet(os.environ['PANEL_ORIGINAL_TRAIN'], columns=['inchikey14'])")
    for filename in ('train.parquet', 'test.parquet'):
        edit(17, f'Path(inp).rglob("{filename}")', f'[COMP / "{filename}"]')
    edit(18, "glob.glob(inp + '/**/test.parquet', recursive=True)", "[str(COMP / 'test.parquet')]")
    masks.set_cell(book, 18, mask_apex(masks, masks.cell(book, 18)))
    for index in (22, 23):
        edit(index, 'Path(inp).rglob(name)', '[COMP / name]')
        edit(index, 'INPUT.rglob("train.parquet")', '[COMP / "train.parquet"]')
    for index in (24, 25, 26):
        edit(index, 'Path(inp).rglob("train.parquet")', '[COMP / "train.parquet"]')
        edit(index, 'INPUT.rglob("train.parquet")', '[COMP / "train.parquet"]')
    edit(26, 'tier_a, tier_b, info = ex_sets(train, inp, deadline)',
         "tier_a, tier_b, info = ex_sets(os.environ['PANEL_ORIGINAL_TRAIN'], inp, deadline)")
    edit(27, "if not _vt_rerun or VT_CFG.get('LOUD'):", 'if True:')
    terminal = masks.cell(book, 29)
    anchor = "_test_hits = sorted([p for p in Path('/kaggle/input').rglob('test.parquet') if 'sample_submission' not in str(p)], key=lambda p: len(str(p)))"
    terminal = masks.rewrite(terminal, anchor, "_test_hits = [COMP / 'test.parquet']")
    terminal = f"(ROOT / {BEFORE!r}).write_bytes((ROOT / 'submission.csv').read_bytes())\n" + terminal
    masks.set_cell(book, 29, terminal)
    expected = dict(bridge_ref=BRIDGE_REF, bridge_sha256=bridge.BRIDGE_PIN, query_sha256=bridge.original.QUERY_SHA,
                    source_ref=producer.AUTHOR, source_sha256=producer.AUTHOR_SHA, policy=POLICY,
                    producer_ref=producer.PRODUCER, checkpoint=base['producer_checkpoint'],
                    vt_weights=base['preserved_vt_weights'])
    tail = ('from collections import Counter\n' + f'SEAL={SEAL!r}; BEFORE={BEFORE!r}; AFTER={AFTER!r}\n'
            + getsource(seal_run) + f'\nseal_run({expected!r})\n')
    book['cells'].append(dict(id='exp355-held-seal', cell_type='code', metadata={}, outputs=[],
                              execution_count=None, source=tail.splitlines(keepends=True)))
    for index, cell in enumerate(book['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'{SLUG}/{index}', 'exec')
            cell.update(execution_count=None, outputs=[])
    content = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(content) >= 1_000_000:
        raise ValueError('The private diagnostic exceeds the Kaggle package size')
    slug = SLUG + '-blind'
    meta.update(id=f'{OWNER}/{slug}', title=slug)
    meta['kernel_sources'].append(BRIDGE_REF)
    return write_package(out, meta, content, dict(expected, stage='blind', device='NvidiaTeslaT4',
                                                 outputs=[SEAL, BEFORE, AFTER]))


def detached_grade(expected, truth_source, pin, blind_seal_name):
    seal_path = checked(mounted(inputs, BLIND, blind_seal_name), pin)
    seal = json.loads(seal_path.read_bytes())
    if (any(seal.get(key) != value for key, value in expected.items()) or seal['status'] != 'sealed'
            or seal['format_cases'] != CASES or seal['competition_submission'] or seal['labels_mounted']):
        raise ValueError('The exact blind full-pipeline provenance changed')
    snapshots = (('pre_vt', 'submission_before_vt.csv', 'pre_vt'),
                 ('pre_terminal', BEFORE, BEFORE), ('post_terminal', AFTER, AFTER))
    rosters = {stage: rankings(checked(seal_path.with_name(name), seal['outputs'][key]).read_bytes())
               for stage, name, key in snapshots}
    archive = checked(mounted(inputs, ARCHIVE, 'koushik_stock.csv'), STOCK_SHA)
    rosters['v80'] = rankings(archive.read_bytes())
    truth, binding, truth_pin = read_public_assignment(
        inputs, expected['bridge_ref'], expected['bridge_sha256'], truth_source['compact_ref'], truth_source['compact_sha256'])
    if (binding != dict(exact_compact_scan_bindings=SCANS, distinct_peak_signatures=SCANS, ambiguous_scan_signatures=0)
            or truth_pin != TRUTH_SHA or any(data.keys() != truth.keys() for data in rosters.values())):
        raise ValueError('The detached public bindings or 121-way ranking roster changed')
    identify = identity_function()
    scored = []
    for mid in sorted(truth):
        row = dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid)
        for arm, data in rosters.items():
            identities = map(identify, data[mid])
            row[arm] = next((i for i, identity in enumerate(identities, 1) if identity == truth[mid]['identity']), 0)
        scored.append(row)
    comparisons = (('v80', 'v80'), ('pre_vt', 'v80'), ('pre_terminal', 'v80'), ('post_terminal', 'v80'),
                   ('pre_terminal', 'pre_vt'), ('post_terminal', 'pre_terminal'))
    scores = {f'{arm}_vs_{prior}': summary(scored, arm, prior) for arm, prior in comparisons}
    for score in scores.values():
        for hit in score['cutoffs'].values():
            hit.update(gained=len(hit['gained']), lost=len(hit['lost']))
    if abs(scores['v80_vs_v80']['mrr25'] - STOCK_MRR) > 1e-12:
        raise ValueError('The authenticated v80 baseline metric did not reproduce')
    publication = dict(expected, status='scored', blind_sha256=pin, truth_pin=truth_pin, metrics=scores,
                       stage_artifact_keys={stage: key for stage, _, key in snapshots},
                       labels_exported=False, individual_rows_exported=False, competition_submission=False)
    data = (json.dumps(publication, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    (out / RESULT).write_bytes(data)
    print(json.dumps(dict(result_sha256=sha256(data).hexdigest(), **publication)), flush=True)


def build_grade(out, blind_pin, package):
    if not re.fullmatch('[a-f0-9]{64}', blind_pin):
        raise ValueError('Expected the authenticated exact blind seal SHA256')
    candidate = json.loads(package.read_bytes())
    expected = {key: candidate[key] for key in ('bridge_ref', 'bridge_sha256', 'query_sha256', 'source_ref',
                                                'source_sha256', 'policy', 'producer_ref', 'checkpoint', 'vt_weights')}
    pins = measured.build_inputs()
    if (expected['bridge_ref'] != pins['bridge_ref'] or expected['bridge_sha256'] != pins['bridge_sha256']
            or candidate['ref'] != f'{OWNER}/{SLUG}-blind/1'):
        raise ValueError('The blind package differs from the qualified detached grade parent')
    historical = json.loads((bridge.original.REFERENCES / '075-e180121-v80-c41-public-grade-2026-11-30.json').read_bytes())
    truth_source = public.verified_truth()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(BLIND=candidate['ref'], ARCHIVE=pins['archive_ref'], BEFORE=BEFORE,
                     AFTER=AFTER, RESULT=RESULT, TRUTH_SHA=public.TRUTH_SHA,
                     STOCK_SHA=historical['result']['pins']['stock_sha256'],
                     STOCK_MRR=historical['result']['metrics']['all']['stock_mrr25'])
    header = ('import csv,json\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest,sha256\n'
              'from io import StringIO\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    code = [header, *proof.proof_runtime(common, 'public'),
            functions(HERE / 'npx_head_protection.py', ('rankings', 'summary')), getsource(detached_grade)]
    runtime = '\n\n'.join((*code, '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
                            f'detached_grade({expected!r}, {truth_source!r}, {blind_pin!r}, {SEAL!r})')) + '\n'
    slug = SLUG + '-grade'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=[candidate['ref'], pins['archive_ref'], pins['bridge_ref']],
                dataset_sources=[common['WHEEL'] + '/1', truth_source['compact_ref']], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(stage='grade', device='CPU', outputs=[RESULT],
                                                          blind_pin=blind_pin))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    roles = cli.add_subparsers(dest='role', required=True)
    blind = roles.add_parser('blind')
    blind.add_argument('--source', required=True, type=Path)
    blind.add_argument('--metadata', required=True, type=Path)
    grade = roles.add_parser('grade')
    grade.add_argument('--blind-pin', required=True)
    grade.add_argument('--package', required=True, type=Path)
    for role in (blind, grade):
        role.add_argument('--out', required=True, type=Path)
    args = vars(cli.parse_args())
    role = args.pop('role')
    print(json.dumps((build_probe if role == 'blind' else build_grade)(**args), allow_nan=False))
