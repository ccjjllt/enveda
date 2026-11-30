"""Run a paired retrospective true-formula diagnostic after the blind cohort is scored."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from build_whuf_grade import (
    ARTIFACTS, BLIND_PINS, HERE, LABEL_SHA, OWNER, ROOT, SMOKE_PINS, SMOKE_QUERY,
    V4_SOURCE, prepare_blind, score_source, verified,
)


SLUG = 'enveda-075-msflow-whuf-oracle-formula-cpu'
RUNS = ROOT / 'artifacts/075-frontier/msflow-whuf-cpu'
RECEIPT = ROOT / 'data/references/075-msflow-whuf-grade-2026-11-28.json'


def oracle_input():
    receipt = json.loads(RECEIPT.read_bytes())
    if receipt['status'] != 'SCORED' or not receipt['extension_seal_sha256']:
        raise ValueError('The full primary experiment must be sealed and independently scored')
    primary = (RUNS / 'cohort-grade/msflow_whuf_grade.json').read_bytes()
    if sha256(primary).hexdigest() != receipt['cohort_grade_sha256']:
        raise ValueError('Primary independent grade differs from the saved one')
    grade = json.loads(primary)
    if (grade['queries'] != 4 or grade['labels_sha256'] != LABEL_SHA or grade['parent_blind_pins'] != BLIND_PINS or
            grade['extension_seal_sha256'] != receipt['extension_seal_sha256']):
        raise ValueError('Unbound four-query primary experiment')
    labels = json.loads(verified(ARTIFACTS / 'scoring/separate_scoring_labels.json', LABEL_SHA))
    wrong = {query for query, row in grade['rows'].items() if not row['blind_formula_correct']}
    if len(wrong) < 3 or SMOKE_QUERY not in wrong:
        raise ValueError('Predefined launch condition not met: ≥3 wrong formulas including FA-10')
    cases = prepare_blind()['cases']
    smoke = json.loads(verified(RUNS / 'v4/blind_input.json', SMOKE_PINS['blind_input.json']))
    cases.insert(0, smoke)
    selected = []
    for case in cases:
        scan = case['spectrum']
        query = scan['query_id']
        truth = labels[query]
        if (truth['anonymous_scan'] != scan['scan_id'] or case['formula'] != grade['rows'][query]['blind_formula'] or
                truth['normalized_formula'] != grade['rows'][query]['author_formula']):
            raise ValueError('Oracle identity does not match the frozen baseline')
        if query in wrong:
            # Keep the author connection graph and all identity keys out of this job.
            selected.append(dict(spectrum=scan, formula=truth['normalized_formula'], conditioning='author_formula_only'))
    provenance = dict(**BLIND_PINS, v4_driver_sha256=V4_SOURCE, primary_grade_sha256=receipt['cohort_grade_sha256'],
                      primary_extension_seal=receipt['extension_seal_sha256'], labels_sha256=LABEL_SHA,
                      policy='Same scans and decoder schedule, replacing only the conditioning formula. FA-10 first. Reuse baseline in the correct-formula cases.')
    return dict(source=provenance, cases=selected), grade


def grade_oracle(out, pin, original, labels, expected_inputs, original_sha):
    candidate_input = pinned(mounted(ORACLE, 'extension_blind_inputs.json'), expected_inputs)
    seal = pinned(mounted(ORACLE, 'extension_seal.json'), pin)
    generated = pinned(mounted(ORACLE, 'extension_predictions.json'), seal['predictions_sha256'])
    inputs = {case['spectrum']['query_id']: case for case in candidate_input['cases']}
    if (seal['status'] != 'sealed' or seal['inputs_sha256'] != expected_inputs or set(seal['cases']) != set(generated) or
            inputs.keys() != generated.keys() or seal['parents']['primary_grade_sha256'] != original_sha or
            any(case['formula'] != labels[q]['normalized_formula'] for q, case in inputs.items())):
        raise ValueError('The oracle prediction seal does not bind to the primary experiment and author formulas')
    reference = pinned(mounted(SMOKE_SLUG, 'readiness.json'), SMOKE_PINS['readiness.json'])
    weights = lambda receipt: {name: (value['file_id'], value['bytes'], value['sha256'])
                               for name, value in receipt['weights'].items()}
    if weights(seal) != weights(reference):
        raise ValueError('The oracle uses different encoder or decoder weights')
    oracle = grade(inputs, generated, labels, {})
    paired = {}
    for q, before in original['rows'].items():
        after = oracle['rows'].get(q, before)
        paired[q] = dict(baseline=before, oracle=after, reused_original=q not in inputs)
    summaries = {}
    for arm in ('baseline', 'oracle'):
        entries = [row[arm] for row in paired.values()]
        summaries[arm] = dict(queries=len(entries), candidates=sum(x['candidate_count'] for x in entries),
                              candidates_10ppm_neutral=sum(x['eligible_candidate_count'] for x in entries),
                              top25=sum(x['rank'] is not None for x in entries),
                              top25_10ppm_neutral=sum(x['rank_10ppm_neutral_distinct'] is not None for x in entries))
    result = dict(status='scored', retrospective=True, seal_sha256=pin, primary_grade_sha256=original_sha,
                  changed_formulas=len(oracle['rows']), oracle_alone=oracle['metrics'], paired=summaries, rows=paired,
                  budget='8 draws and 32 steps, first valid occurrence order, equal across arms. Author evaluation uses 100 draws and 128 steps, ordered by occurrence frequency.',
                  scope='An author-formula conditioning diagnostic on four development cases. The inference payload excludes author structures. Neither this diagnostic nor the small blind cohort estimates competition performance.')
    (out / 'msflow_whuf_oracle_grade.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


def build(stage, out, pin=None, inputs_sha=None, version=1):
    payload, original = oracle_input()
    if stage == 'predict':
        driver = verified(HERE / 'run_whuf_cpu.py', V4_SOURCE).decode()
        source = driver + '\n' + (HERE / 'run_whuf_extensions.py').read_text()
        encoded = base64.b64encode(zlib.compress(json.dumps(payload, separators=(',', ':')).encode(), 9)).decode()
        source += f'\nimport base64,zlib\nrun_extensions(json.loads(zlib.decompress(base64.b64decode({encoded!r}))))\n'
        slug, parents, image, datasets = SLUG, [], {}, []
    else:
        if any(not x or len(x) != 64 for x in (pin, inputs_sha)):
            raise ValueError('Provide official terminal oracle output and input SHA')
        labels = json.loads(verified(ARTIFACTS / 'scoring/separate_scoring_labels.json', LABEL_SHA))
        base, common = score_source(None)
        node, = (n for n in ast.parse(Path(__file__).read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name == 'grade_oracle')
        func = ast.get_source_segment(Path(__file__).read_text(), node)
        source = base[:base.rindex('\nmain(')] + f'\nORACLE={SLUG!r}\n' + func + '\n'
        source += (f"grade_oracle(Path('/kaggle/working'), {pin!r}, {original!r}, {labels!r}, {inputs_sha!r}, "
                   f"{payload['source']['primary_grade_sha256']!r})\n")
        slug = SLUG+'-score'
        parents = [f'{OWNER}/{SLUG}/{version}', f'{OWNER}/enveda-075-msflow-whuf-cpu/4']
        image, datasets = dict(docker_image=common['IMAGE']), [common['WHEEL']+'/1']
    compile(source, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(source)
    config = dict(id=f'{OWNER}/{slug}', title=slug, language='python', code_file='run.py', kernel_type='script',
                  is_private=True, enable_internet=stage == 'predict', enable_gpu=False, competition_sources=[],
                  dataset_sources=datasets, kernel_sources=parents, **image)
    (out / 'kernel-metadata.json').write_text(json.dumps(config, indent=2)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--pin')
    cli.add_argument('--inputs-sha')
    cli.add_argument('--version', type=int, default=1)
    build(**vars(cli.parse_args()))
