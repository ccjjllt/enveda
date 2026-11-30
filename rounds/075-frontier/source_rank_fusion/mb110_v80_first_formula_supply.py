"""Replay the historical first-formula expansion with exact v80 C34 controls."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import mb110_c34_distinct_coarse as original
import mb110_v80_deep_c34_score as labels
from production_npx import replace_once
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-mb110-v80-first-formula-supply'
REF = f'{original.OWNER}/{SLUG}/1'
SEAL = 'mb110_v80_first_formula_supply_seal.json'
ROWS = 'mb110_v80_first_formula_supply.json'
GRADE = 'mb110_v80_first_formula_supply_grade.json'
POLICY = ('Original v80 C34 head, neutral mass window, signed full fingerprints, document popularity and '
          'original candidate-score calibration. Freeze the first formula from the original C34 head. '
          'Control uses first-formula structures already scored by C34 and absent from its first 25. '
          'Expansion additionally scores first-formula rows from the same original mass window that '
          'were outside the original coarse plus popularity union. Both return the same number of '
          'distinct supplemental candidates, up to 25. No physics, labels or terminal reranking in the blind phase.')


def supplemental(smis, formula_rows, coarse, indices, raw, calibrated, z, head, head_keys, pop, lam):
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if not head:
        return None
    Chem, chem = _W['Chem'], _W['chem']
    first = Chem.MolFromSmiles(head[0])
    if first is None:
        return None
    formula = CalcMolFormula(first)
    same = formula_rows == formula
    old_positions = np.flatnonzero(same[indices])
    if not len(old_positions):
        raise ValueError('The original first formula was absent from the scored shortlist')

    tautomer = rdMolStandardize.TautomerEnumerator()

    def metric_key(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ''
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(tautomer.Canonicalize(mol))[:14]

    stock = {metric_key(smiles) for smiles in head}
    native = set(head_keys) | _W['pool_keys']
    cache = {}

    def select(rows, limit):
        result, seen = [], stock.copy()
        for i, score, fz in sorted(rows, key=lambda row: -row[1]):
            smiles = smis[i]
            if i not in cache:
                key = chem.score_key(smiles)
                cache[i] = (key, metric_key(smiles) if key and key not in native else '')
            key, metric = cache[i]
            if not metric or metric in seen:
                continue
            seen.add(metric)
            result.append([smiles, key, metric, score, fz, float(pop[i])])
            if len(result) == limit:
                break
        return result

    old = [(int(indices[i]), float(calibrated[i]), float(raw[i])) for i in old_positions]
    control = select(old, 25)
    if not control:
        return dict(formula=formula, control=[], expanded=[], outside_scored=0)
    same[coarse] = False
    mean, scale = float(raw.mean()), float(raw.std() + 1e-9)
    # The pinned v80 formula-count branch broadcasts one count value when active.
    if not np.isscalar(lam):
        if not np.all(lam == lam[0]):
            raise ValueError('Original C34 document prior has varying calibration in this window')
        lam = float(lam[0])
    bits, extra = _W['bits'], []
    for i in np.flatnonzero(same):
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        raw_score = float(fp[bits].astype(np.float32) @ z)
        adjusted = (raw_score - mean) / scale + lam * float(pop[i])
        if not np.isfinite(adjusted):
            raise FloatingPointError('Nonfinite supplemental C34 score')
        extra.append((int(i), adjusted, raw_score))
    expanded = select(old + extra, len(control))
    if len(expanded) != len(control):
        raise ValueError('The equal first-formula candidate budget failed')
    return dict(formula=formula, control=control, expanded=expanded, outside_scored=len(extra))


def build_worker(snippets):
    core, worker = snippets['probe_core2.py'], snippets['pc_runner.py']
    method = getsource(original.census_partition)
    core = replace_once(core, method, getsource(supplemental))
    start = core.index('def supplemental(')
    old, current = core[:start], core[start:]
    census_call = ("    diag['coarse_census'] = census_partition(\n"
                   "        smis, sc1, ok, coarse_top, top1, popular, n1, chem.score_key, _W['pool_keys'])\n")
    current = replace_once(current, census_call, '')
    current = replace_once(current, "    coarse_top = top1\n    popular = []\n", '')
    current = replace_once(current, '    for i, s in enumerate(smis):\n',
                           '    from rdkit.Chem.rdMolDescriptors import CalcMolFormula\n'
                           "    formula_rows = np.full(n, '', dtype=object)\n"
                           '    for i, s in enumerate(smis):\n')
    current = replace_once(current, '        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True\n',
                           '        E[i] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True\n'
                           '        formula_rows[i] = CalcMolFormula(m)\n')
    end = '    diag[\'secs\'] = time.time() - t0\n    return mid, out, out_s, out_k, diag\n'
    current = replace_once(current, end, "    diag['first_formula'] = supplemental(\n"
                           '        smis, formula_rows, top1, idx, fz, sc, z, out, out_k, pop, _lam)\n' + end)
    worker = replace_once(worker, "coarse_census=d.get('coarse_census')", "first_formula=d.get('first_formula')")
    return {'probe_core2.py': old + current, 'pc_runner.py': worker}


def seal_supply(out, pins, stock, rows):
    if stock.keys() != rows.keys():
        raise ValueError('Original MassBank C34 roster differs')
    available, reasons = {}, {}
    for mid, result in rows.items():
        baseline = stock[mid]
        if result['target'] != baseline['target']:
            raise ValueError('The original v80 C34 neutral target changed')
        if result['pc'] != baseline['pc'] or result['pc_keys'] != baseline['pc_keys']:
            reasons[mid] = 'archive_head_mismatch'
            continue
        proposal = result['first_formula']
        if not proposal or not proposal['control']:
            reasons[mid] = 'no_original_first_formula_control'
            continue
        available[mid] = proposal
    if not available:
        raise ValueError('No matched original first-formula controls')
    raw = write_json(out / SUPPLY_ROWS, available)
    report = dict(status='sealed', no_labels=True, competition_submission=False, cases=len(stock), scans=SCANS,
                  policy=SUPPLY_POLICY, rows_sha256=raw, pins=pins, excluded=reasons,
                  active=len(available), equal_budget=sum(len(r['control']) for r in available.values()),
                  outside_scored=sum(r['outside_scored'] for r in available.values()))
    write_json(out / SUPPLY_SEAL, report)
    print(json.dumps({k: report[k] for k in ('active', 'equal_budget', 'outside_scored')}), flush=True)


def grade(inputs, out, pin, control):
    source = mounted(inputs, REF, SUPPLY_SEAL)
    seal = json.loads(checked(source, pin))
    if (seal['status'] != 'sealed' or not seal['no_labels'] or seal['policy'] != SUPPLY_POLICY
            or seal['cases'] != CASES or seal['scans'] != SCANS):
        raise ValueError('Expected exact blind first-formula candidate supply')
    predictions = json.loads(checked(source.with_name(SUPPLY_ROWS), seal['rows_sha256']))
    if (len(predictions) != seal['active'] or predictions.keys() & seal['excluded'].keys()
            or predictions.keys() | seal['excluded'].keys() != control.keys()
            or sum(len(r['control']) for r in predictions.values()) != seal['equal_budget']):
        raise ValueError('Blind first-formula roster or budget differs')
    held = label_data(mounted(inputs, LABEL_REF, 'labels.parquet').parent)
    identify = identity_function()
    rows = {}
    for label in held:
        mid = label['molecule_id']
        stock, source_name, scaffold = control[mid]
        key = identify(label['truth_smiles'])
        if key is None or key[0] != label['candidate_id'] or (source_name, scaffold) != (label['source'], label['scaffold']):
            raise ValueError('The independent MassBank metric or acquisition changed')
        datum = predictions.get(mid)
        row = dict(stock=stock, active=mid in predictions, source=source_name)
        if datum and (not 1 <= len(datum['control']) == len(datum['expanded']) <= 25):
            raise ValueError('Physical reranking offer sizes are unequal')
        for arm in ('control', 'expanded'):
            candidates = datum[arm] if datum else []
            identities = [identify(r[0]) for r in candidates]
            row[arm] = next((i for i, identity in enumerate(identities, 1) if identity == key), 0)
        rows[mid] = row
    fills = [r for r in rows.values() if not r['stock']]
    gained = [mid for mid, row in rows.items() if not row['stock'] and row['expanded'] and not row['control']]
    lost = [mid for mid, row in rows.items() if not row['stock'] and row['control'] and not row['expanded']]
    result = dict(status='scored', competition_submission=False, cases=len(rows), active=seal['active'],
                  analysis='Identity reachability at matched physical-offer budget. No terminal reranking.',
                  blind_ref=REF, blind_seal_sha256=pin, budget=seal['equal_budget'],
                  supplemental_hits={arm:sum(bool(row[arm]) for row in rows.values()) for arm in ('control', 'expanded')},
                  stock_miss_hits={arm:sum(bool(row[arm]) for row in fills) for arm in ('control', 'expanded')},
                  stock_miss_gained=gained, stock_miss_lost=lost, rows=rows)
    write_json(out / SUPPLY_GRADE, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}), flush=True)


def package(stage, out, donor=None, query=None, prediction_pin=None, frozen_package=None, score_version=1):
    constants = dict(SUPPLY_ROWS=ROWS, SUPPLY_SEAL=SEAL, SUPPLY_GRADE=GRADE, SUPPLY_POLICY=POLICY)
    if stage == 'blind':
        with TemporaryDirectory() as tmp:
            base = frozen_package or Path(tmp) / 'native'
            if frozen_package is None:
                original.build('blind', base, donor=donor, query=query)
            raw, metadata = (base / 'run.py').read_bytes(), (base / 'kernel-metadata.json').read_bytes()
        reference = json.loads((original.REFS / '075-mb110-c34-distinct-coarse-2026-11-30.json').read_bytes())
        if frozen_package and (sha256(raw).hexdigest(), sha256(metadata).hexdigest()) != (
                reference['package']['runtime_sha256'], reference['package']['metadata_sha256']):
            raise ValueError('Need the verified original C34 wrapper')
        runtime, meta = raw.decode(), json.loads(metadata)
        caller = ast.parse(runtime).body[-1].value
        pins, query_blob, snippets, env = map(ast.literal_eval, caller.args[2:])
        snippets = build_worker(snippets)
        for name, code in snippets.items():
            compile(code, name, 'exec')
        runtime = runtime[:runtime.index('    if rows.keys() != stock.keys():')]
        runtime += '    seal_supply(out, pins, stock, rows)\n\n' + getsource(seal_supply)
        runtime += '\n' + '\n'.join(f'{key}={value!r}' for key, value in constants.items())
        runtime += f'\nblind(inputs,out,{pins!r},{query_blob!r},{snippets!r},{env!r})\n'
        meta.update(id=f'{original.OWNER}/{SLUG}', title=SLUG)
        outputs = (ROWS, SEAL)
    else:
        if score_version < 1:
            raise ValueError('The expected score version must be positive')
        if not prediction_pin or len(prediction_pin) != 64 or set(prediction_pin) - set('0123456789abcdef'):
            raise ValueError('Supply the exact blind candidate seal')
        common = run_path(str(HERE.parent / 'virtual_np/build.py'))
        constants.update({name: getattr(labels, name) for name in ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'CASES', 'SOURCES')})
        constants.update(REF=REF, SCANS=original.SCANS)
        runtime = '\n\n'.join((
            'import json,subprocess,sys\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n'
            'from hashlib import sha256\nfrom pathlib import Path\ninputs=Path("/kaggle/input")\n', common['METRIC_BOOTSTRAP'],
            '\n'.join(f'{key}={val!r}' for key, val in constants.items()),
            functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
            functions(HERE / 'deep_c34_pareto.py', ('mounted', 'checked')), getsource(labels.label_data),
            getsource(original.write_json), getsource(grade),
            f"grade(Path('/kaggle/input'),Path('/kaggle/working'),{prediction_pin!r},{labels.frozen_control()!r})\n",
        ))
        name = SLUG + '-score'
        meta = dict(id=f'{original.OWNER}/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, dataset_sources=[original.parity.WHEEL],
                    kernel_sources=[REF, labels.LABEL_REF], competition_sources=[], docker_image=common['IMAGE'])
        outputs = (GRADE,)
    compile(runtime, meta['id'], 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(raw)
    version = score_version if stage == 'grade' else 1
    return dict(ref=f"{meta['id']}/{version}", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), outputs=outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    for flag in ('out', 'donor', 'query', 'frozen-package'):
        parser.add_argument('--' + flag, type=Path, required=flag == 'out')
    parser.add_argument('--prediction-pin')
    parser.add_argument('--score-version', type=int, default=1)
    print(json.dumps(package(**vars(parser.parse_args()))))
