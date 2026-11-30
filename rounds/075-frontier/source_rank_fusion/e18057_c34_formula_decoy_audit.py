"""Measure within-formula C34 discrimination on reachable E18057 PubChem identities."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import los_full_fingerprint_rerank as c34
import los_pubchem_direct_funnel as funnel
import los_pubchem_full_source_fingerprint as full
from los_e18057_fpnet_cache import BLIND
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-e18057-c34-formula-decoys'
RESULT = 'e18057_c34_formula_decoys.json'
DECOYS = 128
SAMPLE_SALT = b'enveda-c34-e18057-formula-decoys/v1/'
SCOPE = (
    'Detached diagnostic of original terminal misses with a witnessed strict PubChem CID in the native mass window '
    'and a routed truth formula. Score a fixed candidate-independent CID hash sample of distinct same-formula '
    'decoys, plus the same-formula members of existing native C34 top-100 lists. Compare original frozen C34 '
    'vectors against other measured query vectors at matching acquisition signature, reporting a dominant-adduct '
    'fallback separately. The hard set is selected with original C34 scores and is rank-pressure evidence only. '
    'No candidate is inserted and no prediction or competition score is produced.'
)


def measured_acquisitions(ref, ids):
    from collections import Counter, defaultdict
    import pyarrow.parquet as pq

    manifest = mounted(ref.split('/')[1], 'blind_manifest.json')
    frozen = checked(manifest, QUERY_MANIFEST)
    test = manifest.with_name('test.parquet')
    fields = ['molecule_id', 'adduct', 'instrument_type', 'collision_energy_ev']
    measurements = pq.read_table(test, columns=fields).to_pylist()
    if (digest(test) != QUERY_PIN or frozen['files']['test.parquet'] != QUERY_PIN
            or (frozen['molecules'], frozen['spectra'], len(measurements)) != (57, 201, 201)):
        raise ValueError('Unexpected measured E18057 acquisition roster')
    groups = defaultdict(list)
    for row in measurements:
        energy = tuple(sorted(float(v) for v in row['collision_energy_ev']))
        if not energy or any(not isfinite(v) for v in energy) or row['instrument_type'] != 'timsTOF':
            raise ValueError('Frozen native acquisition signature changed')
        groups[row['molecule_id']].append((row['adduct'], energy))
    if set(groups) != set(ids):
        raise ValueError('Measured spectra and cached C34 roster differ')
    leading = {}
    for q, rows in groups.items():
        counts = Counter(a for a, _ in rows)
        maximum = max(counts.values())
        shared = [a for a, n in counts.items() if n == maximum]
        leading[q] = shared[0] if len(shared) == 1 else None
    return {q: tuple(sorted(rows)) for q, rows in groups.items()}, leading


def example_controls(ids, masses, signatures, leading):
    controls = {}
    for q in ids:
        exact, relaxed = [], []
        for other in ids:
            gap = abs(masses[q] - masses[other])
            if other == q or gap > 10.:
                continue
            if signatures[q] == signatures[other]:
                exact.append((gap, other))
            if leading[q] and leading[q] == leading[other]:
                relaxed.append((gap, other))
        controls[q] = {'signature': min(exact) if exact else None, 'dominant': min(relaxed) if relaxed else None}
    return controls


def separation(matrix, target, logit):
    import numpy as np

    positive = float(target @ logit)
    scores = matrix @ logit
    delta = positive - scores
    ties = np.abs(delta) <= 1.e-4
    return dict(decoys=len(scores), pair_accuracy=float(((delta > 1.e-4).sum() + ties.sum() * .5) / len(scores)),
                outranking=int((delta < -1.e-4).sum()), ties=int(ties.sum()), mean_margin=float(delta.mean()))


def summarize(rows):
    import numpy as np

    if not rows:
        return {'cases': 0}
    for row in rows:
        if not row['decoys']:
            raise ValueError('Each row must contain scoreable decoys')
    margins = [row['mean_margin'] for row in rows]
    return dict(cases=len(rows), decoys=sum(row['decoys'] for row in rows),
                mean_case_pair_accuracy=float(np.mean([row['pair_accuracy'] for row in rows])),
                median_same_formula_decoys_outranking=float(np.median([row['outranking'] for row in rows])),
                cases_with_25_decoys_outranking=sum(row['outranking'] >= 25 for row in rows),
                mean_case_margin=float(np.mean(margins)))


def paired_summary(rows):
    import numpy as np

    if not rows:
        return {'cases': 0}
    deltas = np.array([row['real']['pair_accuracy'] - row['wrong']['pair_accuracy'] for row in rows])
    draws = np.random.default_rng(751130).integers(0, len(rows), (4096, len(rows)))
    return dict(cases=len(rows), measured=summarize([row['real'] for row in rows]),
                matched_wrong=summarize([row['wrong'] for row in rows]),
                mean_case_pair_accuracy_delta=float(deltas.mean()),
                paired_unique_scaffold_ci95=np.quantile(deltas[draws].mean(1), (.025, .975)).tolist())


def audit(out, pins):
    from collections import Counter
    from heapq import nsmallest
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog('rdApp.*')
    ids, logits, bits, mass_array, proposals, cache = frozen_inputs(pins)
    strict, candidates, literals = read_candidates(pins, proposals)
    masses = dict(zip(ids, mass_array, strict=True))
    stock, stock_pin = original_stock()
    path = mounted(pins['allfp_ref'].split('/')[1], PREDICTION_SEAL)
    allfp = checked(path, pins['allfp_pin'])
    lists = checked(path.with_name(PREDICTIONS), allfp['rankings_sha256'])
    link = mounted(pins['funnel_ref'].split('/')[1], FUNNEL_FILE)
    witnesses = checked(link, pins['funnel_pin'])
    sealed = {k: pins[k] for k in ('strict_ref', 'strict_seal', 'cache_ref', 'cache', 'proposal_ref', 'proposal', 'c34')}
    if (rdBase.rdkitVersion != '2026.03.3' or allfp['status'] != 'sealed' or allfp['inputs'] != sealed
            or allfp['stock_payload_sha256'] != stock_pin or allfp['source_file_sha256'] != strict['sha256']
            or allfp['distinct_literals'] != len(literals) or witnesses['status'] != 'diagnosed'
            or witnesses['inputs']['strict_ref'] != pins['strict_ref']
            or witnesses['inputs']['strict_seal'] != pins['strict_seal'] or set(lists) != set(ids)
            or logits.dtype != np.float32 or not np.isfinite(logits).all()):
        raise ValueError('The original pool, C34 vectors or independent CID attribution changed')
    label_path = mounted(pins['label_ref'].split('/')[1], 'labels.parquet')
    if digest(label_path) != pins['label_pin']:
        raise ValueError('Independent labels changed')
    keys = ['molecule_id', 'truth_smiles', 'truth_key', 'heavy', 'generic_murcko']
    labels = pq.read_table(label_path, columns=keys).to_pylist()
    if (len(labels) != CASES or len({row['generic_murcko'] for row in labels}) != CASES
            or {r['molecule_id'] for r in labels} != set(ids)):
        raise ValueError('Independent unique-scaffold cohort changed')
    labels = {row['molecule_id']: row for row in labels}
    identify = identity_function()
    by_query = dict(zip(ids, logits, strict=True))
    signatures, leading = measured_acquisitions(pins['blind_ref'], ids)
    controls = example_controls(ids, masses, signatures, leading)
    chem_path, = (p for p in inputs.rglob('chem.py') if p.parent.name == 'casmi'
                  and ASSETS.split('/')[1] in p.parts and 'casmi26-v3-models' in p.parts)
    if digest(chem_path) != cache['source']['runtime_source_sha256']['chem.py']:
        raise ValueError('The original C34 chemistry source changed')
    sys.path.insert(0, str(chem_path.parent.parent))
    from casmi import chem

    def score_vector(literal):
        raw = chem.raw_fingerprint(literal)
        if raw is None or raw.shape != (chem.FP_RAW_BITS,) or raw.dtype != np.uint8:
            return None
        return raw[bits].astype(np.float32)

    coverage, uniform_results, hard_results = Counter(), [], []
    paired = {mode: {'all': [], 'at_10ppm': []} for mode in ('signature', 'dominant')}
    by_adduct = defaultdict(list)
    score_parity = []
    for row in witnesses['rows']:
        q = row['molecule_id']
        label = labels[q]
        expected = (label['truth_key'], tuple(tuple(pair) for pair in json.loads(label['heavy'])))
        if identify(label['truth_smiles']) != expected or any(identify(literal) == expected for literal in stock[q]):
            raise ValueError('The CID audit must refer to exact original misses')
        formula = CalcMolFormula(Chem.MolFromSmiles(label['truth_smiles']))
        route = {f for values in proposals[q].values() for f in values}
        if formula not in route or not row['strict_cids']:
            coverage['no_exact_witness_in_routed_formula'] += 1
            continue
        cohort = candidates.get(formula, ())
        wanted = set(row['strict_cids'])
        actual = next(((cid, literal) for cid, literal in cohort if cid in wanted and identify(literal) == expected), None)
        if actual is None:
            coverage['no_exact_witness_in_routed_formula'] += 1
            continue
        props = chem.mol_props(actual[1])
        target = score_vector(actual[1])
        if props is None or target is None or props[0] != formula or not within_native(props[1], masses[q]):
            coverage['no_scoreable_native_witness'] += 1
            continue
        coverage['scoreable_native_witness'] += 1
        pool = nsmallest(DECOYS * 3, cohort, key=lambda item: sha256(SAMPLE_SALT + str(item[0]).encode()).digest())
        selected, seen = [], {expected}
        for _, literal in pool:
            key = identify(literal)
            properties = chem.mol_props(literal)
            if key is None or key in seen or properties is None or properties[0] != formula or not within_native(properties[1], masses[q]):
                continue
            vector = score_vector(literal)
            if vector is not None:
                selected.append(vector)
                seen.add(key)
            if len(selected) == DECOYS:
                break
        if selected:
            sampled = np.stack(selected)
            measured = separation(sampled, target, by_query[q])
            uniform_results.append(measured)
            by_adduct[leading[q] or 'tied_primary_adduct'].append(measured)
            for mode, options in controls[q].items():
                if options is None:
                    continue
                gap, other = options
                comparison = dict(real=measured, wrong=separation(sampled, target, by_query[other]))
                paired[mode]['all'].append(comparison)
                if gap <= masses[q] * 1.e-5:
                    paired[mode]['at_10ppm'].append(comparison)
        hard_seen, hard = {expected}, []
        raw_hard = [item for arm in ARMS for item in lists[q][arm]['native_10ppm']['full_top100']
                    if literals[item['smiles']][0] == formula]
        for item in sorted(raw_hard, key=lambda r: (-r['full_score'], r['source_ordinal'], r['smiles'])):
            literal = item['smiles']
            key = identify(literal)
            if key in hard_seen or key is None:
                continue
            vector = score_vector(literal)
            if vector is None:
                raise ValueError('A scoreable archived C34 candidate lost its original fingerprint')
            score_parity.append(abs(float(vector @ by_query[q]) - item['full_score']))
            hard.append(vector)
            hard_seen.add(key)
        if hard:
            hard_results.append(separation(np.stack(hard), target, by_query[q]))
    if not uniform_results or not score_parity or max(score_parity) > .002:
        raise ValueError('A useful decoy audit requires reproducing original cached C34 scores')
    result = dict(status='audited', scope=SCOPE, competition_submission=False, inputs=pins,
                  witnessed_misses=len(witnesses['rows']), cohort=dict(coverage), maximum_archived_score_error=max(score_parity),
                  candidate_independent_same_formula=summarize(uniform_results),
                  original_c34_top100_same_formula=summarize(hard_results),
                  by_dominant_adduct={k: summarize(v) for k, v in sorted(by_adduct.items())},
                  measured_wrong={mode: {window: paired_summary(rows) for window, rows in groups.items()}
                                  for mode, groups in paired.items()})
    emit(out / RESULT, result)
    print(json.dumps(result, allow_nan=False), flush=True)


def build(out):
    comp = json.loads((REFERENCES / '075-e18057-pubchem-full-source-fingerprint-2026-11-29.json').read_bytes())
    hits = json.loads((REFERENCES / '075-e18057-pubchem-direct-funnel-2026-11-29.json').read_bytes())
    lab = json.loads((REFERENCES / '075-0511-e18057-confirmation-2026-11-28.json').read_bytes())
    if (comp['status'], hits['status'], lab['status']) != ('SCORED', 'DIAGNOSED', 'SCORED'):
        raise ValueError('All original evidence must be sealed')
    pins = dict(comp['prediction']['inputs'], allfp_ref=comp['predict_ref'], allfp_pin=comp['prediction_pin'],
                funnel_ref=hits['ref'], funnel_pin=hits['output_sha256'], label_ref=lab['selection'],
                label_pin=lab['labels_sha256'], blind_ref=BLIND)
    constants = {name: getattr(c34, name) for name in ('ASSETS', 'C34', 'C34_SEAL', 'QUERY_MANIFEST', 'QUERY_PIN', 'ARRAY',
                                                        'BIT_PIN', 'N_BITS', 'SEAL', 'E180_PINS', 'PROPOSAL_FILE',
                                                        'PROPOSAL_SEAL', 'CASES', 'ARMS', 'STOCK_LIMIT', 'PPM', 'STOCK_FILE')}
    constants.update({name: getattr(full, name) for name in ('CORPUS_SHA', 'MAX_CID', 'SOURCE_ROWS', 'HEADER',
                                                             'MAX_ROW_BYTES', 'OUTPUT', 'STRICT_SEAL_FILE',
                                                             'PREDICTIONS', 'PREDICTION_SEAL')})
    constants.update(RESULT=RESULT, SCOPE=SCOPE, DECOYS=DECOYS, SAMPLE_SALT=SAMPLE_SALT, FUNNEL_FILE=funnel.RESULT)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    methods = (full.DigestReader, c34.frozen_inputs, full.read_candidates, c34.original_stock, c34.within_native,
               measured_acquisitions, example_controls, separation, summarize, paired_summary, audit)
    code = '\n\n'.join((
        "import io,json,os,sys,subprocess\nfrom collections import Counter,defaultdict\nfrom functools import lru_cache\n"
        "from hashlib import sha256\nfrom math import isfinite\nfrom pathlib import Path\n"
        "inputs=Path('/kaggle/input'); out=Path('/kaggle/working')\n"
        "for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'",
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
        functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
        *(getsource(fn) for fn in methods), f'audit(out,{pins!r})\n',
    ))
    compile(code, SLUG, 'exec')
    mounts = [pins[k] for k in ('strict_ref', 'cache_ref', 'proposal_ref', 'blind_ref', 'allfp_ref', 'funnel_ref', 'label_ref')]
    mounts.append(c34.C34)
    metadata = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[c34.ASSETS, common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'jiyujia/{SLUG}/1', output=RESULT, mounts=mounts, inputs=pins,
                runtime_sha256=sha256(code.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
