"""Replay a fixed glycan-loss rule on paired native-energy E180121 acquisitions."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-e180121-native-glycan-ce'
BLIND = 'jiyujia/enveda-075-e180-full-blind-input/1'
QUERY_SEAL = 'b1cba573bce9b7420ff0c888f245f5f5462aa24aff752789233c231a305211e4'
QUERY_SHA = '6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b'
C41_REF = 'jiyujia/enveda-075-first-formula-baseline-e180/2'
C41_SHA = '7fc3f74d2f88c9952e11b931ef6624e3fd51c374203d1828b691bed94e1a39c7'
CASES, SCANS, PAIRS = 121, 299, 63
STEM = 'e180121_native_glycan_ce'
ARMS = ('original', 'native', 'ce_off', 'swapped')
LOSSES = (162.05282, 146.05791, 132.04226, 176.03209)
SUGAR = ('[$([OX2;r5,r6]1[CX4;r5,r6][CX4;r5,r6][CX4;r5,r6][CX4;r5,r6][CX4;r5,r6]1),'
         '$([OX2;r5]1[CX4;r5][CX4;r5][CX4;r5][CX4;r5]1)]')
POLICY = (
    'Freeze the exact C41 candidate list and first two literals. Use the archived positive timsTOF acquisitions '
    'with one explicit original eV value matching the converted single value. Deterministically select one 20 and '
    'one 40 eV spectrum per query by opaque scan ID, abstaining without both. Use the published generic cyclic '
    'oxygen motif and four glycan-loss masses, with per-scan intensity and weight fixed. Native uses the 20 eV '
    'spectrum, CE-off averages equal-weight evidence from both spectra, and swapped uses the 40 eV spectrum '
    'as if its gate passed. All arms read the same paired spectrum bytes and use one total vote. '
    'No fitting, replacement candidates, halogen features, dual-polarity features or scaffold prior.'
)


def read_pairs():
    import pyarrow.parquet as pq

    source = mounted(BLIND.split('/')[1], 'e180_blind_input.json')
    seal = checked(source, QUERY_SEAL)
    path = source.with_name('test.parquet')
    if (seal['molecules'], seal['spectra'], seal['sha256']['test.parquet'], digest(path)) != (CASES, SCANS, QUERY_SHA, QUERY_SHA):
        raise ValueError('Changed E180121 anonymous acquisition bundle')
    cols = ('molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'precursor_mz',
            'collision_energy_orig', 'collision_energy_orig_units', 'collision_energy_ev',
            'ms2_mzs', 'ms2_normalized_intensities')
    rows = pq.read_table(path, columns=list(cols)).to_pylist()
    if len(rows) != SCANS or len({r['spectrum_id'] for r in rows}) != SCANS:
        raise ValueError('Unexpected anonymous scan census')
    energies = Counter()
    by_query = defaultdict(dict)
    for row in sorted(rows, key=lambda r: r['spectrum_id']):
        group = by_query[row['molecule_id']]
        ev = row['collision_energy_ev']
        try:
            native = float(row['collision_energy_orig'])
        except (TypeError, ValueError):
            continue
        if (row['collision_energy_orig_units'] != 'eV' or native not in (20., 40., 60.) or ev != [native]
                or row['adduct'] != '[M+H]+' or row['instrument_type'] != 'timsTOF'):
            continue
        energies[int(native)] += 1
        group.setdefault(native, row)
    pairs = {q: (g[20.], g[40.]) for q, g in by_query.items() if 20. in g and 40. in g}
    if len(by_query) != CASES or dict(energies) != {20: 65, 40: 120, 60: 114} or len(pairs) != PAIRS:
        raise ValueError('Native CE counts differ from the exact measured archive')
    return set(by_query), pairs


def evidence(scan):
    prec = scan['precursor_mz']
    peaks = sorted((mz, intensity) for mz, intensity in zip(scan['ms2_mzs'], scan['ms2_normalized_intensities'], strict=True)
                   if math.isfinite(mz) and math.isfinite(intensity) and mz > 0 and intensity > 0)
    if not math.isfinite(prec) or prec <= 0 or not peaks:
        raise ValueError('Malformed measured spectrum in the fixed energy pair')
    result = 0.
    for loss in LOSSES:
        target = prec - loss
        nearby = ((abs(mz - target), mz, intensity) for mz, intensity in peaks if abs(mz - target) <= .010)
        nearest = min(nearby, default=None)
        if target > 0 and nearest and nearest[2] > .03:
            result += .8 * min(1., nearest[2] * 2.5)
    return min(result, 1.5)


def reorder(original, flags, support):
    index = sorted(range(2, len(original)), key=lambda i: -(-1.5 * math.log(i + 1) + .4 * support * flags[i]))
    return original[:2] + [original[i] for i in index]


def predictions():
    from rdkit import Chem, RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official RDKit required')
    RDLogger.DisableLog('rdApp.*')
    pattern = Chem.MolFromSmarts(SUGAR)
    if pattern is None:
        raise ValueError('Published sugar SMARTS did not compile')

    @lru_cache(maxsize=4096)
    def has_sugar(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError('Invalid C41 candidate')
        return molecule.HasSubstructMatch(pattern)

    raw = zlib.decompress(b64decode(CANDIDATES, validate=True))
    if sha256(raw).hexdigest() != CANDIDATE_SHA:
        raise ValueError('C41 candidate-only payload differed')
    slates = json.loads(raw)
    roster, pairs = read_pairs()
    if slates.keys() != roster or any(len(c) != 25 or len(set(c)) != 25 for c in slates.values()):
        raise ValueError('Changed frozen candidate slots')
    frozen = {}
    for query, original in sorted(slates.items()):
        orders = dict.fromkeys(ARMS, original)
        pair = pairs.get(query)
        ids, score, mixed = [], [], False
        if pair:
            flags = [False, False] + [has_sugar(s) for s in original[2:]]
            mixed = any(flags[2:]) and not all(flags[2:])
            ids = [scan['spectrum_id'] for scan in pair]
            low, high = score = [evidence(scan) for scan in pair]
            if mixed:
                for key, support in zip(ARMS[1:], (low, (low + high) / 2., high), strict=True):
                    orders[key] = reorder(original, flags, support)
        frozen[query] = dict(scans=ids, measured_eV=[20, 40] if pair else [], mixed_tail=mixed,
                             supports=score, orders=orders)
    return frozen


def support_inventory(frozen):
    rows = list(frozen.values())
    mixed = [r for r in rows if r['mixed_tail']]
    return dict(paired=sum(bool(r['scans']) for r in rows), mixed_tail=len(mixed),
                paired_mixed_different_scores=sum(r['supports'][0] != r['supports'][1] for r in mixed),
                changed={a: sum(r['orders'][a] != r['orders']['original'] for r in rows) for a in ARMS[1:]},
                native_vs_swapped_changed=sum(r['orders']['native'] != r['orders']['swapped'] for r in rows))


def predict():
    frozen = predictions()
    payload = emit(out / f'{STEM}_predictions.json', frozen)
    seal = dict(status='sealed', cases=CASES, scans=SCANS, query_sha256=QUERY_SHA, c41_archive=C41_REF,
                c41_sha256=C41_SHA, candidate_payload_sha256=CANDIDATE_SHA, predictions_sha256=payload,
                no_labels=True, competition_submission=False, new_model_requests=0,
                policy=POLICY, support=support_inventory(frozen))
    emit(out / f'{STEM}_seal.json', seal)
    print(json.dumps(seal), flush=True)


def grade(prediction_ref, prediction_pin, label_ref, label_pin, label_sha):
    p = mounted(prediction_ref.split('/')[1], f'{STEM}_seal.json')
    seal = checked(p, prediction_pin)
    frozen = checked(p.with_name(f'{STEM}_predictions.json'), seal['predictions_sha256'])
    if (seal['status'] != 'sealed' or seal['query_sha256'] != QUERY_SHA or seal['c41_sha256'] != C41_SHA
            or seal['c41_archive'] != C41_REF or seal['no_labels'] is not True
            or seal['candidate_payload_sha256'] != CANDIDATE_SHA or seal['policy'] != POLICY
            or frozen != predictions() or seal['support'] != support_inventory(frozen)):
        raise ValueError('Frozen native-CE predictions failed independent replay')
    lp = mounted(label_ref.split('/')[1], 'e180121_score_only_labels_seal.json')
    label_seal = checked(lp, label_pin)
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', CASES, QUERY_SHA, label_sha):
        raise ValueError('Unexpected score-only labels')
    labels = checked(lp.with_name('e180121_score_only_labels.json'), label_sha)
    if labels.keys() != frozen.keys():
        raise ValueError('Blind and score-only rosters differ')
    identify = identity_function()
    rows = []
    for query, case in sorted(frozen.items()):
        label = labels[query]
        key, atoms = label['official_identity']
        target = (key, tuple(tuple(atom) for atom in atoms))
        if identify(label['smiles']) != target:
            raise ValueError('Official truth identity did not reproduce')
        original = case['orders']['original']
        ranks = {}
        for arm, order in case['orders'].items():
            if order[:2] != original[:2] or Counter(order) != Counter(original):
                raise ValueError('Protected head or candidate membership changed')
            ranks[arm] = next((i for i, s in enumerate(order, 1) if identify(s) == target), 0)
        rows.append(dict(molecule_id=query, scaffold=label['generic_scaffold'] or 'acyclic:' + key,
                         paired=bool(case['scans']), mixed_tail=case['mixed_tail'],
                         native_changed=case['orders']['native'] != original,
                         swapped_changed=case['orders']['swapped'] != original, **ranks))
    groups = {'all': rows, 'paired': [r for r in rows if r['paired']],
              'paired_mixed_tail': [r for r in rows if r['paired'] and r['mixed_tail']]}
    comparisons = (('native', 'original'), ('ce_off', 'original'), ('swapped', 'original'),
                   ('native', 'ce_off'), ('native', 'swapped'))
    metrics = {name: {f'{a}_vs_{b}': summary(group, a, b) for a, b in comparisons} if group else {}
               for name, group in groups.items()}
    target = out / f'{STEM}_rows.csv'
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / f'{STEM}_result.json',
         dict(status='scored', cases=CASES, prediction_seal_sha256=prediction_pin, prediction_ref=prediction_ref,
              label_seal_sha256=label_pin, rows_sha256=digest(target), support=seal['support'], metrics=metrics))


def build(out, candidate_dir, prediction_ref=None, prediction_seal=None):
    import re

    frontier = HERE.parent
    refs = HERE.parents[2] / 'data/references'
    common = run_path(str(frontier / 'virtual_np/build.py'))
    util = run_path(str(frontier / 'formula_fiddle/catalog_prior.py'))
    raw = candidate_dir.joinpath('e004_candidate_inputs.json').read_bytes()
    if sha256(raw).hexdigest() != C41_SHA:
        raise ValueError('The historical candidate archive differs from the prior seal')
    cands = {q: row['pc'] for q, row in json.loads(raw)['pubchem'].items()}
    if len(cands) != CASES or any(len(v) != 25 or len(set(v)) != 25 for v in cands.values()):
        raise ValueError('Unexpected C41 payload')
    encoded, pin = common['pack'](json.dumps(cands, sort_keys=True, separators=(',', ':')).encode())
    names = ('SLUG', 'BLIND', 'QUERY_SEAL', 'QUERY_SHA', 'C41_REF', 'C41_SHA', 'CASES', 'SCANS', 'PAIRS',
             'STEM', 'ARMS', 'LOSSES', 'SUGAR', 'POLICY')
    settings = {name: globals()[name] for name in names} | {'CANDIDATES': encoded, 'CANDIDATE_SHA': pin}
    code = [getsource(util[name]) for name in ('mounted', 'checked', 'digest', 'emit')]
    code += [getsource(fn) for fn in (read_pairs, evidence, reorder, predictions, support_inventory)]
    mounts = [BLIND]
    slug = SLUG
    if prediction_ref or prediction_seal:
        if not re.fullmatch(r'jiyujia/' + SLUG + r'/[1-9]\d*', prediction_ref or '') or not re.fullmatch(
                '[0-9a-f]{64}', prediction_seal or ''):
            raise ValueError('An exact prediction version and seal are required')
        label = json.loads((refs / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
        if label['scorer_status'] != 'COMPLETE' or label['label_seal']['query_sha256'] != QUERY_SHA:
            raise ValueError('Independent label seal did not verify')
        labels = (label['scorer'], label['result']['score_only_label_seal_sha256'], label['label_seal']['label_sha256'])
        mounts += [prediction_ref, labels[0]]
        slug += '-score'
        for path, wanted in (('virtual_np/c39_request_cache.py', 'identity_function'),
                             ('source_rank_fusion/npx_head_protection.py', 'summary')):
            import ast
            text = (frontier / path).read_text()
            definition = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == wanted)
            code.append(ast.get_source_segment(text, definition))
        code += [getsource(grade), f'grade({prediction_ref!r}, {prediction_seal!r}, {", ".join(map(repr, labels))})']
        artifacts = [f'{STEM}_result.json', f'{STEM}_rows.csv']
    else:
        code += [getsource(predict), 'predict()']
        artifacts = [f'{STEM}_predictions.json', f'{STEM}_seal.json']
    header = ('import csv,json,math,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n'
              'from base64 import b64decode\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n')
    program = '\n\n'.join((header, common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k}={v!r}' for k, v in settings.items()), *code)) + '\n'
    compile(program, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    meta = dict(id=f'jiyujia/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(program.encode()).hexdigest(),
                candidate_payload_sha256=pin, mounts=mounts, artifacts=artifacts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--candidate-dir', type=Path, default=Path('/private/tmp/enveda-e180-archive-check'))
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(cli.parse_args()))))
