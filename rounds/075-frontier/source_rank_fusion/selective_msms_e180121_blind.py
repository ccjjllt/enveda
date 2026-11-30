"""Verify author assets and replay fixed E180121 candidates through Selective-MSMS."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-select-msms-e180121'
STEM = 'selective_msms_e180121'
PREDICTIONS = STEM + '_predictions.json'
SEAL = STEM + '_prediction_seal.json'
RESULT = STEM + '_result.json'
ROWS = STEM + '_rows.csv'
PAIRED = 112
TYPES = ('real', 'wrong', 'zero')
STRATEGIES = ('protected', 'raw', 'head_unanimous')
POLICY = (
    'Stage fixed literal C41 candidates and first neutral C34 formula from their exact prior archives. '
    'Native scores are mean cosine between published Morgan fingerprints and five separately computed '
    'author sigmoid fingerprint predictions, with scores averaged across all observed recipient scans. '
    'Matched wrong spectra substitute only the fragment arrays from the existing 112 close-mass same-adduct '
    'and same-measured-eV donor acquisitions, using the recipient precursor and preserving scan counts. '
    'Zero control uses author input shape and its precursor row with zero fragment rows. '
    'Primary permutes only first-formula C41 slots at positions 2-5 and retains the original first candidate. '
    'Raw all-25 ordering is a standalone diagnosis. A separate nondeployment head diagnosis swaps only '
    'the original first candidate and one same-formula position 2-5 if all five checkpoints independently '
    'choose the same challenger and strictly beat the eligible same-formula incumbent. '
    'Apply identical rules to native, matched wrong and zero arms. Labels are only for separate grading.'
)


def worker(folder, request_path, output_path):
    import numpy as np
    import torch
    from matchms import Spectrum
    from massspecgym.data.transforms import MolFingerprinter

    sys.path.insert(0, str(unpack_source(folder)))
    from ms_uq.core import similarity_matrix
    from ms_uq.inference.predictor import head_probs_fn
    from ms_uq.models.registry import get_model_class
    from ms_uq.utils.helper_functions import make_spec_transform

    torch.set_num_threads(2)
    transform = make_spec_transform(architecture='transformer')
    fingerprinter = MolFingerprinter(fp_size=4096, radius=2)
    predict = head_probs_fn('loss.fp_pred_head', torch.sigmoid)
    cases = json.loads(request_path.read_bytes())
    if len(cases) != CASES or sum(len(c['real']) for c in cases.values()) != SCANS:
        raise ValueError('Changed measured scan geometry at author worker boundary')
    tokens, token_index = [], {}

    def spec_index(row):
        key = (row['id'], row['precursor'])
        if key not in token_index:
            mz, intensity = np.asarray(row['mz'], dtype=float), np.asarray(row['intensity'], dtype=float)
            if (mz.ndim != 1 or mz.shape != intensity.shape or len(mz) < 4
                    or not np.isfinite(mz).all() or not np.isfinite(intensity).all()
                    or (mz <= 0).any() or (intensity < 0).any() or intensity.max() <= 0):
                raise ValueError('Invalid native measured fragment arrays')
            order = np.argsort(mz, kind='stable')
            raw = Spectrum(mz=mz[order], intensities=intensity[order],
                           metadata={'precursor_mz': row['precursor']})
            token = transform(raw).float()
            if (tuple(token.shape) != (129, 2) or not torch.isfinite(token).all()
                    or not torch.any(token[1:, 0] > 0)):
                raise ValueError('Author tokenization has no usable fragments')
            token_index[key] = len(tokens)
            tokens.append(token)
        return token_index[key]

    pool, indexes, scores = {}, {}, {}
    for q, case in cases.items():
        pool[q] = torch.as_tensor(np.stack([fingerprinter(s) for s in case['stock']]), dtype=torch.float32)
        if tuple(pool[q].shape) != (BUDGET, 4096) or not torch.all(pool[q].sum(dim=1) > 0):
            raise ValueError('Incomplete author candidate fingerprints')
        indexes[q] = {mode: [spec_index(row) for row in case[mode]] for mode in ('real', 'wrong')}
        scores[q] = {mode: [] if indexes[q].get(mode, [True]) else None for mode in TYPES}
    source_count = len(tokens)
    # DepthCharge adds a learned global token. The author encoder discards the precursor row itself.
    zero = tokens[0].clone()
    zero[1:].zero_()
    tokens.append(zero)
    batch = torch.stack(tokens)
    states, cls = {}, get_model_class('transformer')
    with torch.inference_mode():
        for name in MEMBERS:
            model = cls.load_from_checkpoint(folder / 'checkpoints' / name, map_location='cpu',
                                             strict=True, mc_dropout_eval=False).eval()
            states[name] = len(model.state_dict())
            result = torch.cat([predict(model, {'spec': part}) for part in batch.split(24)])
            if (tuple(result.shape) != (source_count + 1, 4096) or not torch.isfinite(result).all()
                    or torch.equal(result[0], result[-1])):
                raise ValueError(f'Nonfinite or spectrum-invariant author predictions at {name}')
            for q, arms in indexes.items():
                for mode, positions in (('real', arms['real']), ('wrong', arms['wrong']),
                                        ('zero', [source_count])):
                    if positions:
                        sim = similarity_matrix(result[positions], pool[q], metric='cosine').mean(dim=0)
                        if tuple(sim.shape) != (BUDGET,) or not torch.isfinite(sim).all():
                            raise ValueError(f'Invalid author cosine slate at {name}/{q}/{mode}')
                        scores[q][mode].append(sim.tolist())
            del model
    output_path.write_text(json.dumps(dict(scores=scores, tensor_state_keys=states, torch=torch.__version__,
                                           measured_tokenizations=source_count, zero_tokenizations=1,
                                           members=list(MEMBERS)), sort_keys=True, allow_nan=False))


def orders(scores, same_formula, paired):
    from math import isfinite

    original = list(range(BUDGET))
    if (set(scores) != set(TYPES) or same_formula != sorted(set(same_formula))
            or not set(same_formula) <= set(original) or (scores['wrong'] is not None) != paired
            or scores['real'] is None or scores['zero'] is None):
        raise ValueError('Sealed Selective-MSMS support differs from the frozen roster')
    eligible = [i for i in same_formula if 0 < i < 5]
    result = {'c41': original}
    for mode, matrix in scores.items():
        raw, protected, head = original.copy(), original.copy(), original.copy()
        if matrix is not None:
            if (len(matrix) != len(MEMBERS) or any(len(v) != BUDGET or not all(
                    type(x) in (float, int) and isfinite(x) and -1.00001 <= x <= 1.00001 for x in v) for v in matrix)):
                raise ValueError('An author checkpoint did not score all fixed candidates')
            mean = [sum(v) / len(MEMBERS) for v in zip(*matrix, strict=True)]
            raw = sorted(original, key=lambda i: (-mean[i], i))
            for slot, proposed in zip(eligible, sorted(eligible, key=lambda i: (-mean[i], i)), strict=True):
                protected[slot] = proposed
            if 0 in same_formula and eligible:
                proposed = [min(eligible, key=lambda i: (-v[i], i)) for v in matrix]
                best = proposed[0]
                if len(set(proposed)) == 1 and all(v[best] > v[0] for v in matrix):
                    head[0], head[best] = head[best], head[0]
        result.update({f'{mode}_protected': protected, f'{mode}_raw': raw, f'{mode}_head_unanimous': head})
    return result


def verified_assets(folder, pins):
    import tarfile

    receipt = mounted(pins['assets_ref'].split('/')[1], ASSET_SEAL)
    seal = checked(receipt, pins['assets_seal'])
    if (seal['status'] != 'verified' or seal['source_commit'] != AUTHOR_COMMIT
            or seal['model'] != 'ensemble_transformer_formula' or seal['source_license'] != 'MIT'
            or seal['release_license'] != 'CC-BY-4.0' or seal['source']['sha256'] != SOURCE_SHA
            or seal['loaded_experimental_labels'] is not False or seal['competition_submission'] is not False
            or set(seal['members']) != set(MEMBERS) or set(seal['smoke']['members']) != set(MEMBERS)
            or seal['smoke']['device'] != 'cpu' or seal['smoke']['torch'] != '2.3.0+cpu'):
        raise ValueError('Unexpected verified author Selective-MSMS asset manifest')
    for name in (ASSET_TAR, WHEEL_TAR, PYTHON_ARCHIVE):
        path = receipt.with_name(name)
        if file_info(path) != seal['outputs'][name]:
            raise ValueError(f'Changed sealed archive {name}')
        with tarfile.open(path) as bundle:
            bundle.extractall(folder, filter='data')
    if file_info(folder / 'source.zip') != seal['source']:
        raise ValueError('The extracted source archive changed')
    for name, (_, size, _, pin) in MEMBERS.items():
        expected = dict(bytes=size, sha256=pin)
        if seal['members'][name] != expected or file_info(folder / 'checkpoints' / name) != expected:
            raise ValueError(f'Changed author checkpoint {name}')
    wheels = folder / 'wheelhouse'
    if {item.name: file_info(item) for item in sorted(wheels.glob('*.whl'))} != seal['wheels']:
        raise ValueError('The offline wheelhouse differs from the CPU smoke environment')
    return seal


def predict(out, pins):
    if list(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('The blind scorer must not mount labels')
    scans, donors, slate = geometry()
    request = request_rows(scans, donors, slate)
    with tempfile.TemporaryDirectory(prefix='selective-msms-e180121-') as scratch:
        folder = Path(scratch)
        author = verified_assets(folder, pins)
        python = folder / 'python/bin/python3.11'
        env = dict(os.environ, PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='2',
                   MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        subprocess.run([str(python), '-m', 'pip', 'install', '--no-index', '--find-links',
                        str(folder / 'wheelhouse'), *AUTHOR_REQUIREMENTS], env=env, check=True, timeout=600)
        req, response, script = (folder / p for p in ('requests.json', 'response.json', 'worker.py'))
        emit(req, request)
        script.write_text(WORKER_PROGRAM)
        subprocess.run([str(python), str(script), str(folder), str(req), str(response)], env=env,
                       check=True, timeout=3600)
        reply = json.loads(response.read_bytes())
    indexed = reply.pop('scores')
    if (indexed.keys() != request.keys() or reply['torch'] != '2.3.0+cpu' or reply['members'] != list(MEMBERS)
            or not SCANS <= reply['measured_tokenizations'] <= SCANS * 2
            or reply['zero_tokenizations'] != 1 or reply['tensor_state_keys'] != {
                name: author['smoke']['members'][name]['tensor_state_keys'] for name in MEMBERS}):
        raise ValueError('The execution did not reproduce the five verified author members')
    predictions = {}
    for q, frozen in request.items():
        aligned = orders(indexed[q], frozen['slots'], q in donors)
        predictions[q] = dict(stock=frozen['stock'], formula=frozen['formula'], slots=frozen['slots'],
                              scan_ids=[row['id'] for row in frozen['real']],
                              donor_scan_ids=[row['id'] for row in frozen['wrong']], donor=donors.get(q),
                              scores=indexed[q], orders=aligned)
    prediction_sha = emit(out / PREDICTIONS, predictions)
    emit(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, paired_donors=PAIRED,
                          query_sha256=QUERY, c41_sha256=C41, c34_sha256=C34, budget=BUDGET,
                          prediction_sha256=prediction_sha, inputs=pins, no_labels=True,
                          competition_submission=False, author_member_count=len(MEMBERS), policy=POLICY,
                          execution=reply))
    print(json.dumps(dict(status='sealed', cases=CASES, scans=SCANS, paired=PAIRED,
                          prediction_sha256=prediction_sha)), flush=True)


def group_report(rows):
    metrics = {f'{mode}_{method}': summary(
        rows if mode != 'wrong' else [r for r in rows if r['donor']], f'{mode}_{method}', 'c41')
        for mode in TYPES for method in STRATEGIES if mode != 'wrong' or any(r['donor'] for r in rows)}
    paired = [r for r in rows if r['donor']]
    contrast = {f'real_{method}_vs_{against}': summary(
        paired if against == 'wrong' else rows, f'real_{method}', f'{against}_{method}')
        for against in ('wrong', 'zero') for method in STRATEGIES if against != 'wrong' or paired}
    return dict(cases=len(rows), paired=len(paired), metrics=metrics, contrasts=contrast)


def grade(out, ref, pin, pins, labels):
    from c39_request_cache import identity_function

    seal_path = mounted(ref.split('/')[1], SEAL)
    seal = checked(seal_path, pin)
    if (seal['status'], seal['cases'], seal['scans'], seal['paired_donors'], seal['budget'],
            seal['query_sha256'], seal['c41_sha256'], seal['c34_sha256'], seal['inputs'], seal['policy'],
            seal['no_labels'], seal['competition_submission'], seal['author_member_count']) != (
            'sealed', CASES, SCANS, PAIRED, BUDGET, QUERY, C41, C34, pins, POLICY, True, False, len(MEMBERS)):
        raise ValueError('Unexpected independently frozen Selective-MSMS predictions')
    frozen = checked(seal_path.with_name(PREDICTIONS), seal['prediction_sha256'])
    label_path = mounted(labels['ref'].split('/')[1], 'e180121_score_only_labels_seal.json')
    label_seal = checked(label_path, labels['seal'])
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', CASES, QUERY, labels['table']):
        raise ValueError('The score-only labels changed')
    truth = checked(label_path.with_name('e180121_score_only_labels.json'), labels['table'])
    scans, donors, slate = geometry()
    request = request_rows(scans, donors, slate)
    if not truth.keys() == frozen.keys() == request.keys() == CONTROL.keys():
        raise ValueError('Sealed candidate, model and label keys differ')
    identify, rows = identity_function(), []
    for q, item in sorted(frozen.items()):
        case, label = request[q], truth[q]
        key, atoms = label['official_identity']
        expected = key, tuple(tuple(atom) for atom in atoms)
        if (identify(label['smiles']) != expected or not label['identity_disjoint']
                or case['stock'] != item['stock'] or case['formula'] != item['formula']
                or case['slots'] != item['slots'] or donors.get(q) != item['donor']
                or [s['id'] for s in case['real']] != item['scan_ids']
                or [s['id'] for s in case['wrong']] != item['donor_scan_ids']):
            raise ValueError(f'Frozen candidate or measured-spectrum bindings changed at {q}')
        replay = orders(item['scores'], item['slots'], q in donors)
        if replay != item['orders']:
            raise ValueError(f'Sealed Selective-MSMS scores do not replay at {q}')
        ids = list(map(identify, item['stock']))
        ranks = {arm: next((rank for rank, i in enumerate(v, 1) if ids[i] == expected), 0)
                 for arm, v in replay.items()}
        donor = donors[q]['id'] if q in donors else None
        scaffold = label['generic_scaffold']
        shared = bool(donor and scaffold and scaffold == truth[donor]['generic_scaffold'])
        row = dict(molecule_id=q, scaffold=scaffold or 'acyclic:' + key,
                   scaffold_disjoint=label['scaffold_disjoint'], scans=len(item['scan_ids']), donor=donor,
                   donor_same_scaffold=shared, eligible_tail=sum(0 < i < 5 for i in item['slots']),
                   real_head_swapped=replay['real_head_unanimous'][0] != 0,
                   wrong_head_swapped=replay['wrong_head_unanimous'][0] != 0,
                   zero_head_swapped=replay['zero_head_unanimous'][0] != 0, **ranks)
        if (row['c41'], row['scaffold'], row['scaffold_disjoint'], row['scans'], donor, shared) != CONTROL[q]:
            raise ValueError(f'Historical independently scored C41 or donor identity changed at {q}')
        rows.append(row)
    groups = dict(all=rows, paired=[r for r in rows if r['donor']],
                  paired_distinct_scaffold=[r for r in rows if r['donor'] and not r['donor_same_scaffold']],
                  cross_panel_scaffold_disjoint=[r for r in rows if r['scaffold_disjoint']],
                  tail_supported=[r for r in rows if r['eligible_tail'] >= 2])
    target = out / ROWS
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(status='scored', cases=CASES, prediction_ref=ref, prediction_seal_sha256=pin,
                            rows_sha256=digest(target), label_seal_sha256=labels['seal'],
                            author_assets=pins, original_c41_control_sha256=CONTROL_PIN,
                            panels={name: group_report(subset) for name, subset in groups.items() if subset},
                            scope='Candidate-controlled E180121 diagnostic. The 115-case cross-panel '
                                  'scaffold flag covers WHUF/NP234, and checkpoint training exposure is unresolved.'))


def build(out, assets_ref, assets_seal, prediction_ref=None, prediction_seal=None,
          candidate_dir=Path('/private/tmp/enveda-e180-archive-check')):
    from base64 import b64encode
    import zlib

    def accepted(ref, slug, seal):
        return re.fullmatch(rf'{OWNER}/{slug}/[1-9]\d*', ref or '') and re.fullmatch(r'[0-9a-f]{64}', seal or '')

    if not accepted(assets_ref, 'enveda-075-select-msms-assets', assets_seal):
        raise ValueError('Require a verified version-specific author asset reference and manifest hash')
    if (prediction_ref or prediction_seal) and not accepted(prediction_ref, SLUG, prediction_seal):
        raise ValueError('Require the independently sealed exact prediction version')
    sys.path[:0] = [str(FRONTIER / p) for p in ('formula_fiddle', 'source_rank_fusion', 'ultrams')]
    import catalog_e180121_pubchem as prior
    import cr1_e180121 as pairs
    from e180121_score import stock_control
    from real_trace_build import functions

    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    reuse = run_path(str(FRONTIER / 'metgenx/external_blind.py'))
    author = run_path(str(HERE / 'selective_msms_author_assets.py'))
    c34 = prior.checked(candidate_dir / 'pc_lists.json', prior.C34)
    c41 = prior.checked(candidate_dir / 'e004_candidate_inputs.json', prior.C41)['pubchem']
    if (c34.keys() != c41.keys() or len(c34) != prior.CASES
            or any(len(row['pc']) != prior.BUDGET or not all(isinstance(s, str) and s for s in row['pc'])
                   for table in (c34, c41) for row in table.values())):
        raise ValueError('The exact C34/C41 candidate-only roster changed')
    raw = json.dumps([{q: row['pc'] for q, row in table.items()} for table in (c34, c41)],
                     sort_keys=True, separators=(',', ':')).encode()
    pins = dict(assets_ref=assets_ref, assets_seal=assets_seal, spectra=prior.BLIND,
                candidate_archive=prior.BASE, candidate_payload_sha256=sha256(raw).hexdigest())
    const = {name: getattr(prior, name) for name in ('BLIND', 'BASE', 'MANIFEST', 'QUERY', 'SCANS', 'CASES',
                                                     'ENERGY_COUNTS', 'C34', 'C41', 'BUDGET', 'ION')}
    const.update({name: globals()[name] for name in (
        'STEM', 'PREDICTIONS', 'SEAL', 'RESULT', 'ROWS', 'PAIRED', 'TYPES', 'STRATEGIES', 'POLICY')})
    const.update(CANDIDATE_PIN=pins['candidate_payload_sha256'], CANDIDATE_PAYLOAD=b64encode(
        zlib.compress(raw, level=9)).decode(), MATCH_DA=pairs.MATCH_DA, MEMBERS=author['MEMBERS'])
    identity = ('from collections import Counter\nfrom functools import lru_cache\n'
                + functions(FRONTIER / 'virtual_np/c39_request_cache.py', ['identity_function']))
    parts = [getsource(getattr(prior, name)) for name in ('checked', 'digest', 'emit', 'hill', 'mounted', 'blind_query')]
    parts += [getsource(pairs.read_scans), getsource(pairs.matching_donors)]
    parts += [getsource(reuse[name]) for name in ('geometry', 'first_formula_slots', 'request_rows')]
    parts.append(getsource(orders))
    if prediction_ref:
        label = json.loads((REFERENCES / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
        if label['scorer_status'] != 'COMPLETE' or label['label_seal']['query_sha256'] != prior.QUERY:
            raise ValueError('Score-only labels do not match the frozen anonymous query seal')
        labels = dict(ref=label['scorer'], seal=label['result']['score_only_label_seal_sha256'],
                      table=label['label_seal']['label_sha256'])
        const['CONTROL'], const['CONTROL_PIN'] = stock_control()
        parts += [functions(HERE / 'npx_head_protection.py', ['summary']), getsource(group_report), getsource(grade)]
        mounts, slug = [prediction_ref, prior.BLIND, labels['ref']], SLUG + '-score'
        call = f'grade(out, {prediction_ref!r}, {prediction_seal!r}, {pins!r}, {labels!r})'
        artifacts = [RESULT, ROWS]
    else:
        worker_program = '\n\n'.join((
            'import json,sys,zipfile\nfrom pathlib import Path',
            '\n'.join(f'{name}={const[name]!r}' for name in ('MEMBERS', 'CASES', 'SCANS', 'BUDGET', 'TYPES')),
            getsource(author['unpack_source']), getsource(worker),
            'worker(*(Path(arg) for arg in sys.argv[1:]))',
        ))
        compile(worker_program, f'{SLUG}-author-worker', 'exec')
        const.update({name: author[name] for name in ('SOURCE_SHA', 'ASSET_TAR', 'WHEEL_TAR', 'PYTHON_ARCHIVE')})
        const.update(AUTHOR_REQUIREMENTS=author['REQS'], ASSET_SEAL=author['SEAL'],
                     AUTHOR_COMMIT=author['COMMIT'], WORKER_PROGRAM=worker_program)
        parts += [getsource(author[name]) for name in ('file_info', 'sha256_stream')]
        parts += [getsource(verified_assets), getsource(predict)]
        mounts, slug, call = [assets_ref, prior.BLIND], SLUG, f'predict(out, {pins!r})'
        artifacts = [PREDICTIONS, SEAL]
    header = ('import csv,json,os,re,subprocess,sys,tempfile,zlib\nfrom base64 import b64decode\n'
              'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import sha256\nfrom pathlib import Path\n'
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n")
    launch = f"""with tempfile.TemporaryDirectory(prefix='selective-metric-') as folder:
    (Path(folder)/'c39_request_cache.py').write_text({identity!r})
    sys.path.insert(0,folder)
    {call}
"""
    program = '\n\n'.join([header, common['METRIC_BOOTSTRAP'],
                            '\n'.join(f'{key}={value!r}' for key, value in const.items()), *parts, launch])
    compile(program, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(ref=meta['id'], runtime_sha256=sha256(program.encode()).hexdigest(), mounts=mounts,
                candidate_payload_sha256=pins['candidate_payload_sha256'], artifacts=artifacts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--assets-ref', required=True)
    cli.add_argument('--assets-seal', required=True)
    cli.add_argument('--prediction-ref')
    cli.add_argument('--prediction-seal')
    cli.add_argument('--candidate-dir', type=Path, default=Path('/private/tmp/enveda-e180-archive-check'))
    print(json.dumps(build(**vars(cli.parse_args()))))
