"""Blind transfer of the frozen measured-pair kernel to Main C41's actual first two ranks."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import cr1_official_train_inventory as inventory
import native_objective_main_transfer as panel
import native_reciprocal_kernel as kernel
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-native-reciprocal-kernel-main'
REF = f'{OWNER}/{SLUG}/1'
SEAL = 'native_reciprocal_kernel_main_seal.json'
PREDICTIONS = 'native_reciprocal_kernel_main_predictions.json'
RESULT = 'native_reciprocal_kernel_main_result.json'
ROWS = 'native_reciprocal_kernel_main_rows.csv'
ROLE_SEAL = 'native_head_partition_seal.json'
VIEWS = ('real', 'wrong', 'zero')
ARMS = {'endpoint_primary': ('endpoint', .02), 'endpoint_positive': ('endpoint', 0.),
        'reciprocal_fixed': ('reciprocal', .02), 'shuffled_fixed': ('shuffled_alignment', .02)}
POLICY = ('Freeze the Main C41 candidate slate and its original <.825 library protection. Swap only slots 1 and 2 '
          'when both are unique official identities with the same neutral formula and an unchanged Morgan R2/1024 '
          'representation. Apply the measured-pair interaction kernel to the mean spectrum representation across scans. '
          'Endpoint margin >.02 is primary. Freeze >0, reciprocal and shuffled alignment sensitivity arms. Use recipient '
          'precursors for strictly matched wrong scans. No truth or fit parameters are derived from Main. '
          'Main omits APEX, PubChem fusion and later v4 stages.')


def head_state(stock, similarity, identify, describe):
    if similarity is None or not isfinite(similarity) or similarity >= STRONG:
        return 'protected', None
    if len(stock) < 2:
        return 'short_slate', None
    keys = list(map(identify, stock))
    if any(k is None or keys.count(k) != 1 for k in keys[:2]):
        return 'nonunique_head', None
    entries = tuple(map(describe, stock[:2]))
    if any(entry is None for entry in entries):
        return 'unscoreable_head', None
    if entries[0][3] != entries[1][3]:
        return 'different_formula', entries
    return 'eligible', entries


def mean_spectrum(recipient, donor=None):
    import numpy as np
    from scipy.sparse import csr_matrix

    peaks = recipient if donor is None else donor
    tokens, weights = zip(*(binned(scan, precursor=target['precursor_mz'])
                            for target, scan in zip(recipient, peaks, strict=True)), strict=True)
    ids, weights = np.asarray(tokens), np.asarray(weights)
    r, c = np.nonzero(ids)
    matrix = csr_matrix((weights[r, c], (r, ids[r, c] - 1)), shape=(len(ids), 2 * BINS), dtype=np.float64)
    norm = np.sqrt(matrix.multiply(matrix).sum(axis=1).A1)
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError('Unexpected empty or nonfinite measured spectrum')
    average = matrix.multiply(1 / norm[:, None]).sum(axis=0) / len(ids)
    return csr_matrix(average)


def structure_difference(entries):
    import numpy as np
    from rdkit import DataStructs

    # Positive margin means that the original second candidate outranks the original first.
    bits = [np.unpackbits(np.frombuffer(DataStructs.BitVectToBinaryText(entry[-1]), dtype=np.uint8),
                          bitorder='little').astype(np.float64) for entry in entries]
    if any(len(row) != FINGERPRINT or not row.any() for row in bits):
        raise ValueError('The candidate fingerprint width or nonempty support changed')
    first, second = (row / np.linalg.norm(row) for row in bits)
    return second - first


def apply_kernel(physical, differences, weights):
    import numpy as np
    from scipy.sparse import csr_matrix

    n = len(weights['delta'])
    train = csr_matrix((weights['data'], weights['indices'], weights['indptr']), shape=(2 * n, 2 * BINS))
    original_overlap = (physical @ train.T).toarray()
    structure_overlap = differences @ weights['delta'].T
    odd = np.stack((structure_overlap, -structure_overlap), axis=-1).reshape(len(differences), 2 * n)
    interaction = ((original_overlap[:, ::2] - original_overlap[:, 1::2]) / 2) * structure_overlap
    return dict(endpoint=(original_overlap * odd) @ weights['endpoint'],
                reciprocal=interaction @ weights['reciprocal'],
                shuffled_alignment=interaction @ weights['shuffled_alignment'])


def fit_weights(inputs, pins):
    path = mounted(inputs, FIT_MANIFEST, pins['fit_ref'].split('/')[1])
    fit = pinned_json(path, pins['fit_sha256'])
    if fit != pins['fit'] or fit['scope'] != 'fit_only' or fit['status'] != 'sealed' or fit['competition_submission'] is not False:
        raise ValueError('The mounted fit-only kernel manifest changed')
    path = checked(path.with_name(FIT_WEIGHTS), fit['weights']['sha256'])
    if path.stat().st_size != fit['weights']['bytes']:
        raise ValueError('Kernel weight byte count changed')
    return path


def predict(inputs, out, pins):
    import numpy as np
    from rdkit import RDLogger
    from scipy.sparse import csr_matrix, vstack

    if any(any(inputs.rglob(name)) for name in (*LABEL_FILES, ROLE_SEAL, CONTROL_ROWS)):
        raise ValueError('Blind prediction may not mount Main answer-bearing artifacts')
    RDLogger.DisableLog('rdApp.*')
    native, native_rows_pin = read_main(inputs, pins)
    scans, metadata = read_spectra(inputs, pins['blind'])
    if native.keys() != scans.keys() or native_rows_pin != pins['main_rows_sha256']:
        raise ValueError('Candidate slates or measured query population do not match the exact Main seal')
    donors = matching_donors(metadata)
    identify, describe = identity_function(), nature()
    entries, spectra, structures, wire = {}, [], [], []
    for mid, item in sorted(native.items()):
        stock, candidates = item['main'], item['candidates']
        if (not isinstance(stock, list) or len(stock) > BUDGET or len(set(stock)) != len(stock)
                or [candidate['smiles'] for candidate in candidates] != stock):
            raise ValueError(f'The original candidate order is malformed at {mid}')
        donor = donors.get(mid)
        state, chemistry = head_state(stock, item['library_similarity'], identify, describe)
        if chemistry is not None and any(c['formula'] != d[3] for c, d in zip(candidates[:2], chemistry, strict=True)):
            raise ValueError(f'Original C41 head formula disagreement at {mid}')
        entry = dict(stock=stock, head_state=state, library_similarity=item['library_similarity'],
                     metadata=metadata[mid], donor=donor, margins=dict.fromkeys(VIEWS))
        entries[mid] = entry
        if state != 'eligible':
            continue
        delta = structure_difference(chemistry)
        views = {'real': mean_spectrum(scans[mid]), 'zero': csr_matrix((1, 2 * BINS), dtype=np.float64)}
        if donor:
            views['wrong'] = mean_spectrum(scans[mid], scans[donor['id']])
        for view, matrix in views.items():
            spectra.append(matrix)
            structures.append(delta)
            wire.append((mid, view))
    model = fit_weights(inputs, pins)
    if wire:
        with np.load(model, allow_pickle=False) as weights:
            scores = apply_kernel(vstack(spectra, format='csr'), np.asarray(structures), weights)
        if any(not np.isfinite(a).all() for a in scores.values()):
            raise ValueError('Nonfinite transfer margin')
        for i, (mid, view) in enumerate(wire):
            margins = {arm: float(values[i]) for arm, values in scores.items()}
            if view == 'zero' and any(margins.values()):
                raise ValueError('A spectrum-independent score survived the empty control')
            entries[mid]['margins'][view] = margins
    out.mkdir(parents=True, exist_ok=True)
    prediction_pin = write_json(out / PREDICTIONS, entries)
    write_json(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, inputs=pins, policy=POLICY,
                               prediction_sha256=prediction_pin, arms=ARMS, no_labels=True, competition_submission=False,
                               device='CPU', paired_donors=len(donors), head_states=Counter(r['head_state'] for r in entries.values())))


def case_report(rows):
    report = dict(cases=len(rows), head_states=Counter(r['head_state'] for r in rows),
                  truth_head_or_second=sum(r['stock'] in (1, 2) for r in rows), metrics={}, paired={})
    if not rows:
        return report
    paired = [r for r in rows if r['mechanism_paired']]
    report['stock'] = summary(rows, 'stock', 'stock')
    report['mechanism_paired_cases'] = len(paired)
    for key in ARMS:
        real, wrong, zero = (f'{key}_{v}' for v in VIEWS)
        report['metrics'][key] = dict(real=summary(rows, real, 'stock'), zero=summary(rows, zero, 'stock'),
                                      actions=sum(r[f'{real}_swap'] for r in rows))
        if paired:
            report['paired'][key] = dict(real=summary(paired, real, 'stock'), wrong=summary(paired, wrong, 'stock'),
                                         contrast=summary(paired, real, wrong))
    return report


def grade(inputs, out, pins, prediction_pin, partition, control):
    import csv
    from rdkit import RDLogger

    prohibited = (*LABEL_FILES[:2], MAIN_ROWS, FIT_MANIFEST, FIT_WEIGHTS, BLIND_SEAL)
    if any(any(inputs.rglob(name)) for name in prohibited):
        raise ValueError('Scoring accepts only frozen predictions, validation labels and past validation grades')
    path = mounted(inputs, SEAL, SLUG)
    seal = pinned_json(path, prediction_pin)
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (CASES, SCANS) or seal['inputs'] != pins
            or seal['no_labels'] is not True or seal['competition_submission'] is not False or seal['policy'] != POLICY
            or seal['arms'] != {k: list(v) for k, v in ARMS.items()} or seal['device'] != 'CPU'):
        raise ValueError('The blind Main head policy or verifiable inputs changed')
    data = pinned_json(path.with_name(PREDICTIONS), seal['prediction_sha256'])
    scan_meta = {mid: row['metadata'] for mid, row in data.items()}
    blind = pins['blind']['seal']
    ids = [r['id'] for spectra in scan_meta.values() for r in spectra]
    indexed = (f'{mid}/{r["id"]}' for mid, rows in sorted(scan_meta.items()) for r in sorted(rows, key=lambda r: r['id']))
    if (len(data) != CASES or len(ids) != SCANS or len(set(ids)) != SCANS
            or ids_hash(sorted(data)) != blind['roster_sha256'] or ids_hash(indexed) != blind['scans_sha256']):
        raise ValueError('Frozen predictions do not cover all measured input scans')
    donors = matching_donors(scan_meta)
    if len(donors) != seal['paired_donors'] or any(row['donor'] != donors.get(mid) for mid, row in data.items()):
        raise ValueError('Blind wrong-spectrum donor decisions do not replay')
    baseline = mounted(inputs, CONTROL_ROWS, control['ref'].split('/')[1])
    with checked(baseline, control['rows_sha256']).open(newline='') as stream:
        known = {r['molecule_id']: r for r in csv.DictReader(stream)}
    RDLogger.DisableLog('rdApp.*')
    identify, describe = identity_function(), nature()
    labels = role_labels(inputs, partition, 'validation', identify)
    if (known.keys() != labels.keys()
            or Counter((r['split'], r['source'], r['instrument']) for r in labels.values()) != PROFILES):
        raise ValueError('Independent validation populations changed')
    rows, groups = [], defaultdict(list)
    for mid, label in labels.items():
        case, control_row = data[mid], known[mid]
        stock, margins = case['stock'], case['margins']
        state, _ = head_state(stock, case['library_similarity'], identify, describe)
        expected = {'real', 'zero'} if state == 'eligible' else set()
        if expected and mid in donors:
            expected.add('wrong')
        if (len(stock) > BUDGET or len(set(stock)) != len(stock) or state != case['head_state']
                or set(margins) != set(VIEWS) or {v for v, value in margins.items() if value is not None} != expected
                or any(set(margins[v]) != set(MEMBERS) or any(not isfinite(x) for x in margins[v].values()) for v in expected)
                or ('zero' in expected and any(margins['zero'].values()))):
            raise ValueError(f'Frozen candidate eligibility or control is invalid at {mid}')
        truth = identify(label['truth_smiles'])
        rank = next((i for i, literal in enumerate(stock, 1) if identify(literal) == truth), 0)
        profile = (label['split'], label['source'], label['instrument'])
        if (rank != int(control_row['stock']) or profile != tuple(control_row[k] for k in ('split', 'source', 'instrument'))
                or label['scaffold_component'] != control_row['scaffold'] or len(case['metadata']) != int(control_row['scans'])
                or {r['instrument'] for r in case['metadata']} != {profile[2]}):
            raise ValueError(f'The stock outcome differs from the already sealed validation grade at {mid}')
        row = dict(molecule_id=mid, split=profile[0], source=profile[1], instrument=profile[2],
                   scaffold=label['scaffold_component'], stock=rank, head_state=state,
                   mechanism_paired=state == 'eligible' and 'wrong' in expected,
                   donor=donors.get(mid, {}).get('id'))
        for arm, (member, threshold) in ARMS.items():
            for view, values in margins.items():
                margin = values[member] if values is not None else None
                swap = margin is not None and margin > threshold
                row[f'{arm}_{view}'] = 3 - rank if swap and rank in (1, 2) else rank
                row[f'{arm}_{view}_swap'] = swap
                row[f'{arm}_{view}_margin'] = margin
        rows.append(row)
        groups[profile].append(row)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / ROWS
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / RESULT, dict(status='scored', cases=len(rows), prediction_ref=REF,
                                 prediction_seal_sha256=prediction_pin, label_ref=partition['ref'],
                                 label_seal_sha256=partition['seal_sha256'], stock_score_ref=control['ref'],
                                 rows_sha256=digest(csv_path), competition_submission=False, policy=POLICY,
                                 all=case_report(rows), eligible=case_report([r for r in rows if r['head_state'] == 'eligible']),
                                 groups={'/'.join(k): case_report(v) for k, v in sorted(groups.items())}))


def configuration():
    def receipt(stem):
        return json.loads((REFERENCES / f'075-{stem}-2026-11-29.json').read_bytes())

    roster = receipt('native-head-training-roster')
    split = receipt('native-head-training-label-split')
    main = receipt('native-head-main-listwise')
    fit = receipt('native-reciprocal-kernel')
    preparation = receipt('native-reciprocal-assignment')
    control = receipt('native-objective-main-transfer')
    train = preparation['data']['train']
    blind, labels = (roster['verified'][key] for key in ('blind', 'labels'))
    partition = split['partitions']['validation']
    protected = dict(ref=labels['ref'], seal_sha256=labels['seal_sha256'], roster_sha256=blind['seal']['roster_sha256'])
    fit_train = {k: train[k] for k in ('ref', 'sha256')}
    if (any(r['status'] != 'VERIFIED' for r in (roster, split, main, fit, control))
            or main['native_ref'] != panel.MAIN_REF or fit['ref'] != f'{OWNER}/{kernel.FIT_SLUG}/1'
            or fit['fit']['train'] != fit_train or train['seal']['protected_head'] != protected
            or train['seal']['isolation']['protected_head_components'] != panel.CASES
            or train['seal']['reciprocal_pairs'] != 665 or partition['seal']['source_roster_sha256'] != protected['roster_sha256']):
        raise ValueError('Exact Main C41, fit-only kernel and 512-identity/scaffold isolation are required')
    pins = dict(main_ref=main['native_ref'], main_sha256=main['native_seal_sha256'],
                main_rows_sha256=main['native_seal']['artifacts'][panel.MAIN_ROWS], blind=blind, fit_ref=fit['ref'],
                fit_sha256=fit['fit_sha256'], fit=fit['fit'], protected_head=protected)
    return pins, partition, dict(ref=control['score_ref'], rows_sha256=control['result']['rows_sha256'])


def build(role, out, prediction_seal):
    scoring = role == 'score'
    if (scoring and not re.fullmatch('[a-f0-9]{64}', prediction_seal or '')) or (not scoring and prediction_seal is not None):
        raise ValueError('Supply the sealed prediction digest only for scoring')
    pins, partition, control = configuration()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    values = {key: globals()[key] for key in ('SLUG', 'REF', 'SEAL', 'PREDICTIONS', 'RESULT', 'ROWS', 'ROLE_SEAL', 'VIEWS', 'ARMS', 'POLICY')}
    values.update({k: getattr(panel, k) for k in ('MAIN_REF', 'MAIN_SEAL', 'MAIN_ROWS', 'BLIND_SEAL', 'LABEL_FILES',
                                                   'CASES', 'SCANS', 'BUDGET', 'PROFILES', 'MATCH_PPM', 'STRONG')})
    values.update({k: getattr(kernel.paired.base, k) for k in ('BINS', 'BIN_WIDTH', 'PEAKS', 'FINGERPRINT')})
    values.update(PILOT=inventory.PILOT, MEMBERS=kernel.ARMS, FIT_MANIFEST=kernel.MANIFEST,
                  FIT_WEIGHTS=kernel.WEIGHTS, CONTROL_ROWS=panel.ROWS)
    shared = [panel.pinned_json, panel.matching_donors, head_state]
    if scoring:
        slug, mounts, outputs = SLUG + '-score', [REF, partition['ref'], control['ref']], [RESULT, ROWS]
        helper = functions(HERE / 'npx_head_protection.py', ('summary',))
        specific = [case_report, grade]
        call = f'grade(inputs, out, {pins!r}, {prediction_seal!r}, {partition!r}, {control!r})'
    else:
        slug, mounts, outputs = SLUG, [pins['main_ref'], pins['blind']['ref'], pins['fit_ref']], [SEAL, PREDICTIONS]
        helper = getsource(kernel.paired.base.binned)
        specific = [panel.read_main, panel.energy_key, panel.read_spectra, mean_spectrum, structure_difference,
                    apply_kernel, fit_weights, predict]
        call = f'predict(inputs, out, {pins!r})'
    runtime = '\n\n'.join((
        'import json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom math import isfinite\n'
        'from pathlib import Path\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in values.items()),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE / 'native_head_listwise.py', ('ids_hash', 'role_labels') if scoring else ('ids_hash',)),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        getsource(inventory.nature), helper, *(getsource(f) for f in shared + specific), call,
    )) + '\n'
    compile(runtime, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=kernel.paired.base.IMAGE)
    raw = (json.dumps(metadata, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=metadata['id'] + '/1', mounts=mounts, outputs=outputs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('predict', 'score'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(cli.parse_args()))))
