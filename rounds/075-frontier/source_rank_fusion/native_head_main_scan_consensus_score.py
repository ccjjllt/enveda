"""Score frozen Main per-spectrum head choices on the independent validation partition."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parents[2] / 'data/references'
PREDICT_REF = 'jiyujia/enveda-075-native-head-main-scans/1'
SOURCE_REF = 'jiyujia/enveda-075-native-head-main-c41/1'
SOURCE_PIN = '21593fc771447d9b181daa54596da064edc0e5f3baf9aa6f4a18a641b66bd204'
ROSTER_PIN = '2c5bf13a1e60e61bff2f13ddd262874a2837b750208e9c12692f6592c29fa512'
LABEL_REF = 'jiyujia/enveda-075-native-head-labels-validation/1'
SLUG = 'enveda-075-native-head-main-scans-score'
ROLE_SEAL = 'native_head_partition_seal.json'
SEAL = 'native_head_main_scan_seal.json'
PREDICTIONS = 'native_head_main_scan_predictions.json'
RESULT = 'native_head_main_scan_result.json'
ROWS = 'native_head_main_scan_rows.csv'
ARMS = ('stock', 'aggregate', 'single_mean', 'replicated', 'wrong_replicated')
CASES, SCANS, HELD_CASES, HEAD, BUDGET = 512, 988, 256, 5, 25
PROFILES = {
    ('internal', 'enveda-180', 'timsTOF'): 128,
    ('external', 'gnps', 'Orbitrap'): 64,
    ('external', 'pluskal_ms2', 'Orbitrap'): 64,
}
FIELD_NAMES = ('stock', 'slots', 'eligible', 'n_spectra', 'n_energies', 'wrong_donor', 'library_guard')


def check_slate(mid, item, population, identify):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if not isinstance(item, dict) or any(name not in item for name in FIELD_NAMES):
        raise ValueError(f'Missing prediction fields at {mid}')
    stock = item['stock']
    swaps = item['slots']
    eligible = item['eligible']
    n_spectra, n_energies = item['n_spectra'], item['n_energies']
    donor = item['wrong_donor']
    guard = item['library_guard']
    if (not isinstance(stock, list) or not 1 <= len(stock) <= BUDGET
            or not all(isinstance(s, str) and s.strip() for s in stock) or len(set(stock)) != len(stock)
            or not isinstance(eligible, list) or not all(type(slot) is int and 1 <= slot < min(HEAD, len(stock))
                                                         for slot in eligible)
            or len(set(eligible)) != len(eligible) or not isinstance(swaps, dict) or set(swaps) != set(ARMS)
            or any(type(slot) is not int or (slot and slot not in eligible) for slot in swaps.values())
            or swaps['stock'] != 0 or type(guard) is not bool or (guard and any(swaps.values()))
            or type(n_spectra) is not int or type(n_energies) is not int or not 0 <= n_energies <= n_spectra <= 2
            or (n_spectra < 2 and any(swaps.values()))
            or (donor is not None and (not isinstance(donor, str) or donor == mid or donor not in population))
            or (swaps['wrong_replicated'] and donor is None)):
        raise ValueError(f'Invalid original slate, eligibility or protected swap at {mid}')

    identities = list(map(identify, stock))
    multiplicity = Counter(identities)
    if eligible:
        head_mol = Chem.MolFromSmiles(stock[0])
        if any(identities[slot] is None or multiplicity[identities[slot]] != 1 for slot in [0, *eligible]):
            raise ValueError(f'An eligible original slot lacks a unique official identity at {mid}')
        formula = CalcMolFormula(head_mol)
        for slot in eligible:
            if CalcMolFormula(Chem.MolFromSmiles(stock[slot])) != formula:
                raise ValueError(f'Eligible candidate leaves the incumbent formula at {mid}/{slot}')
    return identities


def summarize(rows, spectral_contrasts=False):
    if not rows:
        return dict(queries=0)
    comparisons = [('single_mean', 'aggregate'), ('replicated', 'aggregate'), ('replicated', 'single_mean')]
    if spectral_contrasts:
        comparisons.append(('replicated', 'wrong_replicated'))
    return dict(queries=len(rows), actions={arm: sum(bool(r[arm + '_slot']) for r in rows) for arm in ARMS},
                protected=sum(r['library_guard'] for r in rows),
                truth_in_top5=sum(0 < r['stock'] <= HEAD for r in rows),
                truth_in_top25=sum(0 < r['stock'] <= BUDGET for r in rows),
                metrics={arm: summary(rows, arm, 'stock') for arm in ARMS},
                contrasts={f'{arm}_vs_{baseline}': summary(rows, arm, baseline) for arm, baseline in comparisons})


def score(inputs, out, input_seal, partition):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if any(inputs.rglob('native_head_fit_labels.json')) or any(inputs.rglob('native_head_training_labels.json')):
        raise ValueError('Independent scoreboard may only mount the frozen validation labels')
    path = checked(mounted(inputs, SEAL, PREDICT_REF.split('/')[1]), input_seal)
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or (seal['cases'], seal['scans']) != (CASES, SCANS)
            or seal['competition_submission'] is not False or seal['labels_exported'] is not False
            or seal['source_ref'] != SOURCE_REF or seal['source_seal_sha256'] != SOURCE_PIN
            or seal['roster_sha256'] != ROSTER_PIN or partition['seal']['source_roster_sha256'] != ROSTER_PIN
            or seal['arms'] != list(ARMS)):
        raise ValueError('The frozen Main per-spectrum predictions disagree with the independent grading contract')
    predictions = json.loads(checked(path.with_name(PREDICTIONS), seal['prediction_sha256']).read_bytes())
    if len(predictions) != CASES or ids_hash(sorted(predictions)) != ROSTER_PIN:
        raise ValueError('The per-spectrum predictor did not preserve the exact anonymous Main roster')

    identify = identity_function()
    labels = role_labels(inputs, partition, 'validation', identify)
    truth = {mid: identify(item['truth_smiles']) for mid, item in labels.items()}
    profiles = Counter((item['split'], item['source'], item['instrument']) for item in labels.values())
    if (len(labels) != HELD_CASES or not labels.keys() <= predictions.keys() or profiles != PROFILES
            or len(set(truth.values())) != HELD_CASES
            or len({item['scaffold_component'] for item in labels.values()}) != HELD_CASES):
        raise ValueError('Validation truth populations, identities or scaffold components differ from the frozen split')

    keys = {mid: check_slate(mid, item, predictions, identify) for mid, item in predictions.items()}
    rows = []
    for mid, label in labels.items():
        item = predictions[mid]
        donor = item['wrong_donor']
        donor_validation = donor in labels
        if donor_validation and truth[mid] == truth[donor]:
            raise ValueError(f'A held wrong-spectrum donor shares the target official identity at {mid}')
        row = dict(molecule_id=mid, split=label['split'], source=label['source'], instrument=label['instrument'],
                   scaffold=label['scaffold_component'], candidates=len(keys[mid]), eligible=len(item['eligible']),
                   library_guard=item['library_guard'], n_spectra=item['n_spectra'], n_energies=item['n_energies'],
                   wrong_donor=donor, donor_in_validation=donor_validation)
        for arm in ARMS:
            slot = item['slots'][arm]
            slate = keys[mid].copy()
            if slot:
                slate[0], slate[slot] = slate[slot], slate[0]
            row[arm] = slate.index(truth[mid]) + 1 if truth[mid] in slate else 0
            row[arm + '_slot'] = slot
            if (0 < row[arm] <= HEAD) != (0 < row['stock'] <= HEAD) or bool(row[arm]) != bool(row['stock']):
                raise ValueError(f'Frozen head swap changed top-five membership or recall at {mid}/{arm}')
        rows.append(row)

    supported = [r for r in rows if not r['library_guard'] and r['eligible'] and r['n_spectra'] >= 2]
    matched = [r for r in supported if r['wrong_donor'] is not None]
    groups = {'all': summarize(rows), 'supported': summarize(supported),
              'supported_distinct_energy': summarize([r for r in supported if r['n_energies'] >= 2]),
              'matched_wrong': summarize(matched, spectral_contrasts=True),
              'matched_held_donor': summarize([r for r in matched if r['donor_in_validation']], spectral_contrasts=True)}
    for split, source, instrument in PROFILES:
        name = f'{split}/{source}/{instrument}'
        groups[name] = summarize([r for r in rows if (r['split'], r['source'], r['instrument'])
                                  == (split, source, instrument)])
        groups[name + '/matched_wrong'] = summarize(
            [r for r in matched if (r['split'], r['source'], r['instrument']) == (split, source, instrument)],
            spectral_contrasts=True)

    out.mkdir(parents=True, exist_ok=True)
    target = out / ROWS
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(status='scored', cases=len(rows), predictor_cases=CASES, predictor_scans=SCANS,
                  predict_ref=PREDICT_REF, prediction_seal_sha256=input_seal,
                  prediction_sha256=seal['prediction_sha256'], source_ref=SOURCE_REF, source_seal_sha256=SOURCE_PIN,
                  label_ref=partition['ref'], label_seal_sha256=partition['seal_sha256'], rows_sha256=digest(target),
                  metric_rdkit=rdBase.rdkitVersion, candidate_budget=BUDGET, new_model_requests=0,
                  competition_submission=False, arms=list(ARMS),
                  scope='Fixed Main branch slates before full v4 or PubChem/APEX fusion. '
                        'Exposure of the authored weights to official spectra remains unresolved.',
                  groups=groups)
    write_json(out / RESULT, result)
    print(json.dumps({k: v['queries'] for k, v in groups.items()}), flush=True)


def build(out, input_seal):
    if not re.fullmatch('[a-f0-9]{64}', input_seal):
        raise ValueError('Expected the exact predictor receipt SHA-256')
    labels = json.loads((REFERENCES / '075-native-head-training-label-split-2026-11-29.json').read_bytes())
    partition = labels['partitions']['validation']
    seal = partition['seal']
    if (labels['status'] != 'VERIFIED' or partition['ref'] != LABEL_REF or seal['status'] != 'sealed'
            or seal['scope'] != 'validation' or seal['cases'] != HELD_CASES or seal['source_roster_sha256'] != ROSTER_PIN):
        raise ValueError('Expected the exact verified independent validation partition')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = ('PREDICT_REF', 'SOURCE_REF', 'SOURCE_PIN', 'ROSTER_PIN', 'ROLE_SEAL', 'SEAL', 'PREDICTIONS',
                 'RESULT', 'ROWS', 'ARMS', 'CASES', 'SCANS', 'HELD_CASES', 'HEAD', 'BUDGET', 'PROFILES', 'FIELD_NAMES')
    runtime = '\n\n'.join((
        'import csv, json, subprocess, sys\nfrom collections import Counter, defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest, sha256\nfrom pathlib import Path\n'
        'inputs = Path("/kaggle/input")\nout = Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name} = {globals()[name]!r}' for name in constants),
        functions(HERE / 'los_e18057_fpnet_cache.py', ('digest', 'mounted', 'checked')),
        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function', 'write_json')),
        functions(HERE / 'native_head_listwise.py', ('ids_hash', 'role_labels')),
        functions(HERE / 'npx_head_protection.py', ('summary',)),
        functions(Path(__file__), ('check_slate', 'summarize', 'score')),
        f'score(inputs, out, {input_seal!r}, {partition!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    mounts = [PREDICT_REF, partition['ref']]
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=[common['WHEEL'] + '/1'], kernel_sources=mounts, model_sources=[],
                docker_image=common['IMAGE'])
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    meta_raw = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'kernel-metadata.json').write_bytes(meta_raw)
    return dict(ref=meta['id'] + '/1', mounts=mounts, runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(meta_raw).hexdigest(), outputs=[RESULT, ROWS])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input-seal', required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
