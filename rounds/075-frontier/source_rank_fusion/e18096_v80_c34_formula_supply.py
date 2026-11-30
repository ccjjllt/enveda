"""Compare current native v80 first-formula supply on the frozen E18096 spectra."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from los_e18057_fpnet_cache import checked as check_bytes, digest as file_digest, mounted as mount_native
from mb110_c34_distinct_coarse import write_json
import timstof_np_v2_e18096 as panel
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-e18096-v80-c34-formula-supply'
REF = f'{OWNER}/{SLUG}/1'
QUALIFIED = 'jiyujia/enveda-075-timstof-np-v2-e18096-qualify/1'
INPUT_SEAL = 'timstof_np_v2_e18096_qualification_seal.json'
INPUT_ROWS = 'timstof_np_v2_e18096_blind_inputs.json'
SEAL = 'e18096_v80_c34_formula_supply_seal.json'
OFFERS = 'e18096_v80_c34_formula_offers.json'
RESULT = 'e18096_v80_c34_formula_supply_grade.json'
DONOR_RESULT = 'e18096_v80_c34_native_donor_grade.json'
CASES, SCANS = 96, 241
SCOPE = (
    'E18096 held identity panel with recorded native timsTOF eV. Use the exact public v80 C34 models, '
    'neutral mass window and score calibration. Stock is the original C34 head before the added supply, '
    'not a terminal list. Compare an equal-size same-formula offer from the native coarse pool against '
    'an offer allowed outside the coarse pool within the original mass window. Reproduce the frozen '
    'historical C41 score separately. No simulator, held label in blind, or competition submission.'
)


def native_paths(inputs, pins):
    model = mounted(inputs, 'fpnet_0.pt', ASSET.split('/')[1], 'casmi26-v3-models').parent
    fold = checked(mounted(inputs, 'fpnet_fold0.pt', FOLD.split('/')[1]), CHECKPOINTS['fpnet_fold0.pt'])
    for name, pin in CHECKPOINTS.items():
        if name != 'fpnet_fold0.pt':
            checked(model / name, pin)
    for name, pin in pins['native_chemistry'].items():
        checked(model / 'code' / 'casmi' / name, pin)
    pool = checked(mounted(inputs, 'pool_meta.parquet', ASSET.split('/')[1], 'casmi26-v2-pool'), POOL_SHA).parent
    for bit_path in (pool / 'fp_bits.npy', fold.with_name('fp_bits.npy')):
        checked(bit_path, BIT_PIN)
    prior = checked(mounted(inputs, 'aligned_public_priors.py', POPULARITY.split('/')[1]), PRIOR_HELPER_SHA).parent
    tier = mounted(inputs, 'pc_smiles.npy', POPULARITY.split('/')[1], 'casmi26-pubchem-tier').parent
    if tier.parent != prior:
        raise ValueError('The native candidate and popularity stores no longer align')
    return model, fold, pool, prior, tier


def blind(inputs, out, pins, snippets, env):
    from math import isfinite
    from tempfile import TemporaryDirectory
    from time import monotonic

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import rdBase

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('e180_fresh_d3_panel.parquet')) \
            or any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('Expected the metric runtime with only anonymous E18096 acquisitions')
    qualification = checked(mounted(inputs, INPUT_SEAL, QUALIFIED.split('/')[1]), pins['qualification_seal'])
    source = json.loads(qualification.read_bytes())
    if (source['status'], source['stage'], source['no_labels'], source['competition_submission'],
            source['cases'], source['scans'], source['output_sha256']) != (
            'sealed', 'qualification', True, False, CASES, SCANS, pins['qualification_data']):
        raise ValueError('The qualified E18096 acquisition contract changed')
    data = json.loads(checked(qualification.with_name(INPUT_ROWS), pins['qualification_data']).read_bytes())
    groups = data['groups']
    needed = {'spectrum_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_ev',
              'ms2_mzs', 'ms2_normalized_intensities'}
    spectra = []
    for mid, rows in groups.items():
        for row in rows:
            if (set(row) != needed or row['adduct'] != '[M+H]+' or row['instrument_type'] != 'timsTOF'
                    or row['ionization_mode'] != 'positive' or row['collision_energy_ev'] not in ([20], [40], [60])
                    or not isfinite(row['precursor_mz']) or len(row['ms2_mzs']) < 4
                    or len(row['ms2_mzs']) != len(row['ms2_normalized_intensities'])):
                raise ValueError('An anonymous spectrum lacks its original measured acquisition information')
            spectra.append(dict(row, molecule_id=mid))
    if (len(groups) != CASES or len(spectra) != SCANS or len({r['spectrum_id'] for r in spectra}) != SCANS
            or set(groups) != data['cases'].keys()):
        raise ValueError('The prepared cohort differs from the locked E18096 study')
    model, fold, pool, prior, tier = native_paths(inputs, pins)
    with TemporaryDirectory(prefix='e18096-native-c34-', dir=out) as folder:
        work = Path(folder)
        query = work / 'test.parquet'
        pq.write_table(pa.Table.from_pylist(spectra), query, compression='zstd')
        for name, text in snippets.items():
            (work / name).write_text(text)
        runtime = dict(os.environ, CASMI_POP_DIR=str(prior), CASMI_FPNET_FOLD0=str(fold), PYTHONHASHSEED='0',
                       NUMBA_CACHE_DIR=str(work / 'numba'), **env)
        emitted = work / 'c34_with_first_formula.json'
        subprocess.run([sys.executable, str(work / 'pc_runner.py'), str(model / 'code'), str(model), str(pool),
                        str(tier), str(query), str(emitted), '4'], cwd=work, env=runtime, check=True, timeout=7200)
        output = json.loads(emitted.read_bytes())
        query_pin = digest(query)
    if output.keys() != groups.keys():
        raise ValueError('Native C34 output did not preserve the anonymous query population')
    result = {}
    for mid, entry in output.items():
        head, values, keys = (entry[key] for key in ('pc', 'pc_fz', 'pc_keys'))
        offer = entry['first_formula']
        if (not len(head) == len(values) == len(keys) == len(set(keys)) <= 25
                or not all(map(isfinite, values)) or not isfinite(entry['target'])
                or (head and offer is None) or (offer and len(offer['control']) != len(offer['expanded']))):
            raise ValueError('Native head, calibrations or equal candidate budgets failed')
        result[mid] = dict(stock=head, target=entry['target'], offer=offer)
    seal = dict(status='sealed', cases=CASES, scans=SCANS, no_labels=True, competition_submission=False,
                scope=SCOPE, native_input_sha256=query_pin, inputs=pins,
                output_sha256=write_json(out / OFFERS, result),
                equal_budget=sum(len(r['offer']['control']) for r in result.values() if r['offer']),
                expanded_scored=sum(r['offer']['outside_scored'] for r in result.values() if r['offer']),
                seconds=monotonic() - started)
    write_json(out / SEAL, seal)
    print(json.dumps(seal, allow_nan=False), flush=True)


def graft_tail(stock, donor, protected):
    existing = set(stock)
    missing = list(dict.fromkeys(key for key in donor if key not in existing))
    result = (stock[:protected] + missing + stock[protected:])[:len(stock)]
    if result[:protected] != stock[:protected] or len(result) != len(stock):
        raise ValueError('Donor graft changed the protected prefix or candidate budget')
    return result


def donor_report(rows):
    groups = {'all': rows, 'both_scaffold_disjoint': [row for row in rows if row['scaffold_disjoint']]}
    report = {}
    for name, selected in groups.items():
        if not selected:
            continue
        pairs = dict(C34_only=0, historical_C41_only=0, both=0, neither=0)
        for row in selected:
            h, n = bool(row['historical_rank']), bool(row['native_rank'])
            pair = {(False, True): 'C34_only', (True, False): 'historical_C41_only',
                    (True, True): 'both', (False, False): 'neither'}[h, n]
            pairs[pair] += 1
        report[name] = dict(cases=len(selected), membership=pairs,
                            historical_C41=summary(selected, 'historical_rank', 'historical_rank'),
                            native_C34=summary(selected, 'native_rank', 'native_rank'),
                            historical_keep20=summary(selected, 'historical_keep20', 'historical_rank'),
                            historical_keep5=summary(selected, 'historical_keep5', 'historical_rank'),
                            native_keep20=summary(selected, 'native_keep20', 'native_rank'))
    return report


def grade(prediction_pin, expected_inputs, compare_donor=False):
    source = mounted(REF.split('/')[1], SEAL)
    seal = checked(source, prediction_pin)
    if (seal['status'], seal['no_labels'], seal['competition_submission'], seal['cases'], seal['scans'], seal['inputs']) != (
            'sealed', True, False, CASES, SCANS, expected_inputs):
        raise ValueError('The sealed offers use a different native candidate or cohort contract')
    prediction = checked(source.with_name(OFFERS), seal['output_sha256'])
    groups, old, truth, audit = load_partition(include_provenance=True)
    if not prediction.keys() == truth.keys() == groups.keys() or sum(map(len, groups.values())) != SCANS:
        raise ValueError('The blind prediction roster differs from the independently qualified sources')
    identify = identity_function()
    rows = []
    for mid, label in truth.items():
        target, first = label['identity'], label['first_formula']
        row = prediction[mid]
        stock = [identify(smiles) for smiles in row['stock']]
        offer = row['offer']
        if None in stock:
            raise ValueError('A native stock identity is not normalizable')
        status = {arm: False for arm in ('control', 'expanded')}
        if offer:
            if len(offer['control']) != len(offer['expanded']):
                raise ValueError('Paired offer sizes differ')
            for arm in status:
                found = [identify(x[0]) for x in offer[arm]]
                if (None in found or len(set(found)) != len(found) or set(found) & set(stock)
                        or any(i[0] != x[2] for i, x in zip(found, offer[arm], strict=True))):
                    raise ValueError('The detached metric did not reproduce the normalized new offers')
                status[arm] = target in found
        current_rank = next((i for i, k in enumerate(stock, 1) if k == target), 0)
        historical = [identify(smiles) for smiles in old[mid]['c41']]
        original_rank = next((i for i, key in enumerate(historical, 1) if key == target), 0)
        if original_rank != label['expected_rank']:
            raise ValueError('Historical C41 did not reproduce its same-roster ranks')
        measured = dict(native_rank=current_rank, historical_rank=original_rank,
                        formula_equal=bool(offer and offer['formula'] == first),
                        scaffold_disjoint=label['prior_scaffold_disjoint'] and label['train_scaffold_disjoint'], **status)
        if compare_donor:
            for key, base, donor, keep in (('historical_keep20', historical, stock, 20),
                                           ('historical_keep5', historical, stock, 5),
                                           ('native_keep20', stock, historical, 20)):
                slate = graft_tail(base, donor, keep)
                measured[key] = next((i for i, identity in enumerate(slate, 1) if identity == target), 0)
            measured.update(molecule_id=mid, scaffold=label['scaffold'] or mid)
        rows.append(measured)

    def summarize(items):
        n = len(items)
        result = dict(cases=n, unchanged_first_formula=sum(row['formula_equal'] for row in items),
                      stock_top25=sum(row['native_rank'] > 0 for row in items),
                      stock_mrr25=sum(1 / row['native_rank'] for row in items if row['native_rank']) / n if n else None)
        for arm in ('control', 'expanded'):
            result[f'{arm}_new_native'] = sum(not row['native_rank'] and row[arm] for row in items)
            result[f'{arm}_new_both_lists'] = sum(not row['native_rank'] and not row['historical_rank'] and row[arm]
                                                 for row in items)
        result['expanded_only_native_misses'] = sum(not row['native_rank'] and row['expanded'] and not row['control']
                                                    for row in items)
        result['control_only_native_misses'] = sum(not row['native_rank'] and row['control'] and not row['expanded']
                                                   for row in items)
        return result

    outcome = dict(status='scored', competition_submission=False, prediction_ref=REF,
                   prediction_seal_sha256=prediction_pin, coverage_only=True, audit=audit,
                   historical_c41_stock=audit['original_c41'], candidate_budget=seal['equal_budget'],
                   all96=summarize(rows), both_scaffold_disjoint=summarize([r for r in rows if r['scaffold_disjoint']]))
    if compare_donor:
        outcome.update(scope='Paired conditional comparison of the exact standalone v80 C34 and historical C41 lists. '
                             'The primary donor inserts previously absent C34 identities into the last five historical '
                             'C41 slots, preserving original donation order, candidate budget and historical first 20. '
                             'There are no new structures, spectrum scores, or terminal competition predictions.',
                       groups=donor_report(rows))
        outcome['coverage_only'] = False
    emit(out / (DONOR_RESULT if compare_donor else RESULT), outcome)
    print(json.dumps({k: outcome[k] for k in ('status', 'candidate_budget', 'all96', 'both_scaffold_disjoint')}), flush=True)


def native_contract(path):
    settings = json.loads((REFERENCES / '075-mb110-v80-first-formula-supply-2026-11-30.json').read_bytes())
    raw, meta = (path / 'run.py').read_bytes(), (path / 'kernel-metadata.json').read_bytes()
    if (sha256(raw).hexdigest(), sha256(meta).hexdigest()) != (settings['runtime_sha256'], settings['metadata_sha256']):
        raise ValueError('Expected the exact admitted MassBank v80 first-formula package')
    tree = ast.parse(raw)
    origin = tree.body[-1].value
    pins, _, snippets, env = map(ast.literal_eval, origin.args[2:])
    assets = ('ASSET', 'FOLD', 'POPULARITY', 'PRIOR_HELPER_SHA', 'POOL_SHA', 'CHECKPOINTS', 'BIT_PIN')
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in assets}
    if set(constants) != set(assets):
        raise ValueError('Missing exact v80 C34 assets')
    return pins['native_chemistry'], constants, snippets, env, json.loads(meta)


def build(stage, output, native_package, pin=None):
    prior = json.loads((REFERENCES / '075-timstof-np-v2-e18096-2026-11-30.json').read_bytes())
    chemistry, constants, snippets, env, metadata = native_contract(native_package)
    released = prior['qualification_seal']
    if prior['qualification_ref'] != QUALIFIED or prior['qualification_kernel_status'] != 'COMPLETE' \
            or released['cases'] != CASES or released['scans'] != SCANS:
        raise ValueError('Expected the complete E18096 qualification receipt')
    pins = dict(qualification_ref=QUALIFIED, qualification_seal=prior['qualification_seal_sha256'],
                qualification_data=released['output_sha256'], native_chemistry=chemistry)
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants.update({k: globals()[k] for k in ('REF', 'QUALIFIED', 'INPUT_SEAL', 'INPUT_ROWS', 'SEAL', 'OFFERS',
                                               'RESULT', 'CASES', 'SCANS', 'SCOPE')})
    if stage == 'blind':
        methods = [getsource(fn) for fn in (file_digest, mount_native, check_bytes, write_json, native_paths, blind)]
        body = f'blind(inputs,out,{pins!r},{snippets!r},{env!r})'
        name, mounts, datasets, files = SLUG, [QUALIFIED], metadata['dataset_sources'], [SEAL, OFFERS]
    else:
        if not pin or len(pin) != 64 or set(pin) - set('0123456789abcdef'):
            raise ValueError('Supply an exact native prediction seal')
        keys = ('PANEL', 'C41', 'PRIOR', 'FOLDS', 'COMPACT', 'PINS', 'SCAN_COLUMNS')
        constants.update({k: getattr(panel, k) for k in keys})
        methods = [functions(FRONTIER / 'formula_fiddle/catalog_prior.py', ('checked', 'mounted', 'digest', 'emit', 'hill')),
                   functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                   'from rdkit import Chem\nfrom rdkit.Chem.Scaffolds import MurckoScaffold\n'
                   'from rdkit.Chem.MolStandardize import rdMolStandardize\nTAUT=rdMolStandardize.TautomerEnumerator()',
                   functions(FRONTIER / 'e180_holdout/select.py', ('generic_mol', 'generic_scaffold', 'describe')),
                   functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(panel.load_partition),
                   getsource(graft_tail), getsource(donor_report), getsource(grade)]
        compare_donor = stage == 'donor'
        constants['DONOR_RESULT'] = DONOR_RESULT
        body = f'grade({pin!r},{pins!r},compare_donor={compare_donor!r})'
        name = 'enveda-075-e18096-v80-c34-native-donor' if compare_donor else SLUG + '-score'
        mounts = [REF, panel.PANEL, panel.C41, panel.PRIOR]
        datasets = [common['WHEEL'] + '/1', panel.FOLDS, panel.COMPACT]
        files = [DONOR_RESULT if compare_donor else RESULT]
    header = ('from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
              'from hashlib import file_digest,sha256\nfrom math import isfinite\nfrom pathlib import Path\n'
              'import json,os,re,subprocess,sys\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")\n'
              'for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"): os.environ[key]="1"')
    text = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()),
                          *methods, body)) + '\n'
    compile(text, name, 'exec')
    meta = dict(id=f'{OWNER}/{name}', title=name, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], dataset_sources=datasets,
                kernel_sources=mounts, docker_image=metadata['docker_image'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.py').write_text(text)
    (output / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f"{meta['id']}/1", inputs=mounts, outputs=files, pins=pins,
                runtime_sha256=sha256(text.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade', 'donor'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native-package', type=Path, required=True)
    parser.add_argument('--pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
