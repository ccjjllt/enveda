"""Test the frozen E180121 agreement rule on independent MassBank acquisitions."""

import argparse
from base64 import b64encode
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from zlib import compress

import e180121_glacier_diagnostic_peaks as diagnostics
import e180121_iceberg21_known_ce as iceberg
import exclusive_agreement_external_scope as scope
import mb110_v80_deep_c34_score as stock
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE, REFS, OWNER = scope.HERE, scope.REFS, scope.OWNER
SLUG = 'enveda-075-mb110-exclusive-model-agreement'
SEAL, POSITIONS, GRADE = 'mb110_agreement_seal.json', 'mb110_agreement_positions.json', 'mb110_agreement_grade.json'
ARCHIVE = stock.BASE_REF
POLICY = (
    'Same-model agreement on the independent MassBank110 terminal v80. Keep APEX source isolation and the '
    'original finite library score below 0.825. Use only protonated positive LC-ESI-QTOF with two or more '
    'original scalar eV values, same device and precursor agreement at 10 ppm. Use released QTOF model '
    'families and the unchanged two-energy diagnostic thresholds and exact same-formula terminal slots 2–5. '
    'Require identical nonzero nominations. Controls are +0.073 Da shift and measured wrong spectra at '
    'the exact device and CE within 10 Da, recipient precursor retained and peak counts matched. '
    'No truth is mounted during inference and no competition submission.'
)


def archived():
    value = {name: decompress(b64decode(raw)) for name, raw in RELAY.items()}
    if any(sha256(raw).hexdigest() != ARCHIVE_FILES[name] for name, raw in value.items()):
        raise ValueError('Different MassBank terminal or guard bytes')
    seal = json.loads(value['mb110_koushik_seal.json'])
    provenance = json.loads(value['final_top5_c41_provenance.json'])
    apex = json.loads(value['apex_extlib_audit.json'])
    stock = original_slates(value['koushik_stock.csv'])
    if ((seal['status'], seal['queries'], seal['queries_sha256'], seal['hashes']['koushik_stock.csv'],
         seal['native']['provenance_sha256']) != ('sealed', 110, QUERY['query'], ARCHIVE_FILES['koushik_stock.csv'],
                                                 ARCHIVE_FILES['final_top5_c41_provenance.json'])
            or (apex['status'], sorted(apex['sources']), apex['molecules']) != (
                'excluded by source', ['gnps', 'massbank'], 110)
            or stock.keys() != provenance['library'].keys()):
        raise ValueError('Different source-held v80 acquisition and library commitment')
    return stock, provenance['library']


def measured():
    import pyarrow.parquet as pq

    path = file_for(inputs, QUERY['ref'], QUERY['seal'])
    seal = json.loads(read_bytes_checked(path, QUERY['seal_sha256']))
    if (seal['cases'], seal['scans'], seal['labels_exported'], seal['competition_submission']) != (
            110, 170, False, False):
        raise ValueError('Original MB110 anonymous acquisition seal changed')
    rows = pq.read_table(BytesIO(read_bytes_checked(path.with_name('test.parquet'), QUERY['query']))).to_pylist()
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda row: (row['molecule_id'], row['spectrum_id'])):
        if (row['adduct'], str(row['ionization_mode']).casefold(), str(row['instrument_type']).casefold()) != (
                ION, 'positive', 'lc-esi-qtof'):
            continue
        ev = exact_ev(row)
        mass = row['precursor_mz']
        if ev is not None and mass is not None and isfinite(mass) and mass > 0:
            groups[row['molecule_id']].append(row)
    if len(rows) != 170 or len(groups) != 20 or sum(map(len, groups.values())) != 80:
        raise ValueError('The original explicit eV eligibility census did not reproduce')
    for mid, group in groups.items():
        masses = [row['precursor_mz'] for row in group]
        if ({row['collision_energy_ev'][0] for row in group} != {5., 30., 55., 80.}
                or max(masses) - min(masses) > min(masses) * 1e-5):
            raise ValueError('A measured energy profile or precursor group changed')
    return groups


def blind():
    start = monotonic()
    stock, library = archived()
    groups = measured()
    eligible, counts = {}, Counter()
    with TemporaryDirectory(prefix='mb110-glacier-') as tmp:
        model, predictor, gl_rdkit, gl_torch = load_model(Path(tmp))
        if model.instr_token({'instrument': 'QTOF'}) != INSTRUMENT:
            raise ValueError('The released QTOF token changed')
        for mid, entries in sorted(groups.items()):
            value, slate = library[mid], stock[mid]
            if not isinstance(value, (float, int)) or not isfinite(value) or value >= .825:
                counts['protected_library'] += 1
                continue
            composition = formula(slate[0])
            slots = {i: literal for i, literal in enumerate(slate[:5]) if composition and formula(literal) == composition
                     and model.smiles_ok(literal)[0]}
            if 0 not in slots or len(slots) < 2:
                counts['no_same_formula_model_pair'] += 1
                continue
            eligible[mid] = entries, slots
        gl_requests = {(literal, ION, INSTRUMENT, row['collision_energy_ev'][0])
                       for entries, slots in eligible.values() for row in entries for literal in slots.values()}
        gl_out = prediction_jobs(model, predictor, gl_requests)
    requests = sorted({(literal, row['precursor_mz'], row['collision_energy_ev'][0]) for entries, slots in eligible.values()
                       for row in entries for literal in slots.values()})
    ice_out, ice_runtime = {}, None
    if requests:
        with TemporaryDirectory(prefix='mb110-iceberg-') as tmp:
            ice_out, ice_runtime = native_predictions(Path(tmp), requests)
    donors = scan_donors(groups)
    choices = {}
    for mid, (entries, slots) in eligible.items():
        values = {(literal, ION, INSTRUMENT, row['collision_energy_ev'][0]):
                  ice_out[literal, row['precursor_mz'], row['collision_energy_ev'][0]]
                  for row in entries for literal in slots.values()}
        glacier, gl_count, gl_donors = evaluate(entries, slots, gl_out, donors)
        iceberg, ice_count, ice_donors = evaluate(entries, slots, values, donors)
        same_donors = len(ice_donors) >= 2 and ice_donors == gl_donors
        choices[mid] = dict(slots=list(slots), energies=min(ice_count, gl_count), donors=ice_donors if same_donors else [],
                            decisions={})
        counts['both_scoreable'] += min(ice_count, gl_count) >= 2
        counts['paired'] += same_donors
        for view in VIEWS:
            same_slot = glacier[view]['exclusive'] == iceberg[view]['exclusive']
            slot = glacier[view]['exclusive'] if same_slot and (same_donors or not view.startswith('paired')) else 0
            choices[mid]['decisions'][view] = slot
            counts[view] += bool(slot)
    pin = emit(out / POSITIONS, choices)
    report = dict(status='sealed', policy=POLICY, positions_sha256=pin, labels_mounted=False,
                  individual_literals_exported=False, competition_submission=False, archive=ARCHIVE,
                  stock_sha256=ARCHIVE_FILES['koushik_stock.csv'], query=QUERY, cases=len(stock),
                  measured_multienergy_cases=len(groups), eligible=len(eligible), counts=dict(counts),
                  gl_requests=len(gl_requests), ice_requests=len(requests), weights_sha256=WEIGHTS,
                  ice_asset_sha256=ASSET['seal'], gl_runtime=(gl_rdkit, gl_torch), ice_runtime=ice_runtime,
                  seconds=round(monotonic() - start, 3))
    emit(out / SEAL, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def describe(smiles):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    core = MurckoScaffold.GetScaffoldForMol(rdMolStandardize.TautomerEnumerator().Canonicalize(mol))
    scaffold = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else None
    return None, None, None, scaffold


def grade(pin, ref):
    report_path = file_for(inputs, ref, SEAL)
    seal = json.loads(read_bytes_checked(report_path, pin))
    if ((seal['status'], seal['labels_mounted'], seal['competition_submission'], seal['stock_sha256'],
         seal['policy'], seal['query'], seal['cases'], seal['measured_multienergy_cases']) !=
            ('sealed', False, False, ARCHIVE_FILES['koushik_stock.csv'], POLICY, QUERY, 110, 20)):
        raise ValueError('Blind positions use a different archive or rule')
    positions = json.loads(read_bytes_checked(report_path.with_name(POSITIONS), seal['positions_sha256']))
    stock, _ = archived()
    labels = label_data(file_for(inputs, LABEL_REF, 'labels.parquet').parent, read_bytes=read_bytes_checked)
    identify = identity_function()
    truth = {row['molecule_id']: dict(identity=identify(row['truth_smiles']), scaffold=row['scaffold']) for row in labels}
    ids = set(stock)
    if ids != truth.keys() or not positions.keys() <= ids or len(positions) != seal['eligible']:
        raise ValueError('Different independent truth or eligible roster')
    groups = {'all': ids, 'explicit_multienergy': set(measured())}
    exposed, scaffolds, record = roster_exposure(truth, identify)
    groups['released_identity_disjoint'] = {mid for mid in ids if truth[mid]['identity'] not in exposed}
    groups['released_scaffold_and_identity_disjoint'] = {
        mid for mid in groups['released_identity_disjoint']
        if truth[mid]['scaffold'] and truth[mid]['scaffold'] not in scaffolds}
    groups['released_scaffold_and_identity_disjoint_multienergy'] = (
        groups['explicit_multienergy'] & groups['released_scaffold_and_identity_disjoint'])
    ranks = {mid: next((i for i, literal in enumerate(slate, 1) if identify(literal) == truth[mid]['identity']), 0)
             for mid, slate in stock.items()}
    if any(ranks[mid] != BASE_RANK[mid] for mid in ids):
        raise ValueError('Original independent MassBank terminal ranks differ')
    paired, rows = set(), {}
    for mid in sorted(ids):
        before, case = ranks[mid], positions.get(mid)
        if case and len(case['donors']) >= 2 and all(truth[other]['identity'] != truth[mid]['identity']
                                                    for other, _ in case['donors']):
            paired.add(mid)
        row = dict(molecule_id=mid, scaffold=truth[mid]['scaffold'] or mid, stock=before, actions={})
        for view in VIEWS:
            slot = case['decisions'][view] if case else 0
            if slot and (slot not in case['slots'] or not 0 < slot < min(5, len(stock[mid]))
                         or formula(stock[mid][slot]) != formula(stock[mid][0])):
                raise ValueError('A decision exceeds the original head budget')
            row[view] = slot + 1 if slot and before == 1 else 1 if slot and before == slot + 1 else before
            row['actions'][view] = bool(slot)
        rows[mid] = row
    result = {}
    for group, members in groups.items():
        selected, controls = [rows[mid] for mid in sorted(members)], [rows[mid] for mid in sorted(members & paired)]
        result[group] = dict(cases=len(members), eligible=len(members & positions.keys()), paired=len(controls),
                             scoreable_same_formula_2_to_5=sum(ranks[mid] > 1 and ranks[mid] - 1 in positions[mid]['slots']
                                 for mid in members & positions.keys()))
        if selected:
            result[group]['metrics'] = {view: aggregate(selected, view, 'stock') for view in ('real', 'shift')}
            result[group]['comparisons'] = {'real_vs_shift': aggregate(selected, 'real', 'shift')}
        if controls:
            result[group]['metrics'].update({view: aggregate(controls, view, 'stock')
                                             for view in ('paired_real', 'paired_wrong')})
            result[group]['comparisons']['paired_real_vs_wrong'] = aggregate(controls, 'paired_real', 'paired_wrong')
    summary = dict(status='scored', blind_ref=ref, blind_sha256=pin, groups=result, stock_rank_parity=len(ranks),
                   roster=dict(**ROSTER, **record, checkpoint_specific=False), individual_rows_exported=False,
                   competition_submission=False)
    emit(out / GRADE, summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


def build(stage, out, relay_dir, blind_pin):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    query = scope.frozen()['mb110']
    archive = json.loads((REFS / '075-mb110-v80-c43-restore-blind-2026-11-30.json').read_bytes())['result']['config']['archive']
    pins = {name: archive['files'][name] for name in ('apex_extlib_audit.json', 'final_top5_c41_provenance.json')}
    pins.update({'koushik_stock.csv': stock.BASE_STOCK_PIN, 'mb110_koushik_seal.json': archive['seal']})
    if archive['query'] != query['query']:
        raise ValueError('The MassBank archive and acquisition payload hashes differ')
    payload = {name: (relay_dir / name).read_bytes() for name in pins}
    if any(sha256(content).hexdigest() != pins[name] for name, content in payload.items()):
        raise ValueError('Require exact anonymous archive bytes from the original owner')
    constants = dict(ARCHIVE=ARCHIVE, ARCHIVE_FILES=pins, RELAY={k: b64encode(compress(v)).decode()
                      for k, v in payload.items()}, QUERY=query, SEAL=SEAL, POSITIONS=POSITIONS, GRADE=GRADE, POLICY=POLICY,
                     VIEWS=iceberg.VIEWS, ION=iceberg.ION, INSTRUMENT=iceberg.INSTRUMENT)
    imports = ('import csv,json,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
               'from base64 import b64decode\nfrom zlib import decompress\nfrom functools import lru_cache\n'
               'from hashlib import sha256\nfrom io import BytesIO,StringIO\nfrom math import fsum,isclose,isfinite\n'
               'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic\n'
               'import numpy as np\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    content = [imports, functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')),
               'read_bytes_checked=checked', functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('digest', 'emit')),
               *map(getsource, (scope.exact_ev, iceberg.held.split.e180_head.formula, archived, measured))]
    mounts = [query['ref']]
    if stage == 'blind':
        key = diagnostics.glacier
        asset, runtime = (json.loads(path.read_bytes()) for path in (iceberg.ASSET_RECEIPT, REFS / '075-iceberg21-cpu-runtime-2026-12-01.json'))
        seal, environment = asset['result'], runtime['result']
        if ((asset['status'], asset['kaggle_status'], runtime['status'], runtime['kaggle_status']) != (
                'VERIFIED_ASSET_SEAL', 'COMPLETE', 'VERIFIED_RUNTIME_SEAL', 'COMPLETE')
                or environment['source_asset_seal_sha256'] != asset['aggregate_sha256']
                or environment['smoke']['checkpoint_weights_only'] is not True):
            raise ValueError('Need exact official ICEBERG 2.1 sealed assets')
        constants.update(OBJECTIVES=diagnostics.OBJECTIVES, WEIGHTS=key.WEIGHTS, RUNNER=key.RUNNER,
                         **{name: getattr(iceberg, name) for name in ('ASSET_SEAL', 'RUNTIME_SEAL', 'GEN', 'INTEN', 'SOURCE_ZIP')},
                         ASSET=dict(ref=asset['ref'], seal=asset['aggregate_sha256'], commit=seal['source']['commit'],
                                    source_pin=seal['source']['sha256'], checkpoints=seal['checkpoints']),
                         RUNTIME=dict(ref=runtime['ref'], seal=runtime['aggregate_sha256'], python=environment['python'],
                                      wheelhouse=environment['wheelhouse'], torch=environment['smoke']['versions']['torch'],
                                      rdkit=environment['smoke']['versions']['rdkit'],
                                      allowed_checkpoint_metadata=environment['smoke']['allowed_checkpoint_metadata']),
                         FORWARD_CODE=getsource(iceberg.author_forward) + '\n\nimport sys\nauthor_forward(*sys.argv[1:])\n')
        content.extend((functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('mounted',)),
                        functions(HERE.parent / 'formula_fiddle/catalog_glacier_rank.py', ('load_model', 'clean_peaks', 'cosine')),
                        functions(HERE.parent / 'formula_fiddle/catalog_np234_glacier.py', ('prediction_jobs',)),
                        *map(getsource, (diagnostics.peak_matches, diagnostics.exclusive_signal, diagnostics.limit_peaks,
                                        diagnostics.scan_donors, diagnostics.evaluate, iceberg.file_sha256,
                                        iceberg.native_predictions, blind))))
        mounts.extend((asset['ref'], runtime['ref']))
        slug, image, datasets, outputs, entry = SLUG, key.GL_IMAGE, [key.GLACIER, key.WHEELS], [SEAL, POSITIONS], 'blind()'
    else:
        if not blind_pin or len(blind_pin) != 64:
            raise ValueError('Require the exact completed blind seal hash')
        roster = json.loads(iceberg.ROSTER_RECEIPT.read_bytes())
        if (roster['source_status'], roster['source_receipt']['license']) != ('COMPLETE', 'MIT'):
            raise ValueError('Require the author released known-eV exposure proxy')
        c = roster['source_receipt']
        constants.update(LABEL_REF=stock.LABEL_REF, LABEL_PIN=stock.LABEL_PIN, QUERIES_PIN=stock.QUERIES_PIN,
                         SOURCES=stock.SOURCES, CASES=stock.CASES, BASE_RANK={mid: row[0] for mid, row in stock.frozen_control().items()},
                         ROSTER=dict(ref=roster['source'], sha256=c['sha256'], revision=c['publisher_revision'],
                                     filters='MSG release train/validation simulation challenge, known eV'))
        content.extend((common['METRIC_BOOTSTRAP'], 'def mounted(inputs, ref, name):\n    return file_for(inputs, ref, name)\n'
                        'def checked(path, pin):\n    read_bytes_checked(path, pin)\n    return path',
                        functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                        functions(HERE / 'npx_head_protection.py', ('summary',)),
                        *map(getsource, (stock.label_data, describe, iceberg.roster_exposure, iceberg.aggregate, grade))))
        ref = f'{OWNER}/{SLUG}/1'
        mounts.extend((ref, stock.LABEL_REF, roster['source']))
        slug, image, datasets, outputs, entry = SLUG + '-score', common['IMAGE'], [common['WHEEL'] + '/1'], [GRADE], f'grade({blind_pin!r}, {ref!r})'
    content.extend(('\n'.join(f'{k}={v!r}' for k, v in constants.items()), entry, ''))
    runtime = '\n\n'.join(content).encode()
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                kernel_sources=mounts, dataset_sources=datasets, docker_image=image)
    return write_package(out, meta, runtime, dict(outputs=outputs, labels_mounted=stage == 'grade', device='CPU'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--relay-dir', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
