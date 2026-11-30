"""Re-rank the frozen E180121 first-formula slots with author MassSpecGym MetGenX."""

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
SLUG = 'enveda-075-metgenx-e180121-blind'
PREDICTIONS = 'metgenx_e180121_predictions.json'
SEAL = 'metgenx_e180121_prediction_seal.json'
RESULT = 'metgenx_e180121_result.json'
ROWS = 'metgenx_e180121_rows.csv'
AUTHOR_SEAL = 'metgenx_msg_assets_manifest.json'
REFERENCE_SEAL = 'metgenx_msg_reference_manifest.json'
REFERENCE_TABLE = 'metgenx_msg_train.tsv.gz'
FINGERPRINT_CONFIG = 'metgenx_msg_fingerprinter_config.json'
FINGERPRINT_JAR = 'metgenx_msg_fingerprinter.jar'
JAVA_ARCHIVE = 'metgenx_msg_java17.tar.gz'
MODEL_FIELDS = ('model_real', 'model_wrong', 'template_real', 'template_wrong')
ARMS = ('c41', *MODEL_FIELDS, 'c41_model_rrf', 'c41_model_keep_head')
PAIRED = 112
MAX_TEMPLATES = 10
L2_CUTOFF = 0.40
ELEMENTS = ('C', 'H', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I')
SOURCE_PINS = {
    'MS2Tools/SpectrumFileReader.py': 'fc87ed46bc2349eaa08295d3777de97e87fbcf04407f7dfe09f82d68a5d1a6cd',
    'MS2Tools/structure.py': 'a06557d628cc6a7b1dc21959357004a1cb88f6f2a87748af4d7b32ceb994fd90',
    'MS2Tools/util.py': 'a6149867fb4f1c188ca4f150baf3fa126aff6fe6890958edbaecee3d677abd1d',
}
POLICY = (
    'Freeze every literal C41 candidate. Score only supported slots with the first valid neutral formula from C34, '
    'preserving every other slot. Condition on this predicted formula with no target key. Use the author '
    'MassSpecGym checkpoint, Word2Vec, normalization and score-weighted template tensors. Search only MassSpecGym '
    'train [M+H]+ references and exclude all panel candidate connectivity identities and nonempty generic Murcko scaffolds. '
    'Each real and wrong measured scan separately selects up to ten distinct template connectivities at cosine >= 0.40. '
    'Wrong spectra preserve the recipient precursor, scan count, polarity and measured energy alignment. '
    'Each paired scan shares the lower of both valid template counts, and a scan with zero support in either arm is dropped '
    'from both. Average candidate token log probabilities across the same retained scans. The bare-template control uses '
    'score-weighted Tanimoto of the same author 3878-bit fingerprints over exactly the same selected templates. '
    'For unscorable slots and observed query arms that abstain, retain original C41 positions. Report common-support '
    'paired metrics as well as all panel results. Author checkpoint exposure to other structures is unresolved.'
)


def geometry():
    scans = read_scans()
    donors = matching_donors(scans)
    slate = first_formula_slots(scans)
    if len(slate) != CASES or len(donors) != PAIRED:
        raise ValueError('The frozen candidate or wrong-spectrum geometry changed')
    return scans, donors, slate


def first_formula_slots(scans):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from c39_request_cache import identity_function

    raw = zlib.decompress(b64decode(CANDIDATE_PAYLOAD, validate=True))
    if sha256(raw).hexdigest() != CANDIDATE_PIN:
        raise ValueError('Changed frozen candidate-only payload')
    original, native = json.loads(raw)
    if not original.keys() == native.keys() == scans.keys():
        raise ValueError('C34, C41 and measured spectra have different anonymous keys')
    identity = identity_function()

    @lru_cache(maxsize=8192)
    def formula(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError('An archived PubChem candidate is invalid')
        return hill(CalcMolFormula(molecule)) if Chem.GetFormalCharge(molecule) == 0 else None

    cases = {}
    for q in sorted(scans):
        c34, c41 = original[q], native[q]
        before, after = Counter(map(identity, c34)), Counter(map(identity, c41))
        if len(c34) != BUDGET or len(c41) != BUDGET or before != after or None in before:
            raise ValueError('Historical C41 did not preserve the official C34 candidate inventory')
        first = next((f for s in c34 if (f := formula(s)) is not None), None)
        if first is None:
            raise ValueError('Historical C34 has no valid neutral Hill formula')
        cases[q] = dict(c41=c41, formula=first, positions=[i for i, s in enumerate(c41) if formula(s) == first])
    return cases


def ranked_orders(stock, valid, raw):
    from math import isfinite

    if (len(stock) != BUDGET or valid != sorted(set(valid)) or not set(valid) <= set(range(BUDGET))
            or set(raw) != set(MODEL_FIELDS)):
        raise ValueError('Inconsistent fixed candidate or model slot roster')
    orders = dict(c41=stock)
    for arm in MODEL_FIELDS:
        scores = raw[arm]
        order = list(range(BUDGET))
        if scores is not None:
            if len(valid) < 2 or len(scores) != len(valid) or not all(isfinite(v) for v in scores):
                raise ValueError('Invalid supported candidate scores')
            for slot, source in zip(valid, sorted(zip(valid, scores), key=lambda x: (-x[1], x[0])), strict=True):
                order[slot] = source[0]
        orders[arm] = [stock[i] for i in order]
    model_rank = {slot: rank for rank, slot in enumerate(
        sorted(range(len(valid)), key=lambda i: (-raw['model_real'][i], valid[i]))
        if raw['model_real'] is not None else range(len(valid)), 1)}
    fused = sorted(range(len(valid)), key=lambda i: (-(1 / (26 + i) + 1 / (25 + model_rank[i])), valid[i]))
    for arm, rank in (('c41_model_rrf', fused), ('c41_model_keep_head',
                       [0] + [i for i in fused if i] if valid and valid[0] == 0 else fused)):
        order = stock.copy()
        for slot, idx in zip(valid, rank, strict=True):
            order[slot] = stock[valid[idx]]
        orders[arm] = order
    return orders


def request_rows(scans, donors, slate):
    def rows(receive, send):
        return [dict(id=source['spectrum_id'], mz=source['ms2_mzs'], intensity=source['ms2_normalized_intensities'],
                     precursor=target['precursor_mz']) for target, source in zip(receive, send, strict=True)]

    return {q: dict(stock=case['c41'], slots=case['positions'], formula=case['formula'],
                    real=rows(scans[q], scans[q]),
                    wrong=rows(scans[q], scans[donors[q]['id']]) if q in donors else [])
            for q, case in slate.items()}


def file_digest(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def verify_file(path, file_pin):
    if file_digest(path) != file_pin:
        raise ValueError(f'Changed sealed file {path.name}')
    return path


def score_bundle(out, pins, requests):
    import tarfile

    author = mounted(pins['assets_ref'].split('/')[1], AUTHOR_SEAL)
    a = checked(author, pins['assets_seal'])
    if (a['status'] != 'sealed' or a['default_nist_members_acquired'] is not False or
            sum(name.startswith('members/') for name in a['members']) != 9 or a['proof']['device'] != 'cpu'):
        raise ValueError('Unexpected author MassSpecGym acquisition')
    ref = mounted(pins['reference_ref'].split('/')[1], REFERENCE_SEAL)
    r = checked(ref, pins['reference_seal'])
    if (r['status'] != 'sealed' or r['fold'] != 'train' or r['training_spectra'] <= 0
            or r['nontraining_rows_exported'] != 0 or r['candidate_labels_exported'] != 0
            or r['default_nist_members_acquired'] is not False
            or r['fingerprinter']['bits'] != 3878):
        raise ValueError('Template asset is not the published training split')
    wheel, = [name for name in r['files'] if name.lower().startswith('jpype1-1.5.0-') and name.endswith('.whl')]
    needed = (REFERENCE_TABLE, FINGERPRINT_CONFIG, FINGERPRINT_JAR, JAVA_ARCHIVE, wheel)
    ref_files = {name: verify_file(ref.with_name(name), r['files'][name]) for name in needed}
    archive_names = ('metgenx_msg_author_members.tar', 'metgenx_msg_python311.tar.gz', 'metgenx_msg_wheelhouse.tar')
    with tempfile.TemporaryDirectory(prefix='metgenx-e180121-') as scratch:
        folder = Path(scratch)
        for name in archive_names:
            with tarfile.open(verify_file(author.with_name(name), a['files'][name])) as archive:
                archive.extractall(folder, filter='data')
        for name, file_pin in a['members'].items():
            verify_file(folder / name, file_pin)
        for name, file_pin in a['wheels'].items():
            verify_file(folder / 'wheelhouse' / name, file_pin)
        for name, source in SCORE_SOURCES.items():
            path = folder / 'source' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source)
        with tarfile.open(ref_files[JAVA_ARCHIVE]) as archive:
            archive.extractall(folder / 'java', filter='data')
        python = folder / 'python/bin/python3.11'
        environment = dict(os.environ, PYTHONPATH=str(folder / 'source'), PYTHONNOUSERSITE='1',
                           OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        subprocess.run([str(python), '-m', 'pip', 'install', '--no-index', '--find-links', str(folder / 'wheelhouse'),
                        *AUTHOR_REQUIREMENTS, str(ref_files[wheel])], env=environment, check=True, timeout=600)
        req = folder / 'requests.json'
        response = folder / 'response.json'
        emit(req, requests)
        worker = folder / 'worker.py'
        worker.write_text(WORKER_SOURCE, encoding='utf8')
        (folder / 'metgenx_acquisition.py').write_text(AUTHOR_RUNTIME_SOURCE, encoding='utf8')
        subprocess.run([str(python), str(worker), str(folder), str(req), str(ref_files[REFERENCE_TABLE]),
                        str(ref_files[FINGERPRINT_CONFIG]), str(ref_files[FINGERPRINT_JAR]), str(response),
                        str(r['training_spectra'])], env=environment, cwd=folder, check=True, timeout=14400)
        response = json.loads(response.read_bytes())
    return response['cases'], response['execution']


def identity_filter(smiles):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    key = Chem.MolToInchiKey(mol)[:14]
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    generic = MurckoScaffold.MakeScaffoldGeneric(scaffold) if scaffold.GetNumAtoms() else None
    return key, Chem.MolToSmiles(generic, isomericSmiles=False) if generic else None


def verify_templates(requests, cases):
    from c39_request_cache import identity_function

    identify = identity_function()
    literals = {s for case in requests.values() for s in case['stock']}
    official = set(map(identify, literals))
    pairs = [identity_filter(s) for s in literals]
    raw_keys = {item[0] for item in pairs if item[0]}
    scaffolds = {item[1] for item in pairs if item[1]}
    inventory = {}
    for mid, case in cases.items():
        paired = bool(requests[mid]['wrong'])
        if (case['slots'] != sorted(set(case['slots'])) or not set(case['slots']) <= set(requests[mid]['slots'])
                or (not paired and case['scores']['model_wrong'] is not None)):
            raise ValueError(f'Unsupported model geometry at {mid}')
        used = bool(case['templates'])
        if ((case['scores']['model_real'] is not None) != used
                or (case['scores']['template_real'] is not None) != used
                or (case['scores']['model_wrong'] is not None) != (used and paired)
                or (case['scores']['template_wrong'] is not None) != (used and paired)):
            raise ValueError(f'Paired author and bare-template coverage differs at {mid}')
        seen = set()
        for item in case['templates']:
            pair_index = item['scan']
            if type(pair_index) is not int or not 0 <= pair_index < len(requests[mid]['real']) or pair_index in seen:
                raise ValueError(f'Duplicate or unknown scan index at {mid}')
            seen.add(pair_index)
            evidence = [item['real']]
            if paired:
                evidence.append(item['wrong'])
            elif item['wrong']:
                raise ValueError(f'Wrong template lane was unexpectedly scored at {mid}')
            if not 1 <= len(evidence[0]) <= MAX_TEMPLATES or any(len(x) != len(evidence[0]) for x in evidence):
                raise ValueError(f'The paired template budget differs at {mid}')
            for lane in evidence:
                if len({r['inchikey'][:14] for r in lane}) != len(lane):
                    raise ValueError(f'Duplicate template structures at {mid}')
                for row in lane:
                    s = row['smiles']
                    if s not in inventory:
                        raw, scaffold = identity_filter(s)
                        actual = identify(s)
                        if actual is None or actual in official or raw in raw_keys or (scaffold and scaffold in scaffolds):
                            raise ValueError(f'Template holds an excluded panel candidate identity/scaffold at {mid}')
                        inventory[s] = actual
                    if not L2_CUTOFF - 1e-6 <= row['cosine'] <= 1.00001:
                        raise ValueError(f'Invalid source template similarity at {mid}')
    return len(inventory)


def predict(out, pins):
    scans, donors, slate = geometry()
    requests = request_rows(scans, donors, slate)
    cases, execution = score_bundle(out, pins, requests)
    if cases.keys() != requests.keys():
        raise ValueError('MetGenX changed the held-out query roster')
    unique = verify_templates(requests, cases)
    if bool(unique) != execution['decoder_single_parity']:
        raise ValueError('Author single-candidate score parity was not checked on the supported cases')
    predictions = {}
    for q, case in cases.items():
        original = requests[q]
        predictions[q] = dict(**case, stock=original['stock'], formula=original['formula'], donor=donors.get(q),
                              scan_ids=[r['id'] for r in original['real']],
                              orders=ranked_orders(original['stock'], case['slots'], case['scores']))
    sha = emit(out / PREDICTIONS, predictions)
    emit(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, paired_donors=PAIRED, budget=BUDGET,
                         query_sha256=QUERY, c41_sha256=C41, c34_sha256=C34, prediction_sha256=sha,
                         inputs=pins, no_labels=True, real_scored=sum(bool(c['templates']) for c in cases.values()),
                         paired_scored=sum(bool(c['templates']) and q in donors for q, c in cases.items()),
                         unique_templates=unique, device='cpu', policy=POLICY, execution=execution))
    print(json.dumps(dict(predictions=sha, unique_templates=unique)), flush=True)


def group_report(rows):
    paired = [r for r in rows if r['paired_scored']]
    metrics = {arm: summary(rows, arm, 'c41') for arm in ARMS if not arm.endswith('_wrong')}
    contrasts = dict()
    if paired:
        metrics.update({arm: summary(paired, arm, 'c41') for arm in ('model_wrong', 'template_wrong')})
        contrasts = {f'{left}_vs_{right}': summary(paired, left, right) for left, right in (
                     ('model_real', 'model_wrong'), ('template_real', 'template_wrong'),
                     ('model_real', 'template_real'), ('model_wrong', 'template_wrong'))}
    return dict(cases=len(rows), scored=sum(r['scored'] for r in rows), paired_scored=len(paired),
                metrics=metrics, contrasts=contrasts)


def grade(out, ref, pin, pins, labels):
    from c39_request_cache import identity_function

    archive = mounted(ref.split('/')[1], SEAL)
    seal = checked(archive, pin)
    if (seal['status'], seal['cases'], seal['scans'], seal['paired_donors'], seal['budget'], seal['query_sha256'],
            seal['c41_sha256'], seal['c34_sha256'], seal['inputs'], seal['policy'], seal['no_labels']) != (
            'sealed', CASES, SCANS, PAIRED, BUDGET, QUERY, C41, C34, pins, POLICY, True):
        raise ValueError('Unrecognized or changed MetGenX prediction seal')
    frozen = checked(archive.with_name(PREDICTIONS), seal['prediction_sha256'])
    label_path = mounted(labels['ref'].split('/')[1], 'e180121_score_only_labels_seal.json')
    label_seal = checked(label_path, labels['seal'])
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', CASES, QUERY, labels['table']):
        raise ValueError('Unexpected independent E180121 labels')
    gold = checked(label_path.with_name('e180121_score_only_labels.json'), labels['table'])
    scans, donors, slate = geometry()
    requests = request_rows(scans, donors, slate)
    identify = identity_function()
    if not gold.keys() == frozen.keys() == slate.keys() == CONTROL.keys():
        raise ValueError('Scoring or blind roster changed')
    if verify_templates(requests, frozen) != seal['unique_templates']:
        raise ValueError('Changed selected template exposure')
    rows = []
    for q, case in sorted(frozen.items()):
        label = gold[q]
        key, atoms = label['official_identity']
        target = (key, tuple(tuple(atom) for atom in atoms))
        if (identify(label['smiles']) != target or not label['identity_disjoint']
                or case['stock'] != slate[q]['c41'] or case['formula'] != slate[q]['formula']
                or case['donor'] != donors.get(q) or case['scan_ids'] != [r['spectrum_id'] for r in scans[q]]):
            raise ValueError(f'Changed blind prediction geometry at {q}')
        orders = ranked_orders(case['stock'], case['slots'], case['scores'])
        if orders != case['orders']:
            raise ValueError(f'Sealed MetGenX scores do not replay at {q}')
        ranks = {arm: next((i for i, s in enumerate(order, 1) if identify(s) == target), 0)
                 for arm, order in orders.items()}
        scaffold = label['generic_scaffold']
        donor = donors.get(q, {}).get('id')
        shared = bool(donor and scaffold and scaffold == gold[donor]['generic_scaffold'])
        row = dict(molecule_id=q, scaffold=scaffold or 'acyclic:'+key, scaffolds_disjoint=label['scaffold_disjoint'],
                   scans=len(scans[q]), donor=donor, donor_same_scaffold=shared,
                   scored=bool(case['templates']), paired_scored=bool(donor and case['templates']),
                   retained_scans=len(case['templates']), scored_slots=len(case['slots']),
                   true_scored_slot=any(identify(case['stock'][i]) == target for i in case['slots']), **ranks)
        if (row['c41'], row['scaffold'], row['scaffolds_disjoint'], row['scans'], donor, shared) != CONTROL[q]:
            raise ValueError(f'Original independent C41 rank or pairing changed at {q}')
        rows.append(row)
    if (sum(r['scored'] for r in rows), sum(r['paired_scored'] for r in rows)) != (
            seal['real_scored'], seal['paired_scored']):
        raise ValueError('The independently measured model support differs from its seal')
    strata = dict(all=rows, supported=[r for r in rows if r['scored']],
                  paired_different_scaffold=[r for r in rows if r['paired_scored'] and not r['donor_same_scaffold']],
                  cross_panel_scaffold_disjoint=[r for r in rows if r['scaffolds_disjoint']],
                  target_in_scored_slot=[r for r in rows if r['true_scored_slot'] and r['scored']])
    target = out / ROWS
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(status='scored', cases=len(rows), prediction_ref=ref, prediction_seal_sha256=pin,
                            rows_sha256=digest(target), labels=labels, c41_control_sha256=CONTROL_PIN,
                            groups={n: group_report(g) for n, g in strata.items() if g},
                            scope='Fixed E180121 transfer, with candidate identities and nonempty scaffolds excluded '
                                  'from the MassSpecGym reference search. Full checkpoint training exposure is unknown.'))


def build(out, assets_ref, assets_seal, reference_ref, reference_seal, prediction_ref=None, prediction_seal=None,
          source_dir=None, candidate_dir=Path('/private/tmp/enveda-e180-archive-check')):
    from base64 import b64encode
    import zlib

    sys.path[:0] = [str(FRONTIER / p) for p in ('formula_fiddle', 'source_rank_fusion', 'ultrams')]
    import acquire as acquisition
    import catalog_e180121_pubchem as prior
    import cr1_e180121 as pairs
    from e180121_score import stock_control
    from real_trace_build import functions

    pins = dict(assets_ref=assets_ref, assets_seal=assets_seal, reference_ref=reference_ref,
                reference_seal=reference_seal, spectra=prior.BLIND, candidate_archive=prior.BASE)
    for ref, pin, prefix in ((assets_ref, assets_seal, 'enveda-075-metgenx-msg-author-cpu-assets'),
                             (reference_ref, reference_seal, 'enveda-075-metgenx-msg-reference-assets')):
        if not re.fullmatch(rf'{OWNER}/{prefix}/[1-9][0-9]*', ref) or not re.fullmatch(r'[0-9a-f]{64}', pin):
            raise ValueError(f'Pin the exact verified Kaggle version and output seal for {prefix}')
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {name: getattr(prior, name) for name in ('BASE', 'BLIND', 'CASES', 'SCANS', 'ENERGY_COUNTS',
                                                          'MANIFEST', 'QUERY', 'ION', 'C34', 'C41', 'BUDGET')}
    constants.update({name: globals()[name] for name in ('PREDICTIONS', 'SEAL', 'RESULT', 'ROWS', 'PAIRED',
                     'MODEL_FIELDS', 'ARMS', 'POLICY', 'AUTHOR_SEAL', 'REFERENCE_SEAL', 'REFERENCE_TABLE',
                     'FINGERPRINT_CONFIG', 'FINGERPRINT_JAR', 'JAVA_ARCHIVE', 'MAX_TEMPLATES', 'L2_CUTOFF')})
    constants['MATCH_DA'] = pairs.MATCH_DA
    c34 = prior.checked(candidate_dir / 'pc_lists.json', prior.C34)
    c41 = prior.checked(candidate_dir / 'e004_candidate_inputs.json', prior.C41)['pubchem']
    if (c34.keys() != c41.keys() or len(c34) != prior.CASES
            or any(len(row['pc']) != prior.BUDGET or not all(isinstance(s, str) and s for s in row['pc'])
                   for table in (c34, c41) for row in table.values())):
        raise ValueError('Unexpected candidate-only C34/C41 roster')
    candidate_data = json.dumps([{q: row['pc'] for q, row in table.items()} for table in (c34, c41)],
                                sort_keys=True, separators=(',', ':')).encode()
    constants['CANDIDATE_PIN'] = pins['candidate_payload_sha256'] = sha256(candidate_data).hexdigest()
    constants['CANDIDATE_PAYLOAD'] = b64encode(zlib.compress(candidate_data, level=9)).decode()
    identity = ('from collections import Counter\nfrom functools import lru_cache\n' +
                functions(FRONTIER / 'virtual_np/c39_request_cache.py', ['identity_function']))
    parts = [getsource(getattr(prior, name)) for name in ('checked', 'digest', 'emit', 'hill', 'mounted', 'blind_query')]
    parts += [getsource(fn) for fn in (pairs.read_scans, pairs.matching_donors, geometry, first_formula_slots, request_rows,
                                      ranked_orders, identity_filter, verify_templates)]
    if prediction_ref is None:
        if source_dir is None:
            raise ValueError('Provide the three pinned upstream spectrum-preprocessing source files')
        constants['SCORE_SOURCES'] = {name: (source_dir / name).read_bytes() for name in SOURCE_PINS}
        if any(sha256(raw).hexdigest() != SOURCE_PINS[name] for name, raw in constants['SCORE_SOURCES'].items()):
            raise ValueError('The author spectrum-source files changed')
        constants['AUTHOR_REQUIREMENTS'] = acquisition.REQS
        constants['AUTHOR_RUNTIME_SOURCE'] = (HERE / 'acquire.py').read_text()
        constants['WORKER_SOURCE'] = (HERE / 'external_blind_worker.py').read_text()
        compile(constants['AUTHOR_RUNTIME_SOURCE'], 'metgenx_acquisition', 'exec')
        compile(constants['WORKER_SOURCE'], 'metgenx_worker', 'exec')
        mounts = [assets_ref, reference_ref, prior.BLIND]
        slug = SLUG
        parts += [getsource(fn) for fn in (file_digest, verify_file, score_bundle, predict)]
        call = f'predict(out, {pins!r})'
        artifacts = [PREDICTIONS, SEAL]
    else:
        if (not re.fullmatch(rf'{OWNER}/{SLUG}/[1-9][0-9]*', prediction_ref)
                or not re.fullmatch(r'[0-9a-f]{64}', prediction_seal or '')):
            raise ValueError('Pin the completed independent MetGenX prediction version and seal')
        label = json.loads((REFERENCES / '075-e180121-catalog-pool-2026-11-28.json').read_bytes())
        if label['scorer_status'] != 'COMPLETE' or label['label_seal']['query_sha256'] != prior.QUERY:
            raise ValueError('Independent E180121 labels differ from the frozen query roster')
        labels = dict(ref=label['scorer'], seal=label['result']['score_only_label_seal_sha256'],
                      table=label['label_seal']['label_sha256'])
        constants['CONTROL'], constants['CONTROL_PIN'] = stock_control()
        mounts = [prediction_ref, prior.BLIND, labels['ref']]
        slug = SLUG + '-score'
        parts += [functions(FRONTIER / 'source_rank_fusion/npx_head_protection.py', ['summary']),
                  getsource(group_report), getsource(grade)]
        call = f'grade(out, {prediction_ref!r}, {prediction_seal!r}, {pins!r}, {labels!r})'
        artifacts = [RESULT, ROWS]
    header = ('import csv,json,os,re,subprocess,sys,tempfile,zlib\nfrom base64 import b64decode\n'
              'from collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n'
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n")
    launch = f"""with tempfile.TemporaryDirectory(prefix='metgenx-metric-') as folder:
    (Path(folder)/'c39_request_cache.py').write_text({identity!r})
    sys.path.insert(0,folder)
    {call}
"""
    program = '\n\n'.join([header, common['METRIC_BOOTSTRAP'],
                            '\n'.join(f'{key}={value!r}' for key, value in constants.items()), *parts, launch])
    compile(program, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(program)
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[], kernel_sources=mounts,
                    dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=metadata['id'], runtime_sha256=sha256(program.encode()).hexdigest(), mounts=mounts,
                artifacts=artifacts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--assets-ref', required=True)
    parser.add_argument('--assets-seal', required=True)
    parser.add_argument('--reference-ref', required=True)
    parser.add_argument('--reference-seal', required=True)
    parser.add_argument('--prediction-ref')
    parser.add_argument('--prediction-seal')
    parser.add_argument('--source-dir', type=Path)
    parser.add_argument('--candidate-dir', type=Path, default=Path('/private/tmp/enveda-e180-archive-check'))
    print(json.dumps(build(**vars(parser.parse_args()))))
