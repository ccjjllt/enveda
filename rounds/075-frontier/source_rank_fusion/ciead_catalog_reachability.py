"""Freeze CIeaD structure-only reachability and detach the original two-panel grade."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import e180121_v80_c41_physical_head as e180
import e180121_v80_c41_public_grade as e180_grade
import e180121_v80_public_truth_proof as proof
import mb110_v80_deep_c34_score as mb
import mb110_v80_first_formula_physics as mb_native
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'zhuating'
SLUG = 'enveda-075-ciead-catalog-reachability'
SOURCE = f'{OWNER}/enveda-075-ciead-supplement-schema/1'
SOURCE_SEAL = 'ciead_supplement_schema.json'
CATALOG_BLIND = f'{OWNER}/{SLUG}/1'
CATALOG_SEAL = 'ciead_catalog_reachability_seal.json'
CATALOG_PLAN = 'ciead_catalog_reachability_plan.json'
CATALOG_RESULT = 'ciead_catalog_reachability_score.json'
RANGE_PPM = 10.
PROTON = 1.007276466621
BUDGET = 25
ARMS = ('mass', 'first_formula', 'mass25', 'first_formula25')
POLICY_CIEAD = (
    'Read only the licensed author Table S2. Normalize neutral connected catalogue entries by the competition '
    'identity. For each frozen query use the union of original measured protonated precursor windows at 10 ppm. '
    'The first-formula arm additionally requires the original first accepted neutral C34 formula. Deduplicate '
    'identities by smallest per-scan absolute mass error then stable author row order and freeze matched entries '
    'with and without the 25-place cut. Independently grade original terminal misses and the whole roster. '
    'Catalogue-wide identity membership is an oracle upper bound. No CIEAD peak use or terminal candidate edits.'
)


def catalogue_format(path, work):
    from collections import Counter
    from posixpath import basename, dirname, join, normpath
    from xml.etree import ElementTree as ET
    from zipfile import ZipFile

    def local(tag):
        return tag.rsplit('}', 1)[-1]

    with ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read('xl/workbook.xml'))
        sheet, = (node for node in workbook.iter() if local(node.tag) == 'sheet' and node.get('name') == 'Table S2')
        relation = next(value for attr, value in sheet.attrib.items() if local(attr) == 'id')
        book_rels = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        target, = (node.attrib['Target'] for node in book_rels if node.attrib['Id'] == relation)
        member = target[1:] if target.startswith('/') else normpath(join('xl', target))
        rels_path = join(dirname(member), '_rels', basename(member) + '.rels')
        tags = {'drawing', 'legacyDrawing', 'legacyDrawingHF', 'hyperlink', 'oleObject', 'picture', 'objectPr'}
        nodes = Counter(local(node.tag) for node in ET.fromstring(archive.read(member)).iter() if local(node.tag) in tags)
        rels = (Counter((node.attrib['Type'].rsplit('/', 1)[-1], node.get('TargetMode', 'Internal'))
                        for node in ET.fromstring(archive.read(rels_path))) if rels_path in archive.namelist() else {})
        package = dict(sheet_part=member, drawing_or_external_nodes=dict(nodes),
                       relationship_counts={f'{role}:{mode}': n for (role, mode), n in rels.items()},
                       workbook_media_count=sum(name.startswith('xl/media/') and not name.endswith('/')
                                                for name in archive.namelist()))
    sheet = work['Table S2']
    rows = list(sheet.iter_rows(values_only=True))
    present = [index for index, row in enumerate(rows[:5]) if len(row) >= 7 and str(row[6]).strip().lower() == 'smiles']
    i, = present
    fields = [str(value).strip() if value is not None else None for value in rows[i]]
    return dict(headers=fields, **package), [(index, row[6]) for index, row in enumerate(rows[i + 1:], i + 2)
                                           if any(value is not None for value in row)]


def neutral(literal):
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    if not isinstance(literal, str) or not literal.strip():
        return None
    mol = Chem.MolFromSmiles(literal.strip())
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    return CalcMolFormula(mol), CalcExactMolWt(mol)


def key_digest(identity):
    return sha256(json.dumps(identity, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def digest_orders(slates, identify):
    result = {}
    for mid, literals in slates.items():
        keys = list(map(identify, literals))
        if None in keys or len(keys) != len(set(keys)) or len(keys) > BUDGET:
            raise ValueError('Original terminal candidates exceed their unique official budget')
        result[mid] = list(map(key_digest, keys))
    return result


def terminal_panel(inputs, cfg, panel):
    if panel == 'e180121':
        pins = cfg['e180121']
        archived = checked(mounted(inputs, pins['archive_ref'], 'pc_guard_blind_seal.json'), pins['archive_sha256'])
        source = json.loads(archived.read_bytes())
        prior = json.loads(checked(archived.with_name('pc_guard_gpu_archive.json'), source['gpu_archive_sha256']).read_bytes())
        if ((source['status'], source['cases'], source['scans'], source['query_sha256'], source['bridge_sha256'],
             source['stock_last'], source['new_model_requests']) !=
                ('sealed', 121, 299, QUERY_SHA, pins['bridge_sha256'], True, 0)
                or prior['query_sha256'] != QUERY_SHA or prior['source_sha256'] != cfg['author_sha256']
                or prior['hashes']['koushik_stock.csv'] != pins['stock_sha256']):
            raise ValueError('The original E180121 terminal provenance changed')
        scans = read_acquisitions(inputs, pins['bridge_ref'], pins['bridge_sha256'])
        c34_pin = prior['hashes']['pc_lists.json']
        stock_pin = pins['stock_sha256']
        centers = {mid: [row['precursor_mz'] for row in records if row['adduct'] == '[M+H]+']
                   for mid, records in scans.items()}
    else:
        pins = cfg['mb110']
        archived = checked(mounted(inputs, pins['archive_ref'], 'mb110_koushik_seal.json'), pins['source']['seal'])
        source = json.loads(archived.read_bytes())
        if (source['status'], source['queries'], source['queries_sha256'], source['hashes']['koushik_stock.csv']) != (
                'sealed', 110, pins['source']['query'], pins['stock_sha256']):
            raise ValueError('The original MassBank source-masked terminal provenance changed')
        c34_pin = pins['source']['files']['pc_lists.json']
        stock_pin = pins['stock_sha256']
        raw = json.loads(checked(archived.parent / 'ice_work/ice_in.json', pins['ice_input']).read_bytes())
        if len(raw) != 110 or len({row['mid'] for row in raw}) != 110 or sum(len(row['spectra']) for row in raw) != 170:
            raise ValueError('The original label-free MassBank physical request roster changed')
        centers = {row['mid']: [record['prec'] for record in row['spectra'] if record['adduct'] == '[M+H]+']
                   for row in raw}
    c34 = json.loads(checked(archived.with_name('pc_lists.json'), c34_pin).read_bytes())
    slates = pc_guard_rankings(checked(archived.with_name('koushik_stock.csv'), stock_pin), centers.keys())
    if c34.keys() != centers.keys():
        raise ValueError('The exact C34 precursor and terminal rosters differ')
    groups = {}
    for mid, values in centers.items():
        masses = sorted({float(value) - PROTON for value in values})
        if any(not isfinite(mass) or mass <= 0 for mass in masses):
            raise ValueError('The original protonated precursor masses are invalid')
        formula = next((prop[0] for literal in c34[mid]['pc'] if (prop := neutral(literal)) is not None), None)
        groups[mid] = (masses, formula)
    return groups, slates


def freeze(catalogue, centers, stock, identify):
    out = {}
    digests = digest_orders(stock, identify)
    for mid, (masses, formula) in centers.items():
        views = {'mass': {}, 'first_formula': {}}
        for key, properties, exact_mass, row in catalogue if masses else ():
            error = min(1e6 * abs(mass - exact_mass) / mass for mass in masses)
            if error <= RANGE_PPM:
                rank_key = (error, row, key)
                for name in ('mass', 'first_formula') if properties == formula else ('mass',):
                    current = views[name].get(key)
                    if current is None or rank_key < current:
                        views[name][key] = rank_key
        pools = {name: [key for _, _, key in sorted(items.values())] for name, items in views.items()}
        out[mid] = dict(mass_eligible=bool(masses), formula_eligible=bool(formula), stock=digests[mid],
                        mass=pools['mass'], first_formula=pools['first_formula'])
    return out


def blind(inputs, out, cfg):
    from openpyxl import load_workbook
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    if any(any(inputs.rglob(name)) for name in (COMPACT_NAME, 'labels.parquet', LABEL_NAME)):
        raise ValueError('The public and detached holdout truth sources must be absent from blind inputs')
    witness = checked(mounted(inputs, cfg['asset']['ref'], SOURCE_SEAL), cfg['asset']['seal'])
    manifest = json.loads(witness.read_bytes())
    if (manifest['status'], manifest['doi'], manifest['license'], manifest['workbook']) != (
            'sealed', cfg['asset']['doi'], cfg['asset']['license'], cfg['asset']['workbook']):
        raise ValueError('The exact licensed CIeaD workbook receipt changed')
    raw = checked(witness.with_name(manifest['workbook']['file']), manifest['workbook']['sha256'])
    work = load_workbook(raw, read_only=True, data_only=True, keep_links=False)
    try:
        worksheet, rows = catalogue_format(raw, work)
    finally:
        work.close()
    if len(rows) != 2305 or worksheet['headers'][6].strip().lower() != 'smiles':
        raise ValueError('Author Table S2 entry count and SMILES column changed')
    identify = identity_function()
    catalogue = []
    stats = Counter()
    for index, literal in rows:
        if (properties := neutral(literal)) is None or (identity := identify(literal.strip())) is None:
            stats['ineligible_or_invalid'] += 1
            continue
        formula, mass = properties
        if not isfinite(mass) or mass <= 0:
            raise ValueError('Invalid exact mass in a normalized source row')
        catalogue.append((key_digest(identity), formula, mass, index))
    keys = sorted({row[0] for row in catalogue})
    panels = {name: freeze(catalogue, *terminal_panel(inputs, cfg, name), identify) for name in ('e180121', 'mb110')}
    plan_pin = emit(out / CATALOG_PLAN, dict(catalogue=keys, panels=panels))
    result = dict(status='sealed', policy=POLICY_CIEAD, source=cfg['asset'], plan_sha256=plan_pin,
                  worksheet=worksheet, rows=len(rows), accepted_rows=len(catalogue), distinct_identities=len(keys),
                  exclusions=dict(stats), labels_mounted=False, individual_literals_exported=False,
                  panels={name: dict(cases=len(group), mass_eligible=sum(row['mass_eligible'] for row in group.values()),
                                     formula_eligible=sum(row['formula_eligible'] for row in group.values()),
                                     queries_with_mass_pool=sum(bool(row['mass']) for row in group.values()),
                                     queries_with_first_formula_pool=sum(bool(row['first_formula']) for row in group.values()))
                          for name, group in panels.items()}, competition_submission=False,
                  new_model_requests=0, source_pins=cfg)
    print(json.dumps(dict(seal_sha256=emit(out / CATALOG_SEAL, result), panels=result['panels'])), flush=True)


def score_group(rows):
    return dict(cases=len(rows), stock_top25=sum(bool(r['stock']) for r in rows),
                catalogue_oracle=sum(r['catalogue'] for r in rows), mass_eligible=sum(r['mass_eligible'] for r in rows),
                arms={name: dict(hits=sum(bool(r[name]) for r in rows),
                                 terminal_misses_reached=sum(bool(r[name]) and not r['stock'] for r in rows))
                      for name in ARMS})


def grade(inputs, out, cfg, blind_cfg, blind_pin):
    path = checked(mounted(inputs, CATALOG_BLIND, CATALOG_SEAL), blind_pin)
    seal = json.loads(path.read_bytes())
    if (seal['status'], seal['policy'], seal['source_pins'], seal['labels_mounted'], seal['competition_submission'],
        seal['individual_literals_exported'], seal['new_model_requests']) != ('sealed', POLICY_CIEAD, blind_cfg, False, False, False, 0):
        raise ValueError('The source-held catalogue seal does not match the locked blind experiment')
    plan = json.loads(checked(path.with_name(CATALOG_PLAN), seal['plan_sha256']).read_bytes())
    catalogue = set(plan['catalogue'])
    if len(catalogue) != seal['distinct_identities'] or set(plan['panels']) != {'e180121', 'mb110'}:
        raise ValueError('The original catalogue identity or panel roster changed')
    pins = cfg['e180121']
    e180_truth, binding, truth_pin = read_public_assignment(inputs, pins['bridge_ref'], pins['bridge_sha256'],
                                                            pins['compact_ref'], pins['compact_sha256'])
    if (truth_pin != cfg['e180_truth'] or binding != dict(exact_compact_scan_bindings=299,
                                                        distinct_peak_signatures=299, ambiguous_scan_signatures=0)):
        raise ValueError('The independently committed E180121 truth did not reproduce')
    path = mounted(inputs, LABEL_REF, 'labels.parquet')
    identify = identity_function()
    mb_truth = {}
    for row in label_data(path.parent, read_bytes=lambda name, pin: checked(name, pin).read_bytes()):
        identity = identify(row['truth_smiles'])
        if identity is None or identity[0] != row['candidate_id']:
            raise ValueError('The original independently scored MassBank identity changed')
        mb_truth[row['molecule_id']] = dict(identity=identity, source=row['source'], scaffold=row['scaffold'])
    report = {}
    for name, truth in (('e180121', e180_truth), ('mb110', mb_truth)):
        centers, stock = terminal_panel(inputs, cfg, name)
        parity = digest_orders(stock, identify)
        original = plan['panels'][name]
        if parity.keys() != truth.keys() or parity.keys() != original.keys() or len(parity) != seal['panels'][name]['cases']:
            raise ValueError('The independent truth and original terminal population differ')
        rows = []
        for mid, actual in truth.items():
            row = original[mid]
            if (row['stock'] != parity[mid] or row['mass_eligible'] != bool(centers[mid][0])
                    or row['formula_eligible'] != bool(centers[mid][1])
                    or len(row['mass']) != len(set(row['mass'])) or len(row['first_formula']) != len(set(row['first_formula']))
                    or not set(row['first_formula']) <= set(row['mass']) <= catalogue):
                raise ValueError('An original ordering or frozen candidate membership changed')
            key = key_digest(actual['identity'])
            rank = row['stock'].index(key) + 1 if key in row['stock'] else 0
            if name == 'mb110' and (rank, actual['source'], actual['scaffold']) != CONTROL[mid]:
                raise ValueError('The independent MassBank stock rank changed')
            views = {arm: row[arm[:-2]][:BUDGET] if arm.endswith('25') else row[arm] for arm in ARMS}
            rows.append(dict(stock=rank, catalogue=key in catalogue, mass_eligible=row['mass_eligible'],
                             **{arm: key in candidates for arm, candidates in views.items()}))
        baseline = fsum(1. / row['stock'] for row in rows if row['stock']) / len(rows)
        stock_hits = sum(bool(row['stock']) for row in rows)
        expected_mrr, expected_hits = cfg['stock_metrics'][name]
        if abs(baseline - expected_mrr) > 1e-12 or stock_hits != expected_hits:
            raise ValueError('Original independent terminal endpoints did not reproduce')
        report[name] = dict(stock_mrr25=baseline, all=score_group(rows),
                            terminal_misses=score_group([row for row in rows if not row['stock']]))
    primary = {name: section['terminal_misses']['arms']['first_formula25']['hits'] for name, section in report.items()}
    threshold = dict(total_fixed_pool_misses_at_least=3, at_least_one_in_each_panel=True,
                     observed_by_panel=primary, met=sum(primary.values()) >= 3 and all(primary.values()))
    result = dict(status='scored', policy=POLICY_CIEAD, blind_seal_sha256=blind_pin, panels=report,
                  rerank_prioritization=threshold,
                  e180_truth_sha256=truth_pin, distinct_catalogue_identities=len(catalogue),
                  individual_rows_exported=False, competition_submission=False, new_model_requests=0)
    print(json.dumps(dict(result_sha256=emit(out / CATALOG_RESULT, result), panels=report)), flush=True)


def configuration():
    raw = json.loads((REFS / '075-ciead-supplement-schema-2026-11-30.json').read_bytes())
    info = raw['result']
    if (raw['status'], raw['kaggle_status'], raw['ref'], info['doi'], info['license'], info['workbook']['sha256']) != (
            'VERIFIED', 'COMPLETE', SOURCE, '10.1021/jasms.5c00329.s002', 'https://creativecommons.org/licenses/by-nc/4.0/',
            'a5261f7ae4053cd858fd5e6b237b4414c66a7c902e2db6eb4a4af5f13de7c707'):
        raise ValueError('The exact licensed Figshare workbook is required')
    mb_seal = json.loads((REFS / '075-mb110-v80-c49-reserve-blind-2026-11-30.json').read_bytes())
    known = json.loads((REFS / '075-e180121-v80-c41-public-grade-2026-11-30.json').read_bytes())
    pins = e180.build_inputs()
    if (known['status'], known['kaggle_status'], mb_seal['status'], mb_seal['kaggle_status']) != (
            'VERIFIED', 'COMPLETE', 'VERIFIED_BLIND', 'COMPLETE'):
        raise ValueError('Original held terminal receipts are required')
    other = mb_native.source_pins()
    if mb_seal['result']['config']['archive'] != other or known['result']['pins']['archive_ref'] != pins['archive_ref']:
        raise ValueError('Original source-held archive receipts disagree')
    e180_score = known['result']['metrics']['all']
    mb_control = mb.frozen_control()
    values = dict(asset=dict(ref=SOURCE, seal=raw['aggregate_sha256'], doi=info['doi'], license=info['license'], workbook=info['workbook']),
                  e180121=dict(**pins, stock_sha256=known['result']['pins']['stock_sha256']),
                  mb110=dict(archive_ref=mb.BASE_REF, source=other, stock_sha256=mb.BASE_STOCK_PIN,
                             ice_input=mb_seal['result']['config']['lanes']['ice']['ice_work/ice_in.json']),
                  author_sha256=e180.source.BASE_SHA,
                  stock_metrics={'e180121': [e180_score['stock_mrr25'], e180_score['cutoffs']['25']['count']],
                                 'mb110': [sum(1. / row[0] for row in mb_control.values() if row[0]) / 110,
                                           sum(bool(row[0]) for row in mb_control.values())]})
    return values, mb_control


def build(stage, out, blind_pin=None):
    config, control = configuration()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: globals()[name] for name in ('SOURCE_SEAL', 'CATALOG_BLIND', 'CATALOG_SEAL', 'CATALOG_PLAN',
                                                    'CATALOG_RESULT', 'RANGE_PPM', 'PROTON', 'BUDGET', 'ARMS', 'POLICY_CIEAD')}
    prefix = proof.proof_runtime(common, 'public')
    stock_mounts = [config['e180121'][key] for key in ('archive_ref', 'bridge_ref')] + [config['mb110']['archive_ref']]
    datasets = [common['WHEEL'] + '/1']
    lineage = dict(labels_mounted=stage == 'grade', new_model_requests=0, timeout_seconds=2400, device='CPU')
    helpers = (functions(HERE / 'pc_guard_riken_archive.source', ('pc_guard_rankings',)),
               functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('emit',)),
               *map(getsource, (neutral, key_digest, digest_orders, terminal_panel)))
    if stage == 'blind':
        # Keep acquisition parsing and omit the label reconstruction helpers entirely.
        prefix = tuple(piece for piece in prefix if piece.startswith(('from collections import Counter', 'SEAL = ',
                                                                     'def digest(', 'def identity_function(',
                                                                     'def read_acquisitions(')) or piece == common['METRIC_BOOTSTRAP'])
        prefix += ('from rdkit import Chem',)
        mounts, outputs, slug = [SOURCE, *stock_mounts], [CATALOG_SEAL, CATALOG_PLAN], SLUG
        helpers += tuple(map(getsource, (catalogue_format, freeze, blind)))
        entry = f'blind(inputs, Path("/kaggle/working"), {config!r})'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Bind the actual immutable blind seal with --blind-pin')
        truth = e180_grade.verified_truth()
        grade_config = dict(config, e180121=dict(config['e180121'], **{key: truth[key] for key in
                                                                  ('compact_ref', 'compact_sha256')}),
                            e180_truth=e180_grade.TRUTH_SHA)
        constants.update(LABEL_REF=mb.LABEL_REF, LABEL_PIN=mb.LABEL_PIN, QUERIES_PIN=mb.QUERIES_PIN, SOURCES=mb.SOURCES,
                         CONTROL=control, MB_CASES=mb.CASES)
        mounts, outputs, slug = [CATALOG_BLIND, *stock_mounts, mb.LABEL_REF], [CATALOG_RESULT], SLUG + '-score'
        datasets.append(truth['compact_ref'])
        helper = getsource(mb.label_data).replace('CASES', 'MB_CASES')
        helpers += (helper, *map(getsource, (score_group, grade)))
        entry = f'grade(inputs, Path("/kaggle/working"), {grade_config!r}, {config!r}, {blind_pin!r})'
    prelude = 'from collections import defaultdict\nfrom math import fsum,isfinite'
    source = '\n\n'.join((prelude, *prefix, '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
                           *helpers, entry)) + '\n'
    compile(source, slug, 'exec')
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=datasets, kernel_sources=mounts, docker_image=common['IMAGE'])
    return write_package(out, meta, source.encode(), dict(outputs=outputs, **lineage))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
