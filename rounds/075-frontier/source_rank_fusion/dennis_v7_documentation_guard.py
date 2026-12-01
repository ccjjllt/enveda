"""Replay the public Dennis v7 documentation signal on fixed candidate lists."""

import argparse
from inspect import getsource
from pathlib import Path
from runpy import run_path
import json
import re

import exp355_terminal_physical as panels_base
import e18096_v80_native_stage_grade as stage
import riken_pc_dual_margin_replay as riken
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-dennis-v7-doc-guard'
SOURCE = 'dennis6886/casmi26-parent-spectrum-reranking/7'
SOURCE_CELL_SHA256 = 'a60d1653069d7ef889f90426023fa0e452c3b719b17eb394324e35366f6046b4'
POOL = 'dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/9'
POOL_SHA256 = '82b8c40315611289b9a4004b3af18d6d3402b3cd5baa4ee5723da07b7e2f6bb0'
POPULARITY = 'dmitriigluzdov/casmi26-pubchem-popularity-prior/13'
FIELDS = ('lsid', 'lpmid', 'lotus_refs', 'np', 'src_mask')
FALLBACK = (0.0, 0.0, 0.0, 0, 0)
MASS = dict(C=12., H=1.00782503223, N=14.00307400443, O=15.99491461957,
            S=31.9720711744, P=30.97376199842, F=18.99840316273,
            Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535)
ARMS = ('stock', 'author', 'head', 'citation_off_head', 'permuted_metadata_head')
SEAL = 'dennis_v7_doc_guard_seal.json'
PLAN = 'dennis_v7_doc_guard_orders.json'
RESULT = 'dennis_v7_doc_guard_grade.json'
POLICY = (
    'Replay the exact published corroborated-challenger formula and full-list order on frozen terminal candidates. '
    'Separate the effect of its first-place decision by only swapping the chosen rank 2 or 3 challenger with rank 1. '
    'Apply the same guard while zeroing numerical citation and agreement contributions, and with nonzero deterministic '
    'rotations of entire annotation tuples within each query. Formula, precursor and candidate positions remain '
    'attached. Orders freeze before reading the separate original terminal rank proof.'
)


def scoped(scope, name, folder):
    slug = scope.split('/')[1]
    paths = [p for p in inputs.rglob(name) if slug in p.parts and folder in p.parts]
    if len(paths) != 1:
        raise ValueError(f'Expected one {scope} / {folder} / {name}')
    return paths[0]


def archived(panel):
    import pandas as pd

    path = mounted(inputs, panel['ref'], ARCHIVE_SEAL)
    verified = json.loads(checked(path, panel['seal']).read_bytes())
    gpu = json.loads(checked(path.with_name(GPU_MANIFEST), panel['gpu']).read_bytes())
    bridge_path = mounted(inputs, panel['bridge'], BRIDGE_SEAL)
    bridge = json.loads(checked(bridge_path, panel['bridge_pin']).read_bytes())
    fields = ('status', 'cases', 'scans', 'query_sha256')
    if (any(tuple(doc[key] for key in fields) != ('sealed', panel['cases'], panel['scans'], panel['query'])
            for doc in (verified, gpu)) or verified['gpu_archive_sha256'] != panel['gpu']
            or not verified['stock_last'] or verified['new_model_requests']
            or verified['bridge_sha256'] != panel['bridge_pin'] or bridge['status'] != 'BRIDGED'
            or bridge['output_sha256']['test.parquet'] != panel['query']):
        raise ValueError('Frozen stock or acquisition bridge differs')
    stock_sha = gpu['hashes']['koushik_stock.csv']
    stock = rankings(checked(path.with_name('koushik_stock.csv'), stock_sha).read_bytes())
    spectra = pd.read_parquet(checked(bridge_path.with_name('test.parquet'), panel['query']),
                              columns=['molecule_id', 'adduct', 'precursor_mz'])
    if len(spectra) != panel['scans'] or set(spectra.molecule_id) != stock.keys() or len(stock) != panel['cases']:
        raise ValueError('Fixed candidate and acquisition coverage must match')
    return stock, stock_sha, spectra


def annotation_rows(wanted, pool_path, prior_path):
    import numpy as np
    import pandas as pd

    keys = pd.read_parquet(pool_path, columns=['key']).key
    pool_fields = [prior_path.with_name(f'pool_{name}.npy') for name in FIELDS]
    arrays = [np.load(path, mmap_mode='r', allow_pickle=False) for path in pool_fields]
    if any(x.ndim != 1 or len(x) != len(keys) for x in arrays):
        raise ValueError('PubChem prior rows do not align to the frozen candidate pool')
    present = np.flatnonzero(keys.isin(wanted).to_numpy())
    priors = {keys.iloc[idx]: tuple(arr[idx] for arr in arrays) for idx in present}
    extras = pd.read_parquet(prior_path, columns=['ik14', *FIELDS])
    matches = extras.loc[extras.ik14.isin(wanted)]
    for key, lsid, lpmid, lotus, np_bits, source_bits in matches.itertuples(index=False, name=None):
        old = priors.get(key, FALLBACK)
        priors[key] = (max(old[0], lsid), max(old[1], lpmid), max(old[2], lotus),
                       int(old[3]) | int(np_bits), int(old[4]) | int(source_bits))
    if any(not all(isfinite(x) and x >= 0 for x in value) for value in priors.values()):
        raise ValueError('Expected finite nonnegative public documentation measures')
    return priors, dict(pool_rows=len(keys), pubchemlite_rows=len(extras),
                        files={p.name: digest(p) for p in (pool_path, prior_path, *pool_fields)})


def score_row(formulas, annotations, neutral, citation_off=False):
    scores, guards = [], []
    for index, (formula, doc) in enumerate(zip(formulas, annotations, strict=True)):
        lsid, lpmid, lotus, natural, sources = doc
        tokens = re.findall(r'([A-Z][a-z]?)(\d*)', formula)
        mass = None
        if tokens and ''.join(a + n for a, n in tokens) == formula and all(a in MASS for a, _ in tokens):
            mass = sum(MASS[a] * int(n or 1) for a, n in tokens)
        ppm = abs(mass - neutral) / neutral * 1e6 if neutral and mass else None
        mass_term = math.exp(-0.5 * (ppm / 5.) ** 2) if ppm is not None else 0.5
        citation = min(1., lpmid / 3.)
        origin = min(1., math.log1p(lotus) / 2.)
        breadth = min(1., int(sources).bit_count() / 4.)
        agreement = min(citation, max(origin, .65 * bool(natural)))
        citation_term = 0. if citation_off else .46 * citation
        documentation = citation_term + .31 * origin + .13 * min(1., lsid / 5.) + .10 * breadth
        signal = 1.30 * documentation + (0. if citation_off else agreement) + .25 * mass_term
        scores.append(-math.log1p(index) + 1.35 * signal)
        guards.append((citation, origin))

    order = sorted(range(len(formulas)), key=lambda index: -scores[index])
    winner = order[0]
    if winner:
        citation, origin = guards[winner]
        eligible = (winner <= 2 and formulas[0] and formulas[0] == formulas[winner] and citation >= .55
                    and origin >= .45 and scores[winner] - scores[0] >= .15)
        if not eligible:
            order.remove(0)
            order.insert(0, 0)
    return order


def head_swap(length, winner):
    order = list(range(length))
    order[0], order[winner] = order[winner], order[0]
    return order


def blind(panels):
    import importlib.util

    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected official RDKit 2026.03.3')
    RDLogger.DisableLog('rdApp.*')
    pool_path = checked(scoped(POOL, 'pool_meta.parquet', 'casmi26-v2-pool'), POOL_SHA256)
    chem_path = scoped(POOL, 'chem.py', 'casmi26-v4b-models')
    annotations_path = mounted(inputs, POPULARITY, 'pubchemlite_annotations.parquet')
    spec = importlib.util.spec_from_file_location('casmi_public_chemistry', chem_path)
    chem = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chem)

    @lru_cache(maxsize=18000)
    def identify(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError('Frozen terminal candidate no longer parses on the official wheel')
        return chem.score_key(smiles) or Chem.MolToInchiKey(mol)[:14], CalcMolFormula(mol)

    frozen = {name: archived(panel) for name, panel in panels.items()}
    wanted = {identify(smi)[0] for lists, _, _ in frozen.values() for slate in lists.values() for smi in slate} - {''}
    priors, assets = annotation_rows(wanted, pool_path, annotations_path)
    assets['files']['casmi26-v4b-models/chem.py'] = digest(chem_path)
    decisions, coverage, stock_pins = {}, {}, {}
    for name, (rows, stock_pin, spectra) in frozen.items():
        spectra['neutral'] = chem.neutral_mass(spectra.precursor_mz, spectra.adduct)
        neutral = spectra.groupby('molecule_id').neutral.median().dropna().to_dict()
        orders, counts = {}, Counter()
        for mid, slate in sorted(rows.items()):
            if not 1 <= len(slate) <= 25:
                raise ValueError('Expected a terminal MRR@25 shortlist')
            structures = [identify(smiles) for smiles in slate]
            formulas = [formula for _, formula in structures]
            metadata = [priors.get(key, FALLBACK) for key, _ in structures]
            target = neutral.get(mid)
            if target is not None and (not isfinite(target) or target <= 0):
                target = None
            order = score_row(formulas, metadata, target)
            citation_off = score_row(formulas, metadata, target, citation_off=True)
            size = len(slate)
            offset = 1 + int(sha256(f'dennis-v7-doc-guard/2026-12-01/{name}/{mid}'.encode()).hexdigest(), 16) % (size - 1) if size > 1 else 0
            permuted = score_row(formulas, metadata[offset:] + metadata[:offset], target)
            arms = dict(stock=list(range(size)), author=order, head=head_swap(size, order[0]),
                        citation_off_head=head_swap(size, citation_off[0]),
                        permuted_metadata_head=head_swap(size, permuted[0]))
            if any(sorted(choice) != arms['stock'] or formulas[0] != formulas[choice[0]] for choice in arms.values()):
                raise ValueError('Published guard or control altered candidate membership or first-place formula')
            orders[mid] = arms
            counts.update(rows=1, neutral_available=target is not None, annotated=sum(doc != FALLBACK for doc in metadata),
                          candidates=size, any_annotated=any(doc != FALLBACK for doc in metadata))
            for arm, arm_order in arms.items():
                counts[f'{arm}_lists_changed'] += arm_order != arms['stock']
                counts[f'{arm}_head_changed'] += arm_order[0] != 0
        decisions[name], coverage[name], stock_pins[name] = orders, dict(counts), stock_pin
    plan_sha = write_json(out / PLAN, decisions)
    result = dict(status='sealed', policy=POLICY, source=SOURCE, source_cell_sha256=SOURCE_CELL_SHA256,
                  panels=panels, assets=assets, stocks=stock_pins, coverage=coverage, plan_sha256=plan_sha,
                  labels_mounted=False, competition_submission=False, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(seal_sha256=write_json(out / SEAL, result), coverage=coverage)), flush=True)


def grade(panels, blind_pin):
    seal_path = mounted(inputs, BLIND_REF, SEAL)
    seal = json.loads(checked(seal_path, blind_pin).read_bytes())
    if (seal['status'], seal['policy'], seal['panels'], seal['labels_mounted'], seal['competition_submission']) != (
            'sealed', POLICY, panels, False, False):
        raise ValueError('Unexpected independent blind seal')
    orders = json.loads(checked(seal_path.with_name(PLAN), seal['plan_sha256']).read_bytes())
    metrics = {}
    for name, panel in panels.items():
        prior_path = mounted(inputs, panel['score'], panel['score_name'])
        prior = json.loads(checked(prior_path, panel['score_pin']).read_bytes())
        if prior['status'] != 'scored' or prior['rows_sha256'] != panel['rank_pin']:
            raise ValueError('The prior independent rank proof changed')
        if name == 'e18096':
            a = prior['archive']
            proof = (a['ref'], a['seal_sha256'], a['gpu_archive_sha256'])
            if a['stage_files']['koushik_stock.csv'] != seal['stocks'][name]:
                raise ValueError('E18096 labels do not bind frozen terminal')
        else:
            proof = (prior['blind_ref'], prior['blind_seal_sha256'], prior['gpu_archive_sha256'])
        if proof != (panel['ref'], panel['seal'], panel['gpu']):
            raise ValueError('Prior grade does not prove the stock ranking')
        with checked(prior_path.with_name(panel['rank_name']), panel['rank_pin']).open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != panel['cases'] or {row['molecule_id'] for row in rows} != orders[name].keys():
            raise ValueError('Prior score and blind population differ')
        cohorts = defaultdict(list)
        for row in rows:
            mid, rank = row['molecule_id'], int(row[panel['rank_column']])
            arms = orders[name][mid]
            stock = list(range(len(arms['stock'])))
            if arms['stock'] != stock or any(sorted(a) != stock for a in arms.values()) or not 0 <= rank <= len(stock):
                raise ValueError('Frozen ranking plan violates a stock permutation')
            result = dict(molecule_id=mid, scaffold=row.get('scaffold', mid),
                          **{arm: order.index(rank - 1) + 1 if rank else 0 for arm, order in arms.items()})
            cohorts['all'].append(result)
            if arms['head'][0] != 0:
                cohorts['author_head_changed'].append(result)
            if row.get('scaffold_disjoint') == 'True':
                cohorts['prior_strict_scaffold'].append(result)
        metrics[name] = {}
        for cohort, subset in cohorts.items():
            m = {arm: summary(subset, arm, 'stock') for arm in ARMS}
            m.update(head_vs_permuted=summary(subset, 'head', 'permuted_metadata_head'),
                     head_vs_citation_off=summary(subset, 'head', 'citation_off_head'))
            for values in m.values():
                if name == 'e18096':
                    values['paired_query_ci95'] = values.pop('paired_scaffold_ci95')
                for cut in values['cutoffs'].values():
                    cut.update(gained=len(cut['gained']), lost=len(cut['lost']))
            metrics[name][cohort] = m
    result = dict(status='scored', policy=POLICY, blind_sha256=blind_pin, metrics=metrics, coverage=seal['coverage'],
                  provenance_scope={'e18096': 'official identity holdout and prior strict-scaffold subgroup',
                                    'riken80': 'scaffold-isolated policy panel with spectra present in official train'},
                  competition_submission=False, runtime_sha256=digest(Path(__file__)))
    print(json.dumps(dict(result_sha256=write_json(out / RESULT, result), metrics=metrics)), flush=True)


def build(role, out, blind_pin=None, version=1):
    pins = {name: {k: v for k, v in data.items() if k != 'lane'} for name, data in panels_base.panel_pins().items()}
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = {k: globals()[k] for k in ('SEAL', 'PLAN', 'RESULT', 'ARMS', 'POLICY')}
    code = ['import csv,json,math,re,subprocess,sys\nfrom collections import Counter,defaultdict\n'
            'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
            'from math import isfinite\nfrom pathlib import Path\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
            functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')),
            getsource(panels_base.write_json)]
    if role == 'blind':
        constants.update(ARCHIVE_SEAL=stage.ARCHIVE_SEAL, GPU_MANIFEST=stage.GPU_MANIFEST,
                         BRIDGE_SEAL=riken.base.BRIDGE_SEAL)
        constants.update({k: globals()[k] for k in ('SOURCE', 'SOURCE_CELL_SHA256', 'POOL', 'POOL_SHA256',
                                                   'POPULARITY', 'FIELDS', 'FALLBACK', 'MASS')})
        code.extend([common['METRIC_BOOTSTRAP'], functions(HERE / 'npx_head_protection.py', ('rankings',)),
                     *map(getsource, (scoped, archived, annotation_rows, score_row, head_swap, blind))])
        mounts = [panel[field] for panel in pins.values() for field in ('ref', 'bridge')]
        sets = [common['WHEEL'] + '/1', POOL, POPULARITY]
        outputs, entry = [SEAL, PLAN], f'blind({pins!r})'
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Require exact sealed remote orders')
        constants.update(BLIND_REF=f'{OWNER}/{SLUG}-blind/1')
        code.extend((functions(HERE / 'npx_head_protection.py', ('summary',)), getsource(grade)))
        mounts, sets = [constants['BLIND_REF'], *(panel['score'] for panel in pins.values())], []
        outputs, entry = [RESULT], f'grade({pins!r}, {blind_pin!r})'
    slug = SLUG + '-' + role
    text = '\n\n'.join((*code, '\n'.join(f'{key}={value!r}' for key, value in constants.items()), entry)) + '\n'
    compile(text, slug, 'exec')
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    kernel_sources=mounts, dataset_sources=sets, docker_image=common['IMAGE'])
    return write_package(out, metadata, text.encode(), dict(stage=role, device='CPU', outputs=outputs), version=version)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('blind', 'grade'))
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--blind-pin')
    cli.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
