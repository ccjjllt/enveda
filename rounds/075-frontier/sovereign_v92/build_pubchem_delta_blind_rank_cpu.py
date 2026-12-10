"""Blindly rank full PubChem candidates absent by literal from the old mass window."""

import argparse
import json
from pathlib import Path
import sys

from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP
from build_e217_paired_scan_cpu import PANEL_SOURCES, RUNNER as PAIR, SCORER_SOURCE, pick_functions
from build_missing_catalogue_cpu import RUNNER as CATALOGUE
from build_negative_ion_odds_cpu import RUNNER as ODDS, WIDE_PRIOR
from build_pubchem_bulk_assets_cpu import NAMES, SLUG as ASSETS
from build_top5_exclusive_fragments_cpu import RUNNER as EXCLUSIVE
from run_phase6a_5panel_cpu import CPU_IMAGE, PHASE6A_RUNNER


SLUG = 'enveda-075-wave79-pubchem-delta-blind-rank'
ROOT = Path(__file__).resolve().parents[1]

RUNNER = r'''
from collections import Counter
import gzip
from hashlib import file_digest
import heapq
from tempfile import TemporaryDirectory

import torch
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

PROTON = 1.007276466621
BUDGET = 96
VIEWS = ('real', 'paired', 'wrong')
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def verify(path, expected):
    with path.open('rb') as source:
        if file_digest(source, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected source digest: {path.name}')
    return path


def prepare(archive):
    cases = {}
    for panel, mount in PANELS.items():
        root = find_file(mount, 'koushik_stock.csv').parent
        before = read_csv_rankings(root / 'submission_before_vt.csv')
        stock = read_csv_rankings(root / 'koushik_stock.csv')
        virtual = root / 'vt_lists.json'
        extra = json.loads(virtual.read_bytes()) if virtual.is_file() else {}
        frame = pd.read_parquet(root / 'effective_query_spectra.parquet')
        scans, bank = pair_queries(frame)
        proton = frame[frame.adduct.isin(('[M+H]+', '[M+H]1+'))]
        centers = proton.groupby('molecule_id').precursor_mz.median() - PROTON
        for mid, case in archive[panel].items():
            old = case['slates']['vtchk_v90s2_e1']
            matches = resolve(old[:5], (stock[mid], before[mid], (extra.get(mid) or {}).get('smiles', ())))
            forms = list(dict.fromkeys(f for text, f in matches if text and f))[:3]
            hints = {f: [FINGERPRINT.GetFingerprint(Chem.MolFromSmiles(text)) for text, formula in matches
                         if formula == f and text] for f in forms}
            real = scans.get(mid, [])[:6]
            comparable, wrong = matched(mid, real, bank)
            library = case['meta']['library_max']
            cases[panel, mid] = dict(base=old, center=centers.get(mid), hints=hints, guarded=library is None
                                    or library >= .825 or case['meta']['apex_hit'],
                                    spectra=dict(real=[s[-1] for s in real], paired=comparable, wrong=wrong))
    if len(cases) != 217:
        raise ValueError('Expected exactly 217 historical cases')
    return cases


def cids_for_formulas(path, formulas):
    wanted = {formula.encode(): formula for formula in formulas}
    selected, n = {}, 0
    with gzip.open(path, 'rb') as source:
        for n, row in enumerate(source, 1):
            cid, _, payload = row.partition(b'\t')
            if not payload.startswith(b'InChI=1S/'):
                continue
            formula, _, _ = payload[9:].partition(b'/')
            key = wanted.get(formula)
            if key:
                selected[int(cid)] = key
    print('[pubchem-delta-rank] formula-filtered catalogue', n, len(selected), flush=True)
    return selected, n


def shortlist(path, scheme, cases, old_index):
    mass, offsets, text, _, _ = old_index
    by_formula = defaultdict(list)
    for key, row in cases.items():
        center = row['center']
        row['candidates'] = {arm: [] for arm in ('analog','hash')}
        if center is None or not math.isfinite(center) or not row['spectra']['real'] or row['guarded']:
            continue
        low, high = np.searchsorted(mass, [center * (1. - 1e-5), center * (1. + 1e-5)])
        row['old_literals'] = {bytes(text[int(offsets[i]):int(offsets[i + 1])]) for i in range(low, high)}
        for formula, hints in row['hints'].items():
            by_formula[formula].append((row, hints))
    counts, n = Counter(), 0
    with gzip.open(path, 'rb') as source:
        for n, row in enumerate(source, 1):
            cid_text, _, text = row.rstrip(b'\n').partition(b'\t')
            cid = int(cid_text)
            formula = scheme.get(cid)
            if formula is None:
                continue
            for_case = [(case,hints) for case,hints in by_formula[formula] if text not in case['old_literals']]
            if not for_case:
                continue
            # Exact literal novelty is screened here. Metric identities are de-duplicated after proposal scoring.
            literal = text.decode('ascii', errors='replace')
            mol = Chem.MolFromSmiles(literal)
            if mol is None or CalcMolFormula(mol) != formula:
                counts['unreadable_or_formula_changed'] += 1
                continue
            weight = ExactMolWt(mol)
            fp = FINGERPRINT.GetFingerprint(mol)
            random_order = int.from_bytes(hashlib.sha256(cid_text).digest()[:8], 'big') / (1 << 64)
            for case,hints in for_case:
                if abs(weight - case['center']) > case['center'] * 1e-5:
                    continue
                counts['eligible_window_hits'] += 1
                similarity = max(DataStructs.BulkTanimotoSimilarity(fp,hints))
                for arm, score in (('analog',similarity),('hash',random_order)):
                    heap = case['candidates'][arm]
                    item = (score, -cid, literal)
                    if len(heap) < BUDGET:
                        heapq.heappush(heap, item)
                    elif item > heap[0]:
                        heapq.heapreplace(heap,item)
    print('[pubchem-delta-rank] filtered catalogue', n, json.dumps(dict(counts)), flush=True)
    return dict(counts), n


def rank_cases(cases, scorer):
    rows = []
    for (panel,mid),case in cases.items():
        choices = {}
        for arm, candidates in case['candidates'].items():
            items = {}
            for _,_,literal in sorted(candidates, reverse=True):
                record = candidate_identity(literal)
                if record and record[0] not in case['base']:
                    items.setdefault(record[0],literal)
            choices[arm] = items
        union = choices['analog'] | choices['hash']
        ranks = {}
        for view, spectra in case['spectra'].items():
            scores = dict(zip(union, scorer.score_candidates(spectra,list(union.values())), strict=True)) if spectra and union else {}
            ranks[view] = {arm: sorted((key for key in values if key in scores and math.isfinite(scores[key])),
                                       key=lambda key: (-float(scores[key]),key)) for arm,values in choices.items()}
        rows.append(dict(panel=panel,mid=mid, base=case['base'], votes=ranks))
    return rows


def rr(order, key):
    return 1. / (order.index(key) + 1) if key in order else 0.


asset = find_file(ASSET_SLUG, 'pubchem_bulk_assets.json')
manifest = json.loads(asset.read_bytes())
if manifest['status'] != 'MATERIALIZED' or manifest['competition_inputs'] or set(manifest['files']) != set(NAMES):
    raise ValueError('Expected the independently downloaded public PubChem release')
paths = {name: verify(asset.with_name(name), manifest['files'][name]['compressed_sha256']) for name in NAMES}
archive = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
cases = prepare(archive)
formulas = {f for case in cases.values() if not case['guarded'] and case['spectra']['real'] for f in case['hints']}
selected, n_inchi = cids_for_formulas(paths[NAMES[0]], formulas)
counts, n_smiles = shortlist(paths[NAMES[1]], selected, cases, open_pubchem())
if min(n_inchi,n_smiles) < 100_000_000:
    raise ValueError('Incomplete public catalogue scan')
del selected
for case in cases.values():
    case.pop('old_literals',None)

checkpoint = verify(find_file(V90_MOUNT, 'best_validation_model.pt'), V90_SHA)
with TemporaryDirectory(prefix='pubchem-delta-v90-') as root:
    module_dir = Path(root)
    for name, source in V90_MODULES.items():
        (module_dir / name).write_text(source)
    sys.path.insert(0, str(module_dir))
    from inference_v90 import ScorerV90
    torch.set_num_threads(4)
    scorer = ScorerV90(checkpoint.parent, checkpoint=checkpoint.name, device='cpu')
    rows = rank_cases(cases, scorer)
sealed = json.dumps(rows,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()
(OUT / 'pubchem_delta_rank_blind.json').write_bytes(sealed)
print('[pubchem-delta-rank] sealed', hashlib.sha256(sealed).hexdigest(), flush=True)

compact = find_file('casmi26-e180-not-in-train','e180_not_in_train.parquet')
truth = {panel: labels(mount,compact)[0] for panel,mount in PANELS.items()}
total = defaultdict(Counter)
for row in rows:
    key = truth[row['panel']][row['mid']][0]
    base = row['base']
    for fold in (row['panel'],'enveda'):
        stats = total[fold]
        stats['n'] += 1
        for view, arms in row['votes'].items():
            for arm, ranking in arms.items():
                prefix = view + '_' + arm
                stats[prefix + '_proposals'] += bool(ranking)
                stats[prefix + '_top25'] += key in ranking[:25]
                stats[prefix + '_new_top25'] += key not in base and key in ranking[:25]
                if ranking:
                    extended = (base[:4] + ranking[:1] + base[4:])[:25]
                    stats[prefix + '_insert5_rr_sum'] += rr(extended,key) - rr(base,key)
                    stats[prefix + '_insert5_recovered'] += key not in base and key in extended
for stats in total.values():
    for view in VIEWS:
        for arm in ('analog', 'hash'):
            prefix = view + '_' + arm
            stats[prefix + '_insert5_mrr_delta'] = stats.pop(prefix + '_insert5_rr_sum', 0.) / stats['n']
report = dict(status='SCORED',competition_submission=False,source=manifest['files'],budget=BUDGET,
              prediction_sha256=hashlib.sha256(sealed).hexdigest(),formulas=len(formulas), counts=counts,
              rows=[n_inchi,n_smiles],grades={name:dict(value) for name,value in total.items()},
              elapsed_s=round(time.monotonic()-START,3))
(OUT / 'pubchem_delta_rank_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('[pubchem-delta-rank] complete', json.dumps(report['grades']), flush=True)
'''


def build(out):
    sys.path.insert(0, str(ROOT / 'scorer_v92_graph'))
    from pack_terminal_eval_kaggle_v92 import RUNNER as TERMINAL, V90_SHA

    helpers = '\n'.join((pick_functions(PAIR, ('find_file',)),
                         pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf', 'peak_signature'))))
    modules = {f'{name}_v90.py': (ROOT / 'scorer_v90' / f'{name}_v90.py').read_text()
               for name in ('features','model','inference')}
    settings = dict(HELPERS=helpers, ASSET_SLUG=ASSETS, NAMES=NAMES, REBASE_SHA=REBASE_SHA,
                    REBASE_MOUNT=REBASE.split('/')[1], V90_SHA=V90_SHA, V90_MOUNT=SCORER_SOURCE.split('/')[1],
                    V90_MODULES=modules, PRIOR_MOUNT=WIDE_PRIOR.split('/')[1],
                    PANELS={panel: ref.split('/')[1] for panel,ref in PANEL_SOURCES.items()})
    preamble = DEEP.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    header = '\n'.join(f'{key} = {value!r}' for key,value in settings.items())
    code = '\n'.join((header, preamble, pick_functions(ATTRITION, ('read_pin',)),
                      pick_functions(EXCLUSIVE, ('candidate_identity','resolve','read_csv_rankings')),
                      pick_functions(CATALOGUE, ('labels',)), pick_functions(ODDS, ('open_pubchem',)),
                      pick_functions(TERMINAL, ('energy','pair_queries','matched')), RUNNER))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(code)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    enable_tpu=False, docker_image=CPU_IMAGE, competition_sources=[],
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1','aryanawasthiteykik/casmi26-e180-not-in-train/2',WIDE_PRIOR],
                    kernel_sources=[f'qingyu1232/{ASSETS}/1',REBASE,SCORER_SOURCE,*PANEL_SOURCES.values()])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(metadata['id'],len(code),out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
