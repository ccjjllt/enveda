"""Deploy the two validated e160 policies on the exact Sanpier v1 pipeline."""

import argparse
import base64
from hashlib import sha256
import json
import lzma
from pathlib import Path

from build_0531_e160_regrade import BODY
from build_0531_held_replay import SOURCE_SHA
from build_e217_paired_scan_cpu import pick_functions
from run_phase6a_5panel_cpu import PHASE6A_RUNNER


SLUG = 'enveda-075-wave159-0531-e160-guarded'
EXTENDED_SLUG = 'enveda-075-wave164-0531-e160-cross-formula'
REPORT_SHA = 'f5e2e7289864cf6b405f67cd53aa786ccf7036639e131a9e0135570d39fdf3fb'


POLICY = '''
def protected_e160(stock, stage, ice, glacier, eligible, mode):
    eligible = set(eligible) & set(stock) & set(stage)
    maps = {mid: dict(zip(map(metric, stock[mid]), stock[mid], strict=True)) for mid in sorted(eligible)}
    maps = {mid: items for mid, items in maps.items() if len(items) == len(stock[mid])}
    choices = propose(maps, ice, glacier)['agree_head'][:15] if mode != 'tail' else []
    moves = {mid: pos for _, mid, pos in choices}
    result = {mid: order.copy() for mid, order in stock.items()}
    for mid, by_key in maps.items():
        order = list(by_key)
        head = order[0]
        if mode != 'head':
            retained = [metric(smiles) for smiles in stage[mid]]
            reranked = list(dict.fromkeys([head, *(k for k in retained if k in by_key), *order]))
        else:
            reranked = order.copy()
        if mid in moves:
            next_head = order[moves[mid]]
            swap = reranked.index(next_head)
            reranked[0], reranked[swap] = reranked[swap], reranked[0]
        assert len(reranked) == len(order) and set(reranked) == set(order)
        result[mid] = [by_key[key] for key in reranked]
    return result, moves
'''


CROSS_FORMULA_POLICY = '''
def protonated_cases(path):
    frame = pd.read_parquet(path, columns=['molecule_id', 'adduct', 'precursor_mz'])
    mass = pd.to_numeric(frame.precursor_mz, errors='coerce')
    valid = frame.adduct.eq('[M+H]+') & np.isfinite(mass) & mass.gt(1.007276466621)
    return set(frame.loc[valid, 'molecule_id'].astype(str))


@lru_cache(maxsize=18000)
def has_neutral_mass(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) != 1:
        return False
    mass = rdMolDescriptors.CalcExactMolWt(molecule)
    return math.isfinite(mass) and mass > 0


def cross_formula_e160(orders, ice, glacier, eligible, prior_moves):
    offers = []
    for mid in sorted(set(eligible) & set(orders) - set(prior_moves)):
        literals = orders[mid]
        keys = list(map(metric, literals))
        if len(keys) < 2 or len(set(keys)) != len(keys) or not has_neutral_mass(literals[0]):
            continue
        head = formula(literals[0])
        a = standardized(ice.get(mid, {}), keys)
        b = standardized(glacier.get(mid, {}), keys)
        concordance = np.minimum(a-a[0], b-b[0])
        positions = [i for i in range(1, min(len(keys), 5))
                     if np.isfinite(concordance[i]) and concordance[i] > 0
                     and has_neutral_mass(literals[i]) and formula(literals[i]) != head]
        if positions:
            i = max(positions, key=lambda j: (concordance[j], -j))
            offers.append((float(concordance[i]), mid, i))
    selected = sorted(offers, key=lambda row: (-row[0], row[1]))[:15]
    for _, mid, i in selected:
        order = orders[mid]
        order[0], order[i] = order[i], order[0]
    return {mid: i for _, mid, i in selected}
'''


OVERLAY = r'''
def _enveda_read_orders(path):
    import csv
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['molecule_id', 'smiles']
        rows = list(reader)
    orders = {r['molecule_id']: r['smiles'].split(';') for r in rows}
    assert len(rows) == len(orders) and all(1 <= len(order) <= 25 and all(order) for order in orders.values())
    return orders


def _enveda_e160_overlay():
    import csv
    baseline = ROOT / 'submission.csv'
    original = baseline.read_bytes()
    original_sha = hashlib.sha256(original).hexdigest()
    report = dict(mode=_ENVEDA_E160_MODE, rerun=bool(IS_RERUN), status='fallback', base_sha256=original_sha)
    try:
        if _C2_E160_STATE['_audit']['status'] != 'applied':
            raise ValueError('e160 inference did not finish')
        stock = _enveda_read_orders(baseline)
        prior = _enveda_read_orders(ROOT / 'submission_pre_strat.csv')
        if list(stock) != SAMPLE_IDS or set(prior) != set(stock):
            raise ValueError('E160 and final row rosters differ')
        c2_audit = json.loads((ROOT / 'c2a_real_audit.json').read_bytes())
        kept_c2 = {str(r['mid']) for r in c2_audit.get('fired', [])} if c2_audit.get('written') else set()
        if len(kept_c2) != c2_audit.get('written', 0):
            raise ValueError('C2 action count differs from its protected roster')
        eligible = _weak_group(str(ROOT)) - kept_c2
        ice, ice_sha = read_member(ROOT, 'ice_work', 'ice_out.json')
        glacier, gl_sha = read_member(ROOT, 'gl_work', 'gl_out.json')
        updated, moves = protected_e160(stock, prior, ice, glacier, eligible, _ENVEDA_E160_MODE)
        changed = {mid for mid in stock if stock[mid] != updated[mid]}
        assert changed <= eligible and set(moves) <= changed
        assert {mid for mid in changed if stock[mid][0] != updated[mid][0]} == set(moves)
        if any(set(updated[mid]) != set(stock[mid]) for mid in changed):
            raise ValueError('E160 changed the candidate set')
        report.update(status='verified', rows=len(stock), eligible=len(eligible), protected_c2=len(kept_c2),
                      ice_sha256=ice_sha, glacier_sha256=gl_sha, changed=len(changed), head_swaps=len(moves))
        if changed and IS_RERUN:
            temp = baseline.with_suffix('.e160_tmp')
            with temp.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('molecule_id', 'smiles'))
                writer.writerows((mid, ';'.join(updated[mid])) for mid in stock)
            temp.replace(baseline)
    except (AssertionError, OSError, KeyError, NameError, RuntimeError, ValueError, TypeError) as exc:
        if baseline.read_bytes() != original or not IS_RERUN:
            raise
        report.update(reason=type(exc).__name__, detail=str(exc)[:240])
    report['final_sha256'] = hashlib.sha256(baseline.read_bytes()).hexdigest()
    (ROOT / 'e160_guarded_submission_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print('E160 guarded:', report, flush=True)


_enveda_e160_overlay()
'''


def runtime():
    shared = pick_functions(BODY, ('formula', 'read_member', 'standardized', 'propose'))
    chemistry = pick_functions(PHASE6A_RUNNER, ('official_digest_and_scaf',))
    return ("from functools import lru_cache\n"
            "from rdkit import Chem\n"
            "from rdkit.Chem import rdMolDescriptors\n"
            "from rdkit.Chem.MolStandardize import rdMolStandardize\n"
            "from rdkit.Chem.Scaffolds import MurckoScaffold\n"
            "_TAUT = rdMolStandardize.TautomerEnumerator()\n\n"
            "@lru_cache(maxsize=18000)\n"
            "def metric(smiles):\n    return official_digest_and_scaf(smiles)[0]\n\n"
            + chemistry + '\n\n' + shared + '\n\n' + POLICY)


def build(parent, report, out, mode):
    metadata = json.loads((parent / 'kernel-metadata.json').read_bytes())
    raw = (parent / metadata['code_file']).read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA or sha256(report.read_bytes()).hexdigest() != REPORT_SHA:
        raise ValueError('Expected Sanpier v1 and the exact Wave-154 held score')
    book = json.loads(raw)
    assert '000-v66ag-proof.json' in ''.join(book['cells'][-1]['source'])
    overlay = OVERLAY
    policy = runtime()
    if mode == 'extended':
        policy += CROSS_FORMULA_POLICY
        hook = '        changed = {mid for mid in stock if stock[mid] != updated[mid]}'
        assert overlay.count(hook) == 1
        overlay = overlay.replace(hook, """        protonated = protonated_cases(ROOT / 'effective_query_spectra.parquet')
        cross_moves = cross_formula_e160(updated, ice, glacier, eligible & protonated, moves)
        moves.update(cross_moves)
        report['cross_formula_swaps'] = len(cross_moves)
""" + hook)
    source = f'_ENVEDA_E160_MODE = {mode!r}\n' + policy + overlay
    compile(source, SLUG, 'exec')
    encoded = base64.b85encode(lzma.compress(source.encode())).decode()
    entry = ("import lzma as _e160_lz, base64 as _e160_pack\n"
             f"exec(_e160_lz.decompress(_e160_pack.b85decode({encoded!r})).decode(), globals())\n")
    book['cells'].insert(-1, dict(cell_type='code', execution_count=None, id='enveda-e160-guarded',
                                 metadata={}, outputs=[], source=entry))
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    payload = json.dumps(book, ensure_ascii=False, separators=(',', ':')).encode()
    if len(payload) >= 1_000_000:
        raise ValueError('Kaggle source exceeds the size limit')
    metadata.pop('id_no')
    slug = SLUG if mode == 'joint' else EXTENDED_SLUG if mode == 'extended' else f'{SLUG}-{mode}'
    metadata.update(id='zhuating/' + slug, title=slug, code_file='run.ipynb', is_private=True, enable_internet=False)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.ipynb').write_bytes(payload)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], sha256(payload).hexdigest(), len(payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'report', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mode', choices=('joint','head','tail','extended'), default='joint')
    build(**vars(parser.parse_args()))
