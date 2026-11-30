"""Freeze and independently grade a native-adduct single-bond fragment probe."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import native_adduct_listwise_probe as listwise
import native_adduct_pubchem_decoy_census as census

ROOT = Path(__file__).resolve().parents[3]
SLUG = 'enveda-075-e180-native-fragment-probe'
IONS = (*listwise.IONS, '[M+NH4]+')
WATER_LOSS = {'[M-H2O+H]+': 1, '[M-2H2O+H]+': 2, '[M-H2O-H]-': 1, '[M+NH4]+': 0}
OFFSETS = (-.070, -.035, 0., .035, .070)
ARMS = ('c34', 'fragment', 'fused', 'shift_minus_fused', 'shift_plus_fused', 'paired_fused', 'wrong_fused')
BLIND = 'native_fragment_blind.json'
BLIND_SEAL = 'native_fragment_blind_seal.json'
PRED = 'native_fragment_predictions.json'
PRED_SEAL = 'native_fragment_prediction_seal.json'
SCORE = 'native_fragment_score.json'
ROWS = 'native_fragment_score_rows.csv'
MAX_SCANS = 16
POLICY = (
    'Fixed authentic validation acquisitions, 17 same-formula candidates per window, each in 10 ppm. '
    'Only acyclic heavy-atom single bonds, neutral closed-shell carbon-containing loss and remainder, and '
    'allowed +H/-H cap. The pre-existing water deficit can be apportioned to either side only where '
    'both side formulas remain valid. Ammonium is treated as protonated product after ammonia loss. '
    'Align at measured precursor minus measured fragment, use exclusive square-root intensity support, '
    'subtract neighboring 35 mDa shift support. Equal weights on query-standardized original C34 and '
    'fragment evidence. For the paired arm, match nearest distinct-component same-ion donor within 10 Da '
    'and truncate both to the same scan and peak counts. No structure or spectrum fit.'
)


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def signed(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Frozen input digest differs: {path.name}')
    return path


def emit(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n')
    return digest(path)


def artifact(ref, filename):
    namespace = ref.split('/')[1]
    path, = (x for x in INPUT.rglob(filename) if namespace in x.parts)
    return path


def clean_views(scans):
    import math

    result, seen = [], set()
    for row in scans:
        mass = float(row['precursor_mz'])
        ion = row['adduct']
        if row['ionization_mode'] != ('positive' if ion.endswith('+') else 'negative') or not math.isfinite(mass):
            raise ValueError('Frozen acquisition ion or mass changed')
        peaks = tuple((float(mz), float(a)) for mz, a in zip(row['ms2_mzs'], row['ms2_normalized_intensities'], strict=True)
                      if math.isfinite(mz) and math.isfinite(a))
        key = mass, peaks
        if key in seen:
            continue
        seen.add(key)
        used = peaks_for_ranking(dict(precursor_mz=mass, peaks=peaks))
        if len(used) >= 6:
            result.append([mass, used])
        if len(result) == MAX_SCANS:
            break
    return result


def freeze(out, pins):
    import math
    import numpy as np
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
    from time import monotonic
    import sys

    start = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Competition chemistry requires fixed RDKit')
    feature_path = signed(artifact(pins['feature'], FEATURE_SEAL), pins['feature_sha'])
    decoy_path = signed(artifact(pins['decoy'], CASE_SEAL), pins['decoy_sha'])
    feature, decoy = (json.loads(p.read_bytes()) for p in (feature_path, decoy_path))
    if (feature['status'] != 'sealed' or feature['stage'] != 'full' or decoy['status'] != 'sealed'
            or not audited(feature) or not audited(decoy) or not decoy['fold_disjoint']
            or any(decoy['fold_zero_intersections'].values()) or decoy['pubchem_index'] != pins['index']
            or decoy['allowed_physical_ids_sha256'] != feature['output_files'][ALLOWED_IDS]
            or decoy['c34_bits_sha256'] != feature['base_bits_sha256'] or decoy['packed_bitorder'] != 'big'):
        raise ValueError('Candidates are not the same fold- and panel-isolated feature source')
    roster = pq.read_table(signed(feature_path.with_name(FEATURE_ROSTER), feature['output_files'][FEATURE_ROSTER])).to_pylist()
    by_group = {(r['molecule_id'], r['adduct']): i for i, r in enumerate(roster)}
    if len(by_group) != len(roster) or len(roster) != feature['encoded_groups']:
        raise ValueError('Feature roster is not unique')
    with np.load(signed(feature_path.with_name(FEATURE_ARRAY), feature['output_files'][FEATURE_ARRAY]), allow_pickle=False) as data:
        logits, positive, bits = data['logit'], data['true_fp'], data['bits']
    if logits.shape != (len(roster), N_BITS) or bits.shape != (N_BITS,) or not np.isfinite(logits).all():
        raise ValueError('Frozen C34 arrays changed')

    inputs = feature['input_pins']['inventory_files']
    spectra_name, pool_name = 'native_training_spectra.parquet', 'native_decoy_pool.parquet'
    groups = defaultdict(list)
    for row in pq.read_table(signed(artifact(pins['inventory'], spectra_name), inputs[spectra_name])).to_pylist():
        groups[row['molecule_id'], row['adduct']].append(row)
    structures = {r['molecule_id']: r['smiles'] for r in pq.read_table(
        signed(artifact(pins['inventory'], pool_name), inputs[pool_name])).to_pylist()}
    stores = {prefix: (mass, offsets, encoded) for prefix, mass, offsets, encoded in read_stores(INPUT)}
    source = locate(INPUT, 'chem.py', pins['chem_assets'].split('/')[1], 'casmi26-v3-models', 'casmi')
    signed(source, decoy['raw_fingerprint_helper_sha256'])
    sys.path.insert(0, str(source.parents[1]))
    from casmi import chem

    candidates = defaultdict(dict)
    for r in pq.read_table(signed(decoy_path.with_name(CASE_POOL), decoy['output_files'][CASE_POOL])).to_pylist():
        if r['split'] != 'validation' or r['adduct'] not in IONS:
            continue
        key = r['molecule_id'], r['adduct']
        idx = by_group[key]
        meta = roster[idx]
        cid = r['candidate_id']
        mass, offsets, encoded = stores[r['source_tier']]
        pos = int(r['source_row'])
        if (not 0 <= pos < len(mass) or not meta['truth_in_10ppm'] or meta['split'] != 'validation'
                or cid in candidates[key] or cid == meta['true_candidate_id'] or meta['neutral_formula'] != r['neutral_formula']):
            raise ValueError('Unexpected within-window structure identity')
        text = encoded[int(offsets[pos]):int(offsets[pos+1])].tobytes().decode('utf8')
        mol = Chem.MolFromSmiles(text)
        if (mol is None or CalcMolFormula(mol) != meta['neutral_formula']
                or not math.isclose(CalcExactMolWt(mol), r['calc_neutral_mass'], abs_tol=1e-7, rel_tol=0)):
            raise ValueError('Frozen PubChem physical row is not recoverable')
        center = meta['measured_neutral_mass_da']
        tolerance = (center + SHIFTS[key[1]]) * 1e-5
        if abs(r['calc_neutral_mass'] - center) > tolerance or abs(mass[pos] - center) > tolerance:
            raise ValueError('Recovered row is outside the same-formula measured mass window')
        candidates[key][cid] = text, r['packed_c34_fp']

    payload = []
    for key, group in sorted(candidates.items()):
        idx = by_group[key]
        r = roster[idx]
        mid, ion = key
        if len(group) != 16 or len(groups[key]) != r['scans_available']:
            raise ValueError('Expected 16 negative fingerprints and frozen real scans')
        group[r['true_candidate_id']] = structures[mid], positive[idx].tobytes()
        slate = []
        for cid, (text, packed) in sorted(group.items()):
            fp = chem.raw_fingerprint(text)
            if fp is None or np.packbits(fp[bits].astype(np.uint8), bitorder='big').tobytes() != packed:
                raise ValueError('Exact selected C34 fingerprint does not match the sealed identity')
            slate.append((cid, text, packed))
        raw = np.frombuffer(b''.join(packed for _, _, packed in slate), dtype=np.uint8).reshape(17, -1)
        raw = np.unpackbits(raw, count=N_BITS, axis=1, bitorder='big')
        base = np.einsum('gkb,gb->gk', raw[None], logits[idx:idx+1])[0]
        payload.append(dict(molecule_id=mid, adduct=ion, split_group=r['split_group'],
                            center=r['measured_neutral_mass_da'], scans=clean_views(groups[key]),
                            candidates=[[cid, text, float(score)] for (cid, text, _), score in zip(slate, base, strict=True)]))
    sizes = Counter(row['adduct'] for row in payload)
    if sizes != dict(pins['sizes']):
        raise ValueError(f'Validation groups changed: {sizes}')
    pin = emit(out / BLIND, payload)
    emit(out / BLIND_SEAL, dict(status='sealed', blind_sha256=pin, windows=len(payload), sizes=sizes,
                                identities=len({r['molecule_id'] for r in payload}), candidates=len(payload) * 17,
                                pins=pins, seconds=monotonic()-start, scope='No target or candidate role exported.'))


def loss_formulas(smiles):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if (mol is None or len(Chem.GetMolFrags(mol)) != 1 or any(
            a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons()
            or a.GetSymbol() not in ELEMENT_MASS or a.GetSymbol() == 'H' for a in mol.GetAtoms())):
        return None
    atoms = [Counter({a.GetSymbol(): 1, 'H': a.GetTotalNumHs()}) for a in mol.GetAtoms()]
    total = sum(atoms, Counter())
    adjacency = [tuple(n.GetIdx() for n in a.GetNeighbors()) for a in mol.GetAtoms()]
    universe = set(range(len(atoms)))
    cuts = set()
    names = tuple(ELEMENT_MASS)
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        initial, blocked = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        visited, stack = {blocked}, [initial]
        while stack:
            idx = stack.pop()
            if idx not in visited:
                visited.add(idx)
                stack.extend(j for j in adjacency[idx] if j not in visited)
        left = visited - {blocked}
        for side in (left, universe - left):
            component = sum((atoms[idx] for idx in side), Counter())
            for hydrogen in (-1, 1):
                loss = component.copy()
                loss['H'] += hydrogen
                if 0 <= loss['H'] <= total['H']:
                    rest = total - loss
                    if neutral_dbe_valid(loss) and neutral_dbe_valid(rest):
                        cuts.add(tuple(loss[e] for e in names))
    return total, sorted(cuts)


def losses(cut, ion):
    import math

    def deficit_ok(part, n):
        return part['H'] >= 2*n and part['O'] >= n

    total, options = cut
    parent = math.fsum(ELEMENT_MASS[e] * total[e] for e in ELEMENT_MASS) + SHIFTS[ion]
    proton = -PROTON if ion.endswith('-') else PROTON
    waters = WATER_LOSS[ion]
    masses = set()
    for at in options:
        lost = Counter(dict(zip(ELEMENT_MASS, at, strict=True)))
        remain = total - lost
        for count in range(waters + 1):
            if not (deficit_ok(remain, count) and deficit_ok(lost, waters-count)):
                continue
            fragment = math.fsum(ELEMENT_MASS[e] * remain[e] for e in ELEMENT_MASS) + proton - count*WATER
            loss = parent - fragment
            if fragment >= 35 and loss >= 15:
                masses.add(loss)
    return sorted(masses)


def physical(theory, views):
    from bisect import bisect_left
    import numpy as np

    scores = np.zeros((len(OFFSETS), len(theory)))
    for precursor, peaks in views:
        weight_total = sum(intensity for _, intensity in peaks)
        for mz, intensity in peaks:
            tolerance = min(.015, max(.003, mz*20e-6))
            for row, shift in enumerate(OFFSETS):
                target = precursor - mz + shift
                supports = []
                for c, candidates in enumerate(theory):
                    j = bisect_left(candidates, target - tolerance)
                    if j < len(candidates) and candidates[j] <= target + tolerance:
                        supports.append(c)
                if len(supports) == 1:
                    scores[row, supports[0]] += intensity / weight_total
    if views:
        scores /= len(views)
    return scores[1:4] - .5*(scores[:3]+scores[2:])


def predict(out, ref, pin):
    import numpy as np
    from functools import lru_cache
    from time import monotonic
    from rdkit import RDLogger, rdBase

    start = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the fixed chemistry release')
    path = signed(artifact(ref, BLIND_SEAL), pin)
    seal = json.loads(path.read_bytes())
    groups = json.loads(signed(path.with_name(BLIND), seal['blind_sha256']).read_bytes())
    if seal['status'] != 'sealed' or len(groups) != seal['windows']:
        raise ValueError('Missing frozen anonymous slate')
    cached = lru_cache(maxsize=4096)(loss_formulas)
    rows = []
    for r in groups:
        cid, texts, raw = zip(*r['candidates'], strict=True)
        base = np.asarray(raw)
        cuts = [cached(text) for text in texts]
        enabled = all(x is not None for x in cuts) and bool(r['scans'])
        theory = [losses(x, r['adduct']) for x in cuts] if enabled else [[] for _ in cid]
        scans = r['scans']
        donors = [(abs(r['center']-other['center']), other['molecule_id'], other) for other in groups
                  if other['molecule_id'] != r['molecule_id'] and other['split_group'] != r['split_group']
                  and other['adduct'] == r['adduct'] and other['scans']]
        partner = min(donors, key=lambda t: t[:2]) if donors and enabled else None
        if partner is not None and partner[0] > 10.:
            partner = None

        def zscore(v):
            return (v - v.mean()) / max(1e-6, float(v.std()))

        def fused(x):
            return .5 * (zscore(base) + zscore(x))

        def order(x):
            return [cid[i] for i in np.argsort(-x, kind='stable')]

        control, real, plus = physical(theory, scans)
        pred = dict(c34=order(base), fragment=order(real) if np.ptp(real)>0 else order(base),
                    fused=order(fused(real)), shift_minus_fused=order(fused(control)), shift_plus_fused=order(fused(plus)),
                    paired_fused=None, wrong_fused=None)
        pairs, peak_pairs = 0, 0
        if partner is not None:
            paired, mismatched = [], []
            for left, right in zip(scans, partner[2]['scans']):
                n = min(len(left[1]), len(right[1]))
                paired.append([left[0], left[1][:n]])
                mismatched.append([right[0], right[1][:n]])
                peak_pairs += n
            pairs = len(paired)
            pred['paired_fused'] = order(fused(physical(theory, paired)[1]))
            pred['wrong_fused'] = order(fused(physical(theory, mismatched)[1]))
        rows.append(dict(molecule_id=r['molecule_id'], adduct=r['adduct'], rankings=pred,
                         supported=enabled, nonconstant=bool(np.ptp(real)>0), fragment_counts=[len(x) for x in theory],
                         paired_donor=partner[1] if partner else None, distance=partner[0] if partner else None,
                         matched_scans=pairs, matched_peaks=peak_pairs, scans=len(scans)))
    pred_pin = emit(out / PRED, rows)
    emit(out / PRED_SEAL, dict(status='sealed', prediction_sha256=pred_pin, freeze_ref=ref, freeze_sha256=pin,
                               windows=len(rows), enabled=sum(r['supported'] for r in rows),
                               nonconstant=sum(r['nonconstant'] for r in rows),
                               wrong_pairs=sum(bool(r['paired_donor']) for r in rows), seconds=monotonic()-start, policy=POLICY))


def grade(out, pins, predref, predpin):
    import csv
    import numpy as np
    import pyarrow.parquet as pq

    pp = signed(artifact(predref, PRED_SEAL), predpin)
    pred = json.loads(pp.read_bytes())
    if pred['status'] != 'sealed' or pred['policy'] != POLICY or pred['windows'] != sum(pins['sizes'].values()):
        raise ValueError('Predictions are not the fixed 17-candidate comparison')
    sealed = json.loads(signed(pp.with_name(PRED), pred['prediction_sha256']).read_bytes())
    fp = signed(artifact(pins['feature'], FEATURE_SEAL), pins['feature_sha'])
    fseal = json.loads(fp.read_bytes())
    roster = pq.read_table(signed(fp.with_name(FEATURE_ROSTER), fseal['output_files'][FEATURE_ROSTER])).to_pylist()
    lookup = {(r['molecule_id'], r['adduct']): r for r in roster}
    control_path = signed(artifact(pins['fit'], 'native_adduct_listwise_validation.csv'), pins['fit_csv_sha'])
    with control_path.open(newline='') as f:
        old = {(r['molecule_id'], r['adduct']): int(r['c34']) for r in csv.DictReader(f)}
    rows = []
    for r in sealed:
        key = r['molecule_id'], r['adduct']
        q = lookup[key]
        truth = q['true_candidate_id']
        c34 = r['rankings']['c34']
        if q['split'] != 'validation' or len(set(c34)) != 17 or any(
            order is not None and (set(order) != set(c34) or len(order) != 17) for order in r['rankings'].values()
        ):
            raise ValueError('Frozen 17-candidate window changed membership')
        rank = {name: order.index(truth)+1 if order is not None else None for name, order in r['rankings'].items()}
        if key in old and rank['c34'] != old[key]:
            raise ValueError('C34 comparator disagrees with the scored three-adduct model')
        if r['paired_donor'] is not None:
            other = lookup[r['paired_donor'], key[1]]
            if (q['split_group'] == other['split_group'] or r['matched_scans'] == 0
                    or not np.isclose(abs(q['measured_neutral_mass_da']-other['measured_neutral_mass_da']),r['distance'])
                    or r['distance'] > 10):
                raise ValueError('Wrong spectrum violates the equal-budget same-adduct matching rule')
        rows.append(dict(molecule_id=key[0], adduct=key[1], split_group=q['split_group'], supported=r['supported'],
                         nonconstant=r['nonconstant'], paired=r['paired_donor'] is not None,
                         scans=r['scans'], matched_scans=r['matched_scans'], matched_peaks=r['matched_peaks'], **rank))
    if len(rows) != pred['windows'] or set(old) != {(r['molecule_id'],r['adduct']) for r in rows
                                                   if (r['molecule_id'],r['adduct']) in old}:
        raise ValueError('Scoring missed a held-out comparator group')

    def summarize(view):
        def arm(name, reference):
            present = [r for r in view if r[name] is not None]
            return metrics(present, np.array([r[name] for r in present]), np.array([r[reference] for r in present]))
        return {**{name: arm(name,'c34') for name in ARMS}, 'spectrum_vs_wrong': arm('paired_fused','wrong_fused')}

    path = out / ROWS
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary = {ion:summarize([r for r in rows if r['adduct']==ion]) for ion in IONS}
    summary.update(all=summarize(rows), comparable_same_budget=summarize([r for r in rows if r['paired']]))
    emit(out / SCORE, dict(status='scored', windows=len(rows), predicted=pred, pins=pins, c34_replayed=len(old),
                           prediction_seal_sha256=predpin, rows_sha256=digest(path), summary=summary, policy=POLICY,
                           scope='Conditional validation ranking only, with true structure in every fixed roster.'))


def build(stage, out, parent=None, parent_pin=None):
    refs = ROOT / 'data/references'
    def receipt(stem):
        return json.loads((refs / f'075-{stem}-2026-11-28.json').read_bytes())
    f, d, i, old = (receipt(k) for k in ('e180-native-fpnet-features-full', 'e180-native-adduct-pubchem-decoy-pool',
                                       'e180-native-adduct-train-inventory', 'e180-native-adduct-listwise-fit'))
    if f['status']!='SEALED' or d['status']!='POOL_SEALED' or old['status']!='SCORED':
        raise ValueError('The three pre-existing immutable sources must be sealed')
    if stage!='freeze' and not (re.fullmatch(r'jiyujia/[\w-]+/\d+',parent or '') and re.fullmatch(r'[a-f0-9]{64}',parent_pin or '')):
        raise ValueError('Provide exact parent version and seal')
    sizes = {row['adduct']:row['usable_windows'] for row in d['result']['by_adduct']
             if row['split']=='validation' and row['adduct'] in IONS}
    pins = dict(feature=f['feature'], feature_sha=f['result_sha256'], decoy=d['job'], decoy_sha=d['report_sha256'],
                inventory=i['job'], index=d['pubchem_index'], chem_assets=d['c34_assets'], sizes=sizes,
                fit=old['fit'], fit_csv_sha=old['result']['hashes']['native_adduct_listwise_validation.csv'])
    common = run_path(str(ROOT/'rounds/075-frontier/virtual_np/build.py'))
    chemistry = run_path(str(ROOT/'rounds/075-frontier/source_rank_fusion/bond_cut_isomer.py'))
    # Load only the established peak-preprocessing function, without running other study code.
    import ast
    excerpt=(ROOT/'rounds/075-frontier/pure_isolates/formula_blind.py').read_text()
    peaks,=(node for node in ast.parse(excerpt).body if isinstance(node,ast.FunctionDef) and node.name=='peaks_for_ranking')
    ppm = run_path(str(ROOT/'rounds/075-frontier/source_rank_fusion/e180_precursor_transfer.py'))
    common_funcs = [digest, signed, emit, artifact]
    datasets, mounts = [], []
    extra = ''
    if stage=='freeze':
        names=('FEATURE_SEAL','FEATURE_ARRAY','FEATURE_ROSTER','ALLOWED_IDS','CASE_POOL','CASE_SEAL','N_BITS','PANELS')
        consts={k:getattr(listwise,k) for k in names}
        consts.update(INDEX=census.INDEX,STORE_SIZES=census.STORE_SIZES,SHIFTS=ppm['SHIFTS'])
        funcs=common_funcs+[census.locate,census.read_stores,listwise.audited,clean_views,freeze]
        mounts=[pins[k] for k in ('feature','decoy','inventory')]
        datasets=[common['WHEEL'],pins['index'],pins['chem_assets']]
        extra=ast.get_source_segment(excerpt,peaks)
        launch=f'freeze(OUT,{pins!r})'
    elif stage=='predict':
        if not parent.split('/')[1].endswith('-freeze'):
            raise ValueError('The predictor can only mount the role-free freeze')
        consts={k:ppm[k] for k in ('PROTON','WATER','SHIFTS')}
        consts['ELEMENT_MASS']=chemistry['ELEMENT_MASS']
        funcs=common_funcs+[chemistry['neutral_dbe_valid'],loss_formulas,losses,physical,predict]
        mounts=[parent]
        datasets=[common['WHEEL']]
        launch=f'predict(OUT,{parent!r},{parent_pin!r})'
    else:
        if not parent.split('/')[1].endswith('-predict'):
            raise ValueError('Grade only the frozen blind rankings')
        consts={'FEATURE_SEAL':listwise.FEATURE_SEAL,'FEATURE_ROSTER':listwise.FEATURE_ROSTER}
        funcs=common_funcs+[listwise.metrics,grade]
        mounts=[parent,pins['feature'],pins['fit']]
        launch=f'grade(OUT,{pins!r},{parent!r},{parent_pin!r})'
    names=('IONS','WATER_LOSS','OFFSETS','ARMS','BLIND','BLIND_SEAL','PRED','PRED_SEAL','SCORE','ROWS','MAX_SCANS','POLICY')
    consts.update({k:globals()[k] for k in names})
    prefix='import json,sys,subprocess\nfrom collections import Counter,defaultdict\nfrom hashlib import file_digest\nfrom pathlib import Path\nINPUT=inputs=Path("/kaggle/input")\nOUT=Path("/kaggle/working")\n'
    bootstrap=common['METRIC_BOOTSTRAP'] if datasets else ''
    constants = [f'{k}=set({sorted(v)!r})' if isinstance(v, set) else f'{k}={v!r}' for k, v in consts.items()]
    runtime='\n\n'.join([prefix,bootstrap,*constants,
                          *(getsource(fn) for fn in funcs),extra,launch])
    slug=f'{SLUG}-{stage}'
    compile(runtime,slug,'exec')
    out.mkdir(parents=True,exist_ok=True)
    (out/'run.py').write_text(runtime)
    meta=dict(id='jiyujia/'+slug,title=slug,language='python',kernel_type='script',code_file='run.py',
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=common['IMAGE'],
              competition_sources=[],kernel_sources=mounts,dataset_sources=datasets)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return dict(runtime_sha256=sha256(runtime.encode()).hexdigest(),stage=stage,pins=pins,slug=slug)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('freeze','predict','grade'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--parent')
    p.add_argument('--parent-pin')
    print(json.dumps(build(**vars(p.parse_args()))))
