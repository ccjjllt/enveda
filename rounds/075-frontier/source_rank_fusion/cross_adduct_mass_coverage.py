"""Check whether independently observed precursor peaks support multi-adduct ranking."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-cross-adduct-mass-coverage'
OWNER = 'jiyujia'
STEM = 'cross_adduct_mass_coverage'
SHIFTS = {'[M+H]+': 1.007276466621, '[M-H]-': -1.007276466621, '[M+NH4]+': 18.03382555335,
          '[M+Na]+': 22.98922070209, '[M+K]+': 38.9631579064, '[M-H2O+H]+': -17.003288217409,
          '[M-H2O-H]-': -19.017841150651, '[M-2H2O+H]+': -35.013852901439,
          '[M-H4O2+H]+': -35.013852901439}
PROTOCOL = (
    'Each eligible singly charged scan needs one raw product-spectrum peak within 25 ppm of the reported precursor, '
    'at least 0.5% of the base peak, and a raw M+1 peak at +1.003355 Da within 15 ppm and intensity ratio 0.01–1.1. '
    'Reported precursor is a coarse extraction anchor only. Take one median of distinct observed peak values per '
    'adduct. For separate polarity coverage, check the original ion signs. A formula winner must be uniquely closest '
    'within 10 ppm at both endpoints of the full observed neutral interval padded by 3 ppm. Charge, salt and isotope '
    'structures are excluded. The most repeated anchored adduct (then lexical order) gives a matched single-ion comparison. '
    'Fix slate composition and formula order, and stop before calibration or grading if fewer than 15 actionable targets '
    'across at least two end-to-end panels are available. RIKEN is descriptive because its list is stock main-pool only.'
)
TALLY = ('reported_multi_adduct', 'reported_bipolar', 'one_or_more_anchored_adduct', 'anchored_multi_adduct',
         'anchored_bipolar', 'anchored_with_competing_formula', 'anchored_competing_spread_le_6ppm',
         'joint_confident', 'joint_changes_head', 'single_changes_head', 'joint_distinguishes_single')


def find(filename, source):
    path, = (p for p in Path('/kaggle/input').rglob(filename) if source.split('/')[1].lower() in
             {s.lower() for s in p.parts})
    return path


def raw_check(path, pin):
    from hashlib import file_digest

    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != pin:
            raise ValueError(f'Different frozen artifact {path.name}')
    return path


def anchor(precursor, masses, intensities):
    from math import isfinite

    if not 0 < precursor < float('inf'):
        return None
    clean = [(m, i) for m, i in zip(masses, intensities, strict=True)
             if m is not None and i is not None and isfinite(m) and isfinite(i) and m > 0 and i > 0]
    if not clean:
        return None
    least = .005 * max(i for _, i in clean)
    candidates = [(m, i) for m, i in clean if abs(m - precursor) <= 25e-6 * precursor and i >= least]
    if len(candidates) != 1:
        return None
    mass, intensity = candidates[0]
    target = mass + 1.00335483507
    if any(abs(m - target) <= 15e-6 * target and .01 * intensity <= i <= 1.1 * intensity for m, i in clean):
        return mass
    return None


def chemistry(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
            or any(a.GetIsotope() for a in mol.GetAtoms())):
        return None
    return CalcMolFormula(mol), CalcExactMolWt(mol)


def winner(centers, candidates):
    def nearest(center):
        ranks = sorted((abs(center - mass), formula) for formula, mass in candidates.items())
        if ranks[0][0] <= center * 10e-6 and ranks[1][0] - ranks[0][0] > 1e-9:
            return ranks[0][1]
        return None

    low, high = min(centers) * (1 - 3e-6), max(centers) * (1 + 3e-6)
    selected = nearest(low)
    if selected is not None and nearest(high) == selected:
        return selected
    return None


def census(out, staged, cohorts):
    from collections import Counter, defaultdict
    from functools import lru_cache
    from statistics import median
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected original candidate chemistry')
    RDLogger.DisableLog('rdApp.*')
    describe = lru_cache(maxsize=4096)(chemistry)
    spectra_columns = ('molecule_id', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
                       'ms2_normalized_intensities')
    counters, proposed = {}, {}
    for name, cfg in cohorts.items():
        fname, ref, pin = cfg['query']
        path = staged / fname if ref is None else find(fname, ref)
        spectra = pq.read_table(raw_check(path, pin), columns=list(spectra_columns)).to_pylist()
        fname, ref, pin = cfg['prediction']
        path = staged / fname if ref is None else find(fname, ref)
        cache = json.loads(raw_check(path, pin).read_bytes())
        if name == 'mb110':
            stock = cache
        elif name == 'riken':
            stock = cache['stock']
        else:
            stock = {q: r['slates']['stock'] for q, r in cache.items()}
        groups = defaultdict(list)
        for row in spectra:
            groups[row['molecule_id']].append(row)
        if len(groups) != cfg['cases'] or groups.keys() != stock.keys() or len(spectra) != cfg['scans']:
            raise ValueError(f'Spectra and fixed slate rosters differ for {name}')
        counts = Counter(dict.fromkeys(TALLY, 0), cases=len(groups), spectra=len(spectra))
        proposed[name] = {}
        for mid, scans in groups.items():
            ions_seen, anchors = defaultdict(set), defaultdict(set)
            for row in scans:
                ion = row['adduct']
                mz = row['precursor_mz']
                if ion not in SHIFTS or not mz or not float(mz) > 0:
                    continue
                mode = str(row['ionization_mode']).lower()
                if not mode.startswith('pos' if ion.endswith('+') else 'neg'):
                    continue
                ion = '[M-2H2O+H]+' if ion == '[M-H4O2+H]+' else ion
                ions_seen[ion].add(mz)
                observed = anchor(mz, row['ms2_mzs'], row['ms2_normalized_intensities'])
                if observed is not None:
                    anchors[ion].add(observed)
            counts['reported_multi_adduct'] += len(ions_seen) >= 2
            counts['reported_bipolar'] += {i[-1] for i in ions_seen} == {'+', '-'}
            counts['one_or_more_anchored_adduct'] += bool(anchors)
            counts['anchored_multi_adduct'] += len(anchors) >= 2
            counts['anchored_bipolar'] += {i[-1] for i in anchors} == {'+', '-'}
            if len(anchors) < 2:
                continue
            old = stock[mid][:25]
            roster = [describe(s) for s in old]
            if not roster or not all(roster):
                continue
            formulas = dict(roster)
            if len(formulas) < 2:
                continue
            counts['anchored_with_competing_formula'] += 1
            centers = {ion: median(mzs) - SHIFTS[ion] for ion, mzs in anchors.items()}
            spread = 1e6 * (max(centers.values()) - min(centers.values())) / median(centers.values())
            counts['anchored_competing_spread_le_6ppm'] += spread <= 6.
            best_ion = min(anchors, key=lambda ion: (-len(anchors[ion]), ion))
            single = winner([centers[best_ion]], formulas)
            joint = winner(list(centers.values()), formulas) if spread <= 6. else None
            ranks = [f for f, _ in roster]
            position = {k: None if k is None else ranks.index(k) + 1 for k in (single, joint)}
            counts['joint_confident'] += joint is not None
            counts['joint_changes_head'] += joint is not None and position[joint] > 1
            counts['single_changes_head'] += single is not None and position[single] > 1
            counts['joint_distinguishes_single'] += joint != single
            proposed[name][mid] = dict(formula_count=len(formulas), center_span_ppm=spread,
                                       adducts=sorted(anchors), joint_position=position[joint],
                                       single_position=position[single])
        counters[name] = dict(counts)
    actual = [c for k, c in counters.items() if k != 'riken']
    actionable = sum(c['joint_changes_head'] for c in actual)
    panels = sum(c['joint_changes_head'] > 0 for c in actual)
    raw = json.dumps(proposed, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    (out / (STEM + '_proposals.json')).write_bytes(raw)
    report = dict(status='coverage_scored', panels=counters, end_to_end_actionable=actionable,
                  end_to_end_actionable_panels=panels, enough_for_fit=actionable >= 15 and panels >= 2,
                  proposal_sha256=sha256(raw).hexdigest(), inputs=cohorts, protocol=PROTOCOL)
    (out / (STEM + '_result.json')).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


def build(out, mb_archive):
    source = run_path(str(HERE.parent / 'vt_fill/build.py'))['CONFIG']
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))

    def receipt(name):
        return json.loads((REFS / ('075-' + name + '-2026-11-28.json')).read_bytes())

    np60, mb110, e18057 = (receipt(n + '-real-stage-replay') for n in ('np60', 'mb110', 'e18057'))
    riken = receipt('riken-fp-uniq')
    e180 = receipt('e18057-native-query-features')['result']['source']
    staged = {}
    for n in ('np60', 'mb110'):
        path = Path(source[n][2]) / 'blind/test.parquet'
        staged[n + '_spectra.parquet'] = raw_check(path, source[n][3]).read_bytes()
    blind = mb110['result']['blind']['prediction_sha256']
    stock = {k: v['slates']['stock'] for k, v in json.loads(raw_check(mb_archive, blind).read_bytes()).items()}
    staged['mb110_stock.json'] = json.dumps(stock, separators=(',', ':'), allow_nan=False).encode()
    cohorts = {
        'np60': dict(cases=60, scans=98, query=('np60_spectra.parquet', None, source['np60'][3]),
                     prediction=('real_stage_predictions.json', np60['ref'], np60['result']['blind']['prediction_sha256'])),
        'mb110': dict(cases=110, scans=170, query=('mb110_spectra.parquet', None, source['mb110'][3]),
                      prediction=('mb110_stock.json', None, sha256(staged['mb110_stock.json']).hexdigest())),
        'e18057': dict(cases=57, scans=201, query=('test.parquet', e180['blind'], e180['query_sha256']),
                       prediction=('real_stage_predictions.json', e18057['ref'], e18057['result']['blind']['prediction_sha256'])),
        'riken': dict(cases=619, scans=2293, query=('riken_fp_uniq_queries.parquet', riken['freeze'],
                                                  riken['query_seal']['query_sha256']),
                      prediction=('riken_fp_uniq_predictions.json', riken['rank'], riken['prediction_seal']['prediction_sha256'])),
    }
    code = '\n\n'.join((
        'import base64,json,zlib,sys,subprocess\nfrom hashlib import sha256\nfrom pathlib import Path\n'
        'from tempfile import TemporaryDirectory\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={globals()[k]!r}' for k in ('STEM', 'SHIFTS', 'PROTOCOL', 'TALLY')),
        *(getsource(f) for f in (find, raw_check, anchor, chemistry, winner, census)),
        '\n'.join(('with TemporaryDirectory() as directory:', '    staged=Path(directory)',
                   f'    for name,(packed,pin) in { {k: common["pack"](v) for k, v in staged.items()}!r}.items():',
                   '        raw=zlib.decompress(base64.b64decode(packed))',
                   '        if sha256(raw).hexdigest()!=pin: raise ValueError(name)',
                   '        (staged/name).write_bytes(raw)', f'    census(out,staged,{cohorts!r})'))))
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(code)
    mounts = [cfg[k][1] for cfg in cohorts.values() for k in ('query', 'prediction') if cfg[k][1]]
    metadata = dict(id=f'{OWNER}/{SLUG}', title=SLUG, language='python', code_file='run.py', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                    competition_sources=[], dataset_sources=[common['WHEEL']], kernel_sources=mounts)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(code_sha256=sha256(code.encode()).hexdigest(), mb110_original_sha256=blind,
                compiled_bytes=len(code.encode()), cohorts=cohorts, kernel_sources=mounts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mb-archive', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
