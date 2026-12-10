"""Compare candidate-exclusive fragments on fixed terminal top-five lists."""

import argparse
import json
from pathlib import Path

from build_deep_attrition_cpu import REBASE, REBASE_SHA, RUNNER as ATTRITION
from build_deep_background_cpu import panel_bundle
from build_deep_fragment_retrieval_cpu import RUNNER as DEEP_RUNNER
from build_e217_paired_scan_cpu import HERE, pick_functions
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave32-top5-exclusive-fragments'


RUNNER = r'''
from collections import Counter

STAGE = 'vtchk_v90s2_e1'
ION_TYPES = {'[M+H]+', '[M-H]-'}
ARMS = ('stock', 'raw', 'exclusive', 'shifted', 'matched_real', 'matched_wrong')
OFFSETS = (-.19, .19)


@lru_cache(maxsize=12000)
def candidate_identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    can = _TAUT.Canonicalize(mol)
    counts = Counter(atom.GetSymbol() for atom in can.GetAtoms() if atom.GetSymbol() != 'H')
    identity = Chem.MolToInchiKey(can)[:14]
    raw = json.dumps([identity, sorted(counts.items())], separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest(), CalcMolFormula(can)


fragment_table = lru_cache(maxsize=2048)(build_fragment_mass_table)


def read_csv_rankings(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {mid: packed.split(';') for mid, packed in zip(df.molecule_id, df.smiles, strict=True)}


def resolve(keys, sources):
    needed = {key for key in keys if not key.startswith('INVALID:')}
    resolved = {}
    for smiles in dict.fromkeys(value for group in sources for value in group if value):
        try:
            record = candidate_identity(smiles)
        except (RuntimeError, ValueError):
            continue
        if record is None:
            continue
        key, formula = record
        if key in needed:
            resolved[key] = (smiles, formula)
            needed.remove(key)
            if not needed:
                break
    return [resolved.get(key, (None, '')) for key in keys]


def query_inputs(frame):
    by_mid, donors = {}, defaultdict(list)
    for mid, group in frame.groupby('molecule_id', sort=False):
        mid = str(mid)
        rows = []
        for record in group.to_dict('records'):
            ion = str(record.get('adduct')).strip()
            scans = prepare_query_scans([record]) if ion in ION_TYPES else []
            if not scans:
                continue
            instrument = str(record.get('instrument_type', '')).strip().lower()
            signature = ion, instrument
            rows.append((signature, scans[0]))
            donors[signature].append((mid, len(rows), scans[0]))
        by_mid[mid] = rows
    return by_mid, donors


def comparison_scans(mid, selected, donors):
    result = []
    for signature, (mz, intensity, precursor, negative) in selected:
        if signature[1] in ('', 'unknown', 'nan'):
            continue
        # Keep the recipient precursor and ion mode while drawing measured peaks from a nearby donor.
        peers = [(abs(scan[2] - precursor), key, index, scan) for key, index, scan in donors[signature]
                 if key != mid and .05 <= abs(scan[2] - precursor) <= 12.]
        if not peers:
            continue
        gap, _, _, (wrong_mz, wrong_intensity, _, _) = min(peers, key=lambda r: r[:3])
        valid = wrong_mz < precursor - 1.5
        if valid.sum() < 4:
            continue
        result.append(((mz, intensity, precursor, negative),
                       (wrong_mz[valid], wrong_intensity[valid], precursor, negative), gap))
    return result


def exclusive_margins(tables, scans, offset=0.):
    if not scans:
        return [None] * len(tables)
    scores = np.zeros(len(tables))
    exclusive_peaks = [set() for _ in tables]
    for masses, intensity, _, negative in scans:
        intensity = np.sqrt(intensity)
        intensity /= intensity.sum()
        appearances = np.asarray([match_ions(neutral_fragments(table, negative), masses + offset) for table in tables])
        incumbent = appearances[0]
        for idx, challenger in enumerate(appearances[1:], 1):
            for_head = (incumbent >= .55) & (challenger <= .15)
            for_challenger = (challenger >= .55) & (incumbent <= .15)
            scores[idx] += float((challenger * for_challenger - incumbent * for_head) @ intensity)
            exclusive_peaks[idx].update(np.rint((masses[for_challenger] + offset) * 2).astype(int))
    return [None if len(peaks) < 2 else score / len(scans) for score, peaks in zip(scores, exclusive_peaks, strict=True)]


def make_swap(slate, rivals, margin, floor=.015):
    contenders = [(margin[i], slot) for i, slot in enumerate(rivals[1:], 1)
                  if margin[i] is not None and margin[i] > floor]
    if not contenders:
        return slate
    _, slot = max(contenders, key=lambda p: (p[0], -p[1]))
    order = slate.copy()
    order[0], order[slot] = slate[slot], slate[0]
    return order


def freeze(archive):
    rows = []
    for panel, mount in PANEL_MOUNTS.items():
        root = find_file(mount, 'koushik_stock.csv').parent
        stock = read_csv_rankings(root / 'koushik_stock.csv')
        before = read_csv_rankings(root / 'submission_before_vt.csv')
        virtual = json.loads((root / 'vt_lists.json').read_bytes()) if (root / 'vt_lists.json').is_file() else {}
        frame = root / 'effective_query_spectra.parquet'
        scans, donors = query_inputs(pd.read_parquet(frame) if frame.is_file() else _read_ice_queries(root / 'ice_work/ice_in.json'))
        for mid, base in archive[panel].items():
            slate = base['slates'][STAGE]
            identifiers = {stage: base['slates'][stage][:5] for stage in base['slates']}
            together = list(dict.fromkeys(key for head in identifiers.values() for key in head))
            records = resolve(together, (stock[mid], before[mid], (virtual.get(mid) or {}).get('smiles', ())))
            by_id = dict(zip(together, records, strict=True))
            forms = {stage: [by_id[key][1] for key in head] for stage, head in identifiers.items()}
            library = base['meta']['library_max']
            guarded = base['meta']['apex_hit'] or library is None or library >= .825
            emitted = dict.fromkeys(ARMS, slate)
            head = forms[STAGE]
            rivals = [idx for idx, formula in enumerate(head) if formula and formula == head[0]] if head else []
            usable = scans.get(mid, [])[:6]
            matched = []
            if not guarded and len(rivals) >= 2 and usable:
                prepared = [spec for _, spec in usable]
                tables = [fragment_table(by_id[slate[i]][0]) for i in rivals]
                if all(t is not None for t in tables):
                    raw = [score_query_against_table(table, prepared)[2] for table in tables]
                    emitted['raw'] = make_swap(slate, rivals, [value - raw[0] for value in raw])
                    emitted['exclusive'] = make_swap(slate, rivals, exclusive_margins(tables, prepared))
                    shifted = [exclusive_margins(tables, prepared, offset) for offset in OFFSETS]
                    null = [max((v for v in values if v is not None), default=None)
                            for values in zip(*shifted, strict=True)]
                    emitted['shifted'] = make_swap(slate, rivals, null)
                    matched = comparison_scans(mid, usable, donors)
                    if matched:
                        emitted['matched_real'] = make_swap(slate, rivals, exclusive_margins(tables, [r[0] for r in matched]))
                        emitted['matched_wrong'] = make_swap(slate, rivals, exclusive_margins(tables, [r[1] for r in matched]))
            rows.append(dict(panel=panel, mid=mid, slates=emitted, formula_prefix=forms, prefix=identifiers,
                             guarded=bool(guarded), comparable=len(rivals) >= 2 and bool(usable) and not guarded,
                             matched=len(matched)))
        print('[exclusive-top5] sealed panel rows', panel, len(archive[panel]), flush=True)
    assert len(rows) == 391
    raw = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'top5_exclusive_blind.json').write_bytes(raw)
    return rows, hashlib.sha256(raw).hexdigest()


def positions(rows, stage):
    outcome = Counter()
    benefit = Counter()
    for row in rows:
        prefix, formulas = row['prefix'][stage], row['formula_prefix'][stage]
        if row['truth'] not in prefix[1:]:
            continue
        index = prefix.index(row['truth'])
        key = 'unresolved' if not formulas[0] or not formulas[index] else (
            'same_formula' if formulas[index] == formulas[0] else 'different_formula')
        outcome[key] += 1
        if row['guarded']:
            outcome[f'{key}_protected'] += 1
        else:
            benefit[key] += 1. - 1. / (index + 1)
    return dict(counts=dict(outcome), ideal_upper_bound={key: float(value / len(rows)) for key, value in benefit.items()})


def summarize(rows):
    base = np.asarray([row['ranks']['stock'] for row in rows])
    initial = 1 / np.where(base > 0, base, np.inf)
    clusters = np.unique([row['scaffold'] for row in rows], return_inverse=True)[1]
    size = np.bincount(clusters)
    draws = np.random.default_rng(20261210).integers(len(size), size=(4000, len(size)))
    report = {}
    for arm in ARMS:
        rank = np.asarray([row['ranks'][arm] for row in rows])
        delta = 1 / np.where(rank > 0, rank, np.inf) - initial
        subs = np.bincount(clusters, weights=delta)
        ci = np.quantile(subs[draws].sum(axis=1) / size[draws].sum(axis=1), [.025, .975])
        report[arm] = dict(delta=float(delta.mean()), ci95=ci.tolist(),
                           fixed=int(((base != 1) & (rank == 1)).sum()), broken=int(((base == 1) & (rank != 1)).sum()),
                           changed=sum(row['slates'][arm][0] != row['slates']['stock'][0] for row in rows))
    return dict(n=len(rows), compared=sum(r['comparable'] for r in rows), arms=report,
                formula_headroom={stage: positions(rows, stage) for stage in rows[0]['prefix']})


archive = read_pin(REBASE_MOUNT, 'deep_rebase_baseline_slates.json', REBASE_SHA)
rows, checksum = freeze(archive)
compact = find_file('casmi26-e180-not-in-train', 'e180_not_in_train.parquet')
truths = {p: bind_e180_truth(m, compact) for p, m in PANEL_MOUNTS.items() if p.startswith('e180')}
truths.update(pluskal64=bind_pluskal_truth(), mb110=bind_mb110_truth())
for row in rows:
    truth, scaffold = truths[row['panel']][row['mid']]
    row.update(truth=truth, scaffold=scaffold, ranks={arm: order.index(truth) + 1 if truth in order else 0
                                                     for arm, order in row['slates'].items()})
sections = dict(all=rows, enveda=[r for r in rows if r['panel'].startswith('e180')],
                external=[r for r in rows if not r['panel'].startswith('e180')],
                matched=[r for r in rows if r['matched']])
sections.update({panel: [r for r in rows if r['panel'] == panel] for panel in PANEL_MOUNTS})
report = dict(status='SCORED', competition_submission=False, predictions_sha256=checksum, baseline_sha256=REBASE_SHA,
              policy='Same-formula top-five swap with two exclusive fragments. Preserve Apex and strong-library leaders.',
              results={name: summarize(section) for name, section in sections.items() if section},
              elapsed_s=round(time.monotonic() - START, 3))
(OUT / 'top5_exclusive_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[exclusive-top5] DONE', json.dumps(report['results']['enveda']), flush=True)
'''


def build(out):
    helpers, mounts, panel_sources = panel_bundle()
    settings = dict(HELPERS=helpers, PANEL_MOUNTS=mounts, REBASE_MOUNT=REBASE.split('/')[1], REBASE_SHA=REBASE_SHA)
    preamble = DEEP_RUNNER.split('exec(FRAGMENT_MODULE', 1)[0].replace('_TAUT.SetMaxTautomers(256)\n', '')
    fragment = (HERE / 'frag_phys_magma.py').read_text()
    helpers = pick_functions(DEEP_RUNNER, ('neutral_fragments', 'match_ions'))
    cell = '\n'.join(f'{k} = {v!r}' for k, v in settings.items()) + '\n' + preamble
    cell += '\nFRAGMENT = ' + repr(fragment) + '\nexec(FRAGMENT, globals())\n'
    cell += '\n' + helpers + '\n' + pick_functions(ATTRITION, ('read_pin',)) + '\n' + RUNNER
    compile(cell, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(cell)
    metadata = dict(id=f'qingyu1232/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'aryanawasthiteykik/casmi26-e180-not-in-train/2'],
                    kernel_sources=[REBASE, *panel_sources[1:]])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(cell), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
