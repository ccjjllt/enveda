"""Freeze a bounded LOTS formula envelope from official training structures and audit it separately."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from runpy import run_path
from time import monotonic


OWNER = 'jiyujia'
SLUG = 'enveda-075-los-train-formula-envelope'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_SHA = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
E180_LABELS = 'jiyujia/enveda-075-e180-nonprotonated-select/2'
PROPOSALS = 'jiyujia/enveda-075-los-blind-formula-proposals/2'
PROPOSALS_PIN = '452d8bd8e548758f6336e0af13db39b4d3d4026d33e58d0df937b30130b0adc1'
NP_C34 = 'jiyujia/enveda-075-0511-np60-native-top5/1'
PC_PINS = {
    'np60': 'ee1b424851860bc77d293fdb16fd0c80d288337a9c1428caf9c205cad9f63f7f',
    'mb110': 'b703af6bcf2e477ec2aa95bd3902d11b97b8f03c1fa127e9f20eabac02f996bb',
}
ALL_COUNTS = {'np60': 60, 'mb110': 110, 'e18057': 57}
POLICY = {
    'global_256': {'limit': 256},
    'global_1024': {'limit': 1024},
    'mass_balanced_1024': {'min_mass': 0, 'max_mass': 1600, 'width_da': 25, 'per_bin': 16},
}
FORMULA_CAPS = (500, 2000)
FREEZE = 'los_training_formula_envelope_seal.json'
RESULT = 'los_training_formula_envelope_result.json'
ELEMENTS = set('C H N O P S F Cl Br I B Si'.split())
TOKEN = re.compile(r'([A-Z][a-z]?)([1-9][0-9]*)?')


def located(inputs, slug, name):
    match = [p for p in inputs.rglob(name) if slug.lower() in {s.lower() for s in p.parts}]
    if len(match) != 1:
        raise ValueError(f'Expected one published asset for {slug}/{name}, got {len(match)}')
    return match[0]


def read_pinned(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'Unexpected archive digest for {path.name}')
    return raw


def emit(path, value):
    encoded = (json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n').encode()
    path.write_bytes(encoded)
    return sha256(encoded).hexdigest()


@lru_cache(maxsize=200_000)
def normalized(text):
    from rdkit.Chem import GetPeriodicTable

    if not text:
        return None
    pieces = TOKEN.findall(text)
    counts = dict(pieces)
    if (len(counts) != len(pieces) or not counts.keys() <= ELEMENTS or 'C' not in counts
            or ''.join(element + count for element, count in pieces) != text):
        return None
    order = [part for part in ('C', 'H') if part in counts] + sorted(counts.keys() - {'C', 'H'})
    formula = ''.join(part + (counts[part] if counts[part] != '1' else '') for part in order)
    table = GetPeriodicTable()
    mass = sum(table.GetMostCommonIsotopeMass(part) * int(counts[part] or 1) for part in order)
    return formula, mass


def freeze(inputs, out):
    import pyarrow.parquet as pq

    start = monotonic()
    path = located(inputs, COMPETITION, 'train.parquet')
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != TRAIN_SHA:
            raise ValueError('Expected the official frozen training parquet')
    train = pq.ParquetFile(path)
    connections = defaultdict(set)
    masses, libraries, channels = {}, Counter(), Counter()
    connectivities = set()
    for batch in train.iter_batches(batch_size=65_536,
                                    columns=['molecular_formula', 'inchikey14', 'ingest_lib', 'instrument_type']):
        columns = (column.to_pylist() for column in batch.columns)
        for text, key, source, instrument in zip(*columns, strict=True):
            libraries[source or '__missing__'] += 1
            channels[instrument or '__missing__'] += 1
            pair = normalized(text)
            if key and len(key) == 14 and pair:
                formula, mass = pair
                masses[formula] = mass
                connections[formula].add(key)
                connectivities.add(key)
    ranking = sorted(connections, key=lambda f: (-len(connections[f]), f))
    selections = {name: ranking[:rule['limit']] for name, rule in POLICY.items() if 'limit' in rule}
    rule = POLICY['mass_balanced_1024']
    bins = defaultdict(list)
    for formula in ranking:
        mass = masses[formula]
        if rule['min_mass'] <= mass < rule['max_mass']:
            bin_index = int((mass - rule['min_mass']) // rule['width_da'])
            if len(bins[bin_index]) < rule['per_bin']:
                bins[bin_index].append(formula)
    selections['mass_balanced_1024'] = sorted(f for values in bins.values() for f in values)
    if not all(selections.values()) or not connectivities:
        raise ValueError('Empty official training structure inventory')
    ranked = {f: len(connections[f]) for f in sorted(connections)}
    result = dict(status='sealed', training_sha256=TRAIN_SHA, training_rows=train.metadata.num_rows,
                  training_bytes=path.stat().st_size, unique_connectivities=len(connectivities),
                  formula_count=len(ranked), distinct_connections_per_formula=ranked, selected=selections,
                  selected_training_connections={name: len(set().union(*(connections[f] for f in forms)))
                                                 for name, forms in selections.items()},
                  ingest_scan_counts=libraries, instrument_scan_counts=channels,
                  policy=POLICY, literal_caps=FORMULA_CAPS,
                  ranking='Distinct official InChIKey connectivity per exact Hill formula, descending; ties by ASCII formula.',
                  scope='Official training columns only. No spectra, structure rows, external catalog, proposals or labels.',
                  seconds=round(monotonic()-start, 3))
    pin = emit(out / FREEZE, result)
    print(json.dumps(dict(seal_sha256=pin, training_rows=result['training_rows'],
                          formula_count=len(ranked), elapsed_seconds=result['seconds'])))


def grade(inputs, out, freeze_slug, freeze_pin, labels, physical, mb_pc, witness_path):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    start = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected competition RDKit normalization')
    RDLogger.DisableLog('rdApp.*')
    freeze_path = located(inputs, freeze_slug, FREEZE)
    archive = json.loads(read_pinned(freeze_path, freeze_pin))
    if archive['training_sha256'] != TRAIN_SHA or archive['policy'] != POLICY or archive['literal_caps'] != list(FORMULA_CAPS):
        raise ValueError('Changed preregistered envelope')
    forms = set(archive['distinct_connections_per_formula'])
    envelopes = {'training_any': forms, **{k: set(v) for k, v in archive['selected'].items()}}
    proposal_file = located(inputs, PROPOSALS.split('/')[1], 'los_blind_heavy_proposals.json')
    proposals = json.loads(read_pinned(proposal_file, PROPOSALS_PIN))['per_query']
    if len(proposals) != ALL_COUNTS['e18057']:
        raise ValueError('Missing confirmed anonymous FIDDLE/C34 proposals')
    np_pc = located(inputs, NP_C34.split('/')[1], 'pc_lists.json')
    c34_sources = {panel: json.loads(read_pinned(path, PC_PINS[panel]))
                   for panel, path in (('np60', np_pc), ('mb110', mb_pc))}
    with witness_path.open(newline='') as stream:
        witness = {r['molecule_id'] for r in csv.DictReader(stream)
                   if r['lot_witness'] == 'True' and int(r['stock_rank']) == 0}
    if len(witness) != 42 or not witness <= proposals.keys():
        raise ValueError('Expected 42 witnessed misses in the existing sealed comparison')

    def neutral_formula(atom):
        if atom is not None and Chem.GetFormalCharge(atom) == 0 and len(Chem.GetMolFrags(atom)) == 1:
            pair = normalized(rdMolDescriptors.CalcMolFormula(atom))
            if pair:
                return pair[0]
        return None

    def c34_native(literals):
        answer = {}
        for literal in literals:
            formula = neutral_formula(Chem.MolFromSmiles(literal))
            if formula:
                answer[formula] = None
            if len(answer) == 5:
                break
        return list(answer)

    tautomer = rdMolStandardize.TautomerEnumerator()
    report = {}
    for panel, count in ALL_COUNTS.items():
        path, pin = labels[panel]
        entries = pq.read_table(BytesIO(read_pinned(path, pin))).to_pylist()
        keys = {entry['molecule_id'] for entry in entries}
        frozen_cases = proposals if panel == 'e18057' else c34_sources[panel]
        if len(keys) != count or len(entries) != count or keys != frozen_cases.keys():
            raise ValueError(f'Unexpected grade-only roster for {panel}')
        groups = defaultdict(list)
        for entry in entries:
            key = entry['molecule_id']
            atom = Chem.MolFromSmiles(entry['truth_smiles'])
            if atom is None:
                raise ValueError('Expected valid score-only structure')
            formula = neutral_formula(atom)
            Chem.RemoveStereochemistry(atom)
            core = MurckoScaffold.GetScaffoldForMol(tautomer.Canonicalize(atom))
            if core.GetNumAtoms():
                core = MurckoScaffold.GetScaffoldForMol(MurckoScaffold.MakeScaffoldGeneric(core))
            skeleton = Chem.MolToSmiles(core, isomericSmiles=False) or '__acyclic__'
            source = entry.get('source') or ('E180' if panel == 'e18057' else '__missing__')
            if panel == 'e18057':
                arms = {a: proposals[key][a] for a in ('fiddle_top5', 'c34_mass_top5')}
            else:
                arms = {'c34_native_top5': c34_native(c34_sources[panel][key]['pc'])}
            ranks = {}
            for cutoff in (2, 5):
                slates = {name: slate[:cutoff] for name, slate in arms.items()}
                if panel == 'e18057':
                    slates['union'] = list(dict.fromkeys(slates['fiddle_top5'] + slates['c34_mass_top5']))
                for name, slate in slates.items():
                    ranks[f'{name}_{cutoff}'] = slate
            answer = dict(formula=formula, ranks=ranks)
            groups['total'].append((skeleton, answer))
            groups[f'source/{source}'].append((skeleton, answer))
            if panel == 'e18057' and key in witness:
                groups['existing_lots_witness_stock_miss'].append((skeleton, answer))
        panels = {}
        for group, pairs in groups.items():
            by_core = defaultdict(list)
            for core, item in pairs:
                by_core[core].append(item)
            grade = {}
            for name, envelope in envelopes.items():
                hits = [x['formula'] in envelope for _, x in pairs]
                core_rates = [sum(x['formula'] in envelope for x in items)/len(items) for items in by_core.values()]
                grade[name] = dict(hits=sum(hits), macro_scaffold=round(sum(core_rates)/len(core_rates), 6))
            arm_keys = set().union(*(x['ranks'].keys() for _, x in pairs))
            proposal = {}
            for arm in sorted(arm_keys):
                per_case = [x for _, x in pairs]
                is_hit = lambda x: x['formula'] in x['ranks'][arm]
                proposal[arm] = dict(
                    hits=sum(is_hit(x) for x in per_case),
                    macro_scaffold=round(sum(sum(is_hit(x) for x in items)/len(items)
                                             for items in by_core.values())/len(by_core), 6),
                    cases_available=sum(bool(x['ranks'][arm]) for x in per_case),
                    mean_size=round(sum(len(x['ranks'][arm]) for x in per_case)/len(per_case), 6),
                    distinct_formulas=len(set().union(*(x['ranks'][arm] for x in per_case))),
                    gate={name: dict(
                        hits=sum(is_hit(x) and x['formula'] in envelope for x in per_case),
                        mean_size=round(sum(sum(f in envelope for f in x['ranks'][arm])
                                            for x in per_case)/len(per_case), 6))
                          for name, envelope in envelopes.items()})
            panels[group] = dict(cases=len(pairs), scaffold_groups=len(by_core),
                                 eligible=sum(x['formula'] is not None for _, x in pairs),
                                 distribution=grade, frozen_proposals=proposal)
        report[panel] = panels
    capacity = {}
    for name, whitelist in archive['selected'].items():
        overlap = set(whitelist).intersection(physical['formulas'])
        rows_cap = {cap: cap*len(whitelist) for cap in FORMULA_CAPS}
        capacity[name] = dict(formulas=len(whitelist), exact_shard0_counted_formulas=len(overlap),
                              shard0_native_rows=sum(physical['formulas'][f] for f in overlap),
                              row_bound=rows_cap,
                              dense_morgan_4096_bytes={cap: rows*512 for cap, rows in rows_cap.items()},
                              morgan_seconds_at_previous_6117_per_second={
                                  cap: round(rows/6117, 2) for cap, rows in rows_cap.items()})
    result = dict(status='measured', phase='score_only', freeze_sha256=freeze_pin,
                  train_sha256=TRAIN_SHA, freeze_bytes=freeze_path.stat().st_size,
                  labels_sha256={k: v[1] for k, v in labels.items()},
                  proposal_sha256=PROPOSALS_PIN, native_c34_proposal_archive_sha256=PC_PINS,
                  proposal_policy={'np60_mb110': 'Native C34 distinct neutral formulas from its frozen literal order, without the E180 measured-mass roster.',
                                   'e18057': 'Published mass-compatible FIDDLE and C34 proposal orders.'},
                  train_formula_count=archive['formula_count'],
                  train_rows=archive['training_rows'], train_unique_connectivities=archive['unique_connectivities'],
                  train_freeze_seconds=archive['seconds'], selected_capacity=capacity,
                  physical_shard0=physical, panels=report, seconds=round(monotonic()-start, 3))
    print(json.dumps(dict(result_sha256=emit(out / RESULT, result), status='measured',
                          counts={k: v['total']['cases'] for k, v in report.items()})))


def package(phase, out, freeze_version=None, freeze_pin=None, np_labels=None):
    from pc_guard_identity_audit import packed_label
    from real_trace_build import CFG

    here = Path(__file__).resolve().parent
    references = here.parents[2] / 'data' / 'references'
    helper = run_path(str(here.parent / 'virtual_np' / 'build.py'))
    source = {'los_training_formula_envelope.py': Path(__file__).read_bytes()}
    datasets, kernels, competitions = [helper['WHEEL']], [], []
    label_setup = ''
    phase_slug = f'{SLUG}-{phase}'
    if phase == 'freeze':
        competitions.append(COMPETITION)
        invocation = 'freeze(inputs, out)'
    else:
        if not (freeze_version and re.fullmatch(r'[0-9a-f]{64}', freeze_pin or '')):
            raise ValueError('Require the independently completed, pinned training envelope')
        freeze_slug = f'{SLUG}-freeze'
        kernels = [f'{OWNER}/{freeze_slug}/{freeze_version}', E180_LABELS, PROPOSALS, NP_C34]
        source['np60_labels.parquet'] = packed_label(np_labels, CFG['np60'][1])
        source['mb110_labels.parquet'] = read_pinned(CFG['mb110'][2], CFG['mb110'][1])
        source['mb110_pc_lists.json'] = read_pinned(
            Path('/private/tmp/enveda-075-koushik-fr-interfaces/pc_lists.json'), PC_PINS['mb110'])
        source['witness.csv'] = read_pinned(references / '075-e180-los-formula-reachability-2026-11-28.csv',
                                          '3480018ff633d8beeaf81e6fdc9127fcb1cf722606d6f045f6415367d886f036')
        label_expr = {"np60": "tmp / 'np60_labels.parquet'", "mb110": "tmp / 'mb110_labels.parquet'",
                      "e18057": f"located(inputs, {E180_LABELS.split('/')[1]!r}, 'labels.parquet')"}
        label_setup = 'labels = {' + ', '.join(
            f'{k!r}: ({expr}, {CFG[k][1]!r})' for k, expr in label_expr.items()) + '}'
        physical = json.loads((references / '075-e180-los-full-formula-shard0-2026-11-28.json').read_bytes())
        seal = physical['seal']
        summary = dict(ref=physical['capture'], sha256=physical['seal_sha256'],
                       formulas=seal['native_formula_matches'], rows_scanned=seal['rows'],
                       scan_seconds=seal['seconds'], lanes=seal['lanes'])
        invocation = (f'grade(inputs, out, {freeze_slug!r}, {freeze_pin!r}, labels, {summary!r}, '
                      "tmp / 'mb110_pc_lists.json', tmp / 'witness.csv')")
    bundle = {name: helper['pack'](data) for name, data in source.items()}
    entry = f"""import base64, subprocess, sys, tempfile, zlib
from hashlib import sha256
from pathlib import Path
inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
{helper['METRIC_BOOTSTRAP']}
with tempfile.TemporaryDirectory(prefix='train-formula-envelope-') as fd:
    tmp = Path(fd)
    for name, (packed, pin) in {bundle!r}.items():
        raw = zlib.decompress(base64.b64decode(packed))
        assert sha256(raw).hexdigest() == pin
        (tmp / name).write_bytes(raw)
    sys.path.insert(0, fd)
    from los_training_formula_envelope import freeze, grade, located
    {label_setup}
    {invocation}
"""
    compile(source['los_training_formula_envelope.py'], Path(__file__).name, 'exec')
    compile(entry, phase_slug, 'exec')
    code = entry.encode()
    if len(code) >= 1_000_000:
        raise ValueError('The frozen-input bundle exceeds the Kaggle source limit')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_bytes(code)
    metadata = dict(id=f'{OWNER}/{phase_slug}', title=phase_slug, kernel_type='script', code_file='run.py',
                    language='python', is_private=True, enable_gpu=False, enable_internet=False,
                    dataset_sources=datasets, competition_sources=competitions, kernel_sources=kernels,
                    docker_image=helper['IMAGE'])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(runtime_sha256=sha256(code).hexdigest(), sources={k: metadata[k] for k in
                ('dataset_sources', 'competition_sources', 'kernel_sources')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--freeze-version', type=int)
    parser.add_argument('--freeze-pin')
    parser.add_argument('--np-labels', type=Path)
    print(json.dumps(package(**vars(parser.parse_args())), sort_keys=True))
