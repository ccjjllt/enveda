"""Compare original C53 rank two, the same donor at rank five, and untouched C52."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_v80_c32_c53_isolation as c53
import c53_pubchem_support as support
import mb110_maxsim_deep_grade as mb_grade
import mb110_maxsim_deep_recall as mb_ids
import mb110_v80_deep_c34_score as mb_truth
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken80_v80_archived_pooled_head import emit
import riken80_v80_c49_reserve as riken
import riken80_v80_c49_stage_replay as riken_stages


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SEAL = 'v80_c53_placement_seal.json'
LEDGER = 'v80_c53_placement_ledger.json'
RESULT = 'v80_c53_placement_score.json'
C52, C53 = c53.C52_FILE, c53.C53_FILE
E004 = 'e004_candidate_inputs.json'
ARMS = ('keep_c52', 'original_c53_rank2', 'same_c53_donor_rank5')
POLICY = (
    'Replay the exact author C53 operator on pinned C52 lists with the original Engine2 donor. '
    'Require byte parity with the original C53 and preserve first rank. Rank five repositions the '
    'same rank-two donor within the identical C53 slate, leaving other relative order intact. '
    'A slate shorter than five reuses original C53. Keep-C52 is a no-overlay diagnostic. '
    'Detached scoring covers this stage only, not later candidate or leaderboard changes.'
)


def blind():
    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3' or any(inputs.rglob('labels.parquet')):
        raise ValueError('Expected a label-free mount and the exact competition RDKit')
    path = file_for(inputs, CONFIG['archive'], CONFIG['seal_file'])
    manifest = json.loads(checked(path, CONFIG['seal_pin']))
    if manifest['status'] != 'sealed' or manifest.get('cases', manifest.get('queries')) != CONFIG['cases']:
        raise ValueError('The exact original blind acquisition roster differs')
    raw = {name: checked(path.with_name(name), pin) for name, pin in CONFIG['pins'].items()}
    source, baseline = (original_slates(raw[name]) for name in (C52, C53))
    terminal = original_slates(raw[CONFIG['terminal_file']])
    evidence = json.loads(raw[E004])
    engine = evidence['engine2']
    pubchem = evidence.get('pubchem', {})
    if not (source.keys() == baseline.keys() == terminal.keys() == engine.keys()) or len(source) != CONFIG['cases']:
        raise ValueError('The original stages and terminal do not share the exact cohort')
    replay, report = overlay(raw[C52], engine, out)
    if replay != raw[C53] or ('rank2_overlay.json' in raw and report != json.loads(raw['rank2_overlay.json'])):
        raise ValueError('The original C53 replay does not match its archived bytes')
    cases = {}
    counts = Counter()
    for mid, control in source.items():
        stock = baseline[mid]
        listed = [smi for smi in engine[mid].get('smiles', []) if smi and smi != 'CCO']
        donor = listed[0] if listed else None
        key = metric_identity(donor) if donor else None
        active = bool(control[0] != 'CCO' and key is not None and key != metric_identity(control[0]))
        if (not active and stock != control) or (active and (len(stock) < 2 or stock[1] != donor)):
            raise ValueError('The C53 donor differs from the author policy')
        if stock[0] != control[0] or not 1 <= len(stock) <= 25:
            raise ValueError('C53 moved the protected first rank or exceeded the fixed budget')
        late = stock[:1] + stock[2:5] + stock[1:2] + stock[5:] if active and len(stock) >= 5 else stock
        if Counter(late) != Counter(stock) or late[0] != stock[0]:
            raise ValueError('Placement changed the C53 candidate membership or protected head')
        external = active and key not in map(metric_identity, control)
        counts.update(selected=int(active), changed_at2=int(stock != control), changed_at5=int(late != stock),
                      short=int(active and len(stock) < 5), external=int(external))
        record = dict(terminal=terminal[mid], active=active, slate=dict(zip(ARMS, (control, stock, late), strict=True)))
        if SUPPORT_ARM:
            record.update(support_for(active, donor, control[0], stock, pubchem.get(mid), metric_identity), external=external)
            record['slate'][SUPPORT_ARM] = late if record['support'] == 'unsupported' else stock
            counts[record['support']] += 1
        cases[mid] = record
    if counts['selected'] != report['inserted']:
        raise ValueError('Original donor decisions did not reproduce the archived insertion count')
    digest = emit(out / LEDGER, cases)
    seal = dict(status='sealed', panel=PANEL, cases=len(cases), policy=POLICY, config=CONFIG,
                counts=dict(counts), original_c53_byte_parity=True, overlay=report,
                ledger_sha256=digest, no_labels=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(seal_sha256=emit(out / SEAL, seal), report=seal), allow_nan=False), flush=True)


def read_blind(pin):
    path = file_for(inputs, BLIND, SEAL)
    seal = json.loads(checked(path, pin))
    cases = json.loads(checked(path.with_name(LEDGER), seal['ledger_sha256']))
    if ((seal['status'], seal['panel'], seal['policy'], seal['config'], seal['cases'], seal['original_c53_byte_parity'],
         seal['no_labels'], seal['new_model_requests'], seal['competition_submission']) !=
            ('sealed', PANEL, POLICY, CONFIG, CONFIG['cases'], True, True, 0, False)
            or len(cases) != seal['cases'] or sum(row['active'] for row in cases.values()) != seal['counts']['selected']):
        raise ValueError('The independent C53 grade has the wrong sealed placement prediction')
    return seal, cases


def rank_case(case, scaffold, identify, rank_at):
    slates = case['slate']
    if set(slates) != set(ARMS + ((SUPPORT_ARM,) if SUPPORT_ARM else ())):
        raise ValueError('A sealed row lacks a prespecified arm')
    rankings = {name: list(map(identify, values)) for name, values in slates.items()}
    a, b, c = (rankings[name] for name in ARMS)
    if (len({a[0], b[0], c[0]}) != 1 or Counter(b) != Counter(c)
            or c != (b[:1] + b[2:5] + b[1:2] + b[5:] if case['active'] and len(b) >= 5 else b)
            or (not case['active'] and a != b)):
        raise ValueError('One arm violates the protected first rank or identical donor requirement')
    ranks = {name: rank_at(values) for name, values in rankings.items()}
    if len({rank == 1 for rank in ranks.values()}) != 1 or bool(ranks[ARMS[1]]) != bool(ranks[ARMS[2]]):
        raise ValueError('A placement-only arm changed a protected cutoff')
    result = dict(molecule_id=None, scaffold=scaffold, active=case['active'], **ranks)
    if SUPPORT_ARM:
        expected = ARMS[2] if case['support'] == 'unsupported' else ARMS[1]
        if slates[SUPPORT_ARM] != slates[expected]:
            raise ValueError('The sealed C41-supported arm differs from its prespecified position')
        result.update({key: case[key] for key in ('support', 'formula', 'external')})
    return result


def save_grade(pin, seal, rows, truth_pin):
    pairs = [(ARMS[0], ARMS[1]), (ARMS[2], ARMS[1]), (ARMS[1], ARMS[0]), (ARMS[2], ARMS[0])]
    if SUPPORT_ARM:
        pairs.extend(((SUPPORT_ARM, ARMS[1]), (SUPPORT_ARM, ARMS[2])))

    def compare(group):
        if not group:
            return dict(cases=0)
        metrics = {}
        for arm, comparator in pairs:
            metric = summary(group, arm, comparator)
            for cutoff in metric['cutoffs'].values():
                cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
            metrics[f'{arm}_vs_{comparator}'] = metric
        return dict(cases=len(group), metrics=metrics)

    groups = selected_groups(rows) if SUPPORT_ARM else {'all': rows, 'author_selected': [r for r in rows if r['active']]}
    result = dict(status='scored', panel=PANEL, policy=POLICY, cases=len(rows),
                  blind_seal_sha256=pin, ledger_sha256=seal['ledger_sha256'], exact_detached_truth_sha256=truth_pin,
                  groups={name: compare(group) for name, group in groups.items()},
                  no_individual_rows=True, new_model_requests=0, competition_submission=False)
    print(json.dumps(dict(result_sha256=emit(out / RESULT, result), report=result), allow_nan=False), flush=True)


def grade_riken(pin, truth_code, truth_pin):
    seal, cases = read_blind(pin)
    rows = {}

    def capture_truth(mid, scaffold, final_rank, reconstructed, rank_at, identify):
        if mid in rows or rank_at(list(map(identify, cases[mid]['terminal']))) != final_rank:
            raise ValueError('Existing detached terminal ranks differ from this roster')
        rows[mid] = rank_case(cases[mid], scaffold, identify, rank_at)

    with TemporaryDirectory(prefix='riken-c53-exact-truth-') as directory:
        scratch = Path(directory)
        context = dict(replay_out=scratch, capture_truth=capture_truth)
        exec(compile(truth_code, 'original_riken_truth.py', 'exec'), context)
        if sha256((scratch / TRUTH_RESULT).read_bytes()).hexdigest() != truth_pin or rows.keys() != cases.keys():
            raise ValueError('The original detached truth analysis did not reproduce')
    save_grade(pin, seal, list(rows.values()), truth_pin)


def grade_mb(pin):
    seal, cases = read_blind(pin)
    truths, stock = grade_truths(inputs)
    if truths.keys() != cases.keys() or any(cases[mid]['terminal'] != slate for mid, slate in stock.items()):
        raise ValueError('The archived terminal rosters differ')
    identify = identity_function()
    rows = []
    for mid, (target, _, label) in truths.items():
        def rank_at(slate):
            return next((i for i, key in enumerate(slate, 1) if identity_key(key) == target), 0)

        rows.append(rank_case(cases[mid], label['scaffold'], identify, rank_at))
    save_grade(pin, seal, rows, LABEL_PIN)


def pin_inputs(panel):
    if panel == 'mb110':
        witness = json.loads((REFS / '075-c45-terminal-witness-2026-11-29.json').read_bytes())['prediction']['inputs'][panel]
        if witness['ref'] != mb_truth.BASE_REF or witness['files']['koushik_stock.csv'] != mb_truth.BASE_STOCK_PIN:
            raise ValueError('The scored MassBank archive changed')
        names = (C52, C53, E004, 'koushik_stock.csv')
        return dict(archive=witness['ref'], seal_file=witness['seal_file'], seal_pin=witness['seal_sha256'],
                    cases=110, terminal_file='koushik_stock.csv', pins={name: witness['files'][name] for name in names})
    prediction = json.loads((REFS / '075-riken80-v80-c49-reserve-blind-2026-11-30.json').read_bytes())
    grade = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
    frozen = riken.split.frozen_inputs()[panel]
    if ((prediction['status'], prediction['result']['config']['archive'], grade['status'], grade['result']['archive_ref']) !=
            ('VERIFIED_BLIND', frozen['archive'], 'VERIFIED_RETROSPECTIVE', frozen['archive'])):
        raise ValueError('The archived RIKEN acquisitions changed')
    terminal_file = riken.truth_source.STAGES['final']
    pins = {C52: riken_stages.E006_SHA, C53: riken_stages.C53_SHA, E004: prediction['result']['early_sha256'],
            'rank2_overlay.json': riken_stages.AUDIT_PINS['rank2_overlay.json'], terminal_file: grade['result']['stage_hashes']['final']}
    return dict(archive=frozen['archive'], seal_file='pc_guard_blind_seal.json', seal_pin=frozen['seal'],
                cases=80, terminal_file=terminal_file, pins=pins)


def build(panel, stage, out, author=None, blind_pin=None, pubchem_support=False):
    owner = riken.OWNER if panel == 'riken80' else 'qingyu1232'
    slug = f'enveda-075-{panel}-v80-c53-placement'
    config = pin_inputs(panel)
    if pubchem_support:
        slug = f'enveda-075-{panel}-v80-c53-pc-support'
    suffix = 'c53_pc_support' if pubchem_support else 'c53_placement'
    values = dict(PANEL=panel, CONFIG=config, CASES=config['cases'], SEAL=SEAL.replace('c53_placement', suffix),
                  LEDGER=LEDGER.replace('c53_placement', suffix), C52=C52, C53=C53, E004=E004,
                  RESULT=RESULT.replace('c53_placement', suffix), ARMS=ARMS,
                  POLICY=POLICY + (' ' + support.POLICY if pubchem_support else ''), BLIND=f'{owner}/{slug}/1',
                  SUPPORT_ARM=support.ARM if pubchem_support else None)
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    shared = [functions(HERE / 'sim_pair_real_blind.py', ('checked', 'file_for', 'original_slates')), getsource(emit)]
    competitions = []
    if stage == 'blind':
        if author is None:
            raise ValueError('Pass the exact public v80 author notebook with --author')
        source = c53.author_cells(author)
        parts = [*source, getsource(c53.overlay), getsource(blind)]
        if pubchem_support:
            parts.append(getsource(support.support_for))
        mounts, outputs, entry = [config['archive']], [values['SEAL'], values['LEDGER']], 'blind()'
    else:
        if not re.fullmatch('[a-f0-9]{64}', blind_pin or ''):
            raise ValueError('Pass the exact remote blind seal with --blind-pin')
        slug += '-score'
        outputs = [values['RESULT']]
        parts = [functions(HERE / 'npx_head_protection.py', ('summary',)), *map(getsource, (read_blind, rank_case, save_grade))]
        if pubchem_support:
            parts.append(getsource(support.selected_groups))
        if panel == 'riken80':
            witness = json.loads((REFS / '075-riken-v80-terminal-loss-map-2026-11-30.json').read_bytes())
            truth_code, truth_meta = riken.truth_emitter(witness)
            values.update(TRUTH_RESULT=riken.truth_source.RESULT)
            mounts = [values['BLIND'], *truth_meta['kernel_sources']]
            competitions = truth_meta['competition_sources']
            parts.append(getsource(grade_riken))
            entry = f'grade_riken({blind_pin!r}, {truth_code!r}, {witness["result_sha256"]!r})'
        else:
            names = ('LABEL_REF', 'LABEL_PIN', 'QUERIES_PIN', 'BASE_REF', 'BASE_STOCK_PIN', 'SOURCES')
            values.update({name: getattr(mb_truth, name) for name in names}, CONTROL=mb_truth.frozen_control())
            mounts = [values['BLIND'], mb_truth.BASE_REF, mb_truth.LABEL_REF]
            parts.extend(('from functools import lru_cache',
                          functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
                          *map(getsource, (mb_ids.identity_key, mb_truth.label_data, mb_grade.grade_truths, grade_mb))))
            entry = f'grade_mb({blind_pin!r})'
    header = ('import csv,json,subprocess,sys\nfrom collections import Counter,defaultdict\n'
              'from hashlib import sha256\nfrom io import BytesIO,StringIO\nfrom pathlib import Path\n'
              'from tempfile import TemporaryDirectory\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    runtime = '\n\n'.join((header, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in values.items()),
                           *shared, *parts, entry)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                kernel_sources=mounts, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(outputs=outputs, labels_mounted=stage == 'grade',
                         new_model_requests=0, device='CPU', timeout_seconds=2400))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=('riken80', 'mb110'))
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--author', type=Path)
    parser.add_argument('--blind-pin')
    parser.add_argument('--pubchem-support', action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
