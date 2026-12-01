"""Transfer MassBank's inverse-fragment and C34 combination to the full CASMI windows."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_c34_msbuddy_same_account_score as public
import casmi2022_v80_c34_formula_supply as prior
import los_e18057_fpnet_cache as native
import mb110_fragment_inverse_retrieval as mb
import native_reciprocal_fragment_likelihood as graph
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-c34-inverse-fragment'
COHORT_SEAL = 'casmi2022_c34_fullwidth_seal.json'
QUERY = 'casmi2022_measured_physical_queries.parquet'
POOL = 'casmi2022_c34_fullwidth_pool.parquet'
LINKS = 'casmi2022_c34_fullwidth_evidence.json'
OLD_SEAL = 'casmi2022_c34_width_rank_seal.json'
OLD_LEDGER = 'casmi2022_c34_width_rank_ledger.zlib'
SEAL = 'casmi2022_c34_inverse_fragment_seal.json'
ORDERS = 'casmi2022_c34_inverse_fragment_orders.json'
RESULT = 'casmi2022_c34_inverse_fragment_score.json'
ARMS = ('c34', 'fragment', 'real', 'shift')
SLOTS = (2, 6)
RRF_OFFSET = 60.
POLICY = (
    'Reuse the uncapped first three formula windows and exact C34 real-spectrum dot-product order. '
    'Require original C34 top 25 and five outsider offers to reproduce on every scored case. '
    'For measured protonated spectra add inverse-occurrence candidate graph evidence from the MassBank '
    'protocol, using the original precursor and a prespecified signed 0.1 Da peak offset. Both graph '
    'arms retain the native C34 evidence and use equal reciprocal ranks with offset 60. Freeze up to '
    '25 candidates per arm and one non-stock offer at the same fixed slots. The blind run sees all '
    '177 opaque acquisitions. Only detached grade reconstructs truth and the 42 eligible IDs.'
)


def write_report(path, data):
    raw = (json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def stock_lists(path, pin):
    reader = csv.DictReader(StringIO(checked(path, pin).read_text()))
    lists = {row['molecule_id']: row['smiles'].split(';') for row in reader}
    if (reader.fieldnames != ['molecule_id', 'smiles'] or len(lists) != CASES or roster(lists) != ROSTER_PIN
            or any(not 1 <= len(items) <= 25 or not all(items) for items in lists.values())):
        raise ValueError('The original terminal slate or opaque roster changed')
    return lists


def rank_window(task):
    from casmi import chem
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    mid, data, scan, projections, previous, terminal, bits = task
    RDLogger.DisableLog('rdApp.*')
    keys = [row['metric_key_sha256'] for row in data]
    if len(set(keys)) != len(keys) or any(row['molecule_id'] != mid for row in data):
        raise ValueError('Expected an entire deduplicated window per query')
    raw = []
    for start in range(0, len(data), 256):
        fps = [chem.raw_fingerprint(row['smiles']) for row in data[start:start + 256]]
        if any(fp is None for fp in fps):
            raise ValueError('Original C34 replay lost a candidate')
        raw.append(np.asarray([fp[bits] for fp in fps], dtype=np.float32) @ projections)
    c34 = np.argsort(-np.concatenate(raw)[:, 0], kind='stable')
    rank_sort = np.empty(len(data), dtype=int)
    rank_sort[c34] = np.arange(len(data))
    terminal_set = set(terminal)

    def top(order, offset=0):
        return [keys[i] for i in order[:25]] if not offset else [keys[i] for i in order if keys[i] not in terminal_set][:offset]

    basic = top(c34)
    if basic != previous['top'] or top(c34, 5) != previous['offers']:
        raise ValueError(f'Original width C34 order did not reproduce for {mid}')
    active = scan['adduct'] == '[M+H]+' and scan['instrument_type'] == 'Orbitrap' and scan['collision_energy_ev'] is not None
    measured, weights = scan_peaks(scan) if active else (np.empty(0), np.empty(0))
    active = active and len(measured) >= 4
    ranked = {arm: c34 for arm in ARMS}
    observed = offset = ambiguity = 0
    if active:
        tolerance = np.clip(measured * 20e-6, .003, .015)
        shifted = measured + (.1 if sha256(mid.encode()).digest()[0] & 1 else -.1)
        real = np.zeros((len(data), len(measured)), dtype=np.float32)
        null = np.zeros_like(real)
        precursor = float(scan['precursor_mz'])
        for index, row in enumerate(data):
            literal = row['smiles']
            mol = Chem.MolFromSmiles(literal)
            if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
                ambiguity += 1
                continue
            mass = CalcExactMolWt(mol)
            delta = precursor - (mass + PROTON)
            if abs(delta) > precursor * 1e-5:
                ambiguity += 1
                continue
            proposals = [(mz, .5 if kind.startswith('ring:') else 1.)
                         for mz, kind in fragments(literal, CalcMolFormula(mol), mass)]
            real[index] = supports(proposals, measured, tolerance, delta)
            null[index] = supports(proposals, shifted, tolerance, delta)
        prior_score = 1. / (RRF_OFFSET + 1 + rank_sort)

        def combine(values):
            frequency = np.log((len(data) + 1.) / (1. + (values > 0).sum(axis=0)))
            graph_score = values @ (frequency * weights)
            graph_order = np.lexsort((rank_sort, -graph_score))
            reverse = np.empty(len(data), dtype=int)
            reverse[graph_order] = np.arange(len(data))
            fused = prior_score + 1. / (RRF_OFFSET + 1 + reverse)
            return graph_order, np.lexsort((rank_sort, -fused)), int((graph_score > 0).sum())

        ranked['fragment'], ranked['real'], observed = combine(real)
        _, ranked['shift'], offset = combine(null)
    tops = {arm: top(order) for arm, order in ranked.items()}
    offers = {arm: top(order, 1) if active else [] for arm, order in ranked.items()}
    if len({len(v) for v in tops.values()}) != 1 or len({len(v) for v in offers.values()}) != 1:
        raise ValueError('Unequal shortlist or fixed-slot offer budget')
    return mid, dict(active=active, count=len(data), top=tops, offers=offers, measured_positive=observed,
                     shift_positive=offset, outside_native_mass_or_charge=ambiguity)


def blind():
    from multiprocessing import get_context
    from time import monotonic
    import torch
    from rdkit import RDLogger, rdBase

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3' or any(next(inputs.rglob(name), None) is not None
            for name in (LABEL_FILE, EXPOSURE_FILE, 'casmi2022_public_grade_asset.json')):
        raise ValueError('Blind ranking requires the exact identity runtime without held-side assets')
    seal_path = checked(file_for(inputs, COHORT_REF, COHORT_SEAL), COHORT_PIN)
    cohort = json.loads(seal_path.read_bytes())
    if ((cohort['status'], cohort['cases'], cohort['formula_depth'], cohort['counts']['unique_identities'],
         cohort['source_inputs'], cohort['no_labels'], cohort['competition_submission']) != (
            'sealed', CASES, 3, 496501, BLIND_PINS, True, False)):
        raise ValueError('The sealed full-width acquisition and candidate fixture changed')
    query, pool_path, links_path = [checked(seal_path.with_name(name), cohort['files'][name]['sha256'])
                                    for name in (QUERY, POOL, LINKS)]
    cases = json.loads(links_path.read_bytes())['cases']
    previous_path = checked(file_for(inputs, OLD_REF, OLD_SEAL), OLD_PIN)
    previous = json.loads(previous_path.read_bytes())
    if (previous['source_cohort_sha256'], previous['inputs'], previous['positions'], previous['omitted']) != (
            COHORT_PIN, BLIND_PINS, 496501, 0):
        raise ValueError('Expected the exactly independently scored earlier C34 orders')
    old = json.loads(zlib.decompress(checked(previous_path.with_name(OLD_LEDGER), previous['ledger_sha256']).read_bytes()))
    archive_path = checked(file_for(inputs, ARCHIVE, BLIND_SEAL), BLIND_PINS['archive_seal'])
    original = json.loads(checked(archive_path.with_name('pc_lists.json'), BLIND_PINS['pc']).read_bytes())
    stock = stock_lists(archive_path.with_name('casmi2022_v4.csv'), BLIND_PINS['terminal'])
    scans = {row['molecule_id']: row for row in pq.read_table(query).to_pylist()}
    if not old.keys() == cases.keys() == stock.keys() == scans.keys() == original.keys():
        raise ValueError('The anonymous source, previous order, and acquisition rosters differ')
    model, fold, pool, _, _ = native_paths(inputs, BLIND_PINS)
    sys.path.insert(0, str(model / 'code'))
    from casmi import chem, fpnet

    bits = np.load(pool / 'fp_bits.npy', allow_pickle=False)
    if (bits.shape != (N_BITS,) or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS
            or not np.array_equal(bits, np.load(fold.with_name('fp_bits.npy'), allow_pickle=False))):
        raise ValueError('Native three-checkpoint fingerprint axes changed')
    identify = identity_function()
    terminal = {mid: [identity_pin(identify(x)) for x in order] for mid, order in stock.items()}
    table = pq.ParquetFile(pool_path)

    def tasks():
        for group in range(table.num_row_groups):
            rows = table.read_row_group(group).to_pylist()
            mid = rows[0]['molecule_id']
            expected = cases[mid]['counts']['unique_identities']
            donor = cases[mid]['wrong']['donor_id'] if cases[mid]['wrong'] else None
            if len(rows) != expected or old[mid]['candidates'] != expected or old[mid]['donor'] != donor:
                raise ValueError('The archived projection no longer covers an exact window')
            projected = np.stack([vectors[mid], *([vectors[donor]] if donor else [])], axis=1)
            yield mid, rows, scans[mid], projected, old[mid]['ranks']['real'], terminal[mid], bits

    outputs = {}
    with get_context('fork').Pool(min(4, len(os.sched_getaffinity(0)))) as workers:
        torch.set_num_threads(4)
        bank = fpnet.ModelBank([str(model / 'fpnet_0.pt'), str(model / 'fpnet_1.pt'), str(fold)], device='cpu')
        groups = observations(query, original, chem)
        vectors = {mid: molecule_logits(bank, group) for mid, group in groups.items()}
        if vectors.keys() != old.keys() or any(v is None or v.shape != (N_BITS,) or not np.isfinite(v).all()
                                            for v in vectors.values()):
            raise ValueError('Invalid original C34 vector')
        for mid, data in workers.imap_unordered(rank_window, tasks()):
            if mid in outputs:
                raise ValueError('Duplicate candidate window')
            outputs[mid] = data
            if len(outputs) % 16 == 0:
                print(f'CASMI windows completed: {len(outputs)}', flush=True)
    for mid in cases.keys() - outputs.keys():
        if cases[mid]['counts'].get('unique_identities', 0):
            raise ValueError('A nonempty sealed window was not evaluated')
        outputs[mid] = dict(active=False, count=0, top={arm: [] for arm in ARMS}, offers={arm: [] for arm in ARMS})
    if sum(row['count'] for row in outputs.values()) != 496501:
        raise ValueError('Ranking did not cover the sealed catalog')
    pin = write_report(out / ORDERS, dict(sorted(outputs.items())))
    result = dict(status='sealed', cases=len(outputs), positions=496501, plan_sha256=pin, policy=POLICY,
                  active=sum(row['active'] for row in outputs.values()), original_c34_windows=table.num_row_groups,
                  measured_graph_support=sum(r.get('measured_positive', 0) for r in outputs.values()),
                  shifted_graph_support=sum(r.get('shift_positive', 0) for r in outputs.values()),
                  no_labels=True, competition_submission=False, elapsed_s=monotonic() - started,
                  runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    write_report(out / SEAL, result)
    print(json.dumps(result), flush=True)


def grade(blind_pin):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The official identity runtime differs')
    path = checked(file_for(inputs, BLIND_REF, SEAL), blind_pin)
    seal = json.loads(path.read_bytes())
    scores = json.loads(checked(path.with_name(ORDERS), seal['plan_sha256']).read_bytes())
    if (seal['status'], seal['cases'], seal['positions'], seal['policy'], seal['no_labels']) != ('sealed', CASES, 496501, POLICY, True):
        raise ValueError('Not the verified detached candidate freeze')
    exposure_path = checked(file_for(inputs, GRADE_PINS['exposure_ref'], EXPOSURE_FILE), GRADE_PINS['exposure'])
    audit = json.loads(exposure_path.read_bytes())
    held = json.loads(checked(exposure_path.with_name(audit['eligible_ids']['file']), GRADE_PINS['eligible']).read_bytes())
    labels = reproduce_labels(inputs, RELEASE)
    stock = stock_lists(file_for(inputs, ARCHIVE, 'casmi2022_v4.csv'), BLIND_PINS['terminal'])
    if (audit['status'], audit['blind_roster_sha256'], len(held), len(set(held))) != ('AUDITED', ROSTER_PIN, 42, 42) \
            or not set(held) <= labels.keys() or scores.keys() != stock.keys() or labels.keys() != stock.keys():
        raise ValueError('Independent CASMI eligibility or official identity roster changed')
    identify = identity_function()

    def rank(members, key):
        return members.index(key) + 1 if key in members else 0

    rows = []
    for mid in held:
        identity = identify(labels[mid])
        if identity is None:
            raise ValueError('A fixed held identity could not normalize')
        key = identity_pin(identity)
        original = [identity_pin(identify(s)) for s in stock[mid]]
        record = scores[mid]
        outcome = dict(stock=rank(original, key), active=record['active'])
        for arm in ARMS:
            tops, offers = record['top'][arm], record['offers'][arm]
            if len(tops) != min(25, record['count']) or len(set(tops)) != len(tops) \
                    or len(offers) > 1 or (set(offers) & set(original)):
                raise ValueError('Invalid candidate or offer ledger')
            outcome[arm] = rank(tops, key)
            for slot in SLOTS:
                revised = (original[:slot - 1] + offers + original[slot - 1:])[:len(original)] if slot <= len(original) else original
                outcome[f'{arm}_at{slot}'] = rank(revised, key)
        rows.append(outcome)
    if sum(row['stock'] > 0 for row in rows) != 23 or sum(row['stock'] == 1 for row in rows) != 7:
        raise ValueError('Published native C34 terminal baseline did not reproduce')

    def summarize(records):
        names = ('stock', *ARMS, *(f'{arm}_at{slot}' for slot in SLOTS for arm in ARMS))
        metrics = {}
        for arm in names:
            ranks = [row[arm] for row in records]
            metrics[arm] = dict(top1=ranks.count(1), top5=sum(0 < r <= 5 for r in ranks),
                                top25=sum(bool(r) for r in ranks), mrr25=fsum(1 / r for r in ranks if r) / len(ranks))
        pairs = {}
        for control in ('c34', 'shift'):
            for cutoff in (5, 25):
                signs = [(0 < row['real'] <= cutoff, 0 < row[control] <= cutoff) for row in records]
                gain, loss = signs.count((True, False)), signs.count((False, True))
                paired_p = min(1., 2 * sum(comb(gain + loss, i) for i in range(min(gain, loss) + 1)) / (2 ** (gain + loss)))
                pairs[f'real_vs_{control}_top{cutoff}'] = dict(gained=gain, lost=loss, exact_p=paired_p)
        return dict(cases=len(records), metrics=metrics, pairs=pairs)

    groups = dict(all=rows, stock_miss=[r for r in rows if not r['stock']],
                  measured_h=[r for r in rows if r['active']],
                  measured_h_stock_miss=[r for r in rows if r['active'] and not r['stock']])
    report = dict(status='scored', policy=POLICY, blind_sha256=blind_pin,
                  groups={name: summarize(group) for name, group in groups.items() if group},
                  no_individual_rows=True, competition_submission=False, runtime_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    write_report(out / RESULT, report)
    print(json.dumps(report), flush=True)


def build(stage, output, native_package=None, blind_pin=None, grade_version=1):
    cohort = json.loads((REFS / '075-casmi2022-c34-width-blind-parallel-2026-11-30.json').read_bytes())
    old = json.loads((REFS / '075-casmi2022-c34-width-rank-2026-11-30.json').read_bytes())
    original = json.loads((REFS / '075-casmi2022-v80-c34-formula-supply-2026-11-30.json').read_bytes())
    recorded = original['stages']['blind']['seal']['inputs']
    blind_pins, grade_pins = prior.experiment_pins(recorded['native_chemistry'])
    if (cohort['status'] != 'VERIFIED_ASSET' or old['kaggle_status'] != 'COMPLETE'
            or old['result']['source_cohort_sha256'] != cohort['aggregate_sha256']
            or not (cohort['result']['source_inputs'] == old['result']['inputs'] == recorded == blind_pins)):
        raise ValueError('The historical full-width custody chain is not verified')
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    settings = {k: globals()[k] for k in ('COHORT_SEAL', 'QUERY', 'POOL', 'LINKS', 'OLD_SEAL', 'OLD_LEDGER',
                                         'SEAL', 'ORDERS', 'RESULT', 'ARMS', 'SLOTS', 'RRF_OFFSET', 'POLICY')}
    settings.update({k: getattr(prior.panel, k) for k in ('CASES','ROSTER_PIN','LABEL_FILE','EXPOSURE_FILE','BLIND_SEAL')})
    settings.update(BLIND_REF=f'{prior.OWNER}/{SLUG}-blind/1', ARCHIVE=prior.ARCHIVE, BLIND_PINS=blind_pins)
    helper = [getsource(f) for f in (native.digest, native.mounted, native.checked, prior.file_for,
                                    prior.roster, prior.identity_pin, write_report, stock_lists)]
    if stage == 'blind':
        raw = native_package.read_bytes()
        if sha256(raw).hexdigest() != original['blind_package']['runtime_sha256']:
            raise ValueError('The recovered original CASMI source package differs from its receipt')
        origin = ast.parse(raw).body[-1].value
        archived, snippets, _ = map(ast.literal_eval, origin.args[2:])
        if archived != blind_pins:
            raise ValueError('Archived CASMI source pins differ from the verified chain')
        assets = native.literals(raw.decode(), 'ASSET', 'FOLD', 'POPULARITY', 'PRIOR_HELPER_SHA', 'POOL_SHA',
                                 'CHECKPOINTS', 'BIT_PIN')
        logits = native.function(snippets['probe_core2.py'], 'molecule_logits')
        if sha256(logits.encode()).hexdigest() != native.HELPER_PIN:
            raise ValueError('The published C34 aggregation helper changed')
        context = (FRONTIER / 'virtual_np/score.py').read_text()
        settings.update(assets, **native.literals(context, 'SPECTRUM_FIELDS'), N_BITS=native.N_BITS,
                        COHORT_REF=cohort['ref'], COHORT_PIN=cohort['aggregate_sha256'],
                        OLD_REF=old['ref'], OLD_PIN=old['aggregate_sha256'])
        settings.update({k: getattr(graph, k) for k in ('ELEMENT_MASS','PROTON','MAX_ATOMS','MAX_BRIDGES',
                                                       'MAX_RING_PAIRS','MAX_MASSES','MIN_FRAGMENT','MIN_LOSS')})
        helper += [getsource(prior.native_paths), native.function(context, 'observations'), logits,
                   *(getsource(f) for f in (graph.cut_class, graph.disconnect, graph.closed_shell, graph.fragments,
                                             mb.scan_peaks, mb.supports, rank_window, blind)), 'blind()']
        mounts, datasets = [cohort['ref'], old['ref'], prior.ARCHIVE], original['blind_package']['dataset_sources']
        slug, outputs = SLUG + '-blind', [SEAL, ORDERS]
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Independent grade requires the exact verified blind seal')
        assets = json.loads((REFS / '075-casmi2022-holdout-assets-2026-11-29.json').read_bytes())
        release = assets['verified_assets']['blind']['manifest']['archive']
        if (assets['status'] != 'VERIFIED' or release != assets['verified_assets']['labels']['manifest']['archive']
                or assets['verified_assets']['labels']['manifest_sha256'] != prior.panel.LABEL_MANIFEST_PIN
                or assets['verified_assets']['blind']['manifest_sha256'] != prior.panel.BLIND_PIN):
            raise ValueError('Public CASMI source asset changed')
        settings.update({k: getattr(prior.panel, k) for k in ('BLIND_FILE','BLIND_PIN','QUERY_PIN','LABEL_MANIFEST',
                                                            'LABEL_PIN','LABEL_MANIFEST_PIN')})
        settings.update(PUBLIC_REF=public.PUBLIC_REF, PUBLIC_SEAL=public.PUBLIC_SEAL, MIRROR=prior.MIRROR,
                        GRADE_PINS=grade_pins, RELEASE=release)
        public_parser = Path(public.acquisition.__file__).read_text().split('\ndef package(destination):',1)[0]
        label_reproduction = getsource(public.reproduce_labels)
        expects_bytes = 'json.loads(checked(mirror, BLIND_PIN))'
        if label_reproduction.count(expects_bytes) != 1:
            raise ValueError('The public label parser no longer has the expected bytes adapter')
        label_reproduction = label_reproduction.replace(expects_bytes, 'json.loads(checked(mirror, BLIND_PIN).read_bytes())')
        helper = [public_parser, 'public_roster=roster', *helper, getsource(public.acquisition_key),
                  label_reproduction, getsource(grade), f'grade({blind_pin!r})']
        mounts = [settings['BLIND_REF'], public.PUBLIC_REF, prior.MIRROR, prior.ARCHIVE, grade_pins['exposure_ref']]
        datasets, outputs = [common['WHEEL'] + '/1'], [RESULT]
        slug = SLUG + '-grade'
    header = ('import csv,json,os,subprocess,sys,zlib\nfrom collections import Counter\nfrom functools import lru_cache\n'
              'from hashlib import file_digest,sha256\nfrom io import StringIO\nfrom itertools import combinations\n'
              'from math import comb,fsum,isclose,isfinite\nfrom pathlib import Path\n'
              'for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[variable]="1"\n'
              'import numpy as np\nimport pandas as pd\nimport pyarrow.parquet as pq\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    # Public parser starts with a future import on some historical releases.
    if stage == 'grade':
        parser, *remaining = helper
        helper = [*remaining]
        sections = [parser, header]
    else:
        sections = [header]
    code = '\n\n'.join((*sections, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k,v in settings.items()),
                         functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)), *helper)) + '\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{prior.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                dataset_sources=datasets, kernel_sources=mounts, docker_image=common['IMAGE'])
    return write_package(output, meta, code.encode(), dict(stage=stage, device='CPU', outputs=outputs,
                         output=outputs[0], blind_pin=blind_pin), version=1 if stage == 'blind' else grade_version)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('blind', 'grade'))
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--native-package', type=Path)
    cli.add_argument('--blind-pin')
    cli.add_argument('--grade-version', type=int, default=1)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
