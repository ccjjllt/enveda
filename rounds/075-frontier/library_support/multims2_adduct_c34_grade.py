"""Grade sealed C34 orders against independently recovered MultiMS2 author labels."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import msg_dual_adduct_grade as shared_grade
import msg_dual_adduct_rank as prediction
import multims2_dual_adduct_census as census
import riken_fp_uniq as stock
from zenotof_ion_probe import measured_energy


HERE = Path(__file__).resolve().parent
ROOT = census.ROOT
OUTPUT = 'multims2_adduct_c34_grade.json'
SLUG = 'enveda-075-multims2-adduct-c34-grade'
RANK_RECEIPT = '075-multims2-adduct-c34-rank-2026-12-01.json'
SOURCE_RECEIPT = '075-multims2-source-2026-11-30.json'
CORE_ARMS = ('h_only', 'stock', 'stock_rev', 'separated')
WRONG_ARMS = ('stock_wrong', 'separated_wrong')
LATE_FUSION_GRADE_SLUG = 'enveda-075-multims2-c34-late-fusion-grade'
LATE_FUSION_ARMS = ('h_only', 'na_only', 'stock', 'separated', 'late_fusion')
LATE_FUSION_WRONG_ARMS = ('na_wrong_only', 'late_fusion_wrong')


def peak_key(scan):
    return sha256(json.dumps((scan['mz'], scan['it']), separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def bind_truth(source, pairs):
    from gzip import open as gzip_open
    from itertools import product

    identify = identity_function()
    signatures = {
        (scan['adduct'], scan['prec'], scan['ce'], peak_key(scan))
        for pair in pairs for scan in (pair['proton'], pair['sodium'])
    }
    windows = {signature[:3] for signature in signatures}
    matched = defaultdict(list)
    with gzip_open(source, 'rt') as rows:
        for line in rows:
            record = json.loads(line)
            if record['mode'] != 'positive' or record['adduct'] not in ('[M+H]+', '[M+Na]+') or not record['dataset']:
                continue
            energy = measured_energy(record['energy'])
            if energy is None or energy[1] != 1:
                continue
            window = (record['adduct'], float(record['precursor']), energy[0])
            if window not in windows or len(record['peaks']) < 6:
                continue
            peaks = normalize(*zip(*record['peaks']))
            if peaks is None:
                continue
            mz, intensities = peaks
            if np.count_nonzero(mz < window[1] - .5) < 6:
                continue
            signature = (*window, peak_key(dict(mz=mz.tolist(), it=intensities.tolist())))
            if signature in signatures and (identity := identify(record['smiles'])) is not None:
                matched[signature].append((identity, record['dataset'], record['energy'], record['accession']))

    truth, sodium_records = {}, {}
    for pair in pairs:
        h, na = pair['proton'], pair['sodium']
        if (h['adduct'], na['adduct']) != ('[M+H]+', '[M+Na]+') or h['ce'] != na['ce']:
            raise ValueError('Frozen authentic arms must share their measured energy')
        left, right = ((scan['adduct'], scan['prec'], scan['ce'], peak_key(scan)) for scan in (h, na))
        bindings = []
        for proton, sodium in product(matched[left], matched[right]):
            identity, dataset, energy, h_accession = proton
            if sodium[:3] != proton[:3]:
                continue
            token = (identity[0], dataset, energy, h_accession, sodium[3])
            if sha256(repr(token).encode()).hexdigest()[:24] == pair['alias']:
                bindings.append((identity, dataset, energy))
        if len(bindings) != 1:
            raise ValueError('An anonymous measured pair did not independently bind exactly one author pair')
        truth[pair['alias']] = bindings[0]
        sodium_records[pair['alias']] = (na['prec'], peak_key(na))

    verified_wrong, by_donor_count = set(), Counter()
    for pair in pairs:
        if (wrong := pair['wrong_sodium']) is None:
            continue
        na = pair['sodium']
        identity, dataset, energy = truth[pair['alias']]
        if (wrong['adduct'], wrong['prec'], wrong['ce']) != (na['adduct'], na['prec'], na['ce']):
            raise ValueError('Wrong sodium failed to preserve recipient acquisition metadata')
        wrong_peaks = peak_key(wrong)
        donors = {
            other for alias, (other, author_dataset, author_energy) in truth.items()
            if other != identity and author_dataset == dataset and author_energy == energy
            and sodium_records[alias][1] == wrong_peaks
            and abs(sodium_records[alias][0] - na['prec']) == pair['donor_gap_da'] <= 10
        }
        by_donor_count[len(donors)] += 1
        if len(donors) == 1:
            verified_wrong.add(pair['alias'])
    return {alias: record[0] for alias, record in truth.items()}, verified_wrong, dict(by_donor_count)


def late_fusion_summary(rows, arms):
    from random import Random

    common = dict(identities=len(rows), truth_in_fixed_pool=sum(row['in_pool'] for row in rows), metrics={})
    if not rows:
        return common

    def rr(position):
        return 1. / position if position else 0.

    for arm in arms:
        ranks = [row[arm] for row in rows]
        common['metrics'][arm] = dict(mrr25=sum(map(rr, ranks)) / len(rows), top1=ranks.count(1),
                                      top5=sum(1 <= rank <= 5 for rank in ranks), top25=sum(map(bool, ranks)))

    contrasts = [('late_fusion', 'h_only'), ('na_only', 'h_only'), ('late_fusion', 'separated'),
                 ('late_fusion', 'stock')]
    if 'late_fusion_wrong' in arms:
        contrasts += [('late_fusion', 'late_fusion_wrong'), ('na_only', 'na_wrong_only'),
                      ('late_fusion_wrong', 'h_only')]
    for arm, baseline in contrasts:
        differences = [rr(row[arm]) - rr(row[baseline]) for row in rows]
        random = Random(113001)
        bootstrap = sorted(sum(random.choices(differences, k=len(rows))) / len(rows) for _ in range(2000))
        common[f'{arm}_vs_{baseline}'] = dict(
            delta_mrr25=sum(differences) / len(rows), ci95=[bootstrap[49], bootstrap[1949]],
            top1_gained=sum(row[arm] == 1 and row[baseline] != 1 for row in rows),
            top1_lost=sum(row[baseline] == 1 and row[arm] != 1 for row in rows),
            top5_gained=sum(1 <= row[arm] <= 5 and not 1 <= row[baseline] <= 5 for row in rows),
            top5_lost=sum(1 <= row[baseline] <= 5 and not 1 <= row[arm] <= 5 for row in rows),
        )
    return common


def acquisition_stability(acquisitions, late_fusion=False):
    from random import Random

    def rr(row, arm):
        return 1 / row[arm] if row[arm] else 0.

    def effect(row):
        return rr(row, 'late_fusion') - rr(row, 'h_only') if late_fusion else rr(row, 'separated') - rr(row, 'stock')

    def interval(clusters):
        count = len(clusters)
        if not count:
            return dict(identities=0, acquisition_groups=0)
        values = [sum(group) / len(group) for group in clusters]
        random = Random(113001)
        boot = sorted(sum(random.choices(values, k=count)) / count for _ in range(2000))
        return dict(identities=count, acquisition_groups=sum(map(len, clusters)),
                    delta_mrr25=sum(values) / count, ci95=[boot[49], boot[1949]])

    full = interval([[effect(row) for _, row in group] for group in acquisitions.values()])
    if late_fusion:
        paired = [[rr(row, 'late_fusion') - rr(row, 'late_fusion_wrong') for _, row in group if row['wrong']]
                  for group in acquisitions.values()]
        return dict(late_fusion_vs_h_only=full,
                    late_fusion_real_vs_wrong=interval([cluster for cluster in paired if cluster]))
    paired = [[effect(row) - rr(row, 'separated_wrong') + rr(row, 'stock_wrong') for _, row in group if row['wrong']]
              for group in acquisitions.values()]
    return dict(separated_vs_stock=full,
                real_vs_wrong_change_from_separation=interval([cluster for cluster in paired if cluster]))


def grade(out, refs, late_fusion=False):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    names = dict(freeze=refs['freeze']['seal'], rank=RANK_SEAL, asset=SOURCE_SEAL)
    mounted_refs = dict(refs, freeze=refs['freeze_mount'])
    paths = {kind: checked(mounted(name, mounted_refs[kind]['ref'].split('/')[1]), mounted_refs[kind]['pin'])
             for kind, name in names.items()}
    f, r, a = (json.loads(paths[kind].read_bytes()) for kind in names)
    if (any(seal['status'] != 'sealed' for seal in (f, r, a)) or r['freeze'] != refs['freeze']
            or f['source_ref'] != refs['asset']['ref'] or f['source_sha256'] != refs['asset']['pin']
            or f['pair_sha256'] != refs['freeze']['pair_sha256'] or r['labels_mounted'] or f['labels_exported']
            or f['competition_test_read'] or f['competition_submission'] or r['competition_submission']):
        raise ValueError('Detached author, cohort and frozen blind rank seals do not reconcile')
    if late_fusion and (r['late_fusion'] != refs['late_fusion'] or r['counts']['h_only_reproduced'] != f['paired_groups']):
        raise ValueError('The exact H-only replay or registered reciprocal rule changed')
    roster = json.loads(checked(paths['freeze'].with_name(refs['freeze']['roster']), f['pair_sha256']).read_bytes())
    pairs = {row['alias']: row for row in roster['pairs']}
    orders = json.loads(checked(paths['rank'].with_name(ORDERS), r['order_sha256']).read_bytes())
    if (roster['scope'] != SCOPE or len(pairs) != len(roster['pairs']) or len(pairs) != f['paired_groups']
            or orders.keys() != pairs.keys() or sum(pair['wrong_sodium'] is not None for pair in pairs.values()) != f['wrong_sodium_pairs']):
        raise ValueError('The anonymous roster and scoring scope changed')
    source = checked(paths['asset'].with_name(SOURCE_ROWS), a['cid_sha256'])
    labels, verified_wrong, donor_counts = bind_truth(source, pairs.values())
    core_arms, wrong_arms = (LATE_FUSION_ARMS, LATE_FUSION_WRONG_ARMS) if late_fusion else (CORE_ARMS, WRONG_ARMS)
    summarize_scores = late_fusion_summary if late_fusion else summarize
    by_identity = defaultdict(list)
    for alias, row in orders.items():
        wrong = pairs[alias]['wrong_sodium'] is not None
        if row['scope'] != SCOPE or row['pool_tolerance_ppm'] not in (10, 30) or row['wrong_sodium_pair'] != wrong:
            raise ValueError('The ranking arm metadata differs from the frozen acquisitions')
        pool = set(row['pool'])
        if len(pool) != len(row['pool']):
            raise ValueError('Frozen pool contains repeated candidate identities')
        arms = (*core_arms, *wrong_arms) if wrong else core_arms
        identity = labels[alias]
        target = sha256(repr(identity).encode()).hexdigest()
        scored = dict(in_pool=target in pool, wrong=alias in verified_wrong)
        for arm in arms:
            candidates = row[arm]
            if len(candidates) != min(25, len(pool)) or len(set(candidates)) != len(candidates) or not set(candidates) <= pool:
                raise ValueError('A blind arm left the fixed Main candidate pool')
            scored[arm] = candidates.index(target) + 1 if target in candidates else 0
        if late_fusion and (row['late_fusion'][0] not in row['h_only'][:2]
                or (wrong and row['late_fusion_wrong'][0] not in row['h_only'][:2])):
            raise ValueError('A blinded late-fusion head escaped the original proton top two')
        by_identity[identity].append((alias, scored))
    if len(by_identity) != f['paired_identities']:
        raise ValueError('Recovered identity count differs from the anonymous census')
    rows = [min(group)[1] for group in by_identity.values()]
    paired_groups = [[(alias, row) for alias, row in group if row['wrong']] for group in by_identity.values()]
    paired = [min(group)[1] for group in paired_groups if group]
    result = dict(status='scored', refs=refs, measured={SCOPE: summarize_scores(rows, core_arms),
                  SCOPE + '_wrong_paired': summarize_scores(paired, (*core_arms, *wrong_arms))},
                  acquisition_stability=acquisition_stability(by_identity, late_fusion), paired_acquisition_groups=len(pairs),
                  wrong_sodium_acquisition_groups=f['wrong_sodium_pairs'],
                  verified_wrong_sodium_acquisition_groups=len(verified_wrong),
                  wrong_sodium_binding_counts=donor_counts, per_query_labels_exported=False,
                  competition_submission=False, competition_test_read=False,
                  estimand='Pick the lexicographically first sealed alias per identity. The paired analysis requires exactly one distinct author donor identity with the same peak signature, native energy, dataset and recorded precursor gap. The sensitivity analysis averages acquisitions within identity and bootstraps identities.',
                  scope_note='Same-cohort follow-up on training-seen structures with exact acquisition binding. Both authentic arms were screened against training and APEX peak copies.' if late_fusion else
                             'Scan-level mechanism diagnostic on training-seen structures. Both authentic arms were screened against measured training and APEX peak copies.')
    write_json(out / OUTPUT, result)
    print(json.dumps(result), flush=True)


def package(out, version=1, late_fusion=False):
    directory = ROOT / 'data/references'
    asset = json.loads((directory / SOURCE_RECEIPT).read_bytes())
    rank = json.loads((directory / (prediction.LATE_FUSION_RANK_RECEIPT if late_fusion else RANK_RECEIPT)).read_bytes())
    if (asset['status'], asset['kaggle_status'], rank['status'], rank['kaggle_status']) != (
            'VERIFIED_SOURCE', 'COMPLETE', 'VERIFIED_SEAL', 'COMPLETE'):
        raise ValueError('Require verified detached author and blind rank receipts')
    frozen = rank['freeze']
    rank_slug = prediction.LATE_FUSION_RANK_SLUG if late_fusion else prediction.MULTIMS2_RANK_SLUG
    if (rank['ref'] != f'{census.common.OWNER}/{rank_slug}/1'
            or frozen['source'] != 'multims2' or rank['result']['freeze'] != frozen):
        raise ValueError('Expected the verified MultiMS2 C34 rank seal')
    census_receipt = json.loads((directory / prediction.MULTIMS2_RECEIPT).read_bytes())
    corrected = census_receipt['audit_count_correction']
    if ((census_receipt['ref'], census_receipt['aggregate_sha256']) != (frozen['ref'], frozen['pin'])
            or (corrected['status'], corrected['kaggle_status'], corrected['identical_anonymous_roster'])
            != ('VERIFIED_SEAL', 'COMPLETE', True)
            or corrected['result']['pair_sha256'] != frozen['pair_sha256']):
        raise ValueError('Expected the original blind census and its byte-identical corrected roster')
    refs = dict(asset=dict(ref=asset['ref'], pin=asset['aggregate_sha256']),
                freeze=frozen, freeze_mount=dict(ref=corrected['ref'], pin=corrected['aggregate_sha256']),
                rank=dict(ref=rank['ref'], pin=rank['aggregate_sha256']))
    if late_fusion:
        expected = dict(damping=prediction.LATE_FUSION_DAMPING, sodium_weight=prediction.LATE_FUSION_NA_WEIGHT,
                        ties='ascending proton rank', original=prediction.late_reference_pins(directory, frozen)['baseline'])
        if rank['result']['late_fusion'] != expected or rank['result']['counts']['h_only_reproduced'] != 50:
            raise ValueError('Require the verified 50-case H-only replay and its registered rule')
        refs['late_fusion'] = expected
    common = run_path(str(ROOT / 'rounds/075-frontier/virtual_np/build.py'))
    identity = run_path(str(ROOT / 'rounds/075-frontier/virtual_np/c39_request_cache.py'))['identity_function']
    fusion = HERE.parent / 'source_rank_fusion'
    helpers = run_path(str(fusion / 'real_trace_build.py'))['functions']
    values = dict(SOURCE_SEAL=census.SOURCE_SEAL, SOURCE_ROWS=census.SOURCE_ROWS,
                  RANK_SEAL=prediction.OUTPUT, ORDERS=prediction.ORDERS, OUTPUT=OUTPUT,
                  SCOPE=prediction.MULTIMS2_SCOPE, CORE_ARMS=CORE_ARMS, WRONG_ARMS=WRONG_ARMS,
                  LATE_FUSION_ARMS=LATE_FUSION_ARMS, LATE_FUSION_WRONG_ARMS=LATE_FUSION_WRONG_ARMS)
    code = '\n\n'.join((
        'from collections import Counter, defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'import json,subprocess,sys\nfrom pathlib import Path\nimport numpy as np\ninputs=Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k, v in values.items()),
        helpers(HERE.parent / 'e180_holdout/curate.py', ('normalize',)),
        *(getsource(f) for f in (stock.digest, stock.checked, stock.mounted, stock.write_json, identity,
                                 shared_grade.summarize, measured_energy, peak_key, bind_truth,
                                 late_fusion_summary, acquisition_stability, grade)),
        f'grade(Path("/kaggle/working"), {refs!r}, {late_fusion!r})', '',
    )).encode()
    compile(code, 'run.py', 'exec')
    slug = LATE_FUSION_GRADE_SLUG if late_fusion else SLUG
    meta = dict(id=f'{census.common.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'],
                kernel_sources=[refs[key]['ref'] for key in ('asset', 'freeze_mount', 'rank')])
    out.mkdir(parents=True, exist_ok=False)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(status='PACKAGED', ref=f'{meta["id"]}/{version}', refs=refs, runtime_sha256=sha256(code).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), device='CPU', private=True, internet=False,
                competition_submission=False, observer_output=OUTPUT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--version', type=int, default=1)
    cli.add_argument('--late-fusion', action='store_true')
    print(json.dumps(package(**vars(cli.parse_args())), allow_nan=False))
