"""Independently recover measured pair identities and score frozen cross-ion ranks."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import msg_dual_adduct_freeze as freeze
import msg_dual_adduct_rank as prediction
import riken_fp_uniq as stock


SLUG = 'enveda-075-msg-dual-adduct-grade'
REACQUISITION_GRADE_SLUG = 'enveda-075-msg-dual-adduct-reacquisition-grade'
OUTPUT = 'msg_dual_adduct_grade.json'
INPUTS = (freeze.OUTPUT, freeze.SPECTRA, freeze.ASSET, freeze.SEAL, prediction.OUTPUT, prediction.ORDERS)
FREEZE_SEAL, SPECTRA, ASSET, ASSET_SEAL, RANK_SEAL, ORDERS = INPUTS


def match_key(ion, precursor, device, mz, intensity):
    encoded = json.dumps([mz, intensity], separators=(',', ':'), allow_nan=False).encode()
    return ion, float(precursor), device, sha256(encoded).hexdigest()


def summarize(rows, arms):
    from random import Random

    def reciprocal(rank):
        return 1.0 / rank if rank else 0.0

    def interval(changes):
        random = Random(113001)
        bootstrap = sorted(sum(random.choices(changes, k=len(rows))) / len(rows) for _ in range(2000))
        return dict(delta_mrr25=sum(changes)/len(rows), ci95=[bootstrap[49], bootstrap[1949]])

    def compare(left, right):
        changes = [reciprocal(row[left]) - reciprocal(row[right]) for row in rows]
        return dict(**interval(changes),
                    top1_gained=sum(row[left] == 1 and row[right] != 1 for row in rows),
                    top1_lost=sum(row[right] == 1 and row[left] != 1 for row in rows),
                    top5_gained=sum(1 <= row[left] <= 5 and not 1 <= row[right] <= 5 for row in rows),
                    top5_lost=sum(1 <= row[right] <= 5 and not 1 <= row[left] <= 5 for row in rows),
                    top25_gained=sum(bool(row[left]) and not row[right] for row in rows),
                    top25_lost=sum(bool(row[right]) and not row[left] for row in rows))

    common = dict(identities=len(rows), truth_in_fixed_pool=sum(row['in_pool'] for row in rows), metrics={})
    if not rows:
        return common
    for arm in arms:
        ranks = [row[arm] for row in rows]
        common['metrics'][arm] = dict(mrr25=sum(map(reciprocal, ranks))/len(rows), top1=ranks.count(1),
                                      top5=sum(1 <= value <= 5 for value in ranks), top25=sum(map(bool, ranks)))
    common['separated_vs_stock'] = compare('separated', 'stock')
    if 'na_only' in arms:
        common['h_only_vs_stock'] = compare('h_only', 'stock')
    common['separated_vs_reversed_stock'] = compare('separated', 'stock_rev')
    common['reversed_stock_vs_stock'] = compare('stock_rev', 'stock')
    common['separated_vs_h_only'] = compare('separated', 'h_only')
    if 'separated_wrong' in arms:
        common['separated_real_vs_wrong'] = compare('separated', 'separated_wrong')
        common['stock_real_vs_wrong'] = compare('stock', 'stock_wrong')
        common['separated_vs_stock_wrong_views'] = compare('separated_wrong', 'stock_wrong')
        common['real_vs_wrong_change_from_separation'] = interval([
            reciprocal(row['separated']) - reciprocal(row['stock'])
            - reciprocal(row['separated_wrong']) + reciprocal(row['stock_wrong']) for row in rows
        ])
    return common


def grade(out, refs, reacquisition=False):
    from collections import defaultdict

    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    paths = {kind: checked(mounted(name, refs[kind]['ref'].split('/')[1]), refs[kind]['pin'])
             for kind, name in (('freeze', FREEZE_SEAL), ('rank', RANK_SEAL), ('asset', ASSET_SEAL))}
    seals = {kind: json.loads(path.read_bytes()) for kind, path in paths.items()}
    f, r, a = (seals[kind] for kind in ('freeze', 'rank', 'asset'))
    if (f['source_seal_sha256'] != refs['asset']['pin'] or r['freeze'] != refs['freeze']
            or r['labels_mounted'] or f['labels_exported'] or f['competition_test_read']
            or any(s['status'] != 'sealed' for s in (f, r, a))):
        raise ValueError('Frozen model outputs and measured label supply do not reconcile')
    anonymous = pq.read_table(checked(paths['freeze'].with_name(SPECTRA), f['anonymous_spectra_sha256'])).to_pylist()
    orders = json.loads(checked(paths['rank'].with_name(ORDERS), r['order_sha256']).read_bytes())
    wanted = {}
    for row in anonymous:
        if row['arm'] != 'wrong_sodium':
            key = match_key(row['adduct'], row['precursor_mz'], row['device'], row['ms2_mzs'], row['ms2_normalized_intensities'])
            wanted[row['molecule_id'], row['arm']] = key
    identified = defaultdict(set)
    slots = set(wanted.values())
    official = identity_function()
    table = pq.ParquetFile(checked(paths['asset'].with_name(ASSET), a['peaks_sha256']))
    for batch in table.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            key = match_key(row['adduct'], row['precursor_mz'], (row['source_instrument'] or '').lower().strip(),
                            row['ms2_mzs'], row['ms2_normalized_intensities'])
            if key in slots:
                target = official(row['smiles'])
                if target is not None:
                    identified[key].add(target)

    by_identity = defaultdict(list)
    for mid, row in orders.items():
        if reacquisition and (row['scope'] != REACQUISITION_SCOPE or row['pool_tolerance_ppm'] not in (10, 30)):
            raise ValueError('Unexpected frozen acquisition scope or mass window')
        candidates = identified[wanted[mid, 'proton']] & identified[wanted[mid, 'sodium']]
        if len(candidates) != 1:
            raise ValueError('The two frozen measured views did not recover an unambiguous common identity')
        key, = candidates
        target = sha256(repr(key).encode()).hexdigest()
        true_ranks = dict(scope=row['scope'], wrong=row['wrong_sodium_pair'], in_pool=target in row['pool'])
        for name in ('h_only', 'stock', 'stock_rev', 'separated', 'stock_wrong', 'separated_wrong'):
            if name in row:
                true_ranks[name] = next((i for i, candidate in enumerate(row[name], 1) if candidate == target), 0)
        by_identity[key].append((mid, true_ranks))

    assert len(orders) == len(wanted)//2
    output = {}
    core = ('h_only', 'stock', 'stock_rev', 'separated')
    paired_arms = (*core, 'stock_wrong', 'separated_wrong')

    # Pick one device per identity using only the sealed alias, never the ranks.
    rows = [min(choices, key=lambda pair: pair[0])[1] for choices in by_identity.values()]
    if reacquisition:
        # Restrict to matched donors before selecting a device for the paired estimand.
        paired = [[pair for pair in choices if pair[1]['wrong']] for choices in by_identity.values()]
        paired = [min(choices, key=lambda pair: pair[0])[1] for choices in paired if choices]
        output[REACQUISITION_SCOPE] = summarize(rows, core)
        output[REACQUISITION_SCOPE + '_wrong_paired'] = summarize(paired, paired_arms)
    else:
        for scope in ('all_official_identity_disjoint', 'strict'):
            selected = [row for row in rows if scope != 'strict' or row['scope'] == 'strict']
            output[scope] = summarize(selected, core)
            output[scope + '_wrong_paired'] = summarize([row for row in selected if row['wrong']], paired_arms)
    result = dict(status='scored', refs=refs, measured=output, paired_source_instrument_groups=len(orders),
                  per_query_labels_exported=False, competition_submission=False, competition_test_read=False,
                  strict_scaffold_policy=f['train_scaffold'], instrument_matching='Identical normalized reported source_instrument; actual physical instrument serial unavailable.',
                  model_exposure=('All query identities are seen in official training. Known same-source/instrument '
                                  'and near-copy acquisitions were excluded by the sealed census; FPNet checkpoint '
                                  'training exposure and exact public lab are unknown.' if reacquisition else
                                  'Official training identity is excluded. Complete third-party FPNet training roster unavailable.'))
    write_json(out / OUTPUT, result)
    print(json.dumps(result), flush=True)


def package(out, reacquisition=False):
    directory = freeze.ROOT / 'data/references'
    asset = json.loads((directory / '075-qingyu-harmonized-msg-public-rebuild-2026-11-30.json').read_bytes())
    frozen = prediction.acquisition_receipt(directory, reacquisition)
    name = prediction.REACQUISITION_RANK_RECEIPT if reacquisition else '075-msg-dual-adduct-rank-2026-12-01.json'
    rank = json.loads((directory / name).read_bytes())
    if (asset['status'], rank['status'], rank.get('kaggle_status')) != ('VERIFIED', 'VERIFIED_SEAL', 'COMPLETE'):
        raise ValueError('Require verified frozen and blind rank artifacts')
    if reacquisition and rank['ref'] != f'{freeze.OWNER}/{prediction.REACQUISITION_RANK_SLUG}/1':
        raise ValueError('Expected the exact matched seen-identity ranking stage')
    refs = dict(asset=dict(ref=asset['ref'], pin=asset['verified_seal_sha256']),
                freeze=frozen,
                rank=dict(ref=rank['ref'], pin=rank['aggregate_sha256']))
    common = run_path(str(freeze.ROOT / 'rounds/075-frontier/virtual_np/build.py'))
    identity = run_path(str(freeze.ROOT / 'rounds/075-frontier/virtual_np/c39_request_cache.py'))['identity_function']
    code = '\n\n'.join([
        "from collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\nimport json,subprocess,sys\nfrom pathlib import Path\ninputs=Path('/kaggle/input')",
        common['METRIC_BOOTSTRAP'],
        f'FREEZE_SEAL, SPECTRA, ASSET, ASSET_SEAL, RANK_SEAL, ORDERS = {INPUTS!r}\n'
        f'OUTPUT={OUTPUT!r}\nREACQUISITION_SCOPE={prediction.REACQUISITION_SCOPE!r}',
        *(getsource(f) for f in (stock.digest, stock.checked, stock.mounted, stock.write_json,
                                 identity, match_key, summarize, grade)),
        f"grade(Path('/kaggle/working'), {refs!r}, {reacquisition!r})",
    ]).encode()
    compile(code, 'run.py', 'exec')
    slug = REACQUISITION_GRADE_SLUG if reacquisition else SLUG
    meta = dict(id=f'{freeze.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[], dataset_sources=[common['WHEEL'] + '/1'],
                kernel_sources=[value['ref'] for value in refs.values()])
    out.mkdir(parents=True, exist_ok=False)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(status='PACKAGED', ref=f'{meta["id"]}/1', refs=refs, runtime_sha256=sha256(code).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), device='CPU', private=True, internet=False,
                competition_submission=False, observer_output=OUTPUT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--reacquisition', action='store_true')
    print(json.dumps(package(**vars(cli.parse_args())), allow_nan=False))
