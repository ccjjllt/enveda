"""Compare released mixed-mode C34 logits with adduct-separated logits on fixed candidate pools."""

import argparse
import ast
import base64
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
import sys

import msg_dual_adduct_freeze as freeze
import riken_fp_uniq as stock


ROOT = freeze.ROOT
SLUG = 'enveda-075-msg-dual-adduct-rank'
OUTPUT = 'msg_dual_adduct_rank.json'
ORDERS = 'msg_dual_adduct_orders.json'
FREEZE_SEAL, SPECTRA = freeze.OUTPUT, freeze.SPECTRA
PROTON, SODIUM, SHIFTS = freeze.PROTON, freeze.SODIUM, freeze.SHIFTS
REACQUISITION_REF = f'{freeze.OWNER}/enveda-075-msg-dual-adduct-reacquisition/2'
REACQUISITION_SCOPE = 'seen_identity_new_scan'
REACQUISITION_RECEIPT = '075-msg-dual-adduct-reacquisition-2026-12-01.json'
REACQUISITION_RANK_SLUG = 'enveda-075-msg-dual-adduct-reacquisition-rank'
REACQUISITION_RANK_RECEIPT = '075-msg-dual-adduct-reacquisition-rank-2026-12-01.json'
MULTIMS2_SCOPE = 'seen_identity_no_peak_copy_detected'
MULTIMS2_RANK_SLUG = 'enveda-075-multims2-adduct-c34-rank'
MULTIMS2_RECEIPT = '075-multims2-adduct-copy-holdout-2026-12-01.json'
LATE_FUSION_RANK_SLUG = 'enveda-075-multims2-c34-late-fusion-blind'
LATE_FUSION_RANK_RECEIPT = '075-multims2-c34-late-fusion-blind-2026-12-01.json'
LATE_FUSION_DAMPING = 3
LATE_FUSION_NA_WEIGHT = .25
TRAIN_HNA_RANK = 'enveda-075-train-hna-c34-rank'
TRAIN_HNA_FREEZE = '075-train-hna-c34-freeze-2026-12-01.json'
TRAIN_HNA_SCOPES = ('riken_qtof', 'enveda180_timstof')


def adduct_separated_source(source):
    """Return the exact native predictor with only merged-view grouping changed."""
    module = ast.parse(source)
    original, = (node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == 'molecule_logits')
    function = ast.get_source_segment(source, original)
    start = "    for md in (1, -1):\n        grp = [s for s in spectra if s['mode'] == md]\n        if not grp:\n            continue\n"
    grouped = "    groups = {(s['mode'], s['adduct']) for s in spectra}\n"
    grouped += "    for md, ion in sorted(groups, key=lambda item: (-item[0], item[1])):\n"
    grouped += "        grp = [s for s in spectra if s['mode'] == md and s['adduct'] == ion]\n"
    if function.count(start) != 1:
        raise ValueError('The audited native merged-view block changed')
    updated = function.replace(start, grouped).replace('def molecule_logits(', 'def separated_logits(', 1)
    compile(updated, 'molecule_logits_adduct_separation.py', 'exec')
    return updated


def production_c34_source(author, refs):
    """Extract the released C34 predictor and the same merge patch as production."""
    sys.path.insert(0, str(ROOT / 'rounds/075-frontier/source_rank_fusion'))
    from production_v80_c34_adduct_split import patch_core
    from production_v80_c34_depth import archived_literal

    evidence = json.loads((refs / '075-v80-fpnet-adduct-merge-source-2026-12-01.json').read_bytes())
    book = json.loads(freeze.checked(author, evidence['author_source_sha256']).read_bytes())
    _, encoded = archived_literal(''.join(book['cells'][5]['source']), 'FROZEN_B64')
    frozen_bytes = base64.b64decode(encoded, validate=True)
    if sha256(frozen_bytes).hexdigest() != evidence['frozen_inner_notebook_sha256']:
        raise ValueError('The released C34 inner notebook changed')
    inner = json.loads(frozen_bytes)
    cell = ''.join(inner['cells'][34]['source'])
    _, core = archived_literal(cell, 'CORE')
    _, runner = archived_literal(cell, 'RUNNER')
    if (sha256(core.encode()).hexdigest(), sha256(runner.encode()).hexdigest()) != (
            evidence['sites']['c34']['module_sha256'], evidence['sites']['c34']['runner_sha256']):
        raise ValueError('Expected the exact audited production C34 core and runner')
    separated = patch_core(core)
    function, = (node for node in ast.parse(separated).body
                 if isinstance(node, ast.FunctionDef) and node.name == 'molecule_logits')
    split_function = ast.get_source_segment(separated, function).replace('def molecule_logits(', 'def separated_logits(', 1)
    return core + '\n\n' + split_function + '\n'


def acquisition_receipt(refs, reacquisition):
    name = REACQUISITION_RECEIPT if reacquisition else '075-msg-dual-adduct-freeze-2026-12-01.json'
    upstream = json.loads((refs / name).read_bytes())
    result = upstream.get('result', {})
    if (upstream['status'] != 'VERIFIED_SEAL' or upstream.get('kaggle_status') != 'COMPLETE'
            or not result.get('anonymous_scan_rows') or not result.get('anonymous_spectra_sha256')):
        raise ValueError('Require a terminal verified, nonempty acquisition cohort')
    if reacquisition and (upstream['ref'] != REACQUISITION_REF or not result['counts']['copy_and_metadata_separated_groups']):
        raise ValueError('Expected the exact verified MSG seen-identity acquisition cohort')
    return dict(ref=upstream['ref'], pin=upstream['aggregate_sha256'])


def multims2_receipt(refs):
    upstream = json.loads((refs / MULTIMS2_RECEIPT).read_bytes())
    result = upstream.get('result', {})
    if (upstream['status'], upstream['kaggle_status']) != ('VERIFIED_SEAL', 'COMPLETE') or not result.get('paired_groups'):
        raise ValueError('Require a verified nonempty MultiMS2 pair roster')
    return dict(ref=upstream['ref'], pin=upstream['aggregate_sha256'], source='multims2',
                seal='multims2_adduct_copy_holdout.json', roster='multims2_adduct_blind_pairs.json',
                pair_sha256=result['pair_sha256'])


def multims2_table(path, frozen, seal):
    import pandas as pd

    if seal['pair_sha256'] != frozen['pair_sha256']:
        raise ValueError('MultiMS2 anonymous roster pin changed')
    original = json.loads(checked(path.with_name(frozen['roster']), seal['pair_sha256']).read_bytes())
    pairs = original['pairs']
    if (original['scope'] != MULTIMS2_SCOPE or len(pairs) != seal['paired_groups']
            or len({pair['alias'] for pair in pairs}) != len(pairs)
            or sum(pair['wrong_sodium'] is not None for pair in pairs) != seal['wrong_sodium_pairs']):
        raise ValueError('The frozen MultiMS2 cohort changed')
    records = []
    for pair in pairs:
        energy = pair['proton']['ce']
        if energy not in (20., 40., 60.):
            raise ValueError('Expected the measured singleton MultiMS2 energy')
        for arm in ('proton', 'sodium', 'wrong_sodium'):
            if (row := pair[arm]) is None:
                continue
            if row['ce'] != energy:
                raise ValueError('A matched arm changed measured collision energy')
            records.append(dict(molecule_id=pair['alias'], scope=MULTIMS2_SCOPE, arm=arm,
                                adduct=row['adduct'], precursor_mz=row['prec'], device='MultiMS2',
                                ms2_mzs=row['mz'], ms2_normalized_intensities=row['it'], ce_ev=energy))
    return pd.DataFrame(records)


def late_fusion_order(proton, sodium):
    from fractions import Fraction

    if len(proton) != len(sodium) or set(proton) != set(sodium):
        raise ValueError('Late fusion requires identical full candidate pools')
    na_rank = {key: position for position, key in enumerate(sodium, 1)}
    na_weight = Fraction(str(LATE_FUSION_NA_WEIGHT))
    scores = ((Fraction(1, position + LATE_FUSION_DAMPING)
               + na_weight / (na_rank[key] + LATE_FUSION_DAMPING), position, key)
              for position, key in enumerate(proton, 1))
    order = [key for _, _, key in sorted(scores, key=lambda row: (-row[0], row[1]))]
    if order and order[0] not in proton[:2]:
        raise ValueError('The registered late-fusion rule escaped the first two proton ranks')
    return order


def rank(out, frozen, provenance, reacquisition=False, late_reference=None):
    from collections import Counter
    from time import monotonic

    import numpy as np
    import pandas as pd
    from rdkit import RDLogger, rdBase
    import uniq_native

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the exact metric toolkit')
    multi = frozen.get('source') == 'multims2'
    train_hna = frozen.get('source') == 'official_train_hna'
    known_energy = multi or train_hna
    freeze_mount = late_reference['freeze_mount'] if late_reference else frozen
    seal_path = checked(mounted(frozen.get('seal', FREEZE_SEAL), freeze_mount['ref'].split('/')[1]), freeze_mount['pin'])
    seal = json.loads(seal_path.read_bytes())
    if seal['status'] != 'sealed' or seal['labels_exported'] or seal['competition_test_read']:
        raise ValueError('Expected anonymous source only')
    if multi:
        table = multims2_table(seal_path, frozen, seal)
    else:
        table = pd.read_parquet(checked(seal_path.with_name(SPECTRA), seal['anonymous_spectra_sha256']))
        columns = ['molecule_id', 'scope', 'arm', 'adduct', 'precursor_mz', 'device', 'ms2_mzs', 'ms2_normalized_intensities']
        if train_hna:
            columns.append('ce_ev')
        if len(table) != seal['anonymous_scan_rows'] or list(table.columns) != columns:
            raise ValueError('Unexpected paired spectra schema or coverage')
    chem, model, pool, masses, features, width, _, asset_pin = model_inputs(provenance)
    identify = identity_function()
    counter, orders = Counter(), {}
    original_orders = None
    if late_reference:
        path = checked(mounted(OUTPUT, late_reference['baseline']['ref'].split('/')[1]), late_reference['baseline']['pin'])
        reference = json.loads(path.read_bytes())
        if (reference['status'] != 'sealed' or reference['freeze'] != frozen or reference['labels_mounted']
                or reference['competition_submission'] or reference['pool_fp_sha256'] != asset_pin):
            raise ValueError('The verified reference does not bind the same anonymous cohort and C34 pool')
        original_orders = json.loads(checked(path.with_name(ORDERS), reference['order_sha256']).read_bytes())
        if original_orders.keys() != set(table.molecule_id):
            raise ValueError('The original C34 rankings have a different case roster')

    def predict(views, separate=False):
        runner = uniq_native.separated_logits if separate else uniq_native.molecule_logits
        logits = runner(model, views)
        if logits.shape != (width,) or not np.isfinite(logits).all():
            raise ValueError('Malformed directional logits')
        return logits

    for mid, group in table.groupby('molecule_id', sort=True):
        if set(group.arm) not in ({'proton', 'sodium'}, {'proton', 'sodium', 'wrong_sodium'}) or len(set(group.arm)) != len(group):
            raise ValueError('Unexpected received arm set')
        source = {row.arm: row for row in group.itertuples(index=False)}
        proton, sodium = source['proton'], source['sodium']
        if proton.adduct != PROTON or sodium.adduct != SODIUM or group.device.nunique() != 1 or group.scope.nunique() != 1:
            raise ValueError('Unexpected observed ion pairing')
        if reacquisition:
            accepted_scopes = TRAIN_HNA_SCOPES if train_hna else (MULTIMS2_SCOPE if multi else REACQUISITION_SCOPE,)
            if proton.scope not in accepted_scopes:
                raise ValueError('Unexpected seen-identity acquisition scope')
            if known_energy and (group.ce_ev.nunique() != 1 or not np.isfinite(proton.ce_ev) or proton.ce_ev <= 0.):
                raise ValueError('Expected the same positive measured CE in each paired arm')
            neutral = chem.neutral_mass(np.array([proton.precursor_mz, sodium.precursor_mz], dtype=np.float64),
                                        np.array([PROTON, SODIUM]))
            if not np.all(np.isfinite(neutral)) or np.any(neutral <= 0):
                raise ValueError('The released C34 neutral mass could not be reconstructed')
            center = float(np.median(neutral))
        else:
            center = float(proton.precursor_mz) - SHIFTS[PROTON]
        ppm = 10
        low = int(np.searchsorted(masses, center - center * 10e-6, side='left'))
        high = int(np.searchsorted(masses, center + center * 10e-6, side='right'))
        if reacquisition and high <= low:
            ppm = 30
            low = int(np.searchsorted(masses, center - center * 30e-6, side='left'))
            high = int(np.searchsorted(masses, center + center * 30e-6, side='right'))
            counter['empty_10ppm_window'] += 1
        indices, keys = [], []
        for index in range(low, high):
            key = identify(pool.iloc[index]['smiles'])
            if key is not None:
                indices.append(index)
                keys.append(sha256(repr(key).encode()).hexdigest())
        counter['cases'] += 1
        counter['no_candidate_pool'] += not indices
        counter['candidate_positions'] += len(indices)
        counter['wrong_sodium_pairs'] += 'wrong_sodium' in source
        results = {'scope': proton.scope, 'wrong_sodium_pair': 'wrong_sodium' in source, 'pool': sorted(set(keys))}
        if reacquisition:
            results['pool_tolerance_ppm'] = ppm
        if not indices:
            if late_reference:
                raise ValueError('The frozen MultiMS2 reference had candidate pools for all cases')
            results.update(h_only=[], stock=[], stock_rev=[], separated=[])
            if train_hna:
                results['na_only'] = []
            if 'wrong_sodium' in source:
                results.update(stock_wrong=[], separated_wrong=[])
            orders[mid] = results
            continue

        def view(row):
            return dict(mz=np.asarray(row.ms2_mzs), it=np.asarray(row.ms2_normalized_intensities),
                        prec=float(row.precursor_mz), adduct=row.adduct, mode=1,
                        ce=row.ce_ev if known_energy else np.nan, ce_n=1)

        h_view, na_view = view(proton), view(sodium)
        h = predict([h_view])
        if late_reference:
            score_vectors = {'h_only': h, 'na_only': predict([na_view])}
        else:
            real = [h_view, na_view]
            score_vectors = {'h_only': h, 'stock': predict(real), 'stock_rev': predict(real[::-1]),
                             'separated': predict(real, separate=True)}
            if train_hna:
                score_vectors['na_only'] = predict([na_view])
        if 'wrong_sodium' in source:
            wrong_view = view(source['wrong_sodium'])
            if wrong_view['prec'] != na_view['prec'] or wrong_view['adduct'] != na_view['adduct']:
                raise ValueError('The wrong-ion control changed acquisition metadata')
            if late_reference:
                score_vectors['na_wrong_only'] = predict([wrong_view])
            else:
                wrong = [h_view, wrong_view]
                score_vectors.update(stock_wrong=predict(wrong), separated_wrong=predict(wrong, separate=True))
        dtype = np.float64 if reacquisition else np.float32
        score_vectors = {name: vector.astype(dtype, copy=False) for name, vector in score_vectors.items()}
        slabs = {name: [] for name in score_vectors}
        for start in range(0, len(indices), 4096):
            packed = features[np.asarray(indices[start:start + 4096])]
            fprints = np.unpackbits(packed, axis=1)[:, :width].astype(dtype)
            for name, vector in score_vectors.items():
                slabs[name].append(fprints @ vector)
        all_orders = {}
        for name, blocks in slabs.items():
            scores = np.concatenate(blocks)
            if not np.isfinite(scores).all():
                raise ValueError('Malformed fixed-pool fingerprint scores')
            order = np.lexsort((indices, -scores))
            all_orders[name] = list(dict.fromkeys(keys[i] for i in order))
        if late_reference:
            proton_order = all_orders['h_only']
            earlier = original_orders[mid]
            if (earlier['pool'] != results['pool'] or earlier['pool_tolerance_ppm'] != ppm
                    or earlier['h_only'] != proton_order[:25]
                    or earlier['wrong_sodium_pair'] != results['wrong_sodium_pair']):
                raise ValueError('The measured H/Na window or original proton order changed')
            all_orders['late_fusion'] = late_fusion_order(proton_order, all_orders['na_only'])
            if 'na_wrong_only' in all_orders:
                all_orders['late_fusion_wrong'] = late_fusion_order(proton_order, all_orders['na_wrong_only'])
            counter['h_only_reproduced'] += 1
            counter['late_rank_changes'] += all_orders['late_fusion'][:25] != proton_order[:25]
            counter['late_head_changes'] += all_orders['late_fusion'][0] != proton_order[0]
            results.update(stock=earlier['stock'], separated=earlier['separated'])
        else:
            counter['separated_rank_changes'] += all_orders['separated'][:25] != all_orders['stock'][:25]
            counter['stock_order_sensitive'] += all_orders['stock_rev'][:25] != all_orders['stock'][:25]
        results.update({name: order[:25] for name, order in all_orders.items()})
        orders[mid] = results

    order_pin = write_json(out / ORDERS, orders)
    report = dict(status='sealed', freeze=frozen, order_sha256=order_pin, counts=dict(counter),
                  pool_fp_sha256=asset_pin, labels_mounted=False, competition_submission=False,
                  notes=('The production median of real H/Na neutral masses sets one common 10 ppm main pool window, '
                         'with 30 ppm only when 10 ppm is empty. All arms use float64 pool scores and the audited '
                         'C34 merger or its production adduct patch. Acquisitions are of seen identities. '
                         + ('All arms keep the exact measured energy.' if known_energy else 'Measured CE unavailable.') if reacquisition else
                         'H-only sets neutral mass. Same main pool, official identity deduplication, three frozen '
                         'model weights. Mixed-vs-separated changes only the merged-view term. Measured CE unavailable.'),
                  seconds=monotonic()-started)
    if late_reference:
        report.update(late_fusion=dict(damping=LATE_FUSION_DAMPING, sodium_weight=LATE_FUSION_NA_WEIGHT,
                                       ties='ascending proton rank', original=late_reference['baseline']),
                      notes='Immutable measured H/Na Main windows and exact H-only order reproduced. Apply one '
                            'damped reciprocal rank rule over structure-unique full lists; the wrong-Na arm '
                            'uses exactly the same proton order and recipient acquisition metadata.')
    write_json(out / OUTPUT, report)
    print(json.dumps(report), flush=True)


def late_reference_pins(refs, frozen):
    earlier = json.loads((refs / '075-multims2-adduct-c34-rank-2026-12-01.json').read_bytes())
    correction = json.loads((refs / MULTIMS2_RECEIPT).read_bytes())['audit_count_correction']
    if ((earlier['status'], earlier['kaggle_status'], earlier['result']['freeze']) != ('VERIFIED_SEAL', 'COMPLETE', frozen)
            or earlier['ref'] != f'{freeze.OWNER}/{MULTIMS2_RANK_SLUG}/1'
            or (correction['status'], correction['kaggle_status'], correction['identical_anonymous_roster'])
            != ('VERIFIED_SEAL', 'COMPLETE', True) or correction['result']['pair_sha256'] != frozen['pair_sha256']):
        raise ValueError('Require the exact anonymous rank reference and byte-identical corrected roster')
    return dict(baseline=dict(ref=earlier['ref'], pin=earlier['aggregate_sha256']),
                freeze_mount=dict(ref=correction['ref'], pin=correction['aggregate_sha256']))


def package(out, author, reacquisition=False, multims2=False, late_fusion=False, train_hna=False):
    refs = ROOT / 'data/references'
    multims2 = multims2 or late_fusion
    if train_hna:
        earlier = json.loads((refs / TRAIN_HNA_FREEZE).read_bytes())
        result = earlier['result']
        if ((earlier['status'], earlier['kaggle_status']) != ('VERIFIED_SEAL', 'COMPLETE')
                or result['labels_exported'] or set(result['source_counts']) != set(TRAIN_HNA_SCOPES)
                or not result['anonymous_scan_rows']):
            raise ValueError('Require verified anonymous training-acquisition panels')
        frozen = dict(ref=earlier['ref'], pin=earlier['aggregate_sha256'], source='official_train_hna',
                      seal=earlier['observer_output'])
    else:
        frozen = multims2_receipt(refs) if multims2 else acquisition_receipt(refs, reacquisition)
    late_reference = late_reference_pins(refs, frozen) if late_fusion else None
    reacquisition = reacquisition or multims2 or train_hna
    common = run_path(str(ROOT / 'rounds/075-frontier/virtual_np/build.py'))
    identity = run_path(str(ROOT / 'rounds/075-frontier/virtual_np/c39_request_cache.py'))['identity_function']
    cache = json.loads((refs / '075-e18057-c34-query-cache-2026-11-28.json').read_bytes())
    provenance = {name: cache['seal']['source'][name] for name in ('checkpoints', 'ordered_bits_sha256', 'fold_ordered_bits_sha256', 'runtime_source_sha256')}
    provenance.update(assets=common['ASSETS'] + '/9', fold='dmitriigluzdov/casmi26-fold-safe-fpnet' + ('/5' if reacquisition else ''),
                      pool_meta_sha256=common['ASSET_HASHES']['pool_meta.parquet'])
    if reacquisition:
        slug = MULTIMS2_RANK_SLUG if multims2 else REACQUISITION_RANK_SLUG
        if late_fusion:
            slug = LATE_FUSION_RANK_SLUG
        if train_hna:
            slug = TRAIN_HNA_RANK
        runner = production_c34_source(author, refs)
    else:
        slug = SLUG
        book = json.loads(freeze.checked(author, stock.AUTHOR_PIN).read_bytes())
        tree = ast.parse(''.join(book['cells'][20]['source']))
        runner, = (ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == '_UNIQ_FP_RUNNER' for target in node.targets))
        runner += '\n\n' + adduct_separated_source(runner) + '\n'
    compile(runner, 'uniq_native.py', 'exec')
    payload = common['pack'](runner.encode())
    constants = ('OUTPUT', 'ORDERS', 'FREEZE_SEAL', 'SPECTRA', 'PROTON', 'SODIUM', 'SHIFTS',
                 'REACQUISITION_SCOPE', 'MULTIMS2_SCOPE', 'LATE_FUSION_DAMPING', 'LATE_FUSION_NA_WEIGHT',
                 'TRAIN_HNA_SCOPES')
    entry = '\n\n'.join([
        "import base64,json,os,subprocess,sys,tempfile,zlib\nfrom collections import Counter\nfrom functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\nos.environ['OPENBLAS_NUM_THREADS']='4'\nos.environ['OMP_NUM_THREADS']='4'",
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
        *(getsource(function) for function in (stock.digest, stock.checked, stock.mounted, stock.write_json,
                                               stock.model_inputs, identity, multims2_table, late_fusion_order, rank)),
        f"""with tempfile.TemporaryDirectory(prefix='msg-adduct-logits-') as scratch:
    payload, pin = {payload!r}
    original = zlib.decompress(base64.b64decode(payload))
    if sha256(original).hexdigest() != pin: raise ValueError('Wrong released model runner')
    Path(scratch,'uniq_native.py').write_bytes(original)
    sys.path.insert(0,scratch)
    rank(Path('/kaggle/working'), {frozen!r}, {provenance!r}, {reacquisition!r}, {late_reference!r})""",
    ]).encode()
    compile(entry, 'run.py', 'exec')
    meta = dict(id=f'{freeze.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=[], dataset_sources=[common['WHEEL'] + '/1', provenance['assets'], provenance['fold']],
                kernel_sources=([late_reference['freeze_mount']['ref'], late_reference['baseline']['ref']]
                                if late_reference else [frozen['ref']]))
    out.mkdir(parents=True, exist_ok=False)
    metadata = (json.dumps(meta, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(entry)
    (out / 'kernel-metadata.json').write_bytes(metadata)
    return dict(status='PACKAGED', ref=f'{meta["id"]}/1', freeze=frozen, runtime_sha256=sha256(entry).hexdigest(),
                metadata_sha256=sha256(metadata).hexdigest(), device='CPU', private=True, internet=False,
                competition_submission=False, observer_output=OUTPUT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--author', type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--reacquisition', action='store_true')
    mode.add_argument('--multims2', action='store_true')
    mode.add_argument('--late-fusion', action='store_true')
    mode.add_argument('--train-hna', action='store_true')
    print(json.dumps(package(**vars(cli.parse_args())), allow_nan=False))
