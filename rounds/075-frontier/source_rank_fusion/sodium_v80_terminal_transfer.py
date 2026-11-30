"""Package a blind MassSpecGym sodium terminal supplement and detached scoring."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re

import pc_guard_blind_score as original
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions
from riken_v80_ft_terminal_transfer import frozen_stock
from riken_v80_msg_terminal import selected_references
import sodium_v80_acquisition_archive as acquisition


HERE = Path(__file__).resolve().parent
ANCHOR = Path(__file__)
REFS = acquisition.REFS
SUPPORT = acquisition.SUPPORT
OWNER = acquisition.OWNER
FINAL = 'rank25'
SECOND = 'rank2'
BLIND_SEAL = 'sodium_v80_terminal_blind_seal.json'
BLIND_PREDICTIONS = 'sodium_v80_terminal_blind_orders.json'
RESULT = 'sodium_v80_terminal_score.json'
MINIMUM, SECOND_SCORE, SECOND_MARGIN = .80, .90, .08
POLICY = (
    'Transfer licensed sodium-only MassSpecGym matches to the exact source-masked original v80 final rankings. '
    'Only finite original native-library confidence below .825 with observed no APEX promotion and fully '
    'verified original stage coverage is eligible. Candidate identity must be absent from stock and both APEX '
    'slates. Remove query and identity-near-duplicate reference spectra. Retain at most four references per '
    'candidate and at least four aligned peaks. Primary arm permits one rank-25 replacement at .80. '
    'Secondary arm permits only rank 2 at .90 with margin .08 over any other matched identity and two distinct '
    'independently supporting v80 query scans at .80. Preserve the original head, slate length and identity uniqueness. '
    'A separate one-scan paired rank-25 control uses the original bank-independent exact-source/same-device '
    '10 ppm donor and compares with the corresponding original anchor using a common filtered bank. '
    'No label input in shadow; only aggregate independent scoring after both candidate plans are frozen.'
)


def shadow_slug(source):
    return f'enveda-075-msg-sodium-{source.removesuffix("_ms2")}-terminal-shadow'


def terminal_queries(inputs, cfg, stock):
    import math

    path = pin(kernel_file(inputs, cfg['archive']['bridge_ref'], SEAL), cfg['archive']['bridge_pin'])
    seal = json.loads(path.read_bytes())
    if (seal != cfg['bridge'] or len(stock) != CASES
            or seal['output_sha256']['test.parquet'] != cfg['archive']['query_pin']):
        raise ValueError('The exact anonymous sodium acquisition differs')
    queries = {mid: [] for mid in stock}
    columns = ('molecule_id', 'spectrum_id', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type',
               *SCANS_COLUMNS)
    query = pq.read_table(pin(path.with_name('test.parquet'), cfg['archive']['query_pin']), columns=list(columns))
    if query.num_rows != SCANS:
        raise ValueError('Sodium bridge scan count differs')
    for row in query.to_pylist():
        mid, mass = row['molecule_id'], row['precursor_mz']
        instrument = norm(row['instrument_type'])
        spec = peaks(row, True)
        if (mid not in queries or row['adduct'] != ADDUCT or row['ionization_mode'] != 'positive'
                or not is_ft(instrument) or 'tims' in instrument or not math.isfinite(mass) or spec is None):
            raise ValueError('Non-sodium or unverified acquisition in the frozen sodium cohort')
        queries[mid].append((row['spectrum_id'], mass, spec, instrument))
    anchors = chosen_aliases(inputs, cfg['prep'], cfg['source'], CASES)
    roster = {}
    for mid, scans in queries.items():
        prior = anchors[mid.removeprefix('m_')]
        primary_id = 's_' + code_hash(f"{TRANSFER_SEED}/scan/{prior['offset']}")[:24]
        first = [row for row in scans if row[0] == primary_id]
        if len(first) != 1 or len(scans) not in (1, 2):
            raise ValueError('A sealed anchor or optional companion changed')
        if any(row[3] != prior['device'] for row in scans):
            raise ValueError('The companion acquisition device changed')
        real = [(r[1], r[2]) for r in scans]
        p = first[0][1:3]
        frozen = peaks(prior['scan'], True)
        if p[0] != prior['scan']['precursor_mz'] or p[1][4] != frozen[4]:
            raise ValueError('Original blind single-scan assay is not literal anchor parity')
        if len(real) == 2 and near_replica(real[0][1], real[1][1]):
            raise ValueError('Companion has the same spectrum content as the anchor')
        wrong = prior['donor']
        if wrong is not None:
            _, donor = wrong
            w = peaks(donor, True)
            if (w is None or abs(donor['precursor_mz'] - p[0]) > p[0] * 1.000001e-5
                    or near_replica(p[1], w)):
                raise ValueError('The validated original wrong spectrum no longer matches the paired design')
            wrong = (p[0], w)
        roster[mid] = real, (None if wrong is None else p), wrong
    return roster


def sodium_bank(table, roster, routes, blocked, identify, census):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    windows = sorted({(mass, mid) for mid, (scans, _, _) in roster.items()
                      if routes[mid]['eligible'] for mass, _ in scans})
    masses = np.asarray([mass for mass, _ in windows])
    bank = defaultdict(lambda: defaultdict(list))
    if not windows:
        return bank
    for batch in table.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            if row['adduct'] != ADDUCT or row['peak_count'] < 4 or row['precursor_mz'] <= 40:
                continue
            mass = row['precursor_mz']
            lo = np.searchsorted(masses, (mass-.002)/(1+1e-5), 'left')
            hi = np.searchsorted(masses, (mass+.002)/(1-1e-5), 'right')
            if lo == hi:
                continue
            smiles = row['smiles']
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) != 1:
                continue
            key = identify(smiles)
            if key is None:
                continue
            neutral = CalcExactMolWt(molecule)
            enrolled = {mid for center, mid in windows[lo:hi]
                        if key not in blocked[mid] and abs(neutral-center+22.989218) <= max(.003, neutral*1e-5)}
            if not enrolled:
                continue
            ref = peaks(row, False)
            if ref is None:
                continue
            accession = row['source_id']
            order = code_hash(f'{TRANSFER_SEED}/reference/{accession}')
            for mid in enrolled:
                bank[mid][key].append((order, accession, mass, ref, smiles))
                census['public_candidate_reference_pairs'] += 1
    return bank


def sodium_nominees(scans, candidates):
    ranked = []
    for key, references in candidates.items():
        support = set()
        best = None
        for accession, mass, spectrum, smiles in references:
            for center, observed in scans:
                if abs(mass - center) > center*1e-5 + .002:
                    continue
                score, aligned = dot(observed, spectrum)
                if aligned < 4:
                    continue
                option = (-score, accession, smiles)
                if best is None or option < best:
                    best = option
                if score >= MINIMUM:
                    support.add(observed[4])
        if best is not None:
            ranked.append((best[0], key, best[2], len(support)))
    return [(float(-score), smiles, count) for score, _, smiles, count in sorted(ranked)]


def final_plans(stock, nominees, identify, allow_rank2):
    if not nominees or nominees[0][0] < MINIMUM or len(stock) != MAX_ALTERNATIVES:
        return {FINAL: stock, SECOND: stock}
    score, smiles, support = nominees[0]
    second = nominees[1][0] if len(nominees) > 1 else 0.
    if identify(smiles) in set(map(identify, stock)):
        raise ValueError('MSG must not recur in the original slate')
    tail = [*stock[:-1], smiles]
    rank2 = ([stock[0], smiles, *stock[1:-1]]
             if allow_rank2 and score >= SECOND_SCORE and score-second >= SECOND_MARGIN and support >= 2
             else stock)
    return {FINAL: tail, SECOND: rank2}


def shadow(inputs, out, cfg):
    verify_runtime()
    stock, pre_apex, post_apex, routes, stock_pin = frozen_stock(cfg['archive'])
    roster = terminal_queries(inputs, cfg, stock)
    identify = identity_function()
    blocked = {mid: set(map(identify, (*stock[mid], *pre_apex[mid], *post_apex[mid]))) for mid in stock}
    census = Counter()
    asset = peak_asset(inputs, cfg['asset'], cfg['asset_metadata'])
    bank = sodium_bank(asset, roster, routes, blocked, identify, census)
    decisions = {}
    for mid, (real, anchor, wrong) in roster.items():
        slate = stock[mid]
        valid = routes[mid]['eligible']
        census['eligible'] += valid
        census['paired'] += wrong is not None
        census['eligible_paired'] += valid and wrong is not None
        references = selected_references(real, None, bank[mid], {}, census)
        decisions[mid] = dict(stock=slate, **final_plans(slate, sodium_nominees(real, references), identify, True))
        if wrong is not None:
            paired = selected_references(real, [wrong], bank[mid], {}, census)
            for label, view in (('paired_real', anchor), ('paired_wrong', wrong)):
                decisions[mid][label] = final_plans(slate, sodium_nominees([view], paired), identify, False)[FINAL]
        for key, values in decisions[mid].items():
            identities = list(map(identify, values))
            if (None in identities or len(set(identities)) != len(slate) or len(values) != len(slate)
                    or values[0] != slate[0] or (not valid and values != slate)):
                raise ValueError('A protected state, budget or original head changed')
            if key != 'stock':
                census[f'{key}_actions'] += values != slate
    orders_pin = dump(out / BLIND_PREDICTIONS, decisions)
    seal = dict(status='sealed', source=cfg['source'], cases=CASES, scans=SCANS, policy=POLICY,
                archive=cfg['archive'], stock_sha256=stock_pin, prep=cfg['prep'], asset=cfg['asset'],
                no_labels=True, competition_submission=False, new_model_requests=0,
                output_sha256=orders_pin, census=dict(census))
    seal_pin = dump(out / BLIND_SEAL, seal)
    print(json.dumps(dict(seal_sha256=seal_pin, **seal), allow_nan=False), flush=True)


def grade(inputs, out, cfg):
    verify_runtime()
    ref, expected = cfg['shadow']
    path = pin(kernel_file(inputs, ref, BLIND_SEAL), expected)
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['policy'] != POLICY or seal['prep'] != cfg['prep']
            or seal['archive'] != cfg['archive']
            or seal['source'] != cfg['source'] or seal['cases'] != CASES or seal['scans'] != SCANS
            or seal['no_labels'] is not True or seal['competition_submission'] or seal['new_model_requests']):
        raise ValueError('Expected separately finalized sodium candidate orders')
    prediction = json.loads(pin(path.with_name(BLIND_PREDICTIONS), seal['output_sha256']).read_bytes())
    stock, _, _, routes, stock_pin = frozen_stock(seal['archive'])
    aliases = chosen_aliases(inputs, cfg['prep'], cfg['source'], CASES)
    if (stock.keys() != prediction.keys() or stock_pin != seal['stock_sha256']
            or stock.keys() != {'m_'+alias for alias in aliases}):
        raise ValueError('Original v80 stock and fixed sodium assay no longer agree')
    train = pq.ParquetFile(source_train(inputs))
    columns = tuple(dict.fromkeys((*META_COLUMNS, 'ionization_mode')))
    offsets = {query['offset'] for query in aliases.values()}
    offsets.update(query['donor'][0] for query in aliases.values() if query['donor'] is not None)
    truth = fetch(train, offsets, columns)
    identify, describe = identity_function(), chemistry_factory()
    rows, reach = [], Counter()
    case_identities = set()
    for alias, query in aliases.items():
        mid = 'm_'+alias
        source = cfg['source']
        label = truth[query['offset']]
        li = describe(label['normalized_smiles'])
        answer = identify(label['normalized_smiles'])
        if (li is None or not li[2] or answer is None or answer in case_identities or label['adduct'] != ADDUCT
                or norm(label['ionization_mode']) != 'positive' or channel(label) != (source, query['device'])
                or label['precursor_mz'] != query['scan']['precursor_mz']):
            raise ValueError('Official detached source truth differs from frozen measured sodium case')
        case_identities.add(answer)
        orders = prediction[mid]
        arms = {'stock', FINAL, SECOND}
        if query['donor'] is not None:
            donor = truth[query['donor'][0]]
            di = describe(donor['normalized_smiles'])
            if (di is None or not di[2] or di[0] == li[0] or di[1] == li[1]
                    or channel(donor) != (source, query['device']) or donor['adduct'] != ADDUCT):
                raise ValueError('Frozen paired control is not another same-acquisition scaffold')
            arms.update(('paired_real', 'paired_wrong'))
        if orders['stock'] != stock[mid] or orders.keys() != arms:
            raise ValueError('Original exact stock/order coverage cannot be reproduced')
        row = dict(scaffold=li[1], eligible=routes[mid]['eligible'])
        in_stock = answer in set(map(identify, stock[mid]))
        for arm, slate in orders.items():
            keys = list(map(identify, slate))
            if (len(keys) != len(stock[mid]) or len(keys) != len(set(keys)) or None in keys or slate[0] != stock[mid][0]
                    or (not row['eligible'] and slate != stock[mid])):
                raise ValueError('Proposed arms changed original protections, budget, or head')
            row[arm] = keys.index(answer)+1 if answer in keys else 0
            reach[arm+'_actions'] += slate != stock[mid]
            reach[arm+'_new_coverage'] += bool(row[arm] and not in_stock)
            reach[arm+'_lost_coverage'] += not row[arm] and in_stock
        rows.append(row)
    eligible = [row for row in rows if row['eligible']]
    paired = [row for row in rows if 'paired_real' in row]
    result = dict(status='verified', source=cfg['source'], cases=CASES, scans=SCANS, policy=POLICY,
                  stock_sha256=stock_pin, prediction_sha256=expected, individual_rows_exported=False,
                  competition_submission=False, matched_stock_ranks=CASES, reachable=dict(reach),
                  all={key: metrics(rows, key, 'stock') for key in ('stock', FINAL, SECOND)},
                  eligible={key: metrics(eligible, key, 'stock') for key in ('stock', FINAL, SECOND)},
                  paired={key: metrics(paired, key, 'stock') for key in ('stock', 'paired_real', 'paired_wrong')},
                  paired_real_vs_wrong=metrics(paired, 'paired_real', 'paired_wrong'))
    digest = dump(out / RESULT, result)
    print(json.dumps(dict(result_sha256=digest, **result), allow_nan=False), flush=True)


def verify_archive(source, bridge_path, bridge_pin, bridge_ref, archive_path, archive_pin, archive_ref, gpu_path):
    bridge_slug = acquisition.bridge_slug(source)
    archive_slug = acquisition.archive_slug(source)
    if not re.fullmatch(rf'{OWNER}/{bridge_slug}/[1-9][0-9]*', bridge_ref):
        raise ValueError('Mount an exact sodium bridge from the scoring account')
    admitted_riken_archive = (source == 'riken' and bridge_ref == f'{OWNER}/{bridge_slug}/2'
                              and archive_ref == f'ccjjllt/{archive_slug}/1')
    if not admitted_riken_archive and not re.fullmatch(rf'{OWNER}/{archive_slug}/[1-9][0-9]*', archive_ref):
        raise ValueError('Mount an exact original v80 archive for this sodium bridge')
    bridge = acquisition.verified_bridge(source, bridge_path, bridge_pin)
    raw = archive_path.read_bytes()
    archive = json.loads(raw)
    gpu_raw = gpu_path.read_bytes()
    gpu = json.loads(gpu_raw)
    query_pin = bridge['output_sha256']['test.parquet']
    cases, scans = bridge['cases'], bridge['scans']
    if (sha256(raw).hexdigest() != archive_pin or sha256(gpu_raw).hexdigest() != archive['gpu_archive_sha256']
            or any((s['status'], s['cases'], s['scans'], s['query_sha256']) != ('sealed', cases, scans, query_pin)
                   for s in (archive, gpu))
            or archive['bridge_sha256'] != bridge_pin or archive['new_model_requests'] or archive['stock_last'] is not True
            or gpu['source_sha256'] != acquisition.BASE_SHA or 'Tesla T4' not in gpu['device']):
        raise ValueError('Unexpected exact stock archive or acquisition lineage')
    return bridge, dict(archive_ref=archive_ref, archive_pin=archive_pin, gpu_pin=archive['gpu_archive_sha256'],
                        query_pin=query_pin, bridge_ref=bridge_ref, bridge_pin=bridge_pin)


def asset_pin(owner):
    prefix = 'ccjjllt' if owner == 'ccjjllt' else 'qingyu'
    path = REFS / f'075-{prefix}-harmonized-msg-public-rebuild-2026-11-30.json'
    receipt = json.loads(path.read_bytes())
    asset = receipt['reference_asset']
    if (receipt['status'] != 'VERIFIED' or receipt['kaggle_status'] != 'COMPLETE'
            or receipt['ref'] != f'{owner}/enveda-075-harmonized-msg-peaks-assets/1'
            or asset['license'] != 'CC-BY-4.0' or asset['adducts'][acquisition.ADDUCT] != 7351
            or asset['includes_gnps_records'] or asset['competition_inputs'] or asset['competition_submission']):
        raise ValueError('Expected same-account verified public sodium peak asset')
    if owner == 'ccjjllt':
        original, _ = asset_pin(OWNER)
        if receipt['verified_seal_sha256'] != original['sha256']:
            raise ValueError('The rebuilt public peak asset differs from the frozen original')
    return dict(ref=receipt['ref'], sha256=receipt['verified_seal_sha256']), asset


def build(stage, source, out, bridge_ref, bridge_seal, bridge_pin, archive_ref, archive_seal, archive_pin,
          gpu_seal, shadow_ref=None, shadow_pin=None, owner=OWNER):
    if owner != OWNER and (owner, source, bridge_ref, archive_ref) != (
            'ccjjllt', 'riken', f'{OWNER}/{acquisition.bridge_slug("riken")}/2',
            f'ccjjllt/{acquisition.archive_slug("riken")}/1'):
        raise ValueError('Expected the original same-account RIKEN archive and frozen sodium bridge')
    bridge, pins = verify_archive(source, bridge_seal, bridge_pin, bridge_ref, archive_seal, archive_pin,
                                  archive_ref, gpu_seal)
    prep = acquisition.prep_pin()
    common, shared = acquisition.runtime_parts()
    sodium, base, public = acquisition.sodium, acquisition.base, acquisition.public
    declarations = {key: globals()[key] for key in ('BLIND_SEAL','BLIND_PREDICTIONS','RESULT','FINAL','SECOND',
                                                     'MINIMUM','SECOND_SCORE','SECOND_MARGIN','POLICY')}
    declarations.update(CASES=bridge['cases'], SCANS=bridge['scans'], V80=acquisition.BASE_SHA, MAX_REFS=base.MAX_REFS,
                        MAX_ALTERNATIVES=base.MAX_ALTERNATIVES, SEED=base.SEED, META_COLUMNS=base.META_COLUMNS,
                        FIT_QUERY=base.FIT_QUERY, HELD_QUERY=base.HELD_QUERY,
                        ARCHIVE_SEAL=original.BLIND_SEAL, ARCHIVE=original.ARCHIVE, STOCK=original.STOCK,
                        PRE=original.PRE_APEX, POST=original.POST_APEX, APEX=original.APEX,
                        ACTIONS=original.ACTIONS, LIBRARY=original.LIBRARY)
    bootstrap = ('import csv, math\nfrom functools import lru_cache\nfrom io import BytesIO, StringIO',
                 *shared, 'from rdkit import Chem')
    helpers = (functions(HERE / 'npx_head_protection.py', ('payload','mounted','rankings','dump')),
               functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
               getsource(frozen_stock))
    cfg = dict(source=source, prep=prep)
    slug = shadow_slug(source)
    competition_sources = []
    if stage == 'shadow':
        spec, asset = asset_pin(owner)
        declarations.update(ASSET=public.ASSET, ASSET_SEAL=public.ASSET_SEAL, FIELDS=public.public.FIELDS,
                            RELEASE_SHA=asset['release_sha256'], RELEASE_MD5=asset['release_md5'],
                            SOURCE_COUNTS=asset['sources'], EXPECTED_ADDUCTS=asset['adducts'])
        cfg.update(bridge=bridge, archive=pins, asset=spec, asset_metadata=asset['metadata'])
        pieces = (public.peak_asset, terminal_queries, sodium_bank, selected_references, sodium_nominees, final_plans,
                  shadow)
        mounts, outputs = [archive_ref, bridge_ref, prep['ref'], spec['ref']], [BLIND_SEAL, BLIND_PREDICTIONS]
    else:
        if not re.fullmatch(rf'{owner}/{slug}/[1-9][0-9]*', shadow_ref or '') or not re.fullmatch('[a-f0-9]{64}', shadow_pin or ''):
            raise ValueError('Expected the exact completed blind sodium terminal plan')
        cfg.update(shadow=(shadow_ref, shadow_pin), archive=pins)
        pieces = (base.chemistry_factory, base.channel, base.metrics, grade)
        slug = slug.removesuffix('-shadow')+'-score'
        mounts, outputs = [archive_ref, prep['ref'], shadow_ref], [RESULT]
        competition_sources.append(base.COMPETITION)
    code = '\n\n'.join((*bootstrap, '\n'.join(f'{key} = {value!r}' for key,value in declarations.items()),
                         *helpers, *map(getsource,pieces), f'{stage}(inputs, out, {cfg!r})'))+'\n'
    compile(code, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competition_sources,
                kernel_sources=mounts, dataset_sources=[common['WHEEL']+'/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, code.encode(), dict(device='CPU', source=source, cases=bridge['cases'],
                         scans=bridge['scans'], label_files_mounted=False, detached_truth=stage == 'grade',
                         outputs=outputs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('shadow','grade'))
    cli.add_argument('--source', choices=acquisition.GROUPS, required=True)
    cli.add_argument('--out', type=Path, required=True)
    for arg in ('bridge-ref','bridge-pin','archive-ref','archive-pin'):
        cli.add_argument('--'+arg, required=True)
    for arg in ('bridge-seal','archive-seal','gpu-seal'):
        cli.add_argument('--'+arg, type=Path, required=True)
    cli.add_argument('--shadow-ref')
    cli.add_argument('--shadow-pin')
    cli.add_argument('--owner', choices=(OWNER, 'ccjjllt'), default=OWNER)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
