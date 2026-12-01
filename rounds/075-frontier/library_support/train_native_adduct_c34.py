"""Measure and cross-check measured H/NH4 and H/dehydration C34 merges."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import msg_dual_adduct_freeze as cohort
import msg_dual_adduct_grade as scoring
import msg_dual_adduct_rank as prediction
import riken_fp_uniq as custody
import train_hna_acquisition_census as census
import train_hna_c34 as predecessor


HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
BASE = 'enveda-075-train-native-adduct-c34'
TRAIN_PIN, COMPETITION = cohort.TRAIN_PIN, cohort.COMPETITION
H, NH4, WATER_LOSS = '[M+H]+', '[M+NH4]+', '[M-H2O+H]+'
SHIFTS = {H: 1.007276466621, NH4: 18.033823, WATER_LOSS: 1.007276466621 - 18.010564684}
TARGETS = {NH4: 'ammonium', WATER_LOSS: 'water_loss'}
SCANS = predecessor.SCANS
PRIMARY = ('enveda-180', 'timstof')
PRIMARY_MAX, SECONDARY_MAX = 32, 12
FREEZE_SEAL, QUERY, BINDINGS = ('train_native_c34_freeze.json', 'train_native_c34_scans.parquet',
                               'train_native_c34_bindings.json')
RANK_SEAL, ORDERS, GRADE_SEAL = ('train_native_c34_rank.json', 'train_native_c34_orders.json',
                               'train_native_c34_grade.json')
REFS = cohort.ROOT / 'data/references'
ARMS = ('stock', 'stock_rev', 'separated', 'h_only')
CONTROLS = ('stock_wrong', 'separated_wrong')


def stable(value):
    return sha256(('official-train-native-adduct-c34-v1|' + repr(value)).encode()).hexdigest()


def scan_metadata(path, previous_tokens):
    from collections import Counter, defaultdict
    from math import isfinite

    import pyarrow.parquet as pq

    columns = ['inchikey14', 'ingest_lib', 'instrument_type', 'ionization_mode', 'adduct', 'precursor_mz',
               'collision_energy_ev', 'collision_energy_orig_units']
    groups, positives, previous_rows = defaultdict(lambda: defaultdict(list)), defaultdict(set), set()
    skipped, offset = Counter(), 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32768, columns=columns):
        for index, row in enumerate(batch.to_pylist(), offset):
            if previous_stable(index) in previous_tokens:
                previous_rows.add(index)
            key = row['inchikey14']
            source, instrument, mode, units = (str(row[name] or '').strip().casefold() for name in
                ('ingest_lib', 'instrument_type', 'ionization_mode', 'collision_energy_orig_units'))
            ce = row['collision_energy_ev']
            if (not key or len(key) != 14 or source in {'', 'unknown', 'none', 'nan', 'n/a'}
                    or instrument in {'', 'unknown', 'none', 'nan', 'n/a'}):
                skipped['missing_source_instrument_identity'] += 1
                continue
            if not ce or len(ce) != 1 or ce[0] is None or not isfinite(ce[0]) or ce[0] <= 0 or units != 'ev':
                skipped['not_single_reported_ev'] += 1
                continue
            group = source, instrument, key, float(ce[0])
            ion = row['adduct'] if mode == 'positive' else 'other'
            positives[group].add(ion)
            mass = row['precursor_mz']
            if ion in SHIFTS and mass is not None and isfinite(mass) and mass > SHIFTS[ion]:
                groups[group][ion].append((index, float(mass)))
        offset += batch.num_rows
    if len(previous_rows) != len(previous_tokens):
        raise ValueError('Could not resolve the prior H/Na acquisition sample')
    return groups, positives, previous_rows, dict(skipped)


def freeze(out, prior):
    from collections import Counter, defaultdict
    from itertools import product

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog('rdApp.*')
    path = official_train()
    prior_path = checked(mounted(prior['bindings'], prior['ref'].split('/')[1]), prior['pin'])
    earlier = json.loads(prior_path.read_bytes())
    tokens = {token for entry in earlier.values() for token in entry['authentic']}
    groups, ions, prior_rows, skipped = scan_metadata(path, tokens)
    witnessed, identities, covered = defaultdict(Counter), defaultdict(set), defaultdict(list)
    for (source, device, raw, energy), group in groups.items():
        for ion, target in TARGETS.items():
            if H not in group or ion not in group:
                continue
            stratum = source, device, target
            tally = witnessed[stratum]
            tally['paired_groups_before_mass'] += 1
            group_key = source, device, raw, energy
            if not neutral_agreement([m - SHIFTS[H] for _, m in group[H]],
                                     [m - SHIFTS[ion] for _, m in group[ion]]):
                continue
            pure = ions[group_key] == {H, ion}
            tally['matched_10ppm_groups'] += 1
            tally['pure_two_ions_10ppm_groups'] += pure
            identities[stratum].add(raw)
            covered[stratum].append((raw, energy, ion, pure, group[H], group[ion]))
    allowed = {s: PRIMARY_MAX for s in covered if s[:2] == PRIMARY}
    for s in set(s[2] for s in covered):
        options = sorted(((-len(identities[k]), k) for k in covered if k[2] == s and k[:2] != PRIMARY))
        if options and -options[0][0] >= SECONDARY_MAX:
            allowed[options[0][1]] = SECONDARY_MAX
    queued, wanted = {}, set(prior_rows)
    for stratum, limit in sorted(allowed.items(), key=lambda item: (-item[1], item[0])):
        cases, raw_draws = [], Counter()
        for raw, energy, ion, pure, h_rows, native_rows in sorted(
                covered[stratum], key=lambda rec: stable((stratum, rec[0], rec[1]))):
            if raw_draws[raw] >= 3 or len(cases) >= limit * 16:
                continue
            h = sorted(h_rows, key=lambda row: stable(row[0]))[:12]
            native = sorted(native_rows, key=lambda row: stable(row[0]))[:12]
            pairs = [(left, right) for left, right in product(h, native)
                     if abs(left[1] - SHIFTS[H] - (right[1] - SHIFTS[ion])) <= (left[1] - SHIFTS[H]) * 1e-5]
            if pairs:
                raw_draws[raw] += 1
                cases.append((energy, ion, pure, pairs))
                wanted.update(pos for pair in pairs for pos, _ in pair)
        queued[stratum] = cases
    del groups, covered, ions
    spectra = selected_scans(path, wanted)
    identify = identity_function()
    old_keys = {identify(spectra[pos]['normalized_smiles']) for pos in prior_rows}
    if None in old_keys or len(old_keys) != len(earlier):
        raise ValueError('Unexpected prior H/Na identity count')

    def spectrum(row, precursor, ce):
        mz, intensity = (row[k] for k in SCANS)
        if (not mz or len(mz) != len(intensity)
                or sum(m < precursor - .5 and i > 0 for m, i in zip(mz, intensity)) < 6):
            return None
        return dict(adduct=row['adduct'], precursor_mz=precursor, ce_ev=ce,
                    ms2_mzs=mz, ms2_normalized_intensities=intensity)

    panel, exclusions, used = defaultdict(list), defaultdict(Counter), set(old_keys)
    for (source, device, target), groups_for_panel in queued.items():
        scope, limit = '|'.join((source, device, target)), allowed[source, device, target]
        for energy, ion, pure, pairs in groups_for_panel:
            if len(panel[scope]) >= limit:
                break
            for (h_pos, h_mass), (native_pos, native_mass) in pairs:
                proton, native = spectra[h_pos], spectra[native_pos]
                identity = identify(proton['normalized_smiles'])
                if identity in used or identity is None or identify(native['normalized_smiles']) != identity:
                    exclusions[scope]['used_or_nonmatching_identity'] += 1
                    continue
                mol = Chem.MolFromSmiles(proton['normalized_smiles'])
                neutral = rdMolDescriptors.CalcExactMolWt(mol)
                if max(abs(h_mass - SHIFTS[H] - neutral), abs(native_mass - SHIFTS[ion] - neutral)) > neutral * 1e-5:
                    exclusions[scope]['neutral_formula_mass'] += 1
                    continue
                h_view, native_view = spectrum(proton, h_mass, energy), spectrum(native, native_mass, energy)
                if h_view is None or native_view is None:
                    exclusions[scope]['fewer_than_six_products'] += 1
                    continue
                ids = stable(h_pos), stable(native_pos)
                panel[scope].append((stable(ids)[:24], generic_cores(mol), ids, h_view, native_view, pure))
                used.add(identity)
                break
    rows, bindings, wrong_counts, pure_counts = [], {}, Counter(), Counter()
    for scope, cases in sorted(panel.items()):
        for alias, cores, ids, h_view, n_view, pure in cases:
            common = dict(molecule_id=alias, scope=scope)
            rows += [dict(common, arm='proton', **h_view), dict(common, arm='native', **n_view)]
            options = []
            for donor_alias, donor_cores, _, _, donor, _ in cases:
                gap = abs(donor['precursor_mz'] - n_view['precursor_mz'])
                if (donor_alias != alias and cores and donor_cores and not cores & donor_cores and gap <= 10
                        and donor['ce_ev'] == n_view['ce_ev'] and donor['ms2_mzs'] != n_view['ms2_mzs']):
                    options.append((abs(len(donor['ms2_mzs']) - len(n_view['ms2_mzs'])), gap, donor_alias, donor))
            donor_alias = None
            if options:
                _, _, donor_alias, donor = min(options)
                rows.append(dict(common, arm='wrong_native', **dict(donor, precursor_mz=n_view['precursor_mz'])))
                wrong_counts[scope] += 1
            bindings[alias] = dict(authentic=ids, wrong_native_alias=donor_alias, pure_two_ions=pure)
            pure_counts[scope] += pure
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), out/QUERY, compression='zstd')
    report = dict(status='sealed', train_sha256=TRAIN_PIN, observed_metadata_strata=[
                  dict(source=s, instrument=i, adduct=t, matched_raw_identities=len(identities[s, i, t]), **counts)
                  for (s, i, t), counts in sorted(witnessed.items())], previous_panel=prior,
                  previous_panel_distinct_identities=len(old_keys), skipped=skipped,
                  cases={scope: len(cases) for scope, cases in panel.items() if cases},
                  pure_cases=dict(pure_counts), wrong_cases=dict(wrong_counts),
                  exclusions={k:dict(v) for k,v in exclusions.items()}, anonymous_rows=len(rows),
                  scan_pin=digest(out/QUERY) if rows else None, bindings_pin=write_json(out/BINDINGS,bindings),
                  labels_exported=False, test_read=False, competition_submission=False)
    write_json(out/FREEZE_SEAL, report)
    print(json.dumps(report), flush=True)


def rank(out, freeze_pin, provenance):
    from collections import Counter
    from time import monotonic

    import numpy as np
    import pandas as pd
    from rdkit import RDLogger
    import uniq_native

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    path = checked(mounted(FREEZE_SEAL, freeze_pin['ref'].split('/')[1]), freeze_pin['pin'])
    seal = json.loads(path.read_bytes())
    table = pd.read_parquet(checked(path.with_name(QUERY),seal['scan_pin']))
    if seal['labels_exported'] or seal['test_read'] or len(table) != seal['anonymous_rows']:
        raise ValueError('Unexpected anonymous acquisition data')
    chem, model, pool, masses, features, width, _, asset_pin = model_inputs(provenance)
    identify = identity_function()
    counts, wrong_counts, decisions = Counter(), Counter(), {}

    def view(scan):
        return dict(mz=np.asarray(scan.ms2_mzs), it=np.asarray(scan.ms2_normalized_intensities),
                    prec=scan.precursor_mz, adduct=scan.adduct, mode=1, ce=scan.ce_ev, ce_n=1)

    for alias, group in table.groupby('molecule_id',sort=True):
        rows = {row.arm:row for row in group.itertuples(index=False)}
        h, n = rows['proton'], rows['native']
        if (len(rows) != len(group) or set(rows) - {'proton','native','wrong_native'} or h.adduct != H
                or n.adduct not in TARGETS or group.ce_ev.nunique() != 1 or group.scope.nunique() != 1
                or not np.isfinite(h.ce_ev) or h.ce_ev <= 0):
            raise ValueError('Malformed anonymous pair')
        neutral = chem.neutral_mass(np.array([h.precursor_mz,n.precursor_mz]), np.array([h.adduct,n.adduct]))
        if not np.isfinite(neutral).all() or np.any(neutral <= 0) or abs(neutral[0]-neutral[1]) > neutral[0]*1.01e-5:
            raise ValueError('Measured common mass disagrees with released C34 convention')
        center = float(np.median(neutral))
        indices, keys = [], []
        lower = np.searchsorted(masses, center*(1-1.e-5), side='left')
        upper = np.searchsorted(masses, center*(1+1.e-5), side='right')
        for index in range(lower,upper):
            if identity := identify(pool.iloc[index]['smiles']):
                indices.append(index)
                keys.append(sha256(repr(identity).encode()).hexdigest())
        pair = [view(h),view(n)]
        arms = dict(stock=pair, stock_rev=pair[::-1], separated=pair, h_only=pair[:1])
        if wrong := rows.get('wrong_native'):
            if (wrong.adduct,wrong.precursor_mz,wrong.ce_ev)!=(n.adduct,n.precursor_mz,n.ce_ev):
                raise ValueError('Negative control changed recipient acquisition metadata')
            arms.update(stock_wrong=[pair[0],view(wrong)], separated_wrong=[pair[0],view(wrong)])
            wrong_counts[h.scope]+=1
        counts[h.scope] += 1
        result = dict(scope=h.scope,pool=sorted(set(keys)),orders=dict.fromkeys(arms,[]))
        if indices:
            model_scores = []
            for arm, views in arms.items():
                predictor = uniq_native.separated_logits if arm.startswith('separated') else uniq_native.molecule_logits
                vector = predictor(model,views)
                if vector.shape != (width,) or not np.isfinite(vector).all():
                    raise ValueError('Malformed released model logits')
                model_scores.append(vector)
            matrix = np.stack(model_scores,axis=1).astype(np.float64)
            scores = []
            for start in range(0,len(indices),2048):
                packed = features[np.asarray(indices[start:start+2048])]
                scores.append(np.unpackbits(packed,axis=1)[:,:width].astype(np.float64) @ matrix)
            for arm, score in zip(arms,np.concatenate(scores).T,strict=True):
                order = np.lexsort((indices,-score))
                result['orders'][arm] = list(dict.fromkeys(keys[i] for i in order))[:25]
        decisions[alias] = result
    if dict(counts)!=seal['cases'] or dict(wrong_counts)!=seal['wrong_cases']:
        raise ValueError('Blind scope changed')
    report = dict(status='sealed', freeze=freeze_pin, cases=dict(counts), wrong_cases=dict(wrong_counts),
                  pool_sha256=asset_pin, decisions_pin=write_json(out/ORDERS,decisions), labels_mounted=False,
                  test_read=False, competition_submission=False, seconds=monotonic()-started)
    write_json(out/RANK_SEAL,report)
    print(json.dumps(report),flush=True)


def grade(out,pins):
    from collections import defaultdict

    import pyarrow.parquet as pq
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    f_path = checked(mounted(FREEZE_SEAL,pins['freeze']['ref'].split('/')[1]),pins['freeze']['pin'])
    r_path = checked(mounted(RANK_SEAL,pins['rank']['ref'].split('/')[1]),pins['rank']['pin'])
    frozen, ranked = (json.loads(p.read_bytes()) for p in (f_path,r_path))
    if ranked['labels_mounted'] or frozen['labels_exported'] or ranked['freeze']!=pins['freeze']:
        raise ValueError('Broken anonymous freeze/rank linkage')
    decisions = json.loads(checked(r_path.with_name(ORDERS),ranked['decisions_pin']).read_bytes())
    bindings = json.loads(checked(f_path.with_name(BINDINGS),frozen['bindings_pin']).read_bytes())
    if decisions.keys()!=bindings.keys():
        raise ValueError('Frozen and ranked queries disagree')
    wanted = {key for row in bindings.values() for key in row['authentic']}
    identify = identity_function()
    truth, offset = {}, 0
    for batch in pq.ParquetFile(official_train()).iter_batches(batch_size=65536,columns=['normalized_smiles']):
        for position,smiles in enumerate(batch.column(0).to_pylist(),offset):
            key=stable(position)
            if key in wanted:
                truth[key]=identify(smiles)
        offset+=batch.num_rows
    if truth.keys()!=wanted:
        raise ValueError('Some anonymous scans did not independently resolve')
    rows, seen = defaultdict(list), set()
    for alias, item in decisions.items():
        binding = bindings[alias]
        a,b = (truth[k] for k in binding['authentic'])
        donor = binding['wrong_native_alias']
        paired = donor is not None
        arms = ARMS + CONTROLS if paired else ARMS
        if a is None or a!=b or a in seen or set(item['orders'])!=set(arms):
            raise ValueError('Unexpected normalized identity or matched arm inventory')
        if paired and (decisions[donor]['scope'] != item['scope'] or
                       truth[bindings[donor]['authentic'][1]] == b):
            raise ValueError('Matched control did not retain a different identity in the same acquisition stratum')
        seen.add(a)
        key=sha256(repr(a).encode()).hexdigest()
        values={name:next((i for i,found in enumerate(item['orders'][name],1) if found==key),0) for name in arms}
        rows[item['scope']].append(dict(values,in_pool=key in item['pool'],paired=paired,pure=binding['pure_two_ions']))
    if {k:len(v) for k,v in rows.items()}!=frozen['cases']:
        raise ValueError('Graded counts differ from frozen roster')
    report=dict(status='scored', hashes=pins, cases=frozen['cases'],
                metrics={scope:dict(all=summarize(group,ARMS),
                                     matched_wrong=summarize([row for row in group if row['paired']],ARMS+CONTROLS),
                                     pure_two_ions=summarize([row for row in group if row['pure']],ARMS))
                         for scope,group in rows.items()},
                scope='Official-training identities. Same reported source, instrument, and singleton eV. The assay does not establish unseen-structure generalization or injection identity.',
                individual_rows_exported=False,test_read=False,competition_submission=False)
    write_json(out/GRADE_SEAL,report)
    print(json.dumps(report),flush=True)


def read_receipt(role):
    path=REFS/f'075-train-native-adduct-c34-{role}-2026-12-01.json'
    row=json.loads(path.read_bytes())
    if row['status']!='VERIFIED_SEAL' or row['kaggle_status']!='COMPLETE':
        raise ValueError(f'Require verified {role} receipt')
    return dict(ref=row['ref'],pin=row['aggregate_sha256'])


def package(out,role,author=None,version=1):
    common=run_path(str(HERE.parent/'virtual_np/build.py'))
    identity=run_path(str(HERE.parent/'virtual_np/c39_request_cache.py'))['identity_function']
    methods=(custody.digest,custody.checked,custody.mounted,custody.write_json,identity)
    constants=('TRAIN_PIN','COMPETITION','H','SHIFTS','TARGETS','SCANS','PRIMARY','PRIMARY_MAX','SECONDARY_MAX',
               'FREEZE_SEAL','QUERY','BINDINGS','RANK_SEAL','ORDERS','GRADE_SEAL','ARMS','CONTROLS')
    datasets=[common['WHEEL']+'/1']
    competition=[] if role=='rank' else [COMPETITION]
    out_source=''
    if role=='freeze':
        old=json.loads((REFS/prediction.TRAIN_HNA_FREEZE).read_bytes())
        if old['status']!='VERIFIED_SEAL' or old['result']['train_sha256']!=TRAIN_PIN:
            raise ValueError('Require the terminal H/Na sample to be excluded')
        prior=dict(ref=old['ref'],pin=old['result']['scan_bindings_sha256'],bindings=predecessor.BINDINGS)
        output, refs=FREEZE_SEAL,[old['ref']]
        methods+=(getsource(predecessor.stable).replace('def stable(', 'def previous_stable('),stable,
                  predecessor.official_train,census.neutral_agreement,predecessor.selected_scans,
                  cohort.generic_cores,scan_metadata,freeze)
        out_source=f'freeze(Path("/kaggle/working"),{prior!r})'
    elif role=='rank':
        f=read_receipt('freeze')
        output, refs=RANK_SEAL,[f['ref']]
        cache=json.loads((REFS/'075-e18057-c34-query-cache-2026-11-28.json').read_bytes())
        provenance={k:cache['seal']['source'][k] for k in ('checkpoints','ordered_bits_sha256',
                                                        'fold_ordered_bits_sha256','runtime_source_sha256')}
        provenance.update(assets=common['ASSETS']+'/9',fold='dmitriigluzdov/casmi26-fold-safe-fpnet/5',
                          pool_meta_sha256=common['ASSET_HASHES']['pool_meta.parquet'])
        datasets.extend((provenance['assets'],provenance['fold']))
        runner=prediction.production_c34_source(author,REFS).encode()
        compile(runner,'uniq_native.py','exec')
        payload=common['pack'](runner)
        methods+=(custody.model_inputs,rank)
        out_source=f'''with tempfile.TemporaryDirectory(prefix='train-native-c34-') as scratch:
    payload, pin = {payload!r}
    raw = zlib.decompress(base64.b64decode(payload))
    if sha256(raw).hexdigest() != pin:
        raise ValueError('Released C34 predictor differs')
    Path(scratch,'uniq_native.py').write_bytes(raw)
    sys.path.insert(0,scratch)
    rank(Path('/kaggle/working'),{f!r},{provenance!r})'''
    else:
        pins={role:read_receipt(role) for role in ('freeze','rank')}
        output, refs=GRADE_SEAL,[pin['ref'] for pin in pins.values()]
        methods+=(stable,predecessor.official_train,scoring.summarize,grade)
        out_source=f'grade(Path("/kaggle/working"),{pins!r})'
    body='\n\n'.join((
        'import base64,json,os,subprocess,sys,tempfile,zlib\nfrom collections import Counter\n'
        'from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input")\nos.environ["OPENBLAS_NUM_THREADS"]="4"\nos.environ["OMP_NUM_THREADS"]="4"',
        common['METRIC_BOOTSTRAP'],'\n'.join(f'{k}={globals()[k]!r}' for k in constants),
        *(f if isinstance(f,str) else getsource(f) for f in methods),out_source,''
    )).encode()
    slug=f'{BASE}-{role}'
    compile(body,slug,'exec')
    meta=dict(id=f'{OWNER}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=common['IMAGE'],
              competition_sources=competition,dataset_sources=datasets,kernel_sources=refs)
    raw=(json.dumps(meta,indent=2)+'\n').encode()
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_bytes(body)
    (out/'kernel-metadata.json').write_bytes(raw)
    return dict(ref=f'{OWNER}/{slug}/{version}',observer_output=output,runtime_sha256=sha256(body).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(),status='PACKAGED',device='CPU',private=True,
                internet=False,competition_submission=False,labels_mounted=role!='rank',mounts=refs)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role',choices=('freeze','rank','grade'))
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--author',type=Path)
    cli.add_argument('--version',type=int,default=1)
    args=cli.parse_args()
    if args.role=='rank' and not args.author:
        cli.error('rank requires the exact author notebook')
    print(json.dumps(package(**vars(args))))
