"""Measure the published UNIQ fingerprint fallback on anonymous RIKEN main-pool rankings."""

import argparse
import ast
import json
from hashlib import sha256
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-riken-fp-uniq'
OWNER = 'jiyujia'
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
RIKEN_REF = 'jiyujia/enveda-075-riken-cross-source-library/1'
RIKEN_FILE = 'riken_replication_blind.json'
RIKEN_PIN = '2d02a5629af2149b89bff947e4e65b1513aaa6d7f317aa8907ecf6959e6c7484'
TRAIN_PIN = '9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98'
AUTHOR_PIN = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
QUERY_FILE = 'riken_fp_uniq_queries.parquet'
QUERY_SEAL = 'riken_fp_uniq_query_seal.json'
PREDICTIONS = 'riken_fp_uniq_predictions.json'
PREDICTION_SEAL = 'riken_fp_uniq_prediction_seal.json'
RESULT = 'riken_fp_uniq_result.json'
ROWS = 'riken_fp_uniq_rows.csv'
GROUPS = 'riken_fp_uniq_groups.csv'
COHORT_SIZE = 619
SCAN_COUNT = 2293
COLUMNS = ('molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev',
           'ms2_mzs', 'ms2_normalized_intensities')


def digest(path):
    from hashlib import file_digest

    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def mounted(name, scope=None):
    path, = (p for p in inputs.rglob(name) if scope is None or scope.lower() in {s.lower() for s in p.parts})
    return path


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Frozen artifact differs: {path.name}')
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    return digest(path)


def roster(expected):
    from rdkit import RDLogger, rdBase
    import riken_cohort as cohort

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The measured cohort needs the original metric chemistry')
    RDLogger.DisableLog('rdApp.*')
    train = checked(mounted('train.parquet', COMPETITION), TRAIN_PIN)
    historical = json.loads(checked(mounted(RIKEN_FILE, RIKEN_REF.split('/')[1]), RIKEN_PIN).read_bytes())
    grouped, labels, scaffolds, family, observed = cohort.replication_queries(train)
    if (len(grouped), sum(map(len, grouped.values())), family) != (COHORT_SIZE, SCAN_COUNT, expected['family']):
        raise ValueError('Unexpected spectrum count or acquisition family')
    for key in ('distinct_scans', 'sampled_raw_ids', 'usable_identities', 'query_scans_before_cap',
                'primary_excluded_id_count', 'primary_excluded_generic_scaffolds', 'deduplication'):
        if observed[key] != expected['availability'][key]:
            raise ValueError(f'Frozen RIKEN spectrum selection changed: {key}')
    if grouped.keys() != historical.keys() or labels.keys() != grouped.keys() or scaffolds.keys() != grouped.keys():
        raise ValueError('The original RIKEN blind query IDs and reconstructed spectra differ')
    return grouped, labels, scaffolds, observed


def query_rows(grouped):
    import math

    for mid in sorted(grouped):
        for adduct, precursor, spectrum in grouped[mid]:
            masses, intensities, energy = spectrum[5]
            physical = [(float(m), float(i)) for m, i in zip(masses, intensities, strict=True)
                        if m is not None and i is not None and math.isfinite(m) and math.isfinite(i) and m > 0 and i > 0]
            energies = energy if isinstance(energy, (list, tuple)) else [energy]
            energies = [float(v) for v in energies if isinstance(v, (float, int)) and math.isfinite(v)]
            if adduct not in ('[M+H]+', '[M-H]-') or not math.isfinite(precursor) or precursor <= 0:
                raise ValueError('Reconstructed spectrum outside the original eligible adducts')
            yield dict(zip(COLUMNS, (mid, precursor, adduct, 'positive' if adduct == '[M+H]+' else 'negative',
                                     energies, [m for m, _ in physical], [i for _, i in physical]), strict=True))


def freeze(out, expected):
    import pyarrow as pa
    import pyarrow.parquet as pq

    grouped, _, _, observed = roster(expected)
    rows = list(query_rows(grouped))
    schema = pa.schema([(k, pa.float64() if k == 'precursor_mz' else
                         pa.list_(pa.float64()) if k in COLUMNS[4:] else pa.string()) for k in COLUMNS])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / QUERY_FILE)
    write_json(out / QUERY_SEAL, dict(status='sealed', cohort_ref=RIKEN_REF, cohort_sha256=RIKEN_PIN,
                                     train_sha256=TRAIN_PIN, cases=len(grouped), spectra=len(rows),
                                     energy_known=sum(bool(r['collision_energy_ev']) for r in rows),
                                     columns=list(COLUMNS), query_sha256=digest(out / QUERY_FILE),
                                     family=expected['family'], availability=observed))


def model_inputs(provenance):
    import numpy as np
    import pandas as pd
    import torch

    scope = provenance['assets'].split('/')[1]
    model_root = mounted('fpnet_0.pt', 'casmi26-v3-models').parent
    if scope not in model_root.parts:
        raise ValueError('Model must come from the attributed pinned asset')
    pool_path = checked(mounted('pool_meta.parquet', scope), provenance['pool_meta_sha256'])
    pool_root = pool_path.parent
    feature_path = pool_root / 'pool_fp.npy'
    fp = np.load(feature_path, mmap_mode='r', allow_pickle=False)
    bits_path = checked(pool_root / 'fp_bits.npy', provenance['ordered_bits_sha256'])
    bits = np.load(bits_path, allow_pickle=False)
    fold = checked(mounted('fpnet_fold0.pt', provenance['fold'].split('/')[1]), provenance['checkpoints']['fpnet_fold0.pt'])
    checked(fold.with_name('fp_bits.npy'), provenance['fold_ordered_bits_sha256'])
    native = [checked(model_root / name, provenance['checkpoints'][name]) for name in ('fpnet_0.pt', 'fpnet_1.pt')]
    for name, pin in provenance['runtime_source_sha256'].items():
        checked(model_root / 'code' / 'casmi' / name, pin)
    sys.path.insert(0, str(model_root / 'code'))
    from casmi import chem, fpnet

    torch.set_num_threads(4)
    bank = fpnet.ModelBank([str(p) for p in [*native, fold]], device='cpu')
    pool = pd.read_parquet(pool_path, columns=['smiles', 'mass', 'key'])
    if (bits.shape != (10226,) or not np.array_equal(np.load(fold.with_name('fp_bits.npy'), allow_pickle=False), bits)
            or len(np.unique(bits)) != len(bits) or bits.min() < 0 or bits.max() >= chem.FP_RAW_BITS
            or bank.nbits != len(bits) or fp.shape != (len(pool), (len(bits) + 7) // 8) or fp.dtype != np.uint8):
        raise ValueError('Pool fingerprints and frozen models disagree')
    mass = pool.mass.to_numpy(dtype=np.float64)
    if not np.isfinite(mass).all() or np.any(mass[1:] < mass[:-1]):
        raise ValueError('Main pool source masses must be sorted')
    return chem, bank, pool, mass, fp, len(bits), pool_root, digest(feature_path)


def rank(out, query_ref, query_pin, provenance):
    from collections import defaultdict
    import numpy as np
    import pandas as pd
    from rdkit import rdBase
    from tempfile import TemporaryDirectory
    from time import monotonic
    import uniq_native
    from uniq_policy import _uniq_keys, uniq_resolve

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected competition metric version')
    seal_path = checked(mounted(QUERY_SEAL, query_ref.split('/')[1]), query_pin)
    query_seal = json.loads(seal_path.read_bytes())
    query = checked(seal_path.with_name(QUERY_FILE), query_seal['query_sha256'])
    table = pd.read_parquet(query)
    if (list(table.columns) != list(COLUMNS) or len(table) != SCAN_COUNT or table.molecule_id.nunique() != COHORT_SIZE
            or query_seal['cohort_sha256'] != RIKEN_PIN or query_seal['status'] != 'sealed'):
        raise ValueError('Unexpected anonymous query artifact')
    chem, bank, pool, masses, features, width, pool_root, feature_pin = model_inputs(provenance)
    lists, nearby, top_pool_scores = {}, {}, {}
    for mid, group in table.groupby('molecule_id', sort=False):
        neutral = chem.neutral_mass(group.precursor_mz.to_numpy(dtype=np.float64), group.adduct.to_numpy())
        finite = neutral[np.isfinite(neutral)]
        if not len(finite):
            raise ValueError('Original mass model produced no usable neutral precursor')
        center = float(np.median(finite))
        lower = int(np.searchsorted(masses, center * (1. - 1e-5), 'left'))
        upper = int(np.searchsorted(masses, center * (1. + 1e-5), 'right'))
        nearby[mid] = upper - lower
        if lower == upper:
            lists[mid] = []
            continue
        views = [dict(mz=np.asarray(r.ms2_mzs), it=np.asarray(r.ms2_normalized_intensities), prec=float(r.precursor_mz),
                      adduct=r.adduct, mode=1 if r.ionization_mode == 'positive' else -1,
                      ce=float(np.mean(r.collision_energy_ev)) if len(r.collision_energy_ev) else np.nan,
                      ce_n=max(1, len(r.collision_energy_ev))) for r in group.itertuples(index=False)]
        vector = uniq_native.molecule_logits(bank, views[:16])
        if vector.shape != (width,) or not np.isfinite(vector).all():
            raise ValueError('Author spectrum preprocessing produced malformed logits')
        indices = np.arange(lower, upper)
        values = np.concatenate([np.unpackbits(features[i:min(i + 4096, upper)], axis=1)[:, :width].astype(np.float32) @ vector
                                 for i in range(lower, upper, 4096)])
        if not np.isfinite(values).all():
            raise ValueError('Original fingerprint score contains non-finite values')
        order = np.lexsort((indices, -values))
        seen, answers = set(), []
        for i in order:
            row = pool.iloc[lower + int(i)]
            if not row['key'] or not row['smiles'] or row['key'] in seen:
                continue
            seen.add(row['key'])
            answers.append(row['smiles'])
            if len(answers) == 25:
                break
        lists[mid] = answers
        top_pool_scores[mid] = float(values[order[0]])
    del bank
    keys = _uniq_keys(lists)
    claims = defaultdict(list)
    for q, candidates in keys.items():
        if candidates and candidates[0]:
            claims[candidates[0]].append(q)
    claims = {k: sorted(m) for k, m in sorted(claims.items()) if len(m) > 1}
    involved = sorted({mid for members in claims.values() for mid in members})
    fp_diag = {}
    with TemporaryDirectory(prefix='riken-uniq-gap-') as name:
        scratch = Path(name)
        request = {q: lists[q][:3] for q in involved}
        fp_key = {}
        if request:
            write_json(scratch / 'request.json', request)
            write_json(scratch / 'lists.json', lists)
            model_root = mounted('fpnet_0.pt', 'casmi26-v3-models').parent
            fold = mounted('fpnet_fold0.pt', provenance['fold'].split('/')[1])
            subprocess.run([sys.executable, uniq_native.__file__,
                            str(model_root / 'code'), str(model_root), str(fold), str(pool_root), str(query),
                            str(scratch / 'request.json'), str(scratch / 'lists.json'), str(scratch / 'gap.json')],
                           check=True, timeout=1800)
            raw = json.loads((scratch / 'gap.json').read_bytes())
            fp_diag = raw['diag']
            for mid, scores in raw['evidence'].items():
                for index, smile in enumerate(request[mid]):
                    if smile in scores and keys[mid][index] is not None:
                        fp_key[mid, keys[mid][index]] = float(scores[smile])

    def fp_evidence(q, key):
        return fp_key.get((q, key))

    edited, audit = uniq_resolve(lists, keys, lambda *_: None, fp_evidence=fp_evidence)
    if (audit['duplicate_structures'], audit['duplicate_claimants'], audit['with_references']) != (len(claims), len(involved), 0):
        raise ValueError('Released UNIQ grouping does not match the frozen open-pool first choices')
    if any(sorted(edited[q]) != sorted(lists[q]) for q in lists) or audit['sunk']:
        raise ValueError('Fallback altered a candidate set or invoked library sinking')
    cases = {}
    for key, members in claims.items():
        values = {mid: fp_evidence(mid, key) for mid in members}
        owner = None if any(v is None for v in values.values()) else max(members, key=lambda mid: (values[mid], mid))
        cases[key] = dict(claimants=values, owner=owner, representative=lists[members[0]][0])
    pred_pin = write_json(out / PREDICTIONS, dict(stock=lists, fallback=edited, duplicate_groups=cases,
                                                 pool_window=nearby, top_pool_scores=top_pool_scores))
    write_json(out / PREDICTION_SEAL, dict(status='sealed', source=query_ref, query_seal_sha256=query_pin,
                                          query_sha256=query_seal['query_sha256'], prediction_sha256=pred_pin, audit=audit,
                                          pool_fingerprints_sha256=feature_pin, cases=len(lists), spectra=len(table),
                                          fp_runner=fp_diag, seconds=monotonic() - started, provenance=provenance,
                                          scope='Original UNIQ fallback, with references disabled, after standalone native A/B/Fold0 raw fingerprint main-pool ranking in measured ±10 ppm windows. No parent ranking or reference spectra used.'))


def grade(out, prediction_ref, prediction_pin, query_ref, query_pin, expected):
    import csv
    from collections import defaultdict
    import numpy as np
    import pyarrow.parquet as pq

    grouped, labels, scaffolds, observed = roster(expected)
    query_path = checked(mounted(QUERY_SEAL, query_ref.split('/')[1]), query_pin)
    query_seal = json.loads(query_path.read_bytes())
    rows = pq.read_table(checked(query_path.with_name(QUERY_FILE), query_seal['query_sha256'])).to_pylist()
    if rows != list(query_rows(grouped)):
        raise ValueError('Independently reconstructed truth roster and measured spectra do not match the frozen blind input')
    path = checked(mounted(PREDICTION_SEAL, prediction_ref.split('/')[1]), prediction_pin)
    seal = json.loads(path.read_bytes())
    if (seal['status'] != 'sealed' or seal['cases'] != COHORT_SIZE or seal['query_seal_sha256'] != query_pin
            or seal['query_sha256'] != query_seal['query_sha256']):
        raise ValueError('Wrong sealed prediction')
    prediction = json.loads(checked(path.with_name(PREDICTIONS), seal['prediction_sha256']).read_bytes())
    stock, fallback = prediction['stock'], prediction['fallback']
    if stock.keys() != labels.keys() or fallback.keys() != labels.keys():
        raise ValueError('Incomplete independently scored cohort')
    from riken_cohort import describe

    def identity(smiles):
        data = describe(smiles)
        return data[0] if data else None

    groups, involved = [], set()
    for name, row in prediction['duplicate_groups'].items():
        members, owner = row['claimants'], row['owner']
        involved.update(members)
        correct = sorted(q for q in members if identity(stock[q][0]) == labels[q][0])
        groups.append(dict(group=sha256(name.encode()).hexdigest(), claimants=len(members), available_truth=len(correct), decided=owner is not None,
                           owner_correct=owner in correct, same_official_head=len({identity(stock[q][0]) for q in members}) == 1))
    by_query = []
    for q in sorted(labels):
        truth = labels[q][0]
        old = next((i for i, s in enumerate(stock[q], 1) if identity(s) == truth), 0)
        new = next((i for i, s in enumerate(fallback[q], 1) if identity(s) == truth), 0)
        by_query.append(dict(molecule_id=q, scaffold=sha256(scaffolds[q].encode()).hexdigest(),
                             stock=old, fallback=new, initial_duplicate=q in involved,
                             changed=stock[q] != fallback[q], window=prediction['pool_window'][q]))

    def summarize(records):
        if not records:
            return dict(cases=0)
        rr = lambda k: 1. / k if k else 0.
        a, b = ([r[k] for r in records] for k in ('stock', 'fallback'))
        delta = [rr(y) - rr(x) for x, y in zip(a, b, strict=True)]
        clusters = defaultdict(list)
        for r, x in zip(records, delta, strict=True):
            clusters[r['scaffold']].append(x)
        bins = list(clusters.values())
        random = np.random.default_rng(20261128).integers(0, len(bins), (4000, len(bins)))
        boot = np.asarray([sum(v) for v in bins])[random].sum(1) / np.asarray([len(v) for v in bins])[random].sum(1)
        return dict(cases=len(records), scaffold_groups=len(bins), stock_mrr25=sum(map(rr, a)) / len(a),
                    fallback_mrr25=sum(map(rr, b)) / len(b), delta_mrr25=sum(delta) / len(delta),
                    paired_scaffold_ci95=np.quantile(boot, [.025, .975]).tolist(),
                    cutoffs={k: dict(gained=sum(0 < y <= k and not 0 < x <= k for x, y in zip(a, b, strict=True)),
                                     lost=sum(0 < x <= k and not 0 < y <= k for x, y in zip(a, b, strict=True)))
                             for k in (1, 5, 25)})

    def emit_table(filename, records, empty_header):
        file = out / filename
        with file.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]) if records else empty_header, lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
        return digest(file)

    rows_pin = emit_table(ROWS, by_query, [])
    group_pin = emit_table(GROUPS, groups, ['group', 'claimants', 'available_truth', 'decided', 'owner_correct', 'same_official_head'])
    write_json(out / RESULT, dict(status='scored', prediction_seal_sha256=prediction_pin, rows_sha256=rows_pin,
                                  groups_sha256=group_pin, all=summarize(by_query),
                                  initial_conflicts=summarize([r for r in by_query if r['initial_duplicate']]),
                                  changed=summarize([r for r in by_query if r['changed']]),
                                  duplicate_groups=len(groups), decided_groups=sum(r['decided'] for r in groups),
                                  decided_unique_truth=sum(r['decided'] and r['available_truth'] == 1 for r in groups),
                                  owners_correct=sum(r['owner_correct'] for r in groups),
                                  owners_correct_unique_truth=sum(r['owner_correct'] and r['available_truth'] == 1 for r in groups),
                                  full_scope='One RIKEN FT acquisition cohort, scaffold-disjoint from the historical NP234 example cohort. Spectra drawn from competition training, frozen FPNet pretraining exposure unresolved. Main-pool first choices only; no 0.511 end-to-end transfer or leader score.'))


def build(out, stage, query_ref=None, query_pin=None, prediction_ref=None, prediction_pin=None):
    from base64 import b64decode
    from inspect import getsource
    import re

    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    cache = json.loads((REFS / '075-e18057-c34-query-cache-2026-11-28.json').read_bytes())
    historical = json.loads((REFS / '075-riken-library-replication-2026-11-28.json').read_bytes())
    if historical['kernel'] != RIKEN_REF or historical['result']['blind_sha256'] != RIKEN_PIN:
        raise ValueError('Unexpected historical RIKEN roster')
    expected = dict(family=historical['result']['query_instrument'], availability=historical['result']['availability'])
    provenance = {k: cache['seal']['source'][k] for k in ('checkpoints', 'ordered_bits_sha256', 'fold_ordered_bits_sha256',
                                                        'runtime_source_sha256')}
    provenance.update(assets=common['ASSETS'] + '/9', fold='dmitriigluzdov/casmi26-fold-safe-fpnet',
                      pool_meta_sha256=common['ASSET_HASHES']['pool_meta.parquet'])
    for ref, pin in ([(query_ref, query_pin)] if stage != 'freeze' else []) + (
            [(prediction_ref, prediction_pin)] if stage == 'grade' else []):
        if not re.fullmatch(r'jiyujia/[\w-]+/[1-9]\d*', ref or '') or not re.fullmatch(r'[a-f0-9]{64}', pin or ''):
            raise ValueError('Each independent stage needs an exact version and seal')
    payload = {}
    sources = [RIKEN_REF]
    datasets = [common['WHEEL']]
    competition = [COMPETITION]
    if stage == 'rank':
        author = Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb')
        book = json.loads(checked(author, AUTHOR_PIN).read_bytes())
        text = ''.join(book['cells'][20]['source'])
        tree = ast.parse(text)
        names = {'_UNIQ_TAU_OWN', '_UNIQ_DELTA', '_UNIQ_SINK', '_UNIQ_TAU_SINK', '_UNIQ_DELTA_SINK',
                 '_UNIQ_ROUNDS', '_UNIQ_DELTA_FP', '_uniq_keys', 'uniq_resolve'}
        nodes = {getattr(n, 'name', None) or getattr(n.targets[0], 'id', None): n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.Assign))}
        if not names <= nodes.keys() or ast.literal_eval(nodes['_UNIQ_DELTA_FP'].value) != 0.:
            raise ValueError('Released author UNIQ parameters changed')
        payload['uniq_policy.py'] = '\n\n'.join(ast.get_source_segment(text, n) for k, n in nodes.items() if k in names).encode()
        native = ast.literal_eval(nodes['_UNIQ_FP_RUNNER'].value)
        payload['uniq_native.py'] = native.encode()
        sources = [query_ref]
        datasets += [provenance['assets'], provenance['fold']]
        competition = []
        worker = (digest, mounted, checked, write_json, model_inputs, rank)
        call = f'rank(out,{query_ref!r},{query_pin!r},{provenance!r})'
    else:
        raw = (HERE / 'run.py').read_text().split('if __name__', 1)[0]
        replication = (HERE / 'replicate.py').read_text().split('def replication_main', 1)[0]
        literal = "'collision_energy_orig','collision_energy_orig_units']"
        if replication.count(literal) != 1:
            raise ValueError('Expected stable RIKEN measured-energy columns')
        replication = replication.replace(literal, "'collision_energy_orig','collision_energy_orig_units','collision_energy_ev']")
        exact = 'grouped[qid].append((row[\'adduct\'],float(row[\'precursor_mz\']),spectrum,energy))'
        if replication.count(exact) != 1:
            raise ValueError('Expected stable RIKEN selection order')
        replication = replication.replace(exact, """# Attach the preserved, uninterpreted model input only after the original filters.
            spectrum = (*spectrum, (row['ms2_mzs'], row['ms2_normalized_intensities'], row['collision_energy_ev']))
            """ + exact)
        payload['riken_cohort.py'] = (raw + '\n' + replication).encode()
        if stage == 'freeze':
            worker = (digest, mounted, checked, write_json, roster, query_rows, freeze)
            call = f'freeze(out,{expected!r})'
        else:
            sources += [query_ref, prediction_ref]
            worker = (digest, mounted, checked, write_json, roster, query_rows, grade)
            call = f'grade(out,{prediction_ref!r},{prediction_pin!r},{query_ref!r},{query_pin!r},{expected!r})'
    for name, source in payload.items():
        compile(source, name, 'exec')
    packed = {name: common['pack'](source) for name, source in payload.items()}
    constants = ('RIKEN_REF', 'RIKEN_FILE', 'RIKEN_PIN', 'TRAIN_PIN', 'COMPETITION', 'QUERY_FILE', 'QUERY_SEAL',
                 'PREDICTIONS', 'PREDICTION_SEAL', 'RESULT', 'ROWS', 'GROUPS', 'COLUMNS', 'COHORT_SIZE', 'SCAN_COUNT')
    code = '\n\n'.join([
        """import base64,json,os,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'""",
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={globals()[name]!r}' for name in constants), *(getsource(f) for f in worker),
        f"""with tempfile.TemporaryDirectory(prefix='riken-fp-uniq-') as directory:
    for name,(blob,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin: raise ValueError(name)
        Path(directory,name).write_bytes(raw)
    sys.path.insert(0,directory)
    {call}
""",
    ])
    slug = SLUG + '-' + stage
    compile(code, slug, 'exec')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.py').write_text(code)
    meta = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'],
                competition_sources=competition, dataset_sources=datasets, kernel_sources=sources)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return sha256(code.encode()).hexdigest()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('freeze', 'rank', 'grade'))
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--query-ref')
    ap.add_argument('--query-pin')
    ap.add_argument('--prediction-ref')
    ap.add_argument('--prediction-pin')
    print(build(**vars(ap.parse_args())))
