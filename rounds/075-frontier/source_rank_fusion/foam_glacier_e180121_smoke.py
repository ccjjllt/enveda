"""Seal or independently grade a paired, bounded FOAM-operator GA with public GLACIER."""

import argparse
import ast
from hashlib import sha1, sha256
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
OWNER = 'jiyujia'
SLUG = 'enveda-075-foam-glacier-e180-smoke'
STEM = 'foam_glacier_e180121_smoke'
BLIND = f'{OWNER}/enveda-075-e180-full-blind-input/1'
STOCK = f'{OWNER}/enveda-075-e180121-pubchem-v2/1'
LABELS = f'{OWNER}/enveda-075-e180121-catalog-pool-score/1'
MANIFEST = 'b1cba573bce9b7420ff0c888f245f5f5462aa24aff752789233c231a305211e4'
QUERY = '6fe782c57481b6fea95d1197da05ce4968c393881e3d962bcf8cdaed09b3bf7b'
STOCK_SEAL = 'a7ef82615b171584049a467be95b8b5309323681557d00b0bb24e6b668e82112'
C41 = '7fc3f74d2f88c9952e11b931ef6624e3fd51c374203d1828b691bed94e1a39c7'
LABEL_SEAL = '5bc8d3f093d28f8dd2bb24e0a545c83b081f3ab5301417d00177c2d28e17c16e'
LABEL_DATA = '10f64f7caaefc607e13644cb566c803adf31f6fa7e48db36a6cde78c382686e6'
GLACIER = 'ahmedberatozer/casmi26-glacier/1'
WHEELS = 'ahmedberatozer/casmi26-iceberg/1'
GL_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
RUNNER = '5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca'
WEIGHTS = '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'
AUTHOR = 'f3ed69b11642c01be0301dd2cfcba5cb3ee8c793'
AUTHOR_BLOBS = {
    'crossover.py': 'eb1fc74ed3c9ab1424447204c8394b768ff92035',
    'mutate.py': 'c985af09105fe964fcfa9879db119180abe23d58',
    'LICENSE': 'afdadba9c248c4c1a3cef2107b0ee474b5393ff7',
}
CASES, SCANS, PAIRED, SMOKE = 121, 299, 112, 24
MAX_SEEDS, NEW_PER_ROUND, ROUNDS, ATTEMPTS, ELITE, KEEP = 24, 24, 2, 128, 8, 20
MATCH_DA, PROTON, PPM = 10., 1.007276466621, 10.
ION, INSTRUMENT = '[M+H]+', 'QTOF'
ENERGY_COUNTS = {20.: 65, 40.: 120, 60.: 114}
ARMS = ('real', 'wrong')
POLICY = (
    'Twenty-four fixed anonymous E180121 queries by salted SHA-256 order among the original 112 paired queries. '
    'For both arms the first neutral C34 formula, original C41 seed order, recipient precursor, recorded eV '
    'nearest 40 and QTOF model token are identical. The wrong arm uses only the aligned measured donor fragment '
    'arrays selected by the prior adduct/eV-multiset/10 Da pairing. Keep the same number of actual GLACIER '
    'conditions in each paired round, with the same random draw stream and candidate caps. Use only the '
    'pinned MIT FOAM operators: one in four attempts mutates a selected parent, otherwise two-parent crossover '
    'then original 20% mutation; the eight top GLACIER-ranked candidates are used as parents. The custom '
    'bounded optimizer neither loads FOAM weights nor reproduces author population selection. Report exact '
    'official identity coverage, standalone ranks and a 25-item comparator keeping at least the original first '
    '20 and excluding all stock identities from supplementation. No holdout labels enter optimization.'
)


def stable(mid, suffix):
    return sha256(f'foam-glacier-smoke/v1/{mid}/{suffix}'.encode()).hexdigest()


def open_panel():
    groups = read_scans()
    donors = matching_donors(groups)
    path = mounted(STOCK.split('/')[1], 'e180121_pubchem_mist_seal.json')
    seal = checked(path, STOCK_SEAL)
    cases = checked(path.with_name('e180121_pubchem_mist_predictions.json'), seal['prediction_sha256'])
    if (seal['status'] != 'sealed' or seal['stage'] != 'mist' or seal['cases'] != CASES
            or seal['query_sha256'] != QUERY or seal['c41_sha256'] != C41 or seal['budget'] != 25
            or cases.keys() != groups.keys() or len(donors) != PAIRED):
        raise ValueError('C41 and measured paired acquisitions must be the frozen E180121 versions')
    selected = set(sorted(donors, key=lambda mid: stable(mid, 'roster'))[:SMOKE])
    return groups, donors, cases, selected


def valid_graph(mol, formula, precursor):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    if (mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol)
            or any(a.GetAtomicNum() == 0 or a.GetIsotope() for a in mol.GetAtoms())):
        return None
    if CalcMolFormula(mol) != formula or abs(CalcExactMolWt(mol) + PROTON - precursor) > PPM * precursor * 1e-6:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def propose(operators, parents, excluded, formula, precursor, seed, model):
    from rdkit import Chem

    crossover, mutate = operators
    crossover.clear_crossover_cache()
    random.seed(seed)
    np.random.seed(seed)
    mols = [Chem.MolFromSmiles(s) for s in parents]
    found = {}
    for step in range(ATTEMPTS if mols else 0):
        try:
            if step % 4 == 0 or len(mols) < 2:
                child = mutate.mutate(Chem.Mol(random.choice(mols)), 1.)
            else:
                a, b = random.sample(mols, 2)
                child = crossover.crossover(Chem.Mol(a), Chem.Mol(b))
                if child is not None:
                    child = mutate.mutate(child, .2)
            smile = valid_graph(child, formula, precursor)
        except (ValueError, RuntimeError, OverflowError):
            continue
        if smile and smile not in excluded and smile not in found and model.smiles_ok(smile)[0]:
            found[smile] = None
            if len(found) == NEW_PER_ROUND:
                break
    return list(found)


def forward_scores(gl, predictor, scan, paired, names, energy):
    if not names:
        return {arm: {} for arm in ARMS}
    jobs = {(s, ION, INSTRUMENT, energy) for s in names}
    predicted = prediction_jobs(gl, predictor, jobs)
    if predicted.keys() != jobs:
        raise ValueError('GLACIER did not attempt the sealed chemistry roster')
    precursor = scan['precursor_mz']
    queries = {arm: clean_peaks(row['ms2_mzs'], row['ms2_normalized_intensities'], precursor)
               for arm, row in zip(ARMS, (scan, paired), strict=True)}
    out = {arm: {s: None for s in names} for arm in ARMS}
    for key, peaks in predicted.items():
        if peaks is None:
            continue
        simulated = clean_peaks(*peaks, precursor)
        if not len(simulated[0]):
            continue
        for arm, query in queries.items():
            if len(query[0]) >= 4:
                out[arm][key[0]] = cosine(query, simulated)
    return out


def finite_order(scores):
    return sorted((s for s, x in scores.items() if x is not None), key=lambda s: (-scores[s], s))


def predict(tmp, out):
    if any(inputs.rglob('e180121_score_only_labels.json')):
        raise ValueError('The optimization stage must not mount the independent labels')
    scans, donors, stock, selected = open_panel()
    gl, predictor, runtime, torch_version = load_model(tmp)
    import crossover
    import mutate
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog('rdApp.*')
    if gl.instr_token({'instrument': 'timsTOF'}) != INSTRUMENT:
        raise ValueError('The verified GLACIER instrument mapping changed')
    results = {}
    started = monotonic()
    for mid in sorted(selected):
        case, donor = stock[mid], donors[mid]
        ordinal, scan = next((i, r) for i, r in enumerate(scans[mid]) if r['spectrum_id'] == case['spectrum_id'])
        wrong = scans[donor['id']][ordinal]
        energy = float(case['recorded_single_ev'])
        if scan['collision_energy_ev'] != [energy] or wrong['collision_energy_ev'] != [energy]:
            raise ValueError('The aligned donor and the sealed recipient energy differ')
        all_stock_graphs = {Chem.MolToSmiles(mol, isomericSmiles=False) for s in case['c41']
                            if (mol := Chem.MolFromSmiles(s)) is not None}
        seed_map = {}
        formula = case['formula']
        for position in case['positions']:
            smile = case['c41'][position]
            graph = valid_graph(Chem.MolFromSmiles(smile), formula, scan['precursor_mz'])
            if graph and gl.smiles_ok(graph)[0]:
                seed_map.setdefault(graph, None)
        seeds = list(seed_map)[:MAX_SEEDS]
        scores = forward_scores(gl, predictor, scan, wrong, seeds, energy)
        seen = {a: set(all_stock_graphs) for a in ARMS}
        new = {a: {} for a in ARMS}
        batches = []
        for step in range(ROUNDS):
            seed = int(stable(mid, step)[:8], 16)
            pool = {a: propose((crossover, mutate), finite_order(scores[a])[:ELITE], seen[a], formula,
                               scan['precursor_mz'], seed, gl) for a in ARMS}
            budget = min(map(len, pool.values()))
            used = {a: pool[a][:budget] for a in ARMS}
            predictions = forward_scores(gl, predictor, scan, wrong, sorted(set().union(*used.values())), energy)
            for arm in ARMS:
                accepted = {s: predictions[arm][s] for s in used[arm]}
                scores[arm].update(accepted)
                new[arm].update(accepted)
                seen[arm].update(used[arm])
            batches.append(dict(proposed={a: len(pool[a]) for a in ARMS}, calls_per_arm=budget,
                                unique_forward_conditions=len(set().union(*used.values())),
                                finite={a: sum(predictions[a][s] is not None for s in used[a]) for a in ARMS}))
        results[mid] = dict(formula=formula, spectrum_id=scan['spectrum_id'], donor=donor,
                            donor_spectrum_id=wrong['spectrum_id'], precursor_mz=scan['precursor_mz'],
                            energy=energy, seeds=seeds, rounds=batches,
                            ranked={a: [[s, new[a][s]] for s in finite_order(new[a])] for a in ARMS})
    payload = emit(out / (STEM + '_predictions.json'), results)
    emit(out / (STEM + '_seal.json'), dict(status='sealed', labels_exported=False, competition_submission=False,
         cohort=CASES, requested=SMOKE, scans=SCANS, paired=PAIRED, stock_seal_sha256=STOCK_SEAL, query_sha256=QUERY,
         selected_sha256=sha256('\n'.join(sorted(results)).encode()).hexdigest(), predictions_sha256=payload,
         author_commit=AUTHOR, author_git_blobs=AUTHOR_BLOBS, model_ref=GLACIER, runner_sha256=RUNNER,
         weights_sha256=WEIGHTS, rdkit=runtime, torch=torch_version, policy=POLICY,
         matched_per_arm=sum(len(x['seeds']) + sum(t['calls_per_arm'] for t in x['rounds']) for x in results.values()),
         elapsed_s=round(monotonic()-started,3)))
    print(json.dumps(dict(queries=len(results), model=GLACIER, elapsed_s=round(monotonic()-started,3))), flush=True)


def grade(out, pin, version):
    from rdkit import Chem

    marker = mounted(SLUG, STEM + '_seal.json')
    sealed = checked(marker, pin)
    cases = checked(marker.with_name(STEM + '_predictions.json'), sealed['predictions_sha256'])
    scans, donors, stock, selected = open_panel()
    if (sealed['status'] != 'sealed' or sealed['labels_exported'] is not False or sealed['competition_submission'] is not False
            or sealed['policy'] != POLICY or sealed['author_commit'] != AUTHOR or sealed['author_git_blobs'] != AUTHOR_BLOBS
            or sealed['stock_seal_sha256'] != STOCK_SEAL or sealed['query_sha256'] != QUERY
            or sealed['model_ref'] != GLACIER or sealed['runner_sha256'] != RUNNER or sealed['weights_sha256'] != WEIGHTS
            or sealed['matched_per_arm'] != sum(len(x['seeds']) + sum(t['calls_per_arm'] for t in x['rounds'])
                                                for x in cases.values()) or set(cases) != selected
            or sealed['selected_sha256'] != sha256('\n'.join(sorted(selected)).encode()).hexdigest()):
        raise ValueError('The independent grade differs from the measured phenotype or code lineage')
    label_path = mounted(LABELS.split('/')[1], 'e180121_score_only_labels_seal.json')
    labels_manifest = checked(label_path, LABEL_SEAL)
    labels = checked(label_path.with_name('e180121_score_only_labels.json'), LABEL_DATA)
    if labels.keys() != stock.keys() or labels_manifest['query_sha256'] != QUERY or len(labels) != CASES:
        raise ValueError('Independent labels do not bind the original blind panel')
    identify = identity_function()
    rows = []
    for mid, stock_row in stock.items():
        truth = identify(labels[mid]['smiles'])
        preserved = list(map(identify, stock_row['c41']))
        rank = lambda ordered: ordered.index(truth) + 1 if truth in ordered else 0
        if truth is None or len(preserved) != 25 or None in preserved:
            raise ValueError('Official identity or original 25-slot roster changed')
        row = dict(molecule_id=mid, selected=mid in selected, stock=rank(preserved),
                   scaffold=labels[mid]['generic_scaffold'] or 'acyclic:' + truth[0],
                   donor=None, donor_disjoint_scaffold=False, real=0, wrong=0,
                   real_tail=rank(preserved), wrong_tail=rank(preserved), real_unique=0, wrong_unique=0)
        if mid in cases:
            item = cases[mid]
            ordinal, scan = next((i, r) for i, r in enumerate(scans[mid]) if r['spectrum_id'] == stock_row['spectrum_id'])
            donor = donors[mid]
            if (item['donor'] != donor or item['spectrum_id'] != scan['spectrum_id'] or item['formula'] != stock_row['formula']
                    or item['donor_spectrum_id'] != scans[donor['id']][ordinal]['spectrum_id']
                    or item['precursor_mz'] != scan['precursor_mz'] or item['energy'] != scan['collision_energy_ev'][0]
                    or len(item['rounds']) != ROUNDS or len(item['seeds']) > MAX_SEEDS or set(item['ranked']) != set(ARMS)
                    or identify(labels[donor['id']]['smiles']) == truth):
                raise ValueError('The exact recipient, wrong control or candidate budget changed')
            row['donor'] = donor['id']
            row['donor_disjoint_scaffold'] = not labels[mid]['generic_scaffold'] or (
                labels[mid]['generic_scaffold'] != labels[donor['id']]['generic_scaffold'])
            for batch in item['rounds']:
                n = batch['calls_per_arm']
                if (n != min(batch['proposed'].values()) or not 0 <= n <= NEW_PER_ROUND
                        or not n <= batch['unique_forward_conditions'] <= 2*n or any(not 0 <= c <= n for c in batch['finite'].values())):
                    raise ValueError('Forward budgets must match at each real/wrong round')
            for arm in ARMS:
                arm_rows = item['ranked'][arm]
                if (len(arm_rows) != sum(b['finite'][arm] for b in item['rounds'])
                        or arm_rows != sorted(arm_rows, key=lambda x: (-x[1], x[0]))
                        or any(not isfinite(score) for _,score in arm_rows) or len({s for s,_ in arm_rows}) != len(arm_rows)):
                    raise ValueError('Recorded candidate ranks include invalid or unbudgeted forwards')
                found = {}
                for smile, _ in arm_rows:
                    key = identify(smile)
                    if (key is not None and key not in preserved and valid_graph(Chem.MolFromSmiles(smile),
                            item['formula'], item['precursor_mz'])):
                        found.setdefault(key, None)
                cut = list(found)[:25-KEEP]
                row.update({arm: rank(list(found)), arm+'_unique':len(found),
                            arm+'_tail':rank(preserved[:25-len(cut)] + cut)})
        rows.append(row)
    baseline = sum(1/r['stock'] for r in rows if r['stock']) / CASES
    if sum(bool(r['stock']) for r in rows) != 108 or abs(baseline - .7615172706081796) > 1e-12:
        raise ValueError('Independent score must reproduce the original C41 result')
    groups = {'all': rows, 'paired': [r for r in rows if r['selected']],
              'paired_distinct_scaffold': [r for r in rows if r['donor_disjoint_scaffold']]}
    metrics = {}
    for name, cohort in groups.items():
        metrics[name] = {col: dict(cases=len(cohort), mrr25=fsum(1/r[col] for r in cohort if 0 < r[col] <= 25)/len(cohort),
                                  top25=sum(0 < r[col] <= 25 for r in cohort), exact_any=sum(bool(r[col]) for r in cohort),
                                  gained_top25=sum(0 < r[col] <= 25 and not r['stock'] for r in cohort),
                                  lost_top25=sum(bool(r['stock']) and not 0 < r[col] <= 25 for r in cohort))
                         for col in ('stock','real','wrong','real_tail','wrong_tail')} if cohort else {}
    table = out / (STEM + '_ranks.csv')
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / (STEM + '_result.json'), dict(status='scored', cases=CASES, paired=SMOKE,
         prediction_ref=f'{OWNER}/{SLUG}/{version}', prediction_seal_sha256=pin, labels_sha256=LABEL_DATA,
         stats=metrics, ranks_sha256=digest(table), competition_submission=False))


def bodies(path, *names):
    source = path.read_text()
    nodes = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    return '\n\n'.join(ast.get_source_segment(source, nodes[n]) for n in names)


def build(stage, output, author, seal, version):
    common = run_path(str(FRONTIER / 'virtual_np/build.py'))
    constants = ('OWNER', 'SLUG', 'STEM', 'BLIND', 'STOCK', 'LABELS', 'MANIFEST', 'QUERY', 'STOCK_SEAL', 'C41',
                 'LABEL_SEAL', 'LABEL_DATA', 'GLACIER', 'RUNNER', 'WEIGHTS', 'AUTHOR', 'AUTHOR_BLOBS', 'CASES',
                 'SCANS', 'PAIRED', 'SMOKE', 'MAX_SEEDS', 'NEW_PER_ROUND', 'ROUNDS', 'ATTEMPTS', 'ELITE', 'KEEP',
                 'MATCH_DA', 'PROTON', 'PPM', 'ION', 'INSTRUMENT', 'ENERGY_COUNTS', 'ARMS', 'POLICY')
    formula = FRONTIER / 'formula_fiddle'
    pieces = ['\n'.join(f'{name}={globals()[name]!r}' for name in constants),
              bodies(formula/'catalog_prior.py', 'checked','mounted','digest','emit'),
              bodies(formula/'catalog_e180121_pool.py','blind_query'),
              bodies(HERE/'cr1_e180121.py','read_scans','matching_donors'),
              bodies(Path(__file__),'stable','open_panel','valid_graph')]
    mounts = [BLIND,STOCK]
    files = {}
    if stage == 'predict':
        if author is None:
            raise ValueError('Supply the two byte-exact FOAM operator files and MIT license')
        for n, expected in AUTHOR_BLOBS.items():
            raw = (author/n).read_bytes()
            if sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest() != expected:
                raise ValueError(f'Unexpected exact upstream file {n}')
            if n.endswith('.py'):
                compile(raw,n,'exec')
            files[n] = common['pack'](raw)
        pieces += ['import numpy as np', bodies(formula/'catalog_glacier_rank.py','load_model','clean_peaks','cosine'),
                   bodies(formula/'catalog_np234_glacier.py','prediction_jobs'),
                   bodies(Path(__file__),'propose','forward_scores','finite_order','predict')]
        slug, datasets, image = SLUG, [GLACIER,WHEELS], GL_IMAGE
        invocation = 'predict(tmp,out)'
    else:
        if seal is None or len(seal) != 64 or any(x not in '0123456789abcdef' for x in seal) or version < 1:
            raise ValueError('Independent grading requires a real completed prediction SHA-256 and version')
        pieces += [common['METRIC_BOOTSTRAP'], bodies(FRONTIER/'virtual_np/c39_request_cache.py','identity_function'),
                   bodies(Path(__file__),'grade')]
        slug, datasets, image = SLUG+'-score', [common['WHEEL']+'/1'], common['IMAGE']
        mounts += [f'{OWNER}/{SLUG}/{version}',LABELS]
        invocation = f'grade(out,{seal!r},{version!r})'
    indent_run = """tmp=Path(folder)
for name,(blob,pin) in FILES.items():
    raw=zlib.decompress(base64.b64decode(blob))
    if sha256(raw).hexdigest()!=pin:raise ValueError('Operator bytes changed: '+name)
    (tmp/name).write_bytes(raw)
sys.path.insert(0,folder)
""" + invocation
    runtime = '\n\n'.join(['import base64,csv,json,random,subprocess,sys,tempfile,zlib\n'
                            'from collections import Counter,defaultdict\nfrom functools import lru_cache\n'
                            'from hashlib import sha256\nfrom math import fsum,isfinite\nfrom pathlib import Path\n'
                            'from time import monotonic\ninputs=Path("/kaggle/input");out=Path("/kaggle/working")',
                            *pieces, f'FILES={files!r}\nwith tempfile.TemporaryDirectory(prefix="foam-glacier-") as folder:\n'
                            + indent(indent_run,'    ') + '\n'])
    compile(runtime,slug,'exec')
    meta = dict(id=f'{OWNER}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
                is_private=True,enable_gpu=False,enable_internet=False,competition_sources=[],kernel_sources=mounts,
                dataset_sources=datasets,docker_image=image)
    output.mkdir(parents=True,exist_ok=False)
    meta_raw = json.dumps(meta,indent=2)+'\n'
    (output/'run.py').write_text(runtime)
    (output/'kernel-metadata.json').write_text(meta_raw)
    print(json.dumps(dict(ref=meta['id']+'/1',runtime_sha256=sha256(runtime.encode()).hexdigest(),
                         metadata_sha256=sha256(meta_raw.encode()).hexdigest(),mounts=mounts)))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('predict','score'))
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--author',type=Path)
    cli.add_argument('--seal')
    cli.add_argument('--version',type=int,default=1)
    build(**vars(cli.parse_args()))
