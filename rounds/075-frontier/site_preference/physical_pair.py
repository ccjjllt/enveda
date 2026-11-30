"""Test the fixed site prior on close isomers where two native forward models disagree."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
MODEL = 'enveda-075-sibling-site-preference'
MODEL_SHA = 'c6247b3fd3c5bf70a45f9c288922a08bd67dfc23f3ce10541d7a7ad1a7951bfb'
BASE = 'enveda-075-final-native-top5'
BLIND = 'enveda-075-site-prior-native-pairs'
PANELS = {
    'NP60': ('', '', 60, 'ca07e0cd897655f018a29716308653197d243ab1872ee91e143db81826dc4351',
             '0d67baf0e5d4d61071a0a089dccfa88e2c180f9db1f6bc3ad074f4bfce9c3c44'),
    'E180': ('-e180', '_e180', 121, '4c8607ccb5f87ad77de7861f705ed3e10878b8fd0dd4927dedcc2cd6986cd2ef',
             '64def4fe2e59a83d577b69b54377db5e025e68c8f52e10e4423c6a62e8b6ad77'),
    'MB101': ('-mb101', '_mb101', 101, '6501697f5b828003e540cea6b8ba82ce9e97120892894b60d99d04ac55e3ea68',
              '2d3504e4a9af67d4ada69581e6e1412497f85e449e1b18f1c2fd6cdc3679db78'),
}
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
TAUT = rdMolStandardize.TautomerEnumerator()


def mounted(slug, name, expected=None):
    path, = [p for p in INPUT.rglob(name) if slug in p.parts]
    if expected and sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Mounted file differs from the frozen version: {name}')
    return path


@lru_cache(maxsize=16000)
def structure(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    family = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else ''
    return rdMolDescriptors.CalcMolFormula(mol), family, FP.GetFingerprint(mol), FP.GetCountFingerprint(mol)


def pair(order, case):
    if len(order) < 2 or case['library_max'] >= .9 or not case['same_nonempty_native_spectra']:
        return None
    raw = {r['smiles']: r for r in case['raw_native_head']}
    lead = raw[order[0]]
    if lead['ice'] is None or lead['gl'] is None or not structure(order[0]):
        return None
    f, fam, fp, _ = structure(order[0])
    for pos, s in enumerate(order[1:5], 1):
        other = raw[s]
        if other['ice'] is None or other['gl'] is None or not structure(s):
            continue
        votes = (other['ice'] - lead['ice']) * (other['gl'] - lead['gl'])
        g, family, candidate_fp, _ = structure(s)
        if votes < 0 and f == g and fam and fam == family and DataStructs.TanimotoSimilarity(fp, candidate_fp) >= .70:
            return pos
    return None


def predict():
    from site_model import siblings
    from transform_prior_fit import grouped_paths, load_inputs

    weights = json.loads(mounted(MODEL, 'site_preference_weights.json', MODEL_SHA).read_bytes())
    if weights['dim'] != 4096 or weights['radius'] != 2 or weights['include_chirality']:
        raise ValueError('Unexpected trained model')
    coef = np.zeros(4096)
    for bit, value in weights['coefficients'].items():
        coef[int(bit)] = value
    null = np.random.default_rng(20261128).permutation(coef)
    if not np.isfinite(coef).all():
        raise ValueError('Nonfinite coefficients')
    supply_sha = 'f970c6f40fb75f4b7dc9de7d81e0ac455ef3630c6b5379bb8828e1637db76840'
    supply = mounted('enveda-075-transform-prior-supply', 'transform_prior_supply_receipt.json', supply_sha)
    endpoints, edges = load_inputs(supply.parent,supply_sha)
    endpoints, paths, products, _ = grouped_paths(endpoints,edges)
    groups = siblings(endpoints,paths,products)
    used = {k for g in groups for k in [g['parent'], *g['keys']]}
    training_smiles = endpoints.loc[sorted(used),'smiles']
    trained = {identity(s) for s in training_smiles}
    families = {structure(s)[1] for s in training_smiles}
    references = [structure(s)[2] for s in training_smiles]

    def margin(s, t, weights):
        def dot(v):
            return sum(weights[i] * n for i, n in structure(v)[3].GetNonzeroElements().items())
        return float(dot(t) - dot(s))

    result = {}
    for panel, (suffix, part, size, seal_sha, _) in PANELS.items():
        slug = BASE + suffix
        seal = json.loads(mounted(slug, f'final_native_top5{part}_receipt.json', seal_sha).read_bytes())
        case_name = f'final_native_top5{part}_cases.json'
        cases, original, control = [json.loads(mounted(slug, n, seal['files'][n]).read_bytes())
                                    for n in (case_name, 'historical_final.json','open_final.json')]
        if cases.keys() != original.keys() or cases.keys() != control.keys() or len(cases) != size:
            raise ValueError(f'Unmatched query population in {panel}')
        rows = {}
        for mid, order in control.items():
            if original[mid][5:] != order[5:] or Counter(original[mid][:5]) != Counter(order[:5]):
                raise ValueError('Prior control changed membership')
            pos = pair(order,cases[mid])
            row = dict(historical=original[mid], control=order, eligible_position=None)
            if pos is not None:
                a,b=order[0],order[pos]
                row.update(eligible_position=pos+1, site_margin=margin(a,b,coef), null_margin=margin(a,b,null),
                           exposed_identity=any(identity(s) in trained for s in (a,b)),
                           exposed_family=structure(a)[1] in families,
                           training_max_similarity=max(max(DataStructs.BulkTanimotoSimilarity(structure(s)[2],references))
                                                       for s in (a,b)))
            rows[mid]=row
        result[panel] = rows
    path = OUT/'site_pairs_blind.json'
    path.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    seal = dict(status='sealed', model_sha256=MODEL_SHA, output_sha256=sha256(path.read_bytes()).hexdigest(),
                eligible={k:sum(r['eligible_position'] is not None for r in v.values()) for k,v in result.items()},
                scope='First close nonempty-scaffold isomer opposing the leader on the two native scores within the physical final five; top1 swap only.')
    (OUT/'site_pairs_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    print(seal,flush=True)


@lru_cache(maxsize=16000)
def identity(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    heavy = tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum()>1).items()))
    return Chem.MolToInchiKey(TAUT.Canonicalize(mol))[:14], heavy


def evaluate():
    seal = json.loads(mounted(BLIND,'site_pairs_seal.json').read_bytes())
    models = json.loads(mounted(BLIND,'site_pairs_blind.json',seal['output_sha256']).read_bytes())
    rows, report = [], {}
    for panel,(suffix,part,size,_,gold_sha) in PANELS.items():
        slug = BASE+suffix+('-compare' if panel=='NP60' else '-score')
        path = mounted(slug, f'final_native_top5{part}_per_query.csv', gold_sha)
        with path.open(newline='') as f:
            gold = {r['molecule_id']:r for r in csv.DictReader(f)}
        if gold.keys()!=models[panel].keys() or len(gold)!=size:
            raise ValueError('Different scoring population')
        for mid, result in models[panel].items():
            archived = gold[mid]
            before = int(archived[('baseline_rank' if panel=='NP60' else 'historical_rank')] or 0)
            key = identity(result['historical'][before-1]) if before else None
            if before and key is None:
                raise ValueError('Cannot recover historical judging identity')
            row = dict(panel=panel,molecule_id=mid,position=result['eligible_position'],
                       clean_pair=(result['eligible_position'] is not None and not result['exposed_identity']
                                   and not result['exposed_family'] and result['training_max_similarity']<.8))
            for arm in ('control','site','null','reverse'):
                order = list(result['control'])
                pos = result['eligible_position']
                if pos and (arm=='reverse' or (arm!='control' and result[arm+'_margin']>0)):
                    order[0],order[pos-1]=order[pos-1],order[0]
                row[arm] = next((i for i,s in enumerate(order,1) if key is not None and identity(s)==key),0)
            if row['control']!=int(archived['open_rank'] or 0):
                raise ValueError(f'Control rank differs on {panel} {mid}')
            rows.append(row)
        cases=[r for r in rows if r['panel']==panel]
        rr=lambda k: 1/k if k else 0.
        metrics={}
        for arm in ('control','site','null','reverse'):
            diffs=[rr(r[arm])-rr(r['control']) for r in cases]
            metrics[arm]=dict(mrr25=sum(rr(r[arm]) for r in cases)/size,delta_mrr25=sum(diffs)/size,
                              gained_top1=sum(r[arm]==1 and r['control']!=1 for r in cases),
                              lost_top1=sum(r[arm]!=1 and r['control']==1 for r in cases),
                              clean_gate_only_delta_on_full_panel=sum(delta for delta,r in zip(diffs,cases)
                                                                      if r['clean_pair'])/size)
        report[panel]=dict(queries=size,eligible=sum(r['position'] is not None for r in cases),
                           clean_eligible=sum(r['clean_pair'] for r in cases), metrics=metrics)
    per=OUT/'site_pair_ranks.csv'
    with per.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (OUT/'site_pair_result.json').write_text(json.dumps(dict(status='scored',panels=report,
        blind_sha256=seal['output_sha256'],per_query_sha256=sha256(per.read_bytes()).hexdigest(),
        note='Three archived development cohorts. Candidate-set coverage is fixed. No new empirical identities or competition score.'),indent=2)+'\n')
    print(report,flush=True)


def run(stage):
    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Unexpected scoring chemistry version')
    RDLogger.DisableLog('rdApp.*')
    (predict if stage=='blind' else evaluate)()
