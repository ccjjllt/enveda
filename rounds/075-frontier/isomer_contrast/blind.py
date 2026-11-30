"""Learn peak/loss-to-substructure changes from matched Enveda isomers and freeze external predictions."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

SUPPLY = 'enveda-075-dual-energy-pair-supply'
BASE = 'enveda-075b-massbank-pipeline'
PANEL = 'enveda-075b-external-massbank-202611'
PIN = {
    'dual_energy_training_pairs.jsonl': '4c4de6596c9a1e7becfd8071112e527028b50b16eb5ef560b2ac0638f1a2ed2f',
    'submission.csv': 'a2277d569ccf838c11cc2b8fd36cf6bcb1b6565ffbe3c4312017480eaac7c5a1',
    'pipeline_queries.parquet': '74929665fcceed3eb50e38f1bba500f7d208e21f7874c397b94df9071b6e75d5',
}
COMP = 'enveda-casmi26-molecule-id-mass-spectra'
HPLUS = '[M+H]+'
CONDITION = HPLUS + '/40eV'
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
TAUT = rdMolStandardize.TautomerEnumerator()
MASS_BINS = 60001
MZ = 'ms2_mzs'
INTENSITY = 'ms2_normalized_intensities'
INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working')


def mounted(slug, name):
    path, = (p for p in INPUT.rglob(name) if slug in (part.lower() for part in p.parts))
    if name in PIN and sha256(path.read_bytes()).hexdigest() != PIN[name]:
        raise ValueError(f'Pinned input mismatch: {name}')
    return path


@lru_cache(maxsize=40000)
def structure(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Unparseable structure in a sealed roster')
    Chem.RemoveStereochemistry(mol)
    mol = TAUT.Canonicalize(mol)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    key = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else 'acyclic'
    return (FP.GetFingerprint(mol), sha256(key.encode()).hexdigest(), rdMolDescriptors.CalcMolFormula(mol))


def profile(scan):
    # 0.02 Da fragment and neutral-loss bins, no precursor envelope, square-root intensities.
    peaks = [(float(p), float(i)) for p, i in zip(scan[MZ], scan[INTENSITY], strict=True)
             if np.isfinite(p) and np.isfinite(i) and i > 0 and 0 < p < scan['precursor_mz'] - 1.5]
    result = {}
    for mass, signal in sorted(peaks, key=lambda v: -v[1])[:60]:
        for offset, value in ((0, mass), (MASS_BINS, scan['precursor_mz'] - mass)):
            if 0 < value <= 1200:
                index = offset + int(round(50 * value))
                result[index] = max(result.get(index, 0), np.sqrt(signal))
    length = np.sqrt(sum(v*v for v in result.values()))
    return {i:v/length for i,v in result.items()}


def matrix(rows, ncols):
    indices, values, ends = [], [], [0]
    for row in rows:
        for i,v in row.items():
            indices.append(i)
            values.append(v)
        ends.append(len(indices))
    return sparse.csr_matrix((np.array(values, dtype=np.float32), indices, ends), shape=(len(ends)-1,ncols))


def bits(smiles):
    return {int(i):1. for i in structure(smiles)[0].GetOnBits()}


def retain_pairs(path, ranks):
    panel_smiles = sorted({s for row in ranks.values() for s in row[:5]})
    panel_fps = [structure(s)[0] for s in panel_smiles]
    panel_scaffolds = {structure(s)[1] for s in panel_smiles}
    @lru_cache(maxsize=None)
    def eligible(smiles, scaffold):
        if scaffold in panel_scaffolds:
            return False
        fp, mine, _ = structure(smiles)
        if mine != scaffold:
            raise ValueError('Scaffold convention differs from training export')
        return max(DataStructs.BulkTanimotoSimilarity(fp,panel_fps)) < 0.8

    pairs, used = [], set()
    tally = Counter()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        left, right = row['left'], row['right']
        identity = tuple(sorted((left['key'],right['key'])))
        if identity in used:
            continue
        used.add(identity)
        tally['distinct_before_filter'] += 1
        if not all(eligible(x['smiles'], x['scaffold_sha256']) for x in (left,right)):
            continue
        if left['formula']!=right['formula'] or left['fold']!=right['fold'] or left['key']==right['key']:
            raise ValueError('Corrupt same-formula pair')
        pairs.append(row)
    tally.update(retained=len(pairs), excluded=len(used)-len(pairs), panel_candidate_smiles=len(panel_smiles))
    if {p['fold'] for p in pairs}!=set(range(5)):
        raise ValueError('Not all five scaffold folds survived')
    return pairs, dict(tally)


def read_training(train, pairs):
    wanted={side['train_row_0based'][CONDITION] for p in pairs for side in (p['left'],p['right'])}
    scans={}
    src=pq.ParquetFile(train)
    rows=np.array(sorted(wanted),dtype=int)
    total=0
    cols=['precursor_mz',MZ,INTENSITY,'ingest_lib','adduct','instrument_type','collision_energy_orig_units','collision_energy_ev']
    for group in range(src.num_row_groups):
        n=src.metadata.row_group(group).num_rows
        positions=rows[(rows>=total)&(rows<total+n)]
        if len(positions):
            sub=src.read_row_group(group,columns=cols).take(positions-total)
            for position, row in zip(positions,sub.to_pylist(),strict=True):
                if (row['ingest_lib'],row['adduct'],row['instrument_type'],row['collision_energy_orig_units'],row['collision_energy_ev']) != (
                        'enveda-180',HPLUS,'timsTOF','eV',[40.]):
                    raise ValueError('Changed training scan or acquisition condition')
                scans[int(position)]=profile(row)
        total+=n
    if set(scans)!=wanted or total!=2539608:
        raise ValueError('Incomplete training scan inventory')
    print('Read selected scans',len(scans),flush=True)
    return scans


def fit(x, y):
    # Diagonally regularized covariance. Source pairs with opposite orientations
    # give identical contributions, so one unordered pair has a single vote.
    norm=np.asarray(x.power(2).sum(axis=0)).ravel()
    return (x.T @ y).multiply((1./(norm+4.))[:,None]).tocsr()


def signed_confidence(x, w, y):
    numer=np.asarray((x@w).multiply(y).sum(axis=1)).ravel()
    denom=np.sqrt(np.asarray(y.power(2).sum(axis=1)).ravel())
    return numer / np.maximum(1,denom)


def learn(pairs, scans):
    xa,xb,ya,yb=[],[],[],[]
    for p in pairs:
        for side,x,y in ((p['left'],xa,ya),(p['right'],xb,yb)):
            x.append(scans[side['train_row_0based'][CONDITION]])
            y.append(bits(side['smiles']))
    xa,xb=matrix(xa,2*MASS_BINS),matrix(xb,2*MASS_BINS)
    dx=xa-xb
    dy=matrix(ya,2048)-matrix(yb,2048)
    fold=np.array([p['fold'] for p in pairs])
    correct,wrong=[],[]
    paired,hards=[],[]
    for k in range(5):
        use=fold!=k
        w=fit(dx[use],dy[use])
        a=signed_confidence(xa[~use],w,dy[~use])
        b=-signed_confidence(xb[~use],w,dy[~use])
        correct.extend(np.r_[a,b].tolist())
        wrong.extend(np.r_[-a,-b].tolist())
        paired.extend((a+b).tolist())
        hards.extend([p['morgan_tanimoto']>=.6 for p in pairs if p['fold']==k])
    threshold=float(np.quantile(wrong,.9))
    s=np.array(paired)
    accuracy=lambda margins: float(np.mean((margins>0)+.5*(margins==0)))
    metrics=dict(oof_single_spectrum_pair_accuracy=accuracy(np.array(correct)),
                 oof_paired_assignment_accuracy=accuracy(s),hard_pairs=sum(hards),
                 oof_hard_assignment_accuracy=accuracy(s[hards]) if any(hards) else None,
                 out_of_fold_null90_threshold=threshold)
    return fit(dx,dy),threshold,metrics


def compare(roster, vec, threshold):
    # Primary arm: only rank 2 may displace rank 1. Secondary: one eligible contender in ranks 2..5.
    fp=matrix([bits(s) for s in roster[:5]],2048)
    unit=fp[0]
    formula=structure(roster[0])[2]
    margins=[]
    for i in range(1,min(5,len(roster))):
        if structure(roster[i])[2]!=formula:
            continue
        d=fp[i]-unit
        denom=np.sqrt(float(d.power(2).sum()))
        if denom>0:
            margins.append((float(vec.multiply(d).sum())/denom,i))
    orders={}
    for arm,contenders in [('rank2',[m for m in margins if m[1]==1]),('top5',margins)]:
        order=list(roster)
        if contenders:
            margin,index=max(contenders,key=lambda item:(item[0],-item[1]))
            if margin>max(0.,threshold):
                order[0],order[index]=order[index],order[0]
        orders[arm]=order
    return orders


def run():
    if rdBase.rdkitVersion!='2026.03.3':
        raise ValueError('Unexpected RDKit')
    RDLogger.DisableLog('rdApp.*')
    with mounted(BASE,'submission.csv').open() as f:
        ranks={row['molecule_id']:row['smiles'].split(';') for row in csv.DictReader(f)}
    cols=['molecule_id','adduct','precursor_mz',MZ,INTENSITY]
    queries=pq.read_table(mounted(PANEL,'pipeline_queries.parquet'),columns=cols).to_pylist()
    if len(ranks)!=110 or any(len(r)!=25 for r in ranks.values()) or {q['molecule_id'] for q in queries}!=ranks.keys():
        raise ValueError('Unexpected MassBank panel')
    p,exclusion=retain_pairs(mounted(SUPPLY,'dual_energy_training_pairs.jsonl'),ranks)
    scans=read_training(mounted(COMP,'train.parquet'),p)
    weight,threshold,oof=learn(p,scans)
    by_query=defaultdict(list)
    for row in queries:
        if row['adduct']==HPLUS:
            by_query[row['molecule_id']].append(row)
    mids=sorted(by_query)
    spectra=[matrix([profile(scan) for scan in by_query[mid]],2*MASS_BINS).mean(axis=0) for mid in mids]
    scores=sparse.csr_matrix(np.asarray([np.asarray(s).ravel() for s in spectra], dtype=np.float32)) @ weight
    center={m:float(np.median([r['precursor_mz'] for r in by_query[m]])) for m in mids}
    # Nearest-mass wrong spectrum of matching polarity/adduct. The query-wide original roster stays fixed.
    donors={m:min((n for n in mids if n!=m),key=lambda n:(abs(center[n]-center[m]),n)) for m in mids}
    index={m:i for i,m in enumerate(mids)}
    arms={kind+'_'+rule:dict(ranks) for kind in ('observed','wrong_spectrum') for rule in ('rank2','top5')}
    for m in mids:
        for name,source in [('observed',m),('wrong_spectrum',donors[m])]:
            for rule,order in compare(ranks[m],scores.getrow(index[source]),threshold).items():
                arms[name+'_'+rule][m]=order
    target=OUT/'isomer_contrast_predictions.json'
    target.write_text(json.dumps(arms,separators=(',',':')))
    result=dict(status='sealed_blind_predictions',source='enveda-180',external='MassBank November 2026',
                exclusion=exclusion,folds=5,conditions=[HPLUS,'timsTOF','40 eV'],oof=oof,
                trained_pairs=len(p),supported_queries=len(mids),query_spectra=len(queries),candidate_slots=2750,
                changed={a:sum(ranks[m]!=v[m] for m in ranks) for a,v in arms.items()},inputs=PIN,
                donors=donors,median_control_delta_mz=float(np.median([abs(center[m]-center[d]) for m,d in donors.items()])),
                predictions_sha256=sha256(target.read_bytes()).hexdigest())
    (OUT/'isomer_contrast_blind.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='donors'}),flush=True)


if __name__=='__main__':
    run()
