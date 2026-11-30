"""Retrieve measured analog parents before generating alternative structures on two blinded panels."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize

from measured import copy, peaks
from generate import public_source, file_hash

SHIFT = {'[M+H]+': 1.007276, '[M-H]-': -1.007276}
SOURCES = ('masaryk', 'pluskal_ms2', 'riken')
RULES = ('methyl_O', 'methyl_N', 'methyl_c', 'demethyl_O', 'demethyl_N',
         'hydroxyl_arom', 'hydroxyl_aliph', 'hydroxyl_ch', 'dehydroxyl_arom', 'dehydroxyl_aliph',
         'hexose_O', 'hexose_C', 'dehexose', 'pentose_O', 'depentose',
         'benzoyl_O', 'caffeoyl_O', 'galloyl_O', 'coumaroyl_O', 'feruloyl_O')
PARENT_LIMIT = 3
WINS = 'enveda-075-vt0-coverage-window'
QHASH = '2e6f42c35dd2d0298aa6d2d83418cb25338167503be1a884e51a1cbe338ebfee'
WHASH = 'f68602bbfbb68cfffbe4d7bd00154660e3d7e9260478845f43536241b9e8fd9c'
ENUM = rdMolStandardize.TautomerEnumerator()


def mounted(slug, name, pin=None):
    path, = (p for p in Path('/kaggle/input').rglob(name) if slug.lower() in [v.lower() for v in p.parts])
    if pin and file_hash(path) != pin:
        raise ValueError('Unexpected input for ' + name)
    return path


def hexhash(value):
    return sha256(value.encode()).hexdigest()


@lru_cache(maxsize=60000)
def parent_info(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return None
    Chem.RemoveStereochemistry(mol)
    norm = ENUM.Canonicalize(mol)
    key = Chem.MolToInchiKey(norm)[:14]
    if len(key) != 14:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(norm)
    generic = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else ''
    return key, generic, rdMolDescriptors.CalcExactMolWt(mol)


def align(query, reference, delta):
    q, qi = query[2:4]
    r, ri = reference[2:4]
    edges = []
    for shifted, offset in ((False, 0.0), (True, delta)):
        lo = np.searchsorted(r, q - offset - .015)
        hi = np.searchsorted(r, q - offset + .015, side='right')
        for i in np.flatnonzero(hi > lo):
            edges.extend((float(qi[i] * ri[j]), int(i), j, shifted) for j in range(lo[i], hi[i]))
    used_q, used_r = set(), set()
    counts = Counter()
    score = 0.
    for weight, i, j, shifted in sorted(edges, reverse=True):
        if i not in used_q and j not in used_r:
            used_q.add(i)
            used_r.add(j)
            counts[shifted] += 1
            score += weight
    return score, counts[False], counts[True]


def observations(scratch, novel):
    if not novel:
        samples = pq.read_table(mounted(WINS, 'vt0_queries.parquet', QHASH)).to_pylist()
        windows = json.loads(mounted(WINS, 'vt0_window_ranges.json', WHASH).read_bytes())
        if len(windows) != 170 or len(samples) != 268:
            raise ValueError('Unexpected query or scan count')
        return samples, windows, json.loads((scratch/'masks.json').read_bytes())
    import gzip
    raw = gzip.decompress((scratch/'blind_spectra.json.gz').read_bytes())
    if sha256(raw).hexdigest() != '04a3a5c726d5094e2e5e7f4e3afec05f4ff655c7b64b0ac8ce8da98e4d4aad14':
        raise ValueError('Anonymous public spectra differ')
    samples, centers = [], defaultdict(list)
    allowed = {'query_id','scan_id','peaks','precursor_mz','ion_type','polarity','instrument',
               'collision_energy_raw','collision_energy_unit','collision_energy_ev'}
    for row in json.loads(raw):
        if set(row) != allowed or row['ion_type'] not in SHIFT:
            raise ValueError('Unexpected anonymized fields or ion')
        mid = 'novel2:' + row['query_id']
        mass, adduct = float(row['precursor_mz']), row['ion_type']
        mz, intensity = zip(*row['peaks'])
        samples.append(dict(molecule_id=mid,adduct=adduct,precursor_mz=mass,ms2_mzs=mz,
                            ms2_normalized_intensities=intensity))
        centers[mid].append(mass-SHIFT[adduct])
    if len(centers) != 2 or len(samples) != 3:
        raise ValueError('Wrong anonymous observation count')
    return samples, {mid:dict(target=float(np.median(v))) for mid,v in centers.items()}, {}


def retrieve(scratch, out, novel=False, full_window=False):
    if full_window and not novel:
        raise ValueError('The all-parent coverage diagnostic was scoped to the two new structures')
    RDLogger.DisableLog('rdApp.*')
    _, derive = public_source(mounted('casmi26-v4b-models', 'derive.py'))
    shifts = defaultdict(list)
    for rule in RULES:
        shifts[derive._delta_mass(derive._TRANSFORMS[rule][1])].append(rule)
    samples, windows, mask = observations(scratch, novel)
    observed = defaultdict(list)
    near = defaultdict(list)
    for row in samples:
        mid, add, mass = row['molecule_id'], row['adduct'], float(row['precursor_mz'])
        spec = peaks(row, True)
        if spec is None:
            continue
        near[int(mass)].append((mass, spec))
        if add not in SHIFT:
            continue
        for delta, rules in shifts.items():
            observed[add].append((mass-delta, mid, mass, spec, rules))
    indexes = {}
    for add, entries in observed.items():
        entries.sort(key=lambda item: item[0])
        indexes[add] = np.array([r[0] for r in entries]), entries
    train = mounted('enveda-casmi26-molecule-id-mass-spectra', 'train.parquet')
    pf = pq.ParquetFile(train)
    if pf.metadata.num_rows != 2539608:
        raise ValueError('Unexpected training library')
    fields = ['ingest_lib','normalized_smiles','instrument_type','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities']
    parents = defaultdict(dict)
    counts = Counter()
    for batch in pf.iter_batches(batch_size=16384, columns=fields):
        masses = batch.column('precursor_mz').to_numpy(zero_copy_only=False)
        adds = batch.column('adduct').to_numpy(zero_copy_only=False)
        eligible = pc.is_in(batch.column('ingest_lib'), value_set=pa.array(SOURCES)).to_numpy(zero_copy_only=False)
        wanted = np.zeros(len(batch), dtype=bool)
        tol = .002 + (masses + 1.) * 1e-5
        for add, (idx, _) in indexes.items():
            wanted |= (adds == add) & (np.searchsorted(idx, masses-tol) < np.searchsorted(idx, masses+tol, side='right'))
        for row in batch.filter(pa.array(eligible & wanted & np.isfinite(masses))).to_pylist():
            device = str(row['instrument_type'] or '').strip().lower()
            if not device or device in ('na','n/a','other','none') or 'unknown' in device or 'unspecified' in device:
                continue
            add, mass, smiles = row['adduct'], float(row['precursor_mz']), row['normalized_smiles']
            info = parent_info(smiles) if smiles else None
            if not info or abs(info[2] + SHIFT[add] - mass) > .002 + mass*1e-5:
                continue
            spec = peaks(row, False)
            if spec is None:
                continue
            # The reference cannot duplicate any measured query at the same precursor.
            neighbours = (v for i in (int(mass)-1,int(mass),int(mass)+1) for v in near.get(i, ()))
            if any(abs(mass-m) <= .01 + m*2e-5 and copy(q, spec) for m,q in neighbours):
                continue
            counts['usable_window_spectra'] += 1
            idx, records = indexes[add]
            width = .002 + (mass+1.)*1e-5
            for expected, mid, qmass, qspec, rules in records[bisect_left(idx,mass-width):bisect_right(idx,mass+width)]:
                if abs(mass-expected) > .002 + expected*1e-5:
                    continue
                panel = mid.split(':')[0]
                group = mask.get(panel)
                if group and hexhash(info[0]) in group['keys']:
                    continue
                sc_ok = True if group is None else (hexhash(info[1]) not in group['scaffolds'] if info[1] else not group['block_acyclic'])
                score, plain, shifted = align(qspec, spec, qmass-mass)
                counts['aligned_scan_pairs'] += 1
                if not full_window and (min(plain, shifted) < 1 or plain + shifted < 4):
                    continue
                evidence = dict(smiles=smiles, key=info[0], rules=rules, score=score, plain=plain, shifted=shifted,
                                scaffold_disjoint=sc_ok if group else None, ref_source=row['ingest_lib'], device=device, adduct=add,
                                reference_mz=mass,query_mz=qmass,query_scan=qspec[4],reference_scan=spec[4])
                strong = score >= .70 and plain + shifted >= 6
                routes = [('measured', strong), ('diagnostic', True)] if novel else [
                    ('strict', strong and sc_ok), ('identity_only', strong), ('strict_diagnostic', sc_ok), ('identity_diagnostic', True)]
                if full_window:
                    routes=[('all_window_parents', True)]
                for route, use in routes:
                    if not use:
                        continue
                    bucket = parents[mid, route]
                    choice = (score, plain+shifted, shifted, smiles, spec[4], qspec[4])
                    parent_key = (smiles, tuple(rules)) if full_window else info[0]
                    previous = bucket.get(parent_key)
                    if previous is None or choice > previous[0]:
                        bucket[parent_key] = (choice, evidence)
    output = {}
    for mid, window in windows.items():
        output[mid] = {}
        labels = ('measured','diagnostic') if novel else ('strict', 'identity_only', 'strict_diagnostic', 'identity_diagnostic')
        for route in (('all_window_parents',) if full_window else labels):
            pool = parents[mid, route]
            ordered = sorted(pool.values(), key=lambda v:(-v[0][0],-v[0][1],v[1]['key']))
            top = [row for _,row in (ordered if full_window else ordered[:PARENT_LIMIT])]
            candidates = {}
            for index, parent in enumerate(top,1):
                mol = Chem.MolFromSmiles(parent['smiles'])
                associated = set()
                for rule in parent['rules']:
                    for products in derive._rxn(rule).RunReactants((mol,), 0):
                        product = products[0]
                        try:
                            Chem.SanitizeMol(product)
                            Chem.RemoveStereochemistry(product)
                            if Chem.GetFormalCharge(product) or len(Chem.GetMolFrags(product)) != 1:
                                continue
                            error = abs(rdMolDescriptors.CalcExactMolWt(product) - window['target'])
                            if error > .002 + window['target']*1e-5:
                                continue
                            text = Chem.MolToSmiles(product)
                            k = parent_info(text)
                            if k:
                                associated.add(text)
                        except (ValueError, RuntimeError):
                            continue
                for smi in sorted(associated, key=hexhash):
                    candidates.setdefault(smi, index)
            output[mid][route] = dict(eligible_parents=len(pool), selected=top, products=list(candidates))
            if full_window:
                output[mid][route]['product_parent_ranks']=list(candidates.values())
                output[mid][route]['unique_parent_identities']=len({p['key'] for p in top})
    p = out/'analog_supply_blind.json'
    p.write_text(json.dumps(output, separators=(',', ':'), allow_nan=False)+'\n')
    report = dict(status='sealed', sha256=file_hash(p), queries=len(output), scans=len(samples), counts=dict(counts),
                  parent_cap=PARENT_LIMIT, reference_sources=SOURCES, rules=RULES, peaks='core top80, one-to-one 0.015 Da',
                  strict='Source, identity and generic scaffold masked. Same measured adduct, >=6 matched peaks, >=1 direct and >=1 shifted, modified cosine >=.70. Exact neutral product mass checked.',
                  identity_only='Same source/identity and peak rules, permits analogs on a held-out scaffold. Diagnostic routes admit >=4 matches without a cosine threshold.')
    if novel:
        report.pop('strict')
        report.pop('identity_only')
        report.update(measured='Uses only the three prespecified experimental libraries, no label or structural mask. Same measured parent and fragment rules as the historical identity-only arm. Actual parental identity and scaffold overlap audited only after prediction.',
                      diagnostic='Same search with >=4 matched peaks and without the .70 threshold.',
                      anonymous_query_sha256='04a3a5c726d5094e2e5e7f4e3afec05f4ff655c7b64b0ac8ce8da98e4d4aad14')
    if full_window:
        report.pop('measured')
        report.pop('diagnostic')
        report.update(parent_cap=None,all_window_parents='All measurable single-component, neutral experimental library parents passing the original precursor and theoretical-mass conditions. No cosine, fragment-match or parent-rank threshold. Same 20 transformations. Coverage diagnostic.')
    (out/'analog_supply_seal.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report, flush=True)
