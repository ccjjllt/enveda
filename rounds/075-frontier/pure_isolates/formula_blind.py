"""CPU-only anonymous accurate-mass and fragment subformula ranking for singly protonated ions."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numba import njit

# Monoisotopic neutral atom masses. Enumeration order also defines all subcomposition bounds.
ELEMENTS = ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br')
PROTON = 1.007276466621
MASSES = np.array([12., 1.00782503223, 14.00307400443, 15.99491461957, 30.97376199842,
                   31.9720711744, 18.99840316273, 34.968852682, 78.9183376])
MAXIMA = np.array([100, 200, 12, 30, 3, 4, 4, 3, 2])
OFFSETS = (0., -.036, -.018, .018, .036)
FIELDS = {'query_id','scan_id','peaks','precursor_mz','ion_type','polarity','instrument',
          'collision_energy_raw','collision_energy_unit','collision_energy_ev'}

@njit
def enumerate_formulas(center, tolerance, bounds, c_min):
    rows = []
    errors = []
    for br in range(min(bounds[8], int((center+tolerance)/MASSES[8]))+1):
        r1 = center-br*MASSES[8]
        for cl in range(min(bounds[7], int((r1+tolerance)/MASSES[7]))+1):
            r2 = r1-cl*MASSES[7]
            for f in range(min(bounds[6], int((r2+tolerance)/MASSES[6]))+1):
                r3 = r2-f*MASSES[6]
                for s in range(min(bounds[5], int((r3+tolerance)/MASSES[5]))+1):
                    r4 = r3-s*MASSES[5]
                    for p in range(min(bounds[4], int((r4+tolerance)/MASSES[4]))+1):
                        r5 = r4-p*MASSES[4]
                        for o in range(min(bounds[3], int((r5+tolerance)/MASSES[3]))+1):
                            r6 = r5-o*MASSES[3]
                            for n in range(min(bounds[2], int((r6+tolerance)/MASSES[2]))+1):
                                r7 = r6-n*MASSES[2]
                                # Min carbon follows from H <= 2C + 2 + N + P - X.
                                offset = 2+n+p-f-cl-br
                                floor = max(c_min, int(np.ceil((r7-tolerance-offset*MASSES[1])/(12.+2*MASSES[1]))))
                                ceil = min(bounds[0], int((r7+tolerance)/12.))
                                for c in range(floor, ceil+1):
                                    h = int(np.rint((r7-c*12.)/MASSES[1]))
                                    twice_dbe = 2*c+offset-h
                                    if h<0 or h>bounds[1] or twice_dbe<0 or twice_dbe%2:
                                        continue
                                    error = abs(r7-c*12.-h*MASSES[1])
                                    if error<=tolerance:
                                        rows.append((c,h,n,o,p,s,f,cl,br))
                                        errors.append(error)
    array = np.empty((len(rows),9),np.int32)
    for i in range(len(rows)):
        for j in range(9):
            array[i,j] = rows[i][j]
    return array,np.asarray(errors,dtype=np.float64)

@njit
def evidence(precursors, fragments, errors, tolerance):
    best = np.zeros(len(precursors))
    for i,parent in enumerate(precursors):
        for j,frag in enumerate(fragments):
            possible = True
            for k in range(9):
                if frag[k]>parent[k]:
                    possible = False
                    break
            if not possible:
                continue
            dbe_loss_twice = (2*(parent[0]-frag[0])+2+parent[2]-frag[2]+parent[4]-frag[4]
                              -(parent[1]-frag[1])-(parent[6]-frag[6])-(parent[7]-frag[7])-(parent[8]-frag[8]))
            if dbe_loss_twice<0:
                continue
            best[i] = max(best[i],np.exp(-.5*(errors[j]/(.5*tolerance))**2))
    return best

def peaks_for_ranking(spectrum):
    upper = spectrum['precursor_mz']-1.5
    peaks = sorted(((mz,intensity) for mz,intensity in spectrum['peaks'] if 20<=mz<=upper and intensity>0),
                   key=lambda x:(-x[1],x[0]))
    kept = []
    for mz,intensity in peaks:
        if all(abs(mz-existing[0])>.04 for existing in kept):
            kept.append((mz,intensity))
            if len(kept)==48:
                break
    if not kept:
        return []
    total = sum(intensity**.5 for mz,intensity in kept)
    return [(mz,intensity**.5/total) for mz,intensity in kept]

def hill_formula(row):
    atoms = dict(zip(ELEMENTS,row))
    return ''.join(el+(str(atoms[el]) if atoms[el]>1 else '') for el in ('C','H','Br','Cl','F','N','O','P','S') if atoms[el])

def rank(spectra):
    shifts = {'[M+H]+':PROTON, '[M-H]-':-PROTON}
    neutrals = [s['precursor_mz']-shifts[s['ion_type']] for s in spectra]
    precursor = float(np.median(neutrals))
    prec_tol = max(.005,precursor*10e-6)
    candidates,errors = enumerate_formulas(precursor,prec_tol,MAXIMA,1)
    if not len(candidates):
        return [],[]
    bounds = candidates.max(axis=0)
    weights = np.zeros((len(OFFSETS),len(candidates)))
    scans = []
    for spec in spectra:
        peaks = peaks_for_ranking(spec)
        scans.append({'scan_id':spec['scan_id'],'raw_peaks':len(spec['peaks']),'used_peaks':len(peaks)})
        shift = shifts[spec['ion_type']]
        for mz,weight in peaks:
            tolerance = max(.003,mz*20e-6)
            for k,offset in enumerate(OFFSETS):
                fragments,residual = enumerate_formulas(mz-shift+offset,tolerance,bounds,0)
                weights[k] += weight*evidence(candidates,fragments,residual,tolerance)/len(spectra)
    primary = weights[0]-weights[1:].mean(axis=0)
    rows = [dict(formula=hill_formula(c),mass_error_ppm=float(e/precursor*1e6),
                 fragment_coverage=float(weights[0,i]),local_null_coverage=float(weights[1:,i].mean()),
                 primary_score=float(primary[i])) for i,(c,e) in enumerate(zip(candidates,errors))]
    for key,sorter in [
        ('mass_only_rank',lambda x:(x['mass_error_ppm'],x['formula'])),
        ('raw_fragment_rank',lambda x:(-x['fragment_coverage'],x['mass_error_ppm'],x['formula'])),
        ('rank',lambda x:(-x['primary_score'],x['mass_error_ppm'],x['formula']))]:
        rows.sort(key=sorter)
        for i,row in enumerate(rows,1):
            row[key]=i
    return rows,scans

def run(payload,out):
    grouped = {}
    for scan in json.loads(payload):
        assert set(scan)==FIELDS and scan['instrument']=='qTof'
        assert (scan['ion_type'],scan['polarity']) in (('[M+H]+','Positive'),('[M-H]-','Negative'))
        grouped.setdefault(scan['query_id'],[]).append(scan)
    ranks = {}
    stats = {}
    for q,spectra in sorted(grouped.items()):
        ranks[q],stats[q] = rank(spectra)
        print(q,len(ranks[q]),stats[q],flush=True)
    out.mkdir(exist_ok=True,parents=True)
    records = (json.dumps(ranks,separators=(',',':'))+'\n').encode()
    (out/'formula_ranks.json').write_bytes(records)
    seal = dict(input_sha256=sha256(payload).hexdigest(),ranks_sha256=sha256(records).hexdigest(),
                blind_logic_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),ranked_counts={q:len(rs) for q,rs in ranks.items()},
                scan_counts=stats,primary='fragment_coverage minus local-null mean, ties by precursor mass error then Hill string',
                priors='Bounded CHNOPS,F,Cl,Br closed-shell formulas, equal query-spectrum weights, no empirical prior or trained weights.',
                peak_filter='Top 48 sqrt-intensity normalized distinct peaks (0.04 Da), m/z >=20 and <= observed precursor minus 1.5.',
                mass_tolerances='neutral precursor max(5 mDa, 10 ppm), fragments max(3 mDa, 20 ppm); negative and positive handled by signed proton offset',
                control='raw uncorrected fragment score and precursor mass error only; offset controls -0.036, -0.018, +0.018, +0.036 Da')
    (out/'formula_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
