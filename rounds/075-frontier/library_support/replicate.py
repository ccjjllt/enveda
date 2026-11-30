"""Fixed-rule replication in a held-out RIKEN analyzer family with structure/scaffold exclusion."""
from rdkit.Chem.Scaffolds import MurckoScaffold
import pyarrow.dataset as arrowds

TARGET_N=640
TARGET_SOURCE='riken'


def analyzer(value):
    text=norm(value)
    if 'tof' in text or 'timeofflight' in text: return 'TOF'
    if any(x in text for x in ('orbitrap','exactive','ftms','ft-icr','fouriertransform','qft','itft')): return 'FT'
    if any(x in text for x in ('triplequadrupole','qqq','tandemquadrupole','qtrap')): return 'QQQ/QTrap'
    if any(x in text for x in ('iontrap','iontrap','quadrupoleiontrap','lcq','ltq','qit')): return 'IT'
    return None


@lru_cache(maxsize=4000)
def scaffold(text):
    molecule=Chem.MolFromSmiles(text)
    if molecule is None: return None
    Chem.RemoveStereochemistry(molecule)
    core=MurckoScaffold.GetScaffoldForMol(TAUT.Canonicalize(molecule))
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else 'acyclic'


def replication_queries(train):
    primary=set(pq.read_table(train,columns=['normalized_smiles'],filters=[('ingest_lib','=',QUERY_LIBRARY)])
                .column(0).to_pylist())
    primary_ids={describe(s)[0] for s in primary if describe(s)}
    primary_scaffolds={scaffold(s) for s in primary if describe(s)}
    source=arrowds.dataset(train,format='parquet')
    qfilter=(arrowds.field('ingest_lib')==TARGET_SOURCE)&arrowds.field('adduct').isin(list(NEUTRAL_SHIFT))
    info=source.to_table(filter=qfilter,columns=['inchikey14','instrument_type','normalized_smiles','num_peaks'])
    families=Counter()
    mapping=defaultdict(dict)
    for r in info.to_pylist():
        f=analyzer(r['instrument_type'])
        if not f or not r['inchikey14'] or not r['normalized_smiles'] or (r['num_peaks'] or 0)<4: continue
        families[f]+=1
        mapping[f].setdefault(r['inchikey14'],r['normalized_smiles'])
    if not families: raise ValueError('No identified RIKEN acquisition family')
    chosen=sorted(families,key=lambda x:(-families[x],x))[0]
    pool=mapping[chosen]
    accepted={};used=set();exclusion=Counter()
    for raw in sorted(pool,key=lambda k:sha256(('replicate1128/'+k).encode()).digest()):
        smiles=pool[raw]; desc=describe(smiles)
        if desc is None: continue
        if desc[0] in primary_ids or scaffold(smiles) in primary_scaffolds:
            exclusion['overlapping_identity_or_scaffold']+=1
            continue
        if desc[0] in used: continue
        used.add(desc[0]); accepted[raw]=smiles
        if len(accepted)>=TARGET_N: break
    if not accepted: raise ValueError('No scaffold-disjoint RIKEN queries')
    # Load experimental peaks only after choosing query identities on source metadata.
    subset=qfilter & arrowds.field('inchikey14').isin(list(accepted))
    grouped=defaultdict(list);answers={};scaffolds={}
    for batch in source.to_batches(filter=subset,columns=[*COL,'inchikey14','collision_energy_orig','collision_energy_orig_units']):
        for row in batch.to_pylist():
            if analyzer(row['instrument_type'])!=chosen or row['precursor_mz'] is None: continue
            spectrum=peaks(row,True)
            if spectrum is None: continue
            desc=describe(row['normalized_smiles'])
            if desc is None or desc[0]!=describe(accepted[row['inchikey14']])[0]:continue
            qid=sha256(('library-riken-replication/'+desc[0]).encode()).hexdigest()[:20]
            answers[qid]=desc[:2];scaffolds[qid]=scaffold(row['normalized_smiles'])
            energy=(str(row['collision_energy_orig']),str(row['collision_energy_orig_units']))
            grouped[qid].append((row['adduct'],float(row['precursor_mz']),spectrum,energy))
    raw_scans=sum(map(len,grouped.values()));diagnostics=Counter()
    for mid,records in grouped.items():
        # Spread selection over collision energies before choosing a third same-energy scan.
        strata=defaultdict(list)
        for ad,mass,peak,energy in records: strata[(ad,energy)].append((ad,mass,peak))
        kept=[]
        for ad in NEUTRAL_SHIFT:
            bins=[sorted(seq,key=lambda s:s[2][4]) for (code,_),seq in sorted(strata.items()) if code==ad]
            kept_ad=[]
            for i in range(max(map(len,bins),default=0)):
                for line in bins:
                    if i>=len(line) or len(kept_ad)>=3: continue
                    item=line[i]
                    if any(copy(item[2],prev[2]) for prev in kept_ad):
                        diagnostics['near_copy_before_reaching_cap']+=1
                    else: kept_ad.append(item)
                if len(kept_ad)>=3: break
            kept.extend(kept_ad)
        if not kept: raise ValueError('Usable spectra lost during pooling')
        grouped[mid]=kept
    return grouped,answers,scaffolds,chosen,dict(eligible_family_scan_counts=dict(families),sampled_raw_ids=len(accepted),
               usable_identities=len(grouped),query_scans_before_cap=raw_scans,distinct_scans=sum(map(len,grouped.values())),
               primary_excluded_id_count=len(primary_ids),primary_excluded_generic_scaffolds=len(primary_scaffolds),
               sampled_rejections_before_reaching_cap=dict(exclusion),deduplication=dict(diagnostics))


def replication_main():
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion!='2026.03.3': raise ValueError('Contest RDKit required')
    train,=(p for p in Path('/kaggle/input').rglob('train.parquet') if COMP in [s.lower() for s in p.parts])
    grouped,answers,scaffolds,family,availability=replication_queries(train)
    def exclude(source,device):
        return (source in UNKNOWN or source==TARGET_SOURCE or 'enveda' in source or
                analyzer(device) is None or analyzer(device)==family)
    bank,formulas,inventory=collect(train,grouped,exclude)
    frozen=rank(grouped,bank,formulas,inventory)
    path=WORK/'riken_replication_blind.json'
    path.write_text(json.dumps(frozen,separators=(',',':')))
    blob=path.read_bytes();sealed=json.loads(blob)
    report=score(sealed,answers)
    clusters=defaultdict(list);per_query={}
    for mid,arms in sealed.items():
        key=answers[mid][0]
        ranks={a:arms[a].index(key)+1 if key in arms[a] else 0 for a in ('baseline','guarded','unguarded')}
        rr=lambda rank:1/rank if rank else 0.
        clusters[scaffolds[mid]].append(rr(ranks['guarded'])-rr(ranks['baseline']))
        base=arms['baseline']
        per_query[mid]=dict(**ranks,candidate_identities=len(arms['evidence']),
                            leader_cosine=arms['evidence'][base[0]][0] if base else None,
                            scaffold_hash=sha256(scaffolds[mid].encode()).hexdigest())
    rng=np.random.default_rng(750511)
    sums=np.array([sum(v) for v in clusters.values()]);sizes=np.array([len(v) for v in clusters.values()])
    draws=rng.integers(0,len(sums),(4000,len(sums)));samples=sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    result=dict(status='scored fixed-rule RIKEN replication',source=TARGET_SOURCE,query_instrument=family,
                scope='Known-identity cross-source retrieval; eligible RIKEN chemical standards need not be natural products.',
                availability=availability,reference_inventory=dict(inventory),counts=report,per_query=per_query,
                source_independent_from='enveda-np-examples',baseline_delta_cluster95=np.quantile(samples,[.025,.975]).tolist(),
                scaffold_cluster_count=len(clusters),blind_sha256=sha256(blob).hexdigest())
    (WORK/'riken_replication_score.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='per_query'}),flush=True)


if __name__=='__main__':
    replication_main()
