"""Independent topology, parent availability, measured-window and exact-ranked-tie audit."""
from collections import Counter,defaultdict
import csv,gzip,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem import rdMolDescriptors as D
from c39_request_cache import identity_function
import retrieve


def locate(slug,name):
    p,=[p for p in Path('/kaggle/input').rglob(name) if slug in p.parts];return p


def canonical(s):
    mol=Chem.MolFromSmiles(s)
    if mol is None:return None
    Chem.RemoveStereochemistry(mol);return Chem.MolToSmiles(mol)


def within_parent_scope(m):
    return m is not None and len(Chem.GetMolFrags(m))==1 and not Chem.GetFormalCharge(m) and not any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in m.GetAtoms())


def reverse_halves(m):
    # Dummy endpoints label the exact attachment positions; equal unlabeled halves alone would allow head-to-tail isomers.
    if not within_parent_scope(m):return []
    halves=set()
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType()!=Chem.BondType.SINGLE or any(a.GetAtomicNum()!=6 or a.GetFormalCharge() for a in (b.GetBeginAtom(),b.GetEndAtom())):continue
        fragments=Chem.FragmentOnBonds(m,[b.GetIdx()],addDummies=True,dummyLabels=[(0,0)])
        f=Chem.GetMolFrags(fragments,asMols=True)
        if len(f)!=2 or f[0].GetNumHeavyAtoms()!=f[1].GetNumHeavyAtoms():continue
        if Chem.MolToSmiles(f[0],isomericSmiles=False)!=Chem.MolToSmiles(f[1],isomericSmiles=False):continue
        half=Chem.RWMol(f[0]);d=next(x for x in half.GetAtoms() if x.GetAtomicNum()==0);half.ReplaceAtom(d.GetIdx(),Chem.Atom(1));half=Chem.RemoveHs(half);Chem.SanitizeMol(half)
        if abs(2*D.CalcExactMolWt(half)-2*retrieve.H-D.CalcExactMolWt(m))>1e-5:raise ValueError('Inconsistent formula after cutting a purported symmetric bond')
        halves.add(Chem.MolToSmiles(half,isomericSmiles=False))
    return sorted(halves)


def spectrum_rank(rows,target,identity):
    score_order=lambda v:(-v['score'],v['error_da'],sha256(v['smiles'].encode()).hexdigest())
    if rows!=sorted(rows,key=score_order):raise ValueError('Original rank tie-break changed')
    ids=[identity(r['smiles']) for r in rows];seen={};dedup=[]
    for k,row in zip(ids,rows):
        if k is not None and k not in seen:
            seen[k]=len(seen)+1;dedup.append(row)
    matches=[i for i,k in enumerate(ids) if k==target]
    out=dict(products=len(rows),unique_official_ids=len(seen),raw_smiles_first_rank=None,official_first_archived_rank=None,
             official_rank_after_dedup=None,exact_score_interval=None,exact_score_and_mass_error_interval=None)
    if matches:
        i=matches[0];first=rows[i];s=first['score'];e=first['error_da'];equal=[j+1 for j,v in enumerate(rows) if v['score']==s];tie=[j for j in equal if rows[j-1]['error_da']==e]
        eq=[j for j,v in enumerate(dedup,1) if v['score']==s];same=[j for j in eq if dedup[j-1]['error_da']==e]
        out.update(official_first_archived_rank=i+1,all_official_matching_raw_positions=[x+1 for x in matches],official_rank_after_dedup=seen[target],
                   official_score_interval=[min(eq),max(eq)],official_score_and_mass_interval=[min(same),max(same)],
                   matching_spectrum_score=s,matching_error_da=e,exact_score_interval=[min(equal),max(equal)],exact_score_and_mass_error_interval=[min(tie),max(tie)],
                   winning_match_monomers=first['monomers'],winning_match_catalogs=first['source'])
    return out


def diagnose(labels,archive,identity):
    result={}
    for mid,row in labels.items():
        m=Chem.MolFromSmiles(row['smiles']);Chem.RemoveStereochemistry(m);exact=float(D.CalcExactMolWt(m));truth=identity(row['smiles']);graph=Chem.MolToSmiles(m)
        measured=row.get('measured_neutral') if 'measured_neutral' in row else row['precursor_mz']-retrieve.ION[row['adduct']]
        halves=reverse_halves(m);hs=[dict(smiles=h,key=identity(h)[0],raw_key=Chem.MolToInchiKey(Chem.MolFromSmiles(h))[:14],
                mass=float(D.CalcExactMolWt(Chem.MolFromSmiles(h))),exact_graph_catalogs=set(),official_identity_catalogs=set(),
                observed_window_official_catalogs=set(),observed_window_exact_graph_catalogs=set()) for h in halves]
        status=spectrum_rank(archive[mid],truth,identity);status['raw_smiles_first_rank']=next((i for i,r in enumerate(archive[mid],1) if r['smiles']==graph),None)
        result[mid]=dict(original_id=row['molecule_id'],publication_sample=row['author_sample'],author_level=row.get('author_table_level'),
            truth_key=truth[0],canonical_smiles_metric_key=identity(graph)[0],heavy=truth[1],formula=D.CalcMolFormula(m),raw_key=Chem.MolToInchiKey(m)[:14],
            exact_neutral=exact,observed_neutral=measured,measured_minus_exact_da=measured-exact,
            correct_product_within_observed_window=abs(exact-measured)<=.002+measured*1e-5,
            implied_monomer_mass=(measured+2*retrieve.H)/2,all_heavy_counts_even=all(n%2==0 for _,n in truth[1]),
            strict_representable=bool(hs),correct_halves=hs,old_truth_catalogs=set(),ranking=status)
    return result


def catalog_lookup(cases,identity):
    # The same two complete releases and the same broad metadata window as native retrieval. Truth joins occur only here, after the rank seal.
    targets=[];lookup=defaultdict(list)
    for mid,r in cases.items():
        targets.append(r['exact_neutral']);lookup[r['truth_key']].append((mid,None,r['heavy']))
        for i,h in enumerate(r['correct_halves']):
            targets.append(h['mass']);lookup[h['key']].append((mid,i,identity(h['smiles'])[1]))
    axis=np.array(sorted(targets));checked=Counter();raw_counts=Counter()
    for src,masses,smiles in retrieve.sources():
        raw_counts[src]+=len(masses);good=np.isfinite(masses)&(np.searchsorted(axis,masses-.050001)<np.searchsorted(axis,masses+.050001,'right'))
        for j in np.flatnonzero(good):
            t=smiles[j]
            if not isinstance(t,str) or '.' in t:continue
            m=Chem.MolFromSmiles(t);key=identity(t)
            if key is None or key[0] not in lookup:continue
            checked[src]+=1
            for mid,i,heavy in lookup[key[0]]:
                if key[1]!=heavy:continue
                r=cases[mid]
                if i is None:r['old_truth_catalogs'].add(src);continue
                if not within_parent_scope(m):continue
                h=r['correct_halves'][i];h['official_identity_catalogs'].add(src);exact_graph=canonical(t)==h['smiles']
                if exact_graph:h['exact_graph_catalogs'].add(src)
                measured=r['observed_neutral'];native_product_mass=2*D.CalcExactMolWt(m)-2*retrieve.H
                if abs(float(masses[j])-r['implied_monomer_mass'])<=.05 and abs(native_product_mass-measured)<=.002+measured*1e-5:
                    h['observed_window_official_catalogs'].add(src)
                    if exact_graph:h['observed_window_exact_graph_catalogs'].add(src)
    assert dict(raw_counts)=={'main':710701,'coconut':738793}
    for r in cases.values():
        r['old_truth_catalogs']=sorted(r['old_truth_catalogs'])
        for h in r['correct_halves']:
            for name,value in h.items():
                if isinstance(value,set):h[name]=sorted(value)
    return dict(source_rows=dict(raw_counts),matched_metadata_rows=dict(checked))


def run(tmp,out,whuf_sha,original_sha,coverage_sha,replicate_sha):
    RDLogger.DisableLog('rdApp.*');assert rdBase.rdkitVersion=='2026.03.3';identity=identity_function()
    seal_file=locate('enveda-075-whuf42-dimer-supply','whuf_dimer_seal.json');assert retrieve.digest(seal_file)==whuf_sha
    s=json.loads(seal_file.read_bytes());data=seal_file.with_name('dimer_supply.json.gz');assert s['status']=='sealed' and s['original_archive']['candidates_sha256']==retrieve.digest(data)
    raw=json.loads(gzip.decompress(data.read_bytes()));labels=json.loads((tmp/'whuf_labels.json').read_bytes());assert len(raw)==42 and raw.keys()==labels.keys()
    whuf=diagnose(labels,raw,identity);extra={}
    rp=locate('enveda-075-whuf42-dimer-replicate','whuf_replicate_seal.json');assert retrieve.digest(rp)==replicate_sha
    rs=json.loads(rp.read_bytes());rp_data=rp.with_name('dimer_supply.json.gz');assert retrieve.digest(rp_data)==rs['native']['candidates_sha256']
    mids=rs['members'];gid=rs['group_id'];assert len(mids)==2 and set(mids)<=labels.keys() and len({identity(labels[q]['smiles']) for q in mids})==1
    gtruth=dict(labels[min(mids,key=lambda q:labels[q]['molecule_id'])]);gtruth['measured_neutral']=float(np.median([whuf[q]['observed_neutral'] for q in mids]));grp=diagnose({gid:gtruth},json.loads(gzip.decompress(rp_data.read_bytes())),identity)
    grp[gid]['replicate_original_ids']=[labels[q]['molecule_id'] for q in mids];grp[gid]['replicate_precursors']=[labels[q]['precursor_mz'] for q in mids]
    official={m:r for m,r in whuf.items() if m not in mids};official.update(grp)
    assert len(official)==41 and len({(r['truth_key'],tuple(r['heavy'])) for r in official.values()})==41

    if original_sha:
        base=locate('enveda-075-covalent-homodimer-supply','dimer_seal.json');ab=base.with_name('dimer_supply.json.gz');ar=json.loads(base.read_bytes());assert retrieve.digest(base)==original_sha and retrieve.digest(ab)==ar['candidates_sha256']
        old=json.loads(gzip.decompress(ab.read_bytes()));assert len(old)==172;lbl=json.loads((tmp/'novel_labels.json').read_bytes());assert len(lbl)==2 and all(k.startswith('novel2:') and k in old for k in lbl)
        extra=diagnose(lbl,old,identity)
    inv=catalog_lookup({**whuf,**grp,**extra},identity)
    if coverage_sha:
        cp=locate('enveda-075-whuf0304-isolate-coverage','pure_isolate_coverage.json');cr=json.loads(cp.read_bytes());f=cp.with_name('pure_isolate_coverage_rows.json')
        assert retrieve.digest(cp)==coverage_sha and retrieve.digest(f)==cr['files']['per_query']
        rows={r['molecule_id']:r for r in json.loads(f.read_bytes())};assert set(rows)=={r['original_id'] for r in whuf.values()}
        for r in [*whuf.values(),*grp.values()]:
            old=rows[r['original_id']];assert old['key']==r['truth_key'];r['historic_tiers']={'train':bool(old['train_seen']),'main':bool(old['main_matching_rows']),'pubchem':bool(old['has_pc']),'vt0_measured':bool(old['vt']['observed_window_hits']),'vt0_any_tested':bool(old['vt']['matches'])}
    stats={}
    for tag,group in [('all_unique_identities',list(official.values())),('strict_same_site',[r for r in official.values() if r['strict_representable']]),('other_graphs',[r for r in official.values() if not r['strict_representable']]),('all_42_individual_spectra',list(whuf.values()))]:
        ranks=[r['ranking']['official_rank_after_dedup'] or 0 for r in group];raw_ranks=[r['ranking']['official_first_archived_rank'] or 0 for r in group]
        stats[tag]=dict(n=len(group),unique_truth_keys=len({r['truth_key'] for r in group}),any_nomination=sum(r['ranking']['products']>0 for r in group),
            any_hit=sum(bool(n) for n in ranks),at_1=sum(n==1 for n in ranks),at_5=sum(0<n<=5 for n in ranks),at_25=sum(0<n<=25 for n in ranks),mrr25=(sum(1/n for n in ranks if 0<n<=25)/len(group) if group else None),
            raw_slots_at_1=sum(n==1 for n in raw_ranks),raw_slots_at_5=sum(0<n<=5 for n in raw_ranks),raw_slots_at_25=sum(0<n<=25 for n in raw_ranks),
            old_main=sum('main' in r['old_truth_catalogs'] for r in group),old_coconut=sum('coconut' in r['old_truth_catalogs'] for r in group),old_either=sum(bool(r['old_truth_catalogs']) for r in group),
            new_to_two_frozen_catalogs=sum(bool(n) and not r['old_truth_catalogs'] for n,r in zip(ranks,group)))
    file=out/'whuf_dimer_rows.json';file.write_text(json.dumps(whuf,indent=2,allow_nan=False)+'\n')
    identities_file=out/'whuf_dimer_41_identities.json';identities_file.write_text(json.dumps(official,indent=2,allow_nan=False)+'\n')
    expl=out/'novel2_dimer_diagnostic.json';expl.write_text(json.dumps(extra,indent=2,allow_nan=False)+'\n')
    report=dict(status='scored',denominator=41,measured_scans=42,replicate_pair_seal=replicate_sha,unique_identity_archive_sha256=retrieve.digest(identities_file),whuf_native_seal=whuf_sha,original172_seal=original_sha,external_tier_seal=coverage_sha,source_scan=inv,stats=stats,
                whuf_per_query_sha256=retrieve.digest(file),exploratory_two_sha256=retrieve.digest(expl),strict_positive_rows=[dict(query=m,**r) for m,r in official.items() if r['strict_representable']],
                source_status='Positive FT-21/std94 was identified by reverse graph inspection before launching this blind prediction. Cohort selected and measured beforehand; 42 complete [M+H]+ isolated-material spectra, CC0 peaks + CC BY 4.0 author structure map. FT-21 has author level B2/CNP0116451; no individually independently linked original NMR assignment in the frozen trace. Stereoisomer name not inferred.',
                method='Unchanged candidate ordering by spectrum score, exact precursor error and SMILES SHA. Primary scoring collapses repeated official candidate identities by their first archived slot, consistent with the original 172-query dimer scorer. Raw slots and exact score-only and score-plus-error rank intervals are also reported. Stored catalog membership checked using official identity and heavy composition in source metadata mass neighborhood. Two exploratory motivations were scored separately from WHUF42.')
    (out/'whuf_dimer_result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(stats,flush=True)
