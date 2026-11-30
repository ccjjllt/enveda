"""Score structure coverage of sealed measured-parent proposals, including original final-list misses."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import pyarrow.parquet as pq
from c39_request_cache import identity_function


def frozen_cases(slug, seal_sha):
    path, = [p for p in Path('/kaggle/input').rglob('analog_supply_seal.json') if slug in p.parts]
    if sha256(path.read_bytes()).hexdigest() != seal_sha:
        raise ValueError('Changed blind seal')
    seal = json.loads(path.read_bytes())
    raw = path.with_name('analog_supply_blind.json').read_bytes()
    if seal['status'] != 'sealed' or sha256(raw).hexdigest() != seal['sha256']:
        raise ValueError('Missing sealed output')
    return json.loads(raw), seal


def grade(tmp, out, slug, seal_sha):
    frozen, seal = frozen_cases(slug, seal_sha)
    previous = {r['query']:r for r in json.loads((tmp/'previous.json').read_bytes())}
    if set(previous) != set(frozen):
        raise ValueError('Different frozen populations')
    identity = identity_function()
    rows = []
    for panel, size in [('np60',60),('mb110',110)]:
        truth = pq.read_table(tmp/(panel+'.parquet'), columns=['molecule_id','truth_smiles']).to_pylist()
        if len(truth) != size or len({r['molecule_id'] for r in truth}) != size:
            raise ValueError('Unexpected scored cohort')
        for item in truth:
            mid = panel+':'+item['molecule_id']
            target = identity(item['truth_smiles'])
            old = previous[mid]
            if target is None:
                raise ValueError('Missing official identity')
            for route, case in frozen[mid].items():
                candidates = list(dict.fromkeys(x for x in map(identity,case['products']) if x is not None))
                pos = candidates.index(target)+1 if target in candidates else 0
                rows.append(dict(panel=panel,query=mid,route=route,eligible_parents=case['eligible_parents'],
                                 selected_parents=len(case['selected']),candidate_count=len(candidates),enumeration_rank=pos,
                                 original_rank=old['original_rank'],original_all_source_miss=old['all_source_miss'],
                                 original_vt_window_hit=old['match'],top_parent_score=case['selected'][0]['score'] if case['selected'] else None))
    report = {}
    for panel in ('np60','mb110'):
        panel_rows = [r for r in rows if r['panel']==panel]
        panels = {}
        for route in ('strict','identity_only','strict_diagnostic','identity_diagnostic'):
            group = [r for r in panel_rows if r['route']==route]
            def summary(g):
                return dict(queries=len(g),has_parent=sum(r['eligible_parents']>0 for r in g),
                            has_products=sum(r['candidate_count']>0 for r in g),
                            produced_truth=sum(r['enumeration_rank']>0 for r in g),
                            first25=sum(0<r['enumeration_rank']<=25 for r in g),
                            hit_queries=[r['query'] for r in g if r['enumeration_rank']])
            panels[route] = dict(all=summary(group),
                original_misses=summary([r for r in group if not r['original_rank']]),
                all_source_misses=summary([r for r in group if r['original_all_source_miss']]),
                absent_from_vt_window_and_original=summary([r for r in group if not r['original_rank'] and not r['original_vt_window_hit']]))
        report[panel] = panels
    per = out/'analog_supply_rows.csv'
    with per.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = dict(status='scored',panels=report,seal_sha256=seal_sha,blind_sha256=seal['sha256'],
                  per_query_sha256=sha256(per.read_bytes()).hexdigest(),
                  scope='Products of three experimentally retrieved analog parents. Ties among site isomers have stable hash order. Enumeration coverage only; no benchmark-derived site or score weights.')
    (out/'analog_supply_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(report,flush=True)


def grade_novel(tmp, out, slug, seal_sha):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    frozen, seal = frozen_cases(slug, seal_sha)
    if seal['queries'] != 2 or seal['scans'] != 3 or 'anonymous_query_sha256' not in seal:
        raise ValueError('Expected the public anonymous 2-identity input')
    labels = json.loads((tmp/'labels.json').read_bytes())
    official = json.loads((tmp/'official_reference.json').read_bytes())
    if set(frozen) != {'novel2:'+k for k in labels} or len(official) != 3:
        raise ValueError('Different scoring population')
    identity = identity_function()
    enum = rdMolStandardize.TautomerEnumerator()
    rows = []
    for query, label in labels.items():
        ref = [official[k] for k in label['source_spectra'].values()]
        if not ref or any(v != ref[0] or v['raw_inchikey'] != label['author_full_inchikey'] for v in ref):
            raise ValueError('CT/MS records do not resolve to one verified identity')
        target = (ref[0]['key'], tuple((k,int(n)) for k,n in ref[0]['heavy']))
        for route, case in frozen['novel2:'+query].items():
            candidates = list(dict.fromkeys(k for k in map(identity, case['products']) if k is not None))
            related = 0
            for parent in case['selected']:
                mol = Chem.MolFromSmiles(parent['smiles'])
                Chem.RemoveStereochemistry(mol)
                core=MurckoScaffold.GetScaffoldForMol(enum.Canonicalize(mol))
                value=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else ''
                related += int(value == ref[0]['scaffold'])
                if identity(parent['smiles']) == target:
                    raise ValueError('Query was exposed among the selected source structures')
            row=dict(query=query, compound=label['compound'], route=route, selected_parents=len(case['selected']),
                     eligible_parents=case['eligible_parents'], selected_on_same_scaffold=related,
                     candidate_count=len(candidates),enumeration_rank=candidates.index(target)+1 if target in candidates else 0)
            if 'product_parent_ranks' in case:
                positions=[rank for s,rank in zip(case['products'],case['product_parent_ranks'],strict=True) if identity(s)==target]
                row.update(distinct_parent_identities=case['unique_parent_identities'], first_generating_parent_rank=min(positions, default=0))
            rows.append(row)
    path=out/'analog_supply_rows.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result=dict(status='scored',queries=2,scans=3,rows=rows,seal_sha256=seal_sha,blind_sha256=seal['sha256'],
                per_query_sha256=sha256(path.read_bytes()).hexdigest(),scope='Two externally verified 2026 structures outside the frozen catalogs. Only anonymous measured spectra and public references were used in ranking. Hash order within a generated parent does not resolve modification sites.')
    (out/'analog_supply_result.json').write_text(json.dumps(result,indent=2)+'\n')
