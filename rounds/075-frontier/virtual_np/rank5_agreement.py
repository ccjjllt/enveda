"""Compare the first dual winner with the strongest worst-model percentile at the same fifth slot."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import fsum, isfinite
from pathlib import Path
from zipfile import ZipFile

NP_BASE = 'jiyujia/enveda-075-np-recall-reseal/2'
NP_SNAP = 'jiyujia/enveda-075-c39-snapshot-t4/1'
NP_OLD = 'jiyujia/enveda-075-final-native-outsider-np60/1'
NP_POOL = 'jiyujia/enveda-075-full-main-unseen/1'
NP_CONTROL = '9c3003a666e8f3d8cb6301bd8b8a96d691329e33b41b44fa99a616335ba49d2e'
NP_FIRST = 'b1718e0da96d77350cf34275990a3e35ca0c68b97237342c8c7b466a05361250'
NP_LABELS = 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
MB_LABELS = 'jiyujia/enveda-075b-external-massbank-202611/1'
MB_LABEL_SHA = '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
MB_PLAN = 'jiyujia/enveda-075-mb110-fr-rank5-plan/1'
MB_PLAN_SHA = '89f48d0515272c7ce9f975eeb3303204c8c010b691b917a889cdba1ee647d5db'
MB_RUN = 'jiyujia/enveda-075-mb110-fr-rank5-run/1'
RULE = ('Among finite same-formula candidates that strictly beat the incumbent on both models, maximize the '
        'lower of the two within-query midrank percentiles, then their sum, then preserve nomination order. '
        'The percentile reference is all comparable nominees plus the incumbent; no thresholds are fitted.')


def slug(panel, stage):
    return f'enveda-075-{panel}-rank5-agreement-{stage}'


def mounted(root, ref, filename):
    name = ref.split('/')[1]
    path, = (p for p in root.rglob(filename) if name in p.parts)
    return path


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Changed input: {path.name}')
    return raw


def write(path, data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode() + b'\n'
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def choose(base, nominees, scores, eligible, formula):
    incumbent = base[4] if len(base) >= 5 else None
    target = formula(incumbent) if incumbent else None
    valid = {s:v for s,v in scores.items() if all(x is not None and isfinite(x) for x in v)}
    anchor = valid.get(incumbent)
    reference = [valid[s] for s in [incumbent, *nominees] if s in valid and target and formula(s) == target]
    first, winner, best = None, None, None
    evidence = []
    for pos, candidate in enumerate(nominees, 1):
        values = valid.get(candidate)
        comparable = bool(target and candidate in valid and target == formula(candidate) and anchor is not None)
        delta = [v-a for v,a in zip(values, anchor)] if comparable else None
        percentiles = [(sum(r[m] < values[m] for r in reference) + 0.5 * sum(r[m] == values[m] for r in reference))
                       / len(reference) for m in (0,1)] if comparable else None
        passes = bool(eligible and delta and all(d > 0 for d in delta))
        if passes:
            if first is None:
                first = candidate
            key = (min(percentiles), sum(percentiles))
            if best is None or key > best:
                best, winner = key, candidate
        evidence.append(dict(nomination=pos, smiles=candidate, joint_score=values, score_minus_incumbent=delta,
                             model_percentiles=percentiles, accepted_by_both=passes))
    return dict(incumbent=incumbent, incumbent_scores=anchor, enabled=eligible, first=first or incumbent,
                worst_percentile=winner or incumbent, nominees=evidence)


def np_inputs(inputs):
    from allocate_c39_shadow import SOURCE_CHANNELS, read_shortlist
    from c39_request_cache import identity_function
    from final_native_top5 import LIBRARY_THRESHOLD, formula, native_evidence, original_inputs

    identity = identity_function()
    archive = mounted(inputs, NP_BASE, 'baseline.zip')
    original, ledgers, request, scores, budgets, _ = original_inputs(
        mounted(inputs, NP_SNAP, 'c39_snapshot_receipt.json').parent, archive)
    with ZipFile(archive) as z:
        known_slates = json.loads(z.read('four_source_lists.json'))
    known = {m: {identity(s) for s in list(initial) + [s for src in SOURCE_CHANNELS for s in known_slates[m][src]]}
             for m, initial in original.items()}
    nominees = read_shortlist(mounted(inputs, NP_POOL, 'unseen_relist_receipt.json').parent, known, identity, 'unseen')
    control = json.loads(checked(mounted(inputs, NP_OLD, 'top5_final.json'), NP_CONTROL))
    old = json.loads(checked(mounted(inputs, NP_OLD, 'rank5_final.json'), NP_FIRST))
    for mid, base in control.items():
        listing = [v.smiles for v in nominees[mid]]
        audit, paired = native_evidence(mid, set(base) | set(listing), request, scores, budgets['cases'][mid]['predictor_budget'])
        left, right = audit['ice']['values'], audit['gl']['values']
        joint = {s: (left[s], right[s]) for s in left.keys() & right.keys()}
        result = choose(base, listing, joint, paired and ledgers[mid]['library_max'] < LIBRARY_THRESHOLD, formula)
        yield 'unseen', mid, base, old[mid], result


def mb_inputs(inputs):
    from c39_request_cache import population
    from final_native_top5 import formula

    plan_path = mounted(inputs, MB_PLAN, 'mb110_fr_rank5_plan.json')
    plan = json.loads(checked(plan_path, MB_PLAN_SHA))
    run_path = mounted(inputs, MB_RUN, 'mb110_fr_rank5_run.json')
    run = json.loads(run_path.read_bytes())
    if run['status'] != 'sealed' or run['plan_sha256'] != MB_PLAN_SHA or run['native_device'] != 'cpu':
        raise ValueError('Sealed native run does not match the planned requests')
    base = json.loads(checked(run_path.with_name('historical_final.json'), plan['files']['historical_final.json']))
    native_inputs, native_scores = {}, {}
    for model in ('ice','gl'):
        folder = run_path.parent / (model + '_work')
        native_inputs[model] = population(json.loads((folder / (model+'_in.json')).read_bytes()))
        native_scores[model] = json.loads((folder / (model+'_out.json')).read_bytes())
    if native_inputs['ice'] != native_inputs['gl']:
        raise ValueError('Native model inputs differ across models')
    for arm in ('c34','fr'):
        reqfile = arm + '_requests.json'
        reqs = population(json.loads(checked(plan_path.with_name(reqfile), plan['files'][reqfile])))
        oldfile = arm + '_final.json'
        original = json.loads(checked(run_path.with_name(oldfile), run['files'][oldfile]))
        for mid, before in base.items():
            req = reqs.get(mid)
            listing = req['cands'][1:] if req else []
            if req:
                combined = native_inputs['ice'][mid]
                if (req['spectra'] != combined['spectra'] or req['cands'][0] != before[4]
                        or not set(req['cands']) <= set(combined['cands'])):
                    raise ValueError(f'Nomination request differs from native replay: {mid}/{arm}')
            left, right = [native_scores[model].get(mid,{}) for model in ('ice','gl')]
            joint = {s: (left[s],right[s]) for s in left.keys() & right.keys()}
            yield arm, mid, before, original[mid], choose(before, listing, joint, bool(req), formula)


def blind(inputs, out, panel):
    result = {}
    for arm, mid, base, original, decision in (np_inputs(inputs) if panel=='np60' else mb_inputs(inputs)):
        first = list(base)
        if len(base) >= 5:
            first[4] = decision['first']
        if first != original:
            raise ValueError(f'First winner differs from archived blind output: {panel}/{arm}/{mid}')
        result.setdefault(arm,{})[mid] = dict(base=base, **decision)
    size = 60 if panel=='np60' else 110
    if any(len(rows)!=size for rows in result.values()):
        raise ValueError('Archive population mismatch')
    digest = write(out/'rank5_agreement_choices.json', result)
    summary=dict(panel=panel, status='sealed', candidates_sha256=digest, rule=RULE, fresh_predictions=0,
                 arms={arm:dict(molecules=len(rows), first_equals_archive=len(rows),
                                changed_winner=sum(r['first']!=r['worst_percentile'] for r in rows.values()),
                                nominees=sum(len(r['nominees']) for r in rows.values())) for arm,rows in result.items()})
    write(out/'rank5_agreement_seal.json',summary)
    print(summary,flush=True)


def score(inputs, out, panel, reference, seal_sha, np_labels):
    import pyarrow.parquet as pq
    from c39_request_cache import identity_function

    identity = identity_function()
    path = mounted(inputs,reference,'rank5_agreement_seal.json')
    manifest = json.loads(checked(path,seal_sha))
    if manifest['panel'] != panel or manifest['rule'] != RULE or manifest['status'] != 'sealed':
        raise ValueError('Rule or population changed')
    data = json.loads(checked(path.with_name('rank5_agreement_choices.json'),manifest['candidates_sha256']))
    labels = np_labels if panel=='np60' else mounted(inputs,MB_LABELS,'labels.parquet')
    label_sha = NP_LABELS if panel=='np60' else MB_LABEL_SHA
    checked(labels,label_sha)
    truth = {r['molecule_id']:identity(r['truth_smiles']) for r in pq.read_table(labels,columns=['molecule_id','truth_smiles']).to_pylist()}
    records,metrics = [], {}
    policies = ('base','first','worst_percentile')
    for arm, queries in data.items():
        if set(truth)!=set(queries) or None in truth.values():
            raise ValueError('Unknown validation truth or changed identity')
        rows = []
        for mid,r in sorted(queries.items()):
            row=dict(arm=arm,molecule_id=mid,winner_changed=r['first']!=r['worst_percentile'],
                     both_pass=sum(c['accepted_by_both'] for c in r['nominees']))
            for name in policies:
                listing=list(r['base'])
                if name!='base' and len(listing)>=5: listing[4]=r[name]
                row[name+'_rank']=next((i for i,s in enumerate(listing,1) if identity(s)==truth[mid]),0)
            rows.append(row)
        records.extend(rows)
        rr=lambda rank: 1/rank if rank else 0.
        stats={}
        for name in policies:
            ranks=[r[name+'_rank'] for r in rows]
            stats[name]=dict(top1=ranks.count(1),top5=sum(0<r<=5 for r in ranks),top25=sum(r>0 for r in ranks),
                             mrr25=fsum(map(rr,ranks))/len(ranks))
        pairs={}
        for control in ('first','base'):
            before,after=control+'_rank','worst_percentile_rank'
            pairs['vs_'+control]=dict(delta_mrr25=fsum(rr(r[after])-rr(r[before]) for r in rows)/len(rows),
                improved=[r['molecule_id'] for r in rows if rr(r[after])>rr(r[before])],
                worsened=[r['molecule_id'] for r in rows if rr(r[after])<rr(r[before])])
        metrics[arm]=dict(molecules=len(rows),winner_changes=sum(r['winner_changed'] for r in rows),policies=stats,comparisons=pairs)
    buf=StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    csvdata=buf.getvalue().encode()
    (out/'rank5_agreement_per_query.csv').write_bytes(csvdata)
    result=dict(status='scored',panel=panel,blind_run=reference,blind_seal_sha256=seal_sha,labels_sha256=label_sha,
                choices_sha256=manifest['candidates_sha256'],per_query_sha256=sha256(csvdata).hexdigest(),
                fresh_predictions=0,arms=metrics)
    write(out/'rank5_agreement_metrics.json',result)
    print(result,flush=True)


def build(panel, stage, output, seal, np_labels, version):
    from build import IMAGE,METRIC_BOOTSTRAP,WHEEL,pack

    if panel=='np60':
        mounts=[NP_BASE,NP_SNAP,NP_OLD,NP_POOL]
    else:
        mounts=[MB_PLAN,MB_RUN]
    reference='jiyujia/'+slug(panel,'blind')+'/'+str(version)
    src=Path(__file__)
    modules={src.name:pack(src.read_bytes()),'c39_request_cache.py':pack(src.with_name('c39_request_cache.py').read_bytes())}
    if stage=='blind':
        modules['final_native_top5.py']=pack(src.with_name('final_native_top5.py').read_bytes())
        if panel=='np60':
            modules['allocate_c39_shadow.py']=pack(src.with_name('allocate_c39_shadow.py').read_bytes())
        invoke=f'blind(inputs, out, {panel!r})'
    else:
        receipt=json.loads(seal.read_bytes())
        if receipt['status']!='sealed' or receipt['panel']!=panel or receipt['rule']!=RULE:
            raise ValueError('Expected a completed blind seal for this exact rule')
        if panel=='np60':
            modules['np_labels.parquet']=pack(checked(np_labels,NP_LABELS))
        mounts=[reference]+([MB_LABELS] if panel=='mb110' else [])
        invoke=f"score(inputs, out, {panel!r}, {reference!r}, {sha256(seal.read_bytes()).hexdigest()!r}, tmp/'np_labels.parquet')"
    code=f'''import base64, hashlib, subprocess, sys, tempfile, zlib
from pathlib import Path
inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
{METRIC_BOOTSTRAP}
with tempfile.TemporaryDirectory(prefix='rank5-choices-') as d:
    tmp=Path(d)
    for name,(blob,digest) in {modules!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if hashlib.sha256(raw).hexdigest()!=digest: raise ValueError('Changed bundled input: '+name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    from rank5_agreement import blind,score
    {invoke}
'''
    compile(code,slug(panel,stage),'exec')
    output.mkdir(exist_ok=True,parents=True)
    (output/'run.py').write_text(code)
    name=slug(panel,stage)
    meta=dict(id='jiyujia/'+name,title=name,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=IMAGE,kernel_sources=mounts,
              dataset_sources=[WHEEL],competition_sources=[])
    (output/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return sha256(code.encode()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',choices=('np60','mb110'))
    parser.add_argument('stage',choices=('blind','score'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seal',type=Path)
    parser.add_argument('--np-labels',type=Path)
    parser.add_argument('--version',type=int,default=1)
    print(build(**vars(parser.parse_args())))
