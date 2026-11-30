"""Compare the author's individual and consensus encoders on fixed E180121 candidates."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path
import sys


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFERENCES = HERE.parents[2] / 'data/references'
OWNER = 'jiyujia'
SLUG = 'enveda-075-mvp-e180121-consensus'
PREDICTIONS = 'mvp_e180121_predictions.json'
SEAL = 'mvp_e180121_prediction_seal.json'
RESULT = 'mvp_e180121_result.json'
ROWS = 'mvp_e180121_rows.csv'
PAIRED = 112
SCORE_FIELDS = ('individual', 'consensus', 'wrong_individual', 'wrong_consensus')
ARMS = ('c41', *SCORE_FIELDS, 'c41_consensus_rrf', 'c41_consensus_keep_head')
POLICY = (
    'Fix all 25 archived C41 structures. Apply the author MVP binned checkpoint to each measured '
    'scan and to the author consensus transform over all measured scans of an anonymous query. '
    'Aggregate individual-scan molecule cosines by their mean. For both spectrum paths, use '
    'preselected different-molecule spectra matching adduct and collision-energy sequence as '
    'the paired control, retaining each recipient precursor and number of scans. Use C41 order '
    'for ties. Additional arms use equal RRF(25) and optionally protect the C41 first slot.'
)


def geometry():
    scans = read_scans()
    donors = matching_donors(scans)
    representatives = {q: min(group, key=lambda r: (abs(r['collision_energy_ev'][0] - 40), r['spectrum_id']))
                       for q, group in scans.items()}
    slots = first_formula_slots(representatives)
    if (slots.keys() != scans.keys() or len(donors) != PAIRED or sum(map(len, scans.values())) != SCANS):
        raise ValueError('The archived C41 candidates or measured spectra changed')
    return scans, donors, slots


def model_requests(scans, donors, slots):
    def query_spectra(receiving, source):
        return [dict(mz=item['ms2_mzs'], intensity=item['ms2_normalized_intensities'],
                     precursor_mz=target['precursor_mz']) for target, item in zip(receiving, source, strict=True)]

    return {
        q: dict(candidates=slots[q]['c41'], measured=query_spectra(group, group),
                wrong=query_spectra(group, scans[donors[q]['id']]) if q in donors else None)
        for q, group in scans.items()
    }


def ranked_orders(stock, raw, paired):
    from math import isfinite

    if (len(stock) != BUDGET or set(raw) != set(SCORE_FIELDS)
            or any((raw[key] is not None) != (paired or key in SCORE_FIELDS[:2]) for key in SCORE_FIELDS)):
        raise ValueError('MVP scores do not match the fixed candidate and wrong-spectrum rosters')
    indices = range(len(stock))
    model = {}
    for key in SCORE_FIELDS:
        values = raw[key]
        if values is None:
            model[key] = None
            continue
        if len(values) != BUDGET or any(type(value) not in (float, int) or not isfinite(value) for value in values):
            raise ValueError(f'Invalid MVP candidate cosine scores in {key}')
        model[key] = sorted(indices, key=lambda slot: (-values[slot], slot))
    consensus = {slot: rank for rank, slot in enumerate(model['consensus'], 1)}
    merged = sorted(indices, key=lambda slot: (-(1 / (26 + slot) + 1 / (25 + consensus[slot])), slot))
    orders = dict(c41=indices, **model, c41_consensus_rrf=merged,
                  c41_consensus_keep_head=[0] + [slot for slot in merged if slot])
    return {arm: [stock[slot] for slot in order] if order is not None else None for arm, order in orders.items()}


def predict(out, pins):
    from time import monotonic
    from mvp_runtime import score_bundle

    began = monotonic()
    scans, donors, slots = geometry()
    requests = model_requests(scans, donors, slots)
    raw, execution = score_bundle(inputs, pins['assets_ref'], pins['asset_seal'], requests)
    if raw.keys() != requests.keys():
        raise ValueError('The author encoder did not score the original E180121 query roster')
    predictions = {
        q: dict(stock=request['candidates'], scores=raw[q], donor=donors.get(q),
                orders=ranked_orders(request['candidates'], raw[q], q in donors),
                scans=[scan['spectrum_id'] for scan in scans[q]])
        for q, request in requests.items()
    }
    digest = emit(out / PREDICTIONS, predictions)
    emit(out / SEAL, dict(status='sealed', cases=CASES, scans=SCANS, paired=PAIRED, budget=BUDGET,
                         arms=list(ARMS), query_sha256=QUERY, c41_sha256=C41, c34_sha256=C34,
                         prediction_sha256=digest, inputs=pins, execution=execution,
                         device='cpu', policy=POLICY, seconds=round(monotonic()-began, 2)))
    print(f'MVP scores sealed for {len(predictions)} fixed query slates', flush=True)


def groups_report(rows):
    pairs = [row for row in rows if row['wrong_consensus'] is not None]
    metrics = {arm: summary(pairs if arm.startswith('wrong_') else rows, arm, 'c41')
               for arm in ARMS if pairs or not arm.startswith('wrong_')}
    measured = {'consensus_vs_individual': summary(rows, 'consensus', 'individual')}
    if pairs:
        measured.update(consensus_vs_wrong=summary(pairs, 'consensus', 'wrong_consensus'),
                        individual_vs_wrong=summary(pairs, 'individual', 'wrong_individual'))
    return dict(cases=len(rows), paired=len(pairs), metrics=metrics, contrasts=measured)


def grade(out, ref, pin, inputs_used, labels):
    from rdkit import RDLogger
    from c39_request_cache import identity_function

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    archive = mounted(ref.split('/')[1], SEAL)
    seal = checked(archive, pin)
    if (seal['status'], seal['cases'], seal['scans'], seal['paired'], seal['budget'], seal['query_sha256'],
            seal['c41_sha256'], seal['c34_sha256']) != ('sealed', CASES, SCANS, PAIRED, BUDGET, QUERY, C41, C34):
        raise ValueError('The MVP prediction seal does not bind the held-out query and C41 inventory')
    if seal['arms'] != list(ARMS) or seal['inputs'] != inputs_used or seal['policy'] != POLICY or seal['device'] != 'cpu':
        raise ValueError('The MVP author assets or spectrum comparison changed')
    frozen = checked(archive.with_name(PREDICTIONS), seal['prediction_sha256'])
    label_path = mounted(labels['ref'].split('/')[1], 'e180121_score_only_labels_seal.json')
    label_seal = checked(label_path, labels['seal'])
    if (label_seal['status'], label_seal['cases'], label_seal['query_sha256'], label_seal['label_sha256']) != (
            'sealed', CASES, QUERY, labels['table']):
        raise ValueError('The independent E180121 label release changed')
    gold = checked(label_path.with_name('e180121_score_only_labels.json'), labels['table'])
    scans, donors, slots = geometry()
    if not frozen.keys() == slots.keys() == gold.keys() == CONTROL.keys():
        raise ValueError('E180121 held-out label roster differs from the sealed model requests')
    rows = []
    for q, case in frozen.items():
        label = gold[q]
        truth = identify(label['smiles'])
        key, atoms = label['official_identity']
        donor = donors.get(q)
        if (truth != (key, tuple(tuple(atom) for atom in atoms)) or not label['identity_disjoint']
                or case['stock'] != slots[q]['c41'] or case['donor'] != donor
                or case['scans'] != [scan['spectrum_id'] for scan in scans[q]]):
            raise ValueError(f'Changed spectrum, candidate inventory or identity at {q}')
        orders = ranked_orders(case['stock'], case['scores'], q in donors)
        if orders != case['orders']:
            raise ValueError(f'The sealed author model scores do not reproduce the order for {q}')
        rank = {arm: next((i for i,s in enumerate(order, 1) if identify(s) == truth), 0)
                     if order is not None else None for arm,order in orders.items()}
        scaffold = label['generic_scaffold']
        shared = bool(donor and scaffold and scaffold == gold[donor['id']]['generic_scaffold'])
        row = dict(molecule_id=q, scaffold=scaffold or 'acyclic:'+key, scaffolds_disjoint=label['scaffold_disjoint'],
                   scans=len(scans[q]), donor=donor['id'] if donor else None, donor_same_scaffold=shared, **rank)
        if (row['c41'], row['scaffold'], row['scaffolds_disjoint'], row['scans'], row['donor'], shared) != CONTROL[q]:
            raise ValueError(f'Independent C41 control differs at {q}')
        rows.append(row)
    strata = dict(all=rows, multiple_scans=[row for row in rows if row['scans'] > 1],
                  single_scan=[row for row in rows if row['scans'] == 1],
                  scaffold_disjoint=[row for row in rows if row['scaffolds_disjoint']],
                  c41_truth_present=[row for row in rows if row['c41']],
                  paired_different_scaffold=[row for row in rows if row['donor'] and not row['donor_same_scaffold']])
    target = out / ROWS
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    emit(out / RESULT, dict(status='scored', cases=len(rows), prediction_ref=ref, prediction_seal_sha256=pin,
                            rows_sha256=digest(target), labels=labels, c41_control_sha256=CONTROL_PIN,
                            groups={key: groups_report(value) for key,value in strata.items() if value},
                            scope='Fixed E180121 development slate. Checkpoint training-set exposure is unaudited.'))


def build(out, assets_ref, asset_seal, prediction_ref=None, prediction_seal=None):
    sys.path[:0] = [str(FRONTIER / p) for p in ('formula_fiddle', 'source_rank_fusion', 'ultrams')]
    import catalog_e180121_pubchem as prior
    import cr1_e180121 as pairs
    from e180121_score import stock_control
    from real_trace_build import functions

    if (not re.fullmatch(r'jiyujia/[a-z0-9-]+/[1-9][0-9]*', assets_ref)
            or not re.fullmatch(r'[0-9a-f]{64}', asset_seal)):
        raise ValueError('Pin the exact verified private MVP acquisition version and output seal')
    common = run_path(str(FRONTIER/'virtual_np/build.py'))
    inputs_used = dict(assets_ref=assets_ref, asset_seal=asset_seal, spectra=prior.BLIND, candidates=prior.BASE)
    constants = {name: getattr(prior,name) for name in ('BASE','BLIND','CASES','SCANS','ENERGY_COUNTS','MANIFEST',
                                                         'QUERY','ION','C34','C41','BUDGET')}
    constants.update({name:globals()[name] for name in ('PREDICTIONS','SEAL','RESULT','ROWS','PAIRED','SCORE_FIELDS',
                                                       'ARMS','POLICY')})
    constants['MATCH_DA'] = pairs.MATCH_DA
    parts = [getsource(getattr(prior,name)) for name in ('checked','digest','emit','hill','mounted','blind_query',
                                                         'first_formula_slots')]
    parts += [getsource(fn) for fn in (pairs.read_scans,pairs.matching_donors,geometry,ranked_orders)]
    identity = ('from collections import Counter\nfrom functools import lru_cache\n' +
                functions(FRONTIER/'virtual_np/c39_request_cache.py', ['identity_function']))
    modules = {'c39_request_cache.py':identity}
    if prediction_ref is None:
        slug = SLUG
        mounts = [assets_ref, prior.BLIND, prior.BASE]
        modules['mvp_runtime.py'] = (HERE/'runtime.py').read_text()
        modules['mvp_acquire.py'] = (HERE/'acquire.py').read_text()
        parts += [getsource(fn) for fn in (model_requests, predict)]
        call = f'predict(out,{inputs_used!r})'
        files = [PREDICTIONS, SEAL]
    else:
        if (not re.fullmatch(rf'{OWNER}/{SLUG}/[1-9][0-9]*',prediction_ref)
                or not re.fullmatch(r'[0-9a-f]{64}',prediction_seal or '')):
            raise ValueError('Pin the exact completed MVP prediction version and seal')
        slug = SLUG+'-score'
        label = json.loads((REFERENCES/'075-e180121-catalog-pool-2026-11-28.json').read_bytes())
        if label['scorer_status'] != 'COMPLETE' or label['label_seal']['query_sha256'] != prior.QUERY:
            raise ValueError('The independently scored labels differ from the frozen E180121 query')
        labels = dict(ref=label['scorer'],seal=label['result']['score_only_label_seal_sha256'],
                      table=label['label_seal']['label_sha256'])
        constants['CONTROL'], constants['CONTROL_PIN'] = stock_control()
        mounts = [prediction_ref, prior.BLIND, prior.BASE, labels['ref']]
        parts += [functions(FRONTIER/'source_rank_fusion/npx_head_protection.py',['summary']),
                  getsource(groups_report), getsource(grade)]
        call = f'grade(out,{prediction_ref!r},{prediction_seal!r},{inputs_used!r},{labels!r})'
        files = [RESULT, ROWS]
    for name, source in modules.items():
        compile(source,name,'exec')
    header = ('import csv,json,os,re,subprocess,sys,tempfile\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import sha256\nfrom pathlib import Path\n'
              "inputs=Path('/kaggle/input')\nout=Path('/kaggle/working')\n")
    launch = f'''with tempfile.TemporaryDirectory(prefix='mvp-e180121-') as folder:
    for name, text in {modules!r}.items():
        (Path(folder)/name).write_text(text)
    sys.path.insert(0,folder)
    {call}
'''
    program = '\n\n'.join([header,common['METRIC_BOOTSTRAP'],
                           '\n'.join(f'{k}={v!r}' for k,v in constants.items()),*parts,launch])
    compile(program,slug,'exec')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(program)
    metadata = dict(id=f'{OWNER}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
                    is_private=True,enable_gpu=False,enable_internet=False,competition_sources=[],kernel_sources=mounts,
                    dataset_sources=[common['WHEEL']+'/1'],docker_image=common['IMAGE'])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return dict(ref=metadata['id'],runtime_sha256=sha256(program.encode()).hexdigest(),mounts=mounts,artifacts=files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--assets-ref',required=True)
    parser.add_argument('--asset-seal',required=True)
    parser.add_argument('--prediction-ref')
    parser.add_argument('--prediction-seal')
    print(json.dumps(build(**vars(parser.parse_args()))))
