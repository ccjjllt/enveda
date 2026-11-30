"""Grade frozen MSFlow candidates against the separately curated WHUF identities."""

import json
from hashlib import sha256
from pathlib import Path


PROTON = 1.007276466621


def pinned(path, expected):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f'Unexpected artifact: {path.name}')
    return json.loads(blob)


def mounted(slug, name):
    paths = [p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
    path, = paths
    return path


def grade(inputs, outputs, labels, comparisons):
    from rdkit import Chem, rdBase
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

    identity = identity_function()
    details = {}
    for query, spec in inputs.items():
        scan = spec['spectrum']
        truth = labels[query]
        expected = (truth['key'], tuple(map(tuple, truth['heavy'])))
        if (scan['query_id'] != query or scan['scan_id'] != truth['anonymous_scan'] or
                scan['ion_type'] != '[M+H]+' or identity(truth['author_smiles']) != expected):
            raise ValueError('Author identity does not bind to the anonymous spectrum')
        pred = outputs[query]
        molecules = pred['canonical_candidates']
        if pred['query_id'] != query or (pred['seed'], pred['draws'], pred['steps']) != (85104, 8, 32):
            raise ValueError('Unexpected run identity or decoder budget')
        if len(molecules) != len(set(molecules)) or len(molecules) > 8:
            raise ValueError('Unexpected decoder order or duplicate canonical strings')
        target = float(scan['precursor_mz']) - PROTON
        author_formula = truth['normalized_formula']
        reported = []
        seen = set()
        raw_rank, filtered_rank, next_filtered = None, None, 1
        for rank, smiles in enumerate(molecules, 1):
            mol, key = Chem.MolFromSmiles(smiles), identity(smiles)
            row = dict(rank=rank, smiles=smiles, rdkit_valid=mol is not None, metric_identity_valid=key is not None,
                       metric_identity_match=key == expected)
            if mol is not None:
                mass = CalcExactMolWt(mol)
                formula = CalcMolFormula(mol)
                ppm = (mass-target) / target * 1e6
                neutral_single = Chem.GetFormalCharge(mol) == 0 and len(Chem.GetMolFrags(mol)) == 1
                row.update(formula=formula, blind_formula_match=formula == spec['formula'],
                           author_formula_match=formula == author_formula, exact_mass=mass,
                           neutral_single=neutral_single, signed_mass_error_ppm=ppm, within_10ppm=abs(ppm) <= 10)
                if neutral_single and row['within_10ppm'] and key is not None and key not in seen:
                    seen.add(key)
                    row['rank_among_10ppm_neutral_distinct'] = next_filtered
                    if key == expected:
                        filtered_rank = next_filtered
                    next_filtered += 1
            if row['metric_identity_match'] and raw_rank is None:
                raw_rank = rank
            reported.append(row)
        details[query] = dict(anonymous_scan=scan['scan_id'], source_scan=truth['source_scan'],
                              author_sample=truth['author_sample'], blind_formula=spec['formula'],
                              author_formula=author_formula, blind_formula_correct=spec['formula'] == author_formula,
                              measured_neutral_mass=target, decoder_draws=8, decoder_steps=32,
                              candidate_count=len(reported), eligible_candidate_count=next_filtered-1,
                              rank=raw_rank, rank_10ppm_neutral_distinct=filtered_rank,
                              candidates=reported, matched_other_methods=[row for row in comparisons.get(query, [])
                                                                           if row['blind_formula'] == spec['formula']])
    metrics = {}
    for field in ('rank', 'rank_10ppm_neutral_distinct'):
        ranks = [row[field] for row in details.values()]
        metrics[field] = dict(top1=sum(r == 1 for r in ranks), top5=sum(r is not None and r <= 5 for r in ranks),
                              top25=sum(r is not None and r <= 25 for r in ranks),
                              mrr25=sum(1/r for r in ranks if r is not None and r <= 25) / len(ranks))
    return dict(status='scored', metric_rdkit=rdBase.rdkitVersion, queries=len(details), metrics=metrics, rows=details,
                scope='Exploratory blinded-input diagnostic on prior development identities. Training identity exposure was not audited. Different decoder budgets across methods preclude a comparative performance claim.')


def main(label_text, comparisons, extension_pin):
    labels = json.loads(label_text)
    if sha256(label_text.encode()).hexdigest() != LABEL_SHA:
        raise ValueError('Changed independent author labels')
    smoke = {name: pinned(mounted(SMOKE_SLUG, name), pin) for name, pin in SMOKE_PINS.items()}
    info, spec, pred = (smoke[name] for name in ('readiness.json', 'blind_input.json', 'blind_predictions.json'))
    q = pred['query_id']
    if (info['phase'] != 'decoder_completed' or info['frozen_predictions_sha256'] != SMOKE_PINS['blind_predictions.json'] or
            info['input_payload_sha256'] != SMOKE_PINS['blind_input.json'] or info['candidate_count'] != 4 or
            q != SMOKE_QUERY or len(pred['canonical_candidates']) != info['candidate_count']):
        raise ValueError('Unbound archived v4 input, candidates or completion status')
    if any(spec['source'][key] != expected for key, expected in BLIND_PINS.items()):
        raise ValueError('Archived v4 used different blind parents')
    inputs, outputs = {q: spec}, {q: pred}
    if extension_pin:
        seal = pinned(mounted(EXT_SLUG, 'extension_seal.json'), extension_pin)
        extension = pinned(mounted(EXT_SLUG, 'extension_predictions.json'), seal['predictions_sha256'])
        payload = pinned(mounted(EXT_SLUG, 'extension_blind_inputs.json'), seal['inputs_sha256'])
        weights = lambda receipt: {name: (value['file_id'], value['bytes'], value['sha256'])
                                   for name, value in receipt['weights'].items()}
        if (seal['status'] != 'sealed' or seal['parents'] != payload['source'] or set(extension) != labels.keys()-{q} or
                set(seal['cases']) != set(extension) or weights(seal) != weights(info) or
                any(payload['source'][key] != expected for key, expected in BLIND_PINS.items())):
            raise ValueError('Unexpected paired extension seal')
        cases = {case['spectrum']['query_id']: case for case in payload['cases']}
        if cases.keys() != extension.keys() or any(case['formula_rank'] != 1 for case in cases.values()):
            raise ValueError('The extension changed formula rank or query roster')
        inputs.update(cases)
        outputs.update(extension)
    result = grade(inputs, outputs, labels, comparisons)
    result.update(v4_predictions_sha256=SMOKE_PINS['blind_predictions.json'], extension_seal_sha256=extension_pin,
                  labels_sha256=LABEL_SHA, parent_blind_pins=BLIND_PINS)
    (Path('/kaggle/working') / 'msflow_whuf_grade.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
