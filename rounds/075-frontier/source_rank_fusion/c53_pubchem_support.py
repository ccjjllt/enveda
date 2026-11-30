"""Prespecified C53 placement using agreement from the archived C41 list."""

ARM = 'c41_supported_rank2'
POLICY = (
    'For the original Engine2 donor, keep rank two if its metric identity is also on the archived C41 '
    'PubChem list. Otherwise use the identical donor at rank five when the C41 list is available and '
    'the slate reaches five. Missing or unresolved C41 evidence retains rank two. Only the separate '
    'PubChem branch counts as agreement. Keep the original list membership and first rank. '
    'Measure C53 alone and report C41 availability, C52 membership and formula strata.'
)


def support_for(active, donor, head, stock, pubchem, identify):
    if not active or len(stock) < 5:
        return {'support': 'inactive' if not active else 'short', 'formula': 'unavailable'}
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    molecules = [Chem.MolFromSmiles(literal) for literal in (donor, head)]
    formula = 'unavailable'
    if all(mol is not None for mol in molecules):
        donor_formula, head_formula = map(CalcMolFormula, molecules)
        formula = 'same_formula' if donor_formula == head_formula else 'different_formula'

    candidates = pubchem.get('pc') if isinstance(pubchem, dict) else None
    if not isinstance(candidates, list):
        return {'support': 'unknown', 'formula': formula}
    keys = [identify(literal) for literal in candidates if isinstance(literal, str) and literal and literal != 'CCO']
    support = 'unknown'
    if keys and None not in keys:
        support = 'supported' if identify(donor) in keys else 'unsupported'
    return {'support': support, 'formula': formula}


def selected_groups(rows):
    selected = [row for row in rows if row['active']]
    groups = {'all': rows, 'author_selected': selected}
    for support in ('supported', 'unsupported', 'unknown', 'short'):
        groups[support] = [row for row in selected if row['support'] == support]
    groups['outside_c52'] = [row for row in selected if row['external']]
    groups['inside_c52'] = [row for row in selected if not row['external']]
    for formula in ('same_formula', 'different_formula'):
        groups[formula] = [row for row in selected if row['formula'] == formula]
    return groups
