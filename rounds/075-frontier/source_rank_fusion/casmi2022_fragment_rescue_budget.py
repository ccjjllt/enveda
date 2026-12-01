"""Transfer the fixed MassBank multi-slot graph rescue to anonymous CASMI2022."""

import argparse
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import casmi2022_c34_inverse_fragment as inverse
import casmi2022_c34_msbuddy_same_account_score as public
import casmi2022_v80_c34_formula_supply as prior
import los_e18057_fpnet_cache as native
import mb110_fragment_rescue_budget as massbank
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
REFS = HERE.parents[2] / 'data/references'
SLUG = 'enveda-075-casmi2022-fragment-rescue-budget'
SEAL = 'casmi2022_fragment_rescue_budget_seal.json'
OFFERS = 'casmi2022_fragment_rescue_budget_offers.json'
RESULT = 'casmi2022_fragment_rescue_budget_score.json'
PROVENANCE = 'final_top5_c41_provenance.json'
POLICY = massbank.POLICY + (
    ' CASMI reuses the already sealed anonymous Orbitrap protonated graph windows. Protect unscored spectra and '
    'retain the original terminal width. Only ranks inside the three ordered top-25 lists are available. Use the '
    'opaque identity hash as the last tie-break and report whether reversing just that tie-break changes any offer.'
)


def validate_source():
    path = checked(file_for(inputs, GRAPH_REF, GRAPH_SEAL), GRAPH_PIN)
    seal = json.loads(path.read_bytes())
    if ((seal['status'], seal['no_labels'], seal['competition_submission'], seal['cases'], seal['positions'])
            != ('sealed', True, False, CASES, 496501)):
        raise ValueError('Unexpected label-free upstream graph seal')
    source = json.loads(checked(path.with_name(GRAPH_ORDERS), seal['plan_sha256']).read_bytes())
    archive = checked(file_for(inputs, ARCHIVE, 'casmi2022_v4.csv'), BLIND_PINS['terminal'])
    stock = stock_lists(archive, BLIND_PINS['terminal'])
    if (source.keys() != stock.keys() or sum(row['count'] for row in source.values()) != 496501
            or sum(row['active'] for row in source.values()) != seal['active']):
        raise ValueError('The upstream graph roster or action ledger changed')
    return source, archive, stock


def offers_for(views, old, slots, reverse=False):
    # This surrogate supplies only the final tie-break of the unchanged MB110 rule.
    keys = sorted({key for order in views.values() for key in order}, reverse=reverse)
    index = {key: i for i, key in enumerate(keys)}
    candidates = {arm: [index[key] for key in order] for arm, order in views.items()}
    orders = rescue_orders(candidates, keys, set(old))
    slots = slots[:min(3, len(orders['coarse']))]
    return slots, {arm: [keys[i] for i in orders[arm][:len(slots)]] for arm in ARMS}


def blind():
    from rdkit import RDLogger

    if any(next(inputs.rglob(name), None) is not None for name in
           (LABEL_FILE, LABEL_MANIFEST, EXPOSURE_FILE, PUBLIC_SEAL)):
        raise ValueError('The prospective rescue must not see labels or the held roster')
    RDLogger.DisableLog('rdApp.*')
    source, archive, stock = validate_source()
    c41 = json.loads(checked(archive.with_name('pc_lists.json'), BLIND_PINS['pc']).read_bytes())
    library = json.loads(checked(archive.with_name(PROVENANCE), PROVENANCE_PIN).read_bytes())['library']
    if c41.keys() != stock.keys() or not library.keys() <= stock.keys():
        raise ValueError('The measured candidate, library and terminal rosters do not bind')
    identify = identity_function()
    ledger, counts, tie_positions = {}, Counter(), Counter()
    for mid, row in sorted(source.items()):
        top = row['top']
        if (set(top) != set(GRAPH_ARMS) or type(row['active']) is not bool or any(
                len(values) != min(25, row['count']) or len(set(values)) != len(values)
                or any(not re.fullmatch('[0-9a-f]{64}', key) for key in values) for values in top.values())):
            raise ValueError('Upstream candidate order or identity hashes changed')
        raw = [identify(value) for value in stock[mid]]
        if None in raw or len(set(raw)) != len(raw):
            raise ValueError('Original terminal candidates are not unique official identities')
        old = [identity_pin(key) for key in raw]
        keep = {identity_pin(key) for literal in c41[mid]['pc'][:3] if (key := identify(literal)) is not None}
        keep.update(top['c34'][:10])
        strength = library.get(mid)
        protected = not isinstance(strength, (int, float)) or not isfinite(strength) or strength >= .825
        available = [slot for slot in SLOTS if slot <= len(old) and old[slot - 1] not in keep]
        if not row['active'] or protected:
            available = []
        views = dict(coarse=top['c34'], real=top['real'], shift=top['shift'])
        slots, selected = offers_for(views, old, available)
        reverse_slots, reverse_selected = offers_for(views, old, available, reverse=True)
        if slots != reverse_slots:
            raise ValueError('An opaque tie-break changed the shared replacement budget')
        tie_diff = {arm: sum(x != y for x, y in zip(selected[arm], reverse_selected[arm], strict=True))
                    for arm in ARMS}
        tie_positions.update(tie_diff)
        counts.update({f'slots_{len(slots)}': 1, 'library_protected': int(protected),
                       'upstream_inactive': int(not row['active']), 'any_tie_sensitive_position': int(any(tie_diff.values()))})
        ledger[mid] = dict(slots=slots, choices=selected, active=row['active'], library_protected=protected,
                           tie_sensitive=sorted(arm for arm, n in tie_diff.items() if n))
    pin = write_report(out / OFFERS, ledger)
    emit(SEAL, dict(status='sealed', cases=len(ledger), competition_submission=False, labels_mounted=False,
                    graph_sha256=GRAPH_PIN, stock_sha256=BLIND_PINS['terminal'], provenance_sha256=PROVENANCE_PIN,
                    offers_sha256=pin, counts=counts, tie_sensitive_positions=tie_positions, policy=POLICY))


def grade():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog('rdApp.*')
    path = checked(file_for(inputs, BLIND_REF, SEAL), RESCUE_PIN)
    seal = json.loads(path.read_bytes())
    if ((seal['status'], seal['cases'], seal['labels_mounted'], seal['graph_sha256'], seal['stock_sha256'])
            != ('sealed', CASES, False, GRAPH_PIN, BLIND_PINS['terminal'])):
        raise ValueError('Wrong fixed blind action ledger')
    actions = json.loads(checked(path.with_name(OFFERS), seal['offers_sha256']).read_bytes())
    audit_path = checked(file_for(inputs, GRADE_PINS['exposure_ref'], EXPOSURE_FILE), GRADE_PINS['exposure'])
    audit = json.loads(audit_path.read_bytes())
    held = json.loads(checked(audit_path.with_name(audit['eligible_ids']['file']), GRADE_PINS['eligible']).read_bytes())
    labels = reproduce_labels(inputs, RELEASE)
    stock = stock_lists(file_for(inputs, ARCHIVE, 'casmi2022_v4.csv'), BLIND_PINS['terminal'])
    if ((audit['status'], audit['blind_roster_sha256'], len(held), len(set(held))) != ('AUDITED', ROSTER_PIN, 42, 42)
            or not set(held) <= labels.keys() or actions.keys() != labels.keys() or stock.keys() != labels.keys()):
        raise ValueError('Independent CASMI eligibility and pinned identities differ')
    identify = identity_function()
    tautomer = rdMolStandardize.TautomerEnumerator()
    rows = defaultdict(list)
    tie_sensitive = Counter()
    for mid in held:
        target = identify(labels[mid])
        keys = [identify(literal) for literal in stock[mid]]
        if target is None or None in keys or len(set(keys)) != len(keys):
            raise ValueError('Metric identity changed during detached grade')
        target, old = identity_pin(target), list(map(identity_pin, keys))
        base = old.index(target) + 1 if target in old else 0
        action = actions[mid]
        slots, picks = action['slots'], action['choices']
        if (len(slots) > 3 or slots != [slot for slot in SLOTS if slot in slots and slot <= len(old)]
                or set(picks) != set(ARMS) or (slots and (action['library_protected'] or not action['active']))):
            raise ValueError('Blind budget or protection failed to bind')
        ranks = [base]
        for arm in ARMS:
            selected = picks[arm]
            if len(selected) != len(slots) or len(set(selected)) != len(slots) or set(selected).intersection(old):
                raise ValueError('An action changed any arm’s membership policy')
            ranks.append(slots[selected.index(target)] if target in selected else (0 if base in slots else base))
        mol = Chem.MolFromSmiles(labels[mid])
        Chem.RemoveStereochemistry(mol)
        scaffold = MurckoScaffold.GetScaffoldForMol(tautomer.Canonicalize(mol))
        cluster = (Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)) if scaffold.GetNumAtoms() else '')
        row = (cluster, ranks)
        rows['all'].append(row)
        rows['stock_hits' if base else 'stock_misses'].append(row)
        if slots:
            rows['acted'].append(row)
        tie_sensitive.update(action['tie_sensitive'])
    if (sum(bool(ranks[0]) for _, ranks in rows['all']), sum(ranks[0] == 1 for _, ranks in rows['all'])) != (23, 7):
        raise ValueError('Pinned measured terminal baseline did not reproduce')
    emit(RESULT, dict(status='scored', cases=len(rows['all']), competition_submission=False,
                      individual_rows_exported=False, blind_sha256=RESCUE_PIN, graph_sha256=GRAPH_PIN, policy=POLICY,
                      held_tie_sensitive_cases=tie_sensitive,
                      metrics={scope: summarize(items) for scope, items in rows.items()}))


def build(stage, output, blind_pin=None):
    receipt = json.loads((REFS / '075-casmi2022-c34-inverse-fragment-2026-12-01.json').read_bytes())['blind']
    prior_run = json.loads((REFS / '075-casmi2022-v80-c34-formula-supply-2026-11-30.json').read_bytes())
    archive = json.loads((REFS / '075-casmi2022-v4-acquisition-stages-2026-11-30.json').read_bytes())
    measured = archive['prediction']['sources']['measured']
    base = prior_run['stages']['blind']['seal']['inputs']
    blind_pins, grade_pins = prior.experiment_pins(base['native_chemistry'])
    if (receipt['kaggle_status'] != 'COMPLETE' or not receipt['readback_source_matches']
            or archive['status'] != 'VERIFIED' or measured['source_ref'] != prior.ARCHIVE
            or measured['files']['pc_lists.json'] != blind_pins['pc']
            or measured['files']['casmi2022_v4.csv'] != blind_pins['terminal']):
        raise ValueError('The graph receipt and exact measured library provenance must be verified first')
    panel = prior.panel
    constants = {key: getattr(panel, key) for key in ('CASES', 'ROSTER_PIN', 'LABEL_FILE', 'LABEL_MANIFEST', 'EXPOSURE_FILE')}
    constants.update(ARCHIVE=prior.ARCHIVE, BLIND_PINS=blind_pins, POLICY=POLICY, ARMS=massbank.ARMS, SLOTS=massbank.SLOTS,
                     GRAPH_REF=receipt['ref'], GRAPH_PIN=receipt['result_sha256'], GRAPH_SEAL=inverse.SEAL,
                     GRAPH_ORDERS=inverse.ORDERS, GRAPH_ARMS=inverse.ARMS, SEAL=SEAL, OFFERS=OFFERS, RESULT=RESULT,
                     PROVENANCE=PROVENANCE, PROVENANCE_PIN=measured['files'][PROVENANCE], PUBLIC_SEAL=public.PUBLIC_SEAL)
    starting = []
    header = ('import csv,json,subprocess,sys,re\nfrom collections import Counter,defaultdict\n'
              'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom io import StringIO\n'
              'from math import isfinite\nfrom pathlib import Path\nimport numpy as np\n'
              'inputs=Path("/kaggle/input");out=Path("/kaggle/working")')
    helpers = [getsource(f) for f in (native.digest, native.mounted, native.checked, prior.file_for, prior.roster,
                                    prior.identity_pin, inverse.stock_lists, inverse.write_report, massbank.emit)]
    kit = run_path(str(FRONTIER / 'virtual_np/build.py'))
    slug = SLUG + '-' + stage
    if stage == 'blind':
        mounts, product = [receipt['ref'], prior.ARCHIVE], SEAL
        helpers += [getsource(f) for f in (validate_source, offers_for, massbank.rescue_orders, blind)] + ['blind()']
    else:
        if not re.fullmatch('[0-9a-f]{64}', blind_pin or ''):
            raise ValueError('Detached grade requires the exact blinded rescue seal SHA-256')
        assets = json.loads((REFS / '075-casmi2022-holdout-assets-2026-11-29.json').read_bytes())
        release = assets['verified_assets']['blind']['manifest']['archive']
        if (assets['status'] != 'VERIFIED' or release != assets['verified_assets']['labels']['manifest']['archive']
                or assets['verified_assets']['labels']['manifest_sha256'] != panel.LABEL_MANIFEST_PIN
                or assets['verified_assets']['blind']['manifest_sha256'] != panel.BLIND_PIN):
            raise ValueError('Public CASMI label source changed')
        constants.update({key: getattr(panel, key) for key in
                          ('BLIND_FILE', 'BLIND_PIN', 'QUERY_PIN', 'LABEL_PIN', 'LABEL_MANIFEST_PIN')})
        constants['RESCUE_PIN'] = blind_pin
        constants.update(BLIND_REF=f'{prior.OWNER}/{SLUG}-blind/1', PUBLIC_REF=public.PUBLIC_REF, MIRROR=prior.MIRROR,
                         GRADE_PINS=grade_pins, RELEASE=release)
        parser = Path(public.acquisition.__file__).read_text().split('\ndef package(destination):', 1)[0]
        starting = [parser, 'public_roster=roster']
        reproduce = getsource(public.reproduce_labels).replace(
            'json.loads(checked(mirror, BLIND_PIN))', 'json.loads(checked(mirror, BLIND_PIN).read_bytes())')
        helpers += [getsource(public.acquisition_key), reproduce, getsource(massbank.summarize), getsource(grade), 'grade()']
        mounts = [constants['BLIND_REF'], public.PUBLIC_REF, prior.MIRROR, prior.ARCHIVE, grade_pins['exposure_ref']]
        product = RESULT
    code = '\n\n'.join((*starting, header, kit['METRIC_BOOTSTRAP'],
                        '\n'.join(f'{key}={value!r}' for key, value in constants.items()),
                        functions(FRONTIER / 'virtual_np/c39_request_cache.py', ('identity_function',)), *helpers)) + '\n'
    compile(code, slug, 'exec')
    metadata = dict(id=f'{prior.OWNER}/{slug}', title=slug, code_file='run.py', language='python',
                    kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                    competition_sources=[], kernel_sources=mounts, dataset_sources=[kit['WHEEL'] + '/1'],
                    docker_image=kit['IMAGE'])
    return write_package(output, metadata, code.encode(), dict(stage=stage, device='CPU', outputs=[product],
                         blind_pin=blind_pin, graph_sha256=receipt['result_sha256']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('blind', 'grade'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--blind-pin')
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
