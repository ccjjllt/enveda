"""Retrospective two-edit path witnesses from frozen candidate seeds to missed structures."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import islice
import json
from multiprocessing import get_context
import os
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from edit import fixed_lists, metric, pinned
from historical_edits import edit_products, prepare_seed


MAX_SEEDS = 2
MAX_ATOMS = 80
MAX_TRANSITIONS = 20000
MAX_BRIDGES = 32
NP_SHA = 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
MB_SHA = '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'


@lru_cache(maxsize=12000)
def graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Unparseable evaluation structure')
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=False), CalcMolFormula(mol)


def prepare(text):
    raw = Chem.MolFromSmiles(text)
    if any(a.GetIsotope() for a in raw.GetAtoms()):
        return None, 'isotope'
    canonical, _ = graph(text)
    prepared, reason = prepare_seed(canonical)
    if prepared is not None and prepared[0].GetNumAtoms() > MAX_ATOMS:
        return None, 'heavy_atom_limit'
    return prepared, reason


def neighbors(prepared, formula):
    return edit_products(*prepared, formula, Counter())


def first_neighbors(prepared, formula):
    # Count valid transitions prior to graph de-duplication so budget limits are reproducible.
    items = list(islice(neighbors(prepared, formula), MAX_TRANSITIONS + 1))
    return dict(items[:MAX_TRANSITIONS]), len(items) > MAX_TRANSITIONS


def exercise(task):
    panel, mid, truth, seeds = task
    target, formula = graph(truth)
    prepared, reason = prepare(truth)
    row = dict(panel=panel, molecule_id=mid, selected_seed_ranks=[r for r, _ in seeds],
               target_status=reason, seed_audit=[], witness=None)
    if prepared is None or not seeds:
        return row
    back, row['reverse_transition_cap_reached'] = first_neighbors(prepared, formula)
    row['reverse_unique'] = len(back)
    bridges = []
    for rank, seed in seeds:
        initial, reason = prepare(seed)
        detail = dict(rank=rank, status=reason)
        row['seed_audit'].append(detail)
        if initial is None:
            continue
        forward, capped = first_neighbors(initial, formula)
        detail.update(unique_neighbors=len(forward), transition_cap_reached=capped)
        if target in forward:
            row['witness'] = {'distance': 1, 'seed_rank': rank, 'first_mode': forward[target]}
            return row
        shared = sorted(back.keys() & forward.keys())
        detail['shared_intermediate_graphs'] = len(shared)
        for middle in shared[:MAX_BRIDGES]:
            bridges.append((rank, middle, forward[middle]))
    for rank, middle, first_mode in bridges:
        # An intersection of the two neighborhoods alone does not establish the forward path
        # when canonicalization picks another Kekulé form for the intermediate.
        intermediate, _ = prepare(middle)
        if intermediate is None:
            continue
        for candidate, mode in islice(neighbors(intermediate, formula), MAX_TRANSITIONS):
            if candidate == target:
                row['witness'] = dict(distance=2, seed_rank=rank, middle=middle,
                                      first_mode=first_mode, second_mode=mode)
                return row
    return row


def run(label_path):
    if rdBase.rdkitVersion != '2026.03.3' or sha256(label_path.read_bytes()).hexdigest() != NP_SHA:
        raise ValueError('Wrong metric version or NP labels')
    RDLogger.DisableLog('rdApp.*')
    sources = {'NP60': (label_path, 'truth_key'), 'MB110': (
        pinned('enveda-075b-external-massbank-202611', 'labels.parquet', MB_SHA), 'candidate_id')}
    tasks, totals = [], {}
    for panel, rosters in fixed_lists().items():
        path, key_column = sources[panel]
        labels = pq.read_table(path, columns=['molecule_id', 'truth_smiles', key_column]).to_pylist()
        if len(labels) != len(rosters) or {r['molecule_id'] for r in labels} != rosters.keys():
            raise ValueError('Roster/label mismatch')
        count = Counter(queries=len(labels))
        for r in labels:
            mid, truth = r['molecule_id'], r['truth_smiles']
            key = metric(truth)
            if key.split('|')[0] != r[key_column]:
                raise ValueError('Archived truth key mismatch')
            if key in {metric(s) for s in rosters[mid]}:
                count['existing_hits'] += 1
                continue
            count['final25_misses'] += 1
            formula = graph(truth)[1]
            eligible = [(i, s) for i, s in enumerate(rosters[mid], 1) if graph(s)[1] == formula]
            count['misses_with_true_formula_in_seed_roster'] += int(bool(eligible))
            tasks.append((panel, mid, truth, eligible[:MAX_SEEDS]))
        totals[panel] = count
    with ProcessPoolExecutor(max_workers=min(4,len(os.sched_getaffinity(0))),
                             mp_context=get_context('fork')) as pool:
        rows = list(pool.map(exercise, tasks, chunksize=1))
    for row in rows:
        counts = totals[row['panel']]
        if row['witness']:
            counts[f"witness_{row['witness']['distance']}_hop"] += 1
        counts['target_unsupported'] += int(row['target_status'] != 'supported')
        counts['transition_or_bridge_cap_reached'] += int(row.get('reverse_transition_cap_reached', False) or any(
            s.get('transition_cap_reached', False) or s.get('shared_intermediate_graphs', 0) > MAX_BRIDGES
            for s in row['seed_audit']))
    report = dict(status='complete', endpoint='Verified forward paths to the exact stereo-free truth graph',
                  interpretation='Retrospective diagnostic with the true formula for seed selection and truth graph for reverse search. '
                                 'Witnesses are lower bounds on reachability and are not blind candidate predictions.',
                  max_same_formula_seeds=MAX_SEEDS, max_heavy_atoms=MAX_ATOMS,
                  valid_transition_cap=MAX_TRANSITIONS, bridges_per_seed=MAX_BRIDGES,
                  metrics=totals, cases=rows)
    (Path('/kaggle/working')/'two_hop_oracle.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(totals), flush=True)
