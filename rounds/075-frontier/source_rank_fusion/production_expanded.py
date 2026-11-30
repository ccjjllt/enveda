"""Build the published Koushik entry with the frozen expanded C41 consensus."""

import argparse
from pathlib import Path

from production import build_candidate, definition

HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-koushik-expanded-c41'


def apply_expanded_rule(work, notebook_started=None):
    import csv
    from io import StringIO
    from time import monotonic, time

    from rdkit import rdBase

    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Unexpected official identity normalizer')
    start = monotonic()
    budget = 600.0
    if notebook_started is not None:
        # Leave two minutes for final notebook export within the nine-hour limit.
        budget = max(0.0, min(budget, 9 * 3600 - 120 - (time() - notebook_started)))
    path = work / 'submission.csv'
    evidence_path = work / 'e004_candidate_inputs.json'
    raw = path.read_bytes()
    reader = csv.DictReader(StringIO(raw.decode('utf-8')))
    if reader.fieldnames != ['molecule_id', 'smiles']:
        raise ValueError('Unexpected submission schema')
    rows = list(reader)
    ids = {row['molecule_id'] for row in rows}
    if not all(ids) or len(ids) != len(rows):
        raise ValueError('Missing or duplicate molecule IDs')
    evidence = json.loads(evidence_path.read_bytes())['pubchem']
    execution = json.loads((work / 'v43_execution_receipt.json').read_bytes())
    processed = set(execution['processed_ids'])
    if (not processed or set(evidence) != processed or not processed <= ids
            or (execution.get('scoring_rerun') and processed != ids)):
        raise ValueError('Post-C41 evidence does not cover the actual processed queries')
    changed = changed_first = added = unresolved = 0
    status = 'applied'
    for row in rows:
        mid = row['molecule_id']
        if mid not in processed:
            continue
        if monotonic() - start >= budget:
            status = 'time_budget_kept_stock'
            break
        stock = row['smiles'].split(';')
        pc = dict(enumerate(evidence[mid]['pc'], 1))
        if not 1 <= len(stock) <= 25 or not all(stock) or len(pc) > 25:
            raise ValueError('Invalid original or PubChem budget')
        before = list(map(identity, stock))
        if None in before or len(set(before)) != len(before):
            unresolved += 1
            continue
        eligible = tuple(dict.fromkeys(key for s in pc.values() if (key := identity(s)) is not None))
        tail = last_five_new(before, eligible)
        after = expanded_consensus(stock, pc, identity)
        keys = list(map(identity, after))
        if (len(keys) != len(before) or len(set(keys)) != len(keys) or set(keys) != set(tail)
                or any(new != old for new, old, key in zip(after, stock, tail, strict=True)
                       if key not in eligible)):
            raise ValueError('Expanded consensus changed membership or a retained non-C41 position')
        if after != stock:
            row['smiles'] = ';'.join(after)
            changed += 1
            changed_first += int(stock[0] != after[0])
            added += len(set(keys) - set(before))
    if monotonic() - start >= budget:
        status = 'time_budget_kept_stock'
    if changed and status == 'applied':
        temporary = work / 'submission.expanded_c41.tmp'
        with temporary.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        if monotonic() - start >= budget:
            temporary.unlink()
            status = 'time_budget_kept_stock'
        else:
            temporary.replace(path)
    if status != 'applied':
        changed = changed_first = added = 0
    result = dict(status=status, rows=len(rows), processed=len(processed), changed_queries=changed,
                  changed_first=changed_first, new_members=added, unresolved_original=unresolved,
                  input_sha256=sha256(raw).hexdigest(), output_sha256=sha256(path.read_bytes()).hexdigest(),
                  pc_source_sha256=sha256(evidence_path.read_bytes()).hexdigest(),
                  new_model_requests=0, seconds=round(monotonic() - start, 3), budget_seconds=budget)
    (work / 'expanded_c41_production_receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result, flush=True)


def source_code():
    definitions = [
        definition(HERE.parent / 'final_slots/audit.py', 'identity'),
        definition(HERE / 'protected_tail.py', 'last_five_new'),
        definition(HERE / 'expanded_consensus.py', 'expanded_consensus'),
        definition(Path(__file__), 'apply_expanded_rule'),
    ]
    return ('from pathlib import Path\nfrom collections import Counter\nfrom functools import lru_cache\n'
            'from hashlib import sha256\nimport json\nfrom rdkit import Chem\n'
            'from rdkit.Chem.MolStandardize import rdMolStandardize\n'
            'TAUTOMER = rdMolStandardize.TautomerEnumerator()\n\n' + '\n\n'.join(definitions)
            + "\napply_expanded_rule(Path('/kaggle/working'), globals().get('NB_T0'))\n")


def build(source, metadata, out, owner):
    build_candidate(source, metadata, out, owner, SLUG, 'expanded-c41-after-vt', source_code())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'metadata', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--owner', default='jiyujia')
    build(**vars(parser.parse_args()))
