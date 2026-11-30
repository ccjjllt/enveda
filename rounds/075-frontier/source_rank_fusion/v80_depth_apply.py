"""Apply supplemental, same-spectrum C34 nominations after the v4 ranking."""

from collections import Counter
import csv
from hashlib import sha256
import io
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from deep_c34_pareto import decisions


def finite_score(value):
    return type(value) in (float, int) and isfinite(value)


def apply_depth_scores(slates, plan, ice_scores, gl_scores, *, guarded, identify, formula):
    """Select a rank-six nominee only for a complete, still-current row."""
    queries = plan["queries"]
    if not queries.keys() <= slates.keys():
        raise ValueError("The supplemental requests include IDs absent from the v4 rows")
    selected, details, inventory = dict(slates), {}, Counter()
    for mid, query in queries.items():
        base = slates[mid]
        reason = "protected"
        if mid in guarded:
            if query["base"] != base or len(base) != 25:
                raise ValueError(f"The v4 row changed after its supplemental request: {mid}")
            raw = query["candidates"]
            anchors = query["anchors"]
            identities = {identify(candidate) for candidate in base}
            keys = [identify(candidate["smiles"]) for candidate in raw]
            ranks = [candidate["rank"] for candidate in raw]
            if (not ranks or ranks != sorted(set(ranks)) or ranks[0] < 26 or ranks[-1] > 100
                    or None in keys or len(keys) != len(set(keys)) or identities.intersection(keys)
                    or not anchors or not anchors.keys() <= set(base[:5])
                    or any(len(pair) != 2 or not all(map(finite_score, pair)) for pair in anchors.values())):
                raise ValueError(f"Invalid joint physical inputs or deep candidate budget: {mid}")
            proposed = {candidate["smiles"] for candidate in raw}
            submitted = proposed | anchors.keys()
            ice = ice_scores.get(mid, {})
            gl = gl_scores.get(mid, {})
            reason = "incomplete_supplemental_scores"
            if submitted <= ice.keys() and submitted <= gl.keys():
                if any(value is not None and not finite_score(value)
                       for kind in (ice, gl) for value in (kind[s] for s in submitted)):
                    raise ValueError(f"Invalid supplemental score at {mid}")
                joint = {s: (ice[s], gl[s]) for s in submitted if ice[s] is not None and gl[s] is not None}
                outsiders = [SimpleNamespace(rank=entry["rank"], smiles=entry["smiles"]) for entry in raw]
                orders, proof = decisions(base, outsiders, joint, formula, True)
                treatment = orders["pareto_at6"]
                reason = "no_same_formula_dual_win"
                if proof:
                    nominee = treatment[5]
                    if nominee not in proposed or treatment != base[:5] + [nominee] + base[5:-1]:
                        raise ValueError(f"The depth nominee changed a protected slot or was not requested: {mid}")
                    selected[mid] = treatment
                    reason = "inserted_at6"
                    details[mid] = dict(nominee=nominee, qualified=len(proof),
                                        original_depth=next(entry["rank"] for entry in raw if entry["smiles"] == nominee))
        inventory[reason] += 1
    return selected, dict(inventory), details


def submission_slates(raw):
    tab = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    rows = list(tab)
    slates = {row["molecule_id"]: row["smiles"].split(";") for row in rows}
    if (tab.fieldnames != ["molecule_id", "smiles"] or not rows or len(rows) != len(slates) or not all(slates)
            or any(not values or len(values) > 25 or not all(values) for values in slates.values())):
        raise ValueError("Unexpected original v4 submission columns or molecule IDs")
    return slates


def commit_depth_scores(output, expected_sha256, plan, ice_scores, gl_scores, *, guarded, identify, formula,
                        deadline=float('inf')):
    """Preserve original bytes on a no-op and replace a fully assembled slate atomically."""
    raw = output.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("The original v4 submission bytes changed after preparing supplemental requests")
    slates = submission_slates(raw)
    ranked, counts, changed = apply_depth_scores(slates, plan, ice_scores, gl_scores,
                                                guarded=guarded, identify=identify, formula=formula)
    final = raw
    if changed:
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("molecule_id", "smiles"))
        writer.writerows((mid, ";".join(values)) for mid, values in ranked.items())
        final = stream.getvalue().encode("utf-8")
        with TemporaryDirectory(prefix="c34-depth-", dir=output.parent) as work:
            staged = Path(work) / output.name
            staged.write_bytes(final)
            if output.read_bytes() != raw:
                raise ValueError("The v4 submission changed before the supplemental transaction could commit")
            if monotonic() >= deadline:
                raise TimeoutError("The supplement reached the notebook time limit before committing")
            staged.replace(output)
    return dict(status="applied", input_sha256=digest, output_sha256=sha256(final).hexdigest(),
                cases=len(slates), requested=len(plan["queries"]), counts=counts, changed=changed)
