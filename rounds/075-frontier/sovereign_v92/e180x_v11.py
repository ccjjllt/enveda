"""E180X 1.1 (with toggleable 1.0 parity): synthetic-library demotion + common-compound exemption.

Demotes non-natural-product synthetic-library structures to the end of each
candidate list without dropping any candidate:
  - Tier A: enveda-180 non-NP structures, plus (in v1.1) non-NP structures
    recorded ONLY by `pluskal_ms2` or ONLY by `drug_plus` (every rank, including
    rank 1).
  - Tier B: other train-only non-NP structures (ranks 2-25 only; rank 1 locked).
  - Common-compound exemption (new in v1.1): any structure present in >= 2
    public training libraries other than `enveda-180` / `enveda-np-examples` is
    never demoted.
"""
from __future__ import annotations

import csv
import io
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

EX_COMMON_MIN = 2
EX_SOLO_A = ("pluskal_ms2", "drug_plus")
EX_CAP_S = 900.0


def ex_sets(
    train_path: Path | str,
    inp: Path | str,
    deadline: float | None = None,
    use_v11: bool = True,
    common_min: int = EX_COMMON_MIN,
    solo_a: tuple[str, ...] = EX_SOLO_A,
) -> tuple[set[str], set[str], dict[str, Any]]:
    import pyarrow.parquet as pq

    t0 = time.monotonic()
    tbl = pq.read_table(str(train_path), columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
    e180 = set(tbl.loc[tbl["ingest_lib"] == "enveda-180", "inchikey14"].dropna())
    other = set(tbl.loc[~tbl["ingest_lib"].isin(["enveda-180", "enveda-np-examples"]), "inchikey14"].dropna())
    nat: set[str] = set()
    found: list[str] = []

    def _find(name: str) -> Path | None:
        hits = sorted(Path(inp).rglob(name), key=lambda p: len(str(p)))
        return hits[0] if hits else None

    pool = _find("pool_meta.parquet")
    if pool is not None:
        pm = pq.read_table(str(pool), columns=["key", "src"]).to_pandas()
        nat |= set(pm.loc[pm["src"] >= 2, "key"])
        found.append("pool_meta")
    npt = _find("natural_products.parquet")
    if npt is not None:
        cols = pq.read_schema(str(npt)).names
        df = pq.read_table(str(npt), columns=[c for c in ("ik14", "scorer_key") if c in cols]).to_pandas()
        for c in df.columns:
            nat |= set(df[c].dropna())
        found.append("natural_products")
    if not found:
        raise FileNotFoundError("no natural-product key table found")
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError("E180X sets over budget")

    if use_v11:
        o = tbl.loc[~tbl["ingest_lib"].isin(["enveda-180", "enveda-np-examples"])].dropna(subset=["inchikey14"])
        nlib = o.groupby("inchikey14")["ingest_lib"].nunique()
        common = set(nlib.index[nlib >= int(common_min)])
        solo = set(
            o.loc[
                o["ingest_lib"].isin(list(solo_a)) & o["inchikey14"].isin(set(nlib.index[nlib == 1])),
                "inchikey14",
            ]
        )
        tier_a = ((e180 - nat) | ((solo - e180) - nat)) - common
        tier_b = ((other - e180) - nat) - common - tier_a
        info = dict(
            version="1.1.0",
            e180=len(e180),
            other=len(other),
            natural=len(nat),
            tier_a=len(tier_a),
            tier_b=len(tier_b),
            common_exempt=len(common - nat),
            solo_to_a=len((solo - e180) - nat),
            tables=found,
            sets_s=round(time.monotonic() - t0, 1),
        )
    else:
        tier_a = e180 - nat
        tier_b = (other - e180) - nat
        info = dict(
            version="1.0.0",
            e180=len(e180),
            other=len(other),
            natural=len(nat),
            tier_a=len(tier_a),
            tier_b=len(tier_b),
            tables=found,
            sets_s=round(time.monotonic() - t0, 1),
        )
    return tier_a, tier_b, info


def ex_keyer():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    cache: dict[str, str | None] = {}

    def key(smi: str) -> str | None:
        if smi not in cache:
            k = None
            try:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    k = Chem.MolToInchiKey(m)[:14] or None
            except Exception:
                k = None
            cache[smi] = k
        return cache[smi]

    return key


def ex_reorder(
    cands: list[str],
    keys: list[str | None],
    tier_a: set[str],
    tier_b: set[str],
    use_b: bool = True,
) -> list[str]:
    a = [k is not None and k in tier_a for k in keys]
    b = [use_b and k is not None and k not in tier_a and k in tier_b for k in keys]
    if not any(a) and not any(b):
        return list(cands)
    idx = list(range(len(cands)))
    head = [] if a[0] else [0]
    rest = idx[1:] if head else idx
    order = (
        head
        + [i for i in rest if not a[i] and not b[i]]
        + [i for i in rest if b[i]]
        + [i for i in rest if a[i]]
    )
    return [cands[i] for i in order]


def ex_run(
    work: Path | str,
    inp: Path | str,
    pipeline_done: bool,
    enabled: bool = True,
    use_v11: bool = True,
    use_tier_b: bool = True,
    cap_s: float = EX_CAP_S,
) -> dict[str, Any]:
    started = time.monotonic()
    version = "1.1.0" if use_v11 else "1.0.0"
    audit: dict[str, Any] = dict(version=version, status="started", use_tier_b=bool(use_tier_b))
    target = Path(work) / "submission.csv"
    try:
        if not enabled:
            audit["status"] = "disabled"
        elif not pipeline_done:
            audit["status"] = "fast commit: original bytes kept"
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode("utf-8"), newline="")))
            if not rows or rows[0] != ["molecule_id", "smiles"]:
                raise ValueError("invalid submission header")
            lists = {r[0]: r[1].split(";") for r in rows[1:]}
            train = sorted(
                Path(inp).rglob("train.parquet"),
                key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))),
            )[0]
            tier_a, tier_b, info = ex_sets(train, inp, deadline=deadline, use_v11=use_v11)
            audit.update(info)
            key = ex_keyer()
            output: dict[str, list[str]] = {}
            stats = dict(lead_a=0, top5_a=0, top5_b=0, flagged_a=0, flagged_b=0, unkeyed=0)
            for mid, cands in lists.items():
                if time.monotonic() > deadline:
                    raise TimeoutError("E180X time budget exhausted")
                keys = [key(s) for s in cands]
                stats["unkeyed"] += sum(k is None for k in keys)
                fa = [k is not None and k in tier_a for k in keys]
                fb = [k is not None and k not in tier_a and k in tier_b for k in keys]
                stats["lead_a"] += int(bool(fa and fa[0]))
                stats["top5_a"] += int(any(fa[:5]))
                stats["top5_b"] += int(any(fb[1:5]))
                stats["flagged_a"] += int(sum(fa))
                stats["flagged_b"] += int(sum(fb[1:]))
                output[mid] = ex_reorder(cands, keys, tier_a, tier_b, use_b=use_tier_b)
            changed = sum(output[m] != lists[m] for m in lists)
            top1 = sum(output[m][0] != lists[m][0] for m in lists)
            audit.update(stats, molecules=len(lists), changed_lists=int(changed), top1_changed=int(top1))
            if changed:
                stream = io.StringIO(newline="")
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["molecule_id", "smiles"])
                writer.writerows((m, ";".join(output[m])) for m in lists)
                after = stream.getvalue().encode("utf-8")
                check = {
                    r[0]: r[1].split(";")
                    for r in list(csv.reader(io.StringIO(after.decode("utf-8"), newline="")))[1:]
                }
                if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                    raise ValueError("candidate permutation check failed")
                if target.read_bytes() != before:
                    raise RuntimeError("submission changed concurrently")
                (Path(work) / "submission_pre_e180x.csv").write_bytes(before)
                tmp = target.with_name("submission.csv.e180x_" + uuid.uuid4().hex)
                with tmp.open("xb") as handle:
                    handle.write(after)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, target)
            audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / "e180x_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    except Exception:
        pass
    return audit
