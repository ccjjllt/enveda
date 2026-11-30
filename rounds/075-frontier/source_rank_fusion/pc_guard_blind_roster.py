"""Freeze a RIKEN FT blind query roster before generating any v80 rankings."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path


DEVELOPMENT = '075-v80-pc-near-factorial-2026-11-28.csv'
LIBRARY = '075-riken-library-replication-2026-11-28.json'
QUERY_REF = 'jiyujia/enveda-075-riken-fp-uniq-freeze/1'
QUERY_SHA = '04980e75c9827b1852aaa5de50342d1d371c17cf8e3461cabf3660a9f464b2cd'
DEVELOPMENT_SHA = '817db5ab7e863721c4efe31babde7ac7469fbb19a4704d1b43c32ffaf4ac49e0'
LIBRARY_SHA = '599f75161a20ff002fde87668662ebff31005d7f0f8a594c2ad6e3cffa87145c'
SALT = 'enveda-075-riken-ft-protonated-pc-stock-near-20261129/'
STRATA = {'weak': 64, 'strong': 16}
THRESHOLD = .825


def read_pinned(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Unexpected source bytes for {path.name}')
    return raw


def excluded_scaffolds(references):
    raw = read_pinned(references / DEVELOPMENT, DEVELOPMENT_SHA)
    rows = list(csv.DictReader(StringIO(raw.decode())))
    if Counter(row['panel'] for row in rows) != {'np60': 60, 'mb110': 110, 'e18057': 57}:
        raise ValueError('The retrospective query count changed')
    scopes = {'acyclic', '', *(row['scaffold'] for row in rows)}
    return {sha256(core.encode()).hexdigest() for core in scopes}


def select(references, query_ids, protonated_ids, excluded_molecule_ids=()):
    excluded = excluded_scaffolds(references)
    raw = read_pinned(references / LIBRARY, LIBRARY_SHA)
    cases = json.loads(raw)['result']['per_query']
    if len(cases) != 619 or set(cases) != query_ids:
        raise ValueError('The anonymous spectra and historical library profile have different rosters')
    order = sorted(cases, key=lambda mid: sha256((SALT + mid).encode()).digest())
    available, kept = Counter(), Counter()
    selected, used = {}, set()
    for mid in order:
        core = cases[mid]['scaffold_hash']
        if core in excluded or mid not in protonated_ids or mid in excluded_molecule_ids:
            continue
        cosine = cases[mid]['leader_cosine']
        if type(cosine) not in (float, int) or not math.isfinite(cosine):
            continue
        stratum = 'strong' if cosine >= THRESHOLD else 'weak'
        available[stratum] += 1
        if core not in used and kept[stratum] < STRATA[stratum]:
            selected[mid] = dict(scaffold_sha256=core, surrogate_reference_stratum=stratum)
            used.add(core)
            kept[stratum] += 1
    if kept != STRATA:
        raise ValueError(f'Fixed distinct-scaffold quotas were not met: {dict(kept)} from {dict(available)}')
    return selected, dict(available)


def freeze(queries, out, references):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = read_pinned(queries, QUERY_SHA)
    table = pq.read_table(BytesIO(raw))
    spectra = table.to_pylist()
    query_ids = {row['molecule_id'] for row in spectra}
    protonated = [row for row in spectra if row['adduct'] == '[M+H]+' and row['ionization_mode'] == 'positive']
    selected, available = select(references, query_ids, {row['molecule_id'] for row in protonated})
    filtered = [row for row in protonated if row['molecule_id'] in selected]
    per_query = Counter(row['molecule_id'] for row in filtered)
    if set(per_query) != set(selected) or max(per_query.values()) > 3:
        raise ValueError('Unexpected protonated scan population')
    out.mkdir(parents=True, exist_ok=False)
    blind = out / 'riken_pc_guard_queries.parquet'
    pq.write_table(pa.Table.from_pylist(filtered, schema=table.schema), blind)
    sample = out / 'sample_submission.csv'
    with sample.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('molecule_id', 'smiles'))
        writer.writerows((mid, 'CCO') for mid in sorted(selected))
    seal = dict(source=QUERY_REF, source_sha256=QUERY_SHA, development_sha256=DEVELOPMENT_SHA,
                library_profile_sha256=LIBRARY_SHA, salt=SALT, cases=len(selected), scans=len(filtered),
                available=available, strata=STRATA, threshold=THRESHOLD, roster=selected,
                query_sha256=sha256(blind.read_bytes()).hexdigest(),
                placeholder_sha256=sha256(sample.read_bytes()).hexdigest())
    (out / 'riken_pc_guard_roster.json').write_text(json.dumps(seal, indent=2, sort_keys=True) + '\n')
    return {k: seal[k] for k in ('cases', 'scans', 'available', 'strata', 'query_sha256')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--references', type=Path, default=Path(__file__).resolve().parents[3] / 'data/references')
    print(json.dumps(freeze(**vars(parser.parse_args()))))
