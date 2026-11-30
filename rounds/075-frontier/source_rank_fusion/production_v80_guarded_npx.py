"""Package the scored NPX bypass with a shared, fail-closed runtime guard."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from production import definition
from production_npx import replace_once


HERE = Path(__file__).resolve().parent
BASE_SHA = '6df6856aead2292c3ebfddda942d4c643bf05ff60a23c3db6331a991e5863498'
META_SHA = 'c0fa4a4ba7972fec7e52aba7051fec2c2cf9f38690058d48bf9220a7e3917e72'
SLUG = 'enveda-075-v80-guarded-npx-v4'


def verified_v4_apex(mids, observed, sources, promoted):
    # Only called after the actual APEX transaction and its independent count were written.
    if (sources != {'A', 'B'} or len(set(mids)) != len(mids) or not set(observed) <= set(mids)
            or any(type(value) is not bool for value in observed.values())
            or type(promoted) is not int or sum(observed.values()) != promoted):
        return None
    return observed.copy()


def v4_eligible(processed, library, apex):
    import math

    if not isinstance(apex, dict):
        return frozenset()
    return frozenset(mid for mid in processed if apex.get(mid) is False
                     and type(library.get(mid)) in (float, int) and math.isfinite(library[mid])
                     and library[mid] < .825)


def v4_guard_from_work(work, lists, apex):
    import json
    from pathlib import Path

    import pandas as pd

    try:
        work = Path(work)
        run = json.loads((work / 'v43_execution_receipt.json').read_bytes())
        processed = run['processed_ids']
        if (not isinstance(processed, list) or not processed or len(set(processed)) != len(processed)
                or not set(processed) <= set(lists)):
            return frozenset()
        ev = pd.read_parquet(work / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
        library = dict(ev.groupby(ev.molecule_id.astype(str)).library_max.max().items())
        return v4_eligible(processed, library, apex)
    except Exception:
        # Missing or unverifiable evidence selects the original path for every row.
        return frozenset()


def v4_npx_order(mid, candidates, guarded, reorder):
    return candidates if mid in guarded else reorder(candidates)


def v4_vt_rule(mid, rule, guarded):
    return rule if str(mid) in guarded else {**rule, 'fill': [3, 8]}


def patch_apex(source):
    verify = definition(Path(__file__), 'verified_v4_apex')
    source = replace_once(source, 'def _apex_extlib_overlay(', verify + '\n\ndef _apex_extlib_overlay(')
    source = replace_once(source, '    refs = []  # list of tuples:',
                          '    _v4_loaded, _v4_apex_rows = set(), {}\n    refs = []  # list of tuples:')
    for tag, before, after in (
            ('A', 'if meta_hits and mz_hits and in_hits:', "            print(f'[apex-extlib] Loaded {len(refs)} reference spectra from Source A.')"),
            ('B', "if mb_hits and 'massbank' in mb_hits[0].lower():", "            print(f'[apex-extlib] Total references after Source B: {len(refs)} spectra.')")):
        source = replace_once(source, f'    {before}\n        try:',
                              f'    {before}\n        _v4_source_start = len(refs)\n        _v4_source_errors = 0\n        try:')
        marker = f'                except Exception:\n                    continue\n{after}'
        source = replace_once(source, marker, f'                except Exception:\n                    _v4_source_errors += 1\n                    continue\n'
                              f'            if len(refs) > _v4_source_start and not _v4_source_errors:\n'
                              f'                _v4_loaded.add({tag!r})\n{after}')
    marker = '        except Exception as exc:\n            new_smis = smis'
    source = replace_once(source, marker, '            _v4_apex_rows[mid] = new_smis[:1] != smis[:1]\n\n' + marker)
    marker = 'try:\n    _apex_extlib_overlay()'
    return replace_once(source, marker,
                        "    return verified_v4_apex(sub['molecule_id'].tolist(), _v4_apex_rows, _v4_loaded, promoted_count)\n\n"
                        '_v4_apex = None\ntry:\n    _v4_apex = _apex_extlib_overlay()')


def patch_npx(source):
    helpers = '\n\n'.join(definition(Path(__file__), name) for name in (
        'v4_eligible', 'v4_guard_from_work', 'v4_npx_order'))
    source = replace_once(source, 'def npx_run(', helpers + '\n\n_v4_guarded = frozenset()\n\ndef npx_run(')
    marker = '            lists = {r[0]: r[1].split(";") for r in rows[1:]}'
    source = replace_once(source, marker, marker + '\n            global _v4_guarded\n'
                          '            _v4_guarded = v4_guard_from_work(work, lists, globals().get("_v4_apex"))\n'
                          '            audit["weak_no_apex"] = len(_v4_guarded)')
    return replace_once(source, '                    output[mid] = npx_reorder(cands, p, tab)',
                        '                    output[mid] = v4_npx_order(mid, cands, _v4_guarded,\n'
                        '                                                lambda x: npx_reorder(x, p, tab))')


def patch_vt(source):
    helper = definition(Path(__file__), 'v4_vt_rule')
    source = replace_once(source, 'def _vt_overlay(', helper + '\n\ndef _vt_overlay(')
    return replace_once(source, '            M = vt_core.merge(L, d, VT_RULE)',
                        '            M = vt_core.merge(L, d, v4_vt_rule(mid, VT_RULE, _v4_guarded))')


def patch_c41(source):
    return replace_once(source, '        if mid not in processed:\n',
                        '        if mid not in processed or mid not in _v4_guarded:\n')


def build(base, out):
    notebook = (base / 'experiment.ipynb').read_bytes()
    meta = (base / 'kernel-metadata.json').read_bytes()
    if sha256(notebook).hexdigest() != BASE_SHA or sha256(meta).hexdigest() != META_SHA:
        raise ValueError('The independently sealed v3 input changed')
    book = json.loads(notebook)
    metadata = json.loads(meta)
    before = [''.join(c['source']) for c in book['cells']]
    for i, change in ((15, patch_apex), (21, patch_npx), (23, patch_vt), (24, patch_c41)):
        source = change(before[i])
        compile(source, f'{SLUG}:cell{i}', 'exec')
        book['cells'][i]['source'] = source.splitlines(keepends=True)
    after = [''.join(c['source']) for c in book['cells']]
    raw = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(raw) >= 1_000_000 or [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b] != [15, 21, 23, 24]:
        raise ValueError('The notebook differs outside the four audited cells or exceeds Kaggle size')
    metadata.update(id=f'jiyujia/{SLUG}', title=SLUG)
    packed_meta = (json.dumps(metadata, indent=2) + '\n').encode()
    seal = dict(status='PACKAGED', candidate=metadata['id'], base_v3_sha256=BASE_SHA,
                notebook_sha256=sha256(raw).hexdigest(), metadata_sha256=sha256(packed_meta).hexdigest(),
                cell_sha256={i: sha256(after[i].encode()).hexdigest() for i in (15, 21, 23, 24)},
                new_model_requests=0, competition_submission=False, private=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'experiment.ipynb').write_bytes(raw)
    (out / 'kernel-metadata.json').write_bytes(packed_meta)
    (out / 'candidate_seal.json').write_text(json.dumps(seal, indent=2) + '\n')
    return seal


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.out)))
