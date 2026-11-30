"""Prepare identical ICE and GL requests for eligible C34 rank 26–100 reserves."""

from collections.abc import Mapping
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import monotonic


_DEPTH_PC_FIELDS = ('pc', 'pc_fz', 'pc_keys')


def _depth_finite_score(value):
    return type(value) in (int, float) and isfinite(value)


def _depth_literals(values):
    return all(isinstance(value, str) and bool(value) for value in values)


def _depth_accepted_requests(path, spectral_array_bytes):
    path = Path(path)
    items = json.loads(path.read_bytes())
    if not isinstance(items, list):
        raise ValueError(f'Expected a list of accepted native requests in {path.name}')
    spectra = spectral_array_bytes(path)
    candidates, nonempty_spectra = {}, {}
    for item in items:
        mid, cands = item['mid'], item['cands']
        if (not isinstance(mid, str) or not mid or mid in candidates or not isinstance(cands, list)
                or not _depth_literals(cands) or len(cands) != len(set(cands))):
            raise ValueError(f'Invalid accepted native request in {path.name}: {mid!r}')
        candidates[mid] = set(cands)
        if item['spectra']:
            nonempty_spectra[mid] = spectra[mid]
    if candidates.keys() != spectra.keys():
        raise ValueError(f'Native candidate and spectrum rosters differ in {path.name}')
    return candidates, nonempty_spectra


def _depth_pc_tail(stock, depth):
    """Return the original tail after establishing exact C34 head and mass parity."""
    for row in (stock, depth):
        if (not isinstance(row, Mapping) or not _depth_finite_score(row.get('target'))
                or any(not isinstance(row.get(field), list) for field in _DEPTH_PC_FIELDS)):
            return None
        if (any(len(row[field]) != len(row['pc']) for field in _DEPTH_PC_FIELDS)
                or not _depth_literals(row['pc']) or not all(_depth_finite_score(score) for score in row['pc_fz'])):
            return None
    head_size = len(stock['pc'])
    depth_size = len(depth['pc'])
    if not (head_size == min(25, depth_size) and depth_size <= 100 and stock['target'] == depth['target']
            and all(stock[field] == depth[field][:head_size] for field in _DEPTH_PC_FIELDS)):
        return None
    return depth['pc'][25:100]


def _depth_request_row(mid, cands, spectra):
    mid_json = json.dumps(mid, ensure_ascii=False).encode('utf-8')
    cands_json = json.dumps(cands, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return b'{"mid":' + mid_json + b',"spectra":' + spectra + b',"cands":' + cands_json + b'}'


def prepare_depth_requests(slates, guarded, stock_pc, depth_pc, known_by_source, ice_in, gl_in,
                           ice_scores, gl_scores, *, identify, formula, spectral_array_bytes, gl_proxy_mids=(),
                           deadline=float('inf')):
    """Build one JSON payload to write verbatim to both supplement request paths.

    The score mappings must come from the physical outputs for the supplied original request paths.
    Supply proxy query IDs from the v4 audit in ``gl_proxy_mids``. ``known_by_source[mid]`` must cover
    every original candidate source and any other old request for that query. It is a flat iterable
    of literal SMILES. ``identify`` and ``formula`` are the official identity and exact formula
    functions from the existing production rule. Inject the existing raw-byte ``spectral_array_bytes``.

    ``queries`` contains only requested IDs, the unchanged v4 slate, original joint anchor scores,
    ranked candidates, and the accepted spectral byte hash. ``request_bytes`` requests new scores
    for the anchors and deep candidates together. ``skipped`` explains guarded IDs without requests.
    """
    guarded = set(guarded)
    proxy = set(gl_proxy_mids)
    queries, skipped, rows = {}, {}, []
    if not guarded:
        return dict(queries=queries, request_bytes=b'[]\n', skipped=skipped)

    ice_cands, ice_spectra = _depth_accepted_requests(ice_in, spectral_array_bytes)
    gl_cands, gl_spectra = _depth_accepted_requests(gl_in, spectral_array_bytes)
    for mid in sorted(guarded):
        if monotonic() >= deadline:
            raise TimeoutError('The notebook budget ran out while preparing C34 supplemental requests')
        if mid in proxy:
            skipped[mid] = 'proxy_gl'
            continue
        raw_spectra = ice_spectra.get(mid)
        if raw_spectra is None or raw_spectra != gl_spectra.get(mid):
            skipped[mid] = 'missing_or_different_native_spectra'
            continue
        base = slates.get(mid)
        if not isinstance(base, (list, tuple)) or len(base) != 25 or not _depth_literals(base):
            skipped[mid] = 'invalid_v4_slate'
            continue
        slate_keys = {identify(smiles) for smiles in base}
        if None in slate_keys or len(slate_keys) != 25:
            skipped[mid] = 'invalid_v4_slate'
            continue

        stock, depth = stock_pc.get(mid), depth_pc.get(mid)
        tail = _depth_pc_tail(stock, depth)
        if tail is None:
            skipped[mid] = 'unverified_c34_head'
            continue
        if not tail:
            skipped[mid] = 'empty_c34_tail'
            continue
        old = known_by_source.get(mid)
        if old is None or isinstance(old, (str, bytes)):
            skipped[mid] = 'missing_old_candidate_union'
            continue
        old = tuple(old)
        if not _depth_literals(old):
            skipped[mid] = 'invalid_old_candidate_union'
            continue

        ice, gl = ice_scores.get(mid, {}), gl_scores.get(mid, {})
        if not (isinstance(ice, Mapping) and isinstance(gl, Mapping)):
            skipped[mid] = 'invalid_native_scores'
            continue
        anchors, anchor_formulas = {}, set()
        for smiles in base[:5]:
            if (smiles not in ice_cands[mid] or smiles not in gl_cands[mid]
                    or not _depth_finite_score(ice.get(smiles)) or not _depth_finite_score(gl.get(smiles))):
                continue
            anchor_formula = formula(smiles)
            if anchor_formula:
                anchors[smiles] = [ice[smiles], gl[smiles]]
                anchor_formulas.add(anchor_formula)
        if not anchors:
            skipped[mid] = 'no_finite_same_literal_anchor'
            continue

        occupied = set(old) | set(stock['pc']) | ice_cands[mid] | gl_cands[mid]
        seen = slate_keys | {identify(smiles) for smiles in occupied}
        candidates = []
        for rank, smiles in enumerate(tail, start=26):
            key = identify(smiles)
            if key is None or key in seen:
                continue
            seen.add(key)
            candidate_formula = formula(smiles)
            if candidate_formula in anchor_formulas:
                candidates.append(dict(rank=rank, smiles=smiles, formula=candidate_formula))
        if not candidates:
            skipped[mid] = 'no_novel_same_formula_candidate'
            continue

        queries[mid] = dict(base=list(base), candidates=candidates, anchors=anchors,
                            spectra_sha256=sha256(raw_spectra).hexdigest())
        rows.append(_depth_request_row(mid, [*anchors, *(row['smiles'] for row in candidates)], raw_spectra))

    return dict(queries=queries, request_bytes=b'[' + b','.join(rows) + b']\n', skipped=skipped)
