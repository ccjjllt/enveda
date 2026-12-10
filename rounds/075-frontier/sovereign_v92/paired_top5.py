"""Compare same-formula candidates with the incumbent using scan and fragment scores."""

from frag_phys_magma import prepare_query_scans, score_query_against_table
from paired_scan_overlay import _fragment_confirms, _has_independent_support


MASS_OFFSETS_DA = (-0.37, -0.19, 0.19, 0.37)
TOP5_ARMS = ('raw_rank2', 'shift_corrected_rank2', 'raw_top5', 'shift_corrected_top5')


def _fragment_scores(tables, scan):
    usable = prepare_query_scans([scan])
    if not usable:
        return [None] * len(tables), [None] * len(tables)
    mz, intensity, precursor, negative = usable[0]
    decoys = [[(mz + offset, intensity, precursor, negative)] for offset in MASS_OFFSETS_DA]
    raw = [score_query_against_table(table, usable)[2] if table is not None else None for table in tables]
    corrected = []
    for table, score in zip(tables, raw):
        if score is None:
            corrected.append(None)
        else:
            background = sum(score_query_against_table(table, scan)[2] for scan in decoys) / len(decoys)
            corrected.append(max(0.0, score - background))
    return raw, corrected


def _vote_for_pair(rows, pair, index, adjudicate):
    paired = [dict(scan, score_a=scores[0], score_b=scores[index]) for scan, scores in rows]
    return adjudicate(pair, paired)[1]


def select_challengers(scans, candidates, ranks, tables, scorer, condition, adjudicate):
    """Return the earliest supported challenger rank per arm, or zero to keep the list."""
    neural, raw_frag, corrected_frag = [], [], []
    for scan in scans:
        if condition(scan) is None:
            continue
        neural.append((scan, scorer.score_candidates([scan], candidates)))
        raw, corrected = _fragment_scores(tables, scan)
        raw_frag.append((scan, raw))
        corrected_frag.append((scan, corrected))

    winners = dict.fromkeys(TOP5_ARMS, 0)
    for index, rank in enumerate(ranks[1:], 1):
        pair = [candidates[0], candidates[index]]
        if not _has_independent_support(_vote_for_pair(neural, pair, index, adjudicate)['groups']):
            continue
        for name, physical in (('raw', raw_frag), ('shift_corrected', corrected_frag)):
            if _fragment_confirms(_vote_for_pair(physical, pair, index, adjudicate)):
                if rank == 2:
                    winners[f'{name}_rank2'] = rank
                if not winners[f'{name}_top5']:
                    winners[f'{name}_top5'] = rank
    return winners
