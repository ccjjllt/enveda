"""Check the published four outsiders against the original fifth slot using archived predictions only."""
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
import pyarrow.parquet as pq

ROOT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
ARMS = ('release', 'native', 'dreams', 'blend', 'wrong_blend')
STOCK = 'enveda-075b-massbank-pipeline'
DEPTH = 'enveda-075b-massbank-pubchem-depth'
BLIND = 'enveda-075-dreams-fp-probe-mb110'
PANEL = 'enveda-075b-external-massbank-202611'
# The priority controls repeated measurements only. All four values in every comparison
# come from one archived run. Missing nominations keep their original logical slot.
CACHES = ('enveda-075b-massbank-pubchem50', STOCK, 'enveda-075-mb110-fr-rank5-run',
          'enveda-075b-e2-formula-physical')
ORDERS_SHA = 'd3a14b2bdd36d9ea49b107c4cca9fc700baf68f078c94c8a27f8681694dcee3b'
LABEL_SHA = '47a176798e7f145b2d537518f98739974f5a736dcf527af623e5d73df3201419'
TAUT = rdMolStandardize.TautomerEnumerator()


def locate(slug, name, expected=None):
    path, = [p for p in ROOT.rglob(Path(name).name) if slug in p.parts and
             (len(Path(name).parts) == 1 or p.parts[-len(Path(name).parts):] == Path(name).parts)]
    if expected and digest(path) != expected:
        raise ValueError(f'Changed source bytes {slug}/{name}')
    return path


def digest(path):
    with path.open('rb') as src:
        return file_digest(src, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name, content):
    path = OUT / name
    path.write_text(json.dumps(content, allow_nan=False, separators=(',', ':')) + '\n')
    return digest(path)


@lru_cache(maxsize=40000)
def identity(s):
    mol = Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(mol)
    normalized = TAUT.Canonicalize(mol)
    heavy = Counter(a.GetSymbol() for a in normalized.GetAtoms() if a.GetAtomicNum() > 1)
    return Chem.MolToInchiKey(normalized)[:14] + '|' + ','.join(f'{k}:{v}' for k, v in sorted(heavy.items()))


@lru_cache(maxsize=30000)
def formula(s):
    return rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s))


def archive(slug):
    values, spectra, provenance = {}, {}, {}
    pins = STOCK_PINS if slug == STOCK else DEPTH_PINS if slug == CACHES[0] else {}
    for model in ('ice', 'gl'):
        files = {}
        for ending in ('in.json', 'out.json', 'out.json.meta.json'):
            name = f'{model}_work/{model}_{ending}'
            path = locate(slug, name, pins.get(name))
            files[ending] = path
            provenance[name] = digest(path)
        items = read(files['in.json'])
        requests = {x['mid']: x['cands'] for x in items}
        scores = read(files['out.json'])
        meta = read(files['out.json.meta.json'])
        finite = sum(sum(v is not None and isfinite(v) for v in row.values()) for row in scores.values())
        if (len(requests) != len(items) or meta['status'] != 'ok' or finite != meta['n_scored'] or
                meta['n_cands'] != sum(map(len, requests.values())) or set(scores) != set(requests) or
                any(set(scores[m]) != set(c) for m, c in requests.items())):
            raise ValueError('Incomplete archived native predictor scores ' + slug + '/' + model)
        spectra[model] = spectral_array_bytes(files['in.json'])
        values[model] = scores
    return values, spectra, provenance


def make_blind():
    if read(locate(BLIND, 'dreams_native_bits_seal.json'))['orders_sha256'] != ORDERS_SHA:
        raise ValueError('Published blind result changed')
    orders = read(locate(BLIND, 'dreams_native_bits_blind.json', ORDERS_SHA))
    deep = read(locate(DEPTH, 'pc_depth.json', STOCK_PINS['pc_depth.json']))
    baseline = locate(STOCK, 'submission.csv', STOCK_PINS['submission.csv'])
    with baseline.open(newline='') as stream:
        final = {r['molecule_id']: r['smiles'].split(';') for r in csv.DictReader(stream)}
    evidence = pq.read_table(locate(STOCK, 'frozen_candidate_evidence.parquet',
                                     STOCK_PINS['frozen_candidate_evidence.parquet']),
                             columns=['molecule_id','library_max','processed','proxy_gl']).to_pylist()
    eligible = {}
    for r in evidence:
        gate = (r['library_max'] < .90, r['proxy_gl'])
        if not r['processed'] or eligible.setdefault(r['molecule_id'], gate) != gate:
            raise ValueError('Original physical eligibility changed')
    if len(orders) != 110 or not final.keys() == orders.keys() == eligible.keys() == deep.keys():
        raise ValueError('Missing original query IDs')
    archives = {slug: archive(slug) for slug in CACHES}
    raw_reference = archives[STOCK][1]
    rows = {}
    for m, row in orders.items():
        raw = final[m]
        original = [identity(s) for s in raw]
        if len(original) != 25 or row['original'] != original or row['weak'] != eligible[m][0]:
            raise ValueError('Baseline candidate or eligibility mismatch at ' + m)
        by_id = {}
        for s in deep[m]['pc']:
            by_id.setdefault(identity(s), s)
        if list(by_id) != row['complete_c34'] or any(
            len(q) > 4 or len(q) != len(set(q)) or set(q) & set(row['known'])
            for q in row['outsiders'].values()
        ) or set(row['outsiders']) != set(ARMS):
            raise ValueError('Original blind outsider shortlist changed at ' + m)
        incumbent = raw[4]
        same = {}
        for slug, (_, spectra, _) in archives.items():
            same[slug] = all(m in spectra[k] and spectra[k][m] == raw_reference['ice'][m] ==
                             raw_reference['gl'][m] for k in ('ice','gl'))
        active = row['weak'] and not eligible[m][1]
        examined = {}
        for identifier in dict.fromkeys(i for a in ARMS for i in row['outsiders'][a]):
            s = by_id[identifier]
            sources = {}
            for slug, (scores, _, _) in archives.items():
                if not same[slug]:
                    continue
                pairs = [[scores[k].get(m, {}).get(x) for k in ('ice','gl')] for x in (incumbent,s)]
                sources[slug] = pairs
            matches = {slug: pair for slug, pair in sources.items() if all(
                v is not None and isfinite(v) for xs in pair for v in xs)}
            selected = next(iter(matches), None)
            verdicts = {slug: all(y > x for x,y in zip(*pair)) for slug,pair in matches.items()}
            examined[identifier] = dict(smiles=s, formula=formula(s), same_formula=formula(s)==formula(incumbent),
                scores_by_run=sources, comparable=selected, wins=verdicts.get(selected),
                conflicting_verdicts=len(set(verdicts.values()))>1)
        decisions = {}
        for arm in ARMS:
            frozen = row['outsiders'][arm]
            candidates = [k for k in frozen if active and examined[k]['same_formula']]
            first_win = next((k for k in candidates if examined[k]['wins'] is True), None)
            before_win = candidates[:candidates.index(first_win)] if first_win else candidates
            unresolved = [k for k in before_win if examined[k]['comparable'] is None]
            decisions[arm] = dict(ordered=frozen, eligible_formula=candidates, first_cached_win=first_win,
                                  unresolved_earlier=unresolved, determined=not unresolved)
        rows[m] = dict(original=original, incumbent=incumbent, incumbent_formula=formula(incumbent),
                       active=active, exact_spectra=same, examined=examined, arms=decisions)
    return rows, {s: archives[s][2] for s in CACHES}


def adjudicate(rows):
    labels = pq.read_table(locate(PANEL, 'labels.parquet', LABEL_SHA),
                           columns=['molecule_id','truth_smiles','candidate_id']).to_pylist()
    assert len(labels)==110 and {r['molecule_id'] for r in labels} == rows.keys()
    counts = {a: Counter() for a in ARMS}
    cases = {}
    for label in labels:
        m = label['molecule_id']
        truth = identity(label['truth_smiles'])
        if truth.split('|')[0] != label['candidate_id']:
            raise ValueError('Wrong target key')
        row = rows[m]
        original = row['original']
        old = original.index(truth)+1 if truth in original else 0
        info = {}
        for arm, selection in row['arms'].items():
            report = counts[arm]
            candidates = selection['eligible_formula']
            known_win = selection['first_cached_win']
            resolved = selection['determined']
            if old > 0 and truth in selection['ordered']:
                raise ValueError('Outsider found in original list')
            report['queries'] += 1
            report['all_nomination_slots'] += len(selection['ordered'])
            report['gated_same_formula_slots'] += len(candidates)
            report['gated_queries_with_same_formula_slots'] += bool(candidates)
            report['comparable_slots'] += sum(row['examined'][k]['comparable'] is not None for k in candidates)
            report['queries_fully_determined'] += resolved
            report['queries_unresolved'] += not resolved
            report['first_winners_proved'] += resolved and known_win is not None
            report['true_nomination'] += truth in selection['ordered']
            report['true_active_same_formula_nomination'] += truth in candidates
            possible = set(selection['unresolved_earlier'])
            if known_win:
                possible.add(known_win)
            else:
                possible.add(None)
            possible_ranks = set()
            for winner in possible:
                after = list(original)
                if winner:
                    after[4] = winner
                possible_ranks.add(after.index(truth)+1 if truth in after else 0)
            report['true_rank_known'] += len(possible_ranks)==1
            report['provable_slot5_gain'] += old==0 and possible_ranks=={5}
            report['possible_slot5_gain'] += old==0 and 5 in possible_ranks
            report['provable_slot5_loss'] += old==5 and possible_ranks=={0}
            report['possible_slot5_loss'] += old==5 and 0 in possible_ranks
            report['old_rr'] += 1/old if old else 0
            report['lower_rr'] += min(1/r if r else 0 for r in possible_ranks)
            report['upper_rr'] += max(1/r if r else 0 for r in possible_ranks)
            info[arm] = dict(nominated_at=selection['ordered'].index(truth)+1 if truth in selection['ordered'] else 0,
                             determined=resolved, true_rank_options=sorted(possible_ranks))
        cases[m] = dict(original_rank=old, arms=info)
        if any(v['nominated_at'] for v in info.values()):
            cases[m].update(truth=truth, incumbent=row['incumbent'], incumbent_formula=row['incumbent_formula'],
                            active=row['active'], true_nomination_evidence=row['examined'][truth])
    for r in counts.values():
        for key in ('old_rr','lower_rr','upper_rr'):
            r[key.replace('rr','mrr')] = r.pop(key)/110
    return dict(counts=counts, per_query=cases)


def main():
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected official normalizer')
    RDLogger.DisableLog('rdApp.*')
    rows, archive_pins = make_blind()
    blind_sha = write('dreams_cache_blind.json', rows)
    report = adjudicate(read(OUT/'dreams_cache_blind.json'))
    report.update(orders_sha256=ORDERS_SHA, sealed_cache_decisions_sha256=blind_sha,
                  caches=archive_pins, versions={s:1 for s in CACHES}, physical_forward_calls=0,
                  rule='Four sealed outsiders in order. On weak non-proxy queries, replace only rank 5 if exact-formula, both predictors strictly improve using the same archived pair and byte-identical spectra. Unknown earlier pairs yield bounds.')
    write('dreams_cache_result.json', report)
    print(json.dumps(report['counts']),flush=True)


main()
