"""Measure the attainable MRR of the frozen library peak-pair gate on Kaggle."""

import argparse
import ast
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import learned_peak_pairs as base


HERE = Path(__file__).resolve().parent
SLUG = f'{base.SLUG}-held-ceiling'
BLIND_REF = f'{base.OWNER}/{base.SLUG}-prep-blind/{base.PREPARATION_VERSION}'
RESULT = 'peak_pairs_held_ceiling.json'
SCOPE = (
    'Resolve official held identities from the frozen blind roster. Measure fixed-reference coverage and the exact '
    'best and worst possible improvement of one existing weak same-formula swap. Compare the pre-existing rarity '
    'control and wrong-spectrum raw cosine while freezing the measured pool and gate. Export only aggregates.'
)


def audit(inputs, out, spec):
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Official metric RDKit is required to reproduce held identities')
    held, data, source = read_preparation(inputs, spec, 'blind')
    count = source['coverage']['spectra_pairs']
    views = read_arrays(data, count, ('real', 'wrong', 'zero'))
    intervals = {r['offset'] for r in held.values()} | {r['control_offset'] for r in held.values() if r['masked_control']}
    train = pq.ParquetFile(source_train(inputs))
    raw = fetch(train, intervals, META_COLUMNS)
    describe = chemistry_factory()
    scored = []
    for mid, row in held.items():
        entry = raw[row['offset']]
        profile, device = describe(entry['normalized_smiles']), channel(entry)
        if profile is None or device is None:
            raise ValueError('Missing held profile or measured instrument family')
        truth, scaffold, fold, formula, _ = profile
        if (not fold or scaffold != row['scaffold'] or device[0] != row['source']
                or mid != code_hash('anonymous-query/' + str(SEED) + '/' + str(row['offset']))[:24]):
            raise ValueError('The independent official identity does not bind the same held query')
        paired = row['masked_control']
        if paired:
            donor = raw[row['control_offset']]
            other = describe(donor['normalized_smiles'])
            if (other is None or not other[2] or other[0] == truth or other[1] == scaffold
                    or channel(donor) != device or donor['adduct'] != entry['adduct']
                    or abs(donor['precursor_mz'] - entry['precursor_mz']) > entry['precursor_mz'] * 1.000001e-5):
                raise ValueError('Wrong measured spectrum is outside the sealed source, scaffold or ppm gate')
        ids, formulas = row['candidate_ids'], row['formulas']
        stock = list(range(row['size']))
        cut = slice(row['start'], row['start'] + row['size'])
        g = views['real'][2][cut]
        cosine = g[:, 0]
        if (len(ids) != len(formulas) or len(ids) != len(stock) or len(set(ids)) != len(ids)
                or np.any(cosine[1:] > cosine[:-1] + 1e-7)):
            raise ValueError('The sealed candidate identities do not align to measured cosine order')
        correct = ids.index(truth) if truth in ids else None
        if correct is not None and formulas[correct] != formula:
            raise ValueError('Canonical formula differs from the sealed candidate formula')
        protected = bool(stock and cosine[0] >= LOCK)
        options = [i for i in stock[1:5] if not protected and formulas[i] == formulas[0]
                   and cosine[i] >= cosine[0] - .15]

        best, worst = stock.copy(), stock.copy()
        if correct in options:
            best[0], best[correct] = best[correct], best[0]
        if correct == 0 and options:
            last = options[-1]
            worst[0], worst[last] = worst[last], worst[0]
        rarity = rank_slate(cosine, formulas, cosine + .20 * g[:, -1])
        wrong = rank_slate(cosine, formulas, views['wrong'][2][cut, 0]) if paired else stock
        ranks = {arm: slate.index(correct) + 1 if correct is not None else 0
                 for arm, slate in dict(cosine=stock, rarity=rarity, wrong=wrong, oracle=best, adverse=worst).items()}
        scored.append(dict(scaffold=scaffold, source=row['source'], paired=paired, protected=protected,
                           size=len(stock), eligible=bool(options), **ranks))
    if len(scored) != source['coverage']['usable'] or sum(r['paired'] for r in scored) != source['coverage']['held_wrong_controls']:
        raise ValueError('The aggregate census differs from the completed blind preparation')

    strata = {'overall': scored, 'unprotected': [r for r in scored if not r['protected']],
              'paired_wrong_10ppm': [r for r in scored if r['paired']]}
    strata.update({s: [r for r in scored if r['source'] == s] for s in HELD_QUERY})
    results = {}
    for name, rows in strata.items():
        arms = ('cosine', 'rarity', 'oracle', 'adverse') + (('wrong',) if name == 'paired_wrong_10ppm' else ())
        results[name] = dict(cases=len(rows), empty_reference_slate=sum(not r['size'] for r in rows),
                             covered=sum(r['cosine'] > 0 for r in rows), protected=sum(r['protected'] for r in rows),
                             protected_misses=sum(r['protected'] and r['cosine'] != 1 for r in rows),
                             gate_can_swap=sum(r['eligible'] for r in rows),
                             recoverable_firsts=sum(r['oracle'] == 1 and r['cosine'] > 1 for r in rows),
                             exposed_correct_firsts=sum(r['adverse'] > 1 and r['cosine'] == 1 for r in rows),
                             scores={arm: metrics(rows, arm, 'cosine') for arm in arms})
    report = dict(status='verified', scope=SCOPE, blind=spec, official_train_sha256=TRAIN_SHA,
                  competition_submission=False, aggregates=results)
    emit(out / RESULT, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def build(out, seal):
    if not re.fullmatch('[0-9a-f]{64}', seal):
        raise ValueError('Expected the exact SHA-256 of the completed blind preparation')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    original = (HERE / 'run.py').read_text()
    norm = next(ast.get_source_segment(original, n) for n in ast.parse(original).body
                if isinstance(n, ast.FunctionDef) and n.name == 'norm')
    names = ('TRAIN_SHA', 'COMPETITION', 'ROLE_SCOPE', 'BLIND_ROWS', 'BLIND_DATA', 'SEAL', 'FIT_QUERY',
             'HELD_QUERY', 'MAX_ALTERNATIVES', 'META_COLUMNS', 'SEED', 'PEAKS', 'PEAK_FEATURES', 'PAIR_FEATURES', 'LOCK')
    values = {name: getattr(base, name) for name in names} | dict(RESULT=RESULT, SCOPE=SCOPE)
    methods = (base.file_sha, base.pin, base.emit, base.source_train, base.code_hash, base.chemistry_factory,
               base.channel, base.is_ft, base.fetch, base.kernel_file, base.read_preparation, base.read_arrays,
               base.rank_slate, base.metrics, audit)
    startup = ('import json, subprocess, sys\nfrom collections import Counter, defaultdict\nfrom functools import lru_cache\n'
               'from hashlib import file_digest, sha256\nfrom pathlib import Path\nimport numpy as np\nimport pyarrow.parquet as pq\n'
               "inputs=Path('/kaggle/input'); out=Path('/kaggle/working')")
    spec = dict(ref=BLIND_REF, sha256=seal)
    source = '\n\n'.join((startup, common['METRIC_BOOTSTRAP'], 'from rdkit import Chem',
                          '\n'.join(f'{k} = {v!r}' for k, v in values.items()), norm,
                          *map(getsource, methods), f'audit(inputs, out, {spec!r})\n'))
    compile(source, SLUG, 'exec')
    slug = f'{base.OWNER}/{SLUG}'
    meta = dict(id=slug, title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=[BLIND_REF],
                competition_sources=[base.COMPETITION], dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    raw = json.dumps(meta, indent=2) + '\n'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(source)
    (out / 'kernel-metadata.json').write_text(raw)
    return dict(ref=f'{slug}/1', blind=spec, output=RESULT, runtime_sha256=sha256(source.encode()).hexdigest(),
                metadata_sha256=sha256(raw.encode()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--seal', required=True)
    print(json.dumps(build(**vars(cli.parse_args()))))
