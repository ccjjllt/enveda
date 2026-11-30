"""Package a source-fold and measured-spectrum audit for NP60 and NP234."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SLUG = 'enveda-075-glacier-exposure'
OWNER = 'jiyujia'
V1_ASSET = 'nahidhossainredom/casmi26-massspecgym'
V1_PIN = '0c9cc50450def3f0d4fe2dc09dea1105fc15e635db8c6656bc3e3be37a3bcd95'
V15_REVISION = 'a2c04a249d2bc7a5b918159cc8cfdfe399045ab3'
V15_NAME = 'MassSpecGym1.5.tsv'
V15_PIN = '50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a'
V15_BYTES = 261197365
V15_SOURCE = (
    f'https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/{V15_REVISION}/data/{V15_NAME}'
)
NP60 = Path('/private/tmp/enveda-075-retrieval-pilot-panel')
NP60_PINS = {
    'blind/test.parquet': '2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4',
    'private/labels.parquet': 'ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa',
    'private/spectra_provenance.parquet': '0ca11bb727a66332a71e580f18be1dfdffe7b45d1d87bc9e271e12d2eafd8bb5',
}
SCOPES = ('all_official', 'simulation_known_ce')
FOLDS = ('train', 'val', 'test')
LAYERS = ('stereo_exact', 'raw_connectivity', 'official_identity', 'murcko', 'generic_murcko',
          'accession_exact', 'peaks_exact', 'peaks_near_copy')
SELECTION = ('all', 'np60', 'np60_myco_glacier', 'np60_gnps_glacier', 'np234', 'np234_glacier_measured_ev')


def digest(path):
    result = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def mounted(slug, name):
    path, = (p for p in Path('/kaggle/input').rglob(name) if slug in p.parts)
    return path


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError(f'Unexpected sealed bytes in {path.name}')
    return path


def fetch_source(out):
    import shutil
    from urllib.request import urlopen

    staging = out / (V15_NAME + '.part')
    try:
        with urlopen(V15_SOURCE, timeout=90) as response, staging.open('wb') as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        if staging.stat().st_size != V15_BYTES:
            raise ValueError('Unexpected author TSV byte count')
        checked(staging, V15_PIN).replace(out / V15_NAME)
    finally:
        staging.unlink(missing_ok=True)
    (out / 'massspecgym15_source_receipt.json').write_text(json.dumps(dict(
        status='sealed', source=V15_SOURCE, sha256=V15_PIN, bytes=V15_BYTES, license='MIT',
        publisher_revision=V15_REVISION), indent=2) + '\n')


def peak_pairs(masses, intensity):
    from math import isfinite

    if isinstance(masses, str):
        masses, intensity = (list(map(float, x.split(','))) for x in (masses, intensity))
    values = sorted((m, i) for m, i in zip(masses, intensity, strict=True)
                    if isfinite(m) and isfinite(i) and m > 0 and i > 0)
    if not values:
        return []
    base = max(i for _, i in values)
    return [(m, i / base) for m, i in values]


def compare_peaks(query, ref, query_mz, ref_mz):
    from math import sqrt

    if not query or not ref:
        return None
    if (round(query_mz, 5) == round(ref_mz, 5) and len(query) == len(ref)
            and all(round(m, 5) == round(n, 5) and round(i, 6) == round(j, 6)
                    for (m, i), (n, j) in zip(query, ref, strict=True))):
        return 'peaks_exact'
    if min(len(query), len(ref)) < 8 or min(len(query), len(ref)) < .95 * max(len(query), len(ref)):
        return None
    x = y = same = 0
    dot = 0.
    while x < len(query) and y < len(ref):
        m, i = query[x]
        n, j = ref[y]
        if abs(m - n) <= max(.0005, 5e-6 * m):
            same += 1
            dot += i * j
            x += 1
            y += 1
        elif m < n:
            x += 1
        else:
            y += 1
    norm = sqrt(sum(i * i for _, i in query) * sum(j * j for _, j in ref))
    if same >= max(8, .95 * max(len(query), len(ref))) and dot / norm >= .9995:
        return 'peaks_near_copy'
    return None


def audit(tmp, out, pins, with_v15):
    from bisect import bisect_left, bisect_right
    from collections import Counter, defaultdict
    from functools import lru_cache
    from math import isfinite

    import pandas as pd
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from c39_request_cache import identity_function

    RDLogger.DisableLog('rdApp.*')
    identify = identity_function()
    selections = json.loads((tmp / 'selections.json').read_bytes())
    prov = {r['spectrum_id']: r for r in pq.read_table(tmp / 'spectra_provenance.parquet').to_pylist()}
    freeze = checked(mounted('enveda-075-np234-transfer-blind', 'np234_transfer_seal.json'), pins['np234_blind'])
    label_seal = checked(mounted('enveda-075-np234-transfer-labels', 'np234_transfer_label_seal.json'), pins['np234_labels'])
    meta, label_meta = (json.loads(p.read_bytes()) for p in (freeze, label_seal))
    if (label_meta['blind_seal_sha256'] != pins['np234_blind']
            or label_meta['queries_sha256'] != meta['queries_sha256']):
        raise ValueError('NP234 query and label provenance differs')
    labels234 = checked(label_seal.with_name('np234_transfer_labels.json'), label_meta['labels_sha256'])
    query234 = checked(freeze.with_name('np234_transfer_queries.parquet'), meta['queries_sha256'])
    labels60 = pq.read_table(tmp / 'labels.parquet').to_pylist()
    panels = {
        'np60': (pq.read_table(tmp / 'test.parquet').to_pylist(), {x['molecule_id']: x for x in labels60}),
        'np234': (pq.read_table(query234).to_pylist(), json.loads(labels234.read_bytes())),
    }

    def heavy(mol):
        return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != 'H').items()))

    @lru_cache(maxsize=36000)
    def describe(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        exact = Chem.MolToSmiles(mol, isomericSmiles=True)
        core = MurckoScaffold.GetScaffoldForMol(mol)
        if not core.GetNumAtoms():
            return exact, heavy(mol), '', ''
        Chem.RemoveStereochemistry(core)
        generic = MurckoScaffold.MakeScaffoldGeneric(core)
        return (exact, heavy(mol), Chem.MolToSmiles(core, isomericSmiles=False),
                Chem.MolToSmiles(generic, isomericSmiles=False))

    @lru_cache(maxsize=36000)
    def raw_key(smiles):
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(mol)[:14] if mol is not None else ''

    targets = {layer: defaultdict(set) for layer in LAYERS[:5]}
    formulas = set()
    accessions = defaultdict(set)
    query = {}
    by_case = defaultdict(list)
    labels_by_case = {}
    for name, (spectra, labels) in panels.items():
        expected = (60, 98) if name == 'np60' else (198, 537)
        if (len(labels), len(spectra)) != expected or {r['molecule_id'] for r in spectra} != labels.keys():
            raise ValueError(f'Unexpected roster for {name}')
        for case, label in labels.items():
            key = (name, case)
            labels_by_case[key] = label
            smiles = [label['truth_smiles']] if name == 'np60' else label['equivalent_source_smiles']
            for structure in smiles:
                literal, composition, murcko, generic = describe(structure)
                official = identify(structure)
                official_pin = ((label['truth_key'], composition) if name == 'np60' else
                                (label['official_identity'][0], tuple(map(tuple, label['official_identity'][1]))))
                if official != official_pin:
                    raise ValueError(f'Official identity binding differs for {name}')
                formulas.add(composition)
                for layer, value in zip(LAYERS[:5], (literal, raw_key(structure), official, murcko, generic), strict=True):
                    if value:
                        targets[layer][value].add(key)
        for row in spectra:
            sid, case = row['spectrum_id'], row['molecule_id']
            qkey = (name, sid)
            if qkey in query:
                raise ValueError('Duplicate frozen spectrum identifier')
            key = (name, case)
            query[qkey] = (key, row['adduct'], row['precursor_mz'],
                           peak_pairs(row['ms2_mzs'], row['ms2_normalized_intensities']))
            by_case[key].append(qkey)
            if name == 'np60':
                origin = prov[sid]
                if origin['molecule_id'] != case:
                    raise ValueError('NP60 source accession binding differs')
                if origin['accession']:
                    accessions[str(origin['accession']).strip().casefold()].add(qkey)

    if set(prov) != {sid for name, sid in query if name == 'np60'}:
        raise ValueError('Unpaired NP60 source accessions')
    chosen = {}
    for group, entries in selections.items():
        name = 'np60' if group.startswith('np60') else 'np234'
        chosen[group] = {(name, sid) for sid in entries.values()}
        if any(query[name, sid][0] != (name, case) for case, sid in entries.items()):
            raise ValueError('Selected measured spectrum does not match the scoring roster')
    if {g:len(ids) for g, ids in chosen.items()} != {'np60_myco_glacier':43, 'np60_gnps_glacier':4,
                                                      'np234_glacier_measured_ev':132}:
        raise ValueError('Unexpected selected measured-spectrum cohorts')

    accession_comparable = set().union(*accessions.values())
    by_ion = defaultdict(list)
    for qkey, (_, adduct, mass, _) in query.items():
        by_ion[adduct].append((mass, qkey))
    lookup = {ion: tuple(zip(*sorted(items))) for ion, items in by_ion.items()}
    sources = {'msg_v1': checked(mounted(V1_ASSET.split('/')[-1], 'MassSpecGym.tsv'), V1_PIN)}
    if with_v15:
        sources['msg_v1_5'] = checked(mounted(SLUG + '-source', V15_NAME), V15_PIN)
    summaries = {}
    per_query = []
    for release, src in sources.items():
        structures, spectra = defaultdict(set), defaultdict(set)
        counts = Counter()
        identifiers = set()
        identifier_prefixes = Counter()
        invalid_structures = set()
        cols = ['identifier', 'smiles', 'fold', 'adduct', 'precursor_mz', 'mzs', 'intensities',
                'simulation_challenge', 'collision_energy']
        for chunk in pd.read_csv(src, sep='\t', usecols=cols, chunksize=12000):
            for row in chunk.itertuples(index=False):
                fold = {'validation':'val', 'valid':'val'}.get(str(row.fold).lower(), str(row.fold).lower())
                if fold not in FOLDS or not isinstance(row.identifier, str) or row.identifier in identifiers:
                    raise ValueError('Unexpected official MassSpecGym identifiers or folds')
                identifiers.add(row.identifier)
                identifier_prefixes[row.identifier.rstrip('0123456789')] += 1
                active = SCOPES[:1]
                ce = pd.to_numeric(row.collision_energy, errors='coerce')
                if str(row.simulation_challenge).strip().lower() in {'1', 'true', 'yes'} and isfinite(ce):
                    active = SCOPES
                for scope in active:
                    counts[scope, fold] += 1
                if not isinstance(row.smiles, str) or (desc := describe(row.smiles)) is None:
                    invalid_structures.add(str(row.smiles))
                else:
                    literal, composition, murcko, generic = desc
                    official = identify(row.smiles) if composition in formulas else None
                    for layer, value in zip(LAYERS[:5], (literal, raw_key(row.smiles), official, murcko, generic), strict=True):
                        if value:
                            for scope in active:
                                structures[scope, fold, layer].update(targets[layer].get(value, ()))
                for scope in active:
                    spectra[scope, fold, 'accession_exact'].update(accessions.get(row.identifier.casefold(), ()))
                if (row.adduct not in lookup or not isinstance(row.mzs, str) or not isinstance(row.intensities, str)
                        or not isfinite(row.precursor_mz)):
                    continue
                mz, ids = lookup[row.adduct]
                tol = max(.005, 10e-6 * row.precursor_mz)
                left, right = bisect_left(mz, row.precursor_mz - tol), bisect_right(mz, row.precursor_mz + tol)
                if left == right:
                    continue
                ref = peak_pairs(row.mzs, row.intensities)
                for qkey in ids[left:right]:
                    _, _, query_mz, profile = query[qkey]
                    evidence = compare_peaks(profile, ref, query_mz, row.precursor_mz)
                    if evidence:
                        for scope in active:
                            spectra[scope, fold, evidence].add(qkey)
        if tuple(counts['all_official', f] for f in FOLDS) != (194119, 19429, 17556):
            raise ValueError('Public MassSpecGym fold population changed')

        def block(scope, folds, keys, spec_ids):
            hits = {layer: set().union(*(structures[scope, f, layer] for f in folds)) & keys for layer in LAYERS[:5]}
            spec = {layer: set().union(*(spectra[scope, f, layer] for f in folds)) & spec_ids for layer in LAYERS[5:]}
            return dict(identities=len(keys), spectra=len(spec_ids), accession_comparable=len(spec_ids & accession_comparable),
                        structure_hits={layer:len(value) for layer,value in hits.items()},
                        spectrum_hits={layer:len(value) for layer,value in spec.items()},
                        spectrum_impacted_identities={layer:len({query[k][0] for k in value}) for layer,value in spec.items()})

        groups = {}
        for group in SELECTION:
            spec_ids = (chosen[group] if group in chosen else
                        {qkey for qkey in query if group == 'all' or qkey[0] == group})
            keys = {query[qkey][0] for qkey in spec_ids}
            groups[group] = {scope:{name:block(scope, folds, keys, spec_ids) for name, folds in
                                     [(f, (f,)) for f in FOLDS]+[('train_or_val', ('train','val'))]} for scope in SCOPES}
        for key in sorted(labels_by_case):
            spec_ids = set(by_case[key])
            subsets = {group: ids & spec_ids for group, ids in chosen.items() if ids & spec_ids}
            per_query.append(dict(panel=key[0], molecule_id=key[1], release=release,
                                  overlap={scope:{fold:block(scope, (fold,), {key}, spec_ids) for fold in FOLDS}
                                           for scope in SCOPES},
                                  selected_spectrum_overlap={group:{scope:{fold:block(scope, (fold,), {key}, ids)
                                                                              for fold in FOLDS} for scope in SCOPES}
                                                             for group, ids in subsets.items()}))
        summaries[release] = dict(sha256=digest(src), invalid_distinct_structures=len(invalid_structures), groups=groups,
                                  fold_sizes={s:{f:counts[s,f] for f in FOLDS} for s in SCOPES},
                                  common_identifier_prefixes=dict(identifier_prefixes.most_common(10)),
                                  agrees_with_published_simulation_count=(
                                      sum(counts['simulation_known_ce', f] for f in FOLDS) == 119029))
    rows = out / 'glacier_training_exposure_rows.json'
    rows.write_text(json.dumps(per_query, separators=(',', ':')) + '\n')
    (out / 'glacier_training_exposure_result.json').write_text(json.dumps(dict(
        status='audited', source_folds=summaries, panel_pins=pins, rows_sha256=digest(rows),
        peak_match_policy=('Same adduct and precursor within max(5 mDa, 10 ppm). Exact requires precursor and '
                           'all sorted positive m/z rounded to 5 decimals, and base-peak normalized intensities to 6. '
                           'Near copy requires at least 8 peaks, one-to-one matches for at least 95% of both arrays '
                           'within max(0.5 mDa, 5 ppm), and matched intensity cosine at least .9995.'),
        upstream={'weights_description': 'https://github.com/coleygroup/ms-pred#glacier',
                  'paper_folds': 'https://arxiv.org/html/2606.29161v2#S4.SS1',
                  'simulation_filter': 'https://github.com/coleygroup/ms-pred/blob/main/data_scripts/create_msg_simulation_dataset.py',
                  'v1_5_file': V15_SOURCE},
        scope='Official source folds and the published simulation-known-CE filter. An accession match is direct ID evidence. '
              'Numerical profile matches can survive peak reformatting but do not identify a raw scan by themselves. '
              'NP234 lacks a comparable source accession. Results do not reconstruct unpublished weight training logs, '
              'negative candidate exposure, or complete original data provenance.'), indent=2) + '\n')


def build(phase, out, msg15_version):
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    files = {}
    if phase == 'source':
        slug = SLUG + '-source'
        includes = ('digest', 'checked', 'fetch_source')
        call = 'fetch_source(out)'
        wheel, kernels = [], []
    else:
        slug = SLUG + ('-full' if msg15_version else '')
        includes = ('digest', 'mounted', 'checked', 'peak_pairs', 'compare_peaks', 'audit')
        refs = ROOT / 'data/references'

        def read(stem):
            return json.loads((refs / f'075-{stem}-2026-11-28.json').read_bytes())

        def score_rows(stem):
            path = refs / f'075-{stem}-2026-11-28.csv'
            raw = checked(path, read(stem)['result']['per_query_sha256']).read_bytes()
            return list(csv.DictReader(io.StringIO(raw.decode())))

        source = read('np60-collision-energy-source')
        glacier = score_rows('np60-catalog-glacier')
        np234 = score_rows('np234-catalog-mist')
        selected_myco = {r['spectrum_id'] for r in source['selected_mycomsbase_spectra']}
        if (source['queries_sha256'] != NP60_PINS['blind/test.parquet']
                or selected_myco != {r['spectrum_id'] for r in glacier if r['source_instrument'] == 'timsTOF'}):
            raise ValueError('Archived Myco selected spectra differ from the GLACIER score')
        selected = {
            'np60_myco_glacier': {r['molecule_id']:r['spectrum_id'] for r in glacier if r['spectrum_id'] in selected_myco},
            'np60_gnps_glacier': {r['molecule_id']:r['spectrum_id'] for r in glacier if r['source_instrument'] == 'Orbitrap'},
            'np234_glacier_measured_ev': {r['molecule_id']:r['spectrum_id'] for r in np234 if r['recorded_single_ev']},
        }
        files = {Path(name).name:checked(NP60 / name, pin).read_bytes() for name, pin in NP60_PINS.items()}
        files['selections.json'] = json.dumps(selected, separators=(',', ':')).encode()
        files['c39_request_cache.py'] = (HERE.parent / 'virtual_np/c39_request_cache.py').read_bytes()
        receipt = read('np234-transfer-freeze')
        pins = dict(np60=NP60_PINS, np234_blind=receipt['blind_seal_sha256'],
                    np234_labels=receipt['labels_seal_sha256'], selections=sha256(files['selections.json']).hexdigest())
        call = f'audit(tmp,out,{pins!r},{bool(msg15_version)!r})'
        wheel = [common['WHEEL'], V1_ASSET]
        kernels = [receipt['blind'], receipt['labels']]
        if msg15_version:
            kernels.append(f'{OWNER}/{SLUG}-source/{msg15_version}')
    import inspect
    import textwrap

    body = '\n\n'.join(inspect.getsource(globals()[fn]) for fn in includes)
    constants = '\n'.join(f'{n}={globals()[n]!r}' for n in (
        'SLUG','V1_ASSET','V1_PIN','V15_NAME','V15_PIN','V15_SOURCE','V15_BYTES','V15_REVISION',
        'FOLDS','SCOPES','LAYERS','SELECTION'))
    packed = {k:common['pack'](v) for k,v in files.items()}
    bootstrap = common['METRIC_BOOTSTRAP'] if phase == 'audit' else ''
    raw = f'''import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{bootstrap}
{constants}
{body}
with tempfile.TemporaryDirectory(prefix='glacier-exposure-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {packed!r}.items():
        value=zlib.decompress(base64.b64decode(blob))
        if sha256(value).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(value)
    sys.path.insert(0,directory)
{textwrap.indent(call,'    ')}
'''
    compile(raw, slug, 'exec')
    out.mkdir(exist_ok=True,parents=True)
    (out / 'run.py').write_text(raw)
    (out / 'kernel-metadata.json').write_text(json.dumps(dict(
        id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script', is_private=True,
        enable_gpu=False, enable_internet=phase == 'source', dataset_sources=wheel, kernel_sources=kernels,
        competition_sources=[], docker_image=common['IMAGE']),indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('source', 'audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--msg15-version', type=int)
    args = parser.parse_args()
    build(args.phase, args.out, args.msg15_version)
