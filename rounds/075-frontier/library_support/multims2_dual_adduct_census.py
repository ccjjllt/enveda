"""Locate independent co-acquired H/Na CID spectra in the sealed MultiMS2 release."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import msg_dual_adduct_freeze as common


SLUG = 'enveda-075-multims2-dual-adduct-census'
SOURCE_SEAL = 'multims2_source_seal.json'
SOURCE_ROWS = 'multims2_cid.jsonl.gz'
OUTPUT = 'multims2_dual_adduct_census.json'
ROOT = common.ROOT


def census(inputs, out, pins):
    from collections import Counter, defaultdict
    from functools import lru_cache
    from gzip import open as gzip_open
    from time import monotonic

    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    started = monotonic()
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Expected the official identity version')
    target = pins['ref'].split('/')[1]
    seal_path, = (path for path in inputs.rglob(SOURCE_SEAL) if target in path.parts)
    seal = json.loads(checked(seal_path, pins['seal']).read_bytes())
    source = checked(seal_path.with_name(SOURCE_ROWS), seal['cid_sha256'])
    if (seal['status'], seal['cid_records'], seal['data_license']) != ('sealed', 35673, 'CC0-1.0'):
        raise ValueError('Unexpected public MultiMS2 record set')
    tautomer = rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=None)
    def structure(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol):
            return None
        Chem.RemoveStereochemistry(mol)
        raw = Chem.MolToInchiKey(mol)[:14]
        ordinary = tautomer.Canonicalize(mol)
        canonical = Chem.MolToInchiKey(ordinary)[:14]
        if len(raw) != 14 or len(canonical) != 14:
            return None
        return raw, canonical, CalcExactMolWt(mol)

    groups, raw_keys, counts = defaultdict(set), defaultdict(set), Counter()
    with gzip_open(source, 'rt') as rows:
        for line in rows:
            record = json.loads(line)
            ion = record['adduct']
            if ion not in SHIFTS or record['mode'] != 'positive' or len(record['peaks']) < 6:
                continue
            profile = structure(record['smiles'])
            if profile is None:
                continue
            raw, canonical, mass = profile
            if abs(float(record['precursor']) - SHIFTS[ion] - mass) > mass * 1e-5:
                continue
            counts[ion] += 1
            if record['dataset'] and record['energy']:
                groups[(canonical, record['dataset'], record['energy'])].add(ion)
                raw_keys[canonical].add(raw)
    matched = [key for key, ions in groups.items() if set(SHIFTS) == ions]
    molecules = {key for key, _, _ in matched}
    train_path, = (path for path in inputs.rglob('train.parquet') if COMPETITION.lower() in map(str.lower, path.parts))
    train = pq.ParquetFile(checked(train_path, TRAIN_PIN))
    training = set()
    for batch in train.iter_batches(batch_size=131072, columns=['inchikey14']):
        training.update(batch.column(0).to_pylist())
    if len(training) != 275810 or train.metadata.num_rows != 2539608:
        raise ValueError('Unexpected competition training roster')
    potentially_unseen = {key for key in molecules if key not in training and raw_keys[key].isdisjoint(training)}
    report = dict(status='census', ref=pins['ref'], accepted_by_ion=dict(counts), paired_dataset_energy_groups=len(matched),
                  paired_identities=len(molecules), possible_outside_training=len(potentially_unseen),
                  possible_outside_training_pairs=sum(key in potentially_unseen for key, _, _ in matched),
                  training_comparison='Raw and tautomer canonical query connectivity against published official training connectivity. A positive remainder requires a full normalized identity and scaffold audit.',
                  same_acquisition='Matching author dataset ID and measured collision energy, precursor tolerance 10 ppm.',
                  competition_test_read=False, competition_submission=False,
                  identities_exported=False, seconds=monotonic()-started)
    (out / OUTPUT).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, allow_nan=False), flush=True)


def build(out):
    ref = json.loads((ROOT / 'data/references/075-multims2-source-2026-11-30.json').read_bytes())
    if ref['status'] != 'VERIFIED_SOURCE' or ref['kaggle_status'] != 'COMPLETE':
        raise ValueError('Expected the sealed MultiMS2 public source')
    platform = run_path(str(ROOT / 'rounds/075-frontier/virtual_np/build.py'))
    pins = dict(ref=ref['ref'], seal=ref['aggregate_sha256'])
    constants = dict(SOURCE_SEAL=SOURCE_SEAL, SOURCE_ROWS=SOURCE_ROWS, OUTPUT=OUTPUT, COMPETITION=common.COMPETITION,
                     TRAIN_PIN=common.TRAIN_PIN, SHIFTS=common.SHIFTS)
    code = '\n\n'.join([
        'from pathlib import Path\nimport json, subprocess, sys\nfrom hashlib import file_digest\ninputs=Path("/kaggle/input")',
        platform['METRIC_BOOTSTRAP'], *(f'{name} = {value!r}' for name, value in constants.items()),
        getsource(common.digest), getsource(common.checked), getsource(census),
        f'census(inputs, Path("/kaggle/working"), {pins!r})\n',
    ]).encode()
    compile(code, 'run.py', 'exec')
    metadata = dict(id=f'{common.OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, docker_image=platform['IMAGE'],
                    competition_sources=[common.COMPETITION], dataset_sources=[platform['WHEEL'] + '/1'],
                    kernel_sources=[pins['ref']])
    out.mkdir(parents=True, exist_ok=False)
    meta = (json.dumps(metadata, indent=2) + '\n').encode()
    (out / 'run.py').write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(meta)
    return dict(ref=metadata['id']+'/1', runtime_sha256=sha256(code).hexdigest(), metadata_sha256=sha256(meta).hexdigest(),
                source=pins, observer_output=OUTPUT, competition_submission=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    print(json.dumps(build(parser.parse_args().out), allow_nan=False))
