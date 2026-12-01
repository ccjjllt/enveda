"""Project the copy-screened MultiMS2 H/Na pairs into a label-free v80 input."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import multims2_adduct_c34_grade as detached
import riken_fp_uniq as custody


ROOT = detached.ROOT
HERE = Path(__file__).resolve().parent
OWNER = 'qingyu1232'
SLUG = 'enveda-075-multims2-v80-acquisition-bridge'
OUTPUT = 'acquisition_bridge_seal.json'
SOURCE_MASK = ('multims2', 'zamboni', 'msv000099369', 'nist')
SOURCE_PAPER = 'https://doi.org/10.1093/gigascience/giag069'


def bridge(out, pins):
    import csv

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('Require the exact competition identity convention')
    freeze = checked(mounted(pins['freeze']['file'], pins['freeze']['ref'].split('/')[1]), pins['freeze']['pin'])
    seal = json.loads(freeze.read_bytes())
    path = checked(freeze.with_name(pins['freeze']['roster']), pins['freeze']['roster_pin'])
    if (seal['status'], seal['paired_groups'], seal['paired_identities'], seal['pair_sha256'],
            seal['labels_exported'], seal['competition_test_read'], seal['competition_submission']) != (
            'sealed', 50, 32, pins['freeze']['roster_pin'], False, False, False):
        raise ValueError('The exact copy-screened 50-pair roster changed')
    source = checked(mounted(SOURCE_SEAL, pins['asset']['ref'].split('/')[1]), pins['asset']['pin'])
    asset = json.loads(source.read_bytes())
    if (asset['status'], asset['data_license'], seal['source_ref'], seal['source_sha256']) != (
            'sealed', 'CC0-1.0', pins['asset']['ref'], pins['asset']['pin']):
        raise ValueError('The author asset does not match the copy-screened cohort')
    roster = json.loads(path.read_bytes())
    pairs = {value['alias']: value for value in roster['pairs']}
    if roster['scope'] != SCOPE or len(pairs) != len(roster['pairs']) or len(pairs) != seal['paired_groups']:
        raise ValueError('The blind acquisition roster is malformed')
    identities, _, _ = bind_truth(checked(source.with_name(SOURCE_ROWS), asset['cid_sha256']), pairs.values())
    selections = {}
    for alias, identity in sorted(identities.items()):
        selections.setdefault(identity, alias)
    aliases = sorted(selections.values())
    if len(aliases) != seal['paired_identities']:
        raise ValueError('Expected exactly one pair per normalized identity')
    projected = []
    for alias in aliases:
        pair = pairs[alias]
        proton, sodium = pair['proton'], pair['sodium']
        if (proton['adduct'], sodium['adduct']) != ('[M+H]+', '[M+Na]+') or proton['ce'] != sodium['ce']:
            raise ValueError('Retained scans are not an exact measured H/Na CE pair')
        for ordinal, scan in enumerate((proton, sodium), 1):
            energy = scan['ce']
            if energy not in (20., 40., 60.) or max(scan['it']) != 1.:
                raise ValueError('Unexpected author acquisition or intensity normalization')
            projected.append(dict(molecule_id=alias, spectrum_id=f'{alias}_{ordinal:02d}', precursor_mz=scan['prec'],
                                  adduct=scan['adduct'], ionization_mode='positive', collision_energy_ev=[energy],
                                  ms2_mzs=scan['mz'], ms2_normalized_intensities=scan['it'], instrument_type='QTOF',
                                  collision_energy_orig=str(energy), collision_energy_orig_units='eV', base_peak_intensity=1.0))
    table = pa.Table.from_pylist(projected)
    pq.write_table(table, out/'test.parquet', compression='zstd')
    with (out/'sample_submission.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('molecule_id', 'smiles'))
        writer.writerows((alias, 'CCO') for alias in aliases)
    report = dict(status='BRIDGED', cases=len(aliases), scans=len(projected), input_fields=table.column_names,
                  native_instrument='SCIEX ZenoTOF 7600', instrument_mapping='QTOF', source_paper=SOURCE_PAPER,
                  scan_eV=dict(Counter(str(row['collision_energy_ev'][0]) for row in projected)),
                  adducts=dict(Counter(row['adduct'] for row in projected)), source_holdout=list(SOURCE_MASK),
                  selection='Lexicographically first sealed authentic pair per normalized identity. Matches the core C34 comparison.',
                  scope=SCOPE, source_pins=pins, labels_exported=False, wrong_spectra_exported=False,
                  competition_submission=False, competition_test_read=False,
                  output_sha256={name: digest(out/name) for name in ('test.parquet', 'sample_submission.csv')})
    write_json(out / OUTPUT, report)
    print(json.dumps(report, allow_nan=False), flush=True)


def package(out):
    refs = ROOT / 'data/references'
    freeze = json.loads((refs/'075-multims2-adduct-copy-holdout-2026-12-01.json').read_bytes())
    corrected = freeze['audit_count_correction']
    source = json.loads((refs/'075-multims2-source-2026-11-30.json').read_bytes())
    grade = json.loads((refs/'075-multims2-adduct-c34-grade-2026-12-01.json').read_bytes())
    if ((corrected['status'], source['status'], grade['status']) != ('VERIFIED_SEAL', 'VERIFIED_SOURCE', 'VERIFIED_SCORE')
            or not corrected['identical_anonymous_roster']
            or (corrected['ref'], corrected['aggregate_sha256']) != (
                grade['refs']['freeze_mount']['ref'], grade['refs']['freeze_mount']['pin'])):
        raise ValueError('Require exact verified, independently scored predecessors')
    pins = dict(freeze=dict(ref=corrected['ref'], pin=corrected['aggregate_sha256'],
                           roster_pin=corrected['result']['pair_sha256'], file='multims2_adduct_copy_holdout.json',
                           roster='multims2_adduct_blind_pairs.json'), asset=grade['refs']['asset'])
    common = run_path(str(HERE.parent/'virtual_np/build.py'))
    helpers = run_path(str(HERE.parent/'source_rank_fusion/real_trace_build.py'))['functions']
    identities = run_path(str(HERE.parent/'virtual_np/c39_request_cache.py'))['identity_function']
    constants = dict(SOURCE_SEAL=detached.census.SOURCE_SEAL, SOURCE_ROWS=detached.census.SOURCE_ROWS,
                     SCOPE=detached.prediction.MULTIMS2_SCOPE, SOURCE_MASK=SOURCE_MASK, SOURCE_PAPER=SOURCE_PAPER, OUTPUT=OUTPUT)
    runtime = '\n\n'.join((
        'from collections import Counter, defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from pathlib import Path\nimport json,subprocess,sys\nimport numpy as np\ninputs=Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={v!r}' for k,v in constants.items()),
        helpers(HERE.parent/'e180_holdout/curate.py', ('normalize',)),
        *(getsource(f) for f in (custody.digest, custody.checked, custody.mounted, custody.write_json, identities,
                                 detached.measured_energy, detached.peak_key, detached.bind_truth, bridge)),
        f'bridge(Path("/kaggle/working"), {pins!r})', '',
    )).encode()
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=common['IMAGE'], competition_sources=[],
                dataset_sources=[common['WHEEL']+'/1'], kernel_sources=[pins['freeze']['ref'], pins['asset']['ref']])
    out.mkdir(parents=True, exist_ok=False)
    metadata = (json.dumps(meta, indent=2)+'\n').encode()
    (out/'run.py').write_bytes(runtime)
    (out/'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=f'{meta["id"]}/1', runtime_sha256=sha256(runtime).hexdigest(), metadata_sha256=sha256(metadata).hexdigest(),
                observer_output=OUTPUT, device='CPU', internet=False, private=True, competition_submission=False,
                labels_exported=False, mounts=meta['kernel_sources'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(package(cli.parse_args().out)))
