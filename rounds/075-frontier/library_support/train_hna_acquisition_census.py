"""Measure how often official training metadata can witness a pure H/Na group."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import msg_dual_adduct_freeze as source


OWNER = 'qingyu1232'
SLUG = 'enveda-075-train-hna-acquisition-census'
OUTPUT = 'train_hna_acquisition_census.json'


def neutral_agreement(protons, sodiums):
    from bisect import bisect_left

    sodiums = sorted(sodiums)
    for mass in protons:
        index = bisect_left(sodiums, mass - mass * 1e-5)
        if index < len(sodiums) and sodiums[index] <= mass + mass * 1e-5:
            return True
    return False


def census(out):
    from collections import Counter, defaultdict
    from math import isfinite
    from time import monotonic

    import pyarrow.parquet as pq

    start = monotonic()
    file, = {p.resolve() for p in inputs.rglob('train.parquet') if COMPETITION.lower() in map(str.lower, p.parts)}
    train = pq.ParquetFile(checked(file, TRAIN_PIN))
    if train.metadata.num_rows != 2539608:
        raise ValueError('Official train row count differs')
    by_identity, by_source, by_energy = {}, {}, {}
    neutral = defaultdict(lambda: (set(), set()))
    counts = Counter()
    columns = ['inchikey14', 'adduct', 'ionization_mode', 'ingest_lib', 'instrument_type', 'precursor_mz',
               'collision_energy_ev', 'collision_energy_orig_units']
    for chunk in train.iter_batches(batch_size=32768, columns=columns):
        for row in chunk.to_pylist():
            key, adduct = row['inchikey14'], row['adduct']
            mode = str(row['ionization_mode'] or '').casefold().strip()
            if not isinstance(key, str) or len(key) != 14 or mode not in ('positive', 'negative'):
                counts['rows_without_foldable_identity_or_polarity'] += 1
                continue
            bit = 8 if mode == 'negative' else 1 if adduct == '[M+H]+' else 2 if adduct == '[M+Na]+' else 4
            by_identity[key] = by_identity.get(key, 0) | bit
            origin = str(row['ingest_lib'] or '').strip().casefold()
            device = str(row['instrument_type'] or '').strip().casefold()
            if origin in ('', 'none', 'unknown', 'n/a', 'nan') or device in ('', 'none', 'unknown', 'n/a', 'nan'):
                counts['missing_source_or_instrument'] += 1
                continue
            group = key, origin, device
            by_source[group] = by_source.get(group, 0) | bit
            ev = row['collision_energy_ev']
            units = str(row['collision_energy_orig_units'] or '').strip().casefold()
            if not ev or len(ev) != 1 or ev[0] is None or not isfinite(ev[0]) or ev[0] <= 0 or units != 'ev':
                counts['no_single_positive_reported_ev'] += 1
                continue
            conditioned = *group, float(ev[0])
            by_energy[conditioned] = by_energy.get(conditioned, 0) | bit
            mass = row['precursor_mz']
            if bit in (1, 2) and mass is not None and isfinite(mass) and mass > SHIFTS[adduct]:
                neutral[conditioned][bit-1].add(float(mass) - SHIFTS[adduct])

    def totals(table):
        return dict(groups=len(table), h_na_any=sum(value & 3 == 3 for value in table.values()),
                    pure_positive_h_na=sum(value == 3 for value in table.values()))

    strata, matching = defaultdict(Counter), set()
    for group, bits in by_energy.items():
        origin, device = group[1:3]
        view = strata[origin, device]
        view['groups'] += 1
        if bits & 3 != 3:
            continue
        view['h_na_any'] += 1
        view['pure_positive_h_na'] += bits == 3
        if group in neutral and neutral_agreement(*neutral[group]):
            view['h_na_10ppm_agreement'] += 1
            if bits == 3:
                view['pure_positive_h_na_10ppm'] += 1
                matching.add(group)
    result = dict(status='measured', rows=train.metadata.num_rows, official_train_pin=TRAIN_PIN,
                  overall_identity=totals(by_identity), identity_source_instrument=totals(by_source),
                  identity_source_instrument_single_ev=totals(by_energy),
                  pure_positive_h_na_10ppm_groups=len(matching),
                  pure_positive_h_na_10ppm_identities=len({group[0] for group in matching}),
                  source_instrument=[dict(source=src,instrument=device,**view) for (src,device),view in
                                     sorted(strata.items(),key=lambda item:(-item[1]['pure_positive_h_na_10ppm'],item[0]))],
                  skipped=dict(counts), labels_exported=False, competition_submission=False,
                  competition_test_read=False, seconds=monotonic()-start,
                  scope='Stored connectivity, reported acquisition metadata and observed ions in official training. These are co-occurrence groups; laboratory, injection and hidden-test frequencies are unverified.')
    (out/OUTPUT).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_instrument'},allow_nan=False),flush=True)


def package(out):
    common=run_path(str(Path(__file__).resolve().parent.parent/'virtual_np/build.py'))
    constants=dict(COMPETITION=source.COMPETITION,TRAIN_PIN=source.TRAIN_PIN,SHIFTS=source.SHIFTS,OUTPUT=OUTPUT)
    runtime='\n\n'.join((
        'import json\nfrom pathlib import Path\nfrom hashlib import file_digest\ninputs=Path("/kaggle/input")',
        '\n'.join(f'{name}={value!r}' for name,value in constants.items()),
        *(getsource(f) for f in (source.digest,source.checked,neutral_agreement,census)),
        'census(Path("/kaggle/working"))','',
    )).encode()
    compile(runtime,SLUG,'exec')
    meta=dict(id=f'{OWNER}/{SLUG}',title=SLUG,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=common['IMAGE'],
              competition_sources=[source.COMPETITION],dataset_sources=[],kernel_sources=[])
    out.mkdir(parents=True,exist_ok=False)
    data=(json.dumps(meta,indent=2)+'\n').encode()
    (out/'run.py').write_bytes(runtime)
    (out/'kernel-metadata.json').write_bytes(data)
    return dict(ref=f'{meta["id"]}/1',runtime_sha256=sha256(runtime).hexdigest(),metadata_sha256=sha256(data).hexdigest(),
                observer_output=OUTPUT,private=True,internet=False,device='CPU',competition_submission=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    print(json.dumps(package(cli.parse_args().out)))
