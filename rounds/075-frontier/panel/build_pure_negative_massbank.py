"""Build an external, scaffold-held MassBank deprotonated-ion panel on Kaggle."""

import argparse
import json
from pathlib import Path


SLUG = 'enveda-075-wave90-negative-scaffold-panel'
HERE = Path(__file__).resolve().parent
CPU_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f'
PREVIOUS = 'jiyujia/enveda-075b-external-massbank-adducts/1'

PANEL = r'''
from collections import Counter
from tempfile import TemporaryDirectory

from massbank_records import NEW, accession_files, get_zip, ms2_record

NEGATIVE = '[M-H]-'
PANEL_LIMIT = 300


def read_deprotonated():
    records, counts = [], Counter()
    with TemporaryDirectory(prefix='massbank-negative-panel-') as temp:
        path = get_zip(NEW, Path(temp))
        with ZipFile(path) as archive:
            for member in accession_files(archive).values():
                status, row = ms2_record(archive, member, {NEGATIVE: 'negative'}, allow_ion_type=True)
                counts[status] += 1
                if row is None or not row['inchikey'] or re.search(r'\bNC\b', row['license'], re.I):
                    continue
                trace = f"{row['source_library']} {row['citation']}"
                if re.search(r'\bnist(?:\d+)?\b', trace, re.I):
                    counts['nist_attribution'] += 1
                    continue
                records.append(row)
    return pd.DataFrame(records), counts


def scan_eligibility(spectra):
    spectra['raw_key'] = spectra['inchikey'].str.slice(0, 14)
    pairs = sorted(set(zip(spectra['raw_key'], spectra['smiles'], strict=True)))
    workers = min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_chemistry) as pool:
        structures = dict(row for row in pool.map(describe_external, pairs, chunksize=32) if row is not None)
    aliases = ('raw_key','raw_rdkit_key','candidate_id')
    targets = ({record[name] for record in structures.values() for name in aliases},
               {record['composition'] for record in structures.values()},
               {record['scaffold'] for record in structures.values()} - {''},
               {record['generic'] for record in structures.values()} - {''})
    train = next(p for p in INPUT.rglob('train.parquet') if p.parent.name.lower() == COMPETITION)
    enveda = unique_enveda(pq.ParquetFile(train))
    msg = pd.read_csv(official_msg_path(), sep='\t', usecols=['inchikey','smiles','fold'])
    msg_records = msg_reference_records(msg)
    prior, prior_exact, _ = earlier_massbank_panel(MASSBANK_ADDUCT_PANEL, 48)
    print('[negative-scaffold-panel] source', len(spectra), len(structures), len(enveda), len(msg_records), flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_chemistry, initargs=(targets,)) as pool:
        enveda_matches, _, enveda_topologies, enveda_failed, _ = scan(pool, enveda, True)
        msg_matches, _, msg_topologies, msg_failed, _ = scan(pool, msg_records, True)
    matched = enveda_matches | msg_matches | prior
    blocked = enveda_topologies | msg_topologies
    denied_identities = {row['candidate_id'] for row in structures.values()
                         if set(row[k] for k in aliases) & matched or row['scaffold'] in prior_exact
                         or not row['generic'] or row['generic'] in blocked}
    by_identity = {}
    for key, row in structures.items():
        if row['candidate_id'] not in denied_identities:
            by_identity.setdefault(row['candidate_id'], row)
    spectra['candidate_id'] = [structures.get(key, {}).get('candidate_id')
                                for key in zip(spectra['raw_key'], spectra['smiles'], strict=True)]
    spectra = spectra[spectra['candidate_id'].isin(by_identity)]
    audit = dict(source_standardized_forms=len(structures), enveda_records=len(enveda),
                 msg_train_val_records=len(msg_records), enveda_invalid_records=enveda_failed,
                 msg_invalid_records=msg_failed, eligible_structures=int(spectra['candidate_id'].nunique()),
                 eligible_spectra=len(spectra), eligible_generic_scaffolds=len({r['generic'] for r in by_identity.values()}))
    return spectra, by_identity, audit


def pick_panel(spectra, structures):
    rng = np.random.default_rng(902026)
    records = []
    for key, frame in spectra.groupby('candidate_id', sort=True):
        chosen, mode = choose_spectra(frame, 'source_library', rng)
        if chosen:
            records.append((mode != 'same_source_multi_ce', rng.random(), key, mode, chosen))
    selected, topologies = [], set()
    for _, _, key, mode, scans in sorted(records):
        topology = structures[key]['generic']
        if topology in topologies:
            continue
        topologies.add(topology)
        selected.append((key, mode, scans))
        if len(selected) == PANEL_LIMIT:
            break
    return selected


def export_panel(selected, structures):
    labels, queries = [], []
    for index, (key, mode, scans) in enumerate(selected, 1):
        mid = f'N{index:03d}'
        first = scans[0][0]
        labels.append(dict(molecule_id=mid, candidate_id=key, truth_smiles=first.smiles,
                           truth_license=first.license, scaffold=structures[key]['scaffold'],
                           scaffold_tier='generic_absent_in_enveda_and_msg', spectrum_group=mode))
        for row, (mz, intensity, precursor) in scans:
            ce = float(row.collision_energy) if pd.notna(row.collision_energy) else None
            queries.append(dict(molecule_id=mid, spectrum_id=row.identifier, adduct=NEGATIVE, ionization_mode='negative',
                                ms2_mzs=mz, ms2_normalized_intensities=intensity, base_peak_intensity=1.,
                                precursor_mz=precursor, collision_energy_ev=[] if ce is None else [ce],
                                collision_energy_orig=row.collision_energy_orig or 'unknown',
                                collision_energy_orig_units=row.collision_energy_orig_units,
                                instrument_type=str(row.instrument_type), source_library=row.source_library))
    for name, data in (('pipeline_queries.parquet', queries), ('labels.parquet', labels)):
        pd.DataFrame(data).to_parquet(OUTPUT/name, index=False)
    return queries


def main():
    started = time.monotonic()
    install_rdkit()
    init_chemistry()
    spectra, source_counts = read_deprotonated()
    input_rows = len(spectra)
    spectra, structures, audit = scan_eligibility(spectra)
    selected = pick_panel(spectra, structures)
    if not selected:
        raise ValueError('No eligible held-out deprotonated structures.')
    queries = export_panel(selected, structures)
    outputs = {}
    for name in ('pipeline_queries.parquet', 'labels.parquet'):
        with (OUTPUT/name).open('rb') as stream:
            outputs[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    report = dict(status='PANEL_EXPORTED', release=NEW, source_counts=source_counts, input_spectra=input_rows,
                  audit=audit, selected_structures=len(selected), selected_spectra=len(queries), output_sha256=outputs,
                  selection='Exact identity and generic scaffolds excluded against Enveda train and MassSpecGym train/val.',
                  sources=Counter(row['source_library'] for row in queries), elapsed_s=round(time.monotonic()-started,3))
    data = json.dumps(report, indent=2, sort_keys=True).encode()
    (OUTPUT/'negative_scaffold_panel.json').write_bytes(data)
    print('[negative-scaffold-panel] complete', hashlib.sha256(data).hexdigest(), json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
'''


def build(out):
    sources = [
        ('panel_helpers.py', (HERE/'external_massspecgym.py').read_text().split("if __name__", 1)[0]),
        ('massbank_records.py', (HERE/'prepare_massbank.py').read_text().split("if __name__", 1)[0]),
    ]
    for name, source in sources:
        compile(source, name, 'exec')
    code = "\n".join(f"open('/kaggle/working/{name}', 'w').write({source!r})" for name, source in sources)
    setup = "\nimport sys\nsys.path.insert(0, '/kaggle/working')\nfrom panel_helpers import *\nfrom zipfile import ZipFile\n"
    code += setup + PANEL
    compile(code, SLUG, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out/'run.py').write_text(code)
    metadata = dict(id=f'zhuating/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=True, enable_tpu=False, docker_image=CPU_IMAGE,
                    competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1', 'nahidhossainredom/casmi26-massspecgym'],
                    kernel_sources=[PREVIOUS])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    build(parser.parse_args().out)
