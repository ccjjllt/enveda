"""Build a pure-negative validation panel from other labs' measured standards."""

import argparse
import ast
import json
from pathlib import Path
import subprocess

from build_pure_negative_massbank import CPU_IMAGE, HERE, PANEL, PREVIOUS


SLUG = 'enveda-075-wave100-independent-negative-standards'
DISCOVERY = 'zhuating/enveda-075-wave90-negative-scaffold-panel/1'
DISCOVERY_LABEL_SHA = '749783515806b5da85b801a49517119387597ee7edc4059c12bef43f17a9f057'
ARCHIVE = 'pre-cleanup-2026-12-10-retired-075'
GNPS_PARSER = 'rounds/075-frontier/sovereign_v92/build_gnps_negative_panel.py'
COLLECTIONS = {
    'ELIXDB-LICHEN-DATABASE': 'https://doi.org/10.1038/s41597-025-04488-w',
    'LDB_NEGATIVE': 'https://doi.org/10.1038/s41597-019-0305-1',
    'GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_NEGATIVE': 'https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000080555',
    'GNPS-NUTRI-METAB-FEM-NEG': 'https://doi.org/10.3390/metabo12101005',
}

RUN = r'''
from math import isfinite
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def load_collection(library, citation, directory):
    full_path, slim_path = directory/'full.json', directory/'slim.json'
    full = downloaded(library, 'json', full_path)
    index = downloaded(library, 'spectra', slim_path)
    metadata = {record['spectrum_index']:record for record in objects(slim_path)}
    counts, accepted, conflicts = Counter(), {}, set()
    n = 0
    for i, item in enumerate(objects(full_path)):
        n += 1
        assay = project(library, item, metadata[i], counts)
        if assay is None:
            continue
        record, peaks = assay
        accession = record['usi']
        if library == 'LDB_NEGATIVE' and not 'CCMSLIB00004751209' <= accession <= 'CCMSLIB00004751517':
            counts['outside_author_libraries'] += 1
            continue
        energy = record['collision_energy']
        ce = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*eV\s*', energy, flags=re.I)
        nce = re.fullmatch(r'\s*(?:NCE\s*)?\d+(?:\.\d+)?\s*%\s*', energy, flags=re.I)
        row = dict(identifier=accession, inchikey=record['inchikey'], smiles=record['smiles'], adduct=NEGATIVE,
                   precursor_mz=record['precursor_mz'], mzs=[m for m,_ in peaks], intensities=[v for _,v in peaks],
                   collision_energy=float(ce[1]) if ce else float('nan'), collision_energy_orig=energy,
                   collision_energy_orig_units='eV' if ce else 'NCE' if nce else 'unknown',
                   instrument_type=record['instrument'], source_library=library, license='CC0')
        if accession in accepted and accepted[accession]['smiles'] != row['smiles']:
            conflicts.add(accession)
        accepted.setdefault(accession,row)
    if len(metadata) != n:
        raise ValueError(f'GNPS full and slim exports disagree for {library}')
    rows = [item for key,item in accepted.items() if key not in conflicts]
    receipt = dict(citation=citation, full={**full,'rows':n}, slim={**index,'rows':len(metadata)},
                   counts=counts, unresolved_duplicate_accessions=len(conflicts), acquired_rows=len(rows))
    return rows, receipt


def read_discovery():
    path = next(p for p in INPUT.rglob('labels.parquet') if DISCOVERY_MOUNT in p.parts)
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != DISCOVERY_LABEL_SHA:
            raise ValueError('Unexpected discovery-panel label digest')
    labels = pd.read_parquet(path,columns=['candidate_id','truth_smiles'])
    topology = set()
    for smiles in labels['truth_smiles']:
        mol = Chem.MolFromSmiles(smiles)
        topology.add(scaffolds(normalized(mol))[1])
    if len(labels) != 35 or len(topology) != 35:
        raise ValueError('Unexpected discovery-panel roster')
    return set(labels['candidate_id']), topology


def main():
    start = time.monotonic()
    install_rdkit()
    init_chemistry()
    rows, sources = [], {}
    with TemporaryDirectory(prefix='gnps-independent-negative-') as temporary:
        for library,citation in COLLECTIONS.items():
            admitted, evidence = load_collection(library,citation,Path(temporary))
            rows.extend(admitted)
            sources[library] = evidence
            print('[independent-negative-standards] source',library,len(admitted),flush=True)
    spectra = pd.DataFrame(rows)
    legacy_ids, legacy_scaffolds, _ = earlier_massbank_panel(MASSBANK_ADDUCT_PANEL,48)
    legacy_topologies = {scaffolds(Chem.MolFromSmiles(text))[1] for text in legacy_scaffolds}
    discovery_ids, discovery_topologies = read_discovery()
    spectra, structures, audit = scan_eligibility(spectra)
    candidate_keys = {key for key,record in structures.items() if key not in discovery_ids | legacy_ids
                      and record['generic'] not in discovery_topologies | legacy_topologies}
    spectra = spectra[spectra['candidate_id'].isin(candidate_keys)]
    selected = pick_panel(spectra,structures)
    scans = export_panel(selected,structures) if selected else []
    outputs = {name:sha256((OUTPUT/name).read_bytes()).hexdigest() for name in ('pipeline_queries.parquet','labels.parquet')} if selected else {}
    report = dict(status='PANEL_EXPORTED' if selected else 'NO_ELIGIBLE_STRUCTURES',
                  competition_submission=False, license='CC0 for direct contributed GNPS reference spectra',
                  sources=sources, overlap_audit=audit, independent_identities=len(candidate_keys),
                  independent_scaffolds=len({structures[key]['generic'] for key in candidate_keys}),
                  discovery_excluded=len(structures)-len(candidate_keys), selected_structures=len(selected),
                  selected_spectra=len(scans), output_sha256=outputs,
                  by_source=Counter(row['source_library'] for row in scans), elapsed_s=round(time.monotonic()-start,3))
    raw = json.dumps(report,indent=2,sort_keys=True).encode()
    (OUTPUT/'negative_scaffold_panel.json').write_bytes(raw)
    print('[independent-negative-standards] complete',sha256(raw).hexdigest(),flush=True)


main()
'''


def extract(source, names):
    return '\n\n'.join(ast.get_source_segment(source,node) for node in ast.parse(source).body
                       if isinstance(node,ast.FunctionDef) and node.name in names)


def build(out):
    archived = subprocess.check_output(['git','show',f'{ARCHIVE}:{GNPS_PARSER}'],cwd=HERE,text=True)
    parser = next(ast.literal_eval(node.value) for node in ast.parse(archived).body if isinstance(node,ast.Assign)
                  and any(isinstance(target,ast.Name) and target.id=='RUNNER' for target in node.targets))
    helper = (HERE/'external_massspecgym.py').read_text().split('if __name__',1)[0]
    core = extract(PANEL,{'scan_eligibility','pick_panel','export_panel'})
    core = core.replace('initializer=init_chemistry) as pool:', 'initializer=init_chemistry, mp_context=get_context("fork")) as pool:')
    core = core.replace('initializer=init_chemistry, initargs=(targets,)) as pool:',
                        'initializer=init_chemistry, initargs=(targets,), mp_context=get_context("fork")) as pool:')
    header = f'COLLECTIONS={COLLECTIONS!r}\nDISCOVERY_MOUNT={DISCOVERY.split("/")[1]!r}\nDISCOVERY_LABEL_SHA={DISCOVERY_LABEL_SHA!r}'
    settings = 'from hashlib import sha256\nfrom multiprocessing import get_context\nNEGATIVE="[M-H]-"\nPANEL_LIMIT=300'
    runtime = '\n\n'.join((header, helper, settings, core, extract(parser,{'number','downloaded','objects','project'}),RUN))
    compile(runtime,SLUG,'exec')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(runtime)
    metadata = dict(id=f'zhuating/{SLUG}',title=SLUG,code_file='run.py',language='python',kernel_type='script',
                    is_private=True,enable_gpu=False,enable_internet=True,enable_tpu=False,docker_image=CPU_IMAGE,
                    competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],
                    dataset_sources=['metric/rdkit-2026-3-3-wheel/1','nahidhossainredom/casmi26-massspecgym'],
                    kernel_sources=[PREVIOUS,DISCOVERY])
    (out/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    build(cli.parse_args().out)
