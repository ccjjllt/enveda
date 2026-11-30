"""Inventory exact-formula isomer negatives for candidate-aware MaxSim adaptation."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from native_head_training_roster import TRAIN_SHA, checked, digest, mounted
from sim_real_equal_match import ATOM_LIMIT, MEASURED_REF, MEASURED_SEAL


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = MEASURED_REF.split('/')[0]
SLUG = 'enveda-075-sim-pair-candidate-inventory'
REPORT = 'sim_pair_candidate_inventory_seal.json'
CANDIDATES = 'sim_pair_candidate_inventory.parquet'
COLUMNS = ('identity', 'raw_identity', 'smiles', 'scaffold', 'scaffold_keys', 'neutral_exact_mass')
FILES = ('adapt_real.parquet', 'warmup_real.parquet')
NEGATIVES = 16
SCOPE = (
    'Use only the two verified scaffold-separated measured model-fit pools. Enumerate confirmed neutral '
    'same-formula distinct official identities for each adaptation identity, separating the shared '
    'adaptation pool from optional additional warmup negatives. Within each pool, preserve deterministic '
    'ECFP4 Tanimoto order for up to 16 competitors per positive. No spectra, model prediction, held '
    'identity or test label are exported. This inventories candidate-aware fine-tuning support.'
)


def read_structures(path, info):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(checked(path, info['sha256']))
    if table.metadata.num_rows != info['spectra']:
        raise ValueError(f'Unexpected sealed scan count for {path.name}')
    groups = {}
    for batch in table.iter_batches(columns=list(COLUMNS), batch_size=8192):
        for row in batch.to_pylist():
            old = groups.setdefault(row['identity'], row)
            if old != row:
                raise ValueError(f'Inconsistent structure for one sealed identity in {path.name}')
    if len(groups) != info['identities'] or any(not row['scaffold_keys'] for row in groups.values()):
        raise ValueError(f'Unexpected identity or scaffold inventory in {path.name}')
    return groups


def pool_rows(groups):
    from math import isfinite
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pools = defaultdict(list)
    for key, row in sorted(groups.items()):
        mol = Chem.MolFromSmiles(row['smiles'])
        if (mol is None or Chem.GetFormalCharge(mol) != 0 or len(Chem.GetMolFrags(mol)) != 1
                or mol.GetNumAtoms() > ATOM_LIMIT):
            continue
        mass = rdMolDescriptors.CalcExactMolWt(mol)
        if not isfinite(mass) or abs(mass - row['neutral_exact_mass']) > 1e-5:
            continue
        formula = rdMolDescriptors.CalcMolFormula(mol, True, False)
        if formula and mass > 0.:
            pools[formula].append((key, row['raw_identity'], generator.GetFingerprint(mol)))
    return pools


def rank_candidates(key, raw, fingerprint, candidates):
    from rdkit import DataStructs

    distinct = [(other, fp) for other, alias, fp in candidates if {key, raw}.isdisjoint((other, alias))]
    scores = DataStructs.BulkTanimotoSimilarity(fingerprint, [fp for _, fp in distinct]) if distinct else []
    choices = sorted(zip(distinct, scores, strict=True), key=lambda v: (-v[1], v[0][0]))
    return len(choices), [(other, similarity) for (other, _), similarity in choices[:NEGATIVES]]


def run(inputs, out, source_pin):
    from time import monotonic
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rdkit import RDLogger, rdBase

    started = monotonic()
    if rdBase.rdkitVersion != '2026.03.3':
        raise RuntimeError('Expected the pinned metric RDKit runtime')
    RDLogger.DisableLog('rdApp.*')
    source = checked(mounted(inputs, MEASURED_REF, MEASURED_SEAL), source_pin)
    document = json.loads(source.read_bytes())
    if (document['status'] != 'sealed' or document['held_truth_exported'] is not False
            or document['competition_submission'] is not False or document['train_sha256'] != TRAIN_SHA
            or set(document['outputs']) != set(FILES)):
        raise ValueError('These pools must be the verified held-out-excluded measured training roles')
    groups = [read_structures(source.with_name(name), document['outputs'][name]) for name in FILES]
    aliases = [{alias for row in role.values() for alias in (row['identity'], row['raw_identity'])} for role in groups]
    scaffolds = [{scaffold for row in role.values() for scaffold in row['scaffold_keys']} for role in groups]
    if aliases[0] & aliases[1] or scaffolds[0] & scaffolds[1]:
        raise ValueError('Measured warmup and adaptation identities or scaffolds crossed roles')
    adapt, warm = map(pool_rows, groups)
    schema = pa.schema([('positive', pa.string()), ('formula', pa.string()), ('negative', pa.string()),
                        ('pool', pa.string()), ('rank', pa.int16()), ('tanimoto', pa.float64())])
    coverage = {'adapt_real': Counter(), 'warmup_real': Counter(), 'union': Counter()}
    rows, positive_formulas = [], set()
    for formula, members in sorted(adapt.items()):
        for key, alias, fp in members:
            total = 0
            for pool, values in (('adapt_real', members), ('warmup_real', warm.get(formula, ()))):
                count, choices = rank_candidates(key, alias, fp, values)
                total += count
                coverage[pool][count] += 1
                rows.extend(dict(positive=key, formula=formula, negative=other, pool=pool, rank=rank, tanimoto=sim)
                            for rank, (other, sim) in enumerate(choices, 1))
            coverage['union'][total] += 1
            if total:
                positive_formulas.add(formula)
    path = out / CANDIDATES
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression='zstd')
    eligible = sum(map(len, adapt.values()))
    result = dict(status='sealed', scope=SCOPE, held_truth_exported=False, competition_submission=False,
                  source={'ref': MEASURED_REF, 'seal_sha256': source_pin, 'outputs': document['outputs']},
                  adaptation_identities=len(groups[0]), scoreable_adaptation_identities=eligible,
                  scoreable_warmup_identities=sum(map(len, warm.values())), adaptation_formulas=len(adapt),
                  formulas_with_exact_competitors=len(positive_formulas),
                  support={pool: {minimum: sum(n for count, n in histogram.items() if count >= minimum)
                                  for minimum in (1, 2, 4, 8, 16)} for pool, histogram in coverage.items()},
                  neighbor_cap_per_pool=NEGATIVES, output={'file': CANDIDATES, 'sha256': digest(path),
                  'bytes': path.stat().st_size, 'rows': len(rows)}, elapsed_seconds=monotonic() - started)
    (out / REPORT).write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


def build(out):
    receipt = json.loads((REFS / '075-sim-real-measured-roles-2026-11-30.json').read_bytes())
    source_pin = receipt['result_sha256']
    if (receipt['ref'] != MEASURED_REF or receipt['status'] != 'VERIFIED' or receipt['kernel_status'] != 'COMPLETE'
            or receipt['result']['held_truth_exported'] is not False or len(source_pin) != 64):
        raise ValueError('The original measured pools are not verified')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    names = ('TRAIN_SHA', 'MEASURED_REF', 'MEASURED_SEAL', 'REPORT', 'CANDIDATES', 'COLUMNS', 'FILES',
             'ATOM_LIMIT', 'NEGATIVES', 'SCOPE')
    imports = ('from collections import Counter, defaultdict\nfrom hashlib import file_digest\nimport json\n'
               'from pathlib import Path\nimport subprocess, sys\n'
               "inputs=Path('/kaggle/input'); out=Path('/kaggle/working')")
    methods = (checked, digest, mounted, read_structures, pool_rows, rank_candidates, run)
    runtime = '\n\n'.join((imports, common['METRIC_BOOTSTRAP'], '\n'.join(f'{k}={globals()[k]!r}' for k in names),
                           *(getsource(fn) for fn in methods), f'run(inputs, out, {source_pin!r})\n'))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, kernel_sources=[MEASURED_REF],
                dataset_sources=[common['WHEEL'] + '/1'], competition_sources=[], docker_image=common['IMAGE'])
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'kernel-metadata.json').write_bytes(raw)
    (out / 'run.py').write_text(runtime)
    return dict(ref=f"{meta['id']}/1", runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=sha256(raw).hexdigest(), inputs={'ref': MEASURED_REF, 'seal_sha256': source_pin},
                outputs=[REPORT, CANDIDATES])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args()))))
