"""Profile direct Morgan fingerprinting against the current deep-pool path on Kaggle."""

import argparse
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

import cr1_official_train_inventory as inventory
import mb110_maxsim_deep_recall as deep
import sim_pair_real_blind as blind


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
OWNER = 'qingyu1232'
SLUG = 'enveda-075-mb110-native-ce-fingerprint-profile'
OUT = 'mb110_native_ce_fingerprint_profile.json'
POSITIONS = 48
POLICY = (
    'Profile label-free Morgan input creation only. Use up to 48 regularly spaced original '
    'positions including the endpoints from every frozen MB110 C34 query. Evaluate each '
    'distinct literal once per path. Compare the original structure inventory path with a '
    'direct neutral tautomer fingerprint. No replacement in the running deep result and no '
    'competition submission.'
)


def fingerprint_only():
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize

    tautomer = rdMolStandardize.TautomerEnumerator()
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    def run(literal):
        try:
            mol = Chem.MolFromSmiles(literal)
            if (mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1
                    or any(atom.GetIsotope() for atom in mol.GetAtoms())
                    or not mol.GetNumHeavyAtoms()):
                return None
            Chem.RemoveStereochemistry(mol)
            bits = generator.GetFingerprint(tautomer.Canonicalize(mol))
            return DataStructs.BitVectToBinaryText(bits) if bits.GetNumOnBits() else None
        except (ValueError, RuntimeError, TypeError):
            return None

    return run


def profile(inputs, out, witness):
    from rdkit import DataStructs, RDLogger, rdBase

    require_blind(inputs)
    RDLogger.DisableLog('rdApp.*')
    if rdBase.rdkitVersion != '2026.03.3':
        raise ValueError('The profile must use the competition RDKit build')
    read_started = monotonic()
    seal, table = read_reservoir(inputs, witness['ref'], witness['seal_sha256'])
    expected = {mid: row['normalized'] for mid, row in seal['counts'].items()}
    if (seal['output']['sha256'], len(expected), sum(expected.values())) != (
            witness['parquet_sha256'], witness['queries'], witness['rows']):
        raise ValueError('Wrong exact original C34 reservoir')
    sample = set()
    slots = 0
    for _, row in cases_from_row_groups(table, expected, ('molecule_id', 'rank', 'smiles')):
        n = len(row['rank'])
        selected = {int(index * (n - 1) / (POSITIONS - 1)) for index in range(POSITIONS)}
        sample.update(row['smiles'][i] for i in selected)
        slots += len(selected)
    sample = sorted(sample)
    read_seconds = monotonic() - read_started
    describe = nature()
    direct = fingerprint_only()

    def original(literal):
        data = describe(literal)
        return (DataStructs.BitVectToBinaryText(data[-1])
                if data and data[-1].GetNumOnBits() else None)

    elapsed = dict(original=0., direct=0.)
    disagreement = Counter()
    digests = {key: sha256() for key in elapsed}
    for i in range(0, len(sample), 128):
        chunk = sample[i:i + 128]
        versions = [('original', original), ('direct', direct)]
        if (i // 128) % 2:
            versions.reverse()
        values = {}
        for name, function in versions:
            start = monotonic()
            values[name] = [function(literal) for literal in chunk]
            elapsed[name] += monotonic() - start
            for fp in values[name]:
                digests[name].update(b'\x00' if fp is None else b'\x01' + fp)
        for old, new in zip(values['original'], values['direct'], strict=True):
            if old != new:
                issue = 'original_rejected' if old is None else 'direct_rejected' if new is None else 'changed_bits'
                disagreement[issue] += 1
        if (i // 128) % 8 == 7:
            print(f'Profiled {i + len(chunk)} candidate fingerprints', flush=True)
    result = dict(status='profiled', policy=POLICY, source=witness, cases=len(expected), sample_slots=slots,
                  sample_literals=len(sample), no_labels=True, competition_submission=False,
                  sample_sha256=sha256(json.dumps(sample, separators=(',', ':')).encode()).hexdigest(),
                  bit_digests={name: digest.hexdigest() for name, digest in digests.items()},
                  disagreement=dict(disagreement), read_seconds=read_seconds, fingerprint_seconds=elapsed)
    (out / OUT).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(out, version):
    receipt = json.loads((REFS / '075-mb110-c34-canonical-witness-q-2026-11-30.json').read_bytes())
    witness = receipt['result']['normalized']
    if (receipt['status'], receipt['result']['no_labels'], (witness['ref'], witness['seal_sha256'])) != (
            'VERIFIED_WITNESS', True, deep.DEEP_RELAY_POOL):
        raise ValueError('The original C34 byte-parity witness changed')
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = {name: getattr(deep, name) for name in ('PREP_FILE', 'PREP_SEAL', 'CASES', 'SCANS', 'LIMIT')}
    constants.update(OUT=OUT, PILOT=inventory.PILOT, POSITIONS=POSITIONS, POLICY=POLICY)
    helpers = (blind.file_for, blind.checked, deep.checked_parquet, deep.cases_from_row_groups,
               deep.require_blind, deep.read_reservoir, inventory.nature, fingerprint_only, profile)
    runtime = '\n\n'.join((
        'import json,subprocess,sys\nimport pyarrow.parquet as pq\nfrom collections import Counter\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n'
        "from time import monotonic\ninputs=Path('/kaggle/input')\nout=Path('/kaggle/working')",
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={value!r}' for name, value in constants.items()),
        *(getsource(helper) for helper in helpers),
        f'profile(inputs, out, {witness!r})\n',
    ))
    compile(runtime, SLUG, 'exec')
    package = deep.package(out, OWNER, SLUG, [witness['ref']], common, runtime, (OUT,))
    return {**package, 'ref': f'{OWNER}/{SLUG}/{version}'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--version', type=int, default=1)
    print(json.dumps(build(**vars(parser.parse_args())), allow_nan=False))
