"""Verify RIKEN64 truth independently and grade the frozen blind plans on Kaggle."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

import riken64_msg_onslate as original
import riken_msg_prospective_panel as panel
import riken_msg_prospective_v80_archive as prospective
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-riken64-msg-truth'
PROOF = 'riken64_msg_truth_proof.json'
LABEL_SEAL = 'prospective_labels_seal.json'
LABELS = 'prospective_score_labels.json'
PEAK_FIELDS = ('ms2_mzs', 'ms2_normalized_intensities')
META_FIELDS = tuple(field for field in panel.FIELDS if field not in (*PEAK_FIELDS, 'precursor_mz'))
TRUTH_POLICY = (
    'Bind the 183 anonymous positive protonated FT acquisitions to the pinned official RIKEN source by '
    'exact measured precursor and complete ordered peak arrays. Require one physical raw row and unchanged '
    'acquisition metadata for each scan and one official metric identity for each anonymous case. '
    'Independently recheck all 64 case scaffold unions. Compare a whole-panel commitment against the '
    'original detached label curator. Only the aggregate proof or frozen aggregate score is exported.'
)


def scan_keys(row):
    mass = row['precursor_mz']
    raw_mz, raw_intensity = (row[field] for field in PEAK_FIELDS)
    if (mass is None or not np.isfinite(mass) or mass <= 40 or raw_mz is None or raw_intensity is None
            or len(raw_mz) != len(raw_intensity) or len(raw_mz) < 4):
        raise ValueError('Invalid full arrays in a projected RIKEN FT acquisition')
    arrays = [np.asarray(values, dtype='<f8') for values in (raw_mz, raw_intensity)]
    if any(values.ndim != 1 for values in arrays) or np.count_nonzero(np.isfinite(arrays).all(axis=0)) < 4:
        raise ValueError('Fewer than four finite measured peak pairs in a projected RIKEN acquisition')
    physical = sha256(struct.pack('<dQ', mass, len(raw_mz)))
    for original, values in zip((raw_mz, raw_intensity), arrays, strict=True):
        # Bind an Arrow null separately from a measured IEEE NaN without dropping a raw array position.
        null = np.fromiter((value is None for value in original), dtype=np.bool_, count=len(original))
        values[null] = 0
        physical.update(np.packbits(null).tobytes())
        physical.update(values.tobytes())
    physical_pin = physical.hexdigest()
    # JSON represents missing or NaN collision metadata deterministically. Peak values are binary.
    metadata = [row[field] if field != 'ionization_mode' else norm(row[field]) for field in META_FIELDS]
    full = sha256(bytes.fromhex(physical_pin) + json.dumps(metadata, separators=(',', ':')).encode()).hexdigest()
    return physical_pin, full


def acquisition_roster(inputs, bridge):
    query = checked(source_file(inputs, BRIDGE_REF, 'test.parquet'), QUERY_SHA)
    fields = ['molecule_id', 'spectrum_id', *META_FIELDS, *PEAK_FIELDS, 'precursor_mz']
    rows = pq.read_table(query, columns=fields).to_pylist()
    groups, expected, ids = defaultdict(list), {}, set()
    for row in rows:
        mid, sid = row['molecule_id'], row['spectrum_id']
        if (not re.fullmatch('m_[a-f0-9]{24}', mid or '') or not re.fullmatch('s_[a-f0-9]{24}', sid or '')
                or sid in ids or row['adduct'] != ADDUCT or row['ionization_mode'] != 'positive'
                or analyzer(row['instrument_type']) != 'FT'):
            raise ValueError('Unexpected identity or acquisition in the frozen anonymous bridge')
        physical, full = scan_keys(row)
        if physical in expected:
            raise ValueError('The anonymous roster does not contain 183 distinct physical peak signatures')
        ids.add(sid)
        expected[physical] = full
        groups[mid].append((physical, row['precursor_mz']))
    if (len(groups), len(expected)) != (CASES, SCANS) or any(not 2 <= len(g) <= 3 for g in groups.values()):
        raise ValueError('The frozen group or scan census differs')
    roster = sha256(''.join(mid + '\n' for mid in sorted(groups)).encode()).hexdigest()
    if roster != bridge['roster_sha256']:
        raise ValueError('The measured roster differs from the frozen alias commitment')
    return groups, expected


def read_bridge(inputs):
    seal = checked(source_file(inputs, BRIDGE_REF, 'acquisition_bridge_seal.json'), BRIDGE_PIN)
    value = json.loads(seal.read_bytes())
    if ((value['status'], value['cases'], value['scans'], value['paired']) != ('BRIDGED', CASES, SCANS, CASES)
            or value['labels_exported'] or value['competition_submission']
            or tuple(value['source_holdout']) != SOURCE_MASK or value['train_sha256'] != TRAIN_SHA
            or value['output_sha256']['test.parquet'] != QUERY_SHA):
        raise ValueError('Expected the exact 64-case prospective RIKEN acquisition bridge')
    return value


def truth_digest(groups, expected, labels):
    if len(labels) != CASES:
        raise ValueError('The answer count differs from the blind acquisition')
    identify = identity_function()
    truth = {row['molecule_id']: (identify(row['truth_smiles']), row['scaffold_component']) for row in labels}
    if (truth.keys() != groups.keys() or any(key is None or not scaffold for key, scaffold in truth.values())
            or len({key for key, _ in truth.values()}) != CASES
            or len({scaffold for _, scaffold in truth.values()}) != CASES):
        raise ValueError('Expected 64 separate scored identities and 64 singleton scaffold components')
    # Both sides have singleton scaffold components. Normalize their private labels by alias order.
    roster = [(mid, truth[mid][0], index, sorted(expected[physical] for physical, _ in groups[mid]))
              for index, mid in enumerate(sorted(groups))]
    return sha256(json.dumps(roster, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def recover_source(inputs, bridge):
    groups, expected = acquisition_roster(inputs, bridge)
    train = pq.ParquetFile(checked(source_file(inputs, COMPETITION, 'train.parquet'), TRAIN_SHA))
    centers = {struct.pack('<d', mass) for scans in groups.values() for _, mass in scans}
    signature = signature_factory()
    anchors, cores, offsets = {}, defaultdict(set), {}
    columns = ['ingest_lib', 'adduct', 'num_peaks', 'precursor_mz', 'instrument_type',
               'ionization_mode', 'normalized_smiles']
    for start, rows in batches(train, columns, allowed=('riken',)):
        for index, row in rows:
            mass = row['precursor_mz']
            if (row['adduct'] != ADDUCT or norm(row['ionization_mode']) != 'positive'
                    or analyzer(row['instrument_type']) != 'FT' or mass is None or not np.isfinite(mass)):
                continue
            smiles = row['normalized_smiles']
            record = signature(smiles)
            if record is not None:
                anchors.setdefault(record[0], smiles)
                cores[record[0]].update(record[3])
            if struct.pack('<d', mass) in centers:
                # Keep even unresolved structures here so an ambiguous physical key cannot be discarded.
                offsets[start + index] = smiles
    columns = ('precursor_mz', *PEAK_FIELDS, *META_FIELDS)
    projected = read_spectra(train, set(offsets), columns)
    bindings = defaultdict(list)
    for offset, row in projected.items():
        # A discarded source array cannot satisfy the same admission rules as the anonymous arrays.
        try:
            physical, full = scan_keys(row)
        except ValueError:
            continue
        if physical in expected:
            bindings[physical].append((offset, full))
    if set(bindings) != set(expected) or any(len(rows) != 1 for rows in bindings.values()):
        ambiguous = sum(len(rows) > 1 for rows in bindings.values())
        raise ValueError(f'Only {len(bindings)}/{SCANS} physical scan keys matched, with {ambiguous} multiple raw rows')
    identify = identity_function()
    labels, seen_cores = [], set()
    for mid, scans in sorted(groups.items()):
        identities = set()
        for physical, _ in scans:
            (offset, full), = bindings[physical]
            if full != expected[physical]:
                raise ValueError('An exact physical spectrum has different acquisition metadata')
            identity = identify(offsets[offset])
            if identity is None:
                raise ValueError('The unique physical source row has no metric identity')
            identities.add(identity)
        if len(identities) != 1:
            raise ValueError('A frozen multi-scan group maps to inconsistent official metric identities')
        (identity,) = identities
        anchor = anchors.get(identity[0])
        group_cores = cores[identity[0]]
        if not group_cores or seen_cores & group_cores or identify(anchor) != identity:
            raise ValueError('The official earliest structure or complete generic scaffold isolation differs')
        seen_cores.update(group_cores)
        scaffold = sha256('\n'.join(sorted(group_cores)).encode()).hexdigest()
        labels.append(dict(molecule_id=mid, truth_smiles=anchor, scaffold_component=scaffold))
    return labels, truth_digest(groups, expected, labels)


def proof_fields(role, roster_pin, scope):
    return dict(status='sealed', role=role, policy=TRUTH_POLICY, **scope,
                roster_truth_sha256=roster_pin, labels_exported=False,
                individual_rows_exported=False, competition_submission=False)


def prove(out, role, config):
    verify_runtime()
    bridge = read_bridge(inputs)
    if role == 'reference':
        path = checked(source_file(inputs, LABEL_REF, LABEL_SEAL), config['label_seal_sha256'])
        label_seal = json.loads(path.read_bytes())
        label_pin = label_seal.pop('label_sha256')
        if (label_seal != dict(bridge, status='LABELS_SEALED', labels_exported=True)
                or label_pin != config['label_sha256']):
            raise ValueError('The detached curator did not reproduce the same frozen bridge')
        rows = json.loads(checked(path.with_name(LABELS), label_pin).read_bytes())
        groups, expected = acquisition_roster(inputs, bridge)
        roster_pin = truth_digest(groups, expected, rows)
        evidence = dict(reference_label_sha256=label_pin, reference_label_seal_sha256=config['label_seal_sha256'])
    else:
        _, roster_pin = recover_source(inputs, bridge)
        evidence = dict(exact_unique_physical_scan_matches=SCANS)
    report = dict(proof_fields(role, roster_pin, PROOF_SCOPE), **evidence)
    raw = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
    (out / PROOF).write_bytes(raw)
    print(json.dumps(dict(report, result_sha256=sha256(raw).hexdigest()), allow_nan=False), flush=True)


def pinned_labels(bridge):
    path = prospective.REFS / '075-msg-prospective-riken-labels-2026-11-30.json'
    receipt = json.loads(path.read_bytes())
    result = dict(receipt['result'])
    label_pin = result.pop('label_sha256')
    seal = receipt['aggregate_sha256']
    if (receipt['ref'] != original.LABEL_REF or receipt['status'] != 'VERIFIED_LABELS'
            or receipt['kaggle_status'] != 'COMPLETE' or receipt['competition_submission']
            or result != dict(bridge, status='LABELS_SEALED', labels_exported=True)
            or any(not re.fullmatch('[a-f0-9]{64}', value or '') for value in (label_pin, seal))):
        raise ValueError('Expected the verified original detached curator and exact label seal')
    return dict(label_sha256=label_pin, label_seal_sha256=seal)


def grade_runtime():
    source = getsource(original.grade)
    first = source.index("    bridge_path = mounted(BRIDGE_REF.split('/')[1]")
    last = source.index('    identify = identity_function()', first)
    source = source[:first] + """    bridge = read_bridge(inputs)
    truth_rows, roster_pin = recover_source(inputs, bridge)
    if roster_pin != cfg['roster_truth_sha256']:
        raise ValueError('Independent RIKEN source truth does not match the detached curator commitment')
    label_pin = cfg['label_sha256']
""" + source[last:]
    result = '                  label_sha256=label_pin, paired_cases=len(paired_rows), counts=blind[\'counts\'],'
    if source.count(result) != 1:
        raise ValueError('The frozen scorer result changed')
    return source.replace(result, result +
           "\n                  truth_proof=dict(proof_fields('source', roster_pin, PROOF_SCOPE), "
           "reference_proof_sha256=cfg['reference_proof_sha256'], exact_unique_physical_scan_matches=SCANS),")


def build(role, out, blind_pin=None, reference_proof=None, reference_pin=None, version=1):
    if version != 1 and (role, version) != ('source', 2):
        raise ValueError('Only the original source proof has a repaired second version')
    bridge = prospective.verified_bridge()
    common = run_path(str(HERE.parent / 'virtual_np/build.py'))
    constants = dict(CASES=prospective.CASE_LIMIT, SCANS=prospective.SCANS,
                     BRIDGE_REF=prospective.BRIDGE_REF, BRIDGE_PIN=prospective.BRIDGE_PIN,
                     QUERY_SHA=bridge['output_sha256']['test.parquet'], TRAIN_SHA=panel.TRAIN_SHA,
                     COMPETITION=panel.COMPETITION, ADDUCT=panel.ADDUCT, SOURCE_MASK=panel.SOURCE_MASK,
                     LABEL_REF=original.LABEL_REF, LABEL_SEAL=LABEL_SEAL, LABELS=LABELS, PROOF=PROOF,
                     TRUTH_POLICY=TRUTH_POLICY, PEAK_FIELDS=PEAK_FIELDS, META_FIELDS=META_FIELDS)
    constants['PROOF_SCOPE'] = dict(
        cases=constants['CASES'], scans=constants['SCANS'], distinct_scaffold_components=constants['CASES'],
        bridge_sha256=constants['BRIDGE_PIN'], query_sha256=constants['QUERY_SHA'], train_sha256=constants['TRAIN_SHA'])
    prelude = (
        'import json,re,struct,subprocess,sys\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import file_digest,sha256\nfrom pathlib import Path\n'
        'import numpy as np\nimport pyarrow.parquet as pq\ninputs=Path("/kaggle/input")\nout=Path("/kaggle/working")'
    )
    logic = (functions(HERE / 'native_head_training_roster.py', ('digest', 'mounted', 'checked')), 'source_file=mounted',
             functions(panel.SUPPORT / 'run.py', ('norm',)),
             functions(panel.SUPPORT / 'replicate.py', ('analyzer',)),
             functions(panel.SUPPORT / 'harmonized_msg_peaks.py', ('verify_runtime',)),
             functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',)),
             *map(getsource, (scan_keys, read_bridge, acquisition_roster, truth_digest, proof_fields)))
    owner, sources, outputs = original.OWNER, [prospective.BRIDGE_REF], [PROOF]
    competitions, config = [panel.COMPETITION], {}
    if role == 'reference':
        config = pinned_labels(bridge)
        owner, sources, competitions = 'jiyujia', [*sources, original.LABEL_REF], []
    else:
        constants['ADDUCTS'] = (panel.ADDUCT,)
        logic += ('from rdkit import Chem\nfrom rdkit.Chem.MolStandardize import rdMolStandardize',
                  functions(HERE / 'native_head_training_roster.py', ('read_spectra',)),
                  functions(panel.SUPPORT / 'learned_peak_pairs.py', ('batches',)),
                  functions(HERE / 'casmi2022_holdout_exposure.py', ('generic_cores',)),
                  getsource(panel.signature_factory), getsource(recover_source))
    if role == 'grade':
        if not reference_proof or any(not re.fullmatch(r'[a-f0-9]{64}', value or '')
                                      for value in (reference_pin, blind_pin)):
            raise ValueError('Grading requires the exact blind and detached reference proof hashes')
        raw = reference_proof.read_bytes()
        proof = json.loads(raw)
        roster_pin = proof.get('roster_truth_sha256', '')
        expected = proof_fields('reference', roster_pin, constants['PROOF_SCOPE'])
        labels = pinned_labels(bridge)
        expected.update(reference_label_sha256=labels['label_sha256'],
                        reference_label_seal_sha256=labels['label_seal_sha256'])
        if sha256(raw).hexdigest() != reference_pin or proof != expected or not re.fullmatch('[a-f0-9]{64}', roster_pin):
            raise ValueError('The independent verified proof does not bind the pinned detached curator')
        constants.update(**{key: getattr(original, key) for key in ('SEAL', 'PLAN', 'RESULT', 'POLICY')},
                         PAIRED_PPM=original.msg.PAIRED_PPM,
                         VARIANTS=('onslate', *(f'novel_rank{s}' for s in original.msg.SLOTS)))
        config = dict(blind_ref=original.BLIND_REF, blind_pin=blind_pin, roster_truth_sha256=roster_pin,
                      label_sha256=labels['label_sha256'], reference_proof_sha256=reference_pin)
        logic += (functions(HERE / 'npx_head_protection.py', ('payload', 'mounted', 'dump', 'summary')),
                  getsource(original.identity_digest), grade_runtime(), f'grade(out, {config!r})')
        slug, sources, outputs = f'{original.SLUG}-source-grade', [original.BLIND_REF, *sources], [original.RESULT]
    else:
        slug = f'{SLUG}-{role}'
        logic += (getsource(prove), f'prove(out, {role!r}, {config!r})')
    declarations = '\n'.join(f'{name}={value!r}' for name, value in constants.items())
    runtime = '\n\n'.join((prelude, common['METRIC_BOOTSTRAP'], declarations, *logic)) + '\n'
    compile(runtime, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, competition_sources=competitions,
                kernel_sources=sources, dataset_sources=[common['WHEEL'] + '/1'], docker_image=common['IMAGE'])
    return write_package(out, meta, runtime.encode(), dict(device='CPU', role=role, case_count=constants['CASES'],
                         scan_count=constants['SCANS'], labels_exported=False, outputs=outputs), version=version)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('reference', 'source', 'grade'))
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--blind-pin')
    cli.add_argument('--reference-proof', type=Path)
    cli.add_argument('--reference-pin')
    cli.add_argument('--version', type=int, choices=(1, 2), default=1)
    print(json.dumps(build(**vars(cli.parse_args())), allow_nan=False))
