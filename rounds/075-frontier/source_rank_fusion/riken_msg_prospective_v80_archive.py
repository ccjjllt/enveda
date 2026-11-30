"""Package the frozen RIKEN64 acquisition for a source-held original v80 replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from e18096_v80_source_held_archive import EXTRA_ARTIFACTS
from pc_guard_riken_stage import INPUT_COLUMNS, INPUT_FILES, prepare_book
from pluskal_v80_acquisition_archive import write_package
from production import BASE_SHA, META_SHA
from production_v80_c32_ce_guard import CUSTODY, pin_mounts
from riken_msg_prospective_panel import ADDUCT, CASE_LIMIT, POLICY, REFS, SLUG, SOURCE_MASK, TRAIN_SHA


BRIDGE_SLUG = SLUG + '-blind'
BRIDGE_REF = f'jiyujia/{BRIDGE_SLUG}/1'
BRIDGE_PIN = '53c1cd72280737ab50a361c71624b056931732bdf8756a7985757aa2fce33635'
RECEIPT = REFS / '075-msg-prospective-riken-blind-2026-11-30.json'
ARCHIVE_SLUG = SLUG + '-v80-source-held'
OWNERS = ('ccjjllt', 'zhuating')
SCANS = 183


def verified_bridge():
    receipt = json.loads(RECEIPT.read_bytes())
    bridge = receipt['result']
    raw = (json.dumps(bridge, indent=2, allow_nan=False) + '\n').encode()
    files = bridge['output_sha256']
    if (receipt['ref'] != BRIDGE_REF or receipt['status'] != 'VERIFIED_BRIDGE'
            or receipt['kaggle_status'] != 'COMPLETE' or receipt['competition_submission']
            or receipt['aggregate_sha256'] != BRIDGE_PIN or sha256(raw).hexdigest() != BRIDGE_PIN
            or (bridge['status'], bridge['cases'], bridge['scans'], bridge['paired']) !=
            ('BRIDGED', CASE_LIMIT, SCANS, CASE_LIMIT)
            or bridge['policy'] != POLICY or bridge['train_sha256'] != TRAIN_SHA
            or bridge['labels_exported'] or bridge['competition_submission']
            or tuple(bridge['source_holdout']) != SOURCE_MASK
            or set(bridge['input_fields']) != INPUT_COLUMNS or set(files) != INPUT_FILES
            or any(not re.fullmatch('[0-9a-f]{64}', pin) for pin in files.values())):
        raise ValueError('Expected the exact verified prospective RIKEN64 acquisition')
    return bridge


def build_archive(out, owner, original):
    if owner not in OWNERS:
        raise ValueError('Use an owner with verified status access to the prospective bridge')
    bridge = verified_bridge()
    source = (original / 'lb-0-511-casmi-v80.ipynb').read_bytes()
    metadata = (original / 'kernel-metadata.json').read_bytes()
    if (sha256(source).hexdigest(), sha256(metadata).hexdigest()) != (BASE_SHA, META_SHA):
        raise ValueError('Expected the original v80 published source and T4 metadata')
    book = prepare_book(json.loads(source), BRIDGE_PIN, bridge, bridge_slug=BRIDGE_SLUG,
                        blocked_sources=SOURCE_MASK, expected_adduct=ADDUCT)
    tail = book['cells'][-1]
    code = ''.join(tail['source'])
    marker = "artifacts = ['acquisition_bridge_seal.json',"
    identity = "bridge['identity_audit_sha256']"
    audited_query = "bridge['audited_queries_sha256']"
    if code.count(marker) != 1 or code.count(identity) != 2 or code.count(audited_query) != 1:
        raise ValueError('The inherited archive tail changed')
    code = code.replace(marker, marker + '\n                 ' + ', '.join(map(repr, EXTRA_ARTIFACTS)) + ',')
    # Qualification is part of the prospective bridge itself. Its only acquisition payload is test.parquet.
    code = code.replace(identity, "digest('acquisition_bridge_seal.json')").replace(audited_query, 'query_sha')
    compile(code, ARCHIVE_SLUG, 'exec')
    tail.update(id='riken-prospective-v80-source-held-archive', source=code.splitlines(keepends=True))
    content = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(content) >= 1_000_000:
        raise ValueError('The prospective archive exceeds the Kaggle notebook source limit')
    meta = json.loads(metadata)
    pin_mounts(meta, json.loads(CUSTODY.read_bytes())['catalog_observation'])
    meta.pop('id_no')
    meta.update(id=f'{owner}/{ARCHIVE_SLUG}', title=ARCHIVE_SLUG, code_file='experiment.ipynb', is_private=True)
    meta['kernel_sources'].append(BRIDGE_REF)
    return write_package(out, meta, content, dict(
        device='NvidiaTeslaT4', labels_mounted=False, bridge_ref=BRIDGE_REF, bridge_sha256=BRIDGE_PIN,
        query_sha256=bridge['output_sha256']['test.parquet'], cases=CASE_LIMIT, scans=SCANS,
        identity_audit_scope='prospective bridge seal with embedded qualification',
        source_sha256=BASE_SHA, source_metadata_sha256=META_SHA,
        outputs=['pc_guard_blind_seal.json', 'pc_guard_gpu_archive.json', 'koushik_stock.csv',
                 'e004_candidate_inputs.json', *EXTRA_ARTIFACTS]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--owner', choices=OWNERS, required=True)
    cli.add_argument('--original', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build_archive(**vars(cli.parse_args())), allow_nan=False))
