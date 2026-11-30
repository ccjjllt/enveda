"""Build a private visible preflight of original v80 with the live C32 CE repair."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path

from casmi2022_v80_ce_guard import CE_GUARD, CE_RETURN, repair_engine
from production_npx import replace_once
from production_v80_c34_depth import archived_literal
from production_v80_c45_terminal import META_SHA256, PARENT, PARENT_SHA256, UPSTREAM


OWNER = 'qingyu1232'
SLUG = 'enveda-075-v80-c32-ce-production'
ARCHIVE_CELL, C32_CELL = 4, 32
ENGINE = 'casmi_engine.py'
STOCK_ENGINE_SHA256 = 'e461349b37f5097fa2c2e52cedc0716e6fa26567513bab0bb3841cc37e1d5b4f'
CUSTODY = (Path(__file__).resolve().parents[3]
           / 'data/references/075-v80-official-input-custody-2026-11-28.json')


def compact(value, ascii_only=False):
    return json.dumps(value, ensure_ascii=ascii_only, separators=(',', ':')).encode()


def patch_archive(carrier):
    source_literal, encoded = archived_literal(carrier, 'FROZEN_B64')
    digest_literal, expected = archived_literal(carrier, 'FROZEN_SHA256')
    source = base64.b64decode(encoded, validate=True)
    inner = json.loads(source)
    if expected != UPSTREAM or sha256(source).hexdigest() != UPSTREAM or compact(inner, True) != source:
        raise ValueError('Expected the exact author v80 inner notebook and original encoding')

    cells = inner['cells']
    cell = ''.join(cells[C32_CELL]['source'])
    modules_literal, modules = archived_literal(cell, 'ENG_FILES')
    original = modules[ENGINE]
    if sha256(original.encode()).hexdigest() != STOCK_ENGINE_SHA256:
        raise ValueError('Expected the exact original author C32 engine')
    fixed = repair_engine(original)
    parse_ce, = [node for node in ast.parse(fixed).body
                 if isinstance(node, ast.FunctionDef) and node.name == 'parse_ce']
    if (replace_once(fixed, CE_GUARD, CE_RETURN) != original
            or CE_GUARD.strip() not in ast.get_source_segment(fixed, parse_ce)):
        raise ValueError('The engine edit must be local to the live parse_ce function')
    compile(fixed, ENGINE, 'exec')

    changed_modules = replace_once(modules_literal, repr(original), repr(fixed))
    revised = replace_once(cell, modules_literal, changed_modules)
    _, decoded_modules = archived_literal(revised, 'ENG_FILES')
    if decoded_modules != {**modules, ENGINE: fixed}:
        raise ValueError('Unexpected changes to the C32 launch or embedded engine modules')
    compile(revised, f'inner:{C32_CELL}', 'exec')
    cells[C32_CELL]['source'] = revised.splitlines(keepends=True)
    payload = compact(inner, True)
    patched_inner = sha256(payload).hexdigest()
    carrier = replace_once(carrier, source_literal, repr(base64.b64encode(payload).decode('ascii')))
    carrier = replace_once(carrier, digest_literal, repr(patched_inner))
    return carrier, patched_inner, sha256(fixed.encode()).hexdigest()


def pin_mounts(metadata, inventory):
    versions = inventory['dataset_versions']
    training = inventory['training_kernel']
    datasets = metadata['dataset_sources']
    if (inventory['status'] != 'NO_CATALOG_UPDATE_AFTER_BASELINE_RUN' or len(datasets) != len(versions)
            or set(datasets) != versions.keys() or metadata['kernel_sources'] != [training['ref']]
            or metadata['model_sources'] or not metadata['enable_gpu'] or metadata['enable_internet']
            or metadata['machine_shape'] != 'NvidiaTeslaT4'):
        raise ValueError('Expected the original offline T4 inputs and version inventory')
    metadata['dataset_sources'] = [f"{ref}/{versions[ref]['version']}" for ref in datasets]
    metadata['kernel_sources'] = [f"{training['ref']}/{training['current_version']}"]


def build(source, metadata, out):
    source_raw, metadata_raw = source.read_bytes(), metadata.read_bytes()
    if (sha256(source_raw).hexdigest(), sha256(metadata_raw).hexdigest()) != (PARENT_SHA256, META_SHA256):
        raise ValueError('Expected the exact original author v80 notebook and metadata')
    book, settings = json.loads(source_raw), json.loads(metadata_raw)
    if compact(book) != source_raw or settings['id'] + '/1' != PARENT:
        raise ValueError('Original author notebook serialization or reference differs')

    # Only the visible commit needs smoke mode. The author's scoring rerun already executes all stages.
    original_mode = ''.join(book['cells'][0]['source'])
    mode = replace_once(original_mode, "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'")
    carrier = ''.join(book['cells'][ARCHIVE_CELL]['source'])
    updated, inner_pin, engine_pin = patch_archive(carrier)
    for index, text in ((0, mode), (ARCHIVE_CELL, updated)):
        compile(text, f'outer:{index}', 'exec')
        book['cells'][index]['source'] = text.splitlines(keepends=True)
    content = compact(book)
    if len(content) >= 1_000_000:
        raise ValueError('Kaggle notebook source exceeds the upload budget')

    pin_mounts(settings, json.loads(CUSTODY.read_bytes())['catalog_observation'])
    settings.pop('id_no')
    settings.update(id=f'{OWNER}/{SLUG}', title=SLUG, code_file='experiment.ipynb', is_private=True)
    options = (json.dumps(settings, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / settings['code_file']).write_bytes(content)
    (out / 'kernel-metadata.json').write_bytes(options)

    return dict(
        status='PACKAGED_ONLY', ref=settings['id'] + '/1', source_ref=PARENT,
        source_sha256=PARENT_SHA256, source_metadata_sha256=META_SHA256,
        original_inner_sha256=UPSTREAM, repaired_inner_sha256=inner_pin,
        original_engine_sha256=STOCK_ENGINE_SHA256, repaired_engine_sha256=engine_pin,
        notebook_sha256=sha256(content).hexdigest(), metadata_sha256=sha256(options).hexdigest(),
        notebook_bytes=len(content), changed_original_cells=[0, ARCHIVE_CELL], changed_inner_cells=[C32_CELL],
        changed_engine_function='parse_ce', visible_mode='smoke', scoring_rerun_modes_unchanged=True,
        outputs=['execution_receipt.json', 'submission_pipeline.log', 'v43_execution_receipt.json', 'submission.csv'],
        dataset_sources=settings['dataset_sources'], kernel_sources=settings['kernel_sources'],
        competition_sources=settings['competition_sources'], machine_shape=settings['machine_shape'],
        private=True, internet=False, competition_submission=False,
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'metadata', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    print(json.dumps(build(**vars(cli.parse_args())), indent=2))
