"""Package paired VT insertion and fill rules over sealed Koushik output."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import zlib

from build import AUTHOR, CONFIG, H, HERE, auth_merge


AUTHOR_PATH = Path('/private/tmp/enveda-0511-koushik-v1-original-20261128/lb-0-511-casmi-v80.ipynb')
LEGACY_PACKS = Path('/private/tmp/enveda-1128-vtfill')
LEGACY_RECEIPT = HERE.parents[2] / 'data/references/075-vt-fill-2026-11-28.json'
SMOKE_SEAL = 'd92c126ce5c9b5ea6c177192a5afa164c824d11cc8818c07ccca274a8699b147'
PREFIX = 'enveda-075-vt-public-rules-'
COHORTS = ('np60', 'class1')


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'The existing VT source no longer contains a unique anchor for {old}')
    return source.replace(old, new)


def rule_set(replay_source):
    base, = (ast.literal_eval(node.value) for node in ast.parse(replay_source).body
             if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'RULE'
                                                    for target in node.targets))
    if (base['mode'], base['pmin'], base['fill'], base['kmax']) != ('score', 1, [3, 8], 1):
        raise ValueError('The archived stock VT rule changed')
    return {
        'stock': base,
        'no_fill': {key: value for key, value in base.items() if key != 'fill'},
        'pmin2': {**base, 'pmin': 2},
        'fill4': {**base, 'fill': [4, 8]},
    }


def read_pinned(path, expected, name):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'The frozen {name} bytes changed')
    return raw


def cohort_input(cohort, stage, path, member, expected):
    if path.is_file() or cohort != 'np60':
        return read_pinned(path, expected, member)
    # The NP60 staging directory was cleaned. Its two successful original
    # packages still contain the exact, disjoint query and label bytes.
    old = json.loads(LEGACY_RECEIPT.read_bytes())['cohorts'][cohort][stage]
    old_slug = f'enveda-075-vt-fill-{cohort}' + ('-score' if stage == 'score' else '')
    if old['status'] != 'COMPLETE' or old['ref'] != f'jiyujia/{old_slug}/1':
        raise ValueError(f'No frozen successful NP60 {stage} package available')
    source = read_pinned(LEGACY_PACKS / f'{cohort}-{stage}' / 'run.py', old['source_sha256'], 'NP60 source')
    packed, = (ast.literal_eval(node.iter.func.value) for node in ast.walk(ast.parse(source))
               if isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
               and isinstance(node.iter.func, ast.Attribute) and node.iter.func.attr == 'items'
               and isinstance(node.iter.func.value, ast.Dict))
    encoded, recorded = packed[member]
    raw = zlib.decompress(base64.b64decode(encoded))
    if recorded != expected or sha256(raw).hexdigest() != expected:
        raise ValueError(f'The archived NP60 {member} differs from the original panel')
    return raw


def build(args):
    owner, original, folder, query_sha, label_sha = CONFIG[args.cohort]
    blind = PREFIX + args.cohort
    replay_source = (HERE / 'replay.py').read_text()
    rules = rule_set(replay_source)
    if args.cohort == 'class1':
        rules['fill6'] = {**rules['stock'], 'fill': [6, 8]}
    variants = tuple(name for name in rules if name != 'stock')
    if args.version < 1:
        raise ValueError('Specify a positive, exact parent kernel version')
    if args.stage == 'replay':
        if not re.fullmatch(r'[a-f0-9]{64}', args.gpu_seal or ''):
            raise ValueError('Require the exact original GPU seal SHA-256')
        fill6_counter = "'fill6_changed':arms['fill6']!=arms['stock']"
        public_counters = "'pmin2_changed':arms['pmin2']!=arms['stock'],'fill4_changed':arms['fill4']!=arms['stock']"
        if 'fill6' in rules:
            public_counters += ',' + fill6_counter
        replay_source = replace_once(replay_source, fill6_counter, public_counters)
        source = f'{owner}/{original}/{args.version}'
        files = {
            'replay.py': replay_source.encode(),
            'author_merge.py': auth_merge(args.author),
            'query.parquet': cohort_input(args.cohort, args.stage, Path(folder) / 'blind/test.parquet',
                                          'query.parquet', query_sha),
        }
        slug, datasets, bootstrap = blind, [], ''
        call = f"""from replay import replay, digest
    import replay as archived
    gpu, = (p for p in inputs.rglob({(args.cohort + '_koushik_seal.json')!r}) if {original!r} in p.parts)
    if digest(gpu) != {args.gpu_seal!r}:
        raise ValueError('Expected the exact sealed original GPU result')
    archived.ARMS = {rules!r}
    replay(tmp, out, {args.cohort!r}, {original!r}, {source!r}, {query_sha!r}, {SMOKE_SEAL!r})"""
    else:
        if not re.fullmatch(r'[a-f0-9]{64}', args.seal_sha or ''):
            raise ValueError('Require the exact prediction seal SHA-256')
        score_source = (HERE / 'score.py').read_text()
        score_source = replace_once(score_source, "names=('before','stock','no_fill','fill6')",
                                    f"names={('before', *rules)!r}")
        score_source = replace_once(score_source, "for arm in ('no_fill','fill6'):", f'for arm in {variants!r}:')
        label_file = 'labels.parquet' if args.cohort == 'np60' else 'score_labels.parquet'
        files = {
            'score.py': score_source.encode(),
            'labels.parquet': cohort_input(args.cohort, args.stage, Path(folder) / 'private' / label_file,
                                           'labels.parquet', label_sha),
            'c39_request_cache.py': (HERE.parent / 'virtual_np/c39_request_cache.py').read_bytes(),
        }
        source = f'{owner}/{blind}/{args.version}'
        slug, datasets, bootstrap = blind + '-score', [H['WHEEL']], H['METRIC_BOOTSTRAP']
        call = f"""from score import grade, sha
    import json
    seal, = (p for p in inputs.rglob('vt_fill_seal.json') if {blind!r} in p.parts)
    if sha(seal) != {args.seal_sha!r} or json.loads(seal.read_bytes())['controls'] != {rules!r}:
        raise ValueError('The sealed predictions use different VT rules')
    grade(tmp, out, {args.cohort!r}, {blind!r}, {args.seal_sha!r}, {label_sha!r})"""

    for name, raw in files.items():
        if name.endswith('.py'):
            compile(raw, name, 'exec')
    packed = {name: H['pack'](raw) for name, raw in files.items()}
    code = f"""import base64,hashlib,sys,subprocess,tempfile,zlib
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{bootstrap}
with tempfile.TemporaryDirectory(prefix='vt-public-rules-') as d:
    tmp=Path(d)
    for name,(encoded,pin) in {packed!r}.items():
        raw=zlib.decompress(base64.b64decode(encoded))
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,d)
    {call}
"""
    compile(code, slug, 'exec')
    meta = dict(id=f'{owner}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=False, docker_image=H['IMAGE'],
                competition_sources=[], kernel_sources=[source], dataset_sources=datasets)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run.py').write_text(code)
    (args.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(slug=slug, runtime_sha256=sha256(code.encode()).hexdigest(), source=source,
                original_author_sha256=AUTHOR, controls=rules)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('replay', 'score'))
    parser.add_argument('cohort', choices=COHORTS)
    parser.add_argument('--author', type=Path, default=AUTHOR_PATH)
    parser.add_argument('--gpu-seal')
    parser.add_argument('--seal-sha')
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(parser.parse_args())))
