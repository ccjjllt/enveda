"""Score terminal v80 H/Na comparison arms on the independently bound MultiMS2 roster."""

import argparse
from base64 import b64encode
import csv
from hashlib import sha256
from inspect import getsource
from io import StringIO
import json
from pathlib import Path
import re
from runpy import run_path
from zlib import compress

import multims2_adduct_c34_grade as multi
import riken_fp_uniq as custody


ROOT = multi.ROOT
HERE = Path(__file__).resolve().parent
OUTPUT = 'multims2_v80_terminal_grade.json'
SLUG = 'enveda-075-multims2-v80-terminal-grade'
RELAY_SLUG = 'enveda-075-multims2-v80-terminal-prediction-relay'
THREE_ARM_SLUGS = {
    SLUG: 'enveda-075-multims2-v80-grade-split',
    RELAY_SLUG: 'enveda-075-multims2-v80-relay-split',
}
RELAY_SEAL = 'multims2_v80_terminal_prediction_relay.json'
FILES = ('submission_before_vt.csv', 'submission.csv')


def paired_scores(truth, ranks, order, name, arm, baseline):
    tested, stock = ranks[arm, name], ranks[baseline, name]
    rows = [dict(molecule_id=alias, scaffold=alias, stock=stock[alias], tested=tested[alias])
            for alias in sorted(truth)]
    scores = summary(rows, 'tested', 'stock')
    scores['paired_identity_ci95'] = scores.pop('paired_scaffold_ci95')
    for cutoff in scores['cutoffs'].values():
        cutoff.update(gained=len(cutoff['gained']), lost=len(cutoff['lost']))
    scores['changed_slates'] = sum(order[arm, name][q] != order[baseline, name][q] for q in truth)
    scores['changed_heads'] = sum(order[arm, name][q][0] != order[baseline, name][q][0] for q in truth)
    return scores


def grade(out, pins):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.*')
    bridge_path = checked(mounted('acquisition_bridge_seal.json', pins['bridge']['ref'].split('/')[1]), pins['bridge']['pin'])
    bridge = json.loads(bridge_path.read_bytes())
    locked = checked(mounted(pins['freeze']['seal'], pins['freeze']['ref'].split('/')[1]), pins['freeze']['pin'])
    roster = json.loads(checked(locked.with_name(pins['freeze']['roster']), pins['freeze']['roster_pin']).read_bytes())
    asset_path = checked(mounted(SOURCE_SEAL, pins['asset']['ref'].split('/')[1]), pins['asset']['pin'])
    asset = json.loads(asset_path.read_bytes())
    if (bridge['status'], bridge['cases'], bridge['scans'], bridge['labels_exported'], bridge['competition_test_read'],
            bridge['scope'], roster['scope'], asset['data_license']) != ('BRIDGED', 32, 64, False, False, SCOPE, SCOPE, 'CC0-1.0'):
        raise ValueError('Unexpected source-held bridge or author data')
    labels, _, _ = bind_truth(checked(asset_path.with_name(SOURCE_ROWS), asset['cid_sha256']), roster['pairs'])
    chosen = {}
    for alias, identity in sorted(labels.items()):
        chosen.setdefault(identity, alias)
    truth = {alias: identity for identity, alias in chosen.items()}
    sample = checked(bridge_path.with_name('sample_submission.csv'), bridge['output_sha256']['sample_submission.csv'])
    if len(truth) != 32 or set(truth) != set(original_slates(sample.read_bytes())):
        raise ValueError('The detached author assignments differ from the frozen one-pair-per-structure roster')
    relay_path = None
    if relay := pins.get('relay'):
        relay_path = checked(mounted(RELAY_SEAL, relay['ref'].split('/')[1]), relay['pin'])
        relay_record = json.loads(relay_path.read_bytes())
        if relay_record != prediction_relay_seal(pins['bridge']['pin'], pins['arms']):
            raise ValueError('Anonymous prediction relay differs from the verified source runs')

    identify = identity_function()
    order, ranks = {}, {}
    for arm, spec in pins['arms'].items():
        for name in FILES:
            path = relay_path.with_name(relay_filename(arm, name)) if relay_path else mounted(name, spec['ref'].split('/')[1])
            path = checked(path, spec['files'][name])
            labels_free = original_slates(path.read_bytes())
            if labels_free.keys() != truth.keys():
                raise ValueError('A terminal arm changed the blind query roster')
            order[arm, name] = labels_free
            ranks[arm, name] = {alias: next((i for i, literal in enumerate(values, 1)
                                           if identify(literal) == truth[alias]), 0)
                                for alias, values in labels_free.items()}
    result = {name: {arm: paired_scores(truth, ranks, order, name, arm, 'stock') for arm in pins['arms']}
              for name in FILES}
    record = dict(status='scored', cases=len(truth), pinned_inputs=pins, metrics=result,
                  unit='One independently rebound H/Na acquisition pair per normalized, training-seen structure.',
                  per_query_labels_exported=False, competition_submission=False, competition_test_read=False)
    if 'split' in pins['arms']:
        record['split_vs_proton_only'] = {name: paired_scores(truth, ranks, order, name, 'split', 'proton_only')
                                          for name in FILES}
    write_json(out/OUTPUT, record)
    print(json.dumps(record, allow_nan=False), flush=True)


def packaging_arm(path, bridge, label):
    item = json.loads(path.read_bytes())
    if (item['status'], item['kaggle_status'], item['arm'], item['bridge_sha256'], item['competition_submission']) != (
            'VERIFIED_TERMINAL', 'COMPLETE', label, bridge['aggregate_sha256'], False):
        raise ValueError(f'Expected a completed verified source-held terminal arm: {label}')
    fields = item['output_sha256']
    if not all(isinstance(fields[name], str) and re.fullmatch(r'[0-9a-f]{64}', fields[name]) for name in FILES):
        raise ValueError('Both exact v80 outputs are required')
    if not re.fullmatch(r'[^/]+/[^/]+/[1-9][0-9]*', item['ref']):
        raise ValueError('The original run must use an exact version')
    return dict(ref=item['ref'], files={name:fields[name] for name in FILES})


def terminal_pins(stock, proton_only, split=None):
    root=ROOT/'data/references'
    bridge=json.loads((root/'075-multims2-v80-acquisition-bridge-2026-12-01.json').read_bytes())
    predecessor=json.loads((root/'075-multims2-adduct-c34-grade-2026-12-01.json').read_bytes())
    if (bridge['status'],predecessor['status']) != ('VERIFIED_BRIDGE','VERIFIED_SCORE'):
        raise ValueError('Require the verified anonymous bridge and detached C34 precursor comparison')
    frozen=predecessor['refs']['freeze']
    pins=dict(bridge=dict(ref=bridge['ref'],pin=bridge['aggregate_sha256']),asset=predecessor['refs']['asset'],
              freeze=dict(predecessor['refs']['freeze_mount'],seal=frozen['seal'],roster=frozen['roster'],roster_pin=frozen['pair_sha256']),
              arms={'stock':packaging_arm(stock,bridge,'stock'),'proton_only':packaging_arm(proton_only,bridge,'proton_only')})
    if split is not None:
        pins['arms']['split']=packaging_arm(split,bridge,'split')
    return pins


def relay_filename(arm, name):
    return f'{arm}__{name}'


def prediction_relay_seal(bridge_pin, arms):
    return dict(status='sealed', bridge_sha256=bridge_pin, arms=arms, rows_per_file=32,
                labels_mounted=False, labels_exported=False, competition_submission=False, competition_test_read=False)


def comparison_slug(base, arms):
    return THREE_ARM_SLUGS[base] if 'split' in arms else base


def write_package(out, slug, owner, code, output, image, kernels, datasets):
    compile(code,slug,'exec')
    meta=dict(id=f'{owner}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_internet=False,docker_image=image,competition_sources=[],
              dataset_sources=datasets,kernel_sources=kernels)
    out.mkdir(parents=True,exist_ok=False)
    metadata=(json.dumps(meta,indent=2)+'\n').encode()
    (out/'run.py').write_bytes(code)
    (out/'kernel-metadata.json').write_bytes(metadata)
    return dict(ref=f'{meta["id"]}/1',runtime_sha256=sha256(code).hexdigest(),metadata_sha256=sha256(metadata).hexdigest(),
                observer_output=output,private=True,device='CPU',internet=False,competition_submission=False,mounts=kernels)


def package_prediction_relay(out, bridge_pin, arms, payloads, owner='qingyu1232'):
    expected={(arm,name):pin for arm,spec in arms.items() for name,pin in spec['files'].items()}
    if expected.keys() != payloads.keys():
        raise ValueError('Need one byte-exact payload for each verified terminal arm output')
    encoded={}
    aliases=None
    for (arm,name),pin in expected.items():
        raw=payloads[arm,name]
        if len(raw)>256_000 or sha256(raw).hexdigest()!=pin:
            raise ValueError(f'Unexpected verified terminal bytes: {arm}/{name}')
        table=csv.DictReader(StringIO(raw.decode()))
        rows=list(table)
        roster={row['molecule_id'] for row in rows}
        if (table.fieldnames != ['molecule_id','smiles'] or len(rows)!=32 or len(roster)!=32
                or not all(re.fullmatch(r'[0-9a-f]{24}',alias) for alias in roster)
                or any(None in row or not row['smiles'] or not 1<=len(row['smiles'].split(';'))<=25
                       or '' in row['smiles'].split(';') for row in rows)
                or (aliases is not None and aliases!=roster)):
            raise ValueError(f'Anonymous slates do not share the expected 32-query schema: {arm}/{name}')
        aliases=roster
        encoded[relay_filename(arm,name)]=(b64encode(compress(raw)).decode(),pin)
    seal=prediction_relay_seal(bridge_pin,arms)
    code=(
        'from base64 import b64decode\nfrom hashlib import sha256\nimport json\n'
        'from pathlib import Path\nfrom zlib import decompress\n\n'
        'out = Path("/kaggle/working")\n'
        f'payloads = {encoded!r}\nseal = {seal!r}\n'
        'for name, (encoded, pin) in payloads.items():\n'
        '    raw = decompress(b64decode(encoded, validate=True))\n'
        '    if sha256(raw).hexdigest() != pin:\n'
        '        raise ValueError(f"Anonymous terminal output changed: {name}")\n'
        '    (out / name).write_bytes(raw)\n'
        f'(out / {RELAY_SEAL!r}).write_text(json.dumps(seal, sort_keys=True, separators=(",", ":")) + "\\n")\n'
    ).encode()
    image=run_path(str(HERE.parent/'virtual_np/build.py'))['IMAGE']
    return write_package(out,comparison_slug(RELAY_SLUG,arms),owner,code,RELAY_SEAL,image,[],[])


def package(out, stock, proton_only, split=None, owner='qingyu1232', relay=None):
    pins=terminal_pins(stock,proton_only,split)
    if relay is not None:
        receipt=json.loads(relay.read_bytes())
        if (receipt['status'],receipt['kaggle_status'],receipt['ref'],receipt['result']) != (
                'VERIFIED_PREDICTION_RELAY','COMPLETE',f'{owner}/{comparison_slug(RELAY_SLUG,pins["arms"])}/1',
                prediction_relay_seal(pins['bridge']['pin'],pins['arms'])):
            raise ValueError('Expected the exact private and verified anonymous relay')
        pin=receipt['aggregate_sha256']
        if not re.fullmatch(r'[0-9a-f]{64}',pin):
            raise ValueError('Invalid prediction relay seal SHA-256')
        pins['relay']=dict(ref=receipt['ref'],pin=pin)
    common=run_path(str(HERE.parent/'virtual_np/build.py'))
    helpers=run_path(str(HERE.parent/'source_rank_fusion/real_trace_build.py'))['functions']
    identity=run_path(str(HERE.parent/'virtual_np/c39_request_cache.py'))['identity_function']
    declarations=dict(SOURCE_SEAL=multi.census.SOURCE_SEAL,SOURCE_ROWS=multi.census.SOURCE_ROWS,
                      SCOPE=multi.prediction.MULTIMS2_SCOPE,OUTPUT=OUTPUT,FILES=FILES,RELAY_SEAL=RELAY_SEAL)
    code='\n\n'.join((
        'from collections import Counter,defaultdict\nfrom functools import lru_cache\nfrom hashlib import sha256\n'
        'from io import StringIO\nfrom pathlib import Path\nimport csv,json,subprocess,sys\nimport numpy as np\ninputs=Path("/kaggle/input")',
        common['METRIC_BOOTSTRAP'],'\n'.join(f'{k}={v!r}' for k,v in declarations.items()),
        helpers(HERE.parent/'e180_holdout/curate.py',('normalize',)),
        helpers(HERE.parent/'source_rank_fusion/sim_pair_real_blind.py',('original_slates',)),
        helpers(HERE.parent/'source_rank_fusion/npx_head_protection.py',('summary',)),
        *(getsource(f) for f in (custody.digest,custody.checked,custody.mounted,custody.write_json,identity,
                                 multi.measured_energy,multi.peak_key,multi.bind_truth,relay_filename,prediction_relay_seal,
                                 paired_scores,grade)),
        f'grade(Path("/kaggle/working"),{pins!r})','',
    )).encode()
    predictions=[pins['relay']['ref']] if relay is not None else [item['ref'] for item in pins['arms'].values()]
    sources=[pins[name]['ref'] for name in ('bridge','asset','freeze')]+predictions
    return write_package(out,comparison_slug(SLUG,pins['arms']),owner,code,OUTPUT,common['IMAGE'],sources,[common['WHEEL']+'/1'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stock',type=Path,required=True)
    parser.add_argument('--proton-only',type=Path,required=True)
    parser.add_argument('--split',type=Path)
    parser.add_argument('--relay',type=Path)
    parser.add_argument('--owner',choices=('qingyu1232','zhuating','ccjjllt','jiyujia'),default='qingyu1232')
    print(json.dumps(package(**vars(parser.parse_args()))))
