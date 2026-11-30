"""Build the two-scan Colab pilot from hashes of the licensed public peak lists."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen


WORK = Path('/content/enveda-duallgd-whuf-1129')
REPO = 'https://github.com/du-lab-data-science/DualLGD.git'
REVISION = '6caa282d743fd593b651ea8564388c49b656e886'
RECORD = '10.5281/zenodo.20281201'
RELEASE_BYTES = 3216660853
RELEASE_MD5 = 'dbf0c8c10243001835f63f8f04ddaf2e'
MGF_URL = 'https://massiveproxy.gnps2.org/massiveproxy/MSV000096272/other/std.mgf'
MGF_SHA = '1492a12c7cd11907cd7ce6f84ea9a5dbd0b14131be48d85a60c1ff6f11625625'
INPUT_SHA = '4817c3fe46a339f0780f9e472f67893bcee7a73102cbfe640478c287558e9c7f'
SOURCE = 'WHUF MSV000096272 CC0, sealed curation order, catalog rank 1'
SCAN_FIELDS = {'query_id', 'scan_id', 'precursor_mz', 'ion_type', 'instrument', 'peaks'}
CODE_PINS = {
    'pilot.py': 'ced384ae545577da099e7af1a35359c952cfd9e3b2ad2bc0811d1e049f73322e',
    'checkpoint_metadata.py': '841b8e76bb1d228f3fb5e0ae5ac9d18f7ec72bd78c8a45cd7122f9f37fff7517',
    'duallgd_release_fetch.py': 'ae83c16ab6f51b52c7d8a0597c0d82c834a7670dcfe7e66cf2bd0f74782a79b4',
}


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def peak_sha(peaks):
    return sha256(json.dumps(peaks, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def restore_payload(raw, descriptors):
    if sha256(raw).hexdigest() != MGF_SHA:
        raise ValueError('The public std.mgf does not match the curated MassIVE bytes')
    matches = {key: [] for key, _ in descriptors}
    for value in raw.decode('utf8').split('BEGIN IONS')[1:]:
        header, peaks = {}, []
        for line in value.split('END IONS')[0].strip().splitlines():
            if '=' in line:
                key, val = line.split('=', 1)
                header[key] = val
            elif line.strip():
                peaks.append(list(map(float, line.split()[:2])))
        if header.get('CHARGE') != '1+' or header.get('MSLEVEL') != '2':
            continue
        key = peak_sha(peaks)
        if key in matches:
            if header['SCANS'] != header['FEATURE_ID']:
                raise ValueError('Ambiguous public MGF scan identifiers')
            matches[key].append((float(header['PEPMASS']), peaks))
    cases = []
    for key, case in descriptors:
        scan = dict(case['scan'])
        hits = [peaks for precursor, peaks in matches[key] if precursor == scan['precursor_mz']]
        if len(hits) != 1:
            raise ValueError('Each frozen scan must match exactly one public MS2 spectrum')
        scan['peaks'] = hits[0]
        cases.append({'scan': dict(sorted(scan.items())), 'predicted_formula': case['predicted_formula']})
    payload = (json.dumps({'source': SOURCE, 'cases': cases}, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if sha256(payload).hexdigest() != INPUT_SHA:
        raise ValueError('Public peak restoration changed the frozen anonymous payload')
    return payload


def command(*argv, timeout):
    subprocess.run([str(x) for x in argv], cwd=WORK, check=True, timeout=timeout)


def read_public_mgf():
    path = WORK / 'public_std.mgf'
    if not path.exists():
        with urlopen(Request(MGF_URL, headers={'User-Agent': 'WHUF public data verification'}), timeout=60) as response:
            raw = response.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024 or sha256(raw).hexdigest() != MGF_SHA:
            raise ValueError('Unexpected public MassIVE response')
        path.write_bytes(raw)
    return path.read_bytes()


def check_release():
    checkpoint = WORK / 'duallgd_canopus.ckpt'
    receipt = WORK / 'duallgd_release_seal.json'
    if not checkpoint.exists() and not receipt.exists():
        print('Fetching the pinned 3.22 GB public Zenodo archive on Colab', flush=True)
        command(sys.executable, '-c',
                'from duallgd_release_fetch import fetch_release; from pathlib import Path; '
                f'fetch_release(Path({str(WORK)!r}))', timeout=1500)
    release = json.loads(receipt.read_bytes())
    if (release['status'], release['doi'], release['bytes'], release['archive_md5'],
            release['checkpoint_execution']) != ('PINNED', RECORD, RELEASE_BYTES, RELEASE_MD5, False):
        raise ValueError('The checkpoint receipt differs from the pinned Zenodo release')
    member = release['retained'][checkpoint.name]
    if member['bytes'] != checkpoint.stat().st_size or digest(checkpoint) != member['sha256']:
        raise ValueError('The CANOPUS checkpoint differs from the verified archive member')
    return checkpoint, member['sha256']


def verify_repo():
    repo = WORK / 'author'
    if not (repo / '.git').exists():
        command('git', 'init', '-q', repo, timeout=15)
        command('git', '-C', repo, 'fetch', '-q', '--depth', '1', REPO, REVISION, timeout=110)
        command('git', '-C', repo, 'checkout', '-q', '--detach', 'FETCH_HEAD', timeout=30)
    identity = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], text=True)
    if identity != REVISION or dirty:
        raise ValueError('Expected the clean pinned author tree')
    return repo


def install_python(repo):
    import tomllib

    python = WORK / 'venv/bin/python'
    if not (WORK / 'environment_ready.json').exists():
        uv = WORK / 'bootstrap/bin/uv'
        if not uv.exists():
            command(sys.executable, '-m', 'pip', 'install', '--no-deps', '--ignore-installed', '--prefix',
                    WORK / 'bootstrap', 'uv==0.10.12', timeout=180)
        command(uv, 'venv', '--python', '3.10.19', '--managed-python', WORK / 'venv', timeout=300)
        command(uv, 'pip', 'install', '--python', python, '--index-url',
                'https://download.pytorch.org/whl/cu126', 'torch==2.10.0', timeout=650)
        dependencies = tomllib.loads((repo / 'pyproject.toml').read_text())['project']['dependencies']
        # The full author dependency pins cover the imported Lightning, PyG and MIST modules.
        # Torch already comes from the official CUDA 12.6 index.
        command(uv, 'pip', 'install', '--python', python,
                *(d for d in dependencies if not d.startswith('torch (')), timeout=600)
    result = subprocess.check_output([str(python), '-c',
        'import json,platform,torch,torch_geometric; from rdkit import rdBase; '
        'assert torch.cuda.is_available(); print(json.dumps(dict(python=platform.python_version(), '
        'torch=torch.__version__, cuda=torch.version.cuda, pyg=torch_geometric.__version__, '
        'rdkit=rdBase.rdkitVersion, gpu=torch.cuda.get_device_name(0))))'], text=True, timeout=90)
    actual = json.loads(result)
    if (actual['python'], actual['torch'], actual['cuda'], actual['pyg'], actual['rdkit']) != (
            '3.10.19', '2.10.0+cu126', '12.6', '2.7.0', '2024.09.4'):
        raise ValueError(f'Unexpected GPU environment: {actual}')
    (WORK / 'environment_ready.json').write_text(result)
    return python


def remote(slots, codes):
    if not Path('/content').is_dir():
        raise ValueError('This entry is for the Colab remote runtime')
    WORK.mkdir(exist_ok=True)
    sys.path.insert(0, str(WORK))
    for name, code in codes.items():
        (WORK / name).write_text(code)
    payload = WORK / 'blind_input.json'
    payload.write_bytes(restore_payload(read_public_mgf(), slots))
    checkpoint, member_sha = check_release()
    from checkpoint_metadata import inspect
    provenance = inspect(checkpoint)
    provenance.update(checkpoint_sha256=member_sha, anonymous_input_sha256=INPUT_SHA)
    static_report = WORK / 'checkpoint_static.json'
    static_report.write_text(json.dumps(provenance, indent=2) + '\n')
    print('STATIC_METADATA', json.dumps({
        'path': str(static_report), 'checkpoint_sha256': member_sha,
        'markers': provenance['lineage_strings'], 'globals': provenance['globals'],
        'restored_input_sha256': INPUT_SHA,
    }), flush=True)

    lineage_json = os.environ.get('ENVE_DUALLGD_LINEAGE_JSON')
    if not lineage_json:
        print('AWAITING_LINEAGE: checkpoint inspected without deserialization', flush=True)
        return
    lineage = json.loads(lineage_json)
    if (lineage['record'] != RECORD or lineage['no_nist_lineage_verified'] is not True
            or lineage['observed_config']['checkpoint_sha256'] != member_sha
            or lineage['observed_config']['dataset'] != 'canopus'):
        raise ValueError('Historical encoder provenance must bind this exact CANOPUS checkpoint')
    receipt = WORK / 'lineage.json'
    receipt.write_text(lineage_json + '\n')
    repo = verify_repo()
    python = install_python(repo)
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
    prediction = WORK / 'blind_predictions.json'
    command(python, WORK / 'pilot.py', 'run', '--repo', repo, '--checkpoint', checkpoint,
            '--checkpoint-sha', member_sha, '--lineage-path', receipt, '--payload', payload,
            '--payload-sha', INPUT_SHA, '--out', prediction, '--device', 'cuda', timeout=500)
    print('BLIND_COMPLETE', json.dumps({'path': str(prediction), 'sha256': digest(prediction)}), flush=True)


def build(blind_path, public_path, output):
    if digest(blind_path) != INPUT_SHA:
        raise ValueError('Unexpected anonymous payload digest')
    blind = json.loads(blind_path.read_bytes())
    if blind['source'] != SOURCE or len(blind['cases']) != 2:
        raise ValueError('Unexpected anonymous corpus or case count')
    slots = []
    for case in blind['cases']:
        scan = dict(case['scan'])
        if scan.keys() != SCAN_FIELDS or scan['ion_type'] != '[M+H]+' or scan['instrument'] != 'qTof':
            raise ValueError('Unexpected input fields or acquisition scope')
        if not all(re.fullmatch(r'[qs]_[0-9a-f]{24}', scan[key]) for key in ('query_id', 'scan_id')):
            raise ValueError('Unsealed scan identifiers')
        key = peak_sha(scan.pop('peaks'))
        slots.append((key, {'scan': scan, 'predicted_formula': case['predicted_formula']}))
    restore_payload(public_path.read_bytes(), slots)
    here = Path(__file__).resolve().parent
    sources = {}
    for name, pin in CODE_PINS.items():
        path = here / name if name != 'duallgd_release_fetch.py' else here.parent / 'source_rank_fusion' / name
        if digest(path) != pin:
            raise ValueError(f'Frozen source changed: {name}')
        sources[name] = path.read_text()
    # Resolve the exact module namespace used by the author model; otherwise
    # isinstance would silently miss the Performer layers in the frozen pilot.
    source = sources['pilot.py']
    old = 'from src.models.duallgd_transformer import PerformerFeatureMap'
    if source.count(old) != 1:
        raise ValueError('The author import adapter no longer matches the reviewed pilot')
    sources['pilot.py'] = source.replace(old, 'from models.duallgd_transformer import PerformerFeatureMap')
    body = Path(__file__).read_text().split('\ndef build(', 1)[0]
    output.write_text(body + f'\nremote({slots!r}, {sources!r})\n')
    compile(output.read_bytes(), str(output), 'exec')
    print(json.dumps({'code_sha256': digest(output), 'public_mgf_sha256': MGF_SHA,
                      'restored_input_sha256': INPUT_SHA, 'cases': len(slots)}))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    for name in ('blind_path', 'public_path', 'output'):
        args.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    build(**vars(args.parse_args()))
