"""Diagnose the MassFormer author extensions before fetching the large spectrum assets."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

import massformer_mona_assets as parent


SLUG = 'enveda-075-massformer-mona-toolchain'
REPORT = 'massformer_mona_toolchain.json'
BUILD_DEPS = ('pip==23.0.1', 'setuptools==66.0.0', 'wheel==0.38.4', 'Cython==0.29.32', 'numpy==1.23.0')


def diagnose(out):
    env = {**os.environ, 'PIP_DISABLE_PIP_VERSION_CHECK': '1', 'PYTHONNOUSERSITE': '1'}
    env.pop('PYTHONPATH', None)
    with TemporaryDirectory(prefix='massformer-toolchain-', dir=out) as temporary:
        root = Path(temporary)
        files = {name: download(root / name, *ASSETS[name]) for name in ('python.tgz', 'source.tgz')}
        extract(root / 'python.tgz', root)
        extract(root / 'source.tgz', root)
        python = str(root / 'python/bin/python3.8')
        include = root / 'python/include/python3.8'
        if not all((include / name).is_file() for name in ('Python.h', 'pyconfig.h')):
            raise FileNotFoundError(f'The pinned standalone Python headers are missing from {include}')
        source = root / f'massformer-{AUTHOR}'
        subprocess.run([python, '-m', 'ensurepip'], env=env, check=True, timeout=180)
        subprocess.run([python, '-m', 'pip', 'install', '--only-binary=:all:', *BUILD_DEPS], env=env, check=True, timeout=240)
        configuration = subprocess.check_output(
            [python, '-c', 'import json,sysconfig; print(json.dumps({k:sysconfig.get_config_var(k) '
                           'for k in ("CC","CXX","LDSHARED","CFLAGS","INCLUDEPY")}))'], env=env, text=True, timeout=30)
        commands = {name: shutil.which(name) for name in ('gcc', 'g++', 'clang', 'clang++')}
        gcc_env = {'CC': commands['gcc'], 'CXX': commands['g++'], 'LDSHARED': f"{commands['gcc']} -shared",
                   'CPPFLAGS': f"{env.get('CPPFLAGS', '')} -I{include}".strip()}
        trials = []
        for label, override in (('author_default', {}), ('system_gcc', gcc_env)):
            if any(not value for value in override.values()):
                continue
            build = root / label
            build.mkdir()
            tree = build / 'source'
            shutil.copytree(source, tree)
            process = subprocess.run([python, '-m', 'pip', '-v', 'wheel', '--no-index', '--no-deps',
                                       '--no-build-isolation', '--wheel-dir', str(build), str(tree)],
                                      env=env | override, text=True, capture_output=True, timeout=180)
            log = process.stdout + process.stderr
            report = out / f'massformer_toolchain_{label}.log'
            report.write_text(log)
            trials.append(dict(role=label, returncode=process.returncode, log=file_record(report),
                               wheel_names=sorted(p.name for p in build.glob('*.whl'))))
            if process.returncode or len(trials[-1]['wheel_names']) != 1:
                print(log[-6000:], flush=True)
                continue
            wheel, = build.glob('*.whl')
            subprocess.run([python, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel)],
                           env=env, check=True, timeout=120)
            smoke = ('import numpy as np; from massformer import algos1, algos2; '
                     'x = np.array([[0,1,0],[1,0,1],[0,1,0]], dtype=np.int64); '
                     'print(algos1.floyd_warshall(x)[0].tolist()); '
                     'print(algos2.floyd_warshall(x)[0].tolist())')
            result = subprocess.run([python, '-c', smoke], text=True, capture_output=True, env=env, timeout=90)
            distance = [[0, 1, 2], [1, 0, 1], [2, 1, 0]]
            matrices = [json.loads(row) for row in result.stdout.splitlines()] if result.returncode == 0 else []
            trials[-1].update(import_returncode=result.returncode, import_stderr=result.stderr[-1000:], matrices=matrices)
            if matrices == [distance, distance]:
                pin = file_record(wheel)
                wheel.replace(out / wheel.name)
                info = dict(status='verified', author=AUTHOR, files=files, dependencies=BUILD_DEPS,
                            compiler=label, effective_override=override, configuration=json.loads(configuration),
                            compiler_locations=commands, trials=trials, built_wheel=dict(name=wheel.name, **pin),
                            held_inputs=0, competition_submission=False)
                (out / REPORT).write_text(json.dumps(info, indent=2) + '\n')
                print(json.dumps(info), flush=True)
                return
        info = dict(status='failed', author=AUTHOR, files=files, configuration=json.loads(configuration),
                    compiler_locations=commands, trials=trials, held_inputs=0, competition_submission=False)
        (out / REPORT).write_text(json.dumps(info, indent=2) + '\n')
        print(json.dumps(info), flush=True)


def build(out):
    input_files = {name: parent.ASSETS[name] for name in ('python.tgz', 'source.tgz')}
    runtime = '\n\n'.join((
        'import json, os, shutil, subprocess, tarfile\nfrom hashlib import file_digest, md5, sha256\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom urllib.request import Request, urlopen',
        f'AUTHOR={parent.AUTHOR!r}\nASSETS={input_files!r}\nREPORT={REPORT!r}\nBUILD_DEPS={BUILD_DEPS!r}',
        *(getsource(method) for method in (parent.file_record, parent.download, parent.extract, diagnose)),
        'diagnose(Path("/kaggle/working"))\n',
    ))
    compile(runtime, SLUG, 'exec')
    meta = dict(id=f'jiyujia/{SLUG}', title=SLUG, code_file='run.py', language='python', kernel_type='script',
                is_private=True, enable_gpu=False, enable_internet=True, competition_sources=[], kernel_sources=[],
                dataset_sources=[], docker_image=parent.IMAGE)
    raw = (json.dumps(meta, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(), metadata_sha256=sha256(raw).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    print(json.dumps(build(cli.parse_args().out)))
