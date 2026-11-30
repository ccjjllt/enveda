"""Package the DreaMS × Morgan transfer experiment using the frozen NP60 comparison."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[3]
PREFIX = 'rounds/075-frontier'
REVISION = 'b7c85d75e1659afa31fedef22f6418ea061012b2'
ASSETS = 'enveda-075-msalign-dreams-assets'
BLIND = 'enveda-075-msalign-dreams-np60'
SCORE = 'enveda-075-msalign-dreams-score'
BASE = 'jiyujia/enveda-075-np-recall-reseal/2'


def archived(path):
    return subprocess.check_output(
        ['git', 'show', f'{REVISION}:{PREFIX}/{path}'], cwd=ROOT)


def build(stage, out, panel, asset_version, blind_version):
    out.mkdir(parents=True, exist_ok=True)
    if stage == 'assets':
        code = archived('msalign/assets/prepare.py').decode()
        before = "if __name__ == '__main__':\n    main()"
        if code.count(before) != 1:
            raise ValueError('Unexpected entry point in the pinned asset preparer')
        code = code.replace(before, """if __name__ == '__main__':
    import sys
    archive, = Path('/kaggle/input').rglob('msalign_star_massspecgym_mces_1.zip')
    sys.argv.extend(['--archive', str(archive), '--with-dreams'])
    main()""")
        compile(code, 'prepare.py', 'exec')
        (out / 'prepare.py').write_text(code)
        metadata = dict(id='jiyujia/' + ASSETS, title=ASSETS, code_file='prepare.py',
                        language='python', kernel_type='script', is_private=True, enable_gpu=False,
                        enable_internet=True, kernel_sources=['jiyujia/enveda-075-msalign-public-assets/1'])
    else:
        if panel is None:
            raise ValueError('The sealed NP60 panel is required')
        with TemporaryDirectory() as tmp:
            tree = Path(tmp)
            for relative in ('msalign/build.py', 'msalign/build_compare.py', 'msalign/assets/prepare.py',
                             'msalign/scoring/compare.py', 'msalign/scoring/score.py', 'msalign/exposure.json',
                             'four_arm/assemble.py', 'four_arm/retrieval_pilot_score.py', 'virtual_np/build.py'):
                file = tree / relative
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(archived(relative))
            if stage == 'blind':
                name = BLIND
                ref = f'jiyujia/{ASSETS}/{asset_version}'
                command = ['build.py', '--prepared-assets', '--asset-kernel', ref, '--dreams-kernel', ref,
                           '--device', 'cpu']
            else:
                name = SCORE
                compare = tree / 'msalign/scoring/compare.py'
                source = compare.read_text()
                old = "CHANNEL = 'bins_fingerprint'"
                if source.count(old) != 1:
                    raise ValueError('Unexpected scoring channel in the pinned comparator')
                compare.write_text(source.replace(old, "CHANNEL = 'dreams_fingerprint'"))
                command = ['build_compare.py', '--scoring-kernel', f'jiyujia/{BLIND}/{blind_version}']
            subprocess.run([sys.executable, '-B', *command, '--baseline-kernel', BASE,
                            '--panel', str(panel.resolve()), '--out', str(out.resolve())],
                           cwd=tree / 'msalign', check=True)
            metadata = json.loads((out / 'kernel-metadata.json').read_bytes())
            metadata.update(id='jiyujia/' + name, title=name)
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('stage', choices=['assets', 'blind', 'score'])
    args.add_argument('--out', type=Path, required=True)
    args.add_argument('--panel', type=Path)
    args.add_argument('--asset-version', type=int, default=1)
    args.add_argument('--blind-version', type=int, default=1)
    build(**vars(args.parse_args()))
