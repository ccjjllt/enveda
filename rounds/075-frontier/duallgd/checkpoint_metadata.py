"""Inspect provenance strings in an upstream Torch ZIP without deserializing it."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from pickletools import genops
from zipfile import ZipFile


KEYS = {'encoder', 'decoder', 'augment_data', 'name', 'datadir', 'merge', 'spec_features'}
LINEAGE_MARKERS = ('canopus', 'mist_', 'mona', 'nist', 'msg', 'massspecgym', 'noaug', '_aug', 'combined', 'duallgd')


def inspect(checkpoint):
    with ZipFile(checkpoint) as archive:
        state, = [entry for entry in archive.infolist() if Path(entry.filename).name == 'data.pkl']
        if not 0 < state.file_size < 16 * 1024 * 1024:
            raise ValueError('Unexpected size for the Torch pickle metadata member')
        raw = archive.read(state)

    globals_used = set()
    names = set()
    config_spans = []
    context = []
    for op, argument, offset in genops(raw):
        if op.name == 'GLOBAL':
            globals_used.add(argument)
        if op.name in ('UNICODE', 'BINUNICODE', 'SHORT_BINUNICODE'):
            name = argument.replace('\\', '/').rsplit('/', 1)[-1]
            if len(name) <= 160 and any(marker in name.lower() for marker in LINEAGE_MARKERS):
                names.add(name)
            if argument in KEYS:
                context.append((argument, offset, []))
        keep = []
        for key, start, following in context:
            if offset == start:
                keep.append((key, start, following))
                continue
            value = argument
            if isinstance(argument, str):
                value = argument.replace('\\', '/').rsplit('/', 1)[-1][:160]
            elif not isinstance(argument, (int, float, bool, type(None))):
                value = None
            following.append([op.name, value])
            if len(following) == 20:
                config_spans.append({'key': key, 'offset': start, 'following': following})
            else:
                keep.append((key, start, following))
        context = keep
    return {'file': checkpoint.name, 'pickle_member': state.filename, 'pickle_member_sha256': sha256(raw).hexdigest(),
            'globals': sorted(globals_used), 'lineage_strings': sorted(names), 'config_opcode_contexts': config_spans,
            'deserialized': False}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.checkpoint), indent=2))
