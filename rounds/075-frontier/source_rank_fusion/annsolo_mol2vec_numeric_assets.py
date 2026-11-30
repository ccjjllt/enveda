"""Project the fixed publisher Mol2vec payload into plain numeric assets on Kaggle."""

import argparse
from inspect import getsource
import json
import math
from pathlib import Path
import pickle
import pickletools
import re

import annsolo_mol2vec_public_assets as author
from pluskal_v80_acquisition_archive import write_package
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
AUTHOR_REF = f'{author.OWNER}/{author.SLUG}/1'
SLUG = 'enveda-075-annsolo-mol2vec-numeric'
SEAL = 'annsolo_mol2vec_numeric_seal.json'
TOKENS = 'mol2vec_tokens.json'
VECTORS = 'mol2vec_vectors.npy'
WORD2VEC = 'gensim.models.word2vec Word2Vec'
FORBIDDEN_OPCODES = frozenset(('EXT1', 'EXT2', 'EXT4', 'STACK_GLOBAL', 'INST', 'OBJ', 'NEWOBJ_EX',
                               'PERSID', 'BINPERSID', 'NEXT_BUFFER', 'READONLY_BUFFER'))
MAX_ARRAY_BYTES = 64 * 1024 * 1024


class Record:
    def __new__(cls, *args):
        obj = object.__new__(cls)
        obj.state = None
        return obj

    def __setstate__(self, state):
        self.state = state


class Word2VecRecord(Record):
    pass


class DtypeRecord:
    def __init__(self, code, align=False, copy=False):
        code = code.decode('ascii') if type(code) is bytes else code
        if type(code) is not str or not re.fullmatch(r'[<>=|]?(f[48]|[iu][1248])', code):
            raise ValueError('Unexpected numeric dtype in publisher payload')
        if not all(type(flag) in (bool, int) and flag in (0, 1) for flag in (align, copy)):
            raise ValueError('Invalid dtype flags')
        self.code = code[-2:]
        self.order = code[0] if len(code) == 3 else None

    def __setstate__(self, state):
        if type(state) is not tuple or len(state) != 8 or state[0] != 3 or state[2:5] != (None, None, None):
            raise ValueError('The publisher payload requires a non-simple dtype')
        order = state[1].decode('ascii') if type(state[1]) is bytes else state[1]
        if order not in ('<', '>', '=', '|'):
            raise ValueError('Unexpected byte order in publisher dtype')
        self.order = order


class ArrayRecord:
    def __setstate__(self, state):
        if type(state) is not tuple or len(state) != 5 or state[0] != 1:
            raise ValueError('Unexpected legacy array state')
        _, shape, dtype, fortran, raw = state
        if (type(shape) is not tuple or len(shape) > 2
                or any(type(size) is not int or not 0 <= size <= MAX_ARRAY_BYTES for size in shape)
                or type(dtype) is not DtypeRecord or dtype.order is None or type(fortran) is not bool
                or type(raw) is not bytes or len(raw) != math.prod(shape) * int(dtype.code[1:])
                or len(raw) > MAX_ARRAY_BYTES):
            raise ValueError('Unexpected legacy array size, dtype or layout')
        self.payload = shape, dtype.order + dtype.code, fortran, raw


def new_array(kind, shape, placeholder):
    if kind is not ArrayRecord or shape != (0,) or placeholder != b'b':
        raise ValueError('Unexpected legacy array constructor')
    return ArrayRecord()


def legacy_text(value, encoding):
    if type(value) is not str or encoding not in ('latin1', 'latin-1') or len(value) > MAX_ARRAY_BYTES:
        raise ValueError('Unexpected legacy bytes encoding')
    return value.encode('latin-1')


def legacy_defaultdict(factory):
    from collections import defaultdict

    if factory is not int and factory is not None:
        raise ValueError('Unexpected default factory in publisher pickle')
    return defaultdict(factory)


def declared_globals():
    return {
        WORD2VEC: Word2VecRecord,
        'gensim.models.keyedvectors KeyedVectors': Record,
        'gensim.models.keyedvectors Vocab': Record,
        'gensim.utils call_on_class_only': Record,
        'numpy.random __RandomState_ctor': Record,
        'numpy ndarray': ArrayRecord,
        'numpy dtype': DtypeRecord,
        'numpy.core.multiarray _reconstruct': new_array,
        '_codecs encode': legacy_text,
        'collections defaultdict': legacy_defaultdict,
        '__builtin__ hash': Record,
        '__builtin__ long': int,
    }


class PublicModelReader(pickle.Unpickler):
    def find_class(self, module, symbol):
        try:
            return declared_globals()[f'{module} {symbol}']
        except KeyError as error:
            raise ValueError(f'Unsupported publisher pickle global: {module} {symbol}') from error

    def persistent_load(self, key):
        raise ValueError('External objects are unsupported by the public converter')


def read_publisher_payload(path, manifest):
    if path.stat().st_size != AUTHOR_BYTES or digest(path) != manifest['sha256']:
        raise ValueError('Mol2vec payload does not reproduce its publisher asset seal')
    opcodes, names, protocol = 0, set(), None
    with path.open('rb') as handle:
        for opcode, argument, position in pickletools.genops(handle):
            opcodes += 1
            if opcode.name in FORBIDDEN_OPCODES:
                raise ValueError(f'Unsupported opcode in public Mol2vec asset: {opcode.name}')
            if opcode.name == 'PROTO':
                if position != 0:
                    raise ValueError('Unexpected pickle protocol marker position')
                protocol = argument
            if opcode.name == 'GLOBAL':
                names.add(argument)
        if handle.read(1):
            raise ValueError('Unexpected data after the public pickle payload')
    if (protocol != 2 or protocol != manifest['pickle_protocol']
            or opcodes != manifest['pickle_opcodes'] or sorted(names) != manifest['pickle_globals']
            or names != declared_globals().keys()):
        raise ValueError(f'Publisher pickle does not match the allowlisted data grammar: {sorted(names)}')
    with path.open('rb') as handle:
        model = PublicModelReader(handle, fix_imports=False, encoding='bytes').load()
    if type(model) is not Word2VecRecord or type(model.state) is not dict:
        raise ValueError('Unexpected top-level object in Mol2vec pickle')
    return model.state


def field(record, name):
    return record.get(name, record.get(name.encode('ascii')))


def vocabulary(state):
    import numpy as np

    word_vectors = field(state, 'wv')
    if type(word_vectors) is Record and type(word_vectors.state) is dict:
        state = word_vectors.state
    entries = field(state, 'index2word')
    if entries is None:
        entries = field(state, 'index_to_key')
    vectors = field(state, 'vectors')
    if vectors is None:
        vectors = field(state, 'syn0')
    if type(entries) is not list or type(vectors) is not ArrayRecord or not entries:
        raise ValueError('Missing embedded vocabulary or embedding array in the publisher asset')
    words = [entry.decode('ascii') if type(entry) is bytes else entry for entry in entries]
    # The author's target function calls sentences2vec without an `unseen` token.
    # All emitted lookup tokens are unsigned decimal radius-0/1 Morgan identifiers.
    positions = [index for index, word in enumerate(words) if type(word) is str
                 and re.fullmatch(r'(0|[1-9][0-9]{0,9})', word) and int(word) <= 0xFFFFFFFF]
    numeric = [words[index] for index in positions]
    if not numeric or len(set(numeric)) != len(numeric):
        raise ValueError(f'Unexpected numeric vocabulary: {len(numeric)} rows, {len(set(numeric))} unique')
    shape, dtype, fortran, wire = vectors.payload
    if shape != (len(words), 300) or dtype[-2:] != 'f4' or fortran:
        raise ValueError('Expected one row-major float32 300-dimensional vector per token')
    matrix = np.frombuffer(wire, dtype=dtype).reshape(shape).astype('<f4', copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError('Non-finite vectors in publisher asset')
    stats = dict(publisher_rows=len(words), numeric_rows=len(numeric), skipped_non_numeric_rows=len(words)-len(numeric),
                 publisher_has_unk='UNK' in words, missing_token_policy='omit, as in the author target')
    return numeric, matrix[np.asarray(positions, dtype=np.intp)], stats


def convert(asset_pin):
    import numpy as np

    path = file_for(inputs, AUTHOR_REF, AUTHOR_SEAL)
    seal = json.loads(checked(path, asset_pin))
    if (seal['status'], seal['public_assets_only'], seal['research_inputs'], seal['inference'],
        seal['competition_submission'], seal['record'], seal['asset_license']) != (
            'sealed', True, False, False, False, AUTHOR_RECORD, 'CC-BY-4.0'):
        raise ValueError('Unexpected public-only upstream asset scope')
    manifest = seal['mol2vec']
    if (manifest['bytes'], manifest['member'], manifest['pickle_deserialized']) != (
            AUTHOR_BYTES, AUTHOR_MEMBER, False):
        raise ValueError('Unsealed publisher Mol2vec payload')
    words, matrix, vocab_stats = vocabulary(read_publisher_payload(path.with_name(AUTHOR_MOL2VEC), manifest))
    words_file, data_file = out / TOKENS, out / VECTORS
    words_file.write_text(json.dumps(words, separators=(',', ':'), ensure_ascii=True) + '\n')
    np.save(data_file, matrix, allow_pickle=False)
    result = dict(status='sealed', competition_submission=False, public_assets_only=True, research_inputs=False,
                  inference=False, source_ref=AUTHOR_REF, source_seal_sha256=asset_pin,
                  source_pickle_sha256=manifest['sha256'], pickle_globals=manifest['pickle_globals'],
                  rows=len(words), dimensions=300, dtype='little-endian float32',
                  tokens_sha256=digest(words_file), vectors_sha256=digest(data_file),
                  output_numpy_pickle=False, vocabulary=vocab_stats,
                  mapper='Fixed inert global map over the verified publisher file')
    (out / SEAL).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False), flush=True)


def build(out, asset_pin, version=1, owner=author.OWNER):
    if not re.fullmatch('[a-f0-9]{64}', asset_pin):
        raise ValueError('Need the exact completed public asset seal SHA-256')
    publisher_ref = f'{owner}/{author.SLUG}/1'
    names = dict(AUTHOR_REF=publisher_ref, AUTHOR_SEAL=author.SEAL, AUTHOR_MOL2VEC=author.MOL2VEC,
                 AUTHOR_RECORD=author.RECORD, AUTHOR_BYTES=author.MOL_BYTES, AUTHOR_MEMBER=author.MOL_MEMBER,
                 SEAL=SEAL, TOKENS=TOKENS, VECTORS=VECTORS, WORD2VEC=WORD2VEC,
                 FORBIDDEN_OPCODES=tuple(sorted(FORBIDDEN_OPCODES)), MAX_ARRAY_BYTES=MAX_ARRAY_BYTES)
    code = '\n\n'.join((
        'import json,math,pickle,pickletools,re\nfrom hashlib import sha256\nfrom pathlib import Path\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        '\n'.join(f'{key}={value!r}' for key, value in names.items()),
        functions(HERE / 'sim_pair_real_blind.py', ('file_for', 'checked')),
        functions(HERE.parent / 'formula_fiddle/catalog_prior.py', ('digest',)),
        *map(getsource, (Record, Word2VecRecord, DtypeRecord, ArrayRecord, new_array, legacy_text,
                         legacy_defaultdict, declared_globals, PublicModelReader, read_publisher_payload, field,
                         vocabulary, convert)),
        f'convert({asset_pin!r})\n',
    ))
    compile(code, 'run.py', 'exec')
    meta = dict(id=f'{owner}/{SLUG}', title=SLUG, code_file='run.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=False, enable_internet=False,
                competition_sources=[], dataset_sources=[], kernel_sources=[publisher_ref], docker_image=author.IMAGE)
    report = write_package(out, meta, code.encode(), dict(outputs=[SEAL, TOKENS, VECTORS], timeout_seconds=900))
    report['ref'] = f'{owner}/{SLUG}/{version}'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--asset-pin', required=True)
    parser.add_argument('--version', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--owner', choices=(author.OWNER, 'jiyujia'), default=author.OWNER)
    print(json.dumps(build(**vars(parser.parse_args()))))
