"""Compare distinct equal-mass decks on the sealed, complete adaptive-pool cohort."""

import argparse
import inspect
import json
import re
from hashlib import sha256
from pathlib import Path

import native_candidate_objective_broad_fit as broad
import native_candidate_objective_fit as objective


FIT_SLUG = 'enveda-075-native-broad-composition-fit'
SCORE_SLUG = 'enveda-075-native-broad-composition-score'
FIT_SEAL = 'native_broad_composition_fit_seal.json'
SCORE_SEAL = 'native_broad_composition_score.json'
SCORE_ROWS = 'native_broad_composition_rows.json'
WIDTHS = {'hard64': 64, 'random64': 64, 'random192': 192, 'hybrid192': 192}
PRIMARY = 'random192'
ROLE_PINS = {
    'train': (
        'jiyujia/enveda-075-native-candidate-objective-train/2',
        'b3ebe32be8d76175ac4f9350fb4a3260014eab33a8047936c97a3f37e289c825',
        'jiyujia/enveda-075-native-broad-adaptive-train/1',
        'e4e57eac2008d516ace0c4ecd283a62d68573ee62844508e3a40414a7330e778',
    ),
    'validation': (
        'jiyujia/enveda-075-native-candidate-objective-validation/2',
        'eaf125fd938ccece6ccf2dba2d25b5faeeac6eaa76bb0524aa38708021d02253',
        'jiyujia/enveda-075-native-broad-adaptive-validation/1',
        '9002c870942a6440ae76b2e0a9ade158624b972eca6545cce81c88babbfc3926',
    ),
}
QUERIES_PER_ROLE = {'train': 59, 'validation': 43}
NEGATIVE_COUNT = 191
COMPOSITION_FIELDS = (
    'shared_negatives', 'exclusive_negatives_per_deck', 'random_hard_negatives',
    'hybrid_hard_negatives', 'excess_hard_negatives', 'random_mean_tanimoto',
    'hybrid_mean_tanimoto', 'hybrid_minus_random_mean_tanimoto',
)


def read_pools(inputs, role, *data):
    import numpy as np

    if data != ROLE_PINS[role]:
        raise ValueError('Expected the original role-specific measured and adaptive-deck seals')
    cohort, scans, positive, negative, keys = read_source_pools(inputs, role, *data)
    if len(cohort) != QUERIES_PER_ROLE[role] or len({row['molecule_id'] for row in cohort}) != len(cohort):
        raise ValueError('The complete-width cohort lost an isolated identity')
    for row in cohort:
        random256, hybrid256, hard64 = (row[name] for name in ('random256', 'hybrid256', 'hard64'))
        if (row['accepted_distinct'] != 255 or set(random256) != set(hybrid256)
                or random256[:63] != row['random64'] or hybrid256[:63] != hard64):
            raise ValueError('An original negative deck failed the sealed prefix contract')
        random, hybrid = random256[:NEGATIVE_COUNT], hybrid256[:NEGATIVE_COUNT]
        random_keys, hybrid_keys = set(random), set(hybrid)
        overlap = len(random_keys & hybrid_keys)
        if overlap >= NEGATIVE_COUNT or len(random_keys | hybrid_keys) > 255:
            raise ValueError('This equal-width pair needs distinguishable candidate membership')
        n_random_hard = len(random_keys & set(hard64))
        query = positive[row['positive_structure_index']].astype(bool)
        candidates = np.unpackbits(negative[[random, hybrid]], axis=-1, bitorder='little').astype(bool)
        intersections = np.count_nonzero(candidates & query, axis=-1)
        unions = np.count_nonzero(candidates | query, axis=-1)
        similarities = np.divide(intersections, unions, where=unions > 0, out=np.ones_like(unions, dtype=float))
        random_mean, hybrid_mean = (float(x) for x in similarities.mean(axis=1))
        row.update(random192=random, hybrid192=hybrid, composition=dict(zip(COMPOSITION_FIELDS, (
            overlap, NEGATIVE_COUNT - overlap, n_random_hard, len(hard64), len(hard64) - n_random_hard,
            random_mean, hybrid_mean, hybrid_mean - random_mean,
        ), strict=True)))
    return cohort, scans, positive, negative, keys


def composition_summary(rows):
    from statistics import mean

    counts = {}
    for field in COMPOSITION_FIELDS:
        values = [row['composition'][field] for row in rows]
        counts[field] = {'min': min(values), 'mean': mean(values), 'max': max(values)}
    return dict(queries=len(rows), distinct_wide_queries=sum(
        row['composition']['exclusive_negatives_per_deck'] > 0 for row in rows),
        extra_hard_queries=sum(row['composition']['excess_hard_negatives'] > 0 for row in rows), fields=counts)


def source_with(function, substitutions):
    source = inspect.getsource(function)
    for original, replacement in substitutions:
        if source.count(original) != 1:
            raise ValueError(f'Cannot locate the frozen adaptation site in {function.__name__}')
        source = source.replace(original, replacement, 1)
    return source


def build(out, mode, fit_pin=None):
    if mode not in ('fit', 'score') or (mode == 'fit' and fit_pin is not None) or (
            mode == 'score' and not re.fullmatch('[a-f0-9]{64}', fit_pin or '')):
        raise ValueError('The score role requires the exact fit seal and fitting uses no learned weights')
    for module, expected in (
        (broad, '69bc920c03d137fc6373bc9d94af2a4f4de450dade6ca6caec1be3366106bbdc'),
        (objective, 'efc5ec5eeebf7b395d25940cfa3202737cf99e13144ca401111c6756327a574c'),
    ):
        if broad.digest(Path(module.__file__)) != expected:
            raise ValueError('An upstream data or model implementation changed')
    role = 'train' if mode == 'fit' else 'validation'
    data = ROLE_PINS[role]
    constants = dict(WIDTHS=WIDTHS, SOURCE_WIDTHS=broad.WIDTHS, PRIMARY=PRIMARY, ROLE_PINS=ROLE_PINS,
                     QUERIES_PER_ROLE=QUERIES_PER_ROLE, NEGATIVE_COUNT=NEGATIVE_COUNT,
                     COMPOSITION_FIELDS=COMPOSITION_FIELDS, FIT_SEAL=FIT_SEAL, SCORE_SEAL=SCORE_SEAL,
                     SCORE_ROWS=SCORE_ROWS)
    constants.update({name: getattr(broad, name) for name in ('DECK_SEAL', 'DECKS', 'NEGATIVES', 'BROAD_BATCH')})
    constants.update({name: getattr(objective, name) for name in (
        'PEAKS', 'BINS', 'BIN_WIDTH', 'WIDTH', 'FINGERPRINT', 'EPOCHS', 'SEED',
        'TEMPERATURE', 'DATA_SEAL', 'STRUCTURES', 'QUERIES',
    )})
    source_pools = source_with(broad.read_pools, (
        ('def read_pools(', 'def read_source_pools('),
        ('!= WIDTHS', '!= SOURCE_WIDTHS'),
        ('for name, width in WIDTHS.items()', 'for name, width in SOURCE_WIDTHS.items()'),
        ('for arm, width in WIDTHS.items()', 'for arm, width in SOURCE_WIDTHS.items()'),
    ))
    shared = (broad.digest, objective.mounted, objective.check_file, objective.load_data, objective.binned,
              objective.network, objective.artifact, read_pools, composition_summary,
              broad.tokens, broad.energies, broad.batches)
    fit_ref = f'{broad.OWNER}/{FIT_SLUG}/1'
    if mode == 'fit':
        body = source_with(broad.fit, (
            ('    if not torch.cuda.is_available():\n        raise ValueError("Expected the configured Kaggle GPU")\n', ''),
            ('(value.to("cuda") for value in tokens(cohort, scans, "real"))', 'tokens(cohort, scans, "real")'),
            ('network().to("cuda")', 'network()'),
            ('dtype=torch.long, device="cuda"', 'dtype=torch.long'),
            ('gpu=torch.cuda.get_device_name(), losses=losses, outputs=outputs,',
             'device="cpu", composition=composition_summary(cohort), losses=losses, outputs=outputs,'),
        ))
        args = (data,)
        slug = FIT_SLUG
    else:
        body = source_with(broad.score, (
            ('manifest["inputs"][0] == data[0] or manifest["inputs"][2] == data[2]',
             'manifest["inputs"] != list(ROLE_PINS["train"]) or manifest["device"] != "cpu"\n'
             '            or manifest["queries"] != QUERIES_PER_ROLE["train"]\n'
             '            or manifest["composition"]["distinct_wide_queries"] != QUERIES_PER_ROLE["train"]\n'
             '            or (manifest["seed"], manifest["epochs"]) != (SEED, EPOCHS)'),
            ('wrong_spectrum_parquet_row=row["wrong_spectrum_parquet_row"]) for row in cohort]',
             'wrong_spectrum_parquet_row=row["wrong_spectrum_parquet_row"],\n'
             '                    composition=row["composition"]) for row in cohort]'),
            ('primary_deck="random256",', 'primary_deck=PRIMARY, composition=composition_summary(cohort),'),
        ))
        shared += (broad.rank_matrix, broad.summarize)
        args = (data, fit_ref, fit_pin)
        slug = SCORE_SLUG
    runtime = '\n\n'.join((
        'import json,re\nfrom hashlib import file_digest\nfrom pathlib import Path\nfrom time import monotonic',
        '\n'.join(f'{name} = {value!r}' for name, value in constants.items()),
        source_pools, *(inspect.getsource(function) for function in shared), body,
        f'{mode}(Path("/kaggle/input"), Path("/kaggle/working"), *{args!r})\n',
    ))
    compile(runtime, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(runtime)
    mounts = list(data[::2])
    if mode == 'score':
        mounts.append(fit_ref)
    metadata = dict(id=f'{broad.OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, competition_sources=[],
                    dataset_sources=[], kernel_sources=mounts, docker_image=objective.IMAGE)
    path = out / 'kernel-metadata.json'
    path.write_text(json.dumps(metadata, indent=2) + '\n')
    return dict(ref=metadata['id'] + '/1', runtime_sha256=sha256(runtime.encode()).hexdigest(),
                metadata_sha256=broad.digest(path), mounts=mounts, inputs=list(data), device='cpu',
                outputs=[FIT_SEAL, *(f'{name}.pt' for name in WIDTHS)] if mode == 'fit' else [SCORE_SEAL, SCORE_ROWS])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fit', 'score'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--fit-pin')
    print(json.dumps(build(**vars(parser.parse_args()))))
