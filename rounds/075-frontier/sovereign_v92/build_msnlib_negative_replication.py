"""Replicate the fixed negative-ion C34/v90 policy on a separate native MS2 source."""

import argparse
import json
from pathlib import Path

from build_0531_negative_rrf_notebook import V90_SHA
from build_0531_negative_rrf_replay import CHECKPOINT, RUNNER as REPLAY_RUNNER, runtime_source
from build_e217_paired_scan_cpu import pick_functions
from build_gnps_negative_panel import RECORD as GNPS_RECORD, SLUG as GNPS_PANEL
from build_msnlib_negative_panel import LABEL_FILE, OWNER, QUERY_FILE, SEAL, SLUG as PANEL_SLUG
from build_negative_c34_complement_cpu import native_c34_bundle
from build_negative_rrf_guard_cpu import RUNNER as GUARD_RUNNER
from run_phase6a_5panel_cpu import CPU_IMAGE


SLUG = 'enveda-075-wave27-msnlib-negative-replication'


RUNNER = r'''
from hashlib import file_digest, sha256
from tempfile import TemporaryDirectory

with find_file(SCORER_MOUNT, CKPT).open('rb') as handle:
    assert file_digest(handle, 'sha256').hexdigest() == V90_PIN


def wrong_peaks(group, donor):
    replacement = []
    for scan in group:
        closest = min(donor, key=lambda source: (source['collision_energy_orig'] != scan['collision_energy_orig'],
                                                 abs(source['precursor_mz'] - scan['precursor_mz']), source['spectrum_id']))
        replacement.append({**scan, 'ms2_mzs': closest['ms2_mzs'],
                            'ms2_normalized_intensities': closest['ms2_normalized_intensities']})
    return replacement


def freeze(query, groups, out):
    provenance = {}
    with TemporaryDirectory(prefix='native-negative-msnlib-') as scratch:
        _, authored = c34(INPUT, out, Path(scratch), query, AUTHORED, provenance)
    if not authored or not authored.keys() <= groups.keys():
        raise ValueError('Unexpected C34 result roster')
    parents = {mid: float(np.median([neutral_mass_from_adduct(s['precursor_mz'], s['adduct']) for s in scans]))
               for mid, scans in groups.items()}
    compact, full = grab_pool(), open_pubchem()
    rows = []
    for mid, group in groups.items():
        parent = parents[mid]
        stock = list(metric_slates((authored.get(mid) or {}).get('pc', [])[:25]))
        shortlists, compact_keys, _ = retrieve(group, parent, compact, full)
        c34_keys = [key for key in stock if key not in compact_keys]
        v90_keys = list(shortlists.get('15', {}))
        scorer._mol_cache.clear()
        seed = int(sha256(mid.encode()).hexdigest()[:16], 16)
        permuted = np.random.default_rng(seed).permutation(v90_keys).tolist()
        donor = min((x for x in groups if x != mid), default=None,
                    key=lambda x: (abs(parents[x] - parent), x))
        donor_gap = abs(parents[donor] - parent) if donor else None
        matched = donor is not None and donor_gap <= 12
        wrong = stock
        if matched:
            wrong_shortlists, same_compact_keys, _ = retrieve(wrong_peaks(group, groups[donor]), parent, compact, full)
            scorer._mol_cache.clear()
            assert same_compact_keys == compact_keys
            wrong = swap(stock, c34_keys, list(wrong_shortlists.get('15', {})), 5)
        evaluated = dict(c34=stock, wide_rrf=fuse(c34_keys, v90_keys),
                         head_5=swap(stock, c34_keys, v90_keys, 5),
                         permuted_5=swap(stock, c34_keys, permuted, 5), wrong_5=wrong)
        rows.append(dict(mid=mid, evaluated=evaluated, donor=donor if matched else None,
                         donor_gap=donor_gap if matched else None, compact_keys=sorted(compact_keys),
                         native_c34_size=len(stock), v90_size=len(v90_keys)))
        if len(rows) % 16 == 0:
            print('[msnlib-negative-replication] scored', len(rows), 'of', len(groups), flush=True)
    raw = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
    pin = sha256(raw).hexdigest()
    (out / (OUTPUT_STEM + '_predictions.json')).write_bytes(raw)
    print('[msnlib-negative-replication] sealed', pin, flush=True)
    return rows, pin, provenance


def grade(rows, path):
    labels = pd.read_parquet(path).set_index('molecule_id', verify_integrity=True)
    if set(labels.index) != {row['mid'] for row in rows}:
        raise ValueError('The detached label roster differs from the prediction seal')
    cohorts = defaultdict(list)
    for row in rows:
        label = labels.loc[row['mid']]
        truth, scaffold = official_digest_and_scaf(label.truth_smiles)
        if scaffold != label.generic_scaffold:
            raise ValueError('The detached scaffold audit differs from the metric normalization')
        row['ranks'] = {arm: slate.index(truth) + 1 if truth in slate else 0 for arm, slate in row['evaluated'].items()}
        row['scaffold'] = scaffold
        cohorts['all'].append(row)
        cohorts[f"source_{label.source}"].append(row)
        if row['donor']:
            cohorts['matched_wrong'].append(row)
        if truth not in row['compact_keys']:
            cohorts['outside_compact'].append(row)
    result = {}
    for group, section in cohorts.items():
        result[group] = summarize(section)
        for arm, scores in result[group]['arms'].items():
            scores['top5'] = sum(0 < row['ranks'][arm] <= 5 for row in section)
    return result


seal_path = find_file(PANEL_MOUNT, SEAL)
seal = json.loads(seal_path.read_bytes())
assert seal['status'] == 'SEALED' and not seal['competition_submission'] and seal['source_record'] == SOURCE_RECORD
query = checked(seal_path.with_name(QUERY_FILE), seal['query_sha256'])
queries = pd.read_parquet(query)
assert len(queries) == seal['scans'] and queries.spectrum_id.is_unique
assert set(queries.adduct) == {'[M-H]-'} and set(queries.ionization_mode) == {'negative'}
groups = {mid: frame.to_dict('records') for mid, frame in queries.groupby('molecule_id', sort=False)}
assert len(groups) == seal['n']
rows, prediction_pin, provenance = freeze(query, groups, OUT)
labels_path = checked(seal_path.with_name(LABEL_FILE), seal['labels_sha256'])
results = grade(rows, labels_path)
report = dict(status='SCORED', competition_submission=False, panel_ref=PANEL_REF, panel_seal_sha256=digest(seal_path),
              query_sha256=seal['query_sha256'], predictions_sha256=prediction_pin, n=len(rows),
              checkpoint_sha256=V90_PIN, c34_source_sha256=C34_SHA, c34_assets=provenance,
              policy='Top-five shared-voter swap with frozen C34 candidate counts; compare wide RRF and fixed controls.',
              c34_missing=sum(not row['native_c34_size'] for row in rows),
              elapsed_s=round(time.monotonic() - START, 3), results=results)
(OUT / (OUTPUT_STEM + '_replication_report.json')).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print('[msnlib-negative-replication] DONE', json.dumps(results['all']), flush=True)
'''


def build(out, control, panel_version, gnps=False):
    settings, helpers = native_c34_bundle(control)
    panel = GNPS_PANEL if gnps else PANEL_SLUG
    slug = 'enveda-075-wave30-gnps-negative-replication' if gnps else SLUG
    panel_ref = f'{OWNER}/{panel}/{panel_version}'
    settings.update(PANEL_MOUNT=panel, PANEL_REF=panel_ref, SEAL=SEAL, QUERY_FILE=QUERY_FILE,
                    LABEL_FILE=LABEL_FILE, V90_PIN=V90_SHA, SOURCE_RECORD=GNPS_RECORD if gnps else '21105617',
                    OUTPUT_STEM='gnps_negative' if gnps else 'msnlib_negative')
    entry = '\n'.join(f'{key} = {value!r}' for key, value in settings.items()) + '\n'
    entry += runtime_source() + '\n' + helpers + '\n'
    entry += pick_functions(REPLAY_RUNNER, ('metric_slates', 'retrieve', 'fuse', 'choose_action')) + '\n'
    entry += pick_functions(GUARD_RUNNER, ('swap', 'summarize')) + '\n'
    entry += RUNNER.replace('[msnlib-negative-replication]', '[gnps-negative-replication]') if gnps else RUNNER
    compile(entry, slug, 'exec')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'run.py').write_text(entry)
    metadata = dict(id=f'{OWNER}/{slug}', title=slug, code_file='run.py', language='python', kernel_type='script',
                    is_private=True, enable_gpu=False, enable_internet=False, enable_tpu=False, docker_image=CPU_IMAGE,
                    dataset_sources=[settings[key] for key in ('ASSET', 'POPULARITY', 'FOLD', 'WHEEL')],
                    kernel_sources=[panel_ref, CHECKPOINT])
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(metadata['id'], len(entry), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--panel-version', type=int, required=True)
    parser.add_argument('--gnps', action='store_true')
    build(**vars(parser.parse_args()))
