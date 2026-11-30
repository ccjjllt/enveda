"""Build clean spectral references for the frozen E180 confirmation panel, on Kaggle CPU."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import RDLogger, rdBase
from frozen_identity import describe

ROOT = Path('/kaggle/input')
SELECT = 'enveda-075-e180-nonprotonated-select'
COMP = 'enveda-casmi26-molecule-id-mass-spectra'
GNPS = 'casmi26-extlib-gnps-full'
MASSBANK = 'casmi-2026-spectral-library-massbankharmonized'
LABEL_HASH = 'd6229ce63e97928c5fb80ff61af83e90c8704600224ac37ffff92f71b3d04552'
SCAN_HASH = '4ecd197ed0525f162f3e4cf0a549d07091c2853aa737b7695542ceb54b62cb4a'
# The competition parquet records the ingest collection but has no accession/submitter field.
# Retain named acquisition collections; mixed GNPS/MoNA collections include known E180 mirrors.
TRAIN_SOURCES = {'pluskal_ms2', 'riken', 'masaryk'}


def locate(slug, name):
    hits = [p for p in ROOT.rglob(name) if slug in tuple(s.lower() for s in p.parts)]
    if len(hits) != 1:
        raise ValueError(f'{slug}/{name}: {len(hits)} matching files')
    return hits[0]


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def clean_text(value):
    if not isinstance(value, str):
        return ''
    text = value.lower().strip()
    return '' if text in ('none', 'nan', 'n/a', 'unknown', '-', 'not available') else text


def forbidden(text):
    flat = re.sub('[^a-z0-9]', '', text)
    return any(word in flat for word in ('enveda', 'msv000102122', '20436851', '21346580', 'nist'))


def normalize(mz, intensity):
    x = np.asarray(mz, dtype=float)
    y = np.asarray(intensity, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        return None
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[keep], y[keep]
    if not len(x):
        return None
    if np.any(x[1:] < x[:-1]):
        order = np.argsort(x, kind='stable')
        x, y = x[order], y[order]
    return x, y / y.max()


def near_peaks(x, y, precursor):
    keep = (y >= .01) & (x < precursor - .5)
    x, y = x[keep], y[keep]
    if len(y) > 80:
        top = np.sort(np.argsort(-y, kind='stable')[:80])
        x, y = x[top], y[top]
    norm = np.sqrt(y.sum())
    return x, np.sqrt(y) / norm if norm else y


def near_duplicate(a, b):
    x, y = a
    rx, ry = b
    if min(len(x), len(rx)) < 3:
        return False
    left, right = np.where(np.abs(x[:, None] - rx) <= .01)
    weights = y[left] * ry[right]
    seen_l, seen_r, total = set(), set(), 0.
    for n in np.argsort(-weights):
        i, j = left[n], right[n]
        if i not in seen_l and j not in seen_r:
            seen_l.add(i)
            seen_r.add(j)
            total += weights[n]
    return total >= .98 and len(seen_l) >= min(4, len(x), len(rx))


class Spectra:
    def __init__(self, scans):
        self.signatures = defaultdict(list)
        self.by_precursor = []
        for r in scans.itertuples():
            x, y = normalize(r.mzs, r.intensities)
            for project in (False, True):
                keep = y >= .01 if project else np.ones(len(y), bool)
                if keep.any():
                    self.signatures[len(x[keep])].append((float(x[keep][0]), x[keep], y[keep], project))
            self.by_precursor.append((float(r.precursor_mz), near_peaks(x, y, r.precursor_mz)))
        self.first = {}
        for size, items in self.signatures.items():
            items.sort(key=lambda t: t[0])
            self.first[size] = [t[0] for t in items]
        self.by_precursor.sort(key=lambda t: t[0])
        self.masses = [t[0] for t in self.by_precursor]

    def copy_reason(self, mz, intensity, precursors):
        pair = normalize(mz, intensity)
        if pair is None:
            return 'unusable_peaks'
        x, y = pair
        # Ignore reported polarity and precursor for the strict spectrum/projection check.
        # Compact positive spectra subtract electron mass and round to four decimals.
        for project in (False, True):
            if project:
                keep = y >= .01 - 2e-8
                rx, ry = x[keep], y[keep]
            else:
                rx, ry = x, y
            n = len(rx)
            if n not in self.first:
                continue
            first = self.first[n]
            lo, hi = bisect_left(first, rx[0] - .0012), bisect_right(first, rx[0] + .0012)
            for _, qx, qy, qproj in self.signatures[n][lo:hi]:
                if np.max(np.abs(qx - rx)) <= .0012 and np.max(np.abs(qy - ry)) <= .00015:
                    return 'projected_copy' if project or qproj else 'full_copy'
        for p in precursors:
            if not np.isfinite(p) or p <= 0:
                continue
            tol = max(.015, p * 25e-6)
            lo, hi = bisect_left(self.masses, p - tol), bisect_right(self.masses, p + tol)
            if lo < hi:
                ref = near_peaks(x, y, p)
                if any(near_duplicate(q, ref) for _, q in self.by_precursor[lo:hi]):
                    return 'near_copy'
        return None

    def searched(self, *precursors):
        for p in precursors:
            if np.isfinite(p) and p > 0:
                tol = max(.02, p * 30e-6)
                if bisect_left(self.masses, p - tol) < bisect_right(self.masses, p + tol):
                    return True
        return False


class Curator:
    def __init__(self, labels, scans):
        self.keys = set(labels.truth_key) | set(scans.raw_ik14)
        self.scaffolds = set(labels.murcko)
        self.generic = set(labels.generic_murcko)
        assert '' not in self.scaffolds | self.generic and len(self.generic) == len(labels) == 57
        self.spectra = Spectra(scans)

    @lru_cache(200000)
    def chem_reason(self, smiles):
        if not isinstance(smiles, str) or not smiles.strip():
            return 'unverifiable_structure'
        try:
            d = describe(smiles)
        except (ValueError, RuntimeError):
            d = None
        if d is None:
            return 'unverifiable_structure'
        key, _, typed, generic = d
        if key in self.keys:
            return 'held_identity'
        if typed in self.scaffolds:
            return 'held_typed_scaffold'
        if generic in self.generic:
            return 'held_generic_scaffold'
        return None

    def train(self, src, out):
        pf = pq.ParquetFile(src)
        counts = defaultdict(Counter)
        candidates = {}
        with pq.ParquetWriter(out / 'train.parquet', pf.schema_arrow, compression='zstd') as writer:
            for b in pf.iter_batches(batch_size=8192):
                sources = b.column('ingest_lib').to_pylist()
                keys = b.column('inchikey14').to_pylist()
                smiles = b.column('normalized_smiles').to_pylist()
                precursor = np.asarray(b.column('precursor_mz'))
                mz, it = b.column('ms2_mzs'), b.column('ms2_normalized_intensities')
                keep = np.zeros(len(b), dtype=bool)
                for i, (source, key, smi) in enumerate(zip(sources, keys, smiles)):
                    # Candidate supply is independent of query membership, measurements and source count.
                    candidates.setdefault((key, smi), None)
                    name = clean_text(source)
                    if forbidden(name):
                        reason = 'source_exclusion'
                    elif name not in TRAIN_SOURCES:
                        reason = 'insufficient_acquisition_provenance'
                    elif not isinstance(key, str) or len(key) != 14:
                        reason = 'missing_reference_key'
                    elif key in self.keys:
                        reason = 'held_identity'
                    else:
                        reason = self.chem_reason(smi) or self.spectra.copy_reason(mz[i].as_py(), it[i].as_py(), (precursor[i],))
                    keep[i] = reason is None
                    counts[name or 'unknown'][reason or 'retained'] += 1
                if keep.any():
                    writer.write_batch(b.filter(pa.array(keep)))
        if not sum(c['retained'] for c in counts.values()):
            raise ValueError('Empty curated train')
        pd.DataFrame(candidates.keys(), columns=['inchikey14', 'normalized_smiles']).to_parquet(out / 'structure_candidates.parquet', index=False)
        print('curated train', {s: c['retained'] for s, c in counts.items()}, flush=True)
        return dict(by_source=dict(counts), input_rows=pf.metadata.num_rows, pure_structure_pairs=len(candidates))

    def libraries(self, sources, out):
        a = pq.read_table(sources['a_meta'])
        af = a.to_pandas().reset_index(drop=True)
        am = np.load(sources['a_mz'], mmap_mode='r')
        ai = np.load(sources['a_it'], mmap_mode='r')
        build = json.loads(sources['a_build'].read_text())
        assert am.shape == ai.shape == (len(a), 128) and build['rows'] == len(a) and 'sqrt(intensity/max)' in build['format']
        b = pq.read_table(sources['b_spectra'])
        bf = b.to_pandas().reset_index(drop=True)
        assert len(a) == 198581 and len(b) == 139744
        banks = {}
        for group, table, frame in [('gnps', a, af), ('massbank', b, bf)]:
            folder = out / group
            folder.mkdir()
            counts = Counter()
            keep = []
            for r in frame.itertuples():
                if group == 'gnps':
                    name = clean_text(r.source_library)
                    p = (float(r.precursor_mz),)
                    smi = r.normalized_smiles
                    # Per-collection source naming, excluding general aggregators without submitter.
                    traceable = bool(name) and not ('ms2deepscore' in name or 'gnps-library' in name or 'mona' in name or name.endswith(':massbank'))
                    excl = forbidden(name)
                else:
                    institution = clean_text(r.source_institution)
                    authors = clean_text(r.authors)
                    source = clean_text(r.source)
                    name = ' '.join((source, institution, authors))
                    traceable = bool(source) and bool(institution or authors)
                    excl = bool(r.is_casmi_subset) or forbidden(name)
                    mode = 1 if 'pos' in str(r.ion_mode).lower() else -1
                    p = (float(r.exact_mass) + 1.007276 * mode if pd.notna(r.exact_mass) else np.nan,
                         float(r.precursor_mz) if pd.notna(r.precursor_mz) else np.nan)
                    smi = r.smiles
                if excl:
                    reason = 'source_exclusion'
                elif not traceable:
                    reason = 'insufficient_acquisition_provenance'
                elif not self.spectra.searched(*p):
                    reason = 'outside_all_query_precursor_windows'
                else:
                    reason = self.chem_reason(smi)
                    if reason is None:
                        if group == 'gnps':
                            mz, it = am[r.Index], np.square(ai[r.Index].astype(float))
                        else:
                            mz, it = r.mzs, r.intensities
                        reason = self.spectra.copy_reason(mz, it, p)
                if reason is None:
                    keep.append(r.Index)
                counts[reason or 'retained'] += 1
            indices = pa.array(keep, type=pa.int64())
            if group == 'gnps':
                pq.write_table(table.take(indices), folder / 'ext_meta.parquet')
                ii = np.asarray(keep, dtype=np.int64)
                np.save(folder / 'ext_mz.npy', am[ii]);np.save(folder / 'ext_in.npy', ai[ii])
            else:
                pq.write_table(table.take(indices), folder / 'spectra.parquet')
            banks[group] = dict(counts)
            print(group, counts, flush=True)
        return banks


def main():
    assert rdBase.rdkitVersion == '2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    started = time.monotonic()
    lp, sp = locate(SELECT, 'labels.parquet'), locate(SELECT, 'selected_spectra.parquet')
    assert digest(lp) == LABEL_HASH and digest(sp) == SCAN_HASH
    labels, scans = pd.read_parquet(lp), pd.read_parquet(sp)
    assert len(scans) == 201 and set(labels.molecule_id) == set(scans.molecule_id)
    c = Curator(labels, scans)
    sources = dict(train=locate(COMP, 'train.parquet'), a_meta=locate(GNPS, 'ext_meta.parquet'),
                   a_mz=locate(GNPS, 'ext_mz.npy'), a_it=locate(GNPS, 'ext_in.npy'), a_build=locate(GNPS, 'BUILD.json'),
                   b_spectra=locate(MASSBANK, 'spectra.parquet'))
    work = Path('/kaggle/working')
    with tempfile.TemporaryDirectory(prefix='curator-', dir=work) as tmp:
        out = Path(tmp) / 'safe'
        out.mkdir()
        banks = c.libraries(sources, out)
        train = c.train(sources['train'], out)
        outputs = {str(f.relative_to(out)): digest(f) for f in sorted(out.rglob('*')) if f.is_file()}
        assert len(outputs) == 6
        report = dict(status='sealed', queries=len(labels), spectra=len(scans), rdkit=rdBase.rdkitVersion,
                      selection_version='jiyujia/enveda-075-e180-nonprotonated-select/2', training=train, external=banks,
                      source_sha256={n:digest(p) for n,p in sources.items()}, files=outputs,
                      train_scope='Original parquet schema, only named RIKEN, Masaryk and Pluskal acquisition collections. Aggregate/mixed/unverifiable and Enveda collections excluded.',
                      external_scope='Original A/B schemas and row order. B measured and stock exact-mass+/-H, A measured windows use max(0.02 Da,30 ppm), wider than stock for these precursor masses. Positive and negative comparisons ignore polarity in all copy checks.',
                      structural_supply='All distinct original [inchikey14,normalized_smiles] pairs in first-occurrence order. No source, label, candidate membership flag, adduct, frequency or spectrum.',
                      restrictions='APRIOR, NPX, E180X, and external_delta spectral append disabled symmetrically. Pretrained spectral models retain indeterminate exposure. No E180-derived table in inference.',
                      seconds=time.monotonic()-started)
        (out/'curation_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
        out.rename(work/'safe')
        print('released', outputs, flush=True)


if __name__ == '__main__':
    main()
