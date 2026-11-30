"""Curate four independent, NMR-supported raw LC-QTOF injections on Kaggle CPU."""
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.parse import quote
import zlib

from lxml import etree
import numpy as np
import requests
from scipy.signal import find_peaks


DATASET = 'MSV000100490'
NAMESPACE = '{http://psi.hupo.org/ms/mzml}'
ACQUISITIONS = {
    'A': ('NP0352097', 'ZNOKWAQQZQCWRZ-UFUKWJPZSA-N', 288.24532, 744254174),
    'B': ('NP0352098', 'FECQGYYWDXOWIT-VFVISPJDSA-N', 302.224580206, 239125089),
    'D': ('NP0352100', 'WOEJPGAWXJOCSI-IEKSPZHNSA-N', 286.22967, 185803802),
    'F': ('NP0352102', 'IUZOFKLXEJLBAO-CHZZJNJQSA-N', 288.24532, 933503254),
}
RAW_SHA256 = {
    'A': '27522a2cde08a62cbb57e009cb7a009ec9bcdd10563711d6ab931a5a5d65eeb8',
    'B': '2236db39bb512581d1781f9eed7d37521b7906e5fb4934cd2699fed652808e39',
    'D': 'dc286d75bbb6ff06a433c556a0d0502cd7e145b5bbee86a165816a2ae8aceaf3',
    'F': '3bc21438758b0a10b5f37e9934521af2de5187c6c847f2f181eefb2e83044875',
}
SHIFTS = {
    'positive': {'[M+H]+': 1.00727647, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
                 '[M+NH4]+': 18.033823, '[M-H2O+H]+': -17.003288, '[M-2H2O+H]+': -35.013853},
    'negative': {'[M-H]-': -1.00727647, '[M-H2O-H]-': -19.017841},
}


def cvs(element):
    if element is None:
        return {}
    return {row.get('accession'):row for row in element.iterfind(NAMESPACE+'cvParam')}


def measured(row):
    if row is None or row.get('value') in (None, ''):
        return None
    value = float(row.get('value'))
    return value if np.isfinite(value) else None


def array(element):
    controlled = cvs(element)
    if not any(a in controlled for a in ('MS:1000521', 'MS:1000523')):
        raise ValueError('An eligible array has an unsupported precision or encoding')
    payload = base64.b64decode(element.findtext(NAMESPACE+'binary', default=''))
    if 'MS:1000574' in controlled:
        payload = zlib.decompress(payload)
    elif 'MS:1000576' not in controlled:
        raise ValueError('An eligible array has an unsupported compression type')
    return np.frombuffer(payload, dtype='<f8' if 'MS:1000523' in controlled else '<f4').astype(float)


def profile_centroids(mz, intensity):
    """Centroid measured profile peaks at local maxima using immediate measured neighbors."""
    if (np.diff(mz) <= 0).any():
        raise ValueError('Profile m/z grid is not strictly increasing')
    apex, _ = find_peaks(intensity, height=np.nextafter(0., 1.))
    neighbor = apex[:, None] + np.array([-1, 0, 1])
    nearby = np.abs(mz[neighbor] - mz[apex, None]) <= mz[apex, None] * 25e-6
    weights = np.where(nearby, np.maximum(0, intensity[neighbor]), 0)
    center = np.sum(mz[neighbor] * weights, axis=1) / weights.sum(axis=1)
    return center, intensity[apex]


def features(spectrum, neutral, counts, nearest):
    sp = cvs(spectrum)
    ms_level = measured(sp.get('MS:1000511'))
    counts[f'level_{ms_level}'] += 1
    if ms_level != 2:
        return None
    polarity = ('positive' if 'MS:1000130' in sp else 'negative' if 'MS:1000129' in sp else None)
    counts[f'ms2_{polarity}'] += 1
    p = spectrum.find(NAMESPACE+'precursorList/'+NAMESPACE+'precursor')
    if p is None or not polarity:
        return None
    sel = cvs(p.find(NAMESPACE+'selectedIonList/'+NAMESPACE+'selectedIon'))
    win = cvs(p.find(NAMESPACE+'isolationWindow'))
    ion = measured(sel.get('MS:1000744'))
    reported_field = 'selected ion m/z'
    if ion is None:
        ion = measured(win.get('MS:1000827'))
        reported_field = 'isolation window target m/z'
    if not ion:
        counts['missing_precursor'] += 1
        return None
    options = [(abs(ion/(neutral+shift)-1)*1e6,a) for a,shift in SHIFTS[polarity].items()]
    for error, candidate in options:
        if candidate not in nearest or error < nearest[candidate]['absolute_ppm']:
            nearest[candidate] = dict(absolute_ppm=error, precursor_mz=ion,
                                      field=reported_field, scan_id=spectrum.get('id'))
    ppm, adduct = min(options)
    counts['within_30ppm'] += int(ppm <= 30)
    if ppm > 30:
        return None
    ce = cvs(p.find(NAMESPACE+'activation')).get('MS:1000045')
    ev = measured(ce) if ce is not None and ce.get('unitAccession') == 'UO:0000266' else None
    profile = 'MS:1000128' in sp
    centroid = 'MS:1000127' in sp
    if profile == centroid:
        counts['undefined_representation'] += 1
        return None
    arrays = spectrum.find(NAMESPACE+'binaryDataArrayList')
    if arrays is None:
        counts['missing_binary_arrays'] += 1
        return None
    x, y = None, None
    for a in arrays:
        metadata = cvs(a)
        if 'MS:1000514' in metadata:
            x = array(a)
        if 'MS:1000515' in metadata:
            y = array(a)
    if x is None or y is None or len(x) != len(y):
        counts['invalid_binary_arrays'] += 1
        return None
    keep = np.isfinite(x)&np.isfinite(y)&(x>0)&(x<ion-.5)
    x,y = x[keep], y[keep]
    if profile:
        counts['valid_profile_arrays'] += 1
        x,y = profile_centroids(x,y)
    else:
        positive = y > 0
        x,y = x[positive], y[positive]
        counts['valid_centroid_arrays'] += 1
    if len(x) < 4:
        counts['too_few_fragments'] += 1
        return None
    top = np.argsort(-y, kind='stable')[:100]
    order = top[np.argsort(x[top], kind='stable')]
    return dict(scan_id=spectrum.get('id'), precursor_mz=ion, adduct=adduct, polarity=polarity,
                reported_precursor=reported_field, collision_energy_ev=ev, inferred_adduct_ppm=ppm,
                mzs=x[order].tolist(), intensities=(y[order]/y[order].max()).tolist(),
                n_fragments=len(x), fragment_intensity=float(y.sum()), from_profile=profile)


class VerifiedStream:
    def __init__(self, stream):
        self.stream, self.hasher, self.size = stream, sha256(), 0

    def read(self, n):
        raw = self.stream.read(n)
        self.size += len(raw)
        self.hasher.update(raw)
        return raw


def curate(name, declaration, session):
    npid, key, mass, expected_size = declaration
    path = quote(f'{DATASET}/raw/2026.1.15 data/simaustralene {name}.mzML')
    url = 'https://massiveproxy.gnps2.org/massiveproxy/'+path
    counts, groups, nearest = Counter(), {}, {}
    print('Downloading known raw scan archive', name, expected_size, flush=True)
    with session.get(url, headers={'Accept-Encoding':'identity'}, timeout=(25,120), stream=True) as response:
        response.raise_for_status()
        source = VerifiedStream(response.raw)
        parser = etree.iterparse(source, events=('end',), tag=NAMESPACE+'spectrum', huge_tree=False)
        for _, node in parser:
            selected = features(node, mass, counts, nearest)
            if selected is not None:
                group = (selected['adduct'], selected['collision_energy_ev'])
                previous = groups.get(group)
                if previous is None or selected['fragment_intensity'] > previous['fragment_intensity']:
                    groups[group] = selected
            node.clear()
            while node.getprevious() is not None:
                del node.getparent()[0]
        if source.size != expected_size or source.hasher.hexdigest() != RAW_SHA256[name]:
            raise ValueError(f'{name}: byte length or checksum differs from the original raw mzML run')
    rows = sorted(groups.values(), key=lambda r: (-r['fragment_intensity'], r['scan_id']))[:6]
    return (rows, dict(molecule=name, source_url=url, sha256=source.hasher.hexdigest(), bytes=source.size,
                       npmrd=npid, raw_inchikey=key, counts=counts, nearest_precursor_by_adduct=nearest,
                       selected_scans=len(rows)))


def main():
    receipt, blind = [], []
    with requests.Session() as session:
        for name, declaration in ACQUISITIONS.items():
            if receipt:
                remaining = started_request + 62 - time.monotonic()
                while remaining > 0:
                    time.sleep(min(remaining, 60))
                    remaining = started_request + 62 - time.monotonic()
            started_request = time.monotonic()
            rows, report = curate(name, declaration, session)
            for i, r in enumerate(rows):
                mid = sha256(f'075-sinularia-preselection-20261128-{name}'.encode()).hexdigest()[:24]
                sid = sha256(f'{mid}:{i}'.encode()).hexdigest()[:24]
                blind.append({k:r[k] for k in ('precursor_mz','adduct','polarity','collision_energy_ev','mzs','intensities')} |
                             dict(molecule_id=mid, spectrum_id=sid, instrument_type='QTOF'))
                report.setdefault('selection', []).append(dict(molecule_id=mid, spectrum_id=sid,
                    raw_scan_id=r['scan_id'], precursor_field=r['reported_precursor'], ppm=r['inferred_adduct_ppm'],
                    from_profile=r['from_profile'], measured_fragments=r['n_fragments']))
            receipt.append(report)
            print(name, report['counts'], 'selected', len(rows), flush=True)
    work = Path('/kaggle/working')
    observed = work/'anonymous_sinularia_queries.json'
    observed.write_text(json.dumps(blind, separators=(',', ':'), allow_nan=False)+'\n')
    (work/'sinularia_preparation.json').write_text(json.dumps(dict(dataset=DATASET,
        dataset_doi='10.25345/C56M33H53', dataset_license='CC0-1.0', paper='10.1021/jacsau.6c00591',
        centroiding='Explicit centroid arrays unchanged; explicit profile arrays use SciPy local maxima, weighted centroid of up to three contiguous measured points within 25 ppm of the apex, and apex intensity.',
        query_sha256=sha256(observed.read_bytes()).hexdigest(), receipts=receipt), indent=2)+'\n')


if __name__ == '__main__':
    main()
