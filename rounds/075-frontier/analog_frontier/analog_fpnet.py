"""Per-molecule FPNet logits (A+B ensemble and fold-safe fold0) for a spectra parquet; run as a subprocess.

Usage: python analog_fpnet.py <spectra.parquet> <out.npz> <casmi_code_dir> <fold0.pt> <fpnet_0.pt> <fpnet_1.pt>
The parquet needs the test columns (molecule_id, ms2 arrays, adduct, ionization_mode, precursor_mz,
collision_energy_ev). Mirrors the PubChem channel's molecule_logits (per-spectrum + per-polarity merged mean).
"""
import sys

import numpy as np
import pandas as pd


def spectra_of(sub):
    out = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        out.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                        mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct,
                        prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                        ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return out[:16]


def molecule_logits(bank, spectra, chem, fpnet, merge_spectra):
    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
        ok = s["ce"] is not None and not np.isnan(s["ce"])
        items_s.append(dict(mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
                            ce=float(s["ce"]) if ok else 0.0, ce_known=1.0 if ok else 0.0,
                            n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"])))
    items_m = []
    for md in (1, -1):
        grp = [s for s in spectra if s["mode"] == md]
        if not grp:
            continue
        mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
        prec = float(np.median([s["prec"] for s in grp]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
        adducts = [s["adduct"] for s in grp]
        ad = max(adducts, key=adducts.count)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md)))
    if not items_s:
        return None
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return (0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)


def main(src, out, code_dir, fold0, *ab_paths):
    sys.path.insert(0, code_dir)
    import torch
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    banks = {"ab": fpnet.ModelBank(list(ab_paths), device=dev), "f0": fpnet.ModelBank([fold0], device=dev)}
    df = pd.read_parquet(src)
    keys, zab, zf0 = [], [], []
    for mid, sub in df.groupby("molecule_id", sort=False):
        sp = spectra_of(sub)
        try:
            a = molecule_logits(banks["ab"], sp, chem, fpnet, merge_spectra)
            b = molecule_logits(banks["f0"], sp, chem, fpnet, merge_spectra)
        except Exception as exc:  # noqa: BLE001 - a molecule without logits just loses the feature
            print("logits failed", mid, repr(exc), flush=True)
            continue
        if a is None or b is None:
            continue
        keys.append(str(mid))
        zab.append(a.astype(np.float16))
        zf0.append(b.astype(np.float16))
    np.savez(out, keys=np.array(keys), ab=np.stack(zab), f0=np.stack(zf0))
    print("fpnet logits", len(keys), "molecules on", dev, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
