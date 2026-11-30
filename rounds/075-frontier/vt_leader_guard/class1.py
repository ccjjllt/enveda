"""Class-1-specific source/acquisition masking and exact per-candidate native library provenance."""
import ast

def reference_specialization(here):
    support=(here.parent/'library_support/run.py').read_text()
    return '\n'+support[support.index('QUERY_LIBRARY='):support.index('def queries(')]+'\n'+(here/'class1_mask.source').read_text()


def capture_library(inner,masks):
    s=masks.cell(inner,39)
    s=masks.rewrite(s,'BASE, n_err = {}, 0','BASE, n_err = {}, 0\n_direct_leads={}')
    anchor="            lib_max = float(info.get('lib_max', 0.0))"
    s=masks.rewrite(s,anchor,anchor+"""
            if lib_max>=0.9:
                _scores=X[:, list(FEATURES).index('lib_max')]
                assert np.isclose(_scores.max(),lib_max,rtol=0.,atol=1e-6)
                _best=np.flatnonzero(_scores==_scores.max())
                _direct_leads[str(mid)]=dict(max=lib_max,leaders=[C.smiles[int(j)] for j in _best])""")
    s+="\nPath('/kaggle/working/c39_direct_library_leads.json').write_text(json.dumps(_direct_leads))\n"
    masks.set_cell(inner,39,s)
    s=masks.cell(inner,36)
    term="or reference_mask.blocked_source(r['record_id'])"
    # The spectral extension does not store a comparable experimental instrument for every entry.
    s=masks.rewrite(s,term,"or not reference_mask.class1_metadata_ok(r.get('source'),r.get('instrument_type'))\n                    "+term)
    masks.set_cell(inner,36,s)


def patch_apex(book,masks):
    s=masks.cell(book,15)
    anchor='            for idx, row in meta_df.iterrows():'
    s=masks.rewrite(s,anchor,anchor+"""
                if not _four_mask.class1_metadata_ok(row.get('source_library'),row.get('instrument_type')):
                    continue""")
    anchor="columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset']"
    s=masks.rewrite(s,anchor,anchor.replace("'is_casmi_subset']","'is_casmi_subset','source_institution','authors','instrument_type','precursor_mz']"))
    anchor='            for row in mb_df.itertuples(index=False):'
    s=masks.rewrite(s,anchor,anchor+"""
                if not _four_mask.class1_metadata_ok(str(row.source_institution)+' '+str(row.authors),row.instrument_type):
                    continue""")
    # Raw provenance first, then copy screening with the measured reference precursor when available.
    anchor='                    refs.append((mode, prec, mz_p[o], it_p[o], key, smi, nm))'
    s=masks.rewrite(s,anchor,"                    if _four_mask.copied_spectrum(prec,mz_p,it_p**2): continue\n"+anchor)
    anchor="                    refs.append((mode, prec, mz_p[o], it_p[o], '', smi, nm))"
    s=masks.rewrite(s,anchor,"                    if _four_mask.copied_spectrum(float(row.precursor_mz) if pd.notna(row.precursor_mz) else prec,mz_p,it_p): continue\n"+anchor)
    anchor="    if not refs:"
    s=masks.rewrite(s,anchor,"""    (Path(work)/'class1_apex_reference_counts.json').write_text(json.dumps(dict(retained=len(refs),
        heldout='different source and instrument; near-copies removed')))
"""+anchor)
    masks.set_cell(book,15,s)
