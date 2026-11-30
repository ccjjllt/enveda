"""Run the corrected native scorer on the unchanged WHUF candidate archive."""
import json
import blind
import retrieve


def run(tmp, out, original, replicate):
    whuf=retrieve.pinned('enveda-075-whuf42-dimer-supply','whuf_dimer_seal.json',original)
    prior=json.loads(whuf.read_bytes())
    assert prior['inputs_sha256']==retrieve.digest(tmp/'whuf_spectra.json')
    pair=retrieve.pinned('enveda-075-whuf42-dimer-replicate','whuf_replicate_seal.json',replicate)
    paired=json.loads(pair.read_bytes())
    assert list(paired['native']['per_query'].values())[0]['products']==0
    archive=whuf.with_name('dimer_seal.json')
    assert json.loads(archive.read_bytes())==prior['original_archive']
    actual=retrieve.digest(archive)
    def use_archive(slug,name,expected):
        assert (slug,name,expected)==('enveda-075-covalent-homodimer-supply','dimer_seal.json',actual)
        return archive
    retrieve.pinned=use_archive
    retrieve.run=lambda scratch,out:retrieve.rerank(scratch,out,actual)
    # The v1 WHUF input adapter still supplies the exact measured ions and spectra.
    blind.run(tmp,out)
    path=out/'whuf_dimer_seal.json'
    updated=json.loads(path.read_bytes())
    updated.update(original_whuf_seal=original,replicate_archive=replicate,replicate_id=paired['group_id'],
                   replicate_size=2,replicate_candidates=0)
    path.write_text(json.dumps(updated,indent=2)+'\n')
