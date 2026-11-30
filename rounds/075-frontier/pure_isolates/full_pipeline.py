"""Freeze a two-query Koushik control and layer-specific candidate export from anonymous measured spectra."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
BASE=run_path(str(HERE.parent/'final_native_top5_production/build_koushik.py'))
MASKS=BASE['masks'];PROD=BASE['production']
QUERY_SHA='5fac50acc4a3a35ac3a6aff9fce5299bf50186f57c1131035d8c13864dc5a4f5'
SLUG='enveda-075-independent-two-stock-pipeline'


def hashed(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(blind, prior, panel):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if hashed(blind)!=QUERY_SHA:raise ValueError('Changed anonymous two-query input')
    source=json.loads(gzip.decompress(blind.read_bytes()))
    chrom=[]
    for scan in source:
        peaks=sorted((float(mz),float(intensity)) for mz,intensity in scan['peaks'] if mz>0 and intensity>0)
        if not peaks or any(not math.isfinite(x) for pair in peaks for x in pair):
            raise ValueError('Invalid measured peak list')
        base=max(p[1] for p in peaks)
        ev=scan['collision_energy_ev']
        if ev is not None:raise ValueError('This frozen panel has no reported eV')
        chrom.append(dict(molecule_id=scan['query_id'],spectrum_id=scan['scan_id'],
            ms2_mzs=[p[0] for p in peaks],ms2_normalized_intensities=[p[1]/base for p in peaks],
            base_peak_intensity=1.,adduct=scan['ion_type'],ionization_mode=scan['polarity'].lower(),
            instrument_type=scan['instrument'],precursor_mz=float(scan['precursor_mz']),
            collision_energy_orig=scan['collision_energy_raw'],collision_energy_ev=[],
            collision_energy_orig_units=scan['collision_energy_unit']))
    ids=sorted({r['molecule_id'] for r in chrom})
    if len(ids)!=2 or len(chrom)!=3:raise ValueError('Unexpected frozen query set')
    root=panel/'blind';hide=panel/'private';root.mkdir();hide.mkdir()
    num=pa.float64();st=pa.string();seq=pa.list_(num)
    schema=pa.schema([(k,t) for k,t in zip(chrom[0],(st,st,seq,seq,num,st,st,st,num,st,seq,st))])
    pq.write_table(pa.Table.from_pylist(chrom,schema=schema),root/'test.parquet')
    with (root/'sample_submission.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['molecule_id','smiles']);writer.writerows((m,'CCO') for m in ids)
    # Only a global unassigned set of blocked reference identities/scaffolds is used.
    # The standard packer hashes these privately before embedding the mask; inference has no query-to-answer map.
    archive=json.loads(prior.read_bytes())
    if archive['coverage']['status']!='COMPLETE' or len(archive['coverage']['rows'])!=3:
        raise ValueError('Expected the original official-identity group exclusion archive')
    held=archive['coverage']['rows']
    keys=sorted({r['key'] for r in held}|{r['raw_inchikey'][:14] for r in held})
    scaffold=sorted({r['scaffold'] for r in held if r['scaffold']})
    mask=dict(blocked_keys=keys,blocked_scaffolds=scaffold,block_acyclic=any(not r['scaffold'] for r in held),
              blocked_sources=['gnps','gnps2','mona','massbank'])
    (hide/'holdout.json').write_text(json.dumps(mask,sort_keys=True)+'\n')
    return {rel:hashed(panel/rel) for rel in ('blind/test.parquet','blind/sample_submission.csv','private/holdout.json')},ids


def build(original,metadata,blind,prior,out,owner):
    if hashed(original)!=BASE['ORIGINAL'] or hashed(metadata)!=BASE['META']:raise ValueError('Require released Koushik v1')
    notebook=json.loads(original.read_bytes());meta=json.loads(metadata.read_bytes())
    with TemporaryDirectory(prefix='two-queries-exclusion-') as t:
        fingerprints,ids=prepare(blind,prior,Path(t))
        BASE['mask_panel'](notebook,Path(t),fingerprints,'isolates2')
    # Capture these lists from the outer flow exactly as used before and after the native P5 merge.
    old=PROD.text(notebook,17)
    old=PROD.replace_once(old,"_p5_audit['input_sha256'] = _p5_hashlib.sha256(_p5_parent_bytes).hexdigest()",
        "_p5_audit['input_sha256'] = _p5_hashlib.sha256(_p5_parent_bytes).hexdigest()\n        (_p5_root/'isolates_pre_p5.csv').write_bytes(_p5_parent_bytes)")
    PROD.write(notebook,17,old+"\nif globals().get('IS_RERUN') and globals().get('PIPELINE_DONE'):\n    (_p5_root/'isolates_post_p5.csv').write_bytes((_p5_root/'submission.csv').read_bytes())\n")
    tail="""from pathlib import Path
_p=Path('/kaggle/working/submission.csv')
_p.with_name('koushik_stock.csv').write_bytes(_p.read_bytes())
"""+PROD.rule_source()+f'\nANONYMOUS_QUERY_SHA={QUERY_SHA!r}\nPARQUET_SHA={fingerprints["blind/test.parquet"]!r}\nISOLATE_IDS={ids!r}\n'
    tail+=(HERE/'full_pipeline_seal.source').read_text()
    notebook['cells'].append(dict(id='two-source-rosters',cell_type='code',metadata={},outputs=[],execution_count=None,source=tail.splitlines(keepends=True)))
    for c in notebook['cells']:
        if c['cell_type']=='code':
            compile(''.join(c['source']),SLUG,'exec');c.update(outputs=[],execution_count=None)
    meta.pop('id_no',None)
    meta.update(id=owner+'/'+SLUG,title=SLUG,is_private=True,code_file='experiment.ipynb')
    if not meta['enable_gpu'] or meta['enable_internet'] or meta['machine_shape']!='NvidiaTeslaT4':raise ValueError('Expected offline T4')
    out.mkdir(parents=True,exist_ok=True)
    b=out/'experiment.ipynb';b.write_text(json.dumps(notebook,ensure_ascii=False,separators=(',',':'))+'\n')
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    return dict(code_sha256=hashed(b),metadata_sha256=hashed(out/'kernel-metadata.json'),query_sha256=QUERY_SHA,
                public_source_sha256=BASE['ORIGINAL'],panel_sha256=fingerprints['blind/test.parquet'],ids=ids,
                blind_input_fields='random molecule/scan IDs, measured peaks and precursors, polarity/adduct, reported instrument; unknown CE has an empty eV list',
                mask='GNPS / MoNA / MassBank and derivative names, official and raw identity, generic scaffold, near-copy >=0.98. Only global hashes embedded; query-to-structure map is held by independent scoring.',
                read_only_public_requirements=dict(datasets=meta['dataset_sources'],notebooks=meta['kernel_sources'],competition=meta['competition_sources']))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('original','metadata','blind','prior','out','receipt'):ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--owner',required=True)
    args=vars(ap.parse_args());receipt=args.pop('receipt');report=build(**args)
    receipt.write_text(json.dumps(report,indent=2)+'\n')
