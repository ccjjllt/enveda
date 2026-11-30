"""Seal anonymous public spectra separately from structural labels and package the Kaggle CPU predictor."""
import argparse
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
import secrets
import zlib

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def digest(data):
    return sha256(data).hexdigest()

def pack(official,record,out,labels_dir,stage,owner):
    receipt=json.loads(record.read_bytes())
    assert receipt['coverage']['status']=='COMPLETE'
    for p in (out,labels_dir,stage):
        p.mkdir(exist_ok=True,parents=True)
    label_path=labels_dir/'scoring_labels.json'
    if label_path.exists():
        raise FileExistsError('Anonymous assignment already sealed; use its existing standalone runner')
    acquisition={r['spectrum_id']:r for r in receipt['frozen_acquisition_metadata']['rows']}
    blind=[]
    truth={}
    ids={}
    for source in receipt['sources']:
        sid=source['spectrum_id']
        raw=(official/(sid+'.json')).read_bytes()
        assert digest(raw)==source['source_response_sha256']
        data=json.loads(raw)
        key=source['full_structure_key']
        q=ids.setdefault(key,'q_'+secrets.token_hex(12))
        s='s_'+secrets.token_hex(12)
        acq=acquisition[sid]
        scan=dict(query_id=q,scan_id=s,peaks=json.loads(data['spectruminfo']['peaks_json']),
                  precursor_mz=acq['measured_precursor_mz'],ion_type=acq['adduct'],polarity=acq['ion_mode'],
                  instrument=acq['instrument_reported'],collision_energy_raw=acq['collision_energy_raw'],
                  collision_energy_unit=acq['collision_energy_unit'],collision_energy_ev=acq['collision_energy_ev'])
        blind.append(scan)
        label=truth.setdefault(q,dict(formula=acq['author_reported_neutral_formula'],compound=source['compound'],
                                      author_full_inchikey=key,source_spectra={}))
        label['source_spectra'][s]=sid
    blind.sort(key=lambda row:row['scan_id'])
    write_json(label_path,truth)
    payload=(json.dumps(blind,separators=(',',':'))+'\n').encode()
    compressed=gzip.compress(payload,mtime=0)
    (out/'blind_spectra.json.gz').write_bytes(compressed)
    code=Path(__file__).with_name('formula_blind.py').read_bytes()
    runner=code+b'\nimport base64,zlib\n_payload=zlib.decompress(base64.b64decode('+repr(base64.b64encode(zlib.compress(payload,9))).encode()+b'))\nrun(_payload,Path("/kaggle/working"))\n'
    banned=[x.lower() for r in receipt['sources'] for x in (r['spectrum_id'],r['compound'],r['formula'],r['full_structure_key'],r['structure_card'],r['source_injection'])]
    assert all(x.encode() not in payload.lower() and x.encode() not in runner.lower() for x in banned)
    (stage/'run.py').write_bytes(runner)
    slug='anon-ms2-formula-1128'
    write_json(stage/'kernel-metadata.json',dict(id=owner+'/'+slug,title=slug,code_file='run.py',language='python',kernel_type='script',
        is_private=True,enable_gpu=False,enable_internet=False,dataset_sources=[],kernel_sources=[],competition_sources=[]))
    write_json(out/'blind_manifest.json',dict(input_sha256=digest(payload),gzip_sha256=digest(compressed),source_algorithm_sha256=digest(code),
        standalone_predictor_sha256=digest(runner),queries=len(truth),scans=len(blind),inference_mounts=[],network_enabled=False,
        rank_definition='Predeclared local-null-corrected fragment coverage; raw fragment and mass-only controls.',stage='formula_only'))
    write_json(labels_dir/'scoring_seal.json',dict(scoring_labels_sha256=digest(label_path.read_bytes()),source_seal_sha256=receipt['source_seal_sha256'],
        acquisition_sha256=receipt['frozen_acquisition_metadata_sha256'],blind_manifest_sha256=digest((out/'blind_manifest.json').read_bytes())))

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    for k in ('official','record','out','labels_dir','stage'):
        arg.add_argument(k,type=Path)
    arg.add_argument('owner')
    args=arg.parse_args();pack(**vars(args))
