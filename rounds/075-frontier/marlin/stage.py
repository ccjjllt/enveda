"""Stage only the verified MARLIN decoder, official FRIGID MIST encoder reference, tokenizer and source on Kaggle CPU."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
from zipfile import ZipFile

import requests


COMMIT = '4ebbdb462109c6779175a07b950f75bda62f3f1c'
TOKENIZER = '3d5fa0988383e898d5ac5db7cd52bf715bc37061'
DECODER = '80aaf2856119cbb818fb5e4f367ebb0bba518a3b668b2421274247b81f461f9d'
MIST = '2ddefb5cdf05982bed94f2a449a15e82edb39caaf7c9161e7e624880dcf6c57b'
ZEN = 'https://zenodo.org/api/records/23632849/files/marlin_weights_and_data.tar.gz/content'
ARCHIVE_MD5 = '91580dd7afa32517b92cd2f3e5a61057'
ARCHIVE_SIZE = 1856304504


def digest(path, name='sha256'):
    with path.open('rb') as f:
        return file_digest(f,name).hexdigest()


def retrieve(url, dest):
    for attempt in range(4):
        try:
            with requests.get(url,stream=True,timeout=(30,150)) as r:
                r.raise_for_status()
                with dest.open('wb') as f:
                    for chunk in r.iter_content(4*1024*1024):
                        f.write(chunk)
            return
        except requests.RequestException:
            if attempt==3:
                raise
            time.sleep(5*(attempt+1))


def main():
    start=time.monotonic()
    out=Path('/kaggle/working')
    # The reference checkpoint is provided by a Kaggle mirror and must match the authors' official bytes.
    candidates=[p for p in Path('/kaggle/input').rglob('mist_canopus.pt') if 'frigidckpts-casmi26' in p.parts]
    mist,=candidates
    if digest(mist)!=MIST:
        raise ValueError('The mounted MIST checkpoint is not identical to the official FRIGID model')
    source=out/'marlin-source.zip'
    retrieve('https://codeload.github.com/du-lab-data-science/MARLIN/zip/'+COMMIT,source)
    with ZipFile(source) as book:
        if book.comment.decode()!=COMMIT:
            raise ValueError('MARLIN source revision differs')
        checks,=[n for n in book.namelist() if n.endswith('/weights/SHA256SUMS')]
        manifest={line.split()[1]:line.split()[0] for line in book.read(checks).decode().splitlines() if line.strip()}
        if manifest.get('weights/marlin_decoder.ckpt')!=DECODER or manifest.get('weights/frigid/mist_canopus.pt')!=MIST:
            raise ValueError('Release digests differ from the pinned author code')
    tokenizer=out/'tokenizer'
    tokenizer.mkdir(exist_ok=True)
    api='https://huggingface.co/api/models/datamol-io/safe-gpt/revision/'+TOKENIZER
    response=requests.get(api,timeout=45); response.raise_for_status()
    tok=response.json()
    if tok['sha']!=TOKENIZER: raise ValueError('SAFE tokenizer revision differs')
    names=[e['rfilename'] for e in tok['siblings'] if '/' not in e['rfilename'] and e['rfilename'].endswith(('.json','.txt'))]
    for name in names:
        retrieve(f'https://huggingface.co/datamol-io/safe-gpt/resolve/{TOKENIZER}/{name}',tokenizer/name)
    if not (tokenizer/'tokenizer.json').is_file():
        raise ValueError('Pinned tokenizer files missing')
    with tempfile.TemporaryDirectory(prefix='marlin-official-') as tmp:
        archive=Path(tmp)/'marlin.tar.gz'
        retrieve(ZEN,archive)
        if archive.stat().st_size!=ARCHIVE_SIZE or digest(archive,'md5')!=ARCHIVE_MD5:
            raise ValueError('Zenodo archive checksum differs')
        decoder=out/'marlin_decoder.ckpt'
        with tarfile.open(archive,'r:gz') as tar:
            match,=[m for m in tar.getmembers() if m.isfile() and m.name.lstrip('./')=='weights/marlin_decoder.ckpt']
            with tar.extractfile(match) as stream,decoder.open('wb') as writer:
                shutil.copyfileobj(stream,writer,4*1024*1024)
        if digest(decoder)!=DECODER:
            raise ValueError('MARLIN decoder checksum differs from the author release')
    report=dict(status='verified',source_commit=COMMIT,source_zip_sha256=digest(source),
                model_license='CC BY-NC 4.0',code_license='Apache-2.0',zenodo_record=23632849,
                archive_bytes=ARCHIVE_SIZE,archive_md5=ARCHIVE_MD5,decoder_sha256=DECODER,
                decoder_bytes=decoder.stat().st_size,mist_ref='kvswim/frigidckpts-casmi26/1',
                mist_sha256=MIST,tokenizer_revision=TOKENIZER,tokenizer_files={n:digest(tokenizer/n) for n in names},
                seconds=time.monotonic()-start)
    (out/'marlin_stage.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    main()
