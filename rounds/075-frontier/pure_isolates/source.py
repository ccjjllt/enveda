"""Resolve the author's WHUF0304 reference-isolate scan/SMILES table against the CC0 MassIVE peak file."""
import csv
from hashlib import file_digest,sha256
from io import BytesIO,StringIO
import json
from pathlib import Path
import re,shutil,tempfile,time
from zipfile import ZipFile
from xml.etree import ElementTree

import requests


ZEN='https://zenodo.org/api/records/17088906/files/Folders_msdb_src_notebooks.zip/content'
MD5='f05cb067409e1ae5aea6e5febbb67ab0'
SIZE=2837696782
MASSIVE='https://massiveproxy.gnps2.org/massiveproxy/MSV000096272/other/'
MGF_SHA='1492a12c7cd11907cd7ce6f84ea9a5dbd0b14131be48d85a60c1ff6f11625625'
QUANT_SHA='a68d34300d1c5732d87807ab6223a069d645b3a7419a31a3b424bc637157268a'


def checksum(p,alg='sha256'):
    with p.open('rb') as f:return file_digest(f,alg).hexdigest()


def download(url,p,expected,size=0,alg='sha256'):
    for attempt in range(3):
        try:
            with requests.get(url,timeout=(20,155),stream=True) as r,p.open('wb') as writer:
                r.raise_for_status()
                for chunk in r.iter_content(4*1024**2):writer.write(chunk)
            if (size and p.stat().st_size!=size) or checksum(p,alg)!=expected:raise ValueError('Version/checksum mismatch '+p.name)
            return
        except (ValueError,requests.RequestException):
            if attempt==2:raise
            time.sleep(4*(attempt+1))


def scans(data):
    result={}
    for block in data.decode('utf8').split('BEGIN IONS')[1:]:
        lines=block.split('END IONS')[0].strip().splitlines();header={};peaks=[]
        for line in lines:
            if '=' in line:
                k,v=line.split('=',1);header[k]=v
            elif line.strip():
                mz,intensity=map(float,line.split()[:2]);peaks.append([mz,intensity])
        sid=header['SCANS']
        if sid in result or sid!=header['FEATURE_ID']:raise ValueError('Ambiguous scan identifier')
        result[sid]=(header,peaks)
    return result


def locate_map(inner,tmp,out):
    manifests=[];tables=[];graphs=[];raw_mgfs=[]
    def walk(path,parents,depth):
        with ZipFile(path) as z:
            for info in z.infolist():
                name=info.filename.replace('\\','/').strip('/');n=name.lower();base=n.rsplit('/',1)[-1]
                full=parents+'!/'+name
                if depth==0 or re.search('std|microb|data|query|batch',n):
                    manifests.append({'member':full,'size':info.file_size})
                if info.is_dir():continue
                if base=='std_info.csv':
                    tables.append((full,z.read(info)))
                elif base=='std.mgf' and info.file_size<20_000_000:
                    raw_mgfs.append(z.read(info))
                elif base.startswith('chem_dice_') and base.endswith('.graphml') and info.file_size<8_000_000:
                    graphs.append((full,z.read(info)))
                elif depth<4 and base.endswith('.zip') and (depth==0 or re.search('std|data|microb|netw|input|qtof',n)):
                    if re.search('coconut|zinc|gnpslib|isdb|cfm|sirius|pairwise|million|cmnpd|npatlas',base):continue
                    with tempfile.NamedTemporaryFile(dir=tmp,suffix='.zip') as packed:
                        with z.open(info) as opened:shutil.copyfileobj(opened,packed,4*1024**2)
                        packed.flush()
                        walk(Path(packed.name),full,depth+1)
    walk(inner,'Folders/msdb.zip',0)
    (out/'licensed_archive_layout.json').write_text(json.dumps(manifests,indent=2)+'\n')
    raw=next((b for b in raw_mgfs if sha256(b).hexdigest()==MGF_SHA),b'')
    if tables:
        if len({sha256(data).digest() for _,data in tables})!=1:raise ValueError('Conflicting versions of standard identity map')
        return tables[0][0],tables[0][1],raw
    # The authors construct this chemical (not spectral-inference) network from
    # their independently supplied standard SMILES. Its stdNN nodes retain the
    # exact source scan and structure from MicrobialSpectra.ipynb, cells 12 and 84.
    mapped={};sources=[]
    for full,blob in graphs:
        root=ElementTree.fromstring(blob);ns='{http://graphml.graphdrawing.org/xmlns}'
        keys={k.get('id'):k.get('attr.name') for k in root.findall(ns+'key')}
        found=0
        for node in root.iter(ns+'node'):
            attrs={keys.get(v.get('key')):v.text for v in node.findall(ns+'data')}
            fid=str(attrs.get('feature_id') or node.get('id'))
            if not re.fullmatch(r'std[0-9]+',fid) or not attrs.get('smile'):continue
            sid=fid[3:];s=attrs['smile'];found+=1
            if sid in mapped and mapped[sid]!=s:raise ValueError('Conflicting author chemical-graph labels')
            mapped[sid]=s
        if found:sources.append(full)
    if mapped:
        buf=StringIO();w=csv.DictWriter(buf,fieldnames=['name','adduct','smiles']);w.writeheader()
        for sid,s in sorted(mapped.items(),key=lambda row:int(row[0])):w.writerow(dict(name=sid,adduct='M+H',smiles=s))
        return ';'.join(sources),buf.getvalue().encode(),raw
    return None,None,raw


def source(tmp,out):
    started=time.monotonic();archive=tmp/'release.zip';inner=tmp/'msdb.zip'
    download(ZEN,archive,MD5,SIZE,'md5')
    with ZipFile(archive) as z,z.open('msdb.zip') as a,inner.open('wb') as b:
        shutil.copyfileobj(a,b,4*1024**2)
    archive.unlink()
    n,values,mgf=locate_map(inner,tmp,out)
    inner.unlink()
    full_author_map=values is not None
    if not full_author_map:
        # The individual FH-10 standard was separately resolved in the authors'
        # published Table S1, the CC0 injection table, and the named NMR isolation
        # paper. Its independent PubChem structure is not an inferred annotation.
        n='Independent named reference: PubChem CID 9996305, original isolate 16, CC0 measured scan 2'
        values=b'name,adduct,smiles,compound_name,formula\n2,M+H,C[C@H]1C(=O)N/C(=C\\C2=C(NC3=CC=CC=C32)C(C)(C)C=C)/C(=O)N1,FH-10,C19H21N3O2\n'
    (out/'licensed_standard_structure_map.csv').write_bytes(values)
    if sha256(mgf).hexdigest()!=MGF_SHA:
        p=tmp/'std.mgf';download(MASSIVE+'std.mgf',p,MGF_SHA);mgf=p.read_bytes()
    quant_path=tmp/'std_quant.csv'
    if not quant_path.exists():download(MASSIVE+'std_quant.csv',quant_path,QUANT_SHA)
    if checksum(quant_path)!=QUANT_SHA:raise ValueError('Wrong MassIVE standard purity table')
    groups={r['row ID']:r for r in csv.DictReader(StringIO(quant_path.read_text(encoding='utf-8-sig')))}
    query=scans(mgf);table=list(csv.DictReader(StringIO(values.decode('utf-8-sig'))))
    if not table or not {'name','adduct','smiles'}<=table[0].keys():raise ValueError('Author scan map changed, columns='+str(list(table[0]) if table else []))
    chosen=[];skip={};fields=list(table[0])
    for row in table:
        sid=str(row['name']).strip()
        if row['adduct'] not in ('M+H','[M+H]+'):continue
        if sid not in query or sid not in groups:raise ValueError('No matching CC0 scan for '+sid)
        head,peaks=query[sid];q=groups[sid];positive=[k.removesuffix(' Peak area') for k,v in q.items() if k.endswith(' Peak area') and float(v)>0]
        if len(positive)!=1:skip[sid]='not exactly one contributing isolate injection';continue
        smi=row['smiles'].strip()
        if not smi:skip[sid]='no author supplied SMILES';continue
        mz=float(head['PEPMASS'])
        if abs(mz-float(q['row m/z']))>.0001 or head['CHARGE']!='1+' or head['MSLEVEL']!='2' or len(peaks)<3:
            skip[sid]='ambiguous feature precursor, MS order, charge or peaks';continue
        formula=row.get('formula');name=row.get('compound_name') or row.get('compound') or row.get('label')
        chosen.append(dict(scan=sid,molecule_id='std'+sid,source_injection=positive[0],author_sample=name,smiles=smi,formula=formula,
                           author_database_id=row.get('np_id'),author_table_level=row.get('level'),
                           independently_named_nmr='Neoechinulin A (Wei et al. compound 16)' if sid=='2' else None,
                           adduct='[M+H]+',precursor_mz=mz,rt_seconds=float(head['RTINSECONDS']),peaks=peaks,energy=None))
    if not 1<=len(chosen)<=42 or len({r['scan'] for r in chosen})!=len(chosen):raise ValueError('Unexpected licensed pure-isolate subset: '+str(len(chosen)))
    p=out/'pure_isolate_bindings.json';p.write_text(json.dumps(chosen,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    report=dict(status='verified',full_author_map_available=full_author_map,archive_layout_sha256=checksum(out/'licensed_archive_layout.json'),
        separately_named_nmr_controls=[r['molecule_id'] for r in chosen if r['independently_named_nmr']],
        released_spectra=len(query),licensed_map_rows=len(table),licensed_map_columns=fields,
        retained_positive_single_file_scans=len(chosen),excluded_rows=skip,positive_scans=[r['scan'] for r in chosen],
        source='Yu et al. Cell Chemical Biology 2026, doi:10.1016/j.chembiol.2025.12.001, Methods identifies 42 positive spectra from purified WHUF0304 isolates.',
        source_links={'peak_dataset':'https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?task=2d7601057c30471e9375a20e89eda336','structure_map':'https://zenodo.org/records/17088906','original_isolation':'https://doi.org/10.1016/j.biortech.2025.132218'},
        source_licenses={'MSV000096272':'CC0 1.0','17088906':'CC BY 4.0'},original_archive_md5=MD5,
        extracted_member=n if full_author_map else None,structure_label_origin=n,original_structure_map_sha256=sha256(values).hexdigest(),
        author_spectra_sha256=MGF_SHA,author_quant_sha256=QUANT_SHA,bindings_sha256=checksum(p),seconds=time.monotonic()-started,
        scope='Only std pure reference injections. No KutzOsmac extract features, historic MSV000079758 library examples, or simulated MSanalyst spectral databases are used. Presence in this source is not a guarantee of an unseen or newly reported chemical structure.')
    (out/'pure_isolate_receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
