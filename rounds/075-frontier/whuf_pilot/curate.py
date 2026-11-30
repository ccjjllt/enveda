"""Select four unique WHUF0304 positive pure-isolate structures before any formula or generation output."""
from collections import defaultdict
from hashlib import sha256
import csv,hmac,json
from io import StringIO
from pathlib import Path

from metric_keys import identity_function
from source_io import checksum,download,scans

MASSIVE='https://massiveproxy.gnps2.org/massiveproxy/MSV000096272/other/'
AUTHOR_MAP='https://raw.githubusercontent.com/WenchYu/MSanalyst/340f9623163404cc9405db7fb2eefa187e5306da/example/81_microbial_spectra/std_info.csv'
PINS={'std.mgf':'1492a12c7cd11907cd7ce6f84ea9a5dbd0b14131be48d85a60c1ff6f11625625',
      'std_quant.csv':'a68d34300d1c5732d87807ab6223a069d645b3a7419a31a3b424bc637157268a',
      'std_info.csv':'cf4e857fc37d9caa3608d6eeb989ee71cb2f36cf2d074173cc778f69f6eacf80'}
SEED='WHUF0304-20261128-positive-pilot-four-v1'
def curate(tmp,out):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    origin={}
    for name,h in PINS.items():
        urls={'std.mgf':MASSIVE+'std.mgf','std_info.csv':AUTHOR_MAP,'std_quant.csv':AUTHOR_MAP.replace('std_info.csv','std_quant.csv')}
        try:
            download(urls[name],tmp/name,h)
            origin[name]=urls[name]
        except Exception:
            cached=tmp/'verified_public_std_quant.csv'
            if name!='std_quant.csv' or checksum(cached)!=h:
                raise
            (tmp/name).write_bytes(cached.read_bytes())
            origin[name]='Original CC0 MassIVE byte copy, also identical to author Git blob 430e5456875170659c652bfa134578d10b345294'

    query=scans((tmp/'std.mgf').read_bytes())
    def table(name):
        return list(csv.DictReader(StringIO((tmp/name).read_text(encoding='utf-8-sig'))))
    mass={r['row ID']:r for r in table('std_quant.csv')}
    entries=table('std_info.csv')
    normalized=identity_function();groups=defaultdict(list)
    for row in entries:
        if row['adduct'] not in ('M+H','[M+H]+'):
            continue
        sid=row['name'].strip();hdr,peaks=query[sid];quant=mass[sid]
        inject=[k for k,v in quant.items() if k.endswith(' Peak area') and float(v)>0]
        if len(inject)!=1 or hdr['CHARGE']!='1+' or hdr['MSLEVEL']!='2' or len(peaks)<3 or abs(float(hdr['PEPMASS'])-float(quant['row m/z']))>.0001:
            raise ValueError('Pure acquisition failed published checks')
        identity=normalized(row['smiles'])
        if identity is None:raise ValueError('Clear structure required for independent evaluation')
        k,heavy=identity
        token=k+'|'+json.dumps(heavy,separators=(',',':'))
        groups[token].append((sid,hdr,peaks,row,inject[0],k,heavy))
    if sum(map(len,groups.values()))!=42:raise ValueError('Expected all 42 author pure [M+H]+ spectra before identity grouping')
    def order(token):
        return sha256((SEED+'|'+token).encode()).hexdigest()
    selected=sorted(groups,key=lambda token:(order(token),token))[:4]
    protected=(tmp/'alias_key.bin').read_bytes()
    def alias(prefix,token):
        return prefix+'_'+hmac.new(protected,(prefix+'|'+token).encode(),'sha256').hexdigest()[:24]
    blind=[];labels={};selection=[]
    for token in selected:
        sid,head,peaks,row,inject,key,heavy=min(groups[token],key=lambda a:(order('scan|'+a[0]),a[0]))
        q=alias('q',token);s=alias('s',sid)
        blind.append(dict(query_id=q,scan_id=s,peaks=peaks,precursor_mz=float(head['PEPMASS']),ion_type='[M+H]+',polarity='Positive',
                          instrument='qTof',collision_energy_raw=None,collision_energy_unit=None,collision_energy_ev=None))
        chem=Chem.MolFromSmiles(row['smiles']);formula=CalcMolFormula(chem)
        labels[q]=dict(source_scan=sid,anonymous_scan=s,author_injection=inject.removesuffix(' Peak area'),author_sample=row['compound_name'],
                       author_smiles=row['smiles'],author_formula=row['formula'],normalized_formula=formula,raw_key=Chem.MolToInchiKey(chem),key=key,heavy=heavy)
        selection.append(dict(query_id=q,selection_sha256=order(token)))
    blind.sort(key=lambda r:r['scan_id'])
    def write(filename,obj):
        path=out/filename;path.write_text(json.dumps(obj,separators=(',',':'),sort_keys=False,allow_nan=False)+'\n');return checksum(path)
    bs=write('anonymous_spectra.json',blind)
    ls=write('separate_scoring_labels.json',labels)
    report=dict(status='sealed',dataset='MSV000096272',physical_instrument_attribution='Dataset deposition: SCIEX X500R QTOF; individual collision energy unavailable in the author feature MGF.',
                eligibility='All 42 [M+H]+ spectra uniquely attributable to a single pure reference injection. Selection uses unique competition normalized identities. No simulated or historical library spectra.',
                author_map='Author GitHub CSV pinned at release SHA, byte-identical to CC BY 4.0 Folders/msdb.zip!/std/std_info.csv in Zenodo 17088906.',
                source_sha256=PINS,actual_public_origins=origin,quant_single_injections=42,normalized_identities=len(groups),selected_identities=len(selected),
                selection_seed=SEED,selection_expression='ascending SHA256(seed + | + official normalized key + | + compact JSON heavy atom tuple), one scan per identity by matching seed and scan number',
                selection=selection,blind_sha256=bs,independent_scoring_labels_sha256=ls,license={'peaks':'MSV000096272 CC0','author_structure_map':'Zenodo 17088906 CC BY 4.0'},
                authors='W. Yu et al., Cell Chemical Biology, DOI 10.1016/j.chembiol.2025.12.001')
    write('curation_seal.json',report)
