"""Add the verified native-adduct fingerprint worker to Wave-107."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib


SLUG = 'enveda-075-wave134-0531-native-fingerprint'
PARENT_SHA = 'ecdcfd58fb167aa182259ac44b3debaa1b2a0542dc9fc918d4594e34a5034967'
RECEIPT_SHA = 'd684e04b94418b9cf0b18b7cab77338beb15eb4fbd47907d732145a856ad9294'
WORKER_REF = 'qingyu1232/enveda-075-wave132-native-worker-replay/1'
PUBLIC_SHA = '69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239'
PUBLIC_REF = 'sanpier/casmi26-lb-0-531-neural-rank-1-swap'
PUBLIC_SLUG = 'enveda-075-wave136-public0531-native-fingerprint'
REBUILT_WORKER_REF = 'zhuating/enveda-075-wave135-native-worker-rebuild/1'
WORKER_SHA = '825140dd89c0b98d26f6cdac0154817c4228cba7ca888673e85f32a9f7c43a94'
REFERENCE_SHA = '8985dd2d9d71b1d7cbb40638d75184711505b52c684d6d3220dd1989b322a572'

OVERLAY = r'''
def _enveda_native_fingerprint_writeback():
    import csv, hashlib, io, json, math, subprocess, sys, tempfile, time
    from pathlib import Path

    root=Path(ROOT)
    target=root/'submission.csv'
    raw=target.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    audit=dict(status='fallback',applied=0,before_sha256=digest)
    try:
        receipt,=Path('/kaggle/input').rglob('native_fingerprint_worker_receipt.json')
        seal=receipt.read_bytes()
        if hashlib.sha256(seal).hexdigest()!='__WORKER_RECEIPT_SHA256__':
            raise ValueError('Native reference receipt changed')
        asset=json.loads(seal)['artifact']
        script=receipt.with_name(asset['worker_file'])
        if hashlib.sha256(script.read_bytes()).hexdigest()!=asset['worker_sha256']:
            raise ValueError('Native worker source changed')
        apex=json.loads((root/'apex_extlib_audit.json').read_bytes())
        c2=json.loads((root/'c2a_real_audit.json').read_bytes())
        fwd=json.loads((root/'forward_utility_submission_audit.json').read_bytes())
        shield=set(map(str,apex['rrf_protected_mids']))
        if c2['written']:
            shield.update(str(x['mid']) for x in c2['fired'])
        if fwd['applied']:
            shield.update(str(x[0]) for x in fwd['changes'])
        state=_C2_E160_STATE
        if state['_audit']['status']!='applied':
            raise ValueError('Missing inherited scorer state')
        covered={str(mid) for k in ('_ice_out','_gl_out')
                 for mid,values in (state.get(k) or {}).items() if any(v is not None for v in values.values())}
        lib={str(mid):float(v) for mid,v in _c2_libmax(str(root),globals()).items() if math.isfinite(float(v))}
        context=dict(root=str(root),base_sha256=digest,reference=str(receipt.with_name(asset['reference_file'])),
                     reference_sha256=asset['reference_sha256'],library=lib,shielded=sorted(shield),covered=sorted(covered))
        remaining=min(90, NB_T0+9*3600-180-time.time())
        if remaining<=0:
            raise TimeoutError('No time remains for native reranking')
        with tempfile.TemporaryDirectory(prefix='enveda_native_') as temp:
            config=Path(temp)/'config.json'
            config.write_text(json.dumps(context,allow_nan=False))
            subprocess.run([sys.executable,str(script),str(config)],timeout=remaining,check=True)
            result=json.loads(config.with_name('native_fingerprint_result.json').read_bytes())
        rows=list(csv.DictReader(io.StringIO(raw.decode())))
        by_id={r['molecule_id']:r for r in rows}
        edits=result['edits']
        if result['status']!='SCORED' or result['base_sha256']!=digest or target.read_bytes()!=raw:
            raise ValueError('Native proposals do not match the input')
        if len(by_id)!=len(rows) or not set(edits)<=by_id.keys() or set(edits)&shield:
            raise ValueError('Native proposals violate roster protections')
        for mid,new in edits.items():
            old=by_id[mid]['smiles'].split(';')
            if lib.get(mid,.80)>=.80 or sorted(new)!=sorted(old) or (mid in covered and new[0]!=old[0]):
                raise ValueError('Native proposal changes protected information')
            by_id[mid]['smiles']=';'.join(new)
        audit.update(status='verified',counts=result['counts'],proposed=len(edits))
        if edits and IS_RERUN:
            staged=target.with_suffix('.native.tmp')
            with staged.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['molecule_id','smiles'])
                writer.writeheader()
                writer.writerows(rows)
            staged.replace(target)
            audit['applied']=len(edits)
    except (OSError,ValueError,KeyError,TypeError,AttributeError,RuntimeError,NameError,subprocess.SubprocessError) as exc:
        if target.read_bytes()!=raw:
            raise
        audit.update(status='fallback',reason=type(exc).__name__,detail=str(exc)[:240])
    audit['after_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
    (root/'native_fingerprint_submission_audit.json').write_text(json.dumps(audit,indent=2))
    print('[native-fingerprint-submit]',json.dumps(audit),flush=True)


_enveda_native_fingerprint_writeback()
'''


def build(parent, receipt, output, public_base=False):
    meta = json.loads((parent / 'kernel-metadata.json').read_text())
    original = (parent / meta['code_file']).read_bytes()
    verified = receipt.read_bytes()
    notebook = json.loads(original)
    receipt_data = json.loads(verified)
    receipt_pin = sha256(verified).hexdigest()
    if public_base:
        from build_0531_negative_rrf_notebook import apex_capture

        if meta['id'] != PUBLIC_REF or sha256(original).hexdigest() != PUBLIC_SHA:
            raise ValueError('The public base must be the exact scored Sanpier v1 source')
        if (receipt_data['status'], receipt_data['previous_replay_sha256']) != ('VERIFIED_REBUILD', RECEIPT_SHA):
            raise ValueError('The rebuilt reference must match the verified Wave-132 worker')
        artifacts = receipt_data['artifact']
        if (artifacts['worker_sha256'], artifacts['reference_sha256']) != (WORKER_SHA, REFERENCE_SHA):
            raise ValueError('The rebuilt assets differ from the replayed assets')
        apex_cell, = (cell for cell in notebook['cells']
                       if ''.join(cell['source']).startswith('# Upstream V66AG code cell 16,'))
        apex_cell['source'] = apex_capture(''.join(apex_cell['source']))
        worker_ref = REBUILT_WORKER_REF
        identity = f'zhuating/{PUBLIC_SLUG}'
        overlay = OVERLAY.replace("fwd=json.loads((root/'forward_utility_submission_audit.json').read_bytes())",
                                  "fwd={'applied': 0}")
    else:
        if sha256(original).hexdigest() != PARENT_SHA or receipt_pin != RECEIPT_SHA:
            raise ValueError('The builder requires the exact Wave-107 source and Wave-132 replay receipt')
        if receipt_data['status'] != 'VERIFIED_REPLAY' or receipt_data['held_parity']['n'] != 331:
            raise ValueError('The native worker did not complete the full historical replay')
        worker_ref = WORKER_REF
        identity = f'qingyu1232/{SLUG}'
        overlay = OVERLAY

    overlay = overlay.replace('__WORKER_RECEIPT_SHA256__', receipt_pin)
    compile(overlay, 'native_fingerprint_overlay', 'exec')
    encoded = base64.b64encode(zlib.compress(overlay.encode(), 9)).decode()
    entry = f'import base64, zlib\nexec(zlib.decompress(base64.b64decode({encoded!r})).decode())\n'
    proof = notebook['cells'][-1]
    if proof['cell_type'] != 'code' or '000-v66ag-proof.json' not in ''.join(proof['source']):
        raise ValueError('The final notebook proof cell is missing')
    notebook['cells'].insert(-1, dict(cell_type='code', execution_count=None, id='native-fingerprint',
                                       metadata={}, outputs=[], source=entry))
    payload = json.dumps(notebook, ensure_ascii=False, separators=(',', ':')).encode()
    if len(payload) >= 1_000_000:
        raise ValueError(f'Kaggle source limit exceeded: {len(payload)} bytes')

    meta.pop('id_no', None)
    meta.update(id=identity, title=identity.split('/')[-1], code_file='run.ipynb', is_private=True,
                enable_internet=False)
    meta['kernel_sources'].append(worker_ref)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'run.ipynb').write_bytes(payload)
    (output / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(len(payload), sha256(payload).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, type=Path)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--public-base', action='store_true')
    args = parser.parse_args()
    build(args.parent, args.receipt, args.out, args.public_base)
