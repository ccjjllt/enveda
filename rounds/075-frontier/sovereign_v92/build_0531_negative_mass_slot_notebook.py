"""Add a single compact-pool mass nomination to the guarded negative-ion path."""

import argparse
import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib


SLUG = 'enveda-075-wave107-0531-negative-mass-slot'
PARENT_SHA = 'e719f8c2d0b475572d42782ac3a3864f4e07da9bfaef63634db136ca47b0ec34'


NOMINATION = r'''
def compact_mass_slot(slate, parent, compact):
    if len(slate) < 5:
        return slate
    tolerance = parent * 15e-6
    smiles, support, masses, index = compact
    low, high = np.searchsorted(masses, [parent-tolerance,parent+tolerance])
    records, keys = {}, set()
    for i in index[low:high]:
        add_candidate(records,keys,'compact',str(smiles[i]),float(support[i]),parent,tolerance)
    current = metric_slates(slate)
    eligible = records.keys() - current.keys()
    if not eligible:
        return slate
    choice = min(eligible,key=lambda key:(abs(records[key][3]-parent),-records[key][2],key))
    augmented = (slate[:4] + [records[choice][0]] + slate[4:])[:25]
    if augmented[:4] != slate[:4] or len(metric_slates(augmented)) != len(augmented):
        raise ValueError('Compact nomination changed the protected prefix or repeated an identity.')
    return augmented


'''


def replace_once(source, original, updated):
    if source.count(original) != 1:
        raise ValueError(f'Missing unique worker anchor: {original[:65]}')
    return source.replace(original,updated,1)


def patched_worker(source):
    source = replace_once(source,"context = json.loads(Path(sys.argv[1]).read_bytes())",
                          NOMINATION+"context = json.loads(Path(sys.argv[1]).read_bytes())")
    source = replace_once(source,'changes, decisions, counts = {}, [], Counter()',
                          'changes, decisions, counts = {}, [], Counter()\nmass_actions = 0')
    source = replace_once(source,'    counts[action] += 1',r'''    if reason is None and observed == {'[M-H]-'}:
        previous = changes[mid].split(';') if mid in changes else slate
        added = compact_mass_slot(previous,parent,compact)
        if added != previous:
            mass_actions += 1
            changes[mid] = ';'.join(added)
    counts[action] += 1''')
    source = replace_once(source,"              counts=dict(counts), scored=decisions,",
                          "              mass_proposed=mass_actions, mass_applied=mass_actions if context['rerun'] else 0,\n"
                          "              counts=dict(counts), scored=decisions,")
    compile(source,'negative_mass_slot_worker','exec')
    return source


def build(parent, out):
    raw = (parent/'run.ipynb').read_bytes()
    if sha256(raw).hexdigest() != PARENT_SHA:
        raise ValueError('The stitched Wave-63 v1 notebook is required.')
    notebook = json.loads(raw)
    cell = next(cell for cell in notebook['cells'] if cell.get('id') == 'polarity-combined')
    source = cell['source']
    blob = next(node.value.value for node in ast.parse(source).body if isinstance(node,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id == '_ENVEDA_NEGATIVE_WORKER' for t in node.targets))
    worker = zlib.decompress(base64.b64decode(blob)).decode()
    updated = base64.b64encode(zlib.compress(patched_worker(worker).encode(),9)).decode()
    cell['source'] = replace_once(source,blob,updated)
    compile(cell['source'],'negative_mass_slot_overlay','exec')
    payload = json.dumps(notebook,ensure_ascii=False,separators=(',',':')).encode()
    if len(payload) >= 1_000_000:
        raise ValueError(f'Notebook source is too large ({len(payload)} bytes).')
    meta = json.loads((parent/'kernel-metadata.json').read_text())
    meta.update(id=f'qingyu1232/{SLUG}',title=SLUG,code_file='run.ipynb')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.ipynb').write_bytes(payload)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(len(payload),sha256(payload).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--parent',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    args = cli.parse_args()
    build(args.parent,args.out)
