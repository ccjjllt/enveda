"""Replay the public CONGENER cell on two frozen anonymous Koushik archives."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from real_trace_build import CFG, functions


HERE = Path(__file__).resolve().parent
REFS = HERE.parents[2] / 'data/references'
AUTHOR = 'kozykappa/casmi26-0511-congener/10'
AUTHOR_SHA = '8394047ae58dec55a59b1a4780183966d7f7d330ed6e8232fa149524a79405b9'
CELL_SHA = 'bd37866e4a7a140a5d6d9a302df90fd447912818e1f0269e02373bfc286a560d'
NNET_SHA = '85fab2dfa91a3e345b35eaecca6dc031bca3a7c17f9c4791419ea5589b72fe9e'
FRAG_SHA = 'eeacdcf0afb173a8b438054d93c30f061df7c9c69d1ae32db3530b2916f2e6a7'
SEAL = 'congener_archive_blind_seal.json'
PREDICTIONS = 'congener_archive_blind_predictions.json'
RESULT = 'congener_archive_blind_score.json'
ROWS = 'congener_archive_blind_rows.csv'
ARMS = ('stock', 'author', 'mass_checked_tail')
FILES = ('koushik_stock.csv', 'submission_pre_apex_extlib.csv', 'submission_before_vt.csv',
         'frozen_candidate_evidence.parquet', 'vt_lists.json', 'apex_extlib_audit.json')
PROTON = 1.007276466621
POLICY = (
    'Use the frozen original Koushik order, its historical source mask, and actual anonymous query spectra. '
    'The public version-10 terminal functions apply once without updates between queries. The protected '
    'diagnostic takes only official-new identities nominated by the author, requires absolute target '
    'mass within 10 ppm for a recorded H+ or H- acquisition, and inserts only after the unchanged first '
    '20. Both outputs preserve the first position and roster, and the protected diagnostic also '
    'preserves the original slate length. Separate scoring only.'
)


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Frozen bytes changed at {path.name}')
    return raw


def mounted(inputs, ref, filename):
    slug = ref.split('/')[1]
    match, = {p.resolve() for p in inputs.rglob(filename) if slug in p.parts}
    return match


def parse_stock(raw, unique=False):
    reader = csv.DictReader(StringIO(raw.decode()))
    rows = list(reader)
    order = {r['molecule_id']: r['smiles'].split(';') for r in rows}
    if (reader.fieldnames != ['molecule_id', 'smiles'] or len(order) != len(rows)
            or any(not 1 <= len(s) <= 25 or not all(s) or (unique and len(set(s)) != len(s))
                   for s in order.values())):
        raise ValueError('Unexpected original Koushik slate header, length or literal identity')
    return order


def mass_targets(path, roster, cases):
    import pyarrow.parquet as pq

    cols = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz']
    rows = pq.read_table(path, columns=cols).to_pylist()
    if ({str(r['molecule_id']) for r in rows} != set(roster) or len(roster) != cases
            or len({r['spectrum_id'] for r in rows}) != len(rows)):
        raise ValueError('Frozen measured spectra do not bind the original roster')
    targets = defaultdict(list)
    for record in rows:
        adduct, precursor = record['adduct'], record['precursor_mz']
        offsets = {'[M+H]+': PROTON, '[M-H]-': -PROTON}
        if adduct in offsets and isfinite(precursor) and precursor > 3:
            targets[str(record['molecule_id'])].append(precursor - offsets[adduct])
    return targets, len(rows)


def exact_mass(literal):
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    molecule = Chem.MolFromSmiles(literal)
    if molecule is None or Chem.GetFormalCharge(molecule) or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    value = Descriptors.ExactMolWt(molecule)
    return value if isfinite(value) and value > 0 else None


def protected_tail(stock, author, masses, identify):
    keys = set(map(identify, stock))
    added, rejected = [], Counter()
    for literal in author:
        if literal in stock:
            continue
        key = identify(literal)
        mass = exact_mass(literal)
        if key is None or key in keys:
            rejected['identity'] += 1
        elif mass is None or not any(abs(mass - center) <= center * 1e-5 for center in masses):
            rejected['mass'] += 1
        else:
            keys.add(key)
            added.append(literal)
    n = min(max(len(stock) - 20, 0), len(added))
    return stock[:20]+added[:n]+stock[20:len(stock)-n], dict(rejected)


def predict(inputs, out, scratch, cfg):
    from tempfile import TemporaryDirectory

    if any(any(inputs.rglob(n)) for n in ('score_labels.parquet', 'labels.parquet')):
        raise ValueError('Labels were mounted in blind CONGENER')
    source = mounted(inputs, cfg['archive'], cfg['cohort']+'_koushik_seal.json')
    seal = json.loads(checked(source, cfg['archive_sha']))
    if (seal['status'] != 'sealed' or seal['queries_sha256'] != cfg['query_sha']
            or seal.get('queries', seal.get('molecules')) != cfg['cases'] or seal['virtual']['failures'] != 0):
        raise ValueError('The frozen GPU archive did not complete the original slate')
    pins = cfg['files']
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='congener-author-') as folder:
        work = Path(folder)
        stock_raw = checked(source.with_name('koushik_stock.csv'), pins['koushik_stock.csv'])
        stock = parse_stock(stock_raw, unique=True)
        proof = {'koushik_stock.csv': sha256(stock_raw).hexdigest()}
        (work / 'submission.csv').write_bytes(stock_raw)
        for name in FILES[1:]:
            raw = checked(source.with_name(name), pins[name])
            proof[name] = sha256(raw).hexdigest()
            (work / name).write_bytes(raw)
            if name.endswith('.csv') and parse_stock(raw).keys() != stock.keys():
                raise ValueError('A required source snapshot uses another cohort')
        for name in ('submission_pre_uniq.csv', 'submission_pre_aprior.csv'):
            artifact = source.with_name(name)
            if artifact.is_file():
                raw = checked(artifact, pins[name]) if name in pins else artifact.read_bytes()
                if parse_stock(raw).keys() != stock.keys():
                    raise ValueError('A pre-overlay snapshot uses another cohort')
                proof[name] = sha256(raw).hexdigest()
                (work / name).write_bytes(raw)
        apex = json.loads((work/'apex_extlib_audit.json').read_bytes())
        if (apex['status']!='excluded by source' or sorted(apex['sources'])!=['gnps','massbank']
                or apex['molecules']!=cfg['cases']):
            raise ValueError('Expected the historical APEX source exclusion')
        (work/'frag_rescore.py').write_bytes((scratch/'frag_rescore.py').read_bytes())
        targets, scan_count = mass_targets(scratch/'test.parquet', stock, cfg['cases'])
        proposed, actions = cg_run(str(work), str(scratch), True, monotonic()+900)
        if (actions['molecules'] != cfg['cases'] or 'frag' in actions or not proposed.keys() <= stock.keys()
                or cg_apply(str(work), proposed, write=False) != len(proposed)):
            raise ValueError('The exact author route failed or did not bind the input slate')
        identify = identity_function()
        rows = {}
        for mid, baseline in stock.items():
            author = proposed.get(mid, baseline)
            tail, drops = protected_tail(baseline, author, targets[mid], identify)
            if (not 1 <= len(author) <= 25 or len(tail)!=len(baseline) or author[0]!=baseline[0]
                    or tail[:20]!=baseline[:20]):
                raise ValueError('Predicted overlay changed the original budget or protected ranks')
            rows[mid] = dict(stock=baseline, author=author, mass_checked_tail=tail, skipped_novel=drops)
    content = write_json(out/PREDICTIONS, rows)
    write_json(out/SEAL, dict(status='sealed', competition_submission=False, labels_mounted=False, cohort=cfg['cohort'],
              cases=len(rows), scans=scan_count, author=AUTHOR, author_notebook_sha256=AUTHOR_SHA, cell_sha256=CELL_SHA,
              source=cfg, input_sha256=proof, prediction_sha256=content, actions=actions, arms=list(ARMS), policy=POLICY))
    print(json.dumps(actions),flush=True)


def score(inputs, out, scratch, cfg, source, pin):
    import pyarrow.parquet as pq

    receipt = mounted(inputs, source, SEAL)
    seal = json.loads(checked(receipt, pin))
    if (seal['status']!='sealed' or seal['source']!=cfg or seal['labels_mounted'] is not False
            or seal['competition_submission'] is not False or seal['cases']!=cfg['cases']
            or seal['arms']!=list(ARMS) or seal['cell_sha256']!=CELL_SHA):
        raise ValueError('Prediction archive does not match the preregistered replay')
    slate = json.loads(checked(receipt.with_name(PREDICTIONS), seal['prediction_sha256']))
    label = scratch/'labels.parquet'
    checked(label, cfg['label_sha'])
    labels = pq.read_table(label, columns=['molecule_id','truth_smiles','truth_key','source','scaffold']).to_pylist()
    if len(labels)!=len(slate) or {r['molecule_id'] for r in labels}!=set(slate):
        raise ValueError('Independent labels do not match the full measured replay')
    identify = identity_function()
    rows = []
    for label in labels:
        mid = label['molecule_id']
        original = slate[mid]['stock']
        truth = identify(label['truth_smiles'])
        if truth is None or truth[0]!=label['truth_key']:
            raise ValueError('Official identity differs from the independent truth receipt')
        row = {k:label[k] for k in ('molecule_id','source','scaffold')}
        base = list(map(identify, original))
        before = {key for key in base if key}
        for arm in ARMS:
            order = slate[mid][arm]
            ids = list(map(identify, order))
            if (not 1 <= len(order) <= 25 or order[0]!=original[0]
                    or arm=='mass_checked_tail' and (len(order)!=len(original) or order[:20]!=original[:20])):
                raise ValueError('Independent scorer found an unsafe slate update')
            present = {k for k in ids if k}
            row[arm] = ids.index(truth)+1 if truth in present else 0
            row[arm+'_changed'] = order!=original
            row[arm+'_new'] = len(present-before)
            row[arm+'_dup'] = sum(k is not None for k in ids)-len(present)
        rows.append(row)
    out.mkdir(parents=True,exist_ok=True)
    path=out/ROWS
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    groups={'overall':rows, **{s:[r for r in rows if r['source']==s] for s in sorted({r['source'] for r in rows})}}
    results={name:{arm:summary(group,arm,'stock') for arm in ARMS} for name,group in groups.items()}
    write_json(out/RESULT,dict(status='scored',cases=len(rows),competition_submission=False,cohort=cfg['cohort'],
               predict_ref=source,prediction_seal_sha256=pin,rows_sha256=sha256(path.read_bytes()).hexdigest(),
               label_sha256=cfg['label_sha'],metrics=results,actions=seal['actions'],
               changes={a:sum(r[a+'_changed'] for r in rows) for a in ARMS},
               new_official_keys={a:sum(r[a+'_new'] for r in rows) for a in ARMS}))


def build(out, cohort, mode, notebook, helpers, fragments, query, predictor_pin):
    own, label_pin, label_path, _ = CFG[cohort]
    source_name = f'jiyujia/enveda-075-0511-{cohort}-native-top5/1' if cohort=='np60' else f'{own}/enveda-075-0511-{cohort}-native-top5/1'
    protocol = json.loads((REFS/f'075-{cohort}-vt-apex-route-2026-11-28.json').read_bytes())['prediction_seal']
    cfg = dict(cohort=cohort, archive=source_name, archive_sha=protocol['original_gpu_seal_sha256'],
               query_sha=protocol['queries_sha256'], files=protocol['input_sha256'], cases=protocol['query_rows'],
               label_sha=label_pin)
    common=run_path(str(HERE.parent/'virtual_np/build.py'))
    files, author_source = {}, ''
    slug=f'enveda-075-{cohort}-congener-archive'
    predictor = f'{own}/{slug}/1'
    mounts=[cfg['archive']]
    if mode=='predict':
        book=json.loads(checked(notebook,AUTHOR_SHA))
        cells=[''.join(cell['source']) for cell in book['cells']]
        raw,=[s for s in cells if sha256(s.encode()).hexdigest()==CELL_SHA]
        keep={'_cg_mass','_cg_kit','cg_run','cg_apply'}
        author_source='\n\n'.join(ast.get_source_segment(raw,node) for node in ast.parse(raw).body
                    if isinstance(node,ast.Assign) or isinstance(node,ast.FunctionDef) and node.name in keep)
        author_source+='\n\n'+checked(helpers,NNET_SHA).decode()
        if query.is_file():
            anonymous=checked(query,cfg['query_sha'])
        elif cohort=='np60':
            import base64
            import zlib

            masked=json.loads(Path('/private/tmp/enveda-075-0511-np60-native-top5/experiment.ipynb').read_bytes())
            tree=ast.parse(''.join(masked['cells'][1]['source']))
            assignment, = (node for node in tree.body if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id=='_four_blobs' for target in node.targets))
            blob,expected=ast.literal_eval(assignment.value)['test.parquet']
            anonymous=zlib.decompress(base64.b85decode(blob))
            if sha256(anonymous).hexdigest()!=expected or cfg['query_sha']!=expected:
                raise ValueError('Anonymous source archive changed')
        else:
            raise FileNotFoundError('The frozen MB110 anonymous Parquet is required')
        files={'test.parquet':anonymous,'frag_rescore.py':checked(fragments,FRAG_SHA)}
        definitions=('checked','mounted','parse_stock','mass_targets','exact_mass','protected_tail','predict')
        call=f'predict(inputs,out,scratch,{cfg!r})'
        outputs=[SEAL,PREDICTIONS]
    else:
        if not isinstance(predictor_pin,str) or len(predictor_pin)!=64 or any(c not in '0123456789abcdef' for c in predictor_pin):
            raise ValueError('Require the completed blind prediction SHA-256 before reading labels')
        if cohort=='np60' and not label_path.is_file():
            from np60_c34_reserve_transfer import LABEL_SOURCE,label_bytes
            data=label_bytes(LABEL_SOURCE)
        else:
            data=checked(label_path,label_pin)
        files={'labels.parquet':data}
        definitions=('checked','mounted','score')
        call=f'score(inputs,out,scratch,{cfg!r},{predictor!r},{predictor_pin!r})'
        mounts=[predictor]
        slug+='-score'
        outputs=[RESULT,ROWS]
    packed={name:common['pack'](value) for name,value in files.items()}
    constants=('AUTHOR','AUTHOR_SHA','CELL_SHA','SEAL','PREDICTIONS','RESULT','ROWS','ARMS','FILES','PROTON','POLICY')
    runtime='\n\n'.join((
        'import base64,csv,json,subprocess,sys,zlib\nfrom collections import Counter,defaultdict\n'
        'from functools import lru_cache\nfrom hashlib import sha256\nfrom io import StringIO\nfrom math import isfinite\n'
        'from pathlib import Path\nfrom tempfile import TemporaryDirectory\nfrom time import monotonic\n'
        'inputs=Path("/kaggle/input")\nout=Path("/kaggle/working")',
        common['METRIC_BOOTSTRAP'],
        '\n'.join(f'{name}={globals()[name]!r}' for name in constants),
        functions(HERE.parent/'virtual_np/c39_request_cache.py',('identity_function','write_json')),
        functions(HERE/'npx_head_protection.py',('summary',)) if mode=='score' else '',
        author_source,functions(Path(__file__),definitions),
        'with TemporaryDirectory(prefix="congener-archive-") as folder:\n'
        '    scratch=Path(folder)\n'
        f'    for name,(content,pin) in {packed!r}.items():\n'
        '        raw=zlib.decompress(base64.b64decode(content))\n'
        '        if sha256(raw).hexdigest()!=pin: raise ValueError(name)\n'
        '        (scratch/name).write_bytes(raw)\n'
        f'    {call}\n',
    ))
    compile(runtime,slug,'exec')
    out.mkdir(parents=True,exist_ok=False)
    (out/'run.py').write_text(runtime)
    meta=dict(id=f'{own}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,competition_sources=[],
              dataset_sources=[common['WHEEL']+'/1'],kernel_sources=mounts,model_sources=[],docker_image=common['IMAGE'])
    raw=(json.dumps(meta,indent=2)+'\n').encode()
    (out/'kernel-metadata.json').write_bytes(raw)
    return dict(ref=meta['id']+'/1',source=cfg,mounts=mounts,outputs=outputs,
                runtime_sha256=sha256(runtime.encode()).hexdigest(),metadata_sha256=sha256(raw).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cohort',choices=('mb110','np60'))
    cli.add_argument('mode',choices=('predict','score'))
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--notebook',type=Path,default=Path('/private/tmp/enveda-congener-kozykappa-v10-1129w.ipynb'))
    cli.add_argument('--helpers',type=Path,default=Path('/private/tmp/enveda-congener-nnet-helper-1129w.py'))
    cli.add_argument('--fragments',type=Path,default=Path('/private/tmp/enveda-congener-frag-rescore-1129w.py'))
    cli.add_argument('--query',type=Path)
    cli.add_argument('--predictor-pin')
    args=cli.parse_args()
    if args.query is None:
        folder='enveda-koushik-mb110-blind-staging' if args.cohort=='mb110' else 'enveda-075-retrieval-pilot-panel'
        args.query=Path('/private/tmp')/folder/'blind/test.parquet'
    print(json.dumps(build(**vars(args))))
