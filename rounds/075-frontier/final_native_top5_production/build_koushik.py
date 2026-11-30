"""Package Koushik v1 and freeze a within-run stock control after the virtual-product layer."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
META = '0d33c0ed54645788e26b8b2a939a8631b29737151220b68791966f3a89894c6d'
PANEL_HASHES = {
    'blind/test.parquet':'2a8bf747f50e6920fcd4f24e04302b721281f8794c947cc58fe545264b12d0d4',
    'blind/sample_submission.csv':'dd4d2face217a41a9237c4357940098c23973e7b7ad4458c119cfa7698edcbd1',
    'private/holdout.json':'438ef222c28e8a3ec36cffca2ab4f5db1930666b2a2dadb40c2547d1710ac8f5',
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


production = load('production_top5', HERE/'build.py')
masks = load('panel_masks', HERE.parent/'four_arm/baseline/build.py')
class1 = load('class1_native', HERE.parent/'vt_leader_guard/class1.py')


def mask_panel(book, panel, fingerprints, cohort):
    for filename, expected in fingerprints.items():
        if sha256((panel/filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Expected the sealed input {filename}')

    def capture(inner):
        masks.set_cell(inner, 41, masks.cell(inner, 41) + production.CAPTURE)
        if cohort=='class1':class1.capture_library(inner,masks)

    bootstrap = masks.route_engine(book, bundle_index=4, driver_index=5,
                                   patch_inner=capture, allow_empty_extension=True)
    def edit(i, old, new):
        masks.set_cell(book, i, masks.rewrite(masks.cell(book,i), old,new))

    setup = masks.cell(book, 1)
    begin, end = setup.index('COMP = next('), setup.index('_ids = pd.read_parquet(COMP')
    extra=class1.reference_specialization(HERE.parent/'vt_leader_guard') if cohort=='class1' else ''
    edit(1, setup[begin:end], masks.prepare_source(panel/'blind', panel/'private/holdout.json', bootstrap,extra))
    edit(1, "RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'", "assert IS_RERUN\nRUN_PIPELINE = True")
    for filename in ('train.parquet','test.parquet'):
        edit(14, f'Path(inp).rglob("{filename}")', f'[COMP/"{filename}"]')
    edit(15, "glob.glob(inp + '/**/test.parquet', recursive=True)", "[str(COMP/'test.parquet')]")
    # Both mounted APEX libraries are from the frozen panel's excluded source families.
    # Check them before skipping this overlay; keep its pre-APEX snapshot for the VT stratum.
    anchor = '    # Locate test.parquet'
    if cohort=='class1':
        class1.patch_apex(book,masks)
    else:
        edit(15,anchor,"""    assert _four_mask.blocked_source('gnps') and _four_mask.blocked_source('massbank')
    assert {p for p in Path(inp).rglob('ext_meta.parquet') if 'casmi26-extlib-gnps-full' in p.parts}
    assert {p for p in Path(inp).rglob('spectra.parquet') if 'casmi-2026-spectral-library-massbankharmonized' in p.parts}
    (Path(work)/'apex_extlib_audit.json').write_text(json.dumps(dict(
        status='excluded by source', sources=['gnps','massbank'], molecules=len(sub))))
    return
""" + anchor)
    for i in (19,20):
        edit(i, 'Path(inp).rglob(name)', '[COMP/name]')
        edit(i, 'INPUT.rglob("train.parquet")', '[COMP/"train.parquet"]')
    for i in (21,22):
        edit(i,'Path(inp).rglob("train.parquet")','[COMP/"train.parquet"]')
        edit(i,'INPUT.rglob("train.parquet")','[COMP/"train.parquet"]')
    edit(21,'_NPX_CAP_S = 1200.0','_NPX_CAP_S = 4200.0')
    edit(21,'        for s in group:\n            f = feats(s)',"""        for s in group:
            if lab == 1:
                try:
                    if _four_mask.excluded_smiles(s):
                        continue
                except (ValueError, RuntimeError):
                    continue
            f = feats(s)""")
    edit(22, 'tier_a, tier_b, info = ex_sets(train, inp, deadline)',
         "tier_a, tier_b, info = ex_sets(os.environ['PANEL_ORIGINAL_TRAIN'], inp, deadline)")
    # Preserve the original VT rule and verify each query was passed to its candidate scanner.
    edit(23,"    print(f'VT OVERLAY {VT_RULE}", """    assert not bad and set(R) == set(sub.molecule_id)
    _vt_checked = dict(queries=len(R), changes=int(changed), failures=int(bad), kmax=VT_RULE['kmax'],
                       neural_weights=[float(t[1]) for t in cfg['NEURAL']], prior=cfg['W_LP'])
    Path(work,'_COHORT_vt_receipt.json').write_text(json.dumps(_vt_checked))
    print(f'VT OVERLAY {VT_RULE}""".replace("_COHORT",cohort))
    edit(23,"if not _vt_rerun or VT_CFG.get('LOUD'):","if True:")


def build(source, metadata, output, panel=None, owner='jiyujia', cohort='np60'):
    raw, meta = source.read_bytes(), metadata.read_bytes()
    if sha256(raw).hexdigest()!=ORIGINAL or sha256(meta).hexdigest()!=META:
        raise ValueError('Expected Koushik v1 and its original CLI metadata')
    book, options = json.loads(raw), json.loads(meta)
    if panel is None:
        slug='enveda-075-0511-native-top5'
        production.patch_inner(book,4,5)
        production.write(book,0,production.replace_once(production.text(book,0),"COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'"))
    else:
        slug=f'enveda-075-0511-{cohort}-native-top5'
        name_map={'blind/test.parquet':'test.parquet','blind/sample_submission.csv':'sample_submission.csv',
                  'private/holdout.json':'holdout.json'}
        if cohort=='np60':
            hashes=PANEL_HASHES
            size=60
            sources={'MycoMSBase':43,'MassBank_Eawag':13,'GNPS_TUEBINGEN':4}
        elif cohort=='class1':
            manifest=json.loads((panel/'class1_freeze.json').read_text())
            if manifest['original_identities']!=234 or manifest['molecule_count']!=48 or manifest['salt']!='enveda-075-class1-vt-guard-20261128':
                raise ValueError('Class1 uniform sample changed')
            hashes={target:manifest['output_sha256'][raw_name] for target,raw_name in name_map.items()}
            size=48; sources=manifest['molecule_sources']
        else:
            manifest=json.loads((panel/'mb110_freeze.json').read_text())
            if manifest['source']!='jiyujia/enveda-075b-external-massbank-202611/1' or manifest['molecule_count']!=110 or manifest['spectrum_count']!=170:
                raise ValueError('MB110 reference panel changed')
            hashes={target:manifest['output_sha256'][raw_name] for target,raw_name in name_map.items()}
            size=110
            sources=manifest['molecule_sources']
        mask_panel(book,panel,hashes,cohort)
    if book['cells'][-1]['cell_type']!='code' or '_vt_overlay(_vt_rerun)' not in production.text(book,23):
        raise ValueError('Expected the VT overlay to be the final public stage')
    tail = """from pathlib import Path
_final_path = Path('/kaggle/working/submission.csv')
_final_path.with_name('koushik_stock.csv').write_bytes(_final_path.read_bytes())
""" + production.rule_source()
    audit = 'audit_koushik_smoke.source' if panel is None else 'seal_koushik_np60.source'
    if panel is not None:
        tail+=f'\nPANEL_NAME={cohort!r}\nPANEL_SIZE={size}\nQUERY_SHA={hashes["blind/test.parquet"]!r}\nPANEL_SOURCES={sources!r}\n'
    tail += '\n' + (HERE/audit).read_text()
    book['cells'].append(dict(id='koushik-final-top5',cell_type='code',metadata={},outputs=[],execution_count=None,
                              source=tail.splitlines(keepends=True)))
    for cell in book['cells']:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),slug,'exec')
            cell.update(outputs=[],execution_count=None)
    options.pop('id_no')
    options.update(id=owner+'/'+slug,title=slug,is_private=True,code_file='experiment.ipynb')
    output.mkdir(exist_ok=True,parents=True)
    (output/'kernel-metadata.json').write_text(json.dumps(options,indent=2)+'\n')
    dest=output/options['code_file']
    dest.write_text(json.dumps(book,ensure_ascii=False,separators=(',',':'))+'\n')
    print(options['id'],sha256(dest.read_bytes()).hexdigest(),dest.stat().st_size)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','metadata','output','panel'):
        parser.add_argument('--'+name,type=Path,required=name!='panel')
    parser.add_argument('--owner', default='jiyujia')
    parser.add_argument('--cohort',choices=('np60','mb110','class1'),default='np60')
    build(**vars(parser.parse_args()))
