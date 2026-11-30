"""Adapt the pinned MB110 FR planner and dual-physical runner for the actual Koushik post-VT list."""
import argparse,ast,base64
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import zlib
HERE=Path(__file__).resolve().parent
HELP=run_path(str(HERE.parent/'virtual_np/build.py'))
PLANNER_SHA='b97d409b1a30532b455e997b78e256ef00b6ec78e0d9ce033ef82c52bf705cd5'
RUNNER_SHA='273bf298cb61c27ee2c35e064b9a3998e9344fbab2444de7a26eac7cb3283cfa'
NP_LABEL='ab7a98f7f5e35fd9029ebc905de279d25adde894f2ea49949066a72a1b2cb1fa'
MB_LABEL='dd3d755feb675e485acd8c61cf56e0683c65a50b696a9d891a0438ff6903472a'


def build(cohort,stage,version,out,plan_template,runner_template,cache=None,cache_sha=None,labels=None,plan_name=None):
    owner={'np60':'jiyujia','mb110':'ccjjllt'}[cohort]
    base=f'enveda-075-0511-{cohort}-native-top5'
    plan=plan_name or f'enveda-075-0511-{cohort}-fr-plan'
    forward=f'enveda-075-0511-{cohort}-fr-physical'
    name={'plan':plan,'forward':forward,'score':f'enveda-075-0511-{cohort}-fr-score'}[stage]
    common=dict(id=f'{owner}/{name}',title=name,language='python',code_file='run.py',kernel_type='script',
                is_private=True,enable_internet=False,enable_gpu=False,enable_tpu=False,competition_sources=[])
    if stage=='plan':
        original=plan_template.read_bytes()
        if sha256(original).hexdigest()!=PLANNER_SHA:raise ValueError('Expected exact public-project Kaggle planner v1 source')
        text=original.decode()
        key='    from mb110_fr_rank5_plan import run\n'
        assert text.count(key)==1
        if cache is not None:
            raw=cache.read_bytes()
            if sha256(raw).hexdigest()!=cache_sha:raise ValueError('Historical cache differs from the blind two-two seal')
            source=f"prior=json.loads(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(raw,9)).decode()!r})))"
        else:source='prior={}'
        program=text[:text.index(key)]
        # Historical MB110's launcher eagerly locates a panel that its own coarse_pool
        # never reads. The new planner takes effective_query_spectra from the T4 seal.
        legacy_query = "TEST = find('pipeline_queries.parquet')\n"
        assert program.count(legacy_query)==1
        program=program.replace(legacy_query,'')
        # Keep generated modules inside their original temporary scope while the new planner imports them.
        program+='    '+source+'\n'
        choice_source=(HERE.parent/'virtual_np/rank5_agreement.py').read_text()
        choose=next(x for x in ast.parse(choice_source).body if isinstance(x,ast.FunctionDef) and x.name=='choose')
        new='from math import isfinite\n'+ast.get_source_segment(choice_source,choose)+'\n'+(HERE/'transfer.py').read_text()
        program+="    from types import ModuleType\n    mod=ModuleType('new_fr_plan')\n"
        program+=f"    exec(compile({new!r},'new_fr_plan','exec'),mod.__dict__)\n    mod.run(globals(),{cohort!r},{base!r},prior)\n"
        prior_meta=json.loads((plan_template.parent/'kernel-metadata.json').read_text())
        options=dict(**common,dataset_sources=prior_meta['dataset_sources'],docker_image=prior_meta['docker_image'],kernel_sources=[f'{owner}/{base}/{version}'])
    elif stage=='forward':
        original=runner_template.read_bytes()
        if sha256(original).hexdigest()!=RUNNER_SHA:raise ValueError('Expected exact Kaggle fresh physical CPU v1 source')
        text=original.decode()
        key='    from native_run import run\n';assert text.count(key)==1
        helper=(HERE/'forward.source').read_text()
        program=text[:text.index(key)]+f"    from native_run import predict\n    import json\n    exec(compile({helper!r},'fresh_forward','exec'))\n"
        program+=f"    plan,=[p for p in inputs.rglob('fresh_fr_plan.json') if {plan!r} in p.parts]\n    fresh_forward(plan,_claw_preseed_site,predict,replace_at_rank,formula)\n"
        prior_meta=json.loads((runner_template.parent/'kernel-metadata.json').read_text())
        options=dict(**common,dataset_sources=prior_meta['dataset_sources'],docker_image=prior_meta['docker_image'],kernel_sources=[f'{owner}/{plan}/{version}'])
    else:
        raw=labels.read_bytes();assert sha256(raw).hexdigest()=={'np60':NP_LABEL,'mb110':MB_LABEL}[cohort]
        program="import base64,sys,subprocess,zlib\nfrom pathlib import Path\ninputs=Path('/kaggle/input')\n"+HELP['METRIC_BOOTSTRAP']
        program+=f'\nCOHORT={cohort!r}\nRUNNER={forward!r}\nPLANNER={plan!r}\nLABELS=zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(raw,9)).decode()!r}))\n'
        program+=(HERE/'score_transfer.source').read_text()
        options=dict(**common,dataset_sources=[HELP['WHEEL']],docker_image=HELP['IMAGE'],
                     kernel_sources=[f'{owner}/{plan}/1',f'{owner}/{forward}/{version}'])
    compile(program,name,'exec')
    out.mkdir(exist_ok=True,parents=True)
    (out/'run.py').write_text(program)
    (out/'kernel-metadata.json').write_text(json.dumps(options,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',choices=('np60','mb110'),required=True);p.add_argument('--stage',choices=('plan','forward','score'),required=True)
    p.add_argument('--version',required=True,type=int);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--plan-template',required=True,type=Path);p.add_argument('--runner-template',required=True,type=Path)
    p.add_argument('--cache',type=Path);p.add_argument('--cache-sha');p.add_argument('--labels',type=Path)
    p.add_argument('--plan-name',help='Dedicated first-version CPU planner slug when replacing a failed historical run.')
    build(**vars(p.parse_args()))
