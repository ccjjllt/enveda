"""Apply the frozen fixed-slot experiment to a completed Koushik run before opening labels."""
from hashlib import sha256
import inspect
import json
from pathlib import Path
from runpy import run_path


def seal_c41_consensus(work, stock, native, identify):
    path=work/'e004_candidate_inputs.json'
    if not path.is_file():
        return {},dict(status='missing_candidate_archive')
    raw=path.read_bytes()
    source=json.loads(raw)['pubchem']
    if set(source)!=set(stock) or set(native)!=set(stock):
        return {},dict(status='incomplete_candidate_archive')
    output={'c41_on_stock':{},'c41_on_native':{}}
    moves={}
    for arm,rosters in [('c41_on_stock',stock),('c41_on_native',native)]:
        changes=0
        for mid,original in rosters.items():
            pc=dict(enumerate(source[mid]['pc'],1))
            if len(pc)>25 or not 1<=len(original)<=25:
                raise ValueError('Unexpected archived candidate budget')
            after=consensus_allocation(original,pc,identify)
            allowed={key for smi in pc.values() if (key:=identify(smi)) is not None}
            if len(after)!=len(original) or any(a!=b and identify(a) not in allowed for a,b in zip(original,after,strict=True)):
                raise ValueError('Non-PubChem position changed')
            output[arm][mid]=after
            changes+=int(after!=original)
        moves[arm]=changes
    path=Path('/kaggle/working/c41_consensus_predictions.json')
    path.write_text(json.dumps(output,separators=(',',':'))+'\n')
    return json.loads(path.read_bytes()),dict(status='sealed',source_sha256=sha256(raw).hexdigest(),
        prediction_sha256=sha256(path.read_bytes()).hexdigest(),changed_queries=moves,
        history='jiyujia/enveda-075-c41-fixed-slots-rrf/1')


def bundle():
    allocate=run_path(str(Path(__file__).with_name('pc_positions.py')))['consensus_allocation']
    return inspect.getsource(allocate)+'\n'+inspect.getsource(seal_c41_consensus)
