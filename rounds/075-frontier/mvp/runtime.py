"""Run the sealed author MVP binned checkpoint in its isolated CPU environment."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from mvp_acquire import SEAL, restore


def score_bundle(inputs, reference, pin, requests):
    slug = reference.split('/')[1]
    seal, = (path for path in inputs.rglob(SEAL) if slug in path.parts)
    with TemporaryDirectory(prefix='mvp-cpu-offline-') as work:
        work = Path(work)
        python, author, weights = restore(seal.parent, work / 'runtime', pin)
        request = work / 'requests.json'
        output = work / 'scores.json'
        request.write_text(json.dumps(requests, separators=(',', ':'), allow_nan=False))
        environment = dict(os.environ, PYTHONPATH=str(author), PYTHONNOUSERSITE='1', DGLBACKEND='pytorch',
                           OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', HF_HUB_OFFLINE='1')
        subprocess.run([str(python), str(Path(__file__).resolve()), str(weights), str(request), str(output)],
                       env=environment, cwd=work, check=True, timeout=3600)
        result = json.loads(output.read_bytes())
        return result['scores'], result['execution']


def author_worker(weights, request, output):
    import dgl
    from matchms import Spectrum
    import numpy as np
    import torch
    from torch.nn.functional import normalize

    from mvp.data.transforms import MolToGraph, SpecBinnerLog
    from mvp.utils.models import MultiViewContrastive

    def spectrum(scans, merged):
        mz = np.array([x for scan in scans for x in scan['mz']], dtype=np.float32)
        intensity = np.array([x for scan in scans for x in scan['intensity']], dtype=np.float32)
        order = np.argsort(mz, kind='stable')
        metadata = {'precursor_mz': 10000.0 if merged else scans[0]['precursor_mz']}
        return Spectrum(mz=mz[order], intensities=intensity[order], metadata=metadata)

    begin = monotonic()
    requests = json.loads(request.read_bytes())
    torch.set_num_threads(2)
    state = torch.load(weights, map_location='cpu', weights_only=True)
    parameters = state['hyper_parameters']
    if (parameters['use_cons_spec'] is not True or parameters['spectra_view'] != 'SpecBinnerLog'
            or parameters['spec_enc'] != 'MLP_BIN' or parameters['gnn_type'] != 'gcn'
            or torch.version.cuda is not None):
        raise ValueError('Unexpected portable author MVP encoder or GPU dependency')
    model = MultiViewContrastive(**parameters)
    model.load_state_dict(state['state_dict'], strict=True)
    model.eval()
    graph = MolToGraph(atom_feature=parameters['atom_feature'], bond_feature=parameters['bond_feature'],
                       element_list=parameters['element_list'])
    binning = SpecBinnerLog(max_mz=parameters['max_mz'], bin_width=parameters['bin_width'])
    literals = sorted({s for case in requests.values() for s in case['candidates']})
    index = {s: i for i, s in enumerate(literals)}
    scores = {}
    with torch.inference_mode():
        batches = [dgl.batch([graph(s) for s in literals[start:start+96]]) for start in range(0, len(literals), 96)]
        encoded = normalize(torch.cat([model.mol_enc_model(batch) for batch in batches]), dim=1, eps=1e-8)
        if encoded.shape != (len(literals), parameters['final_embedding_dim']) or not torch.isfinite(encoded).all():
            raise ValueError('The author molecule encoder did not return the complete candidate geometry')
        for mid, case in requests.items():
            candidates = encoded[[index[s] for s in case['candidates']]]
            values = {}
            for prefix, scans in (('', case['measured']), ('wrong_', case['wrong'])):
                individual, consensus = None, None
                if scans:
                    rows = torch.stack([binning(spectrum([scan], False)) for scan in scans])
                    mean = normalize(model.spec_enc_model(rows, None), dim=1, eps=1e-8).mean(dim=0)
                    combined = binning(spectrum(scans, True)).unsqueeze(0)
                    merged = normalize(model.cons_spec_enc_model(combined, None), dim=1, eps=1e-8)[0]
                    individual = (candidates @ mean).tolist()
                    consensus = (candidates @ merged).tolist()
                values.update({prefix + 'individual': individual, prefix + 'consensus': consensus})
            scores[mid] = values
    execution = dict(device='cpu', torch_version=torch.__version__, graph_candidates=len(literals),
                     received_queries=len(requests), seconds=round(monotonic()-begin, 2))
    output.write_text(json.dumps(dict(scores=scores, execution=execution), allow_nan=False, separators=(',', ':')))
    print('MVP author encoders completed', len(scores), 'anonymous query groups', flush=True)


if __name__ == '__main__':
    author_worker(*(Path(value) for value in sys.argv[1:]))
