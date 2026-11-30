"""Reuse the v4 MSFlow driver for the three remaining anonymous inputs."""

# The builder places this entry point after the byte-pinned v4 model code.


def run_extensions(payload):
    started = time.monotonic()
    OUTPUT.mkdir(exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    receipt = dict(status='running', device='cpu', parents=payload['source'], weights={}, cases={},
                   seed=85104, draws=8, steps=32, authors=REPOS, torch_version=torch.__version__)
    receipt['inputs_sha256'] = save_json('extension_blind_inputs.json', payload)
    try:
        for name, file_details in FILES.items():
            receipt['weights'][name] = download(name, *file_details)
        install('rdkit==2025.3.2', 'flow-matching==1.0.10', 'safe-mol==0.1.13', 'datamol==0.12.5',
                'transformers==4.51.3', 'tokenizers==0.21.1', 'huggingface-hub==0.31.4')
        from transformers import __version__ as transformers_version

        if transformers_version != '4.51.3':
            raise RuntimeError(f'Unexpected in-process Transformers version: {transformers_version}')
        receipt.update(transformers_version=transformers_version, numpy_version=np.__version__)
        diffms_source = fetch_repo('DiffMS')
        if importlib.util.find_spec('torch_geometric') is None:
            install('torch-geometric==2.6.1')
        msflow_source = fetch_repo('MSFlow')
        predictions, embeddings = {}, {}
        for spec in payload['cases']:
            scan, formula = spec['spectrum'], spec['formula']
            query = scan['query_id']
            torch.manual_seed(85104)
            step = time.monotonic()
            embedding, peaks, assigned = encode(scan, formula, diffms_source)
            embeddings[query] = embedding.tolist()
            candidates = decode(embedding, msflow_source)
            receipt['cases'][query] = dict(top_peaks=peaks, assigned_subformulas=assigned,
                                           candidates=len(candidates), seconds=round(time.monotonic()-step, 3))
            predictions[query] = dict(query_id=query, draws=8, steps=32, seed=85104,
                                      canonical_candidates=candidates)
            print('CASE', query, receipt['cases'][query], flush=True)
        receipt['embeddings_sha256'] = save_json('extension_embeddings.json', embeddings)
        receipt['predictions_sha256'] = save_json('extension_predictions.json', predictions)
        receipt['status'] = 'sealed'
    except Exception as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        receipt['seconds'] = round(time.monotonic()-started, 3)
        print('EXTENSION_SEAL_SHA256', save_json('extension_seal.json', receipt), flush=True)
