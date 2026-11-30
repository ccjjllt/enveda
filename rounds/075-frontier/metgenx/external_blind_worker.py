"""Offline MetGenX MassSpecGym candidate likelihoods and matched template controls."""

import csv
from functools import lru_cache
import gzip
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from time import monotonic

import jpype
from gensim.models import Word2Vec
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
import torch

from Model.BART.BART import BARTModel
from Model.Configs.config import Config
from Model.datasets.ProcessingFormula import generate_formula
from Model.datasets.Tokenizer import SMILESTokenizer
from Model.datasets.Vocabulary import Vocabulary
from MS2Tools.SpectrumFileReader import SpectraData
from MS2Tools.util import CalSpecVec
from TemplateSearch.Embedding import GenerateSpec2vec
from metgenx_acquisition import load_tensor_state


MSG = 'MassSpecGym/MassSpecGym_weights'
ELEMENTS = frozenset(('C', 'H', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I'))
FORMULA_TOKEN = re.compile(r'([A-Z][a-z]?)([0-9]*)')
CUTOFF = 0.40
MAX_TEMPLATES = 10
WORKERS = 4
PADS = ('model_real', 'model_wrong', 'template_real', 'template_wrong')


def formula_supported(formula):
    hits = list(FORMULA_TOKEN.finditer(formula))
    return (bool(hits) and ''.join(m[0] for m in hits) == formula
            and {m[1] for m in hits} <= ELEMENTS
            and all(not m[2] or int(m[2]) > 0 for m in hits))


def molecule_functions():
    tautomer = rdMolStandardize.TautomerEnumerator()
    normalizer = rdMolStandardize.Normalizer()
    largest = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()

    @lru_cache(maxsize=32000)
    def identity(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        raw = Chem.MolToInchiKey(mol)[:14]
        canonical = Chem.MolToInchiKey(tautomer.Canonicalize(mol))[:14]
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        generic = (Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold), isomericSmiles=False)
                   if scaffold.GetNumAtoms() else None)
        if len(raw) != 14 or len(canonical) != 14:
            return None
        return raw, canonical, generic

    @lru_cache(maxsize=10000)
    def standard(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or any(a.GetIsotope() for a in mol.GetAtoms()):
                return None
            mol = uncharger.uncharge(largest.choose(normalizer.normalize(mol)))
            return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True, kekuleSmiles=True)
        except (ValueError, RuntimeError):
            return None

    return identity, standard


def spectrum_embedding(mz, intensity, precursor, word2vec):
    mz, intensity = (np.asarray(values, dtype=np.float64) for values in (mz, intensity))
    if (mz.ndim != 1 or intensity.shape != mz.shape or not len(mz) or not isfinite(precursor)
            or precursor <= 1.007276466621 or not np.isfinite(mz).all() or not np.isfinite(intensity).all()
            or (mz <= 0).any() or (intensity < 0).any() or not intensity.max() > 0):
        return None
    order = np.argsort(mz, kind='stable')
    spectrum = SpectraData({'mz': precursor}, mz[order], intensity[order])
    # Use the author's ndarray tolerance path because the scalar path refers to an unimported pandas alias.
    tolerance_precursor = np.asarray(precursor, dtype=np.float64)
    spectrum.normalize(normalize_to=1, consider_precursor=True, precursor_mz=tolerance_precursor,
                       mz_tol=10, res_define_at=0.0)
    spectrum.denoise(precursor_mz=tolerance_precursor, threshold_rel=0.01, threshold_abs=0, mz_tol=10,
                     ms2_noise=3.0, sn_threshold=3.0, clear_noise=True, res_define_at=0.0)
    if not len(spectrum.mz) or not spectrum.intensity.max() > 0:
        return None
    tokens, powers = GenerateSpec2vec(spectrum.mz, spectrum.intensity, round(precursor, 2), TopN=100,
                                     TopN_mz=None, min_int=0.01, NL_range=[0.5, 200], min_frag=1)
    if not tokens:
        return None
    vector = np.asarray(CalSpecVec(tokens, powers, word2vec, normalized=False), dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if vector.shape != (512,) or not isfinite(norm) or not norm > 0:
        return None
    return vector / norm


def reference_bank(path, count, requests, identify, word2vec):
    excluded = [identify(s) for s in sorted({s for case in requests.values() for s in case['stock']})]
    if any(row is None for row in excluded):
        raise ValueError('The blind slate has an invalid candidate connectivity')
    bad_keys = {key for raw, canon, _ in excluded for key in (raw, canon)}
    bad_scaffolds = {scaffold for _, _, scaffold in excluded if scaffold}
    rows, seen = [], set()
    # Preallocate bounded memory once. The signed manifest contains the total training count.
    vectors = np.empty((count, 512), dtype=np.float32)
    with gzip.open(path, 'rt', encoding='utf8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        required = {'identifier', 'smiles', 'inchikey', 'formula', 'precursor_mz', 'adduct', 'mzs', 'intensities', 'fold'}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError('Unexpected MassSpecGym training-only column contract')
        for row in reader:
            if row['fold'] != 'train' or row['identifier'] in seen or len(seen) >= count:
                raise ValueError('Nontraining row or duplicate accession in sealed reference asset')
            seen.add(row['identifier'])
            if row['adduct'] != '[M+H]+' or not formula_supported(row['formula']):
                continue
            try:
                identity = identify(row['smiles'])
            except (RuntimeError, ValueError):
                continue
            if identity is None or row['inchikey'][:14] in bad_keys or bad_keys.intersection(
                    identity[:2]) or (identity[2] and identity[2] in bad_scaffolds):
                continue
            vector = spectrum_embedding(json.loads(row['mzs']), json.loads(row['intensities']),
                                        float(row['precursor_mz']), word2vec)
            if vector is not None:
                vectors[len(rows)] = vector
                rows.append(dict(id=row['identifier'], smiles=row['smiles'], formula=row['formula'],
                                 inchikey=row['inchikey']))
    if len(seen) != count or len(rows) < MAX_TEMPLATES:
        raise ValueError('The sealed train-reference count or supported spectral bank changed')
    return rows, vectors[:len(rows)], len(bad_keys), len(bad_scaffolds)


def candidate_tokens(stock, positions, standard, tokenizer, config, vocab):
    records = {}
    for i in positions:
        prepared = standard(stock[i])
        if not prepared:
            continue
        try:
            tokens = tokenizer.tokenize_smiles([prepared])[0]
            # Strip hydration hints from each token before concatenating ring digits.
            decoded = ''.join(token.rsplit('@', 1)[0] for token in tokens[:-1])
            prefix = tokenizer.tokens_to_ids([['<bos>'] + tokens[:-1]])[0]
        except (RuntimeError, ValueError, IndexError):
            continue
        if (decoded == prepared and prefix and len(prefix) <= config.max_position_embeddings
                and min(prefix) >= 0 and max(prefix) < config.vocab_size and vocab.unk_idx not in prefix):
            records[i] = (prepared, prefix)
    return records


def template_requests(requests, bank, vectors, word2vec):
    # Every real and donor scan searches the identical prefiltered bank. Larger buffers would
    # compute the same exhaustive cosine, but batches keep the score matrix small.
    vectors_to_search = []
    for mid, case in requests.items():
        for lane in ('real', 'wrong'):
            for pos, scan in enumerate(case[lane]):
                vector = spectrum_embedding(scan['mz'], scan['intensity'], scan['precursor'], word2vec)
                if vector is not None:
                    vectors_to_search.append(((mid, lane, pos), vector))
    result = {}
    for offset in range(0, len(vectors_to_search), 16):
        block = vectors_to_search[offset:offset + 16]
        similarities = np.stack([v for _, v in block]) @ vectors.T
        for (key, _), scores in zip(block, similarities, strict=True):
            options = np.flatnonzero(scores >= CUTOFF)
            ranked = options[np.lexsort((options, -scores[options]))]
            chosen, seen = [], set()
            for i in ranked:
                identity = bank[i]['inchikey'][:14]
                if identity in seen:
                    continue
                seen.add(identity)
                chosen.append(dict(bank[i], cosine=float(scores[i])))
                if len(chosen) == MAX_TEMPLATES:
                    break
            result[key] = chosen
    return result


def fingerprints(root, jar, configuration, used):
    import base64

    config = json.loads(configuration.read_bytes())
    take = config['absolute_indices']
    if ((config['base_bits'], config['bits'], config['bit_order']) != (8925, 3878, 'little')
            or not isinstance(take, list) or len(take) != 3878 or take != sorted(set(take))
            or not 0 <= take[0] < take[-1] < 8925):
        raise ValueError('The author SIRIUS fingerprint subset changed')
    java = root / 'java'
    jvm = java / config['jvm_relative_path']
    os.environ['JAVA_HOME'] = str(java / config['java_home_directory'])
    jpype.startJVM(str(jvm), '-Xms256m', '-Xmx3072m', classpath=[str(jar)], convertStrings=True)
    fpu = jpype.JClass('ch.moduled.fingerprintwrapper.FingerprintUtil').instance
    fpu.makeFingerprinters(2 * WORKERS)
    values = sorted(used)
    output = {}
    for start in range(0, len(values), 128):
        chunk = values[start:start + 128]
        for record in fpu.processSmilesFromPython(chunk, WORKERS, True, True, False):
            index = int(record[0])
            if not 0 <= index < len(chunk):
                raise ValueError('Invalid author fingerprint structure index')
            if record[3] is not None:
                data = np.frombuffer(base64.b64decode(str(record[3]), validate=True), dtype=np.uint8)
                if data.size * 8 < 8925:
                    continue
                bits = np.unpackbits(data, bitorder='little')[take]
                if bits.any():
                    output[chunk[index]] = bits
    return output


def batched_likelihood(model, vocab, memory, mask, tokens):
    size = len(tokens)
    max_len = max(map(len, tokens))
    input_ids = torch.full((size, max_len), vocab.pad_idx)
    targets = torch.zeros_like(input_ids)
    lengths = torch.tensor([len(row) for row in tokens])
    for i, row in enumerate(tokens):
        input_ids[i, :len(row)] = torch.tensor(row)
        targets[i, :len(row)] = torch.tensor(row[1:] + [model.config.eos_token_id])
    memory = memory.unsqueeze(1) if memory.ndim == 2 else memory
    memory = memory.expand(size, -1, -1)
    mask = None if mask is None else mask.expand(size, -1)
    logits = model.lm_head(model.decoder(memory, input_ids, mask)[0])
    probabilities = torch.log_softmax(logits, dim=-1).gather(2, targets.unsqueeze(2)).squeeze(2)
    active = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)
    return (probabilities.masked_fill(~active, 0).sum(1) / lengths).numpy()


def score_scan(model, vocab, query_formula, chosen, bits, molecules, candidate_bits, tokens, standard, verify_single):
    vectors = np.stack([bits[standard(row['smiles'])] for row in chosen])
    formulas = torch.cat([generate_formula(row['formula']) for row in chosen], dim=0)
    weights = np.asarray([row['cosine'] for row in chosen], dtype=np.float32)
    inputs = dict(FP_vec=torch.from_numpy(vectors).unsqueeze(0), form_vec=formulas.unsqueeze(0),
                  diff_form_vec=(formulas - query_formula).unsqueeze(0),
                  num_peaks=torch.tensor([[len(chosen)]]), score=torch.from_numpy(weights.reshape(1, -1)))
    memory, mask = model.encoder(inputs)
    ll = batched_likelihood(model, vocab, memory, mask, tokens)
    if verify_single:
        # The author retrieval entry scores each candidate separately.
        row = tokens[-1]
        trace = model.decoder(memory.unsqueeze(1) if memory.ndim == 2 else memory, torch.tensor([row]), mask)[0]
        target = torch.tensor(row[1:] + [model.config.eos_token_id])
        direct = torch.log_softmax(model.lm_head(trace), dim=-1)[0, torch.arange(len(row)), target].mean().item()
        if not np.isclose(ll[-1], direct, atol=3e-5, rtol=2e-6):
            raise ValueError('Batched candidate scores differ from the author single-candidate computation')
    overlap = molecules @ vectors.astype(np.float32).T
    union = candidate_bits[:, None] + vectors.sum(1)[None, :] - overlap
    bare = (overlap / np.maximum(union, 1)) @ (weights / weights.sum())
    if not np.isfinite(ll).all() or not np.isfinite(bare).all():
        raise ValueError('The author candidate model or matched template scores are not finite')
    return ll, bare


def run(root, req, table, fp_config, jar, output, training_count):
    begin = monotonic()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(WORKERS)
    if torch.__version__ != '2.4.1+cpu' or torch.version.cuda is not None:
        raise ValueError('Wrong sealed CPU Torch runtime')
    requests = json.loads(req.read_bytes())
    assets = root / 'members' / MSG
    generation = assets / 'results_weights/generation'
    config = Config.from_json_file(str(generation / 'config.json'))
    if (config.n_fingerprint, config.n_elements, config.vocab_size, config.pretrained_weights,
            config.pad_token_id, config.bos_token_id, config.eos_token_id) != (3878, 10, 120, None, 0, 4, 5):
        raise ValueError('Wrong author architecture')
    vocab = Vocabulary(special_tokens=['<bos>', '<eos>'])
    vocab.Load_vocab(str(generation / 'vocab.txt'))
    tokenizer = SMILESTokenizer(vocab=vocab, hydrate=True, Convert_dict=np.load(generation / 'Convert_dict.dict', allow_pickle=True))
    w2v = Word2Vec.load(str(assets / 'results_weights/word2vec/SpecEmbed_model'))
    if w2v.wv.vector_size != 512:
        raise ValueError('Unexpected word embedding shape')
    model = BARTModel(model_config=config, use_pretrained=False, use_formula=True).eval()
    state, discarded = load_tensor_state(assets / 'Finetuning/MetGenX.ckpt')
    model.load_state_dict(state, strict=True)
    del state

    identify, standard = molecule_functions()
    bank, vectors, excluded_identities, excluded_scaffolds = reference_bank(table, training_count, requests, identify, w2v)
    print(f'Prepared {len(bank)} eligible MassSpecGym training scans', flush=True)
    proposals = template_requests(requests, bank, vectors, w2v)
    del bank, vectors
    records = {mid: candidate_tokens(case['stock'], case['slots'], standard, tokenizer, model.decoder.config, vocab)
               if formula_supported(case['formula']) else {} for mid, case in requests.items()}
    structures = {prepared for candidates in records.values() for prepared, _ in candidates.values()}
    structures.update(standard(r['smiles']) for templates in proposals.values() for r in templates)
    structures.discard(None)
    native_bits = fingerprints(root, jar, fp_config, structures)
    print(f'Fingerprinted {len(native_bits)} of {len(structures)} nominated structures', flush=True)

    results = {}
    decoder_single_parity = False
    with torch.inference_mode():
        for mid, case in requests.items():
            use = {i: pair for i, pair in records[mid].items() if pair[0] in native_bits}
            scores, evidence = dict.fromkeys(PADS), []
            results[mid] = dict(slots=sorted(use), templates=evidence, scores=scores)
            if len(use) < 2:
                continue
            paired = bool(case['wrong'])
            query_formula = generate_formula(case['formula'])
            slots = sorted(use)
            molecules = np.stack([native_bits[use[i][0]] for i in slots]).astype(np.float32)
            candidate_bits = molecules.sum(1)
            tokens = [use[i][1] for i in slots]
            values = {arm: [] for arm in PADS}
            for scan in range(len(case['real'])):
                real = [row for row in proposals.get((mid, 'real', scan), ())
                        if standard(row['smiles']) in native_bits]
                wrong = [row for row in proposals.get((mid, 'wrong', scan), ())
                         if standard(row['smiles']) in native_bits] if paired else []
                budget = min(len(real), len(wrong)) if paired else len(real)
                if not budget:
                    continue
                real, wrong = real[:budget], wrong[:budget]
                evidence.append(dict(scan=scan, real=real, wrong=wrong))
                for lane, chosen in (('real', real), ('wrong', wrong)):
                    if chosen:
                        ll, bare = score_scan(model, vocab, query_formula, chosen, native_bits, molecules,
                                              candidate_bits, tokens, standard, not decoder_single_parity)
                        decoder_single_parity = True
                        values['model_' + lane].append(ll)
                        values['template_' + lane].append(bare)
            scores.update({arm: np.mean(rows, axis=0).tolist() if rows else None for arm, rows in values.items()})

    execution = dict(device='cpu', torch_version=torch.__version__, training_spectra=training_count,
                     excluded_candidate_connectivities=excluded_identities, excluded_candidate_scaffolds=excluded_scaffolds,
                     fingerprinted=len(native_bits), available_query_vectors=len(proposals),
                     decoder_single_parity=decoder_single_parity, checkpoint_training_metadata_discarded=discarded,
                     author_candidate_score='mean conditional token log-likelihood including EOS',
                     seconds=round(monotonic() - begin, 2))
    output.write_text(json.dumps(dict(cases=results, execution=execution), separators=(',', ':'), allow_nan=False))


if __name__ == '__main__':
    *paths, count = sys.argv[1:]
    run(*(Path(p) for p in paths), int(count))
