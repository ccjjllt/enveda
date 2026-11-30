"""Package the independently scored C45 witness on the exact 0.511 entry."""

import argparse
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path

from c45_terminal_witness import ARMS, BRANCHES, LOCK, molecular_formula, nominate, ranks
from production_v80_guarded_npx import patch_apex
from real_trace_build import functions


HERE = Path(__file__).resolve().parent
SLUG = 'enveda-075-v80-c45-terminal'
PARENT = 'koushikrudra/lb-0-511-casmi-v80/1'
CAPTURE = 'c45_terminal_library.json'
RESULT = 'c45_terminal_runtime.json'
SHADOW = 'c45_terminal_shadow.csv'
PARENT_SHA256 = '461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e'
META_SHA256 = '0d33c0ed54645788e26b8b2a939a8631b29737151220b68791966f3a89894c6d'
UPSTREAM = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'


@lru_cache(maxsize=30000)
def heavy_composition(smiles):
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)
    return (tuple(sorted(Counter(atom.GetSymbol() for atom in molecule.GetAtoms()
                                 if atom.GetSymbol() != 'H').items())) if molecule is not None else None)


def nominate_c45(stock, early, branches, protected, identify):
    """Skip identity work when the fixed early-only rule cannot change the slate."""
    blank = dict.fromkeys(ARMS, 0)
    if not early:
        raise ValueError('Missing C45 incumbent')
    candidate = early[0]
    if candidate == stock[0]:
        return dict(reason='same_literal_head', slots=blank)
    try:
        composition = heavy_composition(candidate)
        head_formula = molecular_formula(stock[0])
        possible = [s for s in stock[1:5] if composition is not None and head_formula is not None
                    and heavy_composition(s) == composition and molecular_formula(s) == head_formula]
    except (ValueError, RuntimeError, TypeError):
        return nominate(stock, early, branches, protected, identify)
    if composition is None:
        raise ValueError('Invalid C45 incumbent')
    if not possible:
        return dict(reason='no_compatible_top5_slot', slots=blank)
    key = identify(candidate)
    if key is None:
        raise ValueError('Invalid C45 incumbent')
    if key == identify(stock[0]) or not any(identify(s) == key for s in possible):
        return dict(reason='no_top5_transposition', slots=blank)
    return nominate(stock, early, branches, protected, identify)


def finish_c45(work, started, verified_apex, full):
    from tempfile import NamedTemporaryFile
    from time import monotonic

    began = monotonic()
    terminal = work / 'submission.csv'
    note = dict(status='kept_stock', source=PARENT, stock_inner_sha256=UPSTREAM,
                scoring_rerun=full, changes={}, new_model_requests=0)

    def slate(raw):
        table = csv.DictReader(StringIO(raw.decode('utf-8')))
        if table.fieldnames != ['molecule_id', 'smiles']:
            raise ValueError('Unexpected output columns')
        rows = list(table)
        answers = {row['molecule_id']: row['smiles'] for row in rows}
        if len(answers) != len(rows) or '' in answers or any(not 1 <= len(s.split(';')) <= 25 for s in answers.values()):
            raise ValueError('Unexpected candidate or query count')
        return answers

    def budget():
        now = monotonic()
        return now - began < 90 and now - started < 9 * 3600 - 120

    try:
        original = terminal.read_bytes()
        stock = slate(original)
        note['stock_sha256'] = sha256(original).hexdigest()
        engine = json.loads((work / 'v43_execution_receipt.json').read_bytes())
        raw = (work / 'baseline_submission.csv').read_bytes()
        early = slate(raw)
        candidate_audit = json.loads((work / 'candidate_audit.json').read_bytes())
        library = json.loads((work / CAPTURE).read_bytes())
        apex = json.loads((work / 'apex_extlib_audit.json').read_bytes())
        mids = engine['processed_ids']
        processed = set(mids)
        if (not budget() or engine['main_errors'] or not processed or len(processed) != len(mids)
                or engine['scoring_rerun'] is not full or not processed <= stock.keys()
                or (full and processed != stock.keys()) or not stock.keys() == early.keys()
                or len(stock) != engine['output_rows'] or not library.keys() <= processed
                or sha256(raw).hexdigest() != candidate_audit['baseline_sha256']):
            raise ValueError('The stock and C45 stages do not share a complete original roster')
        if (not isinstance(verified_apex, dict) or not verified_apex.keys() <= stock.keys()
                or any(type(value) is not bool for value in verified_apex.values())
                or apex['molecules'] != len(stock) or apex['promoted'] != sum(verified_apex.values())):
            raise ValueError('Original APEX observation was incomplete')

        identify = identity_function()
        reasons, changes = Counter(), {}
        empty_branches = dict.fromkeys(BRANCHES, ())
        note.update(processed=len(processed), rows=len(stock), baseline_sha256=sha256(raw).hexdigest(),
                    apex_observed=len(verified_apex), apex_promoted=apex['promoted'])
        for mid in sorted(processed):
            if not budget():
                raise TimeoutError('Insufficient time to complete C45 ranking')
            similarity = library.get(mid)
            if (verified_apex.get(mid) is not False or not isinstance(similarity, (int, float))
                    or not math.isfinite(similarity) or similarity >= LOCK):
                reasons['protected'] += 1
                continue
            candidates = stock[mid].split(';')
            previous = early[mid].split(';')
            try:
                decision = nominate(candidates, previous, empty_branches, False, identify)
            except ValueError:
                reasons['invalid_metric_identity'] += 1
                continue
            reasons[decision['reason']] += 1
            slot = decision['slots']['early_only']
            if slot:
                candidates[0], candidates[slot - 1] = candidates[slot - 1], candidates[0]
                stock[mid] = ';'.join(candidates)
                changes[mid] = slot
        note.update(status='no_changes', actions=dict(reasons), changes=changes)
        if changes:
            output = StringIO(newline='')
            writer = csv.writer(output, lineterminator='\n')
            writer.writerow(('molecule_id', 'smiles'))
            writer.writerows(stock.items())
            payload = output.getvalue().encode('utf-8')
            destination = terminal if full else work / SHADOW
            with NamedTemporaryFile(dir=work, prefix='.c45-terminal-', delete=False) as stream:
                scratch = Path(stream.name)
                try:
                    stream.write(payload)
                    stream.close()
                    if not budget() or terminal.read_bytes() != original:
                        raise ValueError('The original output or runtime budget changed')
                    scratch.replace(destination)
                finally:
                    scratch.unlink(missing_ok=True)
            note.update(status='applied' if full else 'shadow', candidate_sha256=sha256(payload).hexdigest())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        note.update(status='kept_stock', changes={}, reason=f'{type(exc).__name__}: {str(exc)[:200]}')
    finally:
        try:
            if terminal.is_file():
                note['submission_sha256'] = sha256(terminal.read_bytes()).hexdigest()
            note['seconds'] = round(monotonic() - began, 3)
            (work / RESULT).write_text(json.dumps(note, ensure_ascii=False, allow_nan=False) + '\n')
        except OSError as exc:
            print(f'C45 receipt unavailable: {type(exc).__name__}', flush=True)
        print({k: v for k, v in note.items() if k != 'changes'}, flush=True)


def build(source, metadata, out, owner, fast=False):
    helper = run_path(str(HERE.parent / 'final_native_top5_production/build.py'))
    source_raw, metadata_raw = source.read_bytes(), metadata.read_bytes()
    if (sha256(source_raw).hexdigest(), sha256(metadata_raw).hexdigest()) != (PARENT_SHA256, META_SHA256):
        raise ValueError('Expected the exact public Koushik v1 notebook and mount list')
    book, options = json.loads(source_raw), json.loads(metadata_raw)
    before = [helper['text'](book, i) for i in range(len(book['cells']))]
    smoke = helper['replace_once'](before[0], "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'")
    helper['write'](book, 0, 'import time as _c45_clock\n_c45_started = _c45_clock.monotonic()\n' + smoke)
    capture = f"""
try:
    _c45_library = {{str(mid): float(row[2]) for mid, row in BASE.items() if np.isfinite(row[2])}}
    Path('/kaggle/working/{CAPTURE}').write_text(json.dumps(_c45_library, allow_nan=False))
except (OSError, ValueError, TypeError) as _c45_capture_error:
    print('C45 library capture unavailable:', type(_c45_capture_error).__name__, flush=True)
"""
    inner, revised = helper['patch_inner'](book, 4, 5, capture)
    if inner != UPSTREAM:
        raise ValueError('Unexpected original C45 source digest')
    helper['write'](book, 15, patch_apex(before[15]))
    after = [helper['text'](book, i) for i in range(len(book['cells']))]
    if [i for i, pair in enumerate(zip(before, after, strict=True)) if pair[0] != pair[1]] != [0, 4, 5, 15]:
        raise ValueError('Unexpected edits outside smoke mode, provenance, and APEX observation')
    identity = functions(HERE.parent / 'virtual_np/c39_request_cache.py', ('identity_function',))
    constants = {k: globals()[k] for k in ('PARENT', 'UPSTREAM', 'CAPTURE', 'RESULT', 'SHADOW', 'ARMS', 'BRANCHES', 'LOCK')}
    entry = getsource(finish_c45)
    shortcut = ()
    if fast:
        entry = helper['replace_once'](entry, 'decision = nominate(', 'decision = nominate_c45(')
        shortcut = (getsource(heavy_composition), getsource(nominate_c45))
    tail = '\n\n'.join((helper['PRELUDE'], '\n'.join(f'{k}={v!r}' for k, v in constants.items()), identity,
                        *(getsource(fn) for fn in (ranks, molecular_formula, nominate)), *shortcut, entry,
                        "finish_c45(Path('/kaggle/working'), _c45_started, globals().get('_v4_apex'), IS_RERUN)\n"))
    compile(tail, SLUG, 'exec')
    book['cells'].append(dict(id='c45-terminal-witness', cell_type='code', metadata={}, outputs=[], execution_count=None,
                              source=tail.splitlines(keepends=True)))
    for cell in book['cells']:
        if cell['cell_type'] == 'code':
            cell.update(outputs=[], execution_count=None)
    code = (json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    if len(code) >= 1_000_000:
        raise ValueError('Notebook exceeds the Kaggle upload budget')
    options.pop('id_no')
    options.update(id=f'{owner}/{SLUG}', title=SLUG, code_file='experiment.ipynb', is_private=True)
    raw = (json.dumps(options, indent=2) + '\n').encode()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'experiment.ipynb').write_bytes(code)
    (out / 'kernel-metadata.json').write_bytes(raw)
    return dict(ref=options['id'] + '/1', source=PARENT, source_sha256=PARENT_SHA256, inner_sha256=revised,
                notebook_sha256=sha256(code).hexdigest(), metadata_sha256=sha256(raw).hexdigest(),
                notebook_bytes=len(code), changed_original_cells=[0, 4, 5, 15], extra_cells=1,
                new_model_requests=0, outputs=[RESULT, 'submission.csv'], validation_only=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'metadata', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--owner', default='qingyu1232', choices=('jiyujia', 'ccjjllt', 'qingyu1232', 'zhuating'))
    cli.add_argument('--fast', action='store_true', help='Prefilter impossible early-only swaps before identity checks')
    print(json.dumps(build(**vars(cli.parse_args()))))
