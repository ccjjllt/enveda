"""Check exact E18057 serializations in the independently released full LOS corpus."""

import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from runpy import run_path
from textwrap import indent

from los_prefix_probe import CORPUS_ROWS, CORPUS_SHA, OWNER, REPOSITORY, REVISION


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NAME = "enveda-075-e180-los-membership"
TARGETS = NAME + "-targets"
CANON_REVISION = "0ab24e08b558eb851d173c27c32e040807ff47c4"
LABELS = "enveda-075-e180-nonprotonated-select"
STOCK = "enveda-075-0511-e18057-confirmation"


def targets(tmp, out, binary_scope, binary_file, binary_pin, binary_action, labels_pin, stock_version_pin):
    import csv
    import os
    import subprocess
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from c39_request_cache import identity_function

    archive = mounted(binary_scope, binary_file)
    if digest(archive) != binary_pin:
        raise ValueError("Official canonicalization binary differs from its audited receipt")
    executable = tmp / "canonicalize"
    executable.write_bytes(archive.read_bytes())
    executable.chmod(0o700)
    label_file = mounted(LABELS, "labels.parquet")
    archive_seal = mounted(STOCK, "e180_confirm_seal.json")
    stock_version = checked(archive_seal, stock_version_pin)
    stock_file = archive_seal.with_name("koushik_stock.csv")
    stock_pin = stock_version["files"]["koushik_stock.csv"]
    if digest(label_file) != labels_pin or digest(stock_file) != stock_pin:
        raise ValueError("Archived E18057 truth or actual Koushik stock differs")
    labels = pq.read_table(label_file, columns=["molecule_id", "truth_key", "truth_smiles"]).to_pylist()
    with stock_file.open(newline="", encoding="utf-8") as stream:
        stock = {r["molecule_id"]:r["smiles"].split(";") for r in csv.DictReader(stream)}
    if len(labels) != 57 or {r["molecule_id"] for r in labels} != stock.keys():
        raise ValueError("E180 acquisition and stock rosters disagree")
    RDLogger.DisableLog("rdApp.*")
    normalize = identity_function()
    map_ids = {}
    stock_ranks = {}
    for row in labels:
        q, smiles = row["molecule_id"], row["truth_smiles"]
        truth = normalize(smiles)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or truth is None or truth[0] != row["truth_key"]:
            raise ValueError("Unbound published positive reference")
        without_stereo = Chem.Mol(mol)
        Chem.RemoveStereochemistry(without_stereo)
        literal = ((smiles, "published"), (Chem.MolToSmiles(mol), "rdkit_isomeric"),
                   (Chem.MolToSmiles(without_stereo), "without_stereo"))
        values = {}
        aliases = {}
        for text, form in literal:
            if text in values:
                aliases[values[text]].add(form)
                continue
            command = [str(executable), *([binary_action] if binary_action else []), "--threads", "1"]
            completed = subprocess.run(command, input=(text+"\n").encode("ascii"),
                                       capture_output=True, timeout=60, check=True, env={**os.environ, "LC_ALL":"C"})
            parts = completed.stdout.decode("ascii").splitlines()
            if len(parts) != 1 or not parts[0] or any(c.isspace() for c in parts[0]):
                raise ValueError("Official canonicalizer omitted or interleaved an input structure")
            values[text] = parts[0]
            aliases.setdefault(parts[0], set()).add(form)
        for value, forms in sorted(aliases.items()):
            map_ids.setdefault(value, []).append(dict(molecule_id=q, forms=sorted(forms)))
        stock_ranks[q] = next((i for i, s in enumerate(stock[q], 1) if normalize(s) == truth), 0)
    if sum(bool(r) for r in stock_ranks.values()) != 1:
        raise ValueError("Published E18057 exact stock control changed")
    corpus_targets = sorted(map_ids)
    path = out / "los_e180_targets.txt"
    path.write_text("\n".join(corpus_targets) + "\n", encoding="ascii")
    target_map_pin = emit(out / "los_e180_targets_map.json", dict(rows=[map_ids[s] for s in corpus_targets], stock_ranks=stock_ranks))
    emit(out / "los_e180_targets_seal.json", dict(status="sealed", cases=57, serializations=len(corpus_targets),
         labels_sha256=labels_pin, stock_sha256=stock_pin, stock_seal_sha256=stock_version_pin,
         canonicalizer_sha256=binary_pin, canonicalizer_revision=CANON_REVISION, canonicalizer_action=binary_action,
         targets_sha256=digest(path), mapping_sha256=target_map_pin, corpus_sha256=CORPUS_SHA,
         scope="Retrospective exact serialized catalog containment using the published external E180 standard identities. Keep submitted and achiral literal canonicalizations. Other equivalent serialization or tautomer conventions may also occur in the corpus."))


def send_part(client, name, entry, sink, corpus_hash):
    from hashlib import sha256
    import time
    import requests

    size = entry["bytes"]
    address = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{name}?download=true"
    position = 0
    checksum = sha256()
    for attempt in range(10):
        try:
            request = {"Range":f"bytes={position}-{size-1}"}
            with client.get(address, headers=request, timeout=(30, 120), stream=True) as response:
                response.raise_for_status()
                expected = f"bytes {position}-{size-1}/{size}"
                range_ok = response.status_code == 206 and response.headers.get("Content-Range") == expected
                full_ok = position == 0 and response.status_code == 200 and response.headers.get("Content-Length") == str(size)
                if not (range_ok or full_ok):
                    raise ValueError("Publisher returned a different archive byte range")
                for block in response.iter_content(2**20):
                    if position + len(block) > size:
                        raise ValueError("Archive part exceeds the published byte count")
                    sink.write(block)
                    checksum.update(block)
                    corpus_hash.update(block)
                    position += len(block)
                if position == size:
                    break
        except requests.RequestException:
            if position == size:
                break
            if attempt == 9:
                raise RuntimeError(f"Unable to resume public archive part {name} from byte {position}") from None
        time.sleep(min(5 + attempt * 4, 40))
    if position != size or checksum.hexdigest() != entry["sha256"]:
        raise ValueError(f"The complete local stream for {name} differs from the frozen part")
    return position


def scan(tmp, out, targets_pin):
    from hashlib import sha256
    import resource
    import shutil
    import subprocess
    import sys
    import time
    import requests

    source = mounted(TARGETS, "los_e180_targets_seal.json")
    sealed = checked(source, targets_pin)
    query_file = source.with_name("los_e180_targets.txt")
    mapping = checked(source.with_name("los_e180_targets_map.json"), sealed["mapping_sha256"])
    if (sealed["status"] != "sealed" or sealed["cases"] != 57 or sealed["corpus_sha256"] != CORPUS_SHA
            or digest(query_file) != sealed["targets_sha256"] or len(mapping["rows"]) != sealed["serializations"]):
        raise ValueError("Published catalog membership target freeze differs")
    binary = tmp / "los_membership_scan"
    subprocess.run(["c++", "-O3", "-std=c++17", str(tmp/"los_membership_scan.cpp"), "-o", str(binary)], check=True, timeout=180)
    if shutil.which("zstd"):
        decoder = ["zstd", "-d", "-c", "--long=31"]
    else:
        decoder = [sys.executable, "-c", "import shutil,sys,zstandard; "
                   "r=zstandard.ZstdDecompressor(max_window_size=2147483648).stream_reader(sys.stdin.buffer); "
                   "shutil.copyfileobj(r,sys.stdout.buffer,1024*1024)"]
    started = time.monotonic()
    count = 0
    corpus = sha256()
    with (tmp / "los_zstd.err").open("wb+") as errors, requests.Session() as client:
        with subprocess.Popen(decoder,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=errors) as decompress:
            with subprocess.Popen([str(binary),str(query_file)],stdin=decompress.stdout,stdout=subprocess.PIPE,text=True) as matching:
                decompress.stdout.close()
                try:
                    for name, part in sorted(PARTS.items()):
                        count += send_part(client, name, part, decompress.stdin, corpus)
                        print(f"Verified compressed part {name}, cumulative bytes {count}",flush=True)
                finally:
                    decompress.stdin.close()
                output = matching.communicate(timeout=600)[0].splitlines()
                decode_status = decompress.wait(timeout=600)
                if matching.returncode or decode_status:
                    errors.seek(0)
                    raise RuntimeError("Full catalog stream did not decode to completion: " + errors.read().decode(errors="replace")[-700:])
    if not output or output[-1].split("\t")[0] != "stream" or corpus.hexdigest() != CORPUS_SHA:
        raise ValueError("No verified full-corpus count or compressed SHA-256")
    _, records, raw_bytes = output[-1].split("\t")
    if int(records) != CORPUS_ROWS or count != sum(p["bytes"] for p in PARTS.values()):
        raise ValueError("Decoded full corpus does not match the published record count")
    matched_indices = []
    for line in output[:-1]:
        tag, raw_index = line.split("\t")
        index = int(raw_index)
        if tag != "hit" or not 0 <= index < len(mapping["rows"]):
            raise ValueError("Invalid native matching output")
        matched_indices.append(index)
    if len(set(matched_indices)) != len(matched_indices):
        raise ValueError("The deduplicated catalog repeated a target")
    hits = [r for i in matched_indices for r in mapping["rows"][i]]
    ids = {r["molecule_id"] for r in hits}
    stock = {mid for mid, r in mapping["stock_ranks"].items() if r}
    result = dict(status="audited", cases=57, rows=int(records), decoded_bytes=int(raw_bytes), compressed_bytes=count,
                  corpus_sha256=CORPUS_SHA, revision=REVISION, targets_seal_sha256=targets_pin, target_serializations=sealed["serializations"],
                  exact_serializations=len(matched_indices), exact_structure_witnesses=len(ids), new_vs_stock=len(ids-stock),
                  witnesses_by_input_form={form:len({r["molecule_id"] for r in hits if form in r["forms"]})
                                           for form in ("published","rdkit_isomeric","without_stereo")},
                  original_stock_hits=len(stock), combined_exact_witnesses=len(ids|stock), matched_query_ids=sorted(ids),
                  elapsed_seconds=time.monotonic()-started, subprocess_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  scope="Exact line containment is positive evidence of physical availability. Negative results are limited to the targeted author-canonical serializations. This E18057 reference-only retrospective audit measures no prediction ranking or leaderboard score.",
                  attribution=ATTRIBUTION)
    emit(out / "los_e180_membership_result.json", result)
    print(json.dumps(result), flush=True)


def build(args):
    import sys
    sys.path.insert(0,str(HERE))
    from real_trace_build import functions

    common = run_path(str(HERE.parent/"virtual_np/build.py"))
    refs = ROOT/"data/references"
    source = json.loads((refs/"075-e180-open-structure-catalogs-2026-11-28.json").read_bytes())["lots_of_smiles"]
    e180 = json.loads((refs/"075-0511-e18057-confirmation-2026-11-28.json").read_bytes())
    if (source["mirror_revision"] != REVISION or source["compressed_sha256"] != CORPUS_SHA
            or source["license"] != "CC BY 4.0" or source["rows"] != CORPUS_ROWS):
        raise ValueError("Independent release metadata differs from the pinned experiment")
    parts = {r["file"]:{"bytes":r["bytes"],"sha256":r["sha256"]} for r in source["parts"]}
    defs = dict(REPOSITORY=REPOSITORY,REVISION=REVISION,CORPUS_SHA=CORPUS_SHA,CORPUS_ROWS=CORPUS_ROWS,CANON_REVISION=CANON_REVISION,
                TARGETS=TARGETS,LABELS=LABELS,STOCK=STOCK,PARTS=parts,ATTRIBUTION=source["attribution"])
    helper = functions(HERE.parent/"formula_fiddle/catalog_prior.py",["checked","digest","emit","mounted"])
    online = args.stage == "scan"
    if online:
        slug = NAME
        deps = [f"{OWNER}/{TARGETS}/{args.version}"]
        wheels = []
        files = {"los_membership_scan.cpp":(HERE/"los_membership_scan.cpp").read_bytes()}
        bootstrap = ""
        methods = (send_part,scan)
        call = f"scan(tmp,out,{args.pin!r})"
    else:
        if args.binary is None or not args.binary_ref:
            raise ValueError("Use the author's sealed canonicalizer binary")
        slug = TARGETS
        deps = [args.binary_ref,e180["selection"],e180["gpu"]["ref"]]
        wheels = [common["WHEEL"]]
        files = {"c39_request_cache.py":(HERE.parent/"virtual_np/c39_request_cache.py").read_bytes()}
        bootstrap = common["METRIC_BOOTSTRAP"]
        methods = (targets,)
        scope = args.binary_ref.split("/")[1]
        stock_pin = e180["gpu"]["seal_sha256"]
        call = f"targets(tmp,out,{scope!r},{args.binary!r},{args.pin!r},{args.binary_action!r},{e180['labels_sha256']!r},{stock_pin!r})"
    bundles = {k:common["pack"](raw) for k,raw in files.items()}
    constants = "\n".join(f"{k}={v!r}" for k,v in defs.items())
    body = "\n".join(map(getsource,methods))
    source = f"""import base64,json,subprocess,sys,tempfile,zlib
from hashlib import sha256
from pathlib import Path
inputs=Path('/kaggle/input');out=Path('/kaggle/working')
{bootstrap}
{constants}
{helper}
{body}
with tempfile.TemporaryDirectory(prefix='los-membership-') as directory:
    tmp=Path(directory)
    for name,(blob,pin) in {bundles!r}.items():
        raw=zlib.decompress(base64.b64decode(blob))
        if sha256(raw).hexdigest()!=pin:raise ValueError(name)
        (tmp/name).write_bytes(raw)
    sys.path.insert(0,directory)
    {call}
"""
    compile(source,slug,"exec")
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"run.py").write_text(source)
    metadata = dict(id=f"{OWNER}/{slug}",title=slug,code_file="run.py",language="python",kernel_type="script",
                    is_private=True,enable_gpu=False,enable_internet=online,docker_image=common["IMAGE"],
                    competition_sources=[],dataset_sources=wheels,kernel_sources=deps)
    (args.out/"kernel-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("targets","scan"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pin",required=True)
    parser.add_argument("--binary-ref")
    parser.add_argument("--binary")
    parser.add_argument("--binary-action", choices=("canonicalize",))
    parser.add_argument("--version",type=int,default=1)
    args = parser.parse_args()
    if len(args.pin)!=64:
        parser.error("Pin the compiled author binary or the completed retrospective target seal")
    build(args)
