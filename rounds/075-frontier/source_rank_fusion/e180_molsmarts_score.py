"""Bind the MOLSMARTS blind archive to the existing measured-window scorer."""

import argparse
import ast
from inspect import getsource
import json
from pathlib import Path
import re
from runpy import run_path

from e180_molsmarts_windows import ARCHIVE_ETAG, ARCHIVE_SHA256, MEMBER, MEMBER_PACKED_BYTES, SLUG as CANDIDATES
from e180_savi_score import LABELS, LABEL_SHA, QUERY_SHA, STOCK, STOCK_SHA, VIEWS, grade, mounted


HERE = Path(__file__).resolve().parent
SLUG = "enveda-075-e18057-molsmarts-score"


def build(out, seal, candidates, code_sha, version):
    if not all(re.fullmatch(r"[a-f0-9]{64}", value) for value in (seal, candidates, code_sha)):
        raise ValueError("Use the exact observed anonymous artifact pins")
    cfg = run_path(str(HERE.parent/"virtual_np/build.py"))
    src = (HERE.parent/"final_slots/audit.py").read_text()
    node, = (n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "identity")
    fn = "\n".join(src.splitlines()[node.decorator_list[0].lineno-1:node.end_lineno])
    identity = ("from collections import Counter\nfrom functools import lru_cache\nfrom rdkit import Chem\n"
                "from rdkit.Chem.MolStandardize import rdMolStandardize\n"
                "TAUTOMER=rdMolStandardize.TautomerEnumerator()\n" + fn + "\n")
    original = getsource(grade).replace("savi", "molsmarts").replace("SAVI", "MOLSMARTS")
    previous = ('or molsmarts_seal["source_stats"]["source_bytes_read"] != 7450486016\n'
                '            or molsmarts_seal["source_stats"]["sdf_records"] != 2955416')
    if original.count(previous) != 1:
        raise ValueError("Original source-completeness predicate changed")
    archive_binding = ('or molsmarts_seal["archive_registry_sha256"] != ARCHIVE_SHA256\n'
                       '            or molsmarts_seal["author_member"] != MEMBER\n'
                       '            or molsmarts_seal["archive_etag"] != ARCHIVE_ETAG\n'
                       '            or molsmarts_seal["member"]["compressed_bytes"] != MEMBER_PACKED_BYTES\n'
                       '            or not 0 < molsmarts_seal["source_stats"]["rows"]')
    scorer = original.replace(previous, archive_binding)
    values = dict(MOLSMARTS=CANDIDATES, STOCK=STOCK, LABELS=LABELS, QUERY_SHA=QUERY_SHA,
                  STOCK_SHA=STOCK_SHA, LABEL_SHA=LABEL_SHA, VIEWS=VIEWS, MOLSMARTS_CODE_SHA=code_sha,
                  ARCHIVE_SHA256=ARCHIVE_SHA256, MEMBER=MEMBER.decode(), ARCHIVE_ETAG=ARCHIVE_ETAG,
                  MEMBER_PACKED_BYTES=MEMBER_PACKED_BYTES)
    code = ("import csv,gzip,json,subprocess,sys,tempfile\nfrom hashlib import sha256\n"
            "from pathlib import Path\nfrom statistics import median\ninputs=Path('/kaggle/input')\n"
            +cfg["METRIC_BOOTSTRAP"]+"\n"
            +"\n".join(f"{k}={v!r}" for k,v in values.items())+"\n"
            +getsource(mounted)+"\n"+scorer+"\n"
            +"with tempfile.TemporaryDirectory() as tmp:\n"
            +f"    Path(tmp,'official_identity.py').write_text({identity!r})\n"
            +f"    sys.path.insert(0,tmp)\n    grade({seal!r},{candidates!r})\n")
    compile(identity, "official_identity.py", "exec")
    compile(code, SLUG, "exec")
    out.mkdir(parents=True, exist_ok=True)
    (out/"run.py").write_text(code)
    metadata = dict(id="jiyujia/"+SLUG,title=SLUG,language="python",kernel_type="script",code_file="run.py",
                    is_private=True,enable_internet=False,enable_gpu=False,docker_image=cfg["IMAGE"],
                    dataset_sources=[cfg["WHEEL"]+"/1"],competition_sources=[],
                    kernel_sources=[f"jiyujia/{CANDIDATES}/{version}",f"jiyujia/{STOCK}/1",f"jiyujia/{LABELS}/2"])
    (out/"kernel-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seal",required=True)
    parser.add_argument("--candidates",required=True)
    parser.add_argument("--code-sha",required=True)
    parser.add_argument("--version",type=int,required=True)
    build(**vars(parser.parse_args()))
