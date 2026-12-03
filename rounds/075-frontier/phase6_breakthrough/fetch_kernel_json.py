"""Selectively download small JSON outputs and logs from finished Kaggle kernels via kagglesdk."""
from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

import requests

socket.setdefaulttimeout(20)
_orig = requests.Session.request
def _req_with_timeout(self, *args, **kw):
    kw.setdefault("timeout", 30)
    return _orig(self, *args, **kw)
requests.Session.request = _req_with_timeout

from kagglesdk import KaggleClient
from kagglesdk.kernels.types import kernels_api_service as ks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--owner", required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--token-file", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ext", default=".json")
    a = p.parse_args()

    os.environ["KAGGLE_API_TOKEN"] = Path(a.token_file).read_text().strip()
    c = KaggleClient()
    sreq = ks.ApiGetKernelSessionStatusRequest()
    sreq.user_name = a.owner
    sreq.kernel_slug = a.slug
    st = c.kernels.kernels_api_client.get_kernel_session_status(sreq)
    print("STATUS:", getattr(st, "status", st), getattr(st, "failure_message", ""), flush=True)

    oreq = ks.ApiListKernelSessionOutputRequest()
    oreq.user_name = a.owner
    oreq.kernel_slug = a.slug
    oreq.page_size = 50
    ores = c.kernels.kernels_api_client.list_kernel_session_output(oreq)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    log_txt = getattr(ores, "log", "") or ""
    if log_txt:
        (a.out_dir / f"{a.slug}.log").write_text(log_txt)
        print("LOG_TAIL:\n" + log_txt[-2000:], flush=True)
    for f in (ores.files or []):
        fn = getattr(f, "file_name", "")
        url = getattr(f, "url", "")
        print("FILE:", fn, "has_url:", bool(url), flush=True)
        if url and (not a.ext or fn.endswith(a.ext)):
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            dest = a.out_dir / Path(fn).name
            dest.write_bytes(r.content)
            print("DOWNLOADED:", dest, len(r.content), "bytes", flush=True)


if __name__ == "__main__":
    main()
