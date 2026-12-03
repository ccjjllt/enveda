"""Inspect Kaggle metadata, file listings, public code links, and account access via kagglesdk (read-only)."""
from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

import requests

socket.setdefaulttimeout(15)
_orig_request = requests.Session.request


def _timeout_request(self, method, url, **kwargs):
    kwargs.setdefault("timeout", 20)
    return _orig_request(self, method, url, **kwargs)


requests.Session.request = _timeout_request

from kagglesdk import KaggleClient
from kagglesdk.datasets.types import dataset_api_service as ds_types
from kagglesdk.kernels.types import kernels_api_service as kr_types

DATASETS = [
    ("sergiomalv", "casmi-open-msms-spectra"),
    ("ahmedberatozer", "casmi26-mist-msg-v1"),
    ("danieludekwe", "jestr-massspecgym-weights"),
    ("asifmuddin", "frigid-checkpoints-casmi2026"),
    ("xjoannax88", "casmi-coconut-candidates"),
    ("qwertykeypadapple", "casmi26-lotus-candidates"),
    ("sergiomalv", "casmi-chebi-lmsd-structures"),
    ("dmitriigluzdov", "casmi26-pubchem-popularity-prior"),
    ("dmitriigluzdov", "casmi26-attributed-v4g-reproduction-assets"),
    ("aryanawasthiteykik", "casmi26-e180-not-in-train"),
    ("samartalwar", "casmi-2026-spectral-library-massbankharmonized"),
    ("taeyangg4", "casmi26-extlib-gnps-full"),
]

EXTRA_DATASETS = [
    ("jiyujia", "enveda-075-5panel-postpipe-blind-bridge"),
    ("ccjjllt", "enveda-075-v90-bench-weights"),
    ("metric", "rdkit-2026-3-3-wheel"),
    ("sanpier", "casmi-spectrum-model-v1"),
    ("ishankarnick", "casmi-scorer-x1full"),
    ("ahmedberatozer", "casmi26-glacier"),
    ("ahmedberatozer", "casmi26-iceberg"),
    ("dmitriigluzdov", "casmi26-natural-product-knowledge-table"),
    ("kvswim", "frigidckpts-casmi26"),
]

KERNELS = [
    ("zhuating", "enveda-075-e180121-v80-source-held"),
    ("ccjjllt", "enveda-075-e18096-v80-source-held"),
    ("qingyu1232", "enveda-075-pluskal-v80-source-held"),
    ("jiyujia", "enveda-075-riken-pc-guard-v80-archive"),
    ("ccjjllt", "enveda-075-0511-mb110-native-top5"),
    ("qingyu1232", "enveda-075-scorer-v90-benchmark"),
    ("qingyu1232", "enveda-075-mb110-c34-normalized-reservoir"),
    ("jiyujia", "enveda-075-native-head-training-roster-labels"),
    ("jiyujia", "enveda-075-riken-pc-guard-blind-score"),
    ("jiyujia", "enveda-075b-external-massbank-202611"),
    ("popwenman", "casmi26-scorer-train-v80"),
]


def inspect_dataset(client: KaggleClient, owner: str, slug: str, find_kernels: bool = True) -> dict:
    try:
        req = ds_types.ApiGetDatasetRequest()
        req.owner_slug = owner
        req.dataset_slug = slug
        r = client.datasets.dataset_api_client.get_dataset(req)

        freq = ds_types.ApiListDatasetFilesRequest()
        freq.owner_slug = owner
        freq.dataset_slug = slug
        freq.page_size = 50
        fl = client.datasets.dataset_api_client.list_dataset_files(freq)
        files = [
            {
                "name": getattr(f, "name", None),
                "bytes": getattr(f, "total_bytes", None),
                "description": getattr(f, "description", None),
            }
            for f in (getattr(fl, "dataset_files", None) or [])
        ]
        ref_kernels = []
        if find_kernels:
            try:
                kreq = kr_types.ApiListKernelsRequest()
                kreq.dataset = f"{owner}/{slug}"
                kreq.page_size = 10
                kres = client.kernels.kernels_api_client.list_kernels(kreq)
                ref_kernels = [
                    {
                        "ref": getattr(k, "ref", None),
                        "title": getattr(k, "title", None),
                        "author": getattr(k, "author", None),
                        "votes": getattr(k, "total_votes", None),
                    }
                    for k in (getattr(kres, "kernels", None) or [])
                ]
            except Exception as ke:
                ref_kernels = [{"error": str(ke)}]
        return {
            "ok": True,
            "title": getattr(r, "title", None),
            "subtitle": getattr(r, "subtitle", None),
            "license": getattr(r, "license_name", None),
            "total_bytes": getattr(r, "total_bytes", None),
            "current_version": getattr(r, "current_version_number", None),
            "last_updated": str(getattr(r, "last_updated", None)),
            "creator_name": getattr(r, "creator_name", None),
            "description": getattr(r, "description", None),
            "files": files,
            "referencing_kernels": ref_kernels,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def inspect_kernel(client: KaggleClient, owner: str, slug: str) -> dict:
    try:
        req = kr_types.ApiGetKernelRequest()
        req.user_name = owner
        req.kernel_slug = slug
        k = client.kernels.kernels_api_client.get_kernel(req)
        meta = getattr(k, "metadata", None)
        oreq = kr_types.ApiListKernelSessionOutputRequest()
        oreq.user_name = owner
        oreq.kernel_slug = slug
        oreq.page_size = 50
        try:
            ores = client.kernels.kernels_api_client.list_kernel_session_output(oreq)
            out_files = [
                {"file_name": getattr(f, "file_name", None), "has_url": bool(getattr(f, "url", None))}
                for f in (getattr(ores, "files", None) or [])
            ]
        except Exception as oe:
            out_files = [{"error": str(oe)}]
        return {
            "ok": True,
            "title": getattr(meta, "title", None) if meta else None,
            "current_version": getattr(meta, "current_version_number", None) if meta else None,
            "is_private": getattr(meta, "is_private", None) if meta else None,
            "dataset_data_sources": list(getattr(meta, "dataset_data_sources", None) or []) if meta else [],
            "kernel_data_sources": list(getattr(meta, "kernel_data_sources", None) or []) if meta else [],
            "output_files": out_files,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def main():
    out_path = Path(sys.argv[1])
    client = KaggleClient()
    out = {"datasets": {}, "extra_datasets": {}, "kernels": {}, "search_kernels": {}, "owner_datasets": {}}

    for owner, slug in DATASETS:
        print(f"dataset {owner}/{slug}...", flush=True)
        out["datasets"][f"{owner}/{slug}"] = inspect_dataset(client, owner, slug, find_kernels=True)

    for owner, slug in EXTRA_DATASETS:
        print(f"extra {owner}/{slug}...", flush=True)
        out["extra_datasets"][f"{owner}/{slug}"] = inspect_dataset(client, owner, slug, find_kernels=False)

    for owner, slug in KERNELS:
        print(f"kernel {owner}/{slug}...", flush=True)
        out["kernels"][f"{owner}/{slug}"] = inspect_kernel(client, owner, slug)

    for q in ["mist-msg", "jestr", "frigid", "open-msms", "coconut", "chebi-lmsd"]:
        print(f"search {q}...", flush=True)
        try:
            req = kr_types.ApiListKernelsRequest()
            req.search = q
            req.competition = "enveda-CASMI26-molecule-id-mass-spectra"
            req.page_size = 10
            res = client.kernels.kernels_api_client.list_kernels(req)
            out["search_kernels"][q] = [
                {
                    "ref": getattr(item, "ref", None),
                    "title": getattr(item, "title", None),
                    "author": getattr(item, "author", None),
                    "last_run_time": str(getattr(item, "last_run_time", None)),
                    "total_votes": getattr(item, "total_votes", None),
                }
                for item in (getattr(res, "kernels", None) or [])
            ]
        except Exception as e:
            out["search_kernels"][q] = {"error": str(e)}

    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"WROTE {out_path} ({out_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
