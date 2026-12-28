"""Parallel, resumable, SHA-256-verified model download from ModelScope.

Used because huggingface.co serves ~1 MB/s per connection to the lab nodes, while
ModelScope serves ~10 MB/s per connection (measured 2026-12-10 on asus04).

Usage (on a GPU node, with any Python 3.10):
    python fetch_modelscope_model.py Qwen/Qwen3-30B-A3B /home/lhy/models/qwen3-30b-a3b --workers 8
    python fetch_modelscope_model.py LLM-Research/Meta-Llama-3.1-8B-Instruct /home/lhy/models/llama-3.1-8b-instruct \
        --exclude original/   (16 GB consolidated .pth not needed by vLLM)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
import urllib.request

API = "https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision={rev}&Recursive=true"
FILE = "https://www.modelscope.cn/models/{repo}/resolve/{rev}/{path}"
CHUNK = 8 << 20


def list_files(repo: str, rev: str) -> list[dict]:
    with urllib.request.urlopen(API.format(repo=repo, rev=rev), timeout=60) as r:
        data = json.load(r)
    return [f for f in data["Data"]["Files"] if f.get("Type", "blob") != "tree"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def fetch(repo: str, rev: str, meta: dict, out: str) -> str:
    rel = meta["Path"]
    dst = os.path.join(out, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    want = meta.get("Sha256")
    if os.path.exists(dst) and (not want or sha256(dst) == want):
        return f"skip {rel}"
    part = dst + ".part"
    for attempt in range(5):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(FILE.format(repo=repo, rev=rev, path=rel))
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:
                    f.truncate(0)
                while b := r.read(CHUNK):
                    f.write(b)
            break
        except Exception as exc:  # network hiccup: resume from .part
            print(f"retry {rel} ({exc})", flush=True)
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"failed {rel}")
    if want and sha256(part) != want:
        os.remove(part)
        raise RuntimeError(f"sha256 mismatch {rel}")
    os.replace(part, dst)
    return f"ok {rel} {meta.get('Size', 0) / 1e9:.2f} GB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("out")
    ap.add_argument("--rev", default="master")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--exclude", action="append", default=[], help="path prefix to skip (repeatable)")
    a = ap.parse_args()
    files = [f for f in list_files(a.repo, a.rev) if not any(f["Path"].startswith(x) for x in a.exclude)]
    total = sum(f.get("Size", 0) for f in files)
    print(f"{len(files)} files, {total / 1e9:.1f} GB", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, a.repo, a.rev, f, a.out) for f in sorted(files, key=lambda f: -f.get("Size", 0))]
        for fu in cf.as_completed(futs):
            print(fu.result(), f"[{time.time() - t0:.0f}s]", flush=True)
    print("DONE all files verified", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
