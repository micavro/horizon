"""Local retrieval server (Search-R1 / HotpotQA style) with deterministic empirical-CDF latency injection.

  POST /search {"query", "k"=5, "program_id", "node_id", "inject"=true}
       -> {"results": [{"doc_id","title","snippet"}], "injected_s", "compute_s"}
  POST /fetch  {"doc_ids": [...], "max_words"=24000, "program_id", "node_id", "inject"=true}
       -> {"text", "words", "injected_s"}   (full documents: brand-new, uncacheable observations)
  GET  /health

Run (GPU host, vLLM venv has fastapi/uvicorn):
  python retrieval_server.py --corpus corpus.jsonl --index bm25.pkl --latency latency_cdfs.json --port 8300
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bm25 import BM25Index, read_jsonl  # noqa: E402
from latency import LatencyModel  # noqa: E402


class SearchReq(BaseModel):
    query: str
    k: int = 5
    program_id: str = ''
    node_id: str = ''
    inject: bool = True


class FetchReq(BaseModel):
    doc_ids: list[str]
    max_words: int = 24000
    program_id: str = ''
    node_id: str = ''
    inject: bool = True


def make_app(corpus: str, index: str, latency: str, seed: int, scale: float, snippet_words: int) -> FastAPI:
    app = FastAPI()
    docs = {d['id']: (d['title'], d['text']) for d in read_jsonl(corpus)}
    idx = BM25Index.load(index)
    lat = LatencyModel.load(latency, seed=seed, scale=scale)

    @app.get('/health')
    def health():
        return {'ok': True, 'docs': len(docs)}

    @app.post('/search')
    async def search(r: SearchReq):
        t0 = time.perf_counter()
        hits = idx.search(r.query, r.k)
        res = [{'doc_id': d, 'title': docs[d][0], 'snippet': ' '.join(docs[d][1].split()[:snippet_words])}
               for d, _ in hits]
        compute = time.perf_counter() - t0
        delay = lat.sample('search', r.program_id, r.node_id) if r.inject else 0.0
        await asyncio.sleep(max(0.0, delay - compute))
        return {'results': res, 'injected_s': delay, 'compute_s': compute}

    @app.post('/fetch')
    async def fetch(r: FetchReq):
        words: list[str] = []
        for d in r.doc_ids:
            if d in docs and len(words) < r.max_words:
                title, text = docs[d]
                words += ['#', *title.split(), '\n', *text.split()]
        words = words[:r.max_words]
        delay = lat.sample('fetch', r.program_id, r.node_id) if r.inject else 0.0
        await asyncio.sleep(delay)
        return {'text': ' '.join(words), 'words': len(words), 'injected_s': delay}

    return app


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--latency', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--latency-scale', type=float, default=1.0)
    ap.add_argument('--snippet-words', type=int, default=120)
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8300)
    a = ap.parse_args()
    uvicorn.run(make_app(a.corpus, a.index, a.latency, a.seed, a.latency_scale, a.snippet_words),
                host=a.host, port=a.port, log_level='warning')
