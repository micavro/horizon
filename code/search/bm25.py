"""Pure-Python BM25 (Okapi, k1=0.9, b=0.4 as in Pyserini/Search-R1 defaults) over a JSONL corpus.

Corpus line: {"id": str, "title": str, "text": str}. Only the title and the first `index_words` words are
indexed (keeps the build to a few minutes for ~150k Wikipedia articles); full text is kept for /fetch.
"""
from __future__ import annotations

import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an and are as at be by for from has he in is it its of on or that the to was were will with "
                 "this which who what when where how why did does do his her their they them than then there".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25Index:
    def __init__(self, k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        self.doc_ids: list[str] = []
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0

    def build(self, docs, index_words: int = 1000) -> 'BM25Index':
        for i, d in enumerate(docs):
            words = tokenize(d['title'] + ' ' + ' '.join(d['text'].split()[:index_words]))
            self.doc_ids.append(d['id'])
            self.doc_len.append(len(words))
            for term, tf in Counter(words).items():
                self.postings[term].append((i, tf))
        n = len(self.doc_len)
        self.avgdl = sum(self.doc_len) / max(1, n)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self.postings = dict(self.postings)
        return self

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc, tf in plist:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc] / self.avgdl)
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + norm)
        best = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(self.doc_ids[d], s) for d, s in best]

    def save(self, path: str | Path) -> None:
        with open(path, 'wb') as f:
            pickle.dump(self.__dict__, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> 'BM25Index':
        obj = cls()
        with open(path, 'rb') as f:
            obj.__dict__.update(pickle.load(f))
        return obj


def read_jsonl(path: str | Path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


if __name__ == '__main__':
    import argparse
    import time
    ap = argparse.ArgumentParser(description='Build a BM25 index from a corpus JSONL.')
    ap.add_argument('corpus')
    ap.add_argument('out')
    ap.add_argument('--index-words', type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()
    idx = BM25Index().build(read_jsonl(a.corpus), a.index_words)
    idx.save(a.out)
    print(json.dumps({'docs': len(idx.doc_ids), 'terms': len(idx.postings), 'avgdl': round(idx.avgdl, 1),
                      'seconds': round(time.time() - t0, 1)}))
