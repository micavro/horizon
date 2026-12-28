"""Build the local corpus and question set for the branching workloads (run on a GPU host; needs pyarrow).

Inputs (downloaded once, see README):
  wiki-en-00000.parquet               wikimedia/wikipedia 20231101.en shard 0 (long articles: fetch observations)
  hotpot-distractor-validation.parquet hotpotqa/hotpot_qa distractor validation (multi-hop questions + gold answers)
Outputs:
  corpus.jsonl     {"id","title","text","source"}: all Wikipedia-shard articles plus every HotpotQA context
                   paragraph (as its own document), so supporting facts are always retrievable
  questions.jsonl  {"qid","question","answer","type","level","supporting_titles"}
"""
from __future__ import annotations

import argparse
import json

import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--wiki', required=True)
    ap.add_argument('--hotpot', required=True)
    ap.add_argument('--out-corpus', required=True)
    ap.add_argument('--out-questions', required=True)
    ap.add_argument('--max-wiki', type=int, default=0, help='0 = all articles in the shard')
    a = ap.parse_args()
    n_wiki = n_hp = 0
    seen_titles = set()
    with open(a.out_corpus, 'w', encoding='utf-8') as out:
        table = pq.read_table(a.wiki, columns=['id', 'title', 'text'])
        for row in table.to_pylist():
            if a.max_wiki and n_wiki >= a.max_wiki:
                break
            if len(row['text']) < 200:
                continue
            out.write(json.dumps({'id': 'w' + row['id'], 'title': row['title'], 'text': row['text'],
                                  'source': 'wikipedia-20231101-shard0'}, ensure_ascii=False) + '\n')
            n_wiki += 1
        hp = pq.read_table(a.hotpot).to_pylist()
        with open(a.out_questions, 'w', encoding='utf-8') as qf:
            for q in hp:
                ctx = q['context']
                for title, sents in zip(ctx['title'], ctx['sentences']):
                    if title in seen_titles:
                        continue
                    seen_titles.add(title)
                    out.write(json.dumps({'id': 'h' + str(len(seen_titles)), 'title': title, 'text': ''.join(sents),
                                          'source': 'hotpotqa-context'}, ensure_ascii=False) + '\n')
                    n_hp += 1
                qf.write(json.dumps({'qid': q['id'], 'question': q['question'], 'answer': q['answer'],
                                     'type': q['type'], 'level': q['level'],
                                     'supporting_titles': sorted(set(q['supporting_facts']['title']))},
                                    ensure_ascii=False) + '\n')
    print(json.dumps({'wikipedia_articles': n_wiki, 'hotpot_paragraph_docs': n_hp, 'questions': len(hp)}))


if __name__ == '__main__':
    main()
