"""Live branching agent programs (record full DAGs while serving on a real vLLM endpoint).

deep_research  planner -> fork(3-8 researchers, each 1-4 rounds of: short query decode -> search -> short read
               decision -> fetch full documents (uncacheable 4k-32k-token observation) -> notes) -> AND-join
               synthesizer
tree_search    LATS-style: per depth, N parallel candidates (query -> search -> fetch -> propose answer) ->
               deterministic verifier (gold-answer F1, latency from the 'verify' CDF) -> OR-join: first PASS
               collapses the tree (in-flight siblings cancelled); all FAIL -> reflection -> retry at next depth
tool_caller    serial: 6-12 steps of short JSON action decode -> small search observation (mixed workload)
ingest         serial: 3-5 steps of fetch long documents (8k-32k tokens, uncacheable) -> summary (mixed workload)

All prompts are built by appending to the parent's message list, so each LLM node's prompt has `prefix_of` = its
predecessor on the branch (siblings share the planner prefix).
"""
from __future__ import annotations

import asyncio
import random
import re
import string
from collections import Counter

from clients import parse_json

SYS = 'You are a careful research agent. Follow the requested JSON format exactly.'


def f1(pred: str, gold: str) -> float:
    norm = lambda s: [w for w in re.sub(f'[{re.escape(string.punctuation)}]', ' ', s.lower()).split()
                      if w not in ('a', 'an', 'the')]
    p, g = norm(pred), norm(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return float(p == g)
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def cfg_k(rec, key, default):
    """Per-program fetch knobs (set by run_workload from CONFIGS[workload]); defaults keep recorded behaviour."""
    return getattr(rec, 'cfg', {}).get(key, default)


def locked(rec) -> bool:
    """--lock-trajectory: the DAG shape (rounds, steps, fork width) and the retrieved documents are fixed by the seed;
    the LLM still generates every call live (its text stays in the context), but its stop decisions, search queries
    and read choices no longer change WHAT the program does. Removes run-to-run workload drift."""
    return bool(getattr(rec, 'cfg', {}).get('locked'))


def locked_docs(rec, results, n, key) -> list:
    """Seeded choice and ORDER of n documents from the candidate pool (stable across runs for the same
    program/branch/round). fetch truncates at the word budget, so the order decides which documents' text is read;
    the pool is the same search_k results the unlocked agent sees (a larger pool would grow the search-results text
    that stays in the branch context and overflow the 40,960-token window by round 3)."""
    pool = [r['doc_id'] for r in results]
    rng = random.Random(f'{rec.program_id}|{key}')
    return rng.sample(pool, min(n, len(pool)))


async def _cancel_and_drain(tasks):
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def gather_or_cancel(*coros):
    """Return results in branch order. Drain siblings before the caller records a failed DAG."""
    tasks = [asyncio.create_task(coro) for coro in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:  # includes cancellation of the parent or a branch
        await _cancel_and_drain(tasks)
        raise


async def _read_round(llm, search, rec, msgs, parent, branch, group, query, obs_words, prefix_of, lock_key=None):
    """search -> read decision -> fetch -> notes. Returns (msgs, last_node, notes_json)."""
    if lock_key is not None:      # deterministic retrieval: original question; seeded selection/order below
        query = rec.question
    results, text, s_node = await search.search(rec, query, [parent['node_id']], k=cfg_k(rec, 'search_k', 5),
                                                 branch=branch, group=group)
    msgs = msgs + [{'role': 'user', 'content': f'Search results:\n{text}\n\nReply JSON {{"read": [up to 3 doc ids]}}.'}]
    out, d_node = await llm.chat(rec, msgs, 48, [s_node['node_id']], prefix_of=prefix_of, branch=branch, group=group,
                                 json_mode=True)
    pj = parse_json(out, {})
    read = pj.get('read') if isinstance(pj, dict) else None
    ids = [i for i in read if isinstance(i, str)] if isinstance(read, list) else []
    ids = (ids + [r['doc_id'] for r in results if r['doc_id'] not in ids])[:cfg_k(rec, 'fetch_docs', 8)]  # top up to reach obs_words
    if lock_key is not None:
        ids = locked_docs(rec, results, cfg_k(rec, 'fetch_docs', 8), lock_key)
    doc, f_node = await search.fetch(rec, ids, [d_node['node_id']], obs_words, branch=branch, group=group)
    msgs = msgs + [{'role': 'assistant', 'content': out},
                   {'role': 'user', 'content': f'Documents:\n{doc}\n\nWrite notes (at most 150 words) for the '
                                               'sub-question, then JSON {"next_query": str} or {"done": true}.'}]
    notes, n_node = await llm.chat(rec, msgs, 256, [f_node['node_id']], prefix_of=d_node['node_id'], branch=branch,
                                   group=group)
    msgs = msgs + [{'role': 'assistant', 'content': notes}]
    # Drop the bulky document from the running context afterwards, as deep-research agents do (keeps contexts
    # bounded; the next call re-prefills only the compact history -> realistic, partially-cacheable prefixes).
    compact = msgs[:-2] + [{'role': 'user', 'content': '(documents read; notes follow)'}, msgs[-1]]
    return compact, n_node, parse_json(notes, {})


async def deep_research(q, llm, search, rec, rng: random.Random, cfg):
    base = [{'role': 'system', 'content': SYS},
            {'role': 'user', 'content': f'Question: {q["question"]}\nPlan the research: return JSON '
                                        f'{{"subquestions": [3 to {cfg["max_branches"]} short sub-questions]}}.'}]
    plan, p_node = await llm.chat(rec, base, 300, [], json_mode=True)
    lo, hi = cfg['min_branches'], cfg['max_branches']
    if locked(rec):
        lo = hi = random.Random(f'{rec.program_id}|wave0').randint(lo, hi)
    pj = parse_json(plan, {})
    subs = pj.get('subquestions') if isinstance(pj, dict) else None
    subs = [s for s in subs if isinstance(s, str)][:hi] if isinstance(subs, list) else []
    while len(subs) < lo:
        subs.append(f'{q["question"]} (aspect {len(subs) + 1})')
    base = base + [{'role': 'assistant', 'content': plan}]

    async def researcher(b, sq, group, wbase, parent):
        br = random.Random(f'{rec.program_id}|res|{group}|{b}') if locked(rec) else rng
        rounds = br.randint(*cfg['rounds'])
        obs_words = int(br.uniform(*cfg['obs_words']))
        msgs = wbase + [{'role': 'user', 'content': f'You research only this sub-question: {sq}\n'
                                                    'Reply JSON {"query": "<search query>"}.'}]
        out, last = await llm.chat(rec, msgs, 48, [parent['node_id']], prefix_of=parent['node_id'], branch=b,
                                   group=group, json_mode=True)
        query = (parse_json(out, {}) or {}).get('query', sq) if isinstance(parse_json(out, {}), dict) else sq
        msgs = msgs + [{'role': 'assistant', 'content': out}]
        prev = last['node_id']
        for r in range(rounds):
            msgs, last, nj = await _read_round(llm, search, rec, msgs, last, b, group, str(query), obs_words, prev,
                                               lock_key=(f'{b}.r{r}' if group == 'G0' else f'{group}.{b}.r{r}')
                                               if locked(rec) else None)   # wave 0 keeps the round-4 keys
            prev = last['node_id']
            if locked(rec):                                   # fixed number of rounds per branch
                continue
            if not isinstance(nj, dict) or nj.get('done') or not nj.get('next_query'):
                break
            query = nj['next_query']
        msgs = msgs + [{'role': 'user', 'content': 'Summarize your findings in at most 120 words.'}]
        summary, s_node = await llm.chat(rec, msgs, 200, [last['node_id']], prefix_of=prev, branch=b, group=group)
        return summary, s_node

    # Wave 0 uses the planner's sub-questions. With cfg['waves'] > 1 (class 2 multi-wave), a gap
    # analysis after each AND-join opens a follow-up wave whose width is drawn from cfg['wave_width'] (seeded per
    # program and wave under --lock-trajectory)
    n_waves = (random.Random(f'{rec.program_id}|waves') if locked(rec) else rng).randint(*cfg.get('waves', (1, 1)))
    all_done, wbase, parent_node = [], base, p_node
    for w in range(n_waves):
        group = f'G{w}'
        if w > 0:
            width = (random.Random(f'{rec.program_id}|wave{w}') if locked(rec) else rng).randint(*cfg['wave_width'])
            gmsgs = wbase + [{'role': 'user', 'content': 'Findings so far:\n' + '\n'.join(
                f'- {x}' for x, _ in done) + f'\nList {width} follow-up sub-questions that close the remaining gaps '
                'as JSON {"subquestions": [str]}.'}]
            gap, g_node = await llm.chat(rec, gmsgs, 300, [n['node_id'] for _, n in done], json_mode=True)
            pj = parse_json(gap, {})
            subs = pj.get('subquestions') if isinstance(pj, dict) else None
            subs = [x for x in subs if isinstance(x, str)][:width] if isinstance(subs, list) else []
            while len(subs) < width:
                subs.append(f'{q["question"]} (follow-up {w}.{len(subs) + 1})')
            wbase = gmsgs + [{'role': 'assistant', 'content': gap}]
            parent_node = g_node
        branches = [f'b{i}' for i in range(len(subs))]
        rec.event('fork', group=group, nodes=branches, detail={'width': len(subs), 'wave': w})
        done = await gather_or_cancel(*(researcher(b, sq, group, wbase, parent_node) for b, sq in zip(branches, subs)))
        rec.event('join', group=group, nodes=[n['node_id'] for _, n in done], detail={'type': 'and', 'wave': w})
        all_done.extend(done)
    parents = [n['node_id'] for _, n in done]
    evidence = ''
    if cfg.get('final_doc_words'):
        # evidence-grounded synthesis: re-read the top sources for the ORIGINAL question before writing (a large,
        # final-stage prefill of a program that is otherwise almost finished)
        results, _, s_node = await search.search(rec, q['question'], parents, k=cfg_k(rec, 'search_k', 8))
        s_node['join'] = 'and'                           # the AND-join over all branches moves to this tool node
        doc, f_node = await search.fetch(rec, [r['doc_id'] for r in results], [s_node['node_id']],
                                         int(rng.uniform(*cfg['final_doc_words'])))
        evidence, parents = f'Source documents:\n{doc}\n\n', [f_node['node_id']]
    msgs = base + [{'role': 'user', 'content': evidence + 'Researcher summaries:\n' + '\n'.join(
        f'- {s}' for s, _ in all_done) + f'\nAnswer the original question: {q["question"]}'}]
    answer, a_node = await llm.chat(rec, msgs, 600, parents, prefix_of=p_node['node_id'])
    return answer


async def tree_search(q, llm, search, verifier_latency, rec, rng: random.Random, cfg):
    base = [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': f'Question: {q["question"]}'}]
    root = rec.add_node(node_id=rec.new_id('R'), kind='tool', tool='root', parents=[], start_s=rec.now(),
                        end_s=rec.now())
    parents, reflection = [root['node_id']], ''
    for depth in range(cfg['max_depth']):
        group = f'D{depth}'
        n = (random.Random(f'{rec.program_id}|width.{depth}') if locked(rec) else rng).randint(*cfg['width'])
        branches = [f'{group}c{i}' for i in range(n)]
        rec.event('fork', group=group, nodes=branches, detail={'width': n, 'depth': depth})

        async def candidate(b):
            br = random.Random(f'{rec.program_id}|cand.{b}') if locked(rec) else rng
            obs_words = int(br.uniform(*cfg['obs_words']))
            msgs = base + [{'role': 'user', 'content': f'{reflection}Candidate {b}: propose a search query as JSON '
                                                       '{"query": str}. Explore a different angle than others.'}]
            out, n0 = await llm.chat(rec, msgs, 48, parents, branch=b, group=group, json_mode=True)
            pj = parse_json(out, {})
            query = pj.get('query', q['question']) if isinstance(pj, dict) else q['question']
            msgs = msgs + [{'role': 'assistant', 'content': out}]
            msgs, last, _ = await _read_round(llm, search, rec, msgs, n0, b, group, str(query), obs_words, n0['node_id'],
                                              lock_key=f'{b}' if locked(rec) else None)
            msgs = msgs + [{'role': 'user', 'content': 'Give your final answer as JSON {"answer": "<short answer>"}.'}]
            out, a_node = await llm.chat(rec, msgs, 48, [last['node_id']], prefix_of=last['node_id'], branch=b,
                                         group=group, json_mode=True)
            pj = parse_json(out, {})
            ans = str(pj.get('answer', out)) if isinstance(pj, dict) else out
            v = rec.add_node(node_id=rec.new_id('V'), kind='verify', tool='verify', parents=[a_node['node_id']],
                             branch=b, group=group, start_s=rec.now())
            delay = verifier_latency(rec.program_id, f'verify.{b}' if locked(rec) else v['node_id'])
            await asyncio.sleep(delay)
            if locked(rec):     # seeded verdict: the OR-collapse depth no longer depends on answer quality
                ok = random.Random(f'{rec.program_id}|verdict.{b}').random() < cfg.get('p_pass', 0.2)
            else:
                ok = f1(ans, q['answer']) >= cfg['pass_f1']
            v.update(end_s=rec.now(), injected_s=delay, passed=ok, answer=ans[:200])
            return ok, v

        tasks = {asyncio.ensure_future(candidate(b)): b for b in branches}
        verdicts = []
        winner = None
        pending = set(tasks)
        try:
            while pending and winner is None:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    ok, v = t.result()
                    verdicts.append(v)
                    if ok and winner is None:
                        winner = v
        finally:
            # A second failure may already be in the same completed batch.
            await _cancel_and_drain(tasks)
        if winner is not None:
            for nd in rec.nodes:
                if nd.get('group') == group and nd.get('end_s') is None:
                    nd.update(status='pruned', end_s=rec.now())
            rec.event('collapse', group=group, nodes=[winner['node_id']],
                      detail={'cancelled_branches': [tasks[t] for t in pending], 'depth': depth})
            final = rec.add_node(node_id=rec.new_id('F'), kind='tool', tool='finish', parents=[winner['node_id']],
                                 join=None, start_s=rec.now(), end_s=rec.now())
            return winner.get('answer')
        rec.event('join', group=group, nodes=[v['node_id'] for v in verdicts], detail={'type': 'and', 'all_failed': True})
        msgs = base + [{'role': 'user', 'content': 'All candidate answers were rejected: ' + '; '.join(
            v.get('answer', '') for v in verdicts) + '. Reflect in at most 80 words on what to search next.'}]
        reflection_text, r_node = await llm.chat(rec, msgs, 128, [v['node_id'] for v in verdicts])
        reflection = f'Reflection from failed attempts: {reflection_text}\n'
        parents = [r_node['node_id']]
        rec.event('retry', group=group, nodes=[r_node['node_id']], detail={'next_depth': depth + 1})
    rec.status = 'ok'
    return None


async def tool_caller(q, llm, search, rec, rng: random.Random, cfg):
    msgs = [{'role': 'system', 'content': SYS},
            {'role': 'user', 'content': f'Question: {q["question"]}\nAct step by step. Each turn reply JSON '
                                        '{"search": "<query>"} or {"answer": "<short answer>"}.'}]
    parents, prev = [], None
    for step in range(rng.randint(*cfg['steps'])):
        out, node = await llm.chat(rec, msgs, 48, parents, prefix_of=prev, json_mode=True)
        pj = parse_json(out, {})
        if isinstance(pj, dict) and pj.get('answer') and step >= cfg['steps'][0] - 1 and not locked(rec):
            return pj['answer']
        query = pj.get('search', q['question']) if isinstance(pj, dict) else q['question']
        if locked(rec):                                       # fixed steps, deterministic retrieval
            query = f'{q["question"]} {step}'
        _, text, s_node = await search.search(rec, str(query), [node['node_id']], k=3)
        msgs = msgs + [{'role': 'assistant', 'content': out}, {'role': 'user', 'content': f'Observation:\n{text}'}]
        parents, prev = [s_node['node_id']], node['node_id']
    out, node = await llm.chat(rec, msgs + [{'role': 'user', 'content': 'Final answer as JSON {"answer": str}.'}], 48,
                               parents, prefix_of=prev, json_mode=True)
    return out


async def ingest(q, llm, search, rec, rng: random.Random, cfg):
    msgs = [{'role': 'system', 'content': SYS},
            {'role': 'user', 'content': f'Task: build a long-form briefing for: {q["question"]}'}]
    parents, prev = [], None
    for step in range(rng.randint(*cfg['steps'])):
        results, _, s_node = await search.search(rec, q['question'] + f' {step}', parents, k=cfg.get('search_k', 8))
        doc, f_node = await search.fetch(rec, [r['doc_id'] for r in results], [s_node['node_id']],
                                         int(rng.uniform(*cfg['obs_words'])))
        m = msgs + [{'role': 'user', 'content': f'Documents:\n{doc}\n\nSummarize what matters in at most 200 words.'}]
        out, node = await llm.chat(rec, m, 300, [f_node['node_id']], prefix_of=prev)
        msgs = msgs + [{'role': 'user', 'content': '(documents read)'}, {'role': 'assistant', 'content': out}]
        parents, prev = [node['node_id']], node['node_id']
    return msgs[-1]['content']
