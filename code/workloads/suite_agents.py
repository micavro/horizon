"""6-class workload suite: agents for classes 1, 3, 4 and 6 (classes 2 and 5 are agents.deep_research and the locked
agents.tree_search). Same contract as agents.py: every LLM call goes through llm.chat (recorded as a DAG node),
every tool through a recorded tool node; with cfg['locked'] the DAG shape, tool actions/arguments and latencies
are seeded per (program, branch, call) and the LLM's text only changes the content of later prompts.

Class 1  swe_loop       deep coding tool loop over a real source corpus; K in {1,4,8} parallel rollouts from a shared
                        heavy repo context + verification fan-in; 30-90 turns; bimodal tool latency; LLM-summarised
                        context compaction when the (deterministic) context estimate exceeds ctx_budget.
Class 3  pipeline       STORM-like role pipeline: perspectives -> K parallel interview waves (retrieval) -> outline ->
                        S parallel section writers (document fetch + long decode) -> [review wave -> revise] -> polish.
Class 4  longctx        long main loop (30-80 turns) over fetched documents growing toward ctx_budget (~100K tokens on
                        131K-context models), compaction, and with probability p_sub 4 mid-flight subagents (own short
                        loops) joined back into the main context.
Class 6  api_agent      light sequential stateful API agent (10-30 turns, ms tools, short outputs) on sandbox.ApiSandbox.
"""
from __future__ import annotations

import random

from agents import gather_or_cancel
from clients import parse_json
from sandbox import ApiSandbox, CodeSandbox, bimodal_latency, seeded, tool_node, truncate

SWE_SYS = ('You are a software engineering agent fixing an issue in a Python repository. Each turn reply with JSON '
           '{"thought": str, "cmd": "grep"|"read"|"ls"|"test", "arg": str}.')
WRITER_SYS = 'You are a careful research writer. Follow the requested JSON format exactly when asked.'
API_SYS = ('You are a customer-service agent with API tools: get_user, list_orders, get_order, search_products, '
           'update_address, cancel_order, refund, check_flight, book_flight. Each turn reply with JSON '
           '{"call": str, "arg": str} or {"answer": str}.')


def words(msgs) -> int:
    return sum(len(m['content'].split()) for m in msgs)


def est_tokens(text: str) -> int:
    """Use a character floor for dense code and JSON with little whitespace."""
    return max(int(len(text.split()) * 1.33), len(text) // 3)


def locked(rec) -> bool:
    return bool(getattr(rec, 'cfg', {}).get('locked'))


def rr(rec, rng: random.Random, key: str) -> random.Random:
    """Seeded stream: per (program, key) when locked (stable across runs), else the program's rng."""
    return seeded(rec.program_id, key) if locked(rec) else rng


# ------------------------------------------------------------------------------------------ class 1: swe_loop ---
def prepare_swe_task(kind, q, sandbox: CodeSandbox, rec, rng: random.Random, cfg):
    """Sample the repo and rollout width once for admission and execution."""
    verified = kind == 'swebench_verified'
    r0 = rr(rec, rng, 'swe_verified_task' if verified else 'task')
    repo = sandbox.repo(r0)
    if not verified:
        ident = r0.choice(sandbox.identifiers(repo))
    k = r0.choices(cfg['k_choices'], cfg['k_weights'])[0]
    ctx = sandbox.repo_context(repo, int(r0.uniform(*cfg['repo_words'])))
    if verified:
        repo_label = q.get('repo') or repo.name
        issue_id = q.get('qid') or 'issue'
        statement = str(q.get('question') or '')[:2400]
        issue = (f'SWE-bench Verified Issue [{issue_id}] ({repo_label}):\n'
                 f'{statement}\n\nRepository context:\n{ctx}')
        instruction = 'Plan your bug localization and fix in <= 120 words.'
    else:
        issue = (f'Issue: `{ident}` in {repo.name} misbehaves on edge cases '
                 f'({q["question"][:120]}). Repository:\n{ctx}')
        instruction = 'Plan your investigation in <= 100 words.'
    return repo, k, [{'role': 'system', 'content': SWE_SYS}, {'role': 'user', 'content': issue},
                     {'role': 'user', 'content': instruction}]


async def swe_loop(q, llm, sandbox: CodeSandbox, rec, rng: random.Random, cfg, prepared=None):
    task = prepared or prepare_swe_task('swe_loop', q, sandbox, rec, rng, cfg)
    await _swe_rollouts(llm, sandbox, rec, rng, cfg, task)


async def swebench_verified(q, llm, sandbox: CodeSandbox, rec, rng: random.Random, cfg, prepared=None):
    """Run the coding loop with a SWE-bench Verified issue prompt."""
    task = prepared or prepare_swe_task('swebench_verified', q, sandbox, rec, rng, cfg)
    await _swe_rollouts(llm, sandbox, rec, rng, cfg, task)


async def _swe_rollouts(llm, sandbox, rec, rng, cfg, task):
    repo, k, prompt = task
    plan, p_node = await llm.chat(rec, prompt, 160, [])
    base = prompt + [{'role': 'assistant', 'content': plan}]
    fixed = locked(rec)
    base_tokens = sum(est_tokens(m['content']) for m in prompt) + (160 if fixed else est_tokens(plan))
    model_len = cfg.get('model_max_len', 0)
    emerg_limit = (model_len - 10240) if model_len > 0 else 0
    group = 'R'
    branches = [f'r{i}' for i in range(k)]
    if k > 1:
        rec.event('fork', group=group, nodes=branches, detail={'width': k})

    async def rollout(b):
        r = rr(rec, rng, f'rollout.{b}')
        turns = r.randint(*cfg['turns'])
        msgs, last, prev, est = list(base), p_node, p_node['node_id'], base_tokens
        for t in range(turns):
            out, a_node = await llm.chat(rec, msgs, cfg['action_tokens'], [last['node_id']], prefix_of=prev,
                                         branch=b if k > 1 else None, group=group if k > 1 else None, json_mode=True)
            pj = parse_json(out, {})
            action = sandbox.locked_action(r, repo, cfg['p_test']) if fixed or not isinstance(pj, dict) \
                or pj.get('cmd') not in ('grep', 'read', 'ls', 'test') else _llm_action(pj, sandbox, repo, r)
            lat = bimodal_latency(r, action['cmd'] == 'test', cfg['p_heavy'])
            obs, t_node = await tool_node(rec, action['cmd'], [a_node['node_id']], b if k > 1 else None,
                                          group if k > 1 else None, lat,
                                          lambda: sandbox.execute(action, repo, cfg['obs_words']))
            msgs = msgs + [{'role': 'assistant', 'content': out}, {'role': 'user', 'content': f'Observation:\n{obs}'}]
            last, prev = t_node, a_node['node_id']
            obs_tokens = est_tokens(msgs[-1]['content'])
            action_tokens = cfg['action_tokens'] if fixed else est_tokens(out)
            est += obs_tokens + action_tokens
            # The normal estimate is seed-stable. Real token usage can force an earlier safety compaction.
            actual = a_node.get('prompt_tokens', 0) or 0
            output = max(action_tokens, a_node.get('output_tokens') or 0)
            projected = actual + output + obs_tokens if actual > 0 else est
            normal = est > cfg['ctx_budget']
            emergency = not normal and emerg_limit > 0 and projected > emerg_limit
            if normal or emergency:
                # Emergency calls must not advance the locked summary schedule or sampling sequence.
                seed_args = {'seed_key_override': f'{b if k > 1 else "trunk"}.emerg_summ.{t}'} if emergency else {}
                summ_msgs, intact = _safe_summary_msgs(base, msgs, model_len, actual, output)
                summ, s_node = await llm.chat(rec, summ_msgs + [{'role': 'user', 'content': 'Summarise the investigation '
                                              'so far in <= 200 words.'}], 300, [last['node_id']],
                                              prefix_of=prev if intact else p_node['node_id'],
                                              branch=b if k > 1 else None, group=group if k > 1 else None, **seed_args)
                msgs = list(base) + [{'role': 'user', 'content': f'Summary of earlier steps: {summ}'}]
                last, prev = s_node, s_node['node_id']
                if normal or not fixed:
                    est = base_tokens + (200 if fixed else est_tokens(msgs[-1]['content']))
                rec.event('compaction', nodes=[s_node['node_id']],
                          detail={'branch': b, 'turn': t, 'emergency': emergency})
        patch, f_node = await llm.chat(rec, msgs + [{'role': 'user', 'content': 'Write the final patch as a unified '
                                       'diff.'}], cfg['patch_tokens'], [last['node_id']], prefix_of=prev,
                                       branch=b if k > 1 else None, group=group if k > 1 else None)
        return patch, f_node

    done = await gather_or_cancel(*(rollout(b) for b in branches))
    if k > 1:                                                          # verification fan-in (AND-join)
        rec.event('join', group=group, nodes=[n['node_id'] for _, n in done], detail={'type': 'and'})
        msgs = base + [{'role': 'user', 'content': 'Candidate patches:\n' + '\n'.join(
            f'[{i}] {truncate(p, 400)[:2400]}' for i, (p, _) in enumerate(done)) + '\nPick the best one; reply JSON '
            '{"best": int, "reason": str}.'}]
        _, v_node = await llm.chat(rec, msgs, 200, [n['node_id'] for _, n in done], prefix_of=p_node['node_id'],
                                   json_mode=True)
        parents = [v_node['node_id']]
    else:
        parents = [done[0][1]['node_id']]
    r = rr(rec, rng, 'final-test')
    await tool_node(rec, 'test', parents, None, None, bimodal_latency(r, True, 1.0),
                    lambda: sandbox.execute({'cmd': 'test'}, repo, cfg['obs_words']))


def _safe_summary_msgs(base, msgs, model_len: int, actual: int, output: int):
    """Keep the compaction call below model_len even after a runaway code/JSON turn."""
    if model_len <= 0:
        return msgs, True
    target = max(1024, model_len - 4608)
    hi = lambda c: max(est_tokens(c), len(c) // 2)
    obs_hi = hi(msgs[-1]['content']) if msgs else 0
    upper = (actual + output + obs_hi) if actual > 0 else sum(hi(m['content']) for m in msgs)
    if upper <= target:
        return msgs, True
    base_hi = sum(hi(m['content']) for m in base)
    tail = list(msgs[len(base):])
    while len(tail) > 2 and base_hi + sum(hi(m['content']) for m in tail) > target:
        tail = tail[2:]
    if tail and base_hi + sum(hi(m['content']) for m in tail) > target:
        rem = max(256, target - base_hi)
        char_cap = max(200, (rem * 2) // len(tail))
        tail = [{'role': m['role'], 'content': m['content'][:char_cap]} for m in tail]
    return list(base) + tail, False


def _llm_action(pj, sandbox, repo, r):
    cmd, arg = pj['cmd'], str(pj.get('arg', ''))[:80]
    if cmd == 'read':
        files = sandbox.files(repo)
        match = [f for f in files if arg and arg in str(f)] or [r.choice(files)]
        return {'cmd': 'read', 'arg': str(match[0].relative_to(sandbox.root)), 'start': 1, 'n': 80}
    if cmd == 'grep':
        return {'cmd': 'grep', 'arg': arg or 'def '}
    return {'cmd': cmd}


# ------------------------------------------------------------------------------------------ class 3: pipeline ---
async def pipeline(q, llm, search, rec, rng: random.Random, cfg):
    r0 = rr(rec, rng, 'shape')
    k = r0.randint(*cfg['perspectives'])
    s = r0.randint(*cfg['sections'])
    review = r0.random() < cfg['p_review']                           # 5 stages, or 7 with review + revise
    base = [{'role': 'system', 'content': WRITER_SYS},
            {'role': 'user', 'content': f'Topic: {q["question"]}\nList {k} distinct expert perspectives as JSON '
                                        '{"perspectives": [str]}.'}]
    plan, p_node = await llm.chat(rec, base, 200, [], json_mode=True)
    base = base + [{'role': 'assistant', 'content': truncate(plan, 400)}]

    async def interview(b):
        r = rr(rec, rng, f'iv.{b}')
        msgs, last = base + [{'role': 'user', 'content': f'You are perspective {b}. Ask one question as JSON '
                                                         '{"question": str}.'}], p_node
        notes = ''
        for rd in range(r.randint(*cfg['interview_rounds'])):
            if rd > 0:
                msgs = msgs + [{'role': 'user', 'content': f'Continue as perspective {b}. Ask one follow-up question '
                                                           'as JSON {"question": str}.'}]
            out, qn = await llm.chat(rec, msgs, 64, [last['node_id']], branch=b, group='IV', json_mode=True)
            results, _, sn = await search.search(rec, q['question'], [qn['node_id']], k=8, branch=b, group='IV')
            ids = [x['doc_id'] for x in results]
            if locked(rec):
                ids = seeded(rec.program_id, f'iv.{b}.{rd}').sample(ids, min(4, len(ids)))
            doc, fn = await search.fetch(rec, ids[:4], [sn['node_id']], int(r.uniform(*cfg['interview_words'])),
                                         branch=b, group='IV')
            msgs = msgs + [{'role': 'assistant', 'content': truncate(out, 120)},
                           {'role': 'user', 'content': f'Sources:\n{doc}\nAnswer as the expert in <= 150 words.'}]
            notes, last = await llm.chat(rec, msgs, 220, [fn['node_id']], prefix_of=qn['node_id'], branch=b, group='IV')
            msgs = msgs[:-1] + [{'role': 'user', 'content': '(sources read)'},
                                {'role': 'assistant', 'content': truncate(notes, 300)}]
        return notes, last

    ivs = [f'v{i}' for i in range(k)]
    rec.event('fork', group='IV', nodes=ivs, detail={'width': k, 'stage': 'interview'})
    iv = await gather_or_cancel(*(interview(b) for b in ivs))
    rec.event('join', group='IV', nodes=[n['node_id'] for _, n in iv], detail={'type': 'and'})
    outline_msgs = base + [{'role': 'user', 'content': 'Interview notes:\n' + '\n'.join(f'- {truncate(t, 300)}' for t, _ in iv) +
                            f'\nWrite an outline with {s} sections as JSON {{"sections": [str]}}.'}]
    outline, o_node = await llm.chat(rec, outline_msgs, 400, [n['node_id'] for _, n in iv],
                                     prefix_of=p_node['node_id'], json_mode=True)

    async def section(b, parents, extra=''):
        r = rr(rec, rng, f'sec.{b}{extra}')
        results, _, sn = await search.search(rec, q['question'], parents, k=8, branch=b, group='SEC')
        ids = [x['doc_id'] for x in results]
        if locked(rec):
            ids = r.sample(ids, min(6, len(ids)))
        doc, fn = await search.fetch(rec, ids, [sn['node_id']], int(r.uniform(*cfg['section_words'])), branch=b,
                                     group='SEC')
        msgs = outline_msgs + [{'role': 'assistant', 'content': truncate(outline, 500)},
                               {'role': 'user', 'content': f'Sources:\n{doc}\nWrite section {b}{extra} in about 400 '
                                                           'words.'}]
        return await llm.chat(rec, msgs, cfg['section_tokens'], [fn['node_id']], prefix_of=o_node['node_id'],
                              branch=b, group='SEC')

    secs = [f's{i}' for i in range(s)]
    rec.event('fork', group='SEC', nodes=secs, detail={'width': s, 'stage': 'write'})
    written = await gather_or_cancel(*(section(b, [o_node['node_id']]) for b in secs))
    rec.event('join', group='SEC', nodes=[n['node_id'] for _, n in written], detail={'type': 'and'})
    parents = [n['node_id'] for _, n in written]
    if review:                                                        # review wave (light) -> revise (heavy prefill)
        async def reviewer(b, text, node):
            msgs = base + [{'role': 'user', 'content': f'Review this section in <= 80 words:\n{truncate(text, 600)}'}]
            return await llm.chat(rec, msgs, 120, [node['node_id']], branch=b, group='REV')
        rec.event('fork', group='REV', nodes=secs, detail={'width': s, 'stage': 'review'})
        reviews = await gather_or_cancel(*(reviewer(b, t, n) for b, (t, n) in zip(secs, written)))
        rec.event('join', group='REV', nodes=[n['node_id'] for _, n in reviews], detail={'type': 'and'})
        msgs = base + [{'role': 'user', 'content': 'Draft:\n' + '\n\n'.join(truncate(t, 700) for t, _ in written) + '\nReviews:\n' +
                        '\n'.join(truncate(t, 200) for t, _ in reviews) + '\nRevise the outline of changes in <= 200 words.'}]
        _, rv = await llm.chat(rec, msgs, 300, [n['node_id'] for _, n in reviews], prefix_of=p_node['node_id'])
        parents = [rv['node_id']]
    msgs = base + [{'role': 'user', 'content': 'Sections:\n' + '\n\n'.join(truncate(t, 700) for t, _ in written) +
                    '\nMerge and polish into the final article.'}]
    await llm.chat(rec, msgs, cfg['polish_tokens'], parents, prefix_of=p_node['node_id'])


# ------------------------------------------------------------------------------------------ class 4: longctx ---
async def longctx(q, llm, search, rec, rng: random.Random, cfg):
    r0 = rr(rec, rng, 'main')
    turns = r0.randint(*cfg['turns'])
    spawn_at = r0.randint(3, max(4, turns // 2)) if r0.random() < cfg['p_sub'] else None
    base = [{'role': 'system', 'content': WRITER_SYS},
            {'role': 'user', 'content': f'Long investigation: {q["question"]}. Each turn reply JSON {{"next": str}}.'}]
    msgs, last, prev, est = list(base), None, None, words(base)

    async def fetch_obs(r, key, parents, branch=None, group=None):
        results, _, sn = await search.search(rec, q['question'], parents, k=12, branch=branch, group=group)
        ids = [x['doc_id'] for x in results]
        ids = seeded(rec.program_id, key).sample(ids, min(5, len(ids))) if locked(rec) else ids[:5]
        return await search.fetch(rec, ids, [sn['node_id']], int(r.uniform(*cfg['obs_words'])), branch=branch,
                                  group=group)

    for t in range(turns):
        out, a = await llm.chat(rec, msgs, cfg['action_tokens'], [last['node_id']] if last else [], prefix_of=prev,
                                json_mode=True)
        doc, fn = await fetch_obs(r0, f'main.{t}', [a['node_id']])
        msgs = msgs + [{'role': 'assistant', 'content': out}, {'role': 'user', 'content': f'Observation:\n{doc}'}]
        last, prev = fn, a['node_id']
        est += len(doc.split()) + cfg['action_tokens']
        if spawn_at is not None and t == spawn_at:                   # 4 subagents mid-flight, AND-joined back
            subs = [f'sub{i}' for i in range(cfg['n_sub'])]
            rec.event('fork', group='SUB', nodes=subs, detail={'width': len(subs), 'turn': t})

            async def sub(b):
                r = rr(rec, rng, f'sub.{b}')
                smsgs = base[:1] + [{'role': 'user', 'content': f'Subtask {b} of: {q["question"]}. Reply JSON '
                                                                '{"next": str} each turn.'}]
                sl = fn
                for st in range(r.randint(*cfg['sub_turns'])):
                    o, sa = await llm.chat(rec, smsgs, cfg['action_tokens'], [sl['node_id']], branch=b, group='SUB',
                                           json_mode=True)
                    d, sf = await fetch_obs(r, f'sub.{b}.{st}', [sa['node_id']], b, 'SUB')
                    smsgs = smsgs + [{'role': 'assistant', 'content': o},
                                     {'role': 'user', 'content': f'Observation:\n{truncate(d, 800)}'}]
                    sl = sf
                return await llm.chat(rec, smsgs + [{'role': 'user', 'content': 'Report in <= 120 words.'}], 180,
                                      [sl['node_id']], branch=b, group='SUB')

            reports = await gather_or_cancel(*(sub(b) for b in subs))
            rec.event('join', group='SUB', nodes=[n['node_id'] for _, n in reports], detail={'type': 'and'})
            msgs = msgs + [{'role': 'user', 'content': 'Subagent reports:\n' + '\n'.join(t for t, _ in reports)}]
            last = rec.add_node(node_id=rec.new_id('J'), kind='tool', tool='join',
                                parents=[n['node_id'] for _, n in reports], join='and', start_s=rec.now(),
                                end_s=rec.now())
        if est * 1.33 > cfg['ctx_budget']:
            summ, s = await llm.chat(rec, msgs + [{'role': 'user', 'content': 'Summarise everything so far in <= 400 '
                                     'words.'}], 600, [last['node_id']], prefix_of=prev)
            msgs = list(base) + [{'role': 'user', 'content': f'Summary of earlier work: {summ}'}]
            last, prev = s, s['node_id']
            est = words(base) + 200 if locked(rec) else words(msgs)
            rec.event('compaction', nodes=[s['node_id']], detail={'turn': t})
    await llm.chat(rec, msgs + [{'role': 'user', 'content': 'Final answer in <= 200 words.'}], 300,
                   [last['node_id']], prefix_of=prev)


# ------------------------------------------------------------------------------------------ class 6: api_agent ---
async def api_agent(q, llm, rec, rng: random.Random, cfg):
    api = ApiSandbox(rec.program_id)
    r = rr(rec, rng, 'api')
    turns = r.randint(*cfg['turns'])
    msgs = [{'role': 'system', 'content': API_SYS},
            {'role': 'user', 'content': f'Customer request: help user u{r.randrange(5)} with their orders and a flight. '
                                        f'Context: {q["question"][:160]}'}]
    last, prev = None, None
    for t in range(turns):
        out, a = await llm.chat(rec, msgs, cfg['action_tokens'], [last['node_id']] if last else [], prefix_of=prev,
                                json_mode=True)
        pj = parse_json(out, {})
        if locked(rec) or not isinstance(pj, dict) or pj.get('call') not in ApiSandbox.CALLS:
            name, arg = api.locked_action(r)
        else:
            name, arg = pj['call'], str(pj.get('arg', ''))[:40]

        async def run():
            return api.call(name, arg)
        obs, tn = await tool_node(rec, name, [a['node_id']], None, None, r.uniform(0.005, 0.05), run)
        msgs = msgs + [{'role': 'assistant', 'content': out}, {'role': 'user', 'content': f'API result: {obs}'}]
        last, prev = tn, a['node_id']
    await llm.chat(rec, msgs + [{'role': 'user', 'content': 'Reply to the customer in <= 60 words.'}], 96,
                   [last['node_id']], prefix_of=prev)
