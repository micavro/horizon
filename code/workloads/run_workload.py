"""Record a live branching workload against a vLLM OpenAI endpoint + retrieval_server.py.

  python run_workload.py --workload deep_research --base-url http://127.0.0.1:8000 --model qwen3-30b-a3b \
      --search-url http://127.0.0.1:8300 --questions questions.jsonl --n-programs 300 --rate 0.05 \
      --latency latency_cdfs.json --out deep_research.jsonl --seed 1

--workload mixed runs tool_caller and ingest programs interleaved (--ingest-share of arrivals are ingest).
Arrivals: Poisson at --rate programs/s, or closed loop with --concurrency N (each finished program is replaced).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'search'))

import agents  # noqa: E402
import suite_agents  # noqa: E402
from clients import LLMClient, SearchClient  # noqa: E402
from dag_record import JsonlWriter, ProgramRecord, validate  # noqa: E402
from latency import LatencyModel  # noqa: E402

CONFIGS = {
    'deep_research': {'min_branches': 3, 'max_branches': 8, 'rounds': (1, 4), 'obs_words': (3000, 24000)},
    'tree_search': {'width': (3, 5), 'max_depth': 3, 'obs_words': (1500, 6000), 'pass_f1': 0.5},
    'tool_caller': {'steps': (6, 12)},
    'ingest': {'steps': (3, 5), 'obs_words': (6000, 24000)},
    # 6-class suite (workloads/suite_agents.py)
    'swe_loop': {'turns': (30, 90), 'k_choices': [1, 4, 8], 'k_weights': [0.5, 0.3, 0.2], 'repo_words': (4000, 9000),
                 'obs_words': 400, 'action_tokens': 96, 'patch_tokens': 400, 'ctx_budget': 30000, 'p_test': 0.15,
                 'p_heavy': 0.7},
    'pipeline': {'perspectives': (4, 8), 'sections': (4, 8), 'p_review': 0.5, 'interview_rounds': (2, 3),
                 'interview_words': (1500, 3000), 'section_words': (3000, 6000), 'section_tokens': 500,
                 'polish_tokens': 800},
    'longctx': {'turns': (30, 80), 'obs_words': (600, 2000), 'action_tokens': 96, 'ctx_budget': 100000,
                'p_sub': 0.45, 'n_sub': 4, 'sub_turns': (5, 15)},
    'api_agent': {'turns': (10, 30), 'action_tokens': 48},
    'dr_multiwave': {'min_branches': 4, 'max_branches': 8, 'rounds': (1, 2), 'waves': (2, 4), 'wave_width': (4, 12),
                     'obs_words': (2000, 8000)},
    'swebench_verified': {'turns': (20, 60), 'k_choices': [1, 4], 'k_weights': [0.7, 0.3], 'repo_words': (4000, 9000),
                          'obs_words': 400, 'action_tokens': 96, 'patch_tokens': 400, 'ctx_budget': 30000, 'p_test': 0.15,
                          'p_heavy': 0.7},
}


async def one(kind, q, llm, search, lat, writer, rng, t0, idx):
    rec = ProgramRecord(program_id=f'{kind}-{idx}-{q["qid"]}', workload=kind)
    rec.cfg = CONFIGS[kind]
    rec.question = q['question']
    arrival_abs = time.monotonic() - t0
    admitted = False
    prepared = None
    try:
        if ADMISSION is not None:
            program_gate = hasattr(ADMISSION, 'before_call')
            if kind in ('swe_loop', 'swebench_verified') and (
                    not program_gate or getattr(ADMISSION, 'needs_swe_prompt', False)):
                # MARS and Thunder charge the same prompt the rollout will send, sampled once.
                prepared = suite_agents.prepare_swe_task(kind, q, SANDBOX, rec, rng, rec.cfg)
                init_tok = sum(suite_agents.est_tokens(m['content']) for m in prepared[2])
            else:
                init_tok = int(1.33 * (len(q['question'].split()) + 150))
            if program_gate:
                await ADMISSION.acquire(rec.program_id, init_tok)
            else:
                await ADMISSION.acquire(init_tok)
            admitted = True
            rec.event('admitted')
        if kind in ('deep_research', 'dr_multiwave'):
            await agents.deep_research(q, llm, search, rec, rng, CONFIGS[kind])
        elif kind == 'swe_loop':
            await suite_agents.swe_loop(q, llm, SANDBOX, rec, rng, CONFIGS[kind], prepared)
        elif kind == 'swebench_verified':
            await suite_agents.swebench_verified(q, llm, SANDBOX, rec, rng, CONFIGS[kind], prepared)
        elif kind == 'pipeline':
            await suite_agents.pipeline(q, llm, search, rec, rng, CONFIGS[kind])
        elif kind == 'longctx':
            await suite_agents.longctx(q, llm, search, rec, rng, CONFIGS[kind])
        elif kind == 'api_agent':
            await suite_agents.api_agent(q, llm, rec, rng, CONFIGS[kind])
        elif kind == 'tree_search':
            await agents.tree_search(q, llm, search, lambda p, n: lat.sample('verify', p, n), rec, rng, CONFIGS[kind])
        elif kind == 'tool_caller':
            await agents.tool_caller(q, llm, search, rec, rng, CONFIGS[kind])
        else:
            await agents.ingest(q, llm, search, rec, rng, CONFIGS[kind])
    except Exception as exc:  # keep the partial DAG, mark the program failed
        rec.status = 'failed'
        rec.event('error', detail={'type': type(exc).__name__, 'message': str(exc)[:300]})
    finally:
        if admitted:
            if hasattr(ADMISSION, 'before_call'):
                ADMISSION.release(rec.program_id)
            else:
                ADMISSION.release()
    if PREDICTOR is not None:
        PREDICTOR.observe_program_end(rec.program_id)
    FINISHED.append((time.monotonic(), rec.program_id))
    errs = validate(rec.to_json())
    if errs:
        rec.event('invalid', detail={'errors': errs[:5]})
    writer.write(rec, arrival_abs)
    return rec.status, rec.program_id, any(e['type'] == 'invalid' for e in rec.events)


# Class-level remaining-work priors (calls left x typical new tokens), refined by the program's own progress.
# Lower rank = more urgent. Deliberately simple and zero-prior-friendly; replace with the online predictor later.
PRIOR_CALLS = {'tool_caller': 9, 'ingest': 4, 'deep_research': 20, 'tree_search': 12}
PRIOR_NEW = {'tool_caller': 800, 'ingest': 20000, 'deep_research': 12000, 'tree_search': 5000}


PREDICTOR = None     # OnlinePredictor when --rank-mode online


FINISHED = []          # (monotonic time, program id) of finished programs, for --cpu-hints piggybacking
SEND_FINISHED = False  # --send-finished: also piggyback them on v8 xargs (v8_kv residency release)


def cpu_hints(rec, node, xargs, window_s: float = 120.0, max_ids: int = 256):
    """kv_transfer_params for engine_hook/prog_cpu_policy.py: owner, remaining-work rank, and every program that
    finished in the last window_s seconds (repeated on each request, so one lost request does not lose the notice)."""
    now = time.monotonic()
    while FINISHED and now - FINISHED[0][0] > window_s:
        FINISHED.pop(0)
    kv = {'aiolos_prog_id': rec.program_id, 'aiolos_finished_progs': [p for _, p in FINISHED[-max_ids:]]}
    if node.get('branch'):
        kv['aiolos_branch'] = node['branch']
    if 'aiolos_rank' in xargs:
        kv['aiolos_rank'] = xargs['aiolos_rank']
    return kv


ADMISSION = None       # MarsAdmission when --mars-admission
SANDBOX = None         # sandbox.CodeSandbox for swe_loop
SEND_PROG_ID = True    # --no-prog-id: program-aware ranks, but the engine cannot group requests by program
HINT_MODE = 'prefix'   # 'legacy' reproduces the pre-2026-12-10-fix hint (see _new_tokens_legacy)


def _new_tokens_legacy(rec, node, messages):
    """OLD hint, kept only as an explicit ablation: words(prompt) - words(prefix_of prompt). It is 0 for every call
    whose agent dropped documents from its context (ingest steps >= 2, deep_research summaries), which makes the
    engine gate treat those prefills as already cached -> they are never paused (program-level non-preemption by
    accident)."""
    words = sum(len(m['content'].split()) for m in messages)
    prev = next((n for n in reversed(rec.nodes[:-1]) if n['node_id'] == node.get('prefix_of')), None)
    node['_prompt_words'] = words
    return int(1.33 * max(0, words - (prev.get('_prompt_words', 0) if prev else 0)))


def _new_tokens(rec, node, messages):
    if HINT_MODE == 'legacy':
        return _new_tokens_legacy(rec, node, messages)
    # Online and request predictors were calibrated on words and need a number even for a root call.
    return _new_tokens_prefix(rec, node, messages, predictor=True)


def _new_tokens_prefix(rec, node, messages, *, predictor=False):
    """Estimate the new suffix after the longest common message prefix with the prefix_of call's
    prompt (what a prefix cache can reuse). Agents that drop bulky documents from the context after reading them
    (ingest, deep_research) make the new prompt SHORTER than the parent's, so a plain length difference would be 0."""
    sig = [(m['role'], hash(m['content']), len(m['content'].split()), len(m['content'])) for m in messages]
    prev = next((n for n in reversed(rec.nodes[:-1]) if n['node_id'] == node.get('prefix_of')), None)
    node['_prompt_sig'] = sig
    if prev is None and not predictor:
        return None
    common = 0
    for a, b in zip(sig, prev.get('_prompt_sig', []) if prev else []):
        if a != b:
            break
        common += 1
    suffix = sig[common:]
    by_words = int(1.33 * sum(s[2] for s in suffix))
    return by_words if predictor else max(by_words, sum(s[3] for s in suffix) // 3)


def online_xargs(rec, node, messages, max_tokens):
    """Zero-prior: no workload label, no max_tokens; see workloads/online_predictor.py."""
    new = _new_tokens(rec, node, messages)
    rank, pred = PREDICTOR.predict(rec.program_id, node.get('structured', False), new, call_id=node.get('node_id'))
    node['pred_out'], node['pred_rank'] = round(pred, 1), round(rank, 3)
    x = {'aiolos_rank': float(rank), 'aiolos_pred_out': int(max(1, pred)), 'aiolos_new_tokens': new,
         'aiolos_attained': round(PREDICTOR.attained(rec.program_id), 4)}
    if SEND_PROG_ID:
        x['aiolos_prog_id'] = rec.program_id
    return x


def online_done(rec, node):
    PREDICTOR.observe_call(rec.program_id, node.get('output_tokens', 0), call_id=node.get('node_id'))


REQ_PREDICTOR = None  # RequestPredictor when --rank-mode request


def request_xargs(rec, node, messages, max_tokens):
    """Program-blind (req_gate): rank = this call's own predicted work; no program id or program history."""
    new = _new_tokens(rec, node, messages)          # uncached tokens: what an engine prefix-cache lookup reveals
    rank, pred = REQ_PREDICTOR.predict(node.get('structured', False), new)
    node['pred_out'], node['pred_rank'], node['_req_new'] = round(pred, 1), round(rank, 3), new
    return {'aiolos_rank': float(rank), 'aiolos_pred_out': int(max(1, pred)), 'aiolos_new_tokens': new,
            'aiolos_structured': bool(node.get('structured', False))}


def v8_xargs(rec, node, messages, max_tokens):
    """v8: observable facts only -- program id, tokens appended since the program's previous call, structured-output
    flag. All estimation (residual output lengths, phase index, hold) happens in the engine (engine_hook/v8_core.py)."""
    x = {'aiolos_structured': bool(node.get('structured', False))}
    hint = _new_tokens_legacy if HINT_MODE == 'legacy' else _new_tokens_prefix
    new = hint(rec, node, messages)
    if new is not None and node.get('prefix_of') is not None:
        x['aiolos_new_tokens'] = new
    if SEND_PROG_ID:
        x['aiolos_prog_id'] = rec.program_id
    if SEND_FINISHED:          # v8_kv: programs that ended recently (an agent session closing is observable)
        now = time.monotonic()
        while FINISHED and now - FINISHED[0][0] > 120.0:
            FINISHED.pop(0)
        x['aiolos_finished_progs'] = [p for _, p in FINISHED[-256:]]
    return x


def id_xargs(rec, node, messages, max_tokens):
    """Session id only (Autellix's frontend attaches it to every call); no estimates of any kind."""
    return {'aiolos_prog_id': rec.program_id}


def request_done(rec, node):
    REQ_PREDICTOR.observe(node.get('structured', False), node.get('_req_new', 0), node.get('output_tokens', 0))


def rank_xargs(rec, node, messages, max_tokens):
    kind = rec.workload
    done = sum(1 for n in rec.nodes if n['kind'] == 'llm' and n.get('end_s') is not None)
    left = max(1, PRIOR_CALLS.get(kind, 10) - done)
    words = sum(len(m['content'].split()) for m in messages)
    prev = next((n for n in reversed(rec.nodes[:-1]) if n['node_id'] == node.get('prefix_of')), None)
    prev_words = prev.get('_prompt_words', 0) if prev else 0
    node['_prompt_words'] = words
    new_tokens = int(1.33 * max(0, words - prev_words))
    return {'aiolos_rank': float(left * PRIOR_NEW.get(kind, 4000) / 1000.0), 'aiolos_pred_out': int(max_tokens * 0.6),
            'aiolos_new_tokens': new_tokens}


async def main_async(a):
    import aiohttp
    q_src = a.swebench_prompts if a.workload == 'swebench_verified' else a.questions
    qs = [json.loads(l) for l in open(q_src, encoding='utf-8')]
    rng = random.Random(a.seed)
    rng.shuffle(qs)
    lat = LatencyModel.load(a.latency, seed=a.seed)
    writer = JsonlWriter(a.out)
    timeout = aiohttp.ClientTimeout(total=a.req_timeout)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as s:
        global PREDICTOR, REQ_PREDICTOR, HINT_MODE, SEND_PROG_ID, ADMISSION, SANDBOX
        HINT_MODE, SEND_PROG_ID = a.hint_mode, not a.no_prog_id
        global SEND_FINISHED
        SEND_FINISHED = a.send_finished
        ADMISSION = None
        call_gate = None
        if a.mars_admission:
            from mars_admission import MarsAdmission
            ADMISSION = MarsAdmission(s, a.base_url)
            ADMISSION.start()
        elif a.concur_admission:
            from concur_admission import ConcurController
            ADMISSION = ConcurController(s, a.base_url)
            ADMISSION.start()
            call_gate = ADMISSION
        elif a.thunder_admission:
            from thunder_admission import ThunderAgentController
            ADMISSION = ThunderAgentController(s, a.base_url)
            ADMISSION.start()
            call_gate = ADMISSION
        if a.rank_mode == 'online':
            from online_predictor import OnlinePredictor
            PREDICTOR = OnlinePredictor(a.s_per_tok, a.decode_s)
        if a.rank_mode == 'request':
            from online_predictor import RequestPredictor
            REQ_PREDICTOR = RequestPredictor(a.s_per_tok, a.decode_s)
        xfn = {'online': online_xargs, 'request': request_xargs, 'prior': rank_xargs,
               'id': id_xargs, 'v8': v8_xargs}[a.rank_mode] if a.send_rank else None
        dfn = {'online': online_done, 'request': request_done}.get(a.rank_mode) if a.send_rank else None
        import clients as _clients
        _clients.NATIVE_PRIORITY_SCALE = a.native_priority_scale
        llm = LLMClient(a.base_url, a.model, s, xargs_fn=xfn, native_priority=a.native_priority,
                        max_tokens_override=a.uniform_max_tokens or None, done_fn=dfn,
                        kvp_fn=cpu_hints if a.cpu_hints else None, stable_keys=a.lock_trajectory,
                        call_gate=call_gate, router_headers=a.router_headers)
        if a.lock_trajectory:
            for k in CONFIGS:
                CONFIGS[k] = {**CONFIGS[k], 'locked': True}
            if a.lock_rounds:
                lo, hi = (int(x) for x in a.lock_rounds.split(','))
                CONFIGS['deep_research'] = {**CONFIGS['deep_research'], 'rounds': (lo, hi)}
            if a.lock_tc_steps:
                lo, hi = (int(x) for x in a.lock_tc_steps.split(','))
                CONFIGS['tool_caller'] = {**CONFIGS['tool_caller'], 'steps': (lo, hi)}
        if a.dr_obs_words:
            lo, hi = (int(x) for x in a.dr_obs_words.split(','))
            CONFIGS['deep_research'] = {**CONFIGS['deep_research'], 'obs_words': (lo, hi),
                                        'search_k': a.ingest_search_k, 'fetch_docs': a.ingest_search_k,
                                        'final_doc_words': (lo, hi)}
            if a.dr_width:
                CONFIGS['deep_research'].update(min_branches=a.dr_width, max_branches=a.dr_width)
        if a.dr_waves:                                 # class 2 multi-wave dynamic fan-out
            lo, hi = (int(x) for x in a.dr_waves.split(','))
            wlo, whi = (int(x) for x in a.dr_wave_width.split(','))
            CONFIGS['deep_research'] = {**CONFIGS['deep_research'], 'waves': (lo, hi), 'wave_width': (wlo, whi)}
        if a.ingest_obs_words:
            lo, hi = (int(x) for x in a.ingest_obs_words.split(','))
            CONFIGS['ingest'] = {**CONFIGS['ingest'], 'obs_words': (lo, hi), 'search_k': a.ingest_search_k}
        search = SearchClient(a.search_url, s, stable_keys=a.lock_trajectory)
        if a.workload in ('swe_loop', 'suite_mixed', 'swebench_verified', 'all6_uniform'):
            from sandbox import CodeSandbox
            SANDBOX = CodeSandbox(a.code_corpus)
        if a.ctx_budget:
            for k in ('swe_loop', 'swebench_verified', 'longctx'):
                CONFIGS[k] = {**CONFIGS[k], 'ctx_budget': a.ctx_budget}
        for k in ('swe_loop', 'swebench_verified'):
            CONFIGS[k] = {**CONFIGS[k], 'model_max_len': a.model_max_len}
        if a.tree_depth:
            CONFIGS['tree_search'] = {**CONFIGS['tree_search'], 'max_depth': a.tree_depth, 'p_pass': a.tree_p_pass}
        kinds = []
        if a.workload == 'all6_uniform':
            # Exact stratified 1/6 uniform mix across all 6 agentic workflow classes
            all6 = ['api_agent', 'swe_loop', 'deep_research', 'dr_multiwave', 'tree_search', 'pipeline']
            kinds = (all6 * (a.n_programs // len(all6))) + all6[:a.n_programs % len(all6)]
            rng.shuffle(kinds)
        else:
            for i in range(a.n_programs):
                if a.workload == 'mixed':
                    kinds.append('ingest' if rng.random() < a.ingest_share else 'tool_caller')
                elif a.workload == 'dr_mixed':   # fork-join deep research interleaved with short tool callers
                    kinds.append('deep_research' if rng.random() < a.ingest_share else 'tool_caller')
                elif a.workload == 'suite_mixed':  # light API agents co-located with heavy classes (--mix)
                    names, w = zip(*[(x.split(':')[0], float(x.split(':')[1])) for x in a.mix.split(',')])
                    kinds.append(rng.choices(names, w)[0])
                else:
                    kinds.append(a.workload)
        t0 = time.monotonic()
        tasks = []
        if a.concurrency:
            sem = asyncio.Semaphore(a.concurrency)

            async def gated(i):
                async with sem:
                    return await one(kinds[i], qs[i % len(qs)], llm, search, lat, writer,
                                     random.Random(a.seed * 7919 + i), t0, i)
            tasks = [asyncio.ensure_future(gated(i)) for i in range(a.n_programs)]
        else:
            for i in range(a.n_programs):
                tasks.append(asyncio.ensure_future(one(kinds[i], qs[i % len(qs)], llm, search, lat, writer,
                                                       random.Random(a.seed * 7919 + i), t0, i)))
                await asyncio.sleep(rng.expovariate(a.rate))
        results = await asyncio.gather(*tasks)
    writer.close()
    if ADMISSION is not None:
        if hasattr(ADMISSION, 'stop'):
            await ADMISSION.stop()
        label = ('concur_admission' if a.concur_admission else
                 'thunder_admission' if a.thunder_admission else 'mars_admission')
        print(json.dumps({label: ADMISSION.stats}))
    ok = sum(status == 'ok' for status, _, _ in results)
    failed = sum(status == 'failed' for status, _, _ in results)
    invalid = sum(has_invalid for _, _, has_invalid in results)
    unique = len({pid for _, pid, _ in results})
    print(json.dumps({'programs': a.n_programs, 'written': len(results), 'ok': ok, 'failed': failed,
                      'invalid': invalid, 'unique_programs': unique,
                      'wall_s': round(time.monotonic() - t0, 1), 'out': a.out}))
    if not (len(results) == ok == unique == a.n_programs and failed == invalid == 0):
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workload', choices=['deep_research', 'dr_multiwave', 'tree_search', 'mixed', 'dr_mixed',
                                           'tool_caller', 'ingest', 'swe_loop', 'swebench_verified', 'pipeline',
                                           'longctx', 'api_agent', 'suite_mixed', 'all6_uniform'], required=True)
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--req-timeout', type=float, default=3600, help='total timeout in seconds per HTTP request')
    ap.add_argument('--model-max-len', type=int, default=0, help='model context window for SWE safety compaction')
    ap.add_argument('--search-url', required=True)
    ap.add_argument('--questions', required=True)
    ap.add_argument('--latency', required=True)
    ap.add_argument('--n-programs', type=int, default=100)
    ap.add_argument('--rate', type=float, default=0.05)
    ap.add_argument('--concurrency', type=int, default=0)
    ap.add_argument('--ingest-share', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--send-rank', action='store_true', help='attach aiolos_* vllm_xargs for engine_hook/prio_gate.py')
    ap.add_argument('--send-finished', action='store_true',
                    help='v8 xargs also carry recently finished program ids (engine releases their HBM reservation)')
    ap.add_argument('--native-priority', action='store_true', help='also send vLLM priority (needs --scheduling-policy priority)')
    ap.add_argument('--native-priority-scale', type=float, default=1.0,
                    help='vLLM priority = int(round(rank * scale)); 1000 = milliseconds of predicted work')
    ap.add_argument('--rank-mode', choices=['prior', 'online', 'request', 'id', 'v8'], default='prior',
                    help='prior = label priors (old); online = program-aware OnlinePredictor + program id; '
                         'request = program-blind RequestPredictor (no program id / history)')
    ap.add_argument('--dr-waves', default='', help='lo,hi deep_research waves (class 2 multi-wave), e.g. 2,4')
    ap.add_argument('--dr-wave-width', default='4,16', help='lo,hi branches per follow-up wave')
    ap.add_argument('--mix', default='api_agent:0.6,swe_loop:0.15,deep_research:0.15,pipeline:0.1',
                    help='suite_mixed composition kind:share,...')
    ap.add_argument('--code-corpus', default='/home/lhy/branching/data/code_corpus',
                    help='frozen source corpus for swe_loop (cluster/build_code_corpus.sh)')
    ap.add_argument('--ctx-budget', type=int, default=0,
                    help='context compaction threshold in tokens for swe_loop / longctx (model window minus headroom)')
    ap.add_argument('--tree-depth', type=int, default=0, help='tree_search max depth (class 5: 5-20)')
    ap.add_argument('--tree-p-pass', type=float, default=0.2, help='locked verifier pass probability per branch')
    ap.add_argument('--mars-admission', action='store_true', help='MARS root-workflow admission (workloads/mars_admission.py)')
    ap.add_argument('--concur-admission', action='store_true', help='CONCUR ICML26 AIMD concurrency control (workloads/concur_admission.py)')
    ap.add_argument('--thunder-admission', action='store_true', help='ThunderAgent ICML26 single-node Pause/Restore (workloads/thunder_admission.py)')
    ap.add_argument('--swebench-prompts', default=str(HERE / 'swebench_verified_prompts.jsonl'),
                    help='JSONL of SWE-bench Verified issue prompts for --workload swebench_verified')
    ap.add_argument('--lock-trajectory', action='store_true',
                    help='fix DAG shape and retrieved documents from the seed (LLM still generates live); removes '
                         'run-to-run workload drift; also keys sampling seeds and tool latencies by (branch, call #)')
    ap.add_argument('--lock-rounds', default='',
                    help='lo,hi deep_research rounds per branch under --lock-trajectory (no early stop: (1,3) keeps the '
                         'offered load of the unlocked agents, whose branches stopped after ~1.9 rounds on average)')
    ap.add_argument('--lock-tc-steps', default='',
                    help='lo,hi tool_caller steps under --lock-trajectory (5,6 matches the unlocked agents, which '
                         'answered at the first allowed step: 6 calls in ~90%% of programs)')
    ap.add_argument('--cpu-hints', action='store_true',
                    help='send kv_transfer_params (prog id, rank, finished programs) for the CPU-tier policy')
    ap.add_argument('--no-prog-id', action='store_true', help='online ranks without aiolos_prog_id (ablation)')
    ap.add_argument('--hint-mode', choices=['prefix', 'legacy'], default='prefix',
                    help='aiolos_new_tokens hint: prefix = estimated tokens after the common message prefix; '
                         'legacy = old length difference (0 after context compaction; ablation only)')
    ap.add_argument('--dr-width', type=int, default=0, help='force deep_research fork width (with --dr-obs-words)')
    ap.add_argument('--dr-obs-words', default='', help='lo,hi words per deep_research fetch AND for an evidence re-read before the final synthesis '
                         '(uses --ingest-search-k docs)')
    ap.add_argument('--uniform-max-tokens', type=int, default=0, help='send this max_tokens on every call (e.g. 4096)')
    ap.add_argument('--s-per-tok', type=float, default=1 / 12000)
    ap.add_argument('--decode-s', type=float, default=0.02)
    ap.add_argument('--ingest-obs-words', default='', help='lo,hi words per ingest fetch (e.g. 12000,18000)')
    ap.add_argument('--ingest-search-k', type=int, default=8, help='documents retrieved per ingest step')
    ap.add_argument('--router-headers', action='store_true',
                    help='send X-Aiolos-Program / X-Aiolos-Branch headers for the multi-replica router (router/)')
    ap.add_argument('--out', required=True)
    try:
        args = ap.parse_args()
    except SystemExit as exc:
        # Reserve rc=2 for a completed workload with incomplete/invalid programs.
        sys.exit(1 if exc.code == 2 else exc.code)
    asyncio.run(main_async(args))


if __name__ == '__main__':
    main()
