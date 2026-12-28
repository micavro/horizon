"""Ceiling for collapse-aware speculative gating (Item 3) on recorded tree_search DAGs.

For every OR-join collapse: the winner branch W and the losing siblings L. GPU work of a call is measured in
new (uncached) prompt tokens and output tokens. Reported per file:
  * total LLM work; work spent in losing branches of collapsed groups (completed + cancelled-in-flight calls);
  * the part of losing-branch work that STARTED after the winner was 'ahead' (the winner's final-answer call had
    started), i.e. what a speculative hold could have avoided if the hold lasted until the verdict;
  * the same restricted to big prefills (new_tokens >= 2000).
Usage: python collapse_waste.py <tree_search.jsonl>
"""
import json
import sys


def work(n, decode_tok_equiv):
    return n.get('new_tokens', 0) + decode_tok_equiv * n.get('output_tokens', 0)


def main(path, decode_tok_equiv=60.0):
    # decode_tok_equiv: GPU cost of one output token in prefill-token units (Qwen TP2: ~13k tok/s prefill vs
    # ~4.5 ms marginal decode step per sequence at batch ~16 -> ~60 prefill tokens per decode token)
    tot = waste = after_ahead = big_after = big_total = 0.0
    groups = collapses = 0
    for line in open(path, encoding='utf-8'):
        p = json.loads(line)
        nodes = {n['node_id']: n for n in p['nodes']}
        llm = [n for n in p['nodes'] if n['kind'] == 'llm']
        tot += sum(work(n, decode_tok_equiv) for n in llm)
        for e in p['events']:
            if e['type'] != 'collapse':
                continue
            collapses += 1
            g = e['group']
            win_v = nodes[e['nodes'][0]]
            wb = win_v['branch']
            # winner's final-answer call = the LLM parent of its verify node
            ans = nodes[win_v['parents'][0]]
            t_ahead = ans.get('start_s', 0.0)
            for n in llm:
                if n.get('group') != g or n.get('branch') == wb:
                    continue
                w = work(n, decode_tok_equiv)
                waste += w
                if (n.get('start_s') or 0.0) >= t_ahead:
                    after_ahead += w
                    if n.get('new_tokens', 0) >= 2000:
                        big_after += w
                if n.get('new_tokens', 0) >= 2000:
                    big_total += w
        groups += sum(e['type'] == 'fork' for e in p['events'])
    print(json.dumps({'file': path.split('/')[-1], 'fork_groups': groups, 'collapses': collapses,
                      'total_work_Mtok_eq': round(tot / 1e6, 2),
                      'losing_branch_work_share': round(waste / tot, 3),
                      'losing_work_started_after_winner_ahead_share': round(after_ahead / tot, 3),
                      'of_which_big_prefill_calls_share': round(big_after / tot, 3),
                      'losing_big_prefill_calls_share_any_time': round(big_total / tot, 3)}))


if __name__ == '__main__':
    main(sys.argv[1])
