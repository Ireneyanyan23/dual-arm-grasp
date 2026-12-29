#!/usr/bin/env python3
"""Failure-回流 regression: replay bad cases and measure V1 -> V2 recovery.

Usage:
  python replay_failures.py [--failures results/l1_failures.jsonl]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from baseline import GeometricBaselinePolicy  # noqa: E402
from sim import execute_action, generate_episode  # noqa: E402


def replay_one(episode_id: int, domain: str, variant: str) -> dict:
    ep = generate_episode(episode_id, domain)
    policy = GeometricBaselinePolicy(variant=variant)
    action = policy.act(ep.observation)
    return execute_action(ep, action, action.metadata['planning_time_s'],
                          action.metadata['plan_ok'], variant)


def main() -> None:
    ap = argparse.ArgumentParser()
    default = Path(__file__).resolve().parent / 'results' / 'l1_failures.jsonl'
    ap.add_argument('--failures', type=Path, default=default)
    ap.add_argument('--output', type=Path,
                    default=Path(__file__).resolve().parent / 'results' / 'l1_regression.json')
    args = ap.parse_args()

    cases = [json.loads(line) for line in args.failures.read_text(encoding='utf-8').splitlines() if line.strip()]
    exact = 0
    by_reason = defaultdict(lambda: {'count': 0, 'exact': 0, 'v2_recovered': 0})
    for c in cases:
        r = replay_one(c['episode_id'], c['domain'], c['policy'])
        same = r['failure_reason'] == c['failure_reason']
        exact += int(same)
        b = by_reason[c['failure_reason']]
        b['count'] += 1
        b['exact'] += int(same)
        r2 = replay_one(c['episode_id'], c['domain'], 'v2')
        b['v2_recovered'] += int(r2['success'] and c['policy'] == 'v1')

    summary = {
        'bad_cases': len(cases),
        'reproducibility': round(100.0 * exact / max(1, len(cases)), 2),
        'by_original_failure': {k: {**v,
                                    'reproducibility': round(100.0 * v['exact'] / v['count'], 2)}
                                for k, v in sorted(by_reason.items())},
        'note': 'v2_recovered only counts V1 bad cases that V2 succeeds on with paired seeds',
    }
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
