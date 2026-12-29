"""Evaluation statistics with explicit confidence intervals and failure tallies."""
from __future__ import annotations

import math
import statistics
from collections import Counter


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval, in percent. Stable for small n and p near 0/1."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = (z / den) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (round(100 * max(0.0, center - half), 2),
            round(100 * min(1.0, center + half), 2))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[idx], 3)


def summarize_trials(trials: list[dict]) -> dict:
    """Aggregate one (policy, domain level) bucket with auditable statistics."""
    n = len(trials)
    if n == 0:
        return {'trials': 0}
    ok = [t for t in trials if t['success']]
    failures = Counter(t['failure_reason'] for t in trials if not t['success'])
    pos_err = [t['pose_error_mm'] for t in trials]
    ang_err = [t['angle_error_deg'] for t in trials]
    cycle = [t['cycle_time_s'] for t in trials]
    plan = [t['planning_time_s'] for t in trials]
    ci_lo, ci_hi = wilson_ci(len(ok), n)
    return {
        'policy': trials[0]['policy'],
        'domain': trials[0]['domain'],
        'trials': n,
        'successes': len(ok),
        'success_rate': round(100.0 * len(ok) / n, 2),
        'success_ci95_low': ci_lo,
        'success_ci95_high': ci_hi,
        'mean_pose_error_mm': round(statistics.mean(pos_err), 2),
        'p95_pose_error_mm': percentile(pos_err, 0.95),
        'mean_angle_error_deg': round(statistics.mean(ang_err), 2),
        'mean_cycle_time_s': round(statistics.mean(cycle), 3),
        'p95_cycle_time_s': percentile(cycle, 0.95),
        'plan_success_rate': round(100.0 * sum(1 for t in trials if t['plan_ok']) / n, 2),
        'mean_planning_time_s': round(statistics.mean(plan), 4),
        'collisions': sum(int(t['collisions']) for t in trials),
        'safety_holds': sum(int(t['safety_holds']) for t in trials),
        'failure_counts': dict(sorted(failures.items())),
    }
