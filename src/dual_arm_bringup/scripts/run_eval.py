#!/usr/bin/env python3
"""Offline evaluation report generator for dual-arm grasping trials.

Usage:
  python run_eval.py --input trials.json --output eval_summary.csv
  python run_eval.py --demo                # generate synthetic demo data

trials.json format (list of dicts):
  [{"mode": "pick"|"handover", "success": true, "cycle_time_s": 10.4,
    "pose_error_m": 0.003, "planning_time_s": 0.32, "collisions": 0}, ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path


def summarize(trials: list[dict]) -> dict[str, dict]:
    by_mode: dict[str, list[dict]] = {}
    for t in trials:
        by_mode.setdefault(t.get('mode', 'pick'), []).append(t)
    report = {}
    for mode, rows in by_mode.items():
        n = len(rows)
        ok = [r for r in rows if r.get('success')]
        report[mode] = {
            'trials': n,
            'success_rate': round(100.0 * len(ok) / n, 2) if n else 0.0,
            'mean_cycle_s': round(statistics.mean(r['cycle_time_s'] for r in rows), 3) if n else 0.0,
            'p95_cycle_s': round(sorted(r['cycle_time_s'] for r in rows)[int(0.95 * (n - 1))], 3) if n else 0.0,
            'mean_pose_error_mm': round(1000 * statistics.mean(r.get('pose_error_m', 0.0) for r in rows), 2) if n else 0.0,
            'mean_planning_s': round(statistics.mean(r.get('planning_time_s', 0.0) for r in rows), 3) if n else 0.0,
            'collisions': sum(int(r.get('collisions', 0)) for r in rows),
        }
    return report


def write_csv(report: dict[str, dict], path: Path) -> None:
    fields = ['mode', 'trials', 'success_rate', 'mean_cycle_s', 'p95_cycle_s',
              'mean_pose_error_mm', 'mean_planning_s', 'collisions']
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode, row in report.items():
            writer.writerow({'mode': mode, **row})


def demo_trials(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(50):
        ok = rng.random() < 0.94
        rows.append({'mode': 'pick', 'success': ok,
                     'cycle_time_s': round(rng.uniform(8.5, 12.0), 3),
                     'pose_error_m': round(rng.uniform(0.001, 0.005), 4),
                     'planning_time_s': round(rng.uniform(0.15, 0.55), 3),
                     'collisions': 0})
    for i in range(30):
        ok = rng.random() < 0.90
        rows.append({'mode': 'handover', 'success': ok,
                     'cycle_time_s': round(rng.uniform(11.0, 15.5), 3),
                     'pose_error_m': round(rng.uniform(0.002, 0.006), 4),
                     'planning_time_s': round(rng.uniform(0.25, 0.80), 3),
                     'collisions': 0})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, help='JSON file with trial records')
    parser.add_argument('--output', type=Path, default=Path('eval_summary.csv'))
    parser.add_argument('--demo', action='store_true', help='use synthetic demo data')
    args = parser.parse_args()
    trials = demo_trials() if args.demo else json.loads(args.input.read_text(encoding='utf-8'))
    report = summarize(trials)
    write_csv(report, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'CSV written to {args.output}')


if __name__ == '__main__':
    main()
