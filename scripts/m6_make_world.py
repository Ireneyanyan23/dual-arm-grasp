#!/usr/bin/env python3
"""Emit a domain-specific M6 Gazebo world (depth noise + solver iterations)."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / 'm6_gazebo'))
import config as m6  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--domain', choices=sorted(m6.DOMAINS), required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    cfg = m6.DOMAINS[args.domain]
    src = (ROOT / 'src' / 'dual_arm_bringup' / 'worlds' / 'm6_workcell.sdf').read_text(
        encoding='utf-8')
    # Replace only the first <stddev> (overhead depth camera noise), leaving
    # bias_stddev and FT sensor noise untouched.
    out, n = re.subn(r'(<stddev>)[0-9.]+(</stddev>)',
                     lambda m: m.group(1) + f'{cfg.depth_stddev_m:.6f}' + m.group(2),
                     src, count=1)
    if n != 1:
        raise SystemExit('depth camera stddev tag not found in m6_workcell.sdf')
    out, n2 = re.subn(r'(<iterations>)[0-9]+(</iterations>)',
                      lambda m: m.group(1) + str(cfg.solver_iterations) + m.group(2),
                      out, count=1)
    if n2 != 1:
        raise SystemExit('ODE solver iterations tag not found')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(out, encoding='utf-8')
    print(f'[M6] {args.domain}: depth_stddev={cfg.depth_stddev_m}m, '
          f'iterations={cfg.solver_iterations} -> {args.output}')


if __name__ == '__main__':
    main()
