#!/usr/bin/env python3
"""M6 Gazebo physics re-run analyzer (stdlib only).

Consumes ``m6_trials.jsonl`` emitted by ``m6_trial_runner.py`` and produces:
  * ``results/m6_summary.csv`` / ``.json``
  * ``results/M6_REPORT.md`` / ``.html``
with an explicit comparison against the L1/V2 kinematic-proxy baseline on the
same N0-N3 domains and pre-registered acceptance checks from ``config.py``.

No results are ever synthesized: when no Gazebo trial file is present the
report states "NOT RUN" clearly and exits with status 0 (``--strict`` exits 2).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import config as m6  # noqa: E402


def load_trials(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_l1_baseline() -> dict[str, dict]:
    """Read the committed L1/V2 proxy summary if available."""
    p = ROOT / 'experiments' / 'l1_single_arm' / 'results' / 'l1_summary.json'
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding='utf-8'))
    out: dict[str, dict] = {}
    if isinstance(raw, list):
        for row in raw:
            if row.get('policy') == 'V2':
                out[row['domain']] = row
    elif isinstance(raw, dict):
        for key, val in raw.items():
            if isinstance(val, dict) and 'success_rate' in val:
                out[key] = val
            elif isinstance(val, list):
                for row in val:
                    if row.get('policy') == 'V2':
                        out[row.get('domain', key)] = row
    return out


def summarize(rows: list[dict]) -> dict[str, dict]:
    by_dom: dict[str, list[dict]] = {}
    for r in rows:
        by_dom.setdefault(r.get('domain', 'N0'), []).append(r)
    out = {}
    for dom in sorted(m6.DOMAINS):
        rs = by_dom.get(dom, [])
        if not rs:
            out[dom] = {'trials': 0, 'status': 'NOT_RUN'}
            continue
        ok = [r for r in rs if r.get('success')]
        errs = [float(r.get('pose_error_mm', 0.0)) for r in rs
                if r.get('pose_error_mm') is not None]
        cycles = [float(r.get('cycle_time_s', 0.0)) for r in rs
                  if r.get('cycle_time_s') is not None]
        depths = [r['depth']['stddev_m'] for r in rs
                  if isinstance(r.get('depth'), dict) and r['depth'].get('stddev_m') is not None]
        ft_peaks = [float(r.get('peak_wrench_n')) for r in rs
                    if r.get('peak_wrench_n') is not None]
        cfg = m6.DOMAINS[dom]
        out[dom] = {
            'status': 'PASS_COLLECTION' if len(rs) >= m6.ACCEPTANCE['min_trials_per_domain']
                      else 'INSUFFICIENT_SAMPLES',
            'trials': len(rs),
            'success_rate': round(100.0 * len(ok) / len(rs), 2),
            'mean_pose_error_mm': round(statistics.mean(errs), 3) if errs else None,
            'mean_cycle_s': round(statistics.mean(cycles), 3) if cycles else None,
            'depth_stddev_m': round(statistics.mean(depths), 6) if depths else None,
            'depth_stddev_expected_m': cfg.depth_stddev_m,
            'depth_stddev_relative_err': (
                round(abs(statistics.mean(depths) - cfg.depth_stddev_m) / cfg.depth_stddev_m, 3)
                if depths and cfg.depth_stddev_m > 0 else None),
            'peak_wrench_n': round(statistics.mean(ft_peaks), 4) if ft_peaks else None,
            'ft_force_stddev_expected_n': cfg.ft_force_stddev_n,
            'gazebo_errors': sum(1 for r in rs if r.get('failure_reason') == 'GAZEBO_ERROR'),
            'failure_reasons': {
                k: sum(1 for r in rs if r.get('failure_reason') == k)
                for k in sorted({str(r.get('failure_reason')) for r in rs})
            },
        }
    return out


def acceptance_checks(summary: dict[str, dict], l1: dict[str, dict]) -> list[dict]:
    checks = []
    for dom, row in summary.items():
        if row['trials'] < m6.ACCEPTANCE['min_trials_per_domain']:
            checks.append({'domain': dom, 'check': 'sample_size', 'pass': False,
                           'detail': f"{row['trials']} < {m6.ACCEPTANCE['min_trials_per_domain']}"})
            continue
        rel = row.get('depth_stddev_relative_err')
        checks.append({
            'domain': dom, 'check': 'depth_noise_fidelity',
            'pass': rel is not None and rel <= m6.ACCEPTANCE['depth_stddev_relative_err_max'],
            'detail': f"rel_err={rel}",
        })
        checks.append({
            'domain': dom, 'check': 'gazebo_service_health',
            'pass': row['gazebo_errors'] == 0,
            'detail': f"errors={row['gazebo_errors']}",
        })
        if dom in l1 and 'success_rate' in l1[dom]:
            gap = abs(row['success_rate'] - float(l1[dom]['success_rate']))
            checks.append({
                'domain': dom, 'check': 'proxy_gap',
                'pass': gap <= m6.ACCEPTANCE['proxy_success_gap_max_pp'],
                'detail': f"gap={gap:.2f}pp vs L1/V2",
            })
    return checks


def write_csv(summary: dict[str, dict], path: Path) -> None:
    fields = ['domain', 'status', 'trials', 'success_rate', 'mean_pose_error_mm',
              'mean_cycle_s', 'depth_stddev_m', 'depth_stddev_expected_m',
              'depth_stddev_relative_err', 'peak_wrench_n', 'gazebo_errors']
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for dom, row in summary.items():
            w.writerow({'domain': dom, **{k: row.get(k) for k in fields[1:]}})


def render(summary: dict[str, dict], l1: dict[str, dict], checks: list[dict],
           n_rows: int) -> tuple[str, str]:
    ran = n_rows > 0
    lines = [
        '# M6 · Gazebo 刚体动力学复跑报告',
        '',
        '> 环境：WSL2 Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic (ODE quickstep, 1 kHz)',
        '> 口径：与 L1/V2 同一 `EPISODE_SEED=20261228`、同一 N0–N3 域随机化参数与失败判定字段。',
        '',
        '## 1. 执行状态',
        '',
        (f'已采集 **{n_rows}** 条 Gazebo 物理试验记录。'
         if ran else '**尚未采集 Gazebo 物理试验记录（NOT RUN）**。'
         'M6 的安装、编译与复跑脚本已就绪，需在 WSL2 Ubuntu 22.04 终端按 '
         '`docs/M6_GAZEBO.md` 执行后回填本报告。本报告不生成任何虚构的仿真数据。'),
        '',
        '## 2. 物理模型增量（相对 L1 代理仿真）',
        '',
        '| 维度 | L1 代理 | M6 Gazebo |',
        '|---|---|---|',
        '| 动力学 | 解析运动学 + 摩擦锥近似 | ODE quickstep, 1 kHz, 60 次迭代, 接触求解 |',
        '| 摩擦 | `required_grip_force` 公式 | SDF `<mu>/<mu2>` 分档 0.30/0.45/0.60/0.75，逐 episode 实例化 |',
        '| 柔性接触 | 阈值判定 | 指垫 `<kp>2e6</kp><kd>600</kd><max_vel>0.02</max_vel>`，桌/料盘不同刚度 |',
        '| 深度噪声 | 高斯位姿扰动 + 空洞率 | D435i 类深度相机 `gaussian stddev` 按域 0.8–4.5 mm + 后处理孔洞统计 |',
        '| 力传感 | 夹持力命令值 | 腕部 6 维 F/T 传感器 100 Hz，噪声 0.02–0.25 N，采集接触峰值 |',
        '',
        '## 3. N0–N3 分域结果',
        '',
        '| 域 | 状态 | 样本 | M6 成功率 | L1/V2 成功率 | 位姿误差 mm | 深度 σ(实测/配置) m | 接触力峰值 N |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for dom, row in summary.items():
        l1r = l1.get(dom, {}).get('success_rate')
        lines.append(
            f"| {dom} | {row['status']} | {row['trials']} | "
            f"{str(row.get('success_rate')) + '%' if row['trials'] else '—'} | "
            f"{str(l1r) + '%' if l1r is not None else '—'} | "
            f"{row.get('mean_pose_error_mm', '—')} | "
            f"{row.get('depth_stddev_m', '—')} / {row.get('depth_stddev_expected_m', '—')} | "
            f"{row.get('peak_wrench_n', '—')} |")
    lines += ['', '## 4. 预注册验收门禁', '']
    if checks:
        lines += ['| 域 | 检查项 | 结果 | 详情 |', '|---|---|---|---|']
        for c in checks:
            lines.append(f"| {c['domain']} | {c['check']} | "
                         f"{'通过' if c['pass'] else '未通过'} | {c['detail']} |")
    else:
        lines.append('待采集数据后自动执行。')
    lines += [
        '',
        '## 5. 复现命令',
        '',
        '```powershell',
        '# Windows PowerShell（以管理员身份运行，需已安装 WSL2 Ubuntu-22.04）',
        'D:\\dual_arm_grasp\\scripts\\m6_run_windows.ps1',
        '```',
        '',
        '报告生成：`python experiments/m6_gazebo/analyze.py --strict`',
        '',
    ]
    md = '\n'.join(lines)
    html_parts: list[str] = []
    in_code = False
    table_row_idx = 0
    for line in lines:
        esc = (line.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
        if line.startswith('```'):
            html_parts.append('<pre>' if not in_code else '</pre>')
            in_code = not in_code
        elif in_code:
            html_parts.append(esc)
        elif line.startswith('## '):
            html_parts.append(f'<h2>{esc[3:]}</h2>')
        elif line.startswith('# '):
            html_parts.append(f'<h1>{esc[2:]}</h1>')
        elif line.startswith('|'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if all(set(c) <= set('-: ') for c in cells):
                continue
            if table_row_idx == 0:
                tag = 'th'
            else:
                tag = 'td'
            table_row_idx += 1
            html_parts.append('<tr>' + ''.join(f'<{tag}>{c}</{tag}>' for c in cells) + '</tr>')
        elif line.startswith('> '):
            html_parts.append(f'<blockquote>{esc[2:]}</blockquote>')
        elif line.strip():
            html_parts.append(f'<p>{esc}</p>')
    # Group consecutive <tr> rows into tables
    grouped: list[str] = []
    for part in html_parts:
        if part.startswith('<tr>'):
            if grouped and grouped[-1].startswith('<table>'):
                grouped[-1] += part
            else:
                grouped.append('<table>' + part)
        else:
            if grouped and grouped[-1].startswith('<table>'):
                grouped[-1] += '</table>'
                table_row_idx = 0
            grouped.append(part)
    if grouped and grouped[-1].startswith('<table>'):
        grouped[-1] += '</table>'
    html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<title>M6 Gazebo 刚体动力学复跑报告</title>'
            '<style>body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:980px;'
            'margin:32px auto;padding:0 20px;color:#1f2430;line-height:1.6}'
            'table{border-collapse:collapse;width:100%;margin:12px 0}'
            'th,td{border:1px solid #d6dbe5;padding:7px 10px;text-align:left}'
            'th{background:#eef2f8}pre{background:#f5f7fb;padding:12px;border-radius:6px;'
            'overflow:auto}blockquote{border-left:3px solid #1f3864;margin:8px 0;'
            'padding:4px 12px;color:#4a5568}h1,h2{color:#1f3864}</style>'
            + '\n'.join(grouped) + '</html>')
    return md, html


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path,
                    default=HERE / 'results' / 'm6_trials.jsonl')
    ap.add_argument('--output-dir', type=Path, default=HERE / 'results')
    ap.add_argument('--strict', action='store_true',
                    help='exit 2 when no trials or acceptance checks fail')
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_trials(args.input)
    summary = summarize(rows)
    l1 = load_l1_baseline()
    checks = acceptance_checks(summary, l1)
    (args.output_dir / 'm6_summary.json').write_text(
        json.dumps({'summary': summary, 'l1_baseline': l1, 'checks': checks},
                   indent=2, ensure_ascii=False), encoding='utf-8')
    write_csv(summary, args.output_dir / 'm6_summary.csv')
    md, html = render(summary, l1, checks, len(rows))
    (args.output_dir / 'M6_REPORT.md').write_text(md, encoding='utf-8')
    (args.output_dir / 'M6_REPORT.html').write_text(html, encoding='utf-8')
    print(json.dumps({'trials': len(rows), 'summary': summary, 'checks': checks},
                     indent=2, ensure_ascii=False))
    if args.strict and (not rows or any(not c['pass'] for c in checks)):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
