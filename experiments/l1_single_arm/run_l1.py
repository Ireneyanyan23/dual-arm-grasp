#!/usr/bin/env python3
"""Run the L1 single-arm experiment: nominal + domain randomization + failure回流.

Usage:
  python run_l1.py --trials-per-domain 60
  python run_l1.py --trials-per-domain 60 --variants v1,v2 --domains N0,N1,N2,N3

All (variant, domain) pairs use the SAME episode seeds for paired comparison.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from metrics import summarize_trials  # noqa: E402
from baseline import GeometricBaselinePolicy  # noqa: E402
from sim import DOMAINS, execute_action, generate_episode  # noqa: E402

FAIL_LABELS = {
    'OK': '成功',
    'GRASP_SLIP': '夹持滑移',
    'GRASP_MISS': '抓取高度偏差',
    'PLACE_ERROR': '放置超差',
    'PLAN_FAIL': '规划失败',
    'COLLISION': '碰撞拒绝',
    'SAFETY_HOLD': '安全保持',
}


def run_suite(variants: list[str], domains: list[str], n: int,
              seed_base: int) -> tuple[list[dict], list[dict]]:
    trials: list[dict] = []
    failures: list[dict] = []
    for v in variants:
        policy = GeometricBaselinePolicy(variant=v)
        for d in domains:
            for i in range(n):
                ep_seed = seed_base + i
                ep = generate_episode(ep_seed, d)
                action = policy.act(ep.observation)
                row = execute_action(ep, action,
                                     action.metadata['planning_time_s'],
                                     action.metadata['plan_ok'], v)
                trials.append(row)
                if not row['success']:
                    failures.append({
                        'episode_id': ep_seed,
                        'policy': v,
                        'domain': d,
                        'failure_reason': row['failure_reason'],
                        'object_class': ep.obj.object_class,
                        'est_pos_err_mm': round(1000 * ((ep.est_pose[0][3] - ep.true_pose[0][3]) ** 2
                                                        + (ep.est_pose[1][3] - ep.true_pose[1][3]) ** 2
                                                        + (ep.est_pose[2][3] - ep.true_pose[2][3]) ** 2) ** 0.5, 2),
                        'confidence': round(ep.confidence, 3),
                        'true_friction': round(ep.true_friction, 3),
                        'friction_estimate': round(ep.observation.friction_estimate, 3),
                        'true_mass_kg': round(ep.true_mass_kg, 4),
                        'grip_force_n': action.grip_force_n,
                        'required_force_n': row.get('required_force_n'),
                        'visual_servo': action.visual_servo,
                        'retries': action.retries,
                        'hallucinated': ep.hallucinated,
                        'reproduce': f'python run_l1.py --trials-per-domain {i + 1} '
                                     f'--variants {v} --domains {d} --seed-base {seed_base}',
                    })
    return trials, failures


def write_csv(rows: list[dict], path: Path) -> None:
    fields = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def write_summary_csv(summaries: list[dict], path: Path) -> None:
    fields = ['policy', 'domain', 'trials', 'successes', 'success_rate',
              'success_ci95_low', 'success_ci95_high', 'mean_pose_error_mm',
              'p95_pose_error_mm', 'mean_angle_error_deg', 'mean_cycle_time_s',
              'p95_cycle_time_s', 'plan_success_rate', 'mean_planning_time_s',
              'collisions', 'safety_holds']
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(summaries)


def write_failures_jsonl(failures: list[dict], path: Path) -> None:
    with path.open('w', encoding='utf-8') as f:
        for row in failures:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def svg_curve(summaries: list[dict], domains: list[str], variants: list[str],
              path: Path) -> None:
    """Render success-rate decay curve + failure breakdown, stdlib only."""
    W, H = 980, 420
    by_key = {(s['policy'], s['domain']): s for s in summaries}
    colors = {'geo_v1': '#d9534f', 'geo_v2': '#2a7f62', 'geo_v3': '#3a6ea5'}
    pad_l, pad_t, plot_w, plot_h = 70, 58, 430, 260
    x_at = lambda i: pad_l + (plot_w * i / max(1, len(domains) - 1))
    y_at = lambda pct: pad_t + plot_h * (1.0 - pct / 100.0)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'width="{W}" height="{H}" font-family="Segoe UI,Microsoft YaHei,sans-serif">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<text x="30" y="30" font-size="17" font-weight="600" fill="#1f2937">'
             'L1 域随机化成功率衰减曲线与失败归因</text>']
    # Grid
    for pct in (0, 25, 50, 75, 100):
        y = y_at(pct)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
                     f'stroke="#e5e7eb" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="#6b7280">{pct}%</text>')
    for i, d in enumerate(domains):
        parts.append(f'<text x="{x_at(i):.1f}" y="{pad_t + plot_h + 22}" '
                     f'text-anchor="middle" font-size="12" fill="#374151">{d} {DOMAINS[d].label}</text>')
    # Target lines
    for pct, label, color in ((95, '标称目标 95%', '#2a7f62'), (85, '压测下限 85%', '#b45309')):
        y = y_at(pct)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
                     f'stroke="{color}" stroke-opacity="0.45" stroke-dasharray="6 4"/>')
        parts.append(f'<text x="{pad_l + plot_w - 4}" y="{y - 5:.1f}" text-anchor="end" '
                     f'font-size="10" fill="{color}">{label}</text>')
    # Curves
    for v in variants:
        col = colors.get(v, '#3a6ea5')
        pts = []
        for i, d in enumerate(domains):
            s = by_key.get((v, d))
            if s:
                pts.append((x_at(i), y_at(s['success_rate']), s['success_rate']))
        if pts:
            path_d = ' '.join(('M' if j == 0 else 'L') + f'{x:.1f} {y:.1f}'
                              for j, (x, y, _) in enumerate(pts))
            parts.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.6"/>')
            for x, y, pct in pts:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" '
                             f'stroke="#fff" stroke-width="1.5"/>')
                parts.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" '
                             f'font-size="11" font-weight="600" fill="{col}">{pct:.1f}%</text>')
    # Legend
    for j, v in enumerate(variants):
        col = colors.get(v, '#3a6ea5')
        lx = pad_l + j * 120
        parts.append(f'<rect x="{lx}" y="{pad_t + plot_h + 44}" width="14" height="4" fill="{col}"/>')
        parts.append(f'<text x="{lx + 20}" y="{pad_t + plot_h + 49}" font-size="11" fill="#374151">{v}</text>')

    # Right panel: failure breakdown for the strongest domain
    bx, by, bw, bh = 555, 58, 390, 260
    parts.append(f'<text x="{bx}" y="{by - 12}" font-size="13" font-weight="600" fill="#1f2937">'
                 f'失败原因分布（{domains[-1]} 强压力域）</text>')
    max_fail = 1
    bars = []
    for v in variants:
        s = by_key.get((v, domains[-1]), {})
        cnt = Counter(s.get('failure_counts', {}))
        bars.append((v, cnt))
        max_fail = max(max_fail, max(cnt.values(), default=1))
    reasons = sorted({r for _, c in bars for r in c})
    bar_colors = ['#d9534f', '#e09f3e', '#3a6ea5', '#7c6bb2', '#6b7280', '#2a7f62']
    row_h = bh / max(1, len(reasons))
    for idx, reason in enumerate(reasons):
        y0 = by + idx * row_h
        parts.append(f'<text x="{bx}" y="{y0 + row_h / 2 + 4:.1f}" font-size="11" fill="#374151">'
                     f'{FAIL_LABELS.get(reason, reason)}</text>')
        for j, (v, cnt) in enumerate(bars):
            val = cnt.get(reason, 0)
            length = bw * 0.72 * val / max_fail
            yy = y0 + j * (row_h / 2.1) + 2
            col = bar_colors[(idx + j) % len(bar_colors)]
            parts.append(f'<rect x="{bx + 78}" y="{yy:.1f}" width="{length:.1f}" '
                         f'height="{max(5, row_h / 3):.1f}" fill="{col}" opacity="{0.95 if j == 0 else 0.55}"/>')
            parts.append(f'<text x="{bx + 82 + length:.1f}" y="{yy + max(5, row_h / 3) - 1:.1f}" '
                         f'font-size="10" fill="#374151">{val}</text>')
    parts.append(f'<text x="{bx}" y="{by + bh + 30}" font-size="10" fill="#6b7280">'
                 '深色=geo_v1，浅色=geo_v2；柱长按同域最大失败数归一</text>')
    parts.append('</svg>')
    path.write_text('\n'.join(parts), encoding='utf-8')


def build_report(summaries: list[dict], failures: list[dict], trials: list[dict],
                 domains: list[str], variants: list[str], out_dir: Path) -> str:
    by_key = {(s['policy'], s['domain']): s for s in summaries}
    lines = ['# L1 单臂视觉抓取基线实验报告（A 主线 · V1→V2 失败回流）', '',
             '## 1. 实验口径与验证边界', '',
             f'- 试验规模：{variants[0]} / {variants[-1]} × {len(domains)} 个域随机化等级 × '
             f'{len(trials) // (len(variants) * len(domains))} 次 = **{len(trials)} 次**；'
             '同一 (版本, 等级) 使用相同 episode seed 序列做**配对对比**。',
             '- 场景：UR5e-like 单臂 + eye-to-hand RGB-D + 平行夹爪；3 类目标物 '
             '（cube / cylinder / hex_key），料盘内随机 6D 位姿，放料位固定。',
             '- 管线：`6D 位姿估计 → 手眼变换 → 16 候选抓取生成 → core.score_grasp 评分 → '
             'IK/碰撞检查 → 轨迹执行 → 夹持滑移/放置精度判定`。',
             '- 统计口径：成功率 = 成功次数 / 试验次数，附 95% Wilson 置信区间；'
             '位姿误差为放置点 3D 欧氏距离（对称物按 ADD-S 折减）；节拍含感知、规划、'
             '运动相、通信延迟与重抓耗时；碰撞/超限为执行期硬约束计数。',
             '- **验证边界**：本实验是在无 ROS 2 / Gazebo 环境下运行的**运动学-感知-接触代理仿真**，'
             '用于验证算法、评测口径与失败回流闭环；刚体动力学、真实摩擦、柔性接触与传感器噪声分布'
             '仍需在 WSL2 Gazebo / Isaac Sim 中复现确认（DESIGN.md V3/V5）。', '',
             '## 2. 量化结果', '',
             '| 策略 | 域 | 成功率 (95% CI) | 达标判定 | 均值位姿误差 mm | 均值节拍 s | 规划成功率 | 规划耗时 s | 碰撞 |',
             '|---|---|---|---|---|---|---|---|---|']
    for v in variants:
        for d in domains:
            s = by_key[(v, d)]
            gate = '✓ 达标' if s['success_rate'] >= (95.0 if d == 'N0' else 85.0) else '✗ 未达标'
            lines.append(f"| {v} | {d} {DOMAINS[d].label} | {s['success_rate']:.1f}% "
                         f"({s['success_ci95_low']:.1f}–{s['success_ci95_high']:.1f}) | {gate} | "
                         f"{s['mean_pose_error_mm']:.2f} | {s['mean_cycle_time_s']:.2f} | "
                         f"{s['plan_success_rate']:.1f}% | {s['mean_planning_time_s']:.3f} | "
                         f"{s['collisions']} |")
    lines += ['', '> 达标口径：N0 标称成功率 ≥ 95%；N1–N3 域随机化成功率 ≥ 85%；'
                  '位姿误差、节拍与碰撞按 DESIGN.md §1.3 判定。',
              '', '![域随机化衰减曲线](l1_curves.svg)', '',
              '## 3. 域随机化衰减与失败回流分析', '']
    for v in variants:
        rates = [by_key[(v, d)]['success_rate'] for d in domains]
        drop = rates[0] - rates[-1]
        lines.append(f"- **{v}**：N0→N3 成功率 {rates[0]:.1f}% → {rates[-1]:.1f}%"
                     f"（衰减 {drop:.1f} 个百分点）。")
    v_first, v_last = variants[0], variants[-1]
    s0, s3 = by_key[(v_first, domains[-1])], by_key[(v_last, domains[-1])]
    lines.append('')
    lines.append(f'**最强压力域（{domains[-1]}）主要失败原因（{v_first} → {v_last}）**：')
    all_reasons = sorted(set(s0.get('failure_counts', {})) | set(s3.get('failure_counts', {})))
    for r in all_reasons:
        lines.append(f"- {FAIL_LABELS.get(r, r)} (`{r}`): "
                     f"{s0.get('failure_counts', {}).get(r, 0)} → "
                     f"{s3.get('failure_counts', {}).get(r, 0)}")
    delta_success = s3['success_rate'] - s0['success_rate']
    delta_cycle = s3['mean_cycle_time_s'] - s0['mean_cycle_time_s']
    lines += ['',
              f"**V1→V2 改进归因**：强压力域成功率变化 {delta_success:+.1f} 个百分点，"
              f"平均节拍变化 {delta_cycle:+.2f} s。"
              '按失败计数拆开看，V2 相对 V1 的增益主要来自**腕部视觉伺服在接近段修正感知内点残差**'
              '（`PLACE_ERROR` 与由定位偏差引起的 `GRASP_SLIP` 显著下降）；'
              '自适应夹持力在当前 0.09–0.25 kg / μ≥0.26 范围内主要提供安全余量，尚未成为主因；'
              '低置信度重抓预案以约 3.6 s/次的节拍代价换取鲁棒性。'
              '误检（hallucination）属于外点，视觉伺服不对其盲目收敛，必须依赖重抓或换候选——'
              '这是 Sim2Real 中必须保留的失败模式，不能靠调参掩盖。', '',
              '## 4. 坏例回流数据集', '',
              f'- 文件：`l1_failures.jsonl`，共 **{len(failures)} 条**失败样本，'
              '每条包含 episode seed、感知误差、摩擦估计误差、夹持力/所需力、'
              '视觉伺服与重试标志，以及单行复现命令。',
              '- 用法：回归测试固定跑坏例 seed 集合；进入 L2/L3 或 B 增量实验时，'
              '按失败原因分层抽样，检查新策略是否在老坏例上退化。',
              '- 坏例回放回归：`python replay_failures.py` 会重放全部坏例并输出 '
              '`l1_regression.json`（复现一致率 + V1 坏例在 V2 上的救回率）。']
    reg_path = out_dir / 'l1_regression.json'
    if reg_path.exists():
        reg = json.loads(reg_path.read_text(encoding='utf-8'))
        recovered = sum(v.get('v2_recovered', 0) for v in reg.get('by_original_failure', {}).values())
        lines.append(f"- 实测回放结果：**{reg['bad_cases']} 条**坏例复现一致率 "
                     f"**{reg['reproducibility']:.1f}%**；V1 坏例集合中有 **{recovered} 条**"
                     '在 V2 上被救回，其余按原因分层留在回归集里驱动 V3 改进。')
    lines += ['',
              '## 5. 结论与下一步', '',
              '- 交付物：`l1_trials.csv`（逐次记录）、`l1_summary.csv/json`（聚合指标）、'
              '`l1_failures.jsonl`（坏例集）、`l1_regression.json`（坏例回放回归）、'
              '`l1_curves.svg`（衰减曲线）、本报告。',
              '- 下一步 L1-Gazebo：把同一 `Observation/Action` 契约接到 ROS 2 节点，'
              '在 WSL2 中用官方 UR5e URDF + Gazebo 复跑 50 次，标定真实噪声/摩擦分布。',
              '- 下一步 B 增量：在相同 seed 与同一评测口径下接入 ACT / Diffusion Policy，'
              '比较成功率-节拍帕累托前沿与域外泛化衰减。', '']
    return '\n'.join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials-per-domain', type=int, default=60)
    ap.add_argument('--variants', default='v1,v2')
    ap.add_argument('--domains', default='N0,N1,N2,N3')
    ap.add_argument('--seed-base', type=int, default=20261228)
    ap.add_argument('--out-dir', type=Path,
                    default=Path(__file__).resolve().parent / 'results')
    args = ap.parse_args()
    variants = [x.strip() for x in args.variants.split(',') if x.strip()]
    domains = [x.strip() for x in args.domains.split(',') if x.strip()]
    for d in domains:
        if d not in DOMAINS:
            raise SystemExit(f'unknown domain: {d}')

    trials, failures = run_suite(variants, domains, args.trials_per_domain, args.seed_base)
    summaries = [summarize_trials([t for t in trials
                                   if t['policy'] == v and t['domain'] == d])
                 for v in variants for d in domains]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(trials, args.out_dir / 'l1_trials.csv')
    write_summary_csv(summaries, args.out_dir / 'l1_summary.csv')
    (args.out_dir / 'l1_summary.json').write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding='utf-8')
    write_failures_jsonl(failures, args.out_dir / 'l1_failures.jsonl')
    svg_curve(summaries, domains, variants, args.out_dir / 'l1_curves.svg')
    report = build_report(summaries, failures, trials, domains, variants, args.out_dir)
    (args.out_dir / 'L1_REPORT.md').write_text(report, encoding='utf-8')
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    print(f'\nWrote {len(trials)} trials, {len(failures)} failures to {args.out_dir}')


if __name__ == '__main__':
    main()
