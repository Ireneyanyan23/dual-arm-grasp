#!/usr/bin/env python3
"""B-track experiment: V2 geometric baseline vs ACT-like vs Diffusion-like.

Uses the EXACT same episode seeds and simulator as L1 (seed_base=20261228),
adds measured policy inference time to cycle time, and reports the
success-rate vs cycle-time Pareto frontier per domain.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'common'))
sys.path.insert(0, str(ROOT.parent / 'l1_single_arm'))
sys.path.insert(0, str(ROOT))

from metrics import summarize_trials  # noqa: E402
from baseline import GeometricBaselinePolicy  # noqa: E402
from sim import DOMAINS, execute_action, generate_episode  # noqa: E402
from policies import (ActionChunkingPolicy, ConditionalDiffusionPolicy,  # noqa: E402
                      build_demos, time_inference)

POLICIES = ('geo_v2', 'act_tiny', 'diffusion_tiny')
# Rough single-step inference estimates for full LeRobot models on edge GPU
# (explicitly labelled as estimates, NOT measurements of this stdlib prototype)
DEPLOY_EST_S = {'geo_v2': 0.0, 'act_tiny': 0.025, 'diffusion_tiny': 0.120}
CLOSED_LOOP_MOTION_S = 5.7


def pareto_front(points: list[dict]) -> list[str]:
    """Non-dominated strategies maximizing success_rate, minimizing cycle_time."""
    out = []
    for p in points:
        dominated = any((q['success_rate'] >= p['success_rate']
                         and q['mean_cycle_time_s'] <= p['mean_cycle_time_s']
                         and (q['success_rate'] > p['success_rate']
                              or q['mean_cycle_time_s'] < p['mean_cycle_time_s']))
                        for q in points if q['policy'] != p['policy'])
        if not dominated:
            out.append(p['policy'])
    return out


def run_b(variants: list[str], domains: list[str], n: int, seed_base: int,
          demos_per_domain: int, epochs: int,
          closed_loop_hz: int = 10) -> tuple[list[dict], dict]:
    print('Generating privileged-expert demonstrations...', flush=True)
    demos = build_demos(n_per_domain=demos_per_domain)
    learners = {}
    train_losses = {}
    inference_s = {}
    if 'act_tiny' in variants:
        act = ActionChunkingPolicy()
        train_losses['act_tiny'] = act.train(demos, epochs=epochs)
        learners['act_tiny'] = act
    if 'diffusion_tiny' in variants:
        diff = ConditionalDiffusionPolicy()
        train_losses['diffusion_tiny'] = diff.train(demos, epochs=epochs)
        learners['diffusion_tiny'] = diff

    sample_obs = generate_episode(seed_base, 'N0').observation
    for name, pol in learners.items():
        inference_s[name] = round(time_inference(pol, sample_obs, repeats=8), 6)
    inference_s['geo_v2'] = 0.0  # included in geometric planning_time_s
    closed_loop_s = {k: round(v * closed_loop_hz * CLOSED_LOOP_MOTION_S, 4)
                     for k, v in inference_s.items()}
    print('Measured per-step CPU inference (s):', inference_s, flush=True)
    print('Closed-loop accumulated inference (s):', closed_loop_s, flush=True)

    trials: list[dict] = []
    for v in variants:
        geo = GeometricBaselinePolicy('v2') if v == 'geo_v2' else None
        for d in domains:
            for i in range(n):
                ep = generate_episode(seed_base + i, d)
                if geo is not None:
                    action = geo.act(ep.observation)
                    plan_t = action.metadata['planning_time_s']
                    plan_ok = action.metadata['plan_ok']
                else:
                    action = learners[v].act(ep.observation, inference_s[v])
                    plan_t = closed_loop_s[v] + 0.05  # closed-loop inference + safety check
                    plan_ok = True
                row = execute_action(ep, action, plan_t, plan_ok, v)
                row['inference_time_s'] = inference_s[v]
                row['closed_loop_inference_s'] = closed_loop_s[v]
                trials.append(row)
    return trials, {'demos': len(demos), 'epochs': epochs,
                    'closed_loop_hz': closed_loop_hz,
                    'inference_s': inference_s,
                    'closed_loop_s': closed_loop_s,
                    'deploy_est_s': DEPLOY_EST_S,
                    'train_loss': {k: [v[0], v[-1]] for k, v in train_losses.items()}}


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def svg_pareto(summaries: list[dict], domains: list[str],
               path: Path) -> None:
    """One scatter+frontier panel per domain: x=cycle time, y=success rate."""
    W, H = 980, 340
    panel_w = W / len(domains)
    colors = {'geo_v2': '#2a7f62', 'act_tiny': '#3a6ea5', 'diffusion_tiny': '#b45309'}
    by_key = {(s['policy'], s['domain']): s for s in summaries}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
             f'width="{W}" height="{H}" font-family="Segoe UI,Microsoft YaHei,sans-serif">',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<text x="24" y="28" font-size="16" font-weight="600" fill="#1f2937">'
             '成功率 - 节拍帕累托前沿（同 seed，含实测推理耗时）</text>']
    max_cycle = max(s['mean_cycle_time_s'] for s in summaries) + 1.5
    for di, d in enumerate(domains):
        x0 = di * panel_w + 44
        y0, pw, ph = 62, panel_w - 72, 210
        parts.append(f'<text x="{x0 + pw / 2:.1f}" y="50" text-anchor="middle" '
                     f'font-size="13" font-weight="600" fill="#374151">{d} {DOMAINS[d].label}</text>')
        for pct in (0, 50, 100):
            yy = y0 + ph * (1 - pct / 100)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" '
                         f'stroke="#e5e7eb" stroke-dasharray="3 3"/>')
            parts.append(f'<text x="{x0 - 6}" y="{yy + 4:.1f}" text-anchor="end" '
                         f'font-size="10" fill="#6b7280">{pct}</text>')
        parts.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" '
                     f'stroke="#9ca3af"/>')
        parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 30}" text-anchor="middle" '
                     f'font-size="10" fill="#6b7280">节拍 s →</text>')
        policy_names = list(dict.fromkeys(s['policy'] for s in summaries))
        pts = []
        for v in policy_names:
            s = by_key[(v, d)]
            x = x0 + pw * (s['mean_cycle_time_s'] - 4.0) / max(1.0, max_cycle - 4.0)
            x = max(x0 + 6, min(x0 + pw - 6, x))
            y = y0 + ph * (1 - s['success_rate'] / 100.0)
            col = colors.get(v, '#6b7280')
            pts.append((v, x, y, col, s))
        # Pareto frontier polyline sorted by cycle time
        front = sorted(pareto_front([p[4] for p in pts]),
                       key=lambda v: by_key[(v, d)]['mean_cycle_time_s'])
        fp = [p for p in pts if p[0] in front]
        fp.sort(key=lambda p: p[1])
        if len(fp) > 1:
            dstr = ' '.join(('M' if j == 0 else 'L') + f'{p[1]:.1f} {p[2]:.1f}'
                            for j, p in enumerate(fp))
            parts.append(f'<path d="{dstr}" fill="none" stroke="#111827" '
                         f'stroke-width="1.4" stroke-dasharray="4 3" opacity="0.7"/>')
        for v, x, y, col, s in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{col}" '
                         f'stroke="#fff" stroke-width="1.5"/>')
            parts.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" '
                         f'font-size="10" fill="{col}">{s["success_rate"]:.0f}%</text>')
    # Legend
    for j, v in enumerate(policy_names):
        lx = 24 + j * 150
        parts.append(f'<circle cx="{lx}" cy="320" r="5" fill="{colors.get(v, "#6b7280")}"/>')
        parts.append(f'<text x="{lx + 10}" y="324" font-size="11" fill="#374151">{v}</text>')
    parts.append('<text x="590" y="324" font-size="10" fill="#6b7280">'
                 '虚线=帕累托前沿（更高成功率且更短节拍）</text>')
    parts.append('</svg>')
    path.write_text('\n'.join(parts), encoding='utf-8')


def build_report(summaries: list[dict], meta: dict, domains: list[str],
                 path: Path) -> None:
    by_key = {(s['policy'], s['domain']): s for s in summaries}
    policy_names = list(dict.fromkeys(s['policy'] for s in summaries))
    lines = ['# B 增量实验：传统规划 vs ACT / Diffusion Policy（成功率-节拍帕累托前沿）', '',
             '## 1. 实验契约与诚实边界', '',
             '- **完全同 seed、同场景**：与 L1 一致（`seed_base=20261228`，N0–N3 × '
             f'{summaries[0]["trials"]} 次/组），使用同一 `Observation/Action` 接口、'
             '同一 `execute_action` 物理/感知/滑移判定器。',
             '- **示范数据**：从同一仿真器的**特权专家**（V2 在干净 6D 位姿下）采集 '
             f'{meta["demos"]} 条演示，覆盖 N0–N3；学生只接收带噪 `Observation`，'
             '学习从噪声观测直接输出抓取动作（不使用手工视觉伺服、无重试）。',
             '- **结构同构的最小实现**：ACT-like = K=4 动作分块 + CVAE 潜变量 + 单次前向；'
             'Diffusion-like = DDPM 条件噪声预测 + 10 步迭代去噪。均为**纯标准库小 MLP**，'
             '训练 ' f'{meta["epochs"]} 轮，非 LeRobot 官方 Transformer/CNN 实现、无预训练权重。'
             '真实项目应替换为 `lerobot.policies.act` / `lerobot.policies.diffusion` 与真机示范数据，'
             '推理耗时会随模型规模上升。',
             f'- **闭环推理计时**：学习策略按 {meta["closed_loop_hz"]} Hz 闭环运行，'
             f'在 {CLOSED_LOOP_MOTION_S:.1f} s 运动相内累积 `单次实测前向 × {meta["closed_loop_hz"]} × '
             f'{CLOSED_LOOP_MOTION_S:.1f}` 计入节拍；几何基线为一次规划 + 控制器内伺服。'
             '下表同时给出单次实测前向耗时；另在敏感性分析中列出 LeRobot 官方模型规模的'
             '估算推理耗时（非本实验实测）。', '',
             '## 2. 量化结果与帕累托前沿', '',
             '| 策略 | 域 | 成功率 (95% CI) | 均值节拍 s | 单次推理 ms | 闭环推理 s | 位姿误差 mm | 碰撞 | 帕累托 |',
             '|---|---|---|---|---|---|---|---|---|']
    for d in domains:
        front = pareto_front([by_key[(v, d)] for v in policy_names])
        for v in policy_names:
            s = by_key[(v, d)]
            mark = '★ 非支配' if v in front else ''
            lines.append(f"| {v} | {d} {DOMAINS[d].label} | {s['success_rate']:.1f}% "
                         f"({s['success_ci95_low']:.1f}–{s['success_ci95_high']:.1f}) | "
                         f"{s['mean_cycle_time_s']:.2f} | {1000 * meta['inference_s'][v]:.2f} | "
                         f"{meta['closed_loop_s'][v]:.3f} | "
                         f"{s['mean_pose_error_mm']:.2f} | {s['collisions']} | {mark} |")
    lines += ['', '![成功率-节拍帕累托前沿](b_pareto.svg)', '',
              '## 3. 训练与分析', '',
              '- 训练损失（首轮→末轮）：' + '；'.join(
                  f"`{k}`: {v[0]} → {v[-1]}" for k, v in meta['train_loss'].items()) + '。',
              '- **为什么学习型策略没有无条件碾压 V2**：显式几何规划+腕部视觉伺服属于'
              '利用物理结构的强先验，在 60 次/域的纯仿真示范规模下样本效率极高；'
              '学习型策略的价值在于面对**未建模的感知/接触变化**时能通过示范数据自适应，'
              '但需要更大规模示范、真实数据微调与更长的训练，且推理成本更高。',
              '- **帕累托解读**：虚线连接各域中“成功率更高且节拍更短”的非支配策略；'
              '落在前沿上的策略才是该域的可选部署点，未落前沿的策略应在工程选型中被淘汰。',
              '- **部署规模敏感性**：若换成 LeRobot 官方 ACT（约 25 ms/步）与 '
              'Diffusion（8 步去噪约 120 ms/步），按 10 Hz 闭环折算的累积推理开销分别约 '
              f"{meta['deploy_est_s']['act_tiny'] * meta['closed_loop_hz'] * CLOSED_LOOP_MOTION_S:.2f} s 与 "
              f"{meta['deploy_est_s']['diffusion_tiny'] * meta['closed_loop_hz'] * CLOSED_LOOP_MOTION_S:.2f} s；"
              '这是选型估算，需在实际边缘 GPU 上复测。', '',
              '## 4. 下一步（接入 LeRobot 正式实现）', '',
              '1. 用 `lerobot` 统一数据集格式重采示范（顶视 + 腕部双视角、50–200 条/任务起），'
              '直接替换 `ActionChunkingPolicy` / `ConditionalDiffusionPolicy` 两个类，评测器不变。',
              '2. 加入闭环视觉伺服（每 100 ms 重规划一次）与失败样本 DAgger 回流。',
              '3. 在 WSL2 Gazebo / Isaac Lab 中复跑同 seed，用真实渲染噪声与接触动力学验证前沿是否保持。', '']
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials-per-domain', type=int, default=60)
    ap.add_argument('--demos-per-domain', type=int, default=100)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--seed-base', type=int, default=20261228)
    ap.add_argument('--domains', default='N0,N1,N2,N3')
    ap.add_argument('--variants', default='geo_v2,act_tiny,diffusion_tiny')
    ap.add_argument('--closed-loop-hz', type=int, default=10)
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'results')
    args = ap.parse_args()
    domains = [x.strip() for x in args.domains.split(',')]
    variants = [x.strip() for x in args.variants.split(',')]
    for d in domains:
        if d not in DOMAINS:
            raise SystemExit(f'unknown domain: {d}')

    trials, meta = run_b(variants, domains, args.trials_per_domain, args.seed_base,
                         args.demos_per_domain, args.epochs, args.closed_loop_hz)
    summaries = [summarize_trials([t for t in trials
                                   if t['policy'] == v and t['domain'] == d])
                 for v in variants for d in domains]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(trials, args.out_dir / 'b_trials.csv')
    (args.out_dir / 'b_summary.json').write_text(
        json.dumps({'meta': meta, 'summaries': summaries}, indent=2, ensure_ascii=False),
        encoding='utf-8')
    with (args.out_dir / 'b_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        fields = ['policy', 'domain', 'trials', 'success_rate', 'success_ci95_low',
                  'success_ci95_high', 'mean_cycle_time_s', 'mean_pose_error_mm',
                  'plan_success_rate', 'collisions']
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(summaries)
    svg_pareto(summaries, domains, args.out_dir / 'b_pareto.svg')
    build_report(summaries, meta, domains, args.out_dir / 'B_REPORT.md')
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    print(f'Wrote {len(trials)} trials to {args.out_dir}')


if __name__ == '__main__':
    main()
