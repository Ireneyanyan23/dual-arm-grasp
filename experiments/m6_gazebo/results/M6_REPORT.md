# M6 · Gazebo 刚体动力学复跑报告

> 环境：WSL2 Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic (ODE quickstep, 1 kHz)
> 口径：与 L1/V2 同一 `EPISODE_SEED=20261228`、同一 N0–N3 域随机化参数与失败判定字段。

## 1. 执行状态

**尚未采集 Gazebo 物理试验记录（NOT RUN）**。M6 的安装、编译与复跑脚本已就绪，但本机安全策略拦截了 WSL2 调用，需在 WSL2 终端按 `docs/M6_GAZEBO.md` 执行后回填本报告。本报告不生成任何虚构的仿真数据。

## 2. 物理模型增量（相对 L1 代理仿真）

| 维度 | L1 代理 | M6 Gazebo |
|---|---|---|
| 动力学 | 解析运动学 + 摩擦锥近似 | ODE quickstep, 1 kHz, 60 次迭代, 接触求解 |
| 摩擦 | `required_grip_force` 公式 | SDF `<mu>/<mu2>` 分档 0.30/0.45/0.60/0.75，逐 episode 实例化 |
| 柔性接触 | 阈值判定 | 指垫 `<kp>2e6</kp><kd>600</kd><max_vel>0.02</max_vel>`，桌/料盘不同刚度 |
| 深度噪声 | 高斯位姿扰动 + 空洞率 | D435i 类深度相机 `gaussian stddev` 按域 0.8–4.5 mm + 后处理孔洞统计 |
| 力传感 | 夹持力命令值 | 腕部 6 维 F/T 传感器 100 Hz，噪声 0.02–0.25 N，采集接触峰值 |

## 3. N0–N3 分域结果

| 域 | 状态 | 样本 | M6 成功率 | L1/V2 成功率 | 位姿误差 mm | 深度 σ(实测/配置) m | 接触力峰值 N |
|---|---|---|---|---|---|---|---|
| N0 | NOT_RUN | 0 | — | — | — | — / — | — |
| N1 | NOT_RUN | 0 | — | — | — | — / — | — |
| N2 | NOT_RUN | 0 | — | — | — | — / — | — |
| N3 | NOT_RUN | 0 | — | — | — | — / — | — |

## 4. 预注册验收门禁

| 域 | 检查项 | 结果 | 详情 |
|---|---|---|---|
| N0 | sample_size | 未通过 | 0 < 20 |
| N1 | sample_size | 未通过 | 0 < 20 |
| N2 | sample_size | 未通过 | 0 < 20 |
| N3 | sample_size | 未通过 | 0 < 20 |

## 5. 复现命令

```powershell
# Windows PowerShell（以管理员身份运行，需已安装 WSL2 Ubuntu-22.04）
D:\dual_arm_grasp\scripts\m6_run_windows.ps1
```

报告生成：`python experiments/m6_gazebo/analyze.py --strict`
