# M6 · WSL2 + ROS 2 Humble + Gazebo 刚体动力学复跑 SOP

> **当前状态：工程与脚本就绪，物理试验尚未执行（NOT RUN）**。
> 本机安全策略拦截了助手侧 `wsl.exe` 调用，因此 M6 不能由助手代跑。
> 本文给出你在自己终端一键执行的完整流程；执行后运行 `analyze.py` 生成真实数据报告。
> 在拿到真实 Gazebo 结果前，README / 简历 / 总览均不得把 M6 写成"已完成"。

## 1. 复跑目标

在 Gazebo Classic 的 ODE 刚体求解器中，用与 L1/V2 完全相同的 episode seed（`20261228`）、N0–N3 域随机化配置和失败判定字段，验证 L1 代理仿真未覆盖的四类物理效应：

| 维度 | L1 代理 | M6 Gazebo 落地 |
|---|---|---|
| 刚体动力学 | 解析运动学 + 节拍模型 | ODE quickstep，1 kHz 步长、30–60 次迭代、接触约束求解 |
| 真实摩擦 | `required_grip_force` 摩擦锥公式 | SDF `<mu>/<mu2>` 分档 0.30/0.45/0.60/0.75，逐 episode 按真实 μ 实例化物体 |
| 柔性接触 | 阈值判定 | 指垫 `<kp>2e6</kp><kd>600</kd><max_vel>0.02</max_vel>`，橡胶垫 μ=0.78；桌/料盘不同刚度 |
| 真实深度噪声 | 高斯位姿扰动 + 空洞率 | D435i 类深度相机 640×480、Gaussian σ=0.8–4.5 mm（按域）+ 有效深度统计 |
| 力传感 | 命令夹持力 | 腕部 6 轴 F/T 100 Hz，σ=0.02–0.25 N，记录接触峰值与滑移 |

## 2. 一键执行（Windows PowerShell）

前置条件：WSL2 已启用且安装 `Ubuntu-22.04`。若报 `Wsl/Service/WSL_DISTRO_NOT_FOUND`，说明尚未安装该发行版，先在**管理员 PowerShell** 中执行：

```powershell
wsl --install -d Ubuntu-22.04
# 重启电脑后，从开始菜单打开 Ubuntu 22.04，按提示创建 Linux 用户名和密码，
# 再执行一次 sudo -v 验证 sudo 免交互可用性
wsl -l -q   # 应能看到 Ubuntu-22.04
```

然后一键执行（注意用 `powershell.exe`，避免被当前会话中的同名函数/别名拦截 `-ExecutionPolicy` 参数）：

```powershell
# 完整流程：安装 ROS 2/Gazebo -> colcon 编译 -> 4 个域 x 20 次物理试验 -> 报告
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\dual_arm_grasp\scripts\m6_run_windows.ps1 -Step all -Trials 20
```

若已在 PowerShell 窗口内，也可直接设置进程级策略后调用脚本：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& D:\dual_arm_grasp\scripts\m6_run_windows.ps1 -Step all -Trials 20
```

也可分步执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\dual_arm_grasp\scripts\m6_run_windows.ps1 -Step setup
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\dual_arm_grasp\scripts\m6_run_windows.ps1 -Step build
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\dual_arm_grasp\scripts\m6_run_windows.ps1 -Step run -Trials 30
```

**常见报错速查**
- `Wsl/Service/WSL_DISTRO_NOT_FOUND`：未装 Ubuntu-22.04，执行上面的 `wsl --install -d Ubuntu-22.04` 并重启。
- `Get-ExecutionPolicy : 无法绑定参数"Scope"`：外层 `powershell` 命中了同名函数/别名；改用 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File ...` 或进程内 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force`。
- `sudo requires a password`：先在交互式 Ubuntu 窗口执行 `sudo -v` 缓存凭据，再重跑。

脚本映射到 WSL：
1. `scripts/m6_wsl_setup.sh`：添加 ROS 2 apt 源，安装 `ros-humble-desktop`、`moveit`、`gazebo-ros-pkgs`、`gazebo-ros2-control`、`ros2-control(s)`、`xacro`、`colcon`，并逐包校验。
2. `scripts/m6_wsl_build.sh`：在 `~/ws/src` 软链本仓库，`colcon build --symlink-install`，验证 `xacro m6_dual_arm.urdf.xacro` 展开包含 F/T 与软接触参数，运行全部单元测试与 `--dry-run` 试验计划校验。
3. `scripts/m6_wsl_run.sh`：对 N0–N3 逐域调用 `scripts/m6_make_world.py` 生成对应深度噪声与求解器迭代的世界文件，headless 启动 `m6_sim.launch.py`，等待 `/gazebo/spawn_sdf_model` 与 `/left_arm_controller/follow_joint_trajectory` 就绪后运行 `m6_trial_runner.py`，追加写入 `experiments/m6_gazebo/results/m6_trials.jsonl`，最后执行 `analyze.py --strict`。

## 3. 关键工程文件

| 文件 | 作用 |
|---|---|
| `experiments/m6_gazebo/config.py` | 与 L1 对齐的 N0–N3 域参数、物体规格、摩擦分档、ODE/传感器参数、预注册验收阈值 |
| `src/dual_arm_bringup/worlds/m6_workcell.sdf` | 工作台、料盘、干扰物、D435i 类深度相机及接触摩擦参数 |
| `src/dual_arm_description/urdf/m6_dual_arm.urdf.xacro` | 在主 URDF 上叠加指垫柔性接触与左右腕部 F/T 传感器 |
| `src/dual_arm_bringup/launch/m6_sim.launch.py` | Gazebo + 机器人 + 控制器 + 运行器一键启动，参数化域/噪声/世界 |
| `src/dual_arm_bringup/scripts/m6_trial_runner.py` | 逐 episode 生成带精确质量与 μ 的 SDF、驱动关节轨迹、采集位姿/力/深度并写 JSONL |
| `experiments/m6_gazebo/analyze.py` | 汇总统计、与 L1/V2 对比、预注册门禁检查、输出 `M6_REPORT.md/.html` |
| `experiments/m6_gazebo/test_m6.py` | 参数一致性、SDF/Xacro XML 有效性、运行器与报告数学单测 |

## 4. 验收门禁（预先注册，防止事后挑指标）

- 每域样本数 ≥ 20；
- 深度噪声 σ 相对配置值误差 ≤ 35%；
- Gazebo 服务调用错误数为 0；
- 相对 L1/V2 成功率差 ≤ 25 个百分点（超出即需归因：接触求解、指垫摩擦或轨迹标定差异）。

运行 `python experiments/m6_gazebo/analyze.py --strict`；若任何门禁未通过，退出码 2。

## 5. 结果回填与已知边界

1. 采集完成后把 `experiments/m6_gazebo/results/` 下的 `m6_trials.jsonl`、`m6_summary.csv/json`、`M6_REPORT.md/.html` 提交到仓库；
2. 在 `README.md` 验证矩阵、`docs/EXPERIMENTS_OVERVIEW.md` 与 `CHANGELOG.md` 中把 M6 状态由"工程就绪待实跑"更新为实际数值；
3. 当前运行器采用**脚本化左臂关节轨迹**验证物理接触链路，感知驱动的完整 MoveIt 2 在线重规划属于 V3/M7 增量；`gui:=false` 无头模式不需要 Windows 侧 X Server。
