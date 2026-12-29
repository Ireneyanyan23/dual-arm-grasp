# dual_arm_grasp —— 双臂视觉抓取与交接控制系统（校招项目）

> 当前位置：`D:/dual_arm_grasp`（已从 C 盘迁移，C 盘空间紧张时请始终在此目录操作）。

完整设计方案见 [`docs/DESIGN.md`](docs/DESIGN.md)。本仓库按 ROS 2 Humble 工程规范组织，**无需实体机器人**即可完成感知→规划→控制→安全的全链路仿真验证；`core/` 与 `experiments/` 均为纯 Python 标准库实现，Windows / Python 3 可直接运行单元测试与 L1 量化实验。

**项目路线**：A 主线＝双臂抓取 + Sim2Real 评测闭环（域随机化 / 失败回流 / 分级上线）；B 增量＝同一仿真场景内对比「传统规划（MoveIt 2 + 6D 位姿）」与「学习型策略（ACT / Diffusion Policy）」。两者共用 `experiments/common/policy_api.py` 的 `Observation/Action` 契约与同一评测口径。

## 1. 仓库结构

```
dual_arm_grasp/
├── docs/DESIGN.md                   # 完整技术方案（含企业级上下游、无实体路径、部署 SOP）
├── core/                            # dual_arm_core：纯标准库核心算法 + unittest
│   ├── transforms.py                # 4x4 位姿、TF 链、AX=XB 手眼标定求解
│   ├── grasp_scoring.py             # 抓取候选评分与 Top-K
│   ├── task_allocator.py            # 双臂代价矩阵与最优分配、交接角色选择
│   ├── safety_fsm.py                # 安全状态机、限位/看门狗
│   ├── test_core.py                 # 20 项单元测试
│   ├── package.xml / setup.py       # 可作为 ROS 2 Python 包安装
├── experiments/
│   ├── common/policy_api.py         # A/B 共用 Observation/Action/Policy 契约
│   ├── common/metrics.py            # 成功率 Wilson CI、分位数、失败分类统计
│   └── l1_single_arm/               # L1 单臂抓取量化实验（已在本机跑通）
│       ├── sim.py                   # 运动学-感知-接触代理仿真 + N0–N3 域随机化
│       ├── baseline.py              # 几何规划基线 V1 / 失败回流改进版 V2
│       ├── run_l1.py                # 配对评测、CSV/JSON/坏例集/SVG/报告生成
│       ├── replay_failures.py       # 坏例回放回归与 V1→V2 救回率统计
│       ├── test_l1.py               # 10 项实验框架单元测试
│       └── results/                 # L1_REPORT.md/html、l1_curves.svg、数据表
│   ├── b_learning/                  # B 增量：ACT-like / Diffusion-like vs V2 帕累托前沿
│   │   ├── tiny_nn.py / policies.py # 纯标准库 MLP + 动作分块 / 条件去噪策略
│   │   ├── run_b.py / test_b.py     # 720 次配对评测 + 4 项单测
│   │   └── results/                 # B_REPORT.html、b_pareto.svg、b_trials.csv
│   ├── l2_dual_arm/                 # L2 双臂并行分配（集中式联合代价 vs 独立贪心）
│   │   ├── run_l2.py / test_l2.py   # 480 次配对评测 + 5 项单测
│   │   └── results/                 # L2_REPORT.md/html、l2_trials.csv
│   └── l3_handover/                 # L3 双臂交接（先合后松+双确认 vs 朴素释放）
│       ├── run_l3.py / test_l3.py   # 480 次配对评测 + 4 项单测
│       └── results/                 # L3_REPORT.md/html、l3_trials.csv
├── src/
│   ├── dual_arm_msgs/               # 自定义 msg / srv / action 接口
│   ├── dual_arm_description/        # 合并双臂 URDF/Xacro + SRDF + RViz 显示
│   ├── dual_arm_perception/         # 手眼标定节点 + 抓取候选生成节点
│   ├── dual_arm_planning/           # 任务分配服务 + MoveIt 2 抓取/交接动作服务器
│   ├── dual_arm_control/            # 安全监控节点 + ros2_control 控制器配置
│   └── dual_arm_bringup/            # 一键启动 launch + Gazebo world + 评测脚本
└── .github/workflows/ci.yml         # 单测 + colcon build 持续集成
```

## 2. 环境搭建（Windows 用户）

**推荐 WSL2 Ubuntu 22.04**（Gazebo / MoveIt 2 / ros2_control 原生支持）：

```bash
# Windows PowerShell（管理员）安装 WSL2 Ubuntu 22.04
wsl --install -d Ubuntu-22.04

# 进入 WSL2 后安装 ROS 2 Humble Desktop 与依赖
sudo apt update && sudo apt install -y ros-humble-desktop \
  ros-humble-moveit ros-humble-gazebo-ros-pkgs ros-humble-gz-ros2-control \
  ros-humble-ros2-control ros-humble-ros2-controllers \
  python3-colcon-common-extensions python3-pytest

# 创建工作空间
mkdir -p ~/ws/src && cd ~/ws
git clone <your-repo-url> src/dual_arm_grasp
# colcon 会递归发现 core/package.xml（dual_arm_core）与 src/ 下各 ROS 2 包
colcon build --symlink-install
source install/setup.bash
```

> 也可使用 Docker：`docker run -it --net=host -e DISPLAY=$DISPLAY ros:humble-desktop`，再按上面安装 MoveIt 2 与 Gazebo 插件。
> 需要高保真渲染 / 域随机化时，另装 **NVIDIA Isaac Sim**（Ubuntu + RTX GPU）并通过 `isaac_ros_bridge` 接入同一套节点。

## 3. 快速开始

```bash
# 0) 先在本机（含 Windows）跑纯算法单测
python -m unittest discover -s core -p "test_*.py" -v

# 1) 启动仿真工作站（Gazebo + 双臂 + MoveIt 2 + 控制器 + 感知 + 安全监控）
ros2 launch dual_arm_bringup sim.launch.py

# 2) 查看模型与 TF
ros2 launch dual_arm_description display.launch.py
ros2 run tf2_tools view_frames

# 3) 触发一次抓取任务（示例）
ros2 action send_goal /dual_arm/pick_place dual_arm_msgs/action/Handover \
  "{object_id: 'cube_1', target_slot: 'bin_A', mode: 2}"

# 4) 故障注入：软件急停 / 恢复
ros2 topic pub --once /safety/estop std_msgs/Bool "{data: true}"

# 5) 录制与回放（验收/答辩证据）
ros2 bag record -a -o eval_runs/run_001
ros2 bag play eval_runs/run_001
```

## 4. L1 单臂抓取实验（A 主线，Windows 本机即可运行）

```bash
# 纯算法单测 + L1 实验单测
python -m unittest discover -s core -p "test_*.py" -v
python -m unittest discover -s experiments/l1_single_arm -p "test_*.py" -v

# 配对评测：V1 / V2 × N0–N3 × 60 次 = 480 次，产出 CSV/JSON/坏例集/SVG/Markdown
python experiments/l1_single_arm/run_l1.py --trials-per-domain 60

# 坏例回放回归：验证确定性复现 + 统计 V1 坏例被 V2 救回的比例
python experiments/l1_single_arm/replay_failures.py

# 生成可预览 HTML 报告
python docs/md2html.py experiments/l1_single_arm/results/L1_REPORT.md \
  experiments/l1_single_arm/results/L1_REPORT.html
```

**已实测结果（seed=20261228，60 次/组，95% Wilson CI）**：

| 策略 | N0 标称 | N1 轻度 | N2 中度 | N3 强压力 | 标称位姿误差 / 节拍 | 碰撞 |
|---|---|---|---|---|---|---|
| V1 开环几何规划 | 91.7% | 50.0% | 15.0% | 5.0% | 5.50 mm / 6.31 s | 0 |
| V2 失败回流改进 | **100.0%** | **98.3%** | 71.7% | 30.0% | **1.41 mm / 6.37 s** | 0 |

V2 相对 V1 的改动全部来自 V1 坏例分布：腕部视觉伺服（修正感知内点残差）、摩擦感知自适应夹持力、低置信度重抓预案与 Top-K 无碰撞重规划。坏例集 `l1_failures.jsonl` 共 203 条，回放复现一致率 **100%**；V1 的 `PLACE_ERROR` 坏例 59/60 被 V2 救回，`GRASP_SLIP` 救回 24/121，剩余 `GRASP_MISS`/`PLAN_FAIL` 指向 V3 与 L2/L3 的改进方向。

**验证边界**：L1 实验是运动学-感知-接触代理仿真，证明了算法、评测口径与失败回流链路；刚体动力学、真实摩擦/柔性接触与传感器噪声分布仍需按第 5 节在 WSL2 Gazebo 复跑确认。详细口径与分析见 [`experiments/l1_single_arm/results/L1_REPORT.md`](experiments/l1_single_arm/results/L1_REPORT.md)。

## 5. B 增量与 L2/L3 实验（同一 seed 与评测口径）

```bash
# 全部单元测试（43 项）
for d in core experiments/l1_single_arm experiments/b_learning \
         experiments/l2_dual_arm experiments/l3_handover; do
  python -m unittest discover -s "$d" -p "test_*.py" -v
done

# B 增量：ACT-like / Diffusion-like vs V2 成功率-节拍帕累托前沿（720 次）
python experiments/b_learning/run_b.py --demos-per-domain 100 --epochs 25 --trials-per-domain 60
# L2 双臂并行分配（480 次）与 L3 双臂交接（480 次）
python experiments/l2_dual_arm/run_l2.py
python experiments/l3_handover/run_l3.py
```

| 实验 | 核心结果 |
|---|---|
| **B 增量**（V2 / ACT-like / Diffusion-like） | N0 均 100%；N1 98.3% vs 85% vs 85%；N3 30.0% vs 16.7% vs 15.0%；节拍 V2 6.37–9.78 s，学习策略 6.02–6.30 s。帕累托图见 `experiments/b_learning/results/b_pareto.svg` |
| **L2 双臂并行** | 集中式联合代价 **0 臂间干涉**；独立贪心 2 次硬交叉（不通过零干涉门禁）；N0/N1 成功率 100% |
| **L3 双臂交接** | 双确认 0 掉落、N0–N3 成功率 100/100/100/96.7%；朴素释放 N3 掉落 52/60、成功率 13.3% |

**总览报告**：[`docs/EXPERIMENTS_OVERVIEW.md`](docs/EXPERIMENTS_OVERVIEW.md) / `.html`。B 中的 ACT/Diffusion 为本机可运行的纯标准库结构同构最小实现，真实项目可直接替换为 `lerobot.policies.act` / `diffusion`，评测器不变。

### 5.1 M6 · Gazebo 刚体动力学复跑（工程就绪，试验 NOT RUN）

按与 L1/V2 相同的 `EPISODE_SEED=20261228` 与 N0–N3 域配置，补齐 ODE 刚体动力学、真实摩擦分档（μ=0.30/0.45/0.60/0.75）、指垫柔性接触（`kp/kd/max_vel`）、D435i 类深度噪声（σ=0.8–4.5 mm）与腕部 6 轴力传感（100 Hz，σ=0.02–0.25 N）：

- 世界与模型：`src/dual_arm_bringup/worlds/m6_workcell.sdf`、`src/dual_arm_description/urdf/m6_dual_arm.urdf.xacro`
- 启动与运行器：`src/dual_arm_bringup/launch/m6_sim.launch.py`、`src/dual_arm_bringup/scripts/m6_trial_runner.py`
- 域配置、分析器与 8 项单测：`experiments/m6_gazebo/`（本机 `--dry-run` 与单测已通过）
- WSL2 一键安装/编译/复跑：`scripts/m6_run_windows.ps1` → `m6_wsl_setup.sh` / `m6_wsl_build.sh` / `m6_wsl_run.sh`
- 完整 SOP：`docs/M6_GAZEBO.md`；当前报告：`experiments/m6_gazebo/results/M6_REPORT.md`（明确标注 NOT RUN，待实跑回填）

```powershell
# Windows PowerShell（需已安装 WSL2 Ubuntu-22.04）
powershell -ExecutionPolicy Bypass -File D:\dual_arm_grasp\scripts\m6_run_windows.ps1 -Step all -Trials 20
```

## 6. 验证矩阵与真机迁移

| 用例 | 说明 | 判据（详见 DESIGN.md §7.5） |
|---|---|---|
| V1 模型/TF | URDF、关节限位、碰撞矩阵 | `check_urdf` 无错，TF 树完整 |
| V2 可达性 | 工作空间 IK 采样 | ≥ 99% |
| V3 单臂抓取 | 50 次随机位姿 | 成功率 ≥ 95% |
| V4 双臂并行/交接 | 30 次交接 | 成功率 ≥ 90%，0 碰撞 |
| V5 域随机化 | 光照/摩擦/噪声/延迟 | 成功率下降 < 15% |
| V6 故障注入 | 遮挡/超时/急停/掉线 | 全部进 HOLD/ESTOP，可人工复位 |

**真机迁移**：替换 `ros2_control` 的 hardware 插件 → 完成内参/手眼/TCP 标定 → 按 DESIGN.md §8.2 的 S0–S5 分级门禁渐进上线。**严禁跳过限速限力与空载验证**；急停为独立硬件回路，不依赖 ROS 2。

## 7. 状态

- [x] 需求/KPI/架构/选型/感知/规划/控制/安全/部署/企业级流程/无实体路径完整方案
- [x] 纯标准库核心算法与 20 项单元测试（含 `from_rpy_xyz` TF2 平移列修复、`task_allocator` 联合干涉代价扩展）
- [x] L1 单臂抓取配对实验（480 次）、坏例回流集与回放回归、10 项实验单测
- [x] B 增量：ACT-like / Diffusion-like vs V2 成功率-节拍帕累托前沿（720 次）、4 项单测
- [x] L2 双臂并行分配（480 次、5 项单测）与 L3 双臂交接（480 次、4 项单测）
- [x] 全套 43 项单元测试 + compileall + CI 回归脚本通过；M6 新增 8 项配置/SDF/Xacro/分析器单测
- [x] M6 Gazebo 物理复跑工程就绪（ODE/摩擦/柔性接触/深度噪声/力传感 + 一键脚本 + 预注册门禁）
- [ ] ROS 2 工程在 Ubuntu 22.04 + Humble 实机编译与 Gazebo 物理试验（需 WSL2/Linux 执行，当前 NOT RUN）
- [ ] 可选：替换为 LeRobot 官方 ACT / Diffusion Policy，接入 FoundationPose / AnyGrasp 与 Isaac Sim 域随机化
