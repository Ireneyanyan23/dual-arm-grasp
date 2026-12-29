# 变更日志

本项目按里程碑分阶段交付，所有版本号对应 `README.md` 中的验证矩阵与 `experiments/` 下的量化评测结果。

## M6 · Gazebo 刚体动力学复跑工程（工程就绪，物理试验 NOT RUN）

- 新增 `experiments/m6_gazebo/`：与 L1 严格对齐的 N0–N3 物理/传感器域配置、确定性 episode 计划、报告分析器与 8 项单测；预注册验收门禁，无数据时如实标注 NOT RUN。
- 新增 `m6_workcell.sdf`（ODE quickstep 1 kHz、摩擦/柔性接触、D435i 类深度噪声）与 `m6_dual_arm.urdf.xacro`（指垫软接触 + 左右腕部 6 轴 F/T）。
- 新增 `m6_sim.launch.py`、`m6_trial_runner.py`、`m6_make_world.py` 与 WSL2 一键安装/编译/复跑脚本（`scripts/m6_run_windows.ps1`、`m6_wsl_setup.sh`、`m6_wsl_build.sh`、`m6_wsl_run.sh`）；说明见 `docs/M6_GAZEBO.md`。
- 本机纯标准库校验通过：8 项单测、XML/Xacro 有效性、`--dry-run` 试验计划与报告生成。Gazebo 物理数据采集待 WSL2 执行后回填，未写成已完成。

## M5 · 工程化交付与回归门禁

- 新增 `.github/workflows/ci.yml`：编译检查、43 项单元测试、L1 评测与坏例回放、L2/L3 回归。
- 新增 `docs/EXPERIMENTS_OVERVIEW.md` / `.html`：四组实验总览报告。
- 统一 `README.md` 中的实验命令、数据集说明与真机迁移边界。

## M4 · L3 双臂交接（480 次配对试验）

- 新增 `experiments/l3_handover/`：对比「先合后松 + 位姿/力双确认 + 重对齐」与朴素释放协议。
- 掉落次数 102 → 0，N3 强扰动成功率 96.7%，并输出平均重对齐次数与节拍代价。
- 新增 4 项单元测试与交接实验报告。

## M3 · L2 双臂并行分配（480 次配对试验）

- 扩展 `core/task_allocator.py`：加入 `joint_cost_fn` 双臂联合干涉代价，全局枚举左×右候选组合。
- 新增 `experiments/l2_dual_arm/`：集中式联合最优 vs 独立贪心，臂间交叉干涉 8 → 0。
- 新增 5 项单元测试与并行分配实验报告。

## M2 · B 增量：学习型策略帕累托前沿（720 次配对试验）

- 新增 `experiments/common/policy_api.py` 与 `metrics.py`：A/B 共用的 Observation/Action 契约与 Wilson 95% CI 统计。
- 新增 `experiments/b_learning/`：纯标准库结构同构的 ACT-like（动作分块 + CVAE 潜变量）与 Diffusion-like（DDPM a0 预测 + 多步去噪）。
- 用同观测教师策略采 400 条示范训练，10 Hz 闭环推理开销计入节拍；输出三策略成功率-节拍帕累托前沿与 `b_pareto.svg`。
- 为 `Observation` 增加 4 帧时序融合历史观测，保证单帧带噪观测下的信息论可比性。
- 新增 4 项单元测试与 B 增量实验报告。

## M1 · L1 单臂抓取基线与失败回流（480 次配对试验）

- 新增 `experiments/l1_single_arm/`：运动学-感知-接触代理仿真器、N0–N3 四档域随机化、几何规划 V1 与失败回流改进版 V2。
- V1 标称 91.7% → V2 100%；N3 强扰动 5% → 30%；标称位姿误差 5.50 → 1.41 mm；全场景零碰撞。
- 沉淀 203 条坏例集 `l1_failures.jsonl`，回放复现一致率 100%，救回 V1 坏例 83 条；新增 `replay_failures.py`。
- 修复 `core/transforms.py` 中 `from_rpy_xyz` 的 TF2 平移列顺序错误，并补断言单测。
- 新增 10 项实验框架单元测试与 `l1_curves.svg` 衰减曲线。

## M0 · 需求定义、系统架构与 ROS 2 工程骨架

- 新增 `docs/DESIGN.md` / `.html`：需求与 KPI、六层架构、感知/规划/控制/安全方案、硬件选型、企业级上下游流程、S0–S5 真机分级放行门禁与无实体路径。
- 新增 `core/`：4x4 位姿与 AX=XB 手眼标定、抓取评分、双臂任务分配、安全状态机；20 项单元测试。
- 新增 `src/`：ROS 2 Humble 工程骨架（自定义 msg/srv/action、合并双臂 URDF/Xacro + SRDF + ros2_control 插件、感知/规划/控制节点、Gazebo workcell、一键 launch 与评测脚本）。
