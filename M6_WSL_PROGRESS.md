# M6 双臂抓取仿真 — 本地运行与调试进度（2026-12-30）

> 状态：**本地运行与调试进行中**。环境、模型、轨迹、控制器改造已完成多轮迭代，
> 当前正在验证质心夹持方案。本文记录已做工作与调试结论。

## 运行环境（已跑通）

- Windows + WSL2 `Ubuntu-22.04`（虚拟磁盘已迁移至 `D:\WSL\Ubuntu-22.04`）。
- ROS 2 Humble + **Gazebo Classic**（项目强绑定 `gazebo_ros2_control`、相机/力传感器等
  Classic 插件，因此未采用 Gazebo Fortress / `ros-humble-ros-gz` 路线）。
- WSLg 弹出 Gazebo GUI；软件渲染 `LIBGL_ALWAYS_SOFTWARE=1`。
- 工作空间 `/root/ws`，7 个包 colcon 编译通过，环境 `source /root/ws/install/setup.bash`。

## 已完成的修复

1. **模型基础问题**
   - 双臂基座从地面改为桌面安装：左臂 `(-0.15,-0.25,0.76,yaw=0)`、
     右臂 `(0.45,-0.25,0.76,yaw=π)`，消除臂杆穿桌、place tray 不可达问题。
   - 修正夹爪几何：q=0 时两指内侧间距原模型仍为 70mm，改为内侧间距 `2*q`。
   - 左臂 trajectory/goal 容差放宽为 `0.30/0.10`。
2. **解析运动学**：新增 `src/dual_arm_bringup/scripts/m6_kinematics.py`（FK/IK），
   轨迹按每个 episode 的真实物体位置解算预抓取、下降、闭合、抬升、转运、放置，
   N0–N3 共 480 个 waypoint 离线 IK 无失败。
3. **URDF 接触参数修复**：原项目把 `<gazebo><surface>` 放在 link 层级，
   URDF→SDF 转换后指垫 collision 摩擦/刚度未生效；改为扁平
   `mu1/mu2/...` 标签后验证落入 collision。当前指垫仅保留 `mu1=mu2=2.0`，
   自定义 kp/kd 已移除（回到 Gazebo 默认接触模型）。
4. **控制器改造**：两个 gripper 改为 `forward_command_controller`（effort 接口），
   机械臂仍为位置轨迹控制器；`ros2 control list_controllers` 确认全部 active。
   力控开合爪：`+25N` 打开、`-15N` 闭合。
5. **调试基础设施**：per-episode tool0 完整位姿/手指位置/物体 RPY 日志、
   近景演示相机与自动录帧脚本、空中静态夹持隔离试验、夹持 yaw 扫描。

## 关键结论（调试证据）

- 抬升失败不是手臂不动：tool0 能从 ~0.96m 升至 1.12m，而物体留在料盘。
- 不是单纯对中误差：预闭合对中误差 <1mm，闭合后物体仍倾斜并被挤出。
- 位置控制：大穿透挤转/弹出，小穿透夹不住；提高摩擦（mu=2）不能解决。
- 力控：空中隔离试验 `-6/-12/-20N` 仍约 1.5–2.3s 后滑出。
- 近景录像确认物体在闭合时被**侧向挤出并翻倒**。

## 当前假设与下一步

- 根因假设：90mm 高指垫只能夹到物体质心**上方**，闭合产生倾覆力矩 → 物体倾斜、
  棱边接触、被挤出。
- 已实施的下一步（**未验证**）：指垫高度 90mm→40mm，夹持点改为对准质心
  （`grasp_z = object_z + 0.130`），期望消掉倾覆力矩并让物体自定心。
- 待办：重跑完整 pick-and-place 验证上述组合；成功判据未放宽
  （最终物体距 `PLACE_TARGET=(0.25,0.30,0.80)` < 30mm）。

## 复现

```bash
# WSL2 Ubuntu-22.04 内
source /root/ws/install/setup.bash
ros2 launch dual_arm_bringup m6_gazebo.launch.py   # 详见 scripts/m6_wsl_build.sh
python3 src/dual_arm_bringup/scripts/m6_trial_runner.py --domain N0 --trials 1
```

结果输出：`experiments/m6_gazebo/results/m6_trials_local.jsonl`。
