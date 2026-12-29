#!/usr/bin/env bash
# M6 step 1: WSL2 Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic dependencies.
set -euo pipefail

if [ ! -f /etc/os-release ] || ! grep -q 'Ubuntu 22.04' /etc/os-release; then
  echo "[M6] ERROR: requires Ubuntu 22.04 (WSL2). Use: wsl --install -d Ubuntu-22.04" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
if ! sudo -n true 2>/dev/null; then
  echo "[M6] ERROR: sudo requires a password in a non-interactive shell." >&2
  echo "[M6] Open an interactive Ubuntu-22.04 terminal first and run: sudo -v" >&2
  echo "[M6] Then re-run: powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\\dual_arm_grasp\\scripts\\m6_run_windows.ps1 -Step all -Trials 20" >&2
  exit 1
fi
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  curl gnupg lsb-release ca-certificates \
  xvfb xauth libgl1-mesa-dri libglx-mesa0 libegl-mesa0

if [ ! -f /usr/share/keyrings/ros-archive-keyring.gpg ]; then
  sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
fi
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "$UBUNTU_CODENAME") main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
sudo apt-get update

# Minimal runtime set for M6 Gazebo physics replay (no RViz/Qt/MoveIt GUI deps).
sudo apt-get install -y --no-install-recommends \
  ros-humble-ros-base \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-gazebo-ros2-control \
  ros-humble-ros2-control \
  ros-humble-ros2-controllers \
  ros-humble-xacro \
  python3-colcon-common-extensions \
  python3-pytest python3-numpy

set +u  # ROS 2 setup.bash references optional vars (AMENT_TRACE_SETUP_FILES etc.)
source /opt/ros/humble/setup.bash
set -u
echo "[M6] Checking required ROS 2 packages..."
for pkg in gazebo_ros gazebo_ros2_control controller_manager joint_trajectory_controller \
           xacro; do
  ros2 pkg prefix "$pkg" >/dev/null || { echo "[M6] MISSING: $pkg" >&2; exit 2; }
done
echo "[M6] Setup OK: ROS 2 Humble + Gazebo Classic + ros2_control ready."
