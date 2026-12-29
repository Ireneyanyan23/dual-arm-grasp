#!/usr/bin/env bash
# M6 step 2: create colcon workspace, build ROS 2 packages and run unit tests.
# Usage: bash scripts/m6_wsl_build.sh [REPO_PATH_IN_WSL]
set -euo pipefail

REPO_SRC="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
WS="${M6_WS:-$HOME/ws}"
mkdir -p "$WS/src"
if [ ! -e "$WS/src/dual_arm_grasp" ]; then
  ln -s "$REPO_SRC" "$WS/src/dual_arm_grasp"
fi

set +u  # ROS 2 setup scripts are incompatible with nounset
source /opt/ros/humble/setup.bash
cd "$WS"
colcon build --symlink-install --event-handlers console_direct+
source install/setup.bash
set -u

echo "[M6] Verifying xacro expansion of M6 URDF..."
xacro "$WS/src/dual_arm_grasp/src/dual_arm_description/urdf/m6_dual_arm.urdf.xacro" \
  > /tmp/m6_dual_arm_expanded.urdf
grep -q 'force_torque' /tmp/m6_dual_arm_expanded.urdf
grep -q '2000000' /tmp/m6_dual_arm_expanded.urdf

echo "[M6] Running pure-Python unit tests..."
cd "$WS/src/dual_arm_grasp"
for d in core experiments/l1_single_arm experiments/b_learning \
         experiments/l2_dual_arm experiments/l3_handover experiments/m6_gazebo; do
  python3 -m unittest discover -s "$d" -p "test_*.py" -v
done
python3 src/dual_arm_bringup/scripts/m6_trial_runner.py --dry-run --trials-per-domain 2 \
  --domain N0 > /tmp/m6_dryrun.jsonl
echo "[M6] Build OK: $WS/install ready, $(wc -l < /tmp/m6_dryrun.jsonl) dry-run episodes."
