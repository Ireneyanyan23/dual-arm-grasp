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
# Rubber-pad contact params must use the flat URDF-extension tags (mu1/kp/...),
# otherwise gazebo's converter drops them outside <collision> and they are ignored.
# Accept both the committed pad setup (mu1=2.0, 40 mm pad, default ODE contact)
# and the in-progress WSL tuning (mu1=1.0, 90 mm pad, kp=20000).
grep -qE '<mu1>(2\.0|1\.0)</mu1>' /tmp/m6_dual_arm_expanded.urdf
# ...and they must land inside the collision surface of the converted SDF.
gz sdf -p /tmp/m6_dual_arm_expanded.urdf > /tmp/m6_dual_arm_expanded.sdf
python3 - <<'PY'
import re
sdf = open('/tmp/m6_dual_arm_expanded.sdf').read()
col = re.search(r"<collision name='left_finger_left_collision'>.*?</collision>", sdf, re.S)
assert col, 'left finger collision missing from SDF'
block = col.group(0)
assert re.search(r'<mu>[12](?:\.0)?</mu>', block), \
    'pad friction not inside collision surface'
assert ('<size>0.08 0.01 0.04</size>' in block
        or '<size>0.08 0.01 0.09</size>' in block
        or '<size>0.080 0.010 0.040</size>' in block), 'pad geometry missing/wrong'
print('[M6] SDF pad surface check OK')
PY

echo "[M6] Running pure-Python unit tests..."
cd "$WS/src/dual_arm_grasp"
for d in core experiments/l1_single_arm experiments/b_learning \
         experiments/l2_dual_arm experiments/l3_handover experiments/m6_gazebo; do
  python3 -m unittest discover -s "$d" -p "test_*.py" -v
done
python3 src/dual_arm_bringup/scripts/m6_trial_runner.py --dry-run --trials-per-domain 2 \
  --domain N0 > /tmp/m6_dryrun.jsonl
echo "[M6] Build OK: $WS/install ready, $(wc -l < /tmp/m6_dryrun.jsonl) dry-run episodes."
