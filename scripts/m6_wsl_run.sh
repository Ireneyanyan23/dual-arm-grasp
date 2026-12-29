#!/usr/bin/env bash
# M6 step 3: run N0-N3 Gazebo physics trials and generate the M6 report.
# Usage: bash scripts/m6_wsl_run.sh [TRIALS_PER_DOMAIN]
set -euo pipefail

TRIALS="${1:-20}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WS="${M6_WS:-$HOME/ws}"
RESULTS="$REPO/experiments/m6_gazebo/results"
mkdir -p "$RESULTS"
: > "$RESULTS/m6_trials.jsonl"

m6_diagnose() {
  local domain="$1"
  local diag="$RESULTS/m6_diagnostics.log"
  {
    echo "=== M6 diagnostics for $domain ($(date -u +%FT%TZ)) ==="
    echo "--- ros2 service list ---"
    ros2 service list 2>/dev/null || true
    echo "--- gazebo_${domain}.log: error lines ---"
    grep -nEi 'error|exception|traceback|fatal|failed|cannot|not found|unable|warn' \
      "$RESULTS/gazebo_${domain}.log" 2>/dev/null | head -50 || true
    echo "--- gazebo_${domain}.log (head 80) ---"
    head -n 80 "$RESULTS/gazebo_${domain}.log" 2>/dev/null || true
    echo "--- gazebo_${domain}.log (tail 80) ---"
    tail -n 80 "$RESULTS/gazebo_${domain}.log" 2>/dev/null || true
    echo "--- runner_${domain}.log (tail 40) ---"
    tail -n 40 "$RESULTS/runner_${domain}.log" 2>/dev/null || true
  } > "$diag" 2>&1
}

set +u  # ROS 2 setup scripts are incompatible with nounset
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
set -u
# Headless CI has no ALSA device; force OpenAL null backend and software GL.
export ALSOFT_DRIVERS=null
export LIBGL_ALWAYS_SOFTWARE=1

for DOMAIN in N0 N1 N2 N3; do
  echo "[M6] === Domain $DOMAIN ($TRIALS trials) ==="
  WORLD="/tmp/m6_world_${DOMAIN}.sdf"
  python3 "$REPO/scripts/m6_make_world.py" --domain "$DOMAIN" --output "$WORLD"
  FT_STDDEV=$(python3 -c "
import sys; sys.path.insert(0, '$REPO/experiments/m6_gazebo')
import config; print(config.DOMAINS['$DOMAIN'].ft_force_stddev_n)")

  xvfb-run -a ros2 launch dual_arm_bringup m6_sim.launch.py \
    domain:="$DOMAIN" trials:="$TRIALS" gui:=false run_trials:=false \
    ft_stddev:="$FT_STDDEV" world:="$WORLD" extra_gazebo_args:="--verbose" \
    > "$RESULTS/gazebo_${DOMAIN}.log" 2>&1 &
  LAUNCH_PID=$!

  # Wait for Gazebo + ros2_control controllers to become available.
  READY=0
  for _ in $(seq 1 90); do
    if ros2 service list 2>/dev/null | grep -q '/spawn_entity' && \
       ros2 service list 2>/dev/null | grep -q '/get_entity_state' && \
       ros2 action list 2>/dev/null | grep -q '/left_arm_controller/follow_joint_trajectory'; then
      READY=1
      break
    fi
    if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
      echo "[M6] Gazebo crashed: see $RESULTS/gazebo_${DOMAIN}.log"
      echo "[M6] --- gazebo_${DOMAIN}.log: error lines ---"
      grep -nEi 'error|exception|traceback|fatal|could not|failed|cannot|abort|not found' \
        "$RESULTS/gazebo_${DOMAIN}.log" | head -40 || true
      echo "[M6] --- gazebo_${DOMAIN}.log (head 40) ---"
      head -n 40 "$RESULTS/gazebo_${DOMAIN}.log" || true
      echo "[M6] --- gazebo_${DOMAIN}.log (tail 40) ---"
      tail -n 40 "$RESULTS/gazebo_${DOMAIN}.log" || true
      echo "[M6] --- end log ---"
      m6_diagnose "$DOMAIN"
      exit 3
    fi
    sleep 1
  done
  if [ "$READY" -ne 1 ]; then
    echo "[M6] Timed out waiting for Gazebo services/controllers in domain $DOMAIN"
    echo "[M6] services: $(ros2 service list 2>/dev/null | tr '\n' ' ')"
    echo "[M6] --- gazebo_${DOMAIN}.log: error lines ---"
    grep -nEi 'error|exception|traceback|fatal|failed|cannot|not found|unable' \
      "$RESULTS/gazebo_${DOMAIN}.log" | head -40 || true
    echo "[M6] --- gazebo_${DOMAIN}.log (head 60) ---"
    head -n 60 "$RESULTS/gazebo_${DOMAIN}.log" || true
    m6_diagnose "$DOMAIN"
    kill "$LAUNCH_PID" 2>/dev/null || true
    exit 3
  fi

  python3 "$REPO/src/dual_arm_bringup/scripts/m6_trial_runner.py" \
    --domain "$DOMAIN" --trials-per-domain "$TRIALS" \
    --output "$RESULTS/m6_trials.jsonl" \
    2>&1 | tee "$RESULTS/runner_${DOMAIN}.log"

  kill "$LAUNCH_PID" 2>/dev/null || true
  pkill -f 'gzserver.*dual_arm_m6' 2>/dev/null || true
  wait "$LAUNCH_PID" 2>/dev/null || true
  sleep 2
done

echo "[M6] Generating physics report..."
python3 "$REPO/experiments/m6_gazebo/analyze.py" --strict
echo "[M6] DONE: $RESULTS/M6_REPORT.md"
# M6 diagnostic results are written to experiments/m6_gazebo/results/m6_diagnostics.log
# Headless ALSA/OpenAL null driver set above for GitHub Actions runners
# Auto-replay triggered on M6 physics/launch/world changes
# trigger M6 replay
# trigger F/T model plugin fix
# trigger entity_xml fix
