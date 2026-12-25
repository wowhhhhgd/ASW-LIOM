#!/bin/bash
# Headless demo, see the header of the Dockerfile.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. /catkin_ws/devel/setup.bash
data=${DATA:-/data}
# Criterion C (STRICT=1): the second sequence we had planned must pass as well
if [ "${STRICT:-0}" = 1 ] && [ -z "${SEQ:-}" ]; then
    status=0
    for s in 1018_00 1018_13; do
        env -u BAG -u GT SEQ="$s" OUT="${OUT:+$OUT/$s}" "$0" || status=1
    done
    [ $status = 0 ] && echo "[demo] STRICT RESULT: PASS" || echo "[demo] STRICT RESULT: FAIL"
    exit $status
fi
seq=${SEQ:-1018_00}
source_bag=${BAG:-$data/${seq}_LIO.bag}
truth=${GT:-$data/gt_${seq}_qnew.bag}
for f in "$source_bag" "$truth"; do
    if [ ! -s "$f" ]; then
        echo "[demo] $f is missing: see docker/fetch_data.sh"
        echo "[demo] RESULT: FAIL"
        exit 1
    fi
done
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"
export ROS_LOG_DIR=$out/ros_log
rm -rf "$ROS_LOG_DIR" "$out/bag_done"
mkdir -p "$ROS_LOG_DIR"

bag=$source_bag
if ! rosbag info "$bag" > /dev/null 2>&1; then
    echo "[demo] the bag is cut: rebuilding its index in a copy"
    bag=$out/${seq}_LIO.bag
    cp "$source_bag" "$bag"
    rosbag reindex -q "$bag"
    rm -f "$out/${seq}_LIO.orig.bag"
fi
rate=${RATE:-0.3}
# The code measures the 60 s between two changes of the window in wall-clock time: keep them 60 s of data
period=$(python -c "import sys; print(float(sys.argv[1]) / float(sys.argv[2]))" "${WINDOW_PERIOD:-60}" "$rate")
echo "[demo] sequence $seq, rate $rate, velo_only ${VELO_ONLY:-false}, loop ${LOOP:-true}, fixed_window ${FIXED_WINDOW:-0}," \
    "window period ${WINDOW_PERIOD:-60} s, calibrated ${CALIBRATED:-false}, Livox offset ${LIDAR_OFFSET:-0} ns"
roslaunch "$here/asw_liom_headless.launch" velo_only:="${VELO_ONLY:-false}" loop:="${LOOP:-true}" \
    fixed_window:="${FIXED_WINDOW:-0}" window_period:="$period" calibrated:="${CALIBRATED:-false}" \
    lidar_offset:="${LIDAR_OFFSET:-0}" > "$out/roslaunch.log" 2>&1 &
launch=$!
trap 'kill $launch 2>/dev/null || true' EXIT
until rostopic list 2>/dev/null | grep -q /union_feature_cloud; do
    kill -0 $launch
    sleep 1
done
"$here/record_odometry.py" "$out/odometry.tum" "$out/bag_done" &
recorder=$!
sleep 3
rosbag play --quiet -r "$rate" "$bag" --topics /velodyne_points /livox/lidar /livox/imu
touch "$out/bag_done"
wait $recorder
kill -0 $launch 2>/dev/null || echo "[demo] WARNING: a node ended before the bag did"
kill $launch 2>/dev/null || true
wait $launch 2>/dev/null || true
trap - EXIT
"$here/evaluate.py" "$out/odometry.tum" "$truth" "$bag" "$ROS_LOG_DIR"
