#!/bin/bash
# Usage: docker/fetch_data.sh <data> [sequence ...]     (default: 1018_00)
# BotanicGarden (https://github.com/robot-pesg/BotanicGarden): LiDAR + IMU bags and ground truth from the
# public SJTU repository. The server has no byte ranges and often closes the connection, so each bag is asked
# for up to TRIES times (default 10), compressed, and the longest part is used if none is complete:
# run_demo.sh rebuilds the index of a cut bag. A bag that is already in <data> is not downloaded again.
# The first 1170 MB of 1018_00 contain 114.2 of its 114.6 m.
set -euo pipefail
data=${1:?usage: fetch_data.sh <data> [sequence ...]}
shift
[ $# -gt 0 ] || set -- 1018_00
url=https://scidata.sjtu.edu.cn/api/records/kfjy8-ex881/files
mkdir -p "$data"

fetch_bag() {
  local bag=$1 best="$data/$1.gz" part="$data/$1.gz.part" size complete=no
  rm -f "$best" "$part"
  for try in $(seq "${TRIES:-10}"); do
    if curl -sSf -H 'Accept-Encoding: gzip' --speed-limit 1000 --speed-time 60 -o "$part" "$url/$bag/content"; then
      complete=yes
    fi
    [ -e "$part" ] || continue
    size=$(stat -c %s "$part")
    echo "$bag: try $try, $size bytes (compressed), complete: $complete"
    if [ $complete = yes ] || [ ! -e "$best" ] || [ "$size" -gt "$(stat -c %s "$best")" ]; then
      mv "$part" "$best"
    fi
    [ $complete = no ] || break
  done
  gzip -dc "$best" > "$data/$bag" || echo "$bag is cut at $(stat -c %s "$data/$bag") bytes"
  rm -f "$best" "$part"
}

curl -fL --retry 5 -o "$data/GT_pose_qnew.zip" "$url/GT_pose_qnew.zip/content"
for seq in "$@"; do
  unzip -o -j "$data/GT_pose_qnew.zip" "GT_pose_qnew/gt_${seq}_qnew.bag" -d "$data"
  [ -s "$data/${seq}_LIO.bag" ] || fetch_bag "${seq}_LIO.bag"
done
