---
venue: IROS
year: 2025
repo: wowhhhhgd__ASW-LIOM
url: https://github.com/wowhhhhgd/ASW-LIOM
commit: 9f66bbf
paper: "Adaptive Sliding Window Optimization for Multi-Modal LiDAR Inertial Odometry and Mapping"
languages: C++, Python (demo)
ros: ROS 1 Melodic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/
base_image: osrf/ros:melodic-desktop-full
gpu_required: "no"
data: "BotanicGarden 1018_00 (VLP-16, Livox Avia and its IMU, ground truth), public SJTU repository; first 118 s of the bag, because the server closes every connection"
demo: "the three upstream nodes on the bag without rviz, then ATE against the ground truth"
run_command: "docker run --rm --cpus=3 -v $PWD/data:/data:ro asw-liom:demo"
result: partial
result_detail: "BotanicGarden 1018_00, 114 m with both LiDARs: ATE RMSE 0.067 to 0.075 m in six default runs (0.06-0.07 % of the path; our criterion 0.5 %), 98-100 % of the scans with a pose; fixed windows 5/10/15: 0.069/0.062/0.062 m and 186/330/463 ms per frame; not a sequence of the paper (those are only behind OneDrive, SharePoint or Baidu), and the published code changes the window by 1 frame every 60 s between 3 and 6, not by eqs. 20/21 between 5 and 15"
fixes: "missing CMakeLists.txt of livox_ros_driver taken from the same version of the driver; constants for TIERS forest01 (time offsets), loop closure and window made ROS parameters with the published defaults; two empty queues guarded for the case of given extrinsics; launch file without rviz for the Livox Avia"
image_size: 2.87 GB
build_minutes: 14
work_minutes: 147
date: "2026-12-25"
---

## Summary

ASW-LIOM estimates the motion of a robot from a spinning LiDAR, a Livox LiDAR and an IMU. It optimises the last scans together in a sliding window, and the paper's idea is to adapt the length of this window to the scene. The code builds after one missing file is added, and it follows a 114 m path of the BotanicGarden dataset with an error of about 7 cm.

The result is partial for two reasons:

- **Other data.** The sequences of the paper are only behind OneDrive, SharePoint or Baidu links that we could not download without a guest login. We used another sequence of one of the two datasets, so no number of the paper is compared 1:1.
- **Other window rule.** The published code does not contain the paper's rule for the window length (eqs. 20 and 21, 5 to 15 frames). It changes the length by one frame every 60 s, between 3 and 6.

## Repository

HEAD 9f66bbf (September 2024, one commit with the code and one with the README), branches `main` and `master`, one issue (a greeting, no technical content). Packages: `livox_ros_driver` (2.6.0), `union-cloud` (one message) and `asw_liom` (three nodes: LiDAR alignment, features, pose estimation). The README lists Ubuntu 18.04, PCL 1.8, Ceres 2.1 and GTSAM 4.0.2. No Docker file and no data. The full paper was read from the public copy at https://meridiancas.github.io/publications/pdffiles/Han-IROS2025-AdaptiveSliding.pdf.

## Steps

1. **Build** (CPU, 2 jobs): Ceres 2.1.0, GTSAM 4.0.2 and Livox-SDK 2.3.0 from source, PCL, Eigen and OpenCV from Ubuntu. The base image lists snapshots.ros.org, which answers 403; that list is removed.
2. **Missing file.** `livox_ros_driver/livox_ros_driver/CMakeLists.txt` is not in the repository, because line 3 of `livox_ros_driver/.gitignore` excludes it. The first build step of the README therefore stops in a clean clone (checked in the unchanged base image):

   ```
   CMake Error at /opt/ros/melodic/share/catkin/cmake/catkin_workspace.cmake:121 (add_subdirectory):
     The source directory
       /tmp/ws/src/livox_ros_driver/livox_ros_driver
     does not contain a CMakeLists.txt file.
   ```

   The Dockerfile takes the file from livox_ros_driver v2.6.0, the version of the copy in the repository. It has the same file list except for this file, and it is under the MIT licence. The same `.gitignore` line is in the original driver, where the file was added in spite of it.
3. **Parameters** (`docker/parameters.patch`, applied in the image only; the defaults are the published values):
   - The time offset between the Livox and the VLP-16 is a constant for TIERS forest01 (`unionLidarsAligner.cpp:95`, `unionPoseEstimation.cpp:123`). The code has 0 as a commented alternative, and this is the right value for BotanicGarden, whose sensors are synchronised.
   - Loop closure, a fixed window and the period of the window changes became parameters for the comparisons below.
   - With given extrinsics, `mm_lidarsAligner` read an empty queue and stopped with a segmentation fault when the VLP-16 started before the Livox. Two checks prevent this. The default case does not need them. See "Crash with given extrinsics" below.
4. **Data.** The TIERS bags (paper) gave 403 on SharePoint, and so did the paper's BotanicGarden sequences on OneDrive. Other BotanicGarden sequences are on a public server of SJTU. This server has no byte ranges and closed every connection early: it cut 46 connections (for both sequences we asked for), and the longest part was 860 MB of compressed data, which is 1.17 of the 1.38 GB of `1018_00_LIO.bag`. We used this part after `rosbag reindex`. The Livox starts 15 s after the VLP-16; from there, 101 s and 114.2 m of path remain. The missing end of the bag has only 0.4 m of path.
5. **Criterion**, written before the first run: a pose for at least 95 % of the VLP-16 scans, and ATE RMSE of at most 0.5 % of the path (the paper has 0.39 to 0.46 % on BotanicGarden), median of two default runs. It was amended twice before any run of 1018_00: scans and path count from the first Livox message, and the cut bag is accepted. It also planned sequence 1018_13, of which only a short part arrived. We had seen results of a 17 s piece of 1018_13 by the second amendment. The limits did not change.

## Result

Our criterion is met in every default run. ATE is the RMSE after SE(3) alignment, with the estimated Livox pose moved to the VLP-16 with the calibration of the dataset. evo 1.38.3 gives the same values within 1 mm for default 1 to 3 and the other runs of the table; default 4 (trajectory not saved), 5 and 6 were not checked with evo.

| Run (1018_00, 114.2 m) | Playback | Scans with a pose | Window | ATE RMSE (m) | Optimisation (ms) |
|---|---|---|---|---|---|
| default 1 | 0.5x | 99.6 % | 5 -> 6 | 0.067 | 213 |
| default 2 | 0.5x | 99.6 % | 5 -> 4 | 0.074 | 185 |
| default 3 | 0.3x | 98.2 % | 5 -> 6 | 0.069 | 196 |
| default 4, final image, cut bag as downloaded | 0.5x | 99.6 % | 5 -> 4 | 0.075 | 222 |
| default 5, image of this Dockerfile | 0.3x | 99.6 % | 5 -> 6 | 0.068 | 245 |
| default 6, image of this Dockerfile | 0.3x | 99.6 % | 5 -> 6 | 0.068 | 243 |
| no loop closure | 0.5x | 99.6 % | 5 -> 6 -> 5 | 0.064 | 227 |
| VLP-16 and IMU only | 0.5x | 99.6 % | 5 -> 4 | 0.058 | 136 |
| fixed window 5 | 0.3x | 99.6 % | 5 | 0.069 | 186 |
| fixed window 10 | 0.3x | 99.6 % | 10 | 0.062 | 330 |
| fixed window 15 | 0.2x | 99.6 % | 15 | 0.062 | 463 |
| calibrated extrinsics, Livox + 79.5 ms | 0.3x | 99.5 % | 5 -> 4 | 0.056 | 180 |

Compared with the paper (other sequences, other computer):

| | Paper, BotanicGarden (3 sequences, 567 to 856 m) | Ours, 1018_00 (114 m) |
|---|---|---|
| ATE / path length (Table II, with loop closure) | 0.39 to 0.46 % | 0.06 to 0.07 % |
| ATE, fixed 5 / 10 / 15 (Table III, 1005-05) | 2.546 / 2.487 / 2.454 m | 0.069 / 0.062 / 0.062 m |
| Run time, fixed 5 / 10 / 15 (Table III, 1005-05) | 64 / 145 / 184 ms | 186 / 330 / 463 ms |
| Preprocessing / features / optimisation (Table IV) | 6.7 / 24.0 / 96.4 ms | 3.5 / 8.8 / 196 ms (default 3) |

- The path is much shorter than those of the paper, so the smaller percentage does not mean a better result.
- The run time grows with the window as in the paper. The ATE goes in the same direction, but 7 mm between single runs is about the spread of the default runs (8 mm).
- On this sequence neither the Livox nor loop closure made the ATE smaller. The differences are 1 cm or less, from one run each, so this says nothing about the paper's sequences.
- The times are only indicative: 3 cores of an i7-11700KF, with a host load of 4 to 12 from other work.

**Runs that lost scans.** Three runs at 0.5x fell behind under the host load and are not in the table. The code then drops scans, and the result can jump:

| Run at 0.5x | Scans with a pose | ATE RMSE (m) |
|---|---|---|
| fixed window 5 | 93.3 % | 0.510 |
| calibrated extrinsics, Livox + 79.5 ms | 84.5 % | 2.423 |
| Livox + 79.5 ms | 94.1 % | 0.077 |

The first two were repeated at 0.3x (table above); the third was not. One planned run (fixed window 10) was stopped before its end and repeated as well.

**The window rule.** In `src/lio/Estimator.cpp:1781-1800` the length changes at most once per 60 s of wall-clock time. It goes up by one if the last value of the uncertainty measure is larger than the one before, and down by one if not, with limits 3 and 6. The mapping of eqs. 20 and 21 (0.001 to 0.1 onto 5 to 15 frames, linear or logarithmic) is not in the code. The adaptive rows of Table III can therefore not be produced with it. Because only the last two values count, equal runs can change in different directions (5 -> 6 and 5 -> 4 above).

The comments in the code do not call this a simplification. They say only that the window is adjusted once per time interval, and that the trace is the basis for it. The measure itself, sqrt(trace((JᵀJ)⁻¹)) of the last position, is that of eq. 19. Next to it, a random number between 5 and 15 is drawn and then always overwritten (`dis(gen)`). This is the "random length 5-15" strategy of Table III, so this part of the code was probably used for that comparison. The code is of September 2024, before the conference, so it may be an earlier version of the method.

**Crash with given extrinsics.** Tested with the unchanged source files (only the missing CMakeLists.txt added). To need no change of the time constants, the Livox and IMU stamps of a 25 s piece of 1018_00 were shifted by the constants of the code. Only `mm_lidarsAligner` was started:

| `mm_lidarsAligner` | Extrinsics | First sensor | Result |
|---|---|---|---|
| unchanged | given | VLP-16, 3 s before the Livox | segmentation fault at the first Livox message, 3 of 3 |
| with the two checks | given | VLP-16 | runs to the end, 87 aligned clouds, 3 of 3 |
| unchanged | given | Livox | runs to the end, 105 aligned clouds |
| unchanged | estimated (default) | VLP-16 | runs to the end, 87 aligned clouds |

The last line before the crash is `_velo_queue size : 29 | Hori points queue size: 0`. Line 364 of `unionLidarsAligner.cpp` then reads the first element of the empty Livox queue. The first check prevents this. The second one (VLP-16 queue emptied by the loop in lines 365-368) is a precaution: we did not see this case. The same lines are in multi-modal-loam, on which the code is based.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/wowhhhhgd__ASW-LIOM.git
cd wowhhhhgd__ASW-LIOM
docker build -t asw-liom:demo .
docker/fetch_data.sh $PWD/data
docker run --rm --cpus=3 -v $PWD/data:/data:ro asw-liom:demo
# comparisons
docker run --rm --cpus=3 -v $PWD/data:/data:ro -e FIXED_WINDOW=10 asw-liom:demo
docker run --rm --cpus=3 -v $PWD/data:/data:ro -e VELO_ONLY=true asw-liom:demo
```

The download can take hours: the server is slow and often closes the connection. `fetch_data.sh` asks up to 10 times and keeps the longest part; `run_demo.sh` rebuilds the index of a cut bag. If you already have the bag, put it into the folder as `1018_00_LIO.bag` (it is then not downloaded again) or give its path in the container with `-e BAG=...`.

The demo prints one line per criterion, with the limits of the first version. The exit code is 0 if A (poses) and B (ATE) are met. The second planned sequence, 1018_13, was never run completely, because the server cut the download; `-e STRICT=1` asks for it too. The playback rate is now 0.3 instead of 0.5, because some runs at 0.5 lost scans. Use a still lower `RATE` if less than 95 % of the scans get a pose.

A test with only the first 340 MB of the bag (file with another name, `-e BAG=...`) rebuilt the index and ran to the end; note that such a short piece (22 m) can also pass. This version was built from a fresh clone in 14.5 minutes (2 jobs, nothing cached except the base image). Two complete runs of the demo gave the lines "default 5" and "default 6" and took 7 minutes each. Without `STRICT` the exit code is 0. With `STRICT=1` it is 1, because the bag of 1018_13 is missing, and it is also 1 without any bag.

## Limitations / notes

- No sequence of the paper was run. The TIERS and OneDrive links open in a browser with an anonymous guest cookie, which we did not use; with it, the paper's Tables II and III (fixed windows) could be repeated.
- `fetch_data.sh` was tested with a stand-in for a server that cuts the connection, and for a short time with the real server; the bag of our runs came from the same requests with a separate script.
- The paper's other baselines and its adaptive window were not run; the adaptive rule is not in the code.
- The code estimates the pose between both LiDARs from the first Livox frame. On 1018_13 the result was about 15 cm off in height and 1.3 degrees off in pitch from the calibration of the dataset. With the calibrated values and a corrected Livox time (in BotanicGarden the VLP-16 stamps are at the end of the scan, the code takes them as the start; this is a property of the dataset, not an error of the code) the rotation error fell from 0.87 to 0.51 degrees and the ATE to 0.056 m. This is one run.
- The code also writes to fixed folders, `/home/video/evo/` (`unionPoseEstimation.cpp:306`) and `/home/mm_loam/` (`Estimator.cpp:2098, 2122`). The image creates them. If they are missing, the odometry runs as before (244 poses in the same 25 s piece, with and without the folders), but no trajectory file is written, and there is no message about it.
- The launch file has `fasle` instead of `false` at lines 12 and 15. The parameters then keep their default, which is also false, so nothing changes.
- The demo scales the 60 s of the window rule with the playback rate, so that they remain 60 s of data.
- Limits used: `--cpus=3` for runs, 2 jobs for builds, no GPU (`-e NVIDIA_VISIBLE_DEVICES=void`).

## Reviewer note (2026-12-25)

- ATE computed again with a separate script from the stored trajectories and the ground-truth bag (114.2 m): default 1 to 3 give 0.067, 0.074 and 0.069 m, no loop closure 0.064, VLP-16 only 0.058, fixed windows 5/10/15 as in the table, and the runs that lost scans also give the values above. Default 4 did not keep its trajectory, so its 0.075 m is only the printed value.
- Confirmed in the source: the window changes by one frame at most every 60 s, between 3 and 6 (`Estimator.cpp:1781-1800`); the formula of eqs. 20 and 21 is nowhere in the code. Branch `main` has no code, only a README and a licence file; the code is on `master`, which has no licence file.
- The criterion was amended twice before the first run of this sequence (start of the count, cut bag); its limits did not change.
- `partial`: a short sequence that is not in the paper, and the adaptive window of the paper is not in the released code.
