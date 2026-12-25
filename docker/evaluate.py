#!/usr/bin/env python
"""ATE of a trajectory against the BotanicGarden ground truth, and run statistics of the nodes.

evaluate.py <estimate.tum> <ground truth bag> <sensor bag> <log folder>
The estimate is the pose of the Livox Avia, the ground truth that of the VLP-16: the calibration of the
dataset (T_vlp16_livox) moves the estimate to the VLP-16. SE(3) alignment, translation RMSE (as evo_ape -a).
"""
import glob
import os
import re
import sys

import numpy as np
import rosbag

T_VLP16_LIVOX = np.array([
    [0.999720933555628, -0.021115535897662, -0.010640937263403, 0.078892984525472],
    [0.021249959531846, 0.999693558510151, 0.012715737127740, -0.006616171231626],
    [0.010369166083027, -0.012938412074152, 0.999862897778174, -0.176409152221505],
    [0.0, 0.0, 0.0, 1.0]])


def rotation(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_ground_truth(path):
    rows = []
    with rosbag.Bag(path) as bag:
        for _, msg, _ in bag.read_messages():
            p = msg.pose.position
            rows.append([msg.header.stamp.to_sec(), p.x, p.y, p.z])
    rows = np.array(rows)
    return rows[np.argsort(rows[:, 0], kind="mergesort")]


def align(src, dst):
    a, b = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((dst - b).T.dot(src - a))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u.dot(vt)))])
    r = u.dot(d).dot(vt)
    return src.dot(r.T) + b - r.dot(a)


def path_length(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def node_log(folder, node):
    text = ""
    for name in sorted(glob.glob(os.path.join(folder, "*-*-*", node + "*.log"))):
        with open(name) as f:
            text += f.read()
    return text


def last_number(pattern, text):
    found = re.findall(pattern, text)
    return float(found[-1]) if found else float("nan")


def word(good):
    return "PASS" if good else "FAIL"


def main():
    est_file, gt_file, bag_file, logs = sys.argv[1:5]
    with rosbag.Bag(bag_file) as bag:
        # the method needs both LiDARs, and the Livox starts about 16 s after the VLP-16
        start = next(m for _, m, _ in bag.read_messages("/livox/lidar")).header.stamp.to_sec()
        scans = sum(m.header.stamp.to_sec() >= start for _, m, _ in bag.read_messages("/velodyne_points"))
    est = np.loadtxt(est_file, ndmin=2)
    if len(est) < 10:
        print("[demo] only %d poses" % len(est))
        print("[demo] RESULT: FAIL")
        return 1
    gt = read_ground_truth(gt_file)
    gt = gt[gt[:, 0] >= start]
    lever = np.linalg.inv(T_VLP16_LIVOX)[:3, 3]
    pos = np.array([rotation(e[4:8]).dot(lever) + e[1:4] for e in est])

    inside = (est[:, 0] >= gt[0, 0]) & (est[:, 0] <= gt[-1, 0])
    right = np.clip(np.searchsorted(gt[:, 0], est[:, 0]), 1, len(gt) - 1)
    inside &= gt[right, 0] - gt[right - 1, 0] < 0.25  # no interpolation over gaps
    ref = np.column_stack([np.interp(est[inside, 0], gt[:, 0], gt[:, k]) for k in (1, 2, 3)])
    err = np.linalg.norm(align(pos[inside], ref) - ref, axis=1)
    ate = np.sqrt((err ** 2).mean())
    covered = gt[(gt[:, 0] >= est[0, 0]) & (gt[:, 0] <= est[-1, 0])]
    length = path_length(covered[:, 1:4])

    pose_log = node_log(logs, "mm_PoseEstimation")
    windows = re.findall(r"^s_w_s: (\d+)", pose_log, re.M)
    changes = [w for i, w in enumerate(windows) if i == 0 or w != windows[i - 1]]
    print("[demo] VLP-16 scans since the Livox starts %d, poses %d (%.1f %%), compared with the ground truth %d" % (
        scans, len(est), 100.0 * len(est) / scans, inside.sum()))
    print("[demo] ground truth over these poses: %.1f m in %.1f s; estimated length %.1f m" % (
        length, covered[-1, 0] - covered[0, 0], path_length(pos)))
    print("[demo] window lengths used: %s; loop factors: %d" % (
        " -> ".join(changes), len(re.findall(r"add loop factor", pose_log))))
    print("[demo] mean time per frame, optimisation %.1f ms, features %.1f ms, preprocess %.1f ms" % (
        1e3 * last_number(r"Time cost : ([0-9.e+-]+)", pose_log),
        1e3 * last_number(r"FeatureExtraction\]Time cost : ([0-9.e+-]+)", node_log(logs, "rosout")),
        1e3 * last_number(r"LidarAligner\]Time cost : ([0-9.e+-]+)", node_log(logs, "rosout"))))
    print("[demo] ATE RMSE %.3f m, max %.3f m = %.3f %% of the path" % (ate, err.max(), 100 * ate / length))
    print("[demo] the paper's window rule (eqs. 20 and 21, 5 to 15 frames) is not in the code: not evaluated")
    limit = float(os.environ.get("MAX_ATE_PERCENT", "0.5"))
    share = 100.0 * len(est) / scans
    complete = share >= 95 and inside.sum() >= 0.9 * len(est)
    accurate = 100 * ate / length <= limit
    print("[demo] A. a pose for at least 95 %% of the scans: %s (%.1f %%)" % (word(complete), share))
    print("[demo] B. ATE RMSE of at most %g %% of the path: %s (%.3f %%)" % (limit, word(accurate), 100 * ate / length))
    print("[demo] C. the same for a second sequence (1018_13): only checked with STRICT=1")
    if not complete:
        print("[demo] scans were lost, the computer is too slow or busy: try a lower RATE")
    good = complete and accurate
    print("[demo] RESULT (A and B): %s" % word(good))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
