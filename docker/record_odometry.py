#!/usr/bin/env python
"""Write /livox_odometry_mapped to a TUM file; stop when no pose has arrived for a while."""
import os
import sys
import time

import rospy
from nav_msgs.msg import Odometry


class Recorder(object):
    def __init__(self, path):
        self.out = open(path, "w")
        self.last = None
        self.count = 0
        rospy.Subscriber("/livox_odometry_mapped", Odometry, self.callback, queue_size=1000)

    def callback(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.out.write("%.9f %.6f %.6f %.6f %.8f %.8f %.8f %.8f\n" % (
            msg.header.stamp.to_sec(), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        self.out.flush()
        self.last = time.time()
        self.count += 1


def main():
    path, bag_done = sys.argv[1:3]
    idle = float(os.environ.get("IDLE", "15"))
    rospy.init_node("record_odometry")
    rec = Recorder(path)
    while not rospy.is_shutdown():
        time.sleep(1)
        if os.path.exists(bag_done):
            since = rec.last or os.path.getmtime(bag_done)
            since = max(since, os.path.getmtime(bag_done))
            if time.time() - since > idle:
                break
    print("[demo] poses recorded: %d" % rec.count)


if __name__ == "__main__":
    main()
