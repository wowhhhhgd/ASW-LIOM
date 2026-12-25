# ASW-LIOM (Han, Li, Hu, "Adaptive Sliding Window Optimization for Multi-Modal LiDAR Inertial
# Odometry and Mapping", IROS 2025) on ROS 1 Melodic / Ubuntu 18.04, CPU only, headless.
# PCL 1.8.1, Eigen 3.3.4 and OpenCV 3.2.0 come from Ubuntu; Ceres 2.1.0 and GTSAM 4.0.2 are built
# from source: the versions listed in the README.
#
# Build:   docker build -t asw-liom:demo .
# Data:    docker/fetch_data.sh $PWD/data     (BotanicGarden 1018_00, 1.4 GB, public SJTU repository, no account;
#          the server often cuts the connection: the longest part is used. A bag that is already there is kept)
# Demo:    docker run --rm --cpus=3 -v $PWD/data:/data:ro asw-liom:demo      (about 8 minutes)
#          Plays the bag into the three nodes of the package, records the odometry, compares it with the ground
#          truth of the dataset and prints one line per criterion. The exit code is 0 if criteria A and B are met.
#          Options (docker run -e): SEQ (1018_00), RATE (0.3), BAG and GT (paths of the two bags, if they have
#          other names), VELO_ONLY (false), LOOP (true), FIXED_WINDOW (0 = the window changes as in the published
#          code), WINDOW_PERIOD (60 s), CALIBRATED (false = LiDAR extrinsics estimated by the code), LIDAR_OFFSET
#          (ns, 0), OUT (results folder), STRICT (0; 1 = also criterion C, the second sequence 1018_13).
#          With other load on the computer use a lower RATE: the code drops scans when it is late.

FROM osrf/ros:melodic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive

# snapshots.ros.org answers 403: only the Ubuntu archive is needed here
RUN rm -f /etc/apt/sources.list.d/ros1-snapshots.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git libapr1-dev libgflags-dev libgoogle-glog-dev libatlas-base-dev \
        libsuitesparse-dev libtbb-dev python-numpy \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 -b 2.1.0 https://github.com/ceres-solver/ceres-solver.git /tmp/ceres \
    && mkdir /tmp/ceres/build && cd /tmp/ceres/build && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
        -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DUSE_CUDA=OFF \
    && make -C /tmp/ceres/build -j2 install && rm -rf /tmp/ceres

# System Eigen (the same as PCL and Ceres) and no -march=native, so that the image is portable
RUN git clone --depth 1 -b 4.0.2 https://github.com/borglab/gtsam.git /tmp/gtsam \
    && mkdir /tmp/gtsam/build && cd /tmp/gtsam/build && cmake .. -DCMAKE_BUILD_TYPE=Release \
        -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_BUILD_TESTS=OFF \
        -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_UNSTABLE=OFF -DGTSAM_BUILD_WRAP=OFF \
    && make -C /tmp/gtsam/build -j2 install && ldconfig && rm -rf /tmp/gtsam

RUN git clone --depth 1 -b v2.3.0 https://github.com/Livox-SDK/Livox-SDK.git /tmp/livox \
    && mkdir -p /tmp/livox/build && cd /tmp/livox/build && cmake .. -DCMAKE_BUILD_TYPE=Release \
    && make -C /tmp/livox/build -j2 install && rm -rf /tmp/livox

COPY . /catkin_ws/src/ASW-LIOM

# livox_ros_driver/.gitignore excludes CMakeLists.txt, so the repository has none for this package:
# take it from the same version of the driver (MIT licence). Then make five constants of the code ROS parameters
# (the defaults are the published values) and guard two empty queues in the case of given extrinsics.
RUN cd /catkin_ws/src/ASW-LIOM \
    && curl -fsSL --retry 5 -o livox_ros_driver/livox_ros_driver/CMakeLists.txt \
        https://raw.githubusercontent.com/Livox-SDK/livox_ros_driver/v2.6.0/livox_ros_driver/CMakeLists.txt \
    && patch -p1 < docker/parameters.patch

# The three steps of the README
RUN . /opt/ros/melodic/setup.sh && cd /catkin_ws \
    && catkin_make -j2 -DCMAKE_BUILD_TYPE=Release -DCATKIN_WHITELIST_PACKAGES="livox_ros_driver" \
    && catkin_make -j2 -DCMAKE_BUILD_TYPE=Release -DCATKIN_WHITELIST_PACKAGES="union_cloud" \
    && catkin_make -j2 -DCMAKE_BUILD_TYPE=Release -DCATKIN_WHITELIST_PACKAGES="asw_liom"

# The code writes its trajectory and the Jacobians to these fixed folders
RUN useradd -m -u 1000 asw && mkdir -p /home/video/evo /home/mm_loam \
    && chown -R asw:asw /home/video /home/mm_loam \
    && chmod +x /catkin_ws/src/ASW-LIOM/docker/*.sh /catkin_ws/src/ASW-LIOM/docker/*.py

ENV ROSCONSOLE_STDOUT_LINE_BUFFERED=1 PYTHONUNBUFFERED=1
USER asw
ENTRYPOINT []
CMD ["/catkin_ws/src/ASW-LIOM/docker/run_demo.sh"]
