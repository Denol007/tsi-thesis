# Go2 MuJoCo simulator + DDS bridge + LiDAR + RC GUI.
# Separate from the Go2 rootfs container: that one is Ubuntu 20.04 / Python 3.8,
# but mujoco-lidar needs Python >= 3.10. The two talk over DDS on the go2net network.
FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates \
      libosmesa6 libosmesa6-dev libgl1 libglew-dev libglfw3 \
      pkg-config \
 && rm -rf /var/lib/apt/lists/*

# CycloneDDS C library — the Python binding needs libddsc; there is no distro package.
ARG CDDS_VER=0.10.5
RUN git clone --depth 1 -b ${CDDS_VER} https://github.com/eclipse-cyclonedds/cyclonedds.git /src/cdds \
 && cmake -S /src/cdds -B /src/cdds/build \
      -DCMAKE_INSTALL_PREFIX=/opt/cyclonedds \
      -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DENABLE_SECURITY=OFF \
      -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /src/cdds/build --target install -j"$(nproc)" \
 && rm -rf /src/cdds

ENV CYCLONEDDS_HOME=/opt/cyclonedds
ENV LD_LIBRARY_PATH=/opt/cyclonedds/lib

RUN pip install --no-cache-dir \
      "numpy>=1.24,<2" scipy \
      mujoco \
      cyclonedds==0.10.2 \
      pillow \
      flask

# MuJoCo-LiDAR (CPU backend: mj_multiRay, no GPU needed)
COPY vendor/MuJoCo-LiDAR /src/mujoco-lidar
RUN pip install --no-cache-dir --no-deps /src/mujoco-lidar

ENV MUJOCO_GL=osmesa
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/opt/go2/pkg:/opt/go2/sim
WORKDIR /opt/go2/sim
CMD ["python3", "-c", "import mujoco, mujoco_lidar, cyclonedds; print('sim image OK')"]
