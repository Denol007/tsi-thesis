#!/bin/bash
# Build the arm64 container image from the RUNNING QEMU VM rather than from the
# ext4 image directly. Walking the ext4 through Docker Desktop's virtiofs runs at
# ~70 MB/min because every seek pays virtiofs latency; the VM reads its own
# virtio-blk disk natively and streams over the port-2222 forward instead.
#
# The generic kernel that tools/04 installed is excluded, so the image contains
# the robot's own userland and nothing else.
set -euo pipefail
TAG="${1:-go2-rootfs:live}"
PORT="${2:-2222}"
SSHOPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o Compression=no"

pgrep -f qemu-system-aarch64 >/dev/null || { echo "QEMU VM not running (tools/05)"; exit 1; }

ssh $SSHOPTS -p "$PORT" root@localhost '
  tar -C / --numeric-owner -cf - \
    --exclude=./proc --exclude=./sys --exclude=./dev --exclude=./run \
    --exclude=./tmp --exclude=./lost+found --exclude=./mnt --exclude=./media \
    --exclude=./boot \
    --exclude=./lib/modules/5.4.0-216-generic \
    --exclude=./var/cache/apt/archives \
    --exclude=./lib/firmware \
    . 2>/dev/null' \
| docker import --platform linux/arm64 \
    -c 'ENV LANG=C.UTF-8' \
    -c 'ENV LD_LIBRARY_PATH=/unitree/lib' \
    -c 'CMD ["/bin/bash"]' \
    - "$TAG"

docker images "$TAG"
