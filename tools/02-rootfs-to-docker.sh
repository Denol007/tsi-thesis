#!/bin/bash
# Turn the extracted ext4 rootfs into a runnable arm64 container image.
# macOS cannot mount ext4, so a privileged linux/arm64 helper does the loop-mount
# and streams the tar STRAIGHT into `docker import` — writing a 6.8 GB tar out to
# the macOS filesystem and reading it back makes this ~3x slower over virtiofs.
# noload: the image came off a live system, so its ext4 journal is unclean and a
# plain read-only mount is refused.
set -euo pipefail
BK="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$BK/extracted"
PART="${1:-p7-rootfs}"
TAG="${2:-go2-rootfs:live}"

[ -f "$OUT/$PART.img" ] || { echo "missing $OUT/$PART.img — run 01 first"; exit 1; }

echo "Streaming $PART.img -> docker image $TAG ..."
docker run --rm --privileged --platform linux/arm64 -v "$OUT":/img:ro ubuntu:20.04 \
  bash -c "
    set -e
    mkdir -p /mnt/r
    mount -o ro,noload,loop /img/$PART.img /mnt/r
    tar -C /mnt/r --numeric-owner \
        --exclude=./proc/* --exclude=./sys/* --exclude=./dev/* \
        --exclude=./run/* --exclude=./tmp/* --exclude=./lost+found \
        -cf - . 2>/dev/null
  " | docker import --platform linux/arm64 \
        -c 'ENV LANG=C.UTF-8' \
        -c 'ENV LD_LIBRARY_PATH=/unitree/lib' \
        -c 'CMD ["/bin/bash"]' \
        - "$TAG"

docker images "$TAG"
