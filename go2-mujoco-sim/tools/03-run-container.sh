#!/bin/bash
# Run the Go2 userland natively (Apple Silicon is aarch64 — same ISA as the RK3588S).
set -euo pipefail
TAG="${1:-go2-rootfs:live}"
exec docker run --rm -it --platform linux/arm64 \
  --hostname Unitree \
  -e LANG=C.UTF-8 \
  "$TAG" /bin/bash
