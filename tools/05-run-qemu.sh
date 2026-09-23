#!/bin/bash
# Boot the Go2 rootfs as a full aarch64 VM.
#   ACCEL=hvf  (default) -> hardware virtualisation, near-native speed
#   ACCEL=tcg            -> true instruction emulation (slow but fully emulated CPU)
#   CPU=cortex-a76 etc.  -> override the emulated core (tcg only)
set -euo pipefail
BK="$(cd "$(dirname "$0")/.." && pwd)"
EMU="$BK/emulation"
ACCEL="${ACCEL:-hvf}"
MEM="${MEM:-4096}"
SMP="${SMP:-4}"
SSHPORT="${SSHPORT:-2222}"

KERNEL=$(ls -1 "$EMU"/Image-* 2>/dev/null | sort -V | tail -1)
INITRD=$(ls -1 "$EMU"/initrd.img-* 2>/dev/null | sort -V | tail -1)
DISK="$EMU/go2-qemu-rootfs.img"
for f in "$KERNEL" "$INITRD" "$DISK"; do
  [ -n "${f:-}" ] && [ -f "$f" ] || { echo "missing artifact (run 04 first): $f"; exit 1; }
done
UUID=$(cat "$EMU/rootfs.uuid" 2>/dev/null || echo "")
ROOTARG="root=/dev/vda"; [ -n "$UUID" ] && ROOTARG="root=UUID=$UUID"

if [ "$ACCEL" = "hvf" ]; then CPUARG="host"; else CPUARG="${CPU:-cortex-a72}"; fi

echo "kernel : $(basename "$KERNEL")"
echo "initrd : $(basename "$INITRD")"
echo "disk   : $DISK"
echo "accel  : $ACCEL   cpu: $CPUARG   smp: $SMP   mem: ${MEM}M"
echo "ssh    : ssh -p $SSHPORT root@localhost   (once the VM is up)"
echo "exit   : Ctrl-A then X"
echo

exec qemu-system-aarch64 \
  -machine virt,gic-version=3 \
  -accel "$ACCEL" \
  -cpu "$CPUARG" \
  -smp "$SMP" -m "$MEM" \
  -kernel "$KERNEL" \
  -initrd "$INITRD" \
  -append "$ROOTARG rw rootwait console=ttyAMA0 net.ifnames=0 systemd.unified_cgroup_hierarchy=0" \
  -drive file="$DISK",format=raw,if=none,id=hd0,cache=writeback \
  -device virtio-blk-pci,drive=hd0 \
  -netdev user,id=n0,hostfwd=tcp::"$SSHPORT"-:22 \
  -device virtio-net-pci,netdev=n0 \
  -device virtio-rng-pci \
  -nographic
