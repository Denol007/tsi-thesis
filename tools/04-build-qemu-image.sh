#!/bin/bash
# Build a QEMU-bootable copy of the Go2 rootfs.
#
# Why this is needed: the stock RK3588S kernel (5.10.176-rt86+) is built with NO
# virtio support at all (no VIRTIO_BLK/NET/MMIO/PCI, no PCI_HOST_GENERIC), so it
# cannot see any disk or NIC on QEMU's 'virt' machine. We therefore install a
# stock Ubuntu focal arm64 generic kernel + initramfs INTO A COPY of the rootfs.
# The original image in ../extracted is never modified.
set -euo pipefail
BK="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$BK/extracted"; EMU="$BK/emulation"; mkdir -p "$EMU"
SRC="$OUT/p7-rootfs.img"
DST="$EMU/go2-qemu-rootfs.img"
GROW_GB="${GROW_GB:-2}"    # headroom for the new kernel packages

[ -f "$SRC" ] || { echo "missing $SRC — run 01 first"; exit 1; }

if [ ! -f "$DST" ]; then
  echo "[1/4] Copying rootfs image (sparse) -> $DST"
  cp -c "$SRC" "$DST" 2>/dev/null || cp "$SRC" "$DST"
fi

echo "[2/4] Installing generic kernel + initramfs into the copy (arm64 chroot)..."
docker run --rm -i --privileged --platform linux/arm64 \
  -v "$EMU":/emu ubuntu:20.04 bash -s <<'INNER'
set -e
apt-get -qq update >/dev/null 2>&1 || true
DEBIAN_FRONTEND=noninteractive apt-get -qq install -y e2fsprogs >/dev/null 2>&1 || true

IMG=/emu/go2-qemu-rootfs.img
e2fsck -fp "$IMG" || true                     # image was taken from a live fs

mkdir -p /mnt/r
mount -o loop "$IMG" /mnt/r
mount -t proc  proc  /mnt/r/proc
mount -t sysfs sys   /mnt/r/sys
mount --bind /dev     /mnt/r/dev
mount --bind /dev/pts /mnt/r/dev/pts
cp /etc/resolv.conf /mnt/r/etc/resolv.conf

chroot /mnt/r /bin/bash -e <<'CHROOT'
export DEBIAN_FRONTEND=noninteractive
# Focal is past standard EOL on some mirrors; tolerate index failures.
apt-get update || true
apt-get install -y --no-install-recommends initramfs-tools linux-image-generic
KVER=$(ls -1 /lib/modules | grep -v "rt86" | sort -V | tail -1)
echo "installed kernel: $KVER"
# make sure virtio is in the initrd regardless of host hardware detection
printf '%s\n' virtio virtio_pci virtio_blk virtio_net virtio_console \
       virtio_mmio virtio_scsi ext4 >> /etc/initramfs-tools/modules
sed -i 's/^MODULES=.*/MODULES=most/' /etc/initramfs-tools/initramfs.conf || true
update-initramfs -c -k "$KVER"
# a serial getty so the QEMU console gives a login prompt
systemctl enable serial-getty@ttyAMA0.service || true
CHROOT

# export kernel + initrd for QEMU's -kernel/-initrd
cp /mnt/r/boot/vmlinuz-* /emu/ 2>/dev/null || true
cp /mnt/r/boot/initrd.img-* /emu/ 2>/dev/null || true
# record the rootfs UUID for the kernel cmdline
blkid -s UUID -o value "$IMG" > /emu/rootfs.uuid || true

umount /mnt/r/dev/pts /mnt/r/dev /mnt/r/sys /mnt/r/proc
umount /mnt/r
INNER

echo "[3/4] Decompressing vmlinuz if gzipped (QEMU -kernel wants a raw Image)..."
cd "$EMU"
for k in vmlinuz-*; do
  [ -e "$k" ] || continue
  if file "$k" | grep -qi gzip; then gzip -dc "$k" > "Image-${k#vmlinuz-}"; else cp "$k" "Image-${k#vmlinuz-}"; fi
done

echo "[4/4] Result:"
ls -la "$EMU"
