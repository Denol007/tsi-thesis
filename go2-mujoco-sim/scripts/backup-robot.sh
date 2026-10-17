#!/usr/bin/env bash
# Image a physical Go2's eMMC over SSH.
#
#   scripts/backup-robot.sh root@192.168.x.x [outdir]
#
# gzip runs ON THE ROBOT, so only compressed bytes cross the link. Running it
# locally instead pushes the whole 58 GB uncompressed and takes ~6x longer.
# The disk is read in 4 parallel chunks; gzip members concatenate, so the parts
# join into one valid .gz.
#
# The robot stays running: this is a live, crash-consistent image, the same as
# pulling power. Expect e2fsck to replay the journal on first use. Quiescing a
# robot's control stack is a physical-safety decision and is left to you.
set -euo pipefail
ROBOT="${1:?usage: backup-robot.sh user@host [outdir]}"
OUT="${2:-go2-backup-$(date +%Y%m%d)}"
SSHOPTS="-o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -c aes128-gcm@openssh.com"
mkdir -p "$OUT/raw" "$OUT/meta"

DEV=$(ssh $SSHOPTS "$ROBOT" 'lsblk -ndo NAME,TYPE | awk "\$2==\"disk\"&&\$1~/mmcblk[0-9]+$/{print \$1;exit}"')
[ -n "$DEV" ] || { echo "no eMMC found"; exit 1; }
BYTES=$(ssh $SSHOPTS "$ROBOT" "blockdev --getsize64 /dev/$DEV")
MIB=$(( BYTES / 1048576 ))
(( MIB * 1048576 == BYTES )) || { echo "disk is not a whole number of MiB ($BYTES)"; exit 1; }
CH=$(( MIB / 4 ))
(( CH * 4 == MIB )) || { echo "size $MIB MiB not divisible by 4"; exit 1; }
echo "device /dev/$DEV  $BYTES bytes  -> 4 x $CH MiB"

for f in lsblk:"lsblk -o NAME,SIZE,TYPE,FSTYPE,LABEL,PARTLABEL,PARTUUID,UUID,MOUNTPOINT" \
         sfdisk:"sfdisk --dump /dev/$DEV" blkid:blkid df:"df -hT" uname:"uname -a" \
         os-release:"cat /etc/os-release" cmdline:"cat /proc/cmdline" \
         cpuinfo:"cat /proc/cpuinfo" dpkg:"dpkg -l" lsmod:lsmod dmesg:dmesg ps:"ps auxf"; do
  ssh $SSHOPTS "$ROBOT" "${f#*:}" > "$OUT/meta/${f%%:*}.txt" 2>&1 || true
done
echo "metadata captured"

ssh $SSHOPTS "$ROBOT" sync || true
for i in 0 1 2 3; do
  ssh $SSHOPTS "$ROBOT" \
    "nice -n 5 ionice -c 2 -n 4 dd if=/dev/$DEV bs=1M skip=$((i*CH)) count=$CH iflag=direct 2>/tmp/dd_$i.err | nice -n 5 gzip -1" \
    > "$OUT/raw/$DEV.part$i.gz" &
done
wait
for i in 0 1 2 3; do ssh $SSHOPTS "$ROBOT" "cat /tmp/dd_$i.err; rm -f /tmp/dd_$i.err" > "$OUT/raw/chunk$i.dderr" 2>&1; done
for d in ${DEV}boot0 ${DEV}boot1; do
  ssh $SSHOPTS "$ROBOT" "test -b /dev/$d && dd if=/dev/$d bs=1M iflag=direct 2>/dev/null | gzip -1" \
    > "$OUT/raw/$d.img.gz" 2>/dev/null || rm -f "$OUT/raw/$d.img.gz"
done

echo; for i in 0 1 2 3; do printf "part%s " $i; gzip -t "$OUT/raw/$DEV.part$i.gz" && echo OK || echo FAIL; done
grep -h "bytes" "$OUT"/raw/chunk*.dderr | sed 's/^/  /'
echo; echo "-> $OUT   ($(du -sh "$OUT" | cut -f1))"
echo "   reassemble + split partitions with tools/01-assemble-and-extract.sh"
