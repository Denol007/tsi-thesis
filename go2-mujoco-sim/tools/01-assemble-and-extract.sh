#!/bin/bash
# Reassemble the 4 gzip members into one disk image, verify, and split out partitions.
set -euo pipefail
BK="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$BK/raw"; OUT="$BK/extracted"; mkdir -p "$OUT"
DISK_BYTES=62545461248

echo "[1/5] Verifying gzip streams..."
for i in 0 1 2 3; do gzip -t "$RAW/mmcblk0.part$i.gz" && echo "  part$i OK"; done

echo "[2/5] Concatenating into single gzip (gzip members concatenate legally)..."
cat "$RAW"/mmcblk0.part0.gz "$RAW"/mmcblk0.part1.gz \
    "$RAW"/mmcblk0.part2.gz "$RAW"/mmcblk0.part3.gz > "$RAW/mmcblk0.img.gz"
gzip -t "$RAW/mmcblk0.img.gz" && echo "  combined OK"

echo "[3/5] Decompressing to sparse raw image..."
gzip -dc "$RAW/mmcblk0.img.gz" > "$OUT/mmcblk0.img"
SZ=$(stat -f%z "$OUT/mmcblk0.img")
echo "  size=$SZ expected=$DISK_BYTES"
[ "$SZ" = "$DISK_BYTES" ] || { echo "SIZE MISMATCH"; exit 1; }

echo "[4/5] Splitting partitions (offsets from GPT, 512B sectors)..."
# name start_sector sector_count
while read -r NAME START COUNT; do
  [ -z "$NAME" ] && continue
  # dd in 1 MiB blocks (all starts are 1 MiB aligned), rounding the length UP,
  # then truncate to the exact partition length. p8 is NOT a whole number of MiB
  # (32534464 sectors = 15885.96875 MiB); without the truncate it would pick up
  # 32 KiB of trailing end-of-disk data, including the backup GPT.
  dd if="$OUT/mmcblk0.img" of="$OUT/$NAME.img" bs=1M \
     iseek=$((START/2048)) count=$(( (COUNT+2047)/2048 )) status=none
  python3 -c "import os,sys; os.truncate(sys.argv[1], int(sys.argv[2]))" \
     "$OUT/$NAME.img" "$(( COUNT*512 ))"
  ACTUAL=$(stat -f%z "$OUT/$NAME.img")
  [ "$ACTUAL" = "$(( COUNT*512 ))" ] || { echo "  $NAME.img SIZE MISMATCH: $ACTUAL != $(( COUNT*512 ))"; exit 1; }
  echo "  $NAME.img  ($ACTUAL bytes, exact)"
done <<'PARTS'
p1-uboot 16384 8192
p2-misc 24576 8192
p3-uni 32768 4096
p4-boot 36864 131072
p5-recovery 167936 262144
p6-backup 430080 65536
p7-rootfs 495616 89128960
p8-userdata 89624576 32534464
PARTS

echo "[5/5] Checksums..."
( cd "$OUT" && shasum -a 256 *.img > "$BK/SHA256SUMS-extracted.txt" )
ls -la "$OUT"
echo "DONE"
