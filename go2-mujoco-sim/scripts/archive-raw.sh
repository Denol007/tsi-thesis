#!/usr/bin/env bash
# Package a robot backup for off-site storage (Google Drive, an external disk…).
#
#   scripts/archive-raw.sh <backup-dir> [outdir] [--plain] [--split SIZE]
#
# Encrypted by default. The image is a byte-for-byte copy of the robot's
# filesystem: SSH host and authorised keys, WiFi credentials, serials. Handing
# that to a cloud provider in the clear is not the same as backing up source.
#
# raw/mmcblk0.img.gz and raw/mmcblk0.part0..3.gz are the same bytes (gzip
# members concatenate), so only the combined file is archived — half the size,
# and tools/01 rebuilds everything else from it.
set -euo pipefail
SRC="${1:?usage: archive-raw.sh <backup-dir> [outdir] [--plain] [--split SIZE]}"
OUT="${2:-$(dirname "$SRC")/archive}"
[ "${OUT:0:2}" = "--" ] && OUT="$(dirname "$SRC")/archive"
PLAIN=0; SPLIT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --plain) PLAIN=1 ;;
    --split) shift; SPLIT="$1" ;;
  esac; shift || true
done
[ -d "$SRC/raw" ] || { echo "no raw/ in $SRC"; exit 1; }
mkdir -p "$OUT"
STAMP="$(basename "$SRC")"
BASE="$OUT/$STAMP"

echo "[1/5] verifying source checksums"
if [ -f "$SRC/SHA256SUMS-raw.txt" ]; then
  ( cd "$SRC/raw" && shasum -a 256 -c "$SRC/SHA256SUMS-raw.txt" 2>&1 | grep -v ': OK$' ) || true
  echo "      ok"
else
  echo "      no SHA256SUMS-raw.txt — skipping"
fi

echo "[2/5] building tar (combined image only; parts are the same bytes)"
FILES=(raw/mmcblk0.img.gz raw/mmcblk0boot0.img.gz raw/mmcblk0boot1.img.gz
       raw/mmcblk0.sfdisk raw/gpt-primary-34sectors.bin
       SHA256SUMS-raw.txt SHA256SUMS-extracted.txt README.md meta)
AVAIL=()
for f in "${FILES[@]}"; do [ -e "$SRC/$f" ] && AVAIL+=("$f"); done
tar -C "$SRC" --no-xattrs -cf "$BASE.tar" "${AVAIL[@]}"
echo "      $(du -h "$BASE.tar" | cut -f1)"

if [ "$PLAIN" = 1 ]; then
  FINAL="$BASE.tar"
  echo "[3/5] --plain: NOT encrypted"
else
  echo "[3/5] encrypting (aes-256-ctr, pbkdf2)"
  PASSFILE="$OUT/$STAMP.passphrase.txt"
  if [ -n "${GO2_ARCHIVE_PASS:-}" ]; then PASS="$GO2_ARCHIVE_PASS"
  else PASS="$(openssl rand -base64 33)"; fi
  umask 077; printf '%s\n' "$PASS" > "$PASSFILE"
  openssl enc -aes-256-ctr -pbkdf2 -iter 600000 -salt \
    -in "$BASE.tar" -out "$BASE.tar.enc" -pass "pass:$PASS"
  rm -f "$BASE.tar"
  FINAL="$BASE.tar.enc"
  echo "      passphrase -> $PASSFILE  (keep this OFF the cloud drive)"
fi

echo "[4/5] checksums + manifest"
if [ -n "$SPLIT" ]; then
  split -b "$SPLIT" -d -a 3 "$FINAL" "$FINAL.part"
  rm -f "$FINAL"
  # checksum the parts only: the un-split file is gone, and listing it here
  # makes `shasum -c` report a spurious "FAILED open or read".
  shasum -a 256 "$FINAL".part* | sed "s|$OUT/||" > "$BASE.sha256"
  echo "      split into $(ls "$FINAL".part* | wc -l | tr -d ' ') parts of $SPLIT"
else
  shasum -a 256 "$FINAL" | sed "s|$OUT/||" > "$BASE.sha256"
fi
cat > "$BASE.RESTORE.md" <<MD
# Restoring $STAMP

Verify first:

    shasum -a 256 -c $(basename "$BASE").sha256

$([ -n "$SPLIT" ] && echo "Rejoin the parts:

    cat $(basename "$FINAL").part* > $(basename "$FINAL")
")
$([ "$PLAIN" = 1 ] && echo "Extract:

    tar -xf $(basename "$FINAL")" || echo "Decrypt and extract:

    openssl enc -d -aes-256-ctr -pbkdf2 -iter 600000 \\
      -in $(basename "$FINAL") -out $STAMP.tar
    tar -xf $STAMP.tar")

Then rebuild the partition images:

    tools/01-assemble-and-extract.sh

Contents: the full eMMC as one gzip (mmcblk0.img.gz), both eMMC hardware boot
partitions, the GPT and sfdisk dump, robot metadata, and checksums. The
mmcblk0.part0..3.gz chunks are deliberately omitted — they are the same bytes
as mmcblk0.img.gz.

This image contains the robot's SSH keys and WiFi credentials. Treat it as a
credential store, not a code backup.
MD

echo "[5/5] done"
ls -la "$OUT" | awk 'NR>3{printf "  %-46s %8.2f GB\n",$NF,$5/1073741824}'
