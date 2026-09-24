#!/usr/bin/env bash
# Restore a backup made by scripts/archive-raw.sh.
#
#   scripts/restore-archive.sh <archive-dir> [outdir] [--verify-only]
#
# Passphrase is read from, in order: $GO2_ARCHIVE_PASS, the
# <name>.passphrase.txt next to the parts (only present if you kept the archive
# local), otherwise it prompts. The passphrase is never written to disk here.
#
# --verify-only checks the parts and that the passphrase decrypts, without
# unpacking 6 GB. Worth running against the copy in the cloud now and then: an
# archive you have never restored is a hope, not a backup.
set -euo pipefail
SRC="${1:?usage: restore-archive.sh <archive-dir> [outdir] [--verify-only]}"
SRC="$(cd "$SRC" && pwd)"
OUT="${2:-$SRC/restored}"
[ "${OUT:0:2}" = "--" ] && OUT="$SRC/restored"
VERIFY_ONLY=0
for a in "$@"; do [ "$a" = "--verify-only" ] && VERIFY_ONLY=1; done

SUMS="$(ls "$SRC"/*.sha256 2>/dev/null | head -1)"
[ -n "$SUMS" ] || { echo "no .sha256 in $SRC"; exit 1; }
NAME="$(basename "$SUMS" .sha256)"

echo "[1/5] verifying parts"
( cd "$SRC" && shasum -a 256 -c "$(basename "$SUMS")" ) || { echo "CHECKSUM MISMATCH — do not trust this copy"; exit 1; }

ENC="$SRC/$NAME.tar.enc"
PLAIN_TAR="$SRC/$NAME.tar"
JOINED=0
if ls "$SRC/$NAME.tar.enc.part"* >/dev/null 2>&1; then
  echo "[2/5] rejoining parts"
  cat "$SRC/$NAME.tar.enc.part"* > "$ENC"; JOINED=1
elif [ -f "$ENC" ]; then
  echo "[2/5] single encrypted file"
elif [ -f "$PLAIN_TAR" ]; then
  echo "[2/5] unencrypted archive"
else
  echo "nothing to restore in $SRC"; exit 1
fi

cleanup() { [ "$JOINED" = 1 ] && rm -f "$ENC"; }
trap cleanup EXIT

if [ -f "$ENC" ]; then
  if   [ -n "${GO2_ARCHIVE_PASS:-}" ]; then PASS="$GO2_ARCHIVE_PASS"
  elif [ -f "$SRC/$NAME.passphrase.txt" ]; then PASS="$(cat "$SRC/$NAME.passphrase.txt")"
       echo "      using $NAME.passphrase.txt"
  else read -r -s -p "      passphrase: " PASS; echo; fi

  echo "[3/5] decrypting"
  if [ "$VERIFY_ONLY" = 1 ]; then
    # Decrypt just the head and confirm it is a tar (ustar magic at offset 257).
    # Write it to a file rather than testing the pipeline directly: `head -c`
    # closes the pipe, openssl dies with SIGPIPE 141, and `set -o pipefail`
    # propagates that even when the magic matched — which made this report a
    # perfectly good archive as corrupt.
    HEAD_TMP="$(mktemp)"
    openssl enc -d -aes-256-ctr -pbkdf2 -iter 600000 -in "$ENC" -pass "pass:$PASS" 2>/dev/null \
      | head -c 1024 > "$HEAD_TMP" || true
    MAGIC="$(dd if="$HEAD_TMP" bs=1 skip=257 count=5 2>/dev/null || true)"
    rm -f "$HEAD_TMP"
    if [ "$MAGIC" = "ustar" ]; then
      echo "      passphrase OK, payload is a valid tar"
      echo; echo "verify-only: archive is intact and decryptable"; exit 0
    fi
    echo "      DECRYPT FAILED — wrong passphrase or corrupt archive"; exit 1
  fi
  mkdir -p "$OUT"
  openssl enc -d -aes-256-ctr -pbkdf2 -iter 600000 -in "$ENC" -out "$OUT/$NAME.tar" -pass "pass:$PASS" \
    || { echo "      DECRYPT FAILED"; exit 1; }
  TAR="$OUT/$NAME.tar"
else
  [ "$VERIFY_ONLY" = 1 ] && { echo "verify-only: parts OK (unencrypted)"; exit 0; }
  mkdir -p "$OUT"; TAR="$PLAIN_TAR"
fi

echo "[4/5] extracting"
tar -xf "$TAR" -C "$OUT"
[ "$TAR" = "$OUT/$NAME.tar" ] && rm -f "$TAR"

echo "[5/5] verifying restored image against its original checksum"
if [ -f "$OUT/SHA256SUMS-raw.txt" ] && [ -f "$OUT/raw/mmcblk0.img.gz" ]; then
  WANT=$(grep 'mmcblk0\.img\.gz$' "$OUT/SHA256SUMS-raw.txt" | awk '{print $1}')
  GOT=$(shasum -a 256 "$OUT/raw/mmcblk0.img.gz" | awk '{print $1}')
  if [ "$WANT" = "$GOT" ]; then echo "      mmcblk0.img.gz matches the original ($GOT)"
  else echo "      MISMATCH  want $WANT  got $GOT"; exit 1; fi
fi
echo
echo "restored -> $OUT"
du -sh "$OUT"/* 2>/dev/null | sed 's/^/  /'
echo
echo "rebuild the partition images with:  tools/01-assemble-and-extract.sh"
