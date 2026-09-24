#!/usr/bin/env bash
# Checks worth running before this repo leaves the machine.
#
# The working tree this came from also holds ~170 GB of images of a specific
# robot -- its rootfs, SSH keys and WiFi config. Everything here is meant to be
# source only, so verify that before publishing rather than after.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
FAIL=0
note() { printf "  %-8s %s\n" "$1" "$2"; }

echo "preflight: $ROOT"
echo

echo "[1] tracked content"
N=$(git ls-files | wc -l | tr -d ' ')
SZ=$(git ls-files -z | xargs -0 du -ch 2>/dev/null | tail -1 | cut -f1)
note "ok" "$N files, $SZ"

echo "[2] disk images / captures must not be tracked"
if git ls-files | grep -qE '\.(img|img\.gz|cdr|tar|tar\.gz)$'; then
  git ls-files | grep -E '\.(img|img\.gz|cdr|tar|tar\.gz)$' | sed 's/^/           /'
  note "FAIL" "binary robot artefacts are tracked"; FAIL=1
else
  note "ok" "none tracked"
fi

echo "[3] generated / fetched dirs must not be tracked"
if git ls-files | grep -qE '^(vendor|pkg|native|sim/model)/'; then
  note "FAIL" "generated dirs tracked — setup.sh recreates these"; FAIL=1
else
  note "ok" "vendor/ pkg/ native/ sim/model/ all untracked"
fi

echo "[4] secrets"
# exclude this script: its own pattern literal contains "BEGIN ... PRIVATE KEY",
# so scanning itself made the check fail every time.
SCAN() { git ls-files -z -- . ':!scripts/preflight.sh'; }
HITS=$(SCAN | xargs -0 grep -InE \
  '(BEGIN [A-Z ]*PRIVATE KEY|ssh-rsa AAAA|aws_secret|api[_-]?key[[:space:]]*=[[:space:]]*.{8}|Bearer [A-Za-z0-9._-]{20})' \
  2>/dev/null | head -5)
if [ -n "$HITS" ]; then echo "$HITS" | sed 's/^/           /'; note "FAIL" "possible secret"; FAIL=1
else note "ok" "no key material"; fi

echo "[5] robot identifiers (IP / SSID / MAC / local paths)"
HITS=$(SCAN | xargs -0 grep -InE \
  '192\.168\.(88|123)\.|([0-9a-f]{2}:){5}[0-9a-f]{2}|/Users/[a-z]+/' 2>/dev/null | head -5)
if [ -n "$HITS" ]; then echo "$HITS" | sed 's/^/           /'; note "WARN" "check these before a public push"
else note "ok" "none"; fi

echo "[6] licence"
if [ -f LICENSE ]; then note "ok" "LICENSE present"
else note "WARN" "no LICENSE — required before making this public"; fi

echo "[7] working tree"
if [ -n "$(git status --porcelain)" ]; then
  git status --short | sed 's/^/           /'; note "WARN" "uncommitted changes"
else note "ok" "clean"; fi

echo
[ "$FAIL" = 0 ] && echo "preflight passed" || { echo "preflight FAILED — do not publish"; exit 1; }
