#!/usr/bin/env bash
# Create the GitHub repo and push. Private by default.
#
#   scripts/publish.sh                      private repo named after the dir
#   scripts/publish.sh my-name              private, chosen name
#   scripts/publish.sh my-name --public     public (asks twice)
#   scripts/publish.sh my-name --yes        skip the confirm (private only)
#
# Runs scripts/preflight.sh first and refuses to push if it fails — this tree
# was extracted from a working directory that also holds full disk images of a
# physical robot, and a mistake here publishes its keys and WiFi config.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

NAME="${1:-$(basename "$ROOT")}"
VIS=private; YES=0
for a in "$@"; do
  [ "$a" = "--public" ] && VIS=public
  [ "$a" = "--yes" ] && YES=1
done

command -v gh >/dev/null || { echo "gh not installed: brew install gh"; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "not logged in: gh auth login"; exit 1; }

"$ROOT/scripts/preflight.sh" || exit 1
echo

if [ "$VIS" = public ] && [ ! -f LICENSE ]; then
  echo "refusing --public with no LICENSE file."
  echo "add one (e.g. gh repo license list) and rerun."
  exit 1
fi

echo "about to create a $VIS repo '$NAME' and push $(git rev-list --count HEAD) commit(s):"
git log --oneline | sed 's/^/  /'
echo
if [ "$VIS" = public ]; then
  echo "THIS WILL BE PUBLIC. tools/ contains scripts for imaging a Go2's eMMC."
  read -r -p "type PUBLIC to confirm: " c; [ "$c" = "PUBLIC" ] || { echo aborted; exit 1; }
fi
if [ "$YES" != 1 ]; then
  read -r -p "push to github as $VIS? [y/N] " y; [ "$y" = y ] || { echo aborted; exit 1; }
fi

if git remote get-url origin >/dev/null 2>&1; then
  echo "origin exists -> pushing"
  git push -u origin HEAD
else
  gh repo create "$NAME" "--$VIS" --source=. --remote=origin --push
fi
echo
echo "pushed: $(git remote get-url origin)"
