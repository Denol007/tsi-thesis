#!/usr/bin/env bash
# One-time setup. Fetches third-party sources (not vendored here, so their
# licences stay with them), patches the Go2 MJCF, and builds what you asked for.
#
#   scripts/setup.sh              docker images only
#   scripts/setup.sh --native     + macOS venv for the native mjpython window
#   scripts/setup.sh --all        both
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
V="$ROOT/vendor"
NATIVE=0; DOCKER=1
for a in "$@"; do
  case "$a" in
    --native) NATIVE=1; DOCKER=0 ;;
    --all)    NATIVE=1; DOCKER=1 ;;
    --docker) DOCKER=1 ;;
  esac
done
mkdir -p "$V"

# Shallow + sparse clones, not tarballs. The mujoco_menagerie tarball is ~500 MB
# and we need one ~5 MB directory from it; downloading the whole thing routinely
# stalled. Progress is shown so a slow network does not look like a hang.
clone() {  # repo dir name [sparse-subdirs, space separated]
  local repo="$1" dir="$2" name="$3" sub="${4:-}"
  if [ -d "$dir" ]; then
    echo "[skip]  $name"
    # the wanted subset can grow (e.g. a new object in the apartment)
    [ -n "$sub" ] && git -C "$dir" sparse-checkout set $sub
    return 0
  fi
  echo "[fetch] $name"
  if [ -n "$sub" ]; then
    git clone --depth 1 --filter=blob:none --sparse "$repo" "$dir" \
      || { echo "  clone failed: $repo"; return 1; }
    git -C "$dir" sparse-checkout set $sub \
      || { echo "  sparse-checkout failed"; return 1; }
  else
    git clone --depth 1 "$repo" "$dir" || { echo "  clone failed: $repo"; return 1; }
  fi
  echo "        -> $(du -sh "$dir" | cut -f1)"
}

clone https://github.com/google-deepmind/mujoco_menagerie.git \
      "$V/mujoco_menagerie" "mujoco_menagerie (Go2 MJCF, Apache-2.0)" unitree_go2
clone https://github.com/TATP-233/MuJoCo-LiDAR.git \
      "$V/MuJoCo-LiDAR" "MuJoCo-LiDAR"
clone https://github.com/unitreerobotics/unitree_sdk2_python.git \
      "$V/unitree_sdk2_python" "unitree_sdk2_python (DDS IDL)"
# only the dozen household objects the apartment uses (~45 MB of ~1 GB)
clone https://github.com/kevinzakka/mujoco_scanned_objects.git \
      "$V/mujoco_scanned_objects" "Google Scanned Objects (CC-BY 4.0)" \
      "$(python3 "$ROOT/sim/world/build_apartment.py" --gso)"

echo "[model] patching Go2 MJCF"
python3 "$ROOT/idl/patches/patch_model.py" \
        "$V/mujoco_menagerie/unitree_go2" "$ROOT/sim/model"

echo "[world] building the apartment"
python3 "$ROOT/sim/world/build_apartment.py" "$V/mujoco_scanned_objects" "$ROOT/sim/model"

echo "[idl] assembling message package"
python3 "$ROOT/idl/patches/install_idl.py" \
        "$V/unitree_sdk2_python/unitree_sdk2py" "$ROOT/idl" "$ROOT/pkg"

if [ "$DOCKER" = 1 ]; then
  command -v docker >/dev/null || { echo "docker not found"; exit 1; }
  echo "[docker] building images (this takes a while the first time)"
  docker build --platform linux/arm64 -t go2-sim:latest -f "$ROOT/sim/Dockerfile" "$ROOT"
  docker build --platform linux/arm64 -t go2-sim:viewer -f "$ROOT/sim/Dockerfile.viewer" "$ROOT"
  docker build --platform linux/arm64 -t go2-sim:tk     -f "$ROOT/sim/rc/Dockerfile" "$ROOT"
  docker build --platform linux/arm64 -t go2-rviz:gui   "$ROOT/sim/rviz"
  docker network inspect go2net >/dev/null 2>&1 || docker network create go2net >/dev/null
  echo "[docker] done"
fi

if [ "$NATIVE" = 1 ]; then
  [ "$(uname -s)" = "Darwin" ] || { echo "--native is macOS only"; exit 1; }
  N="$ROOT/native"; mkdir -p "$N"
  if [ ! -f "$N/cyclonedds/lib/libddsc.dylib" ]; then
    echo "[native] building CycloneDDS (no homebrew formula exists)"
    rm -rf "$N/src"; mkdir -p "$N/src"
    git clone --depth 1 -b "${CDDS_VER:-0.10.5}" \
      https://github.com/eclipse-cyclonedds/cyclonedds.git "$N/src/cdds" >/dev/null 2>&1
    cmake -S "$N/src/cdds" -B "$N/src/cdds/build" -DCMAKE_INSTALL_PREFIX="$N/cyclonedds" \
      -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DENABLE_SECURITY=OFF \
      -DENABLE_TOPIC_DISCOVERY=ON -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build "$N/src/cdds/build" --target install -j"$(sysctl -n hw.ncpu)" >/dev/null
    rm -rf "$N/src"
  fi
  echo "[native] python venv"
  [ -d "$N/venv" ] || "${PYTHON:-python3.12}" -m venv "$N/venv"
  CYCLONEDDS_HOME="$N/cyclonedds" "$N/venv/bin/pip" install -q --upgrade pip
  # cyclonedds 0.10.2's setup.py breaks on current setuptools (license metadata): build it
  # against an older one, outside pip's build isolation.
  "$N/venv/bin/pip" install -q "setuptools<70" wheel
  CYCLONEDDS_HOME="$N/cyclonedds" "$N/venv/bin/pip" install -q --no-build-isolation cyclonedds==0.10.2
  CYCLONEDDS_HOME="$N/cyclonedds" "$N/venv/bin/pip" install -q -r "$N/requirements.txt"   # pinned
  "$N/venv/bin/pip" install -q --no-deps "$V/MuJoCo-LiDAR"
  CYCLONEDDS_HOME="$N/cyclonedds" DYLD_LIBRARY_PATH="$N/cyclonedds/lib" \
    "$N/venv/bin/python" -c "import mujoco,cyclonedds,mujoco_lidar,tkinter;print('[native] ok')"
fi
echo
echo "setup complete.  next:  scripts/run-all.sh   (or run-sim.sh / run-native.sh)"
