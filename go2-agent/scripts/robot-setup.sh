#!/usr/bin/env bash
# On the Go2 itself (its main board: Ubuntu 20.04, aarch64, Python 3.8 only): a Python
# 3.11 and CycloneDDS of our own under /root/go2-agent, for the go2-mcp server. Touches
# nothing of the robot's: no apt, no system Python, no Unitree service.
#   bash scripts/robot-setup.sh            (run on the robot, from /root/go2-agent)
set -euo pipefail
G=/root/go2-agent
export PATH="/root/.local/bin:$PATH"
cd "$G"

if ! command -v uv >/dev/null; then
  echo "[setup] uv"
  mkdir -p /root/.local/bin
  curl -sSL https://github.com/astral-sh/uv/releases/download/0.5.31/uv-aarch64-unknown-linux-gnu.tar.gz \
    | tar -xz --strip-components=1 -C /root/.local/bin
fi

echo "[setup] python 3.11 + venv"
uv python install 3.11
[ -d "$G/.venv" ] || uv venv --python 3.11 "$G/.venv"
PY="$G/.venv/bin/python"

if [ ! -f "$G/cyclonedds/lib/libddsc.so" ]; then
  echo "[setup] building CycloneDDS 0.10.5 (a few minutes)"
  uv pip install --python "$PY" -q cmake
  rm -rf "$G/src"; mkdir -p "$G/src"
  git clone -q --depth 1 -b 0.10.5 https://github.com/eclipse-cyclonedds/cyclonedds.git "$G/src/cdds"
  "$G/.venv/bin/cmake" -S "$G/src/cdds" -B "$G/src/cdds/build" -DCMAKE_INSTALL_PREFIX="$G/cyclonedds" \
    -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DENABLE_SECURITY=OFF -DENABLE_SHM=OFF \
    -DENABLE_TOPIC_DISCOVERY=ON -DCMAKE_BUILD_TYPE=Release >/dev/null
  "$G/.venv/bin/cmake" --build "$G/src/cdds/build" --target install -j"$(nproc)" >/dev/null
  rm -rf "$G/src"
fi
export CYCLONEDDS_HOME="$G/cyclonedds" LD_LIBRARY_PATH="$G/cyclonedds/lib:${LD_LIBRARY_PATH:-}"

echo "[setup] python packages"
uv pip install --python "$PY" -q "setuptools<70" wheel
uv pip install --python "$PY" -q --no-build-isolation cyclonedds==0.10.2
uv pip install --python "$PY" -q -r "$G/requirements-robot.txt"
uv pip install --python "$PY" -q --no-deps "$G/vendor/unitree_sdk2_python"
"$PY" -c "import cyclonedds, unitree_sdk2py, mcp, typesafe_sdk; print('[setup] ok')"
