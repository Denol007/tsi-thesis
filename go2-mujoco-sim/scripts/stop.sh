#!/usr/bin/env bash
docker rm -f go2-sim go2-view go2-rc go2-gui go2-rcwin go2-rviz >/dev/null 2>&1 || true
pkill -f "go2_sim_native|rc_tk" 2>/dev/null || true
echo "all stopped"
